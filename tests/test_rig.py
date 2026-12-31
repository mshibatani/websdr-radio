"""自分の無線機を受信元にする部分。無線機とのやり取りそのものは packages/rig_link/tests で確かめる。"""

import asyncio
import stat

import pytest
from fakes import FakeStatus, SourceFactory, wait_until
from fastapi.testclient import TestClient
from rig_link import Dial, RigBusy, RigLoginRefused, RigUnreachable, ScopeLine

import websdr_radio.api as api
from websdr_radio.config import Settings
from websdr_radio.session import SessionManager
from websdr_radio.sources.base import (
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverUnreachable,
    TuningLocked,
)
from websdr_radio.sources.kiwi.station import kiwi_stations
from websdr_radio.sources.rig import config
from websdr_radio.sources.rig.config import RigConfig, RigConfigError
from websdr_radio.sources.rig.station import RigStation, frame_of, tune_params

CONFIG = RigConfig("192.0.2.5", "me", "secret")


class FakeReceiver:
    fail = None

    def __init__(self, *args):
        self.args = args
        self.name, self.meter_dbm, self.end_reason = "IC-705", -80.0, None
        self.dial = None
        self.sound, self.lines = asyncio.Queue(), asyncio.Queue()
        self.scope_calls, self.closed = [], False

    async def connect(self):
        if self.fail:
            raise self.fail
        self.dial = Dial(7014.0, "CW", 1, 500, 600)

    async def audio(self):
        while (x := await self.sound.get()) is not None:
            yield x

    async def scope(self):
        while (x := await self.lines.get()) is not None:
            yield x

    async def scope_on(self):
        self.scope_calls.append("on")

    async def scope_off(self):
        self.scope_calls.append("off")

    async def close(self):
        self.closed = True


class Observer:
    def __init__(self):
        self.tuned = []

    def on_tune(self, params, rate):
        self.tuned.append(params.freq_khz)

    def watchers(self):
        return 0

    def __getattr__(self, name):
        return lambda *a: None


@pytest.fixture
async def env(tmp_path):
    made = []

    def receiver(*args):
        made.append(FakeReceiver(*args))
        return made[-1]

    kiwi = SourceFactory()
    mgr = SessionManager(kiwi_stations(kiwi, FakeStatus()), tmp_path, tick=0.002, waterfall_grace=0.01)
    mgr.observer = Observer()
    yield mgr, lambda: RigStation(CONFIG, receiver), made, kiwi
    await mgr.shutdown()


async def test_starts_on_the_frequency_of_the_radio(env):
    mgr, station, made, _ = env
    st = await mgr.start_station(station())
    assert made[0].args == ("192.0.2.5", "me", "secret", 50001)
    assert (st["freq_khz"], st["mode"], st["low_cut"], st["high_cut"]) == (7014.0, "cw", 350, 850)
    assert st["carrier_khz"] == 7013.4 and st["ends_at"] is None
    assert st["receiver"]["name"] == "自分の無線機（IC-705）" and st["receiver"]["tunable"] is False


async def test_follows_the_dial_above_30_mhz(env):
    mgr, station, made, _ = env
    await mgr.start_station(station())
    made[0].dial = Dial(144120.0, "USB", 1, 2400)
    made[0].sound.put_nowait(b"\0\0" * 320)
    await wait_until(lambda: mgr.status()["freq_khz"] == 144120.0)
    st = mgr.status()
    assert (st["mode"], st["low_cut"], st["high_cut"], st["rssi_dbm"]) == ("usb", 300, 2700, -80.0)
    made[0].sound.put_nowait(b"\0\0" * 320)
    await asyncio.sleep(0.02)
    assert mgr.observer.tuned == [144120.0]  # 変わったときに1回だけ知らせる


async def test_never_moves_the_radio(env):
    mgr, station, _, _ = env
    await mgr.start_station(station())
    with pytest.raises(TuningLocked):
        await mgr.tune(freq_khz=7020)
    with pytest.raises(TuningLocked):
        async with mgr.scan():
            pass
    assert mgr.status()["freq_khz"] == 7014.0 and not mgr.status()["scanning"]


async def test_waterfall_uses_the_range_of_the_scope(env):
    mgr, station, made, _ = env
    await mgr.start_station(station())
    listener = await mgr.open_waterfall()
    await wait_until(lambda: mgr.waterfall_status()["mode"] == "wide")
    made[0].lines.put_nowait(ScopeLine(7009.0, 10.0, bytes([0, 160])))
    await wait_until(lambda: mgr.waterfall_status()["view"]["fixed"])
    view = mgr.waterfall_status()["view"]
    assert (view["start_khz"], view["span_khz"], view["center_khz"]) == (7009.0, 10.0, 7014.0)
    with pytest.raises(TuningLocked):
        await mgr.set_waterfall_view(zoom=3)
    items = [listener.queue.get_nowait() for _ in range(listener.queue.qsize())]
    assert items[-1].bins == bytes([105, 185]) and items[-2]["view"]["fixed"]  # 範囲を先に知らせる
    mgr.close_waterfall(listener)
    await wait_until(lambda: made[0].scope_calls == ["on", "off"])
    assert mgr.connected and len(made) == 1  # つなぎ直さず、波形だけ止める


async def test_switching_between_radio_and_public_receiver(env):
    mgr, station, made, kiwi = env
    await mgr.start_station(station())
    await mgr.start("k", 8073, freq_khz=7074, mode="usb")
    assert made[0].closed and mgr.status()["receiver"]["tunable"] is True
    await mgr.start_station(station())
    assert kiwi.last.closed


@pytest.mark.parametrize(
    "error, kind",
    [(RigLoginRefused("x"), ReceiverAuthRequired), (RigBusy("x"), ReceiverBusy), (RigUnreachable("x"), ReceiverUnreachable)],
)
async def test_errors(env, monkeypatch, error, kind):
    mgr, station, made, _ = env
    monkeypatch.setattr(FakeReceiver, "fail", error)
    with pytest.raises(kind):
        await mgr.start_station(station())
    assert made[0].closed and not mgr.connected


@pytest.mark.parametrize(
    "dial, expected",
    [
        (Dial(7100, "LSB", 1, 2400), ("lsb", -2700, -300)),
        (Dial(7100, "USB", 1, None), ("usb", 300, 2700)),
        (Dial(7010, "CW-R", 1, 250, 700), ("cw", 575, 825)),
        (Dial(14080, "RTTY", 1, 500), ("lsb", -2460, -1960)),
        (Dial(594, "AM", 1, 6000), ("am", -3000, 3000)),
        (Dial(433000, "FM", 2), ("nbfm", -5000, 5000)),
    ],
)
def test_modes(dial, expected):
    p = tune_params(dial)
    assert (p.mode, p.low_cut, p.high_cut) == expected


def test_scope_levels_fit_in_a_byte():
    assert frame_of(ScopeLine(1, 1, bytes(range(256)))).bins[-1] <= 255


def test_config_file(tmp_path):
    path = tmp_path / "data" / "rig.json"
    assert config.load(path) is None
    config.save(path, CONFIG)
    assert config.load(path) == CONFIG
    assert stat.S_IMODE(path.stat().st_mode) == 0o600  # 本人だけが読める
    assert "secret" not in repr(CONFIG) and "me'" not in repr(CONFIG)
    path.write_text('{"host": "h", "user": "secret"')
    with pytest.raises(RigConfigError) as e:
        config.load(path)
    assert "secret" not in str(e.value)
    for bad in ("", "a" * 17, "日本語"):
        with pytest.raises(RigConfigError):
            RigConfig("h", "me", bad)


def test_api(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "RigStation", lambda c: RigStation(c, FakeReceiver))
    app = api.create_app(Settings(recordings_dir=tmp_path / "rec", data_dir=tmp_path))
    with TestClient(app) as client:
        assert client.get("/api/rig").json() == {"configured": False, "detail": None}
        assert client.post("/api/rig/session").status_code == 409
        config.save(tmp_path / "rig.json", CONFIG)
        r = client.get("/api/rig")
        assert r.json()["configured"] is True and "secret" not in r.text
        r = client.post("/api/rig/session")
        assert r.status_code == 200 and r.json()["freq_khz"] == 7014.0 and "secret" not in r.text
        r = client.patch("/api/session", json={"freq_khz": 7020})
        assert (r.status_code, r.json()["code"]) == (409, "tuning_locked")
        assert client.get("/api/favorites").json() == {"favorites": []}
