"""ボタンで始める信号探し（SessionManager.scan）の節度と後始末。"""

import asyncio

import pytest
from fakes import FakeClock, FakeStatus, SourceFactory, status, wait_until

from websdr_radio import plugins as pl
from websdr_radio import session as ses
from websdr_radio.plugins import PluginHost, Probe
from websdr_radio.session import Conflict, NotConnected, SessionManager
from websdr_radio.sources.kiwi.station import kiwi_stations

SECOND = b"\x01\x00" * 12000


class Wanderer:
    """いつまでも探し続ける、行儀の悪いプラグイン。"""

    title = "さまよう"
    modes = {"cw": False}
    buttons = {"up": "上へ"}
    closed = False

    def press(self, button, stream, spectrum):
        raise AssertionError("ウォーターフォールがないときは scan を使う")

    def scan(self, button, stream):
        freq = 7100.0
        try:
            while True:
                heard = yield Probe(freq, "usb", 200, 5400, 60.0)
                assert len(heard.audio) <= pl.MAX_PROBE_S * heard.sample_rate
                freq += 4
        finally:
            self.closed = True


@pytest.fixture
async def env(tmp_path):
    factory = SourceFactory()
    mgr = SessionManager(kiwi_stations(factory, FakeStatus(status(users=0, users_max=8))), tmp_path / "rec",
                         clock=FakeClock(), tick=0.002)
    plugin = Wanderer()
    host = PluginHost({"w": plugin}, tmp_path / "data", FakeClock())
    mgr.observer = host
    await mgr.start("h", 8073, freq_khz=7010, mode="cw")
    yield mgr, factory.last, host, plugin
    await mgr.shutdown()
    await host.close()


def _answering(source):
    tune = source.tune

    async def live(params):
        await tune(params)
        for _ in range(5):  # 読み捨てる分と、1回に聞く上限を足しても足りる長さ
            source.feed(SECOND)

    source.tune = live


async def test_number_of_probes_is_limited(env):
    mgr, source, host, plugin = env
    _answering(source)
    answer = await host.press("w", "up", mgr)
    assert answer["freq_khz"] is None and plugin.closed
    assert len(source.tuned) == pl.MAX_PROBES + 1  # 最後に元の周波数へ戻す
    assert source.tuned[-1] == mgr._session.params and mgr.status()["freq_khz"] == 7010


async def test_time_is_limited(env, monkeypatch):
    mgr, source, host, _ = env
    monkeypatch.setattr(pl, "MAX_SCAN_S", 0.0)
    _answering(source)
    assert "時間内" in (await host.press("w", "up", mgr))["detail"]
    assert source.tuned[-1].freq_khz == 7010


async def _scanning(mgr, source, host):
    task = asyncio.create_task(host.press("w", "up", mgr))
    await wait_until(lambda: source.tuned)
    assert mgr.status()["scanning"] is True
    # 今聞いている範囲がわかる（USB 7100 kHz の 200〜5400 Hz）
    assert mgr.status()["scan"] == {"low_khz": 7100.2, "high_khz": 7105.4, "checking_khz": None}
    return task


async def test_stop_returns_to_the_original_frequency(env):
    mgr, source, host, plugin = env
    assert mgr.stop_scan() is False
    task = await _scanning(mgr, source, host)
    with pytest.raises(Conflict):
        await host.press("w", "up", mgr)  # 二重には始めない
    with pytest.raises(Conflict):
        mgr.start_recording()
    assert mgr.stop_scan() is True
    assert "止めました" in (await task)["detail"]
    assert source.tuned[-1].freq_khz == 7010 and plugin.closed
    assert mgr.status()["scanning"] is False and mgr.status()["scan"] is None


async def test_tuning_by_hand_wins(env):
    mgr, source, host, _ = env
    task = await _scanning(mgr, source, host)
    await mgr.tune(freq_khz=7033)
    assert (await task)["freq_khz"] is None
    assert source.tuned[-1].freq_khz == 7033  # 元の周波数に戻す指示が、後から届かない
    assert mgr.status()["freq_khz"] == 7033


async def test_disconnect_while_scanning(env):
    mgr, source, host, plugin = env
    task = await _scanning(mgr, source, host)
    await mgr.stop()
    with pytest.raises(NotConnected):
        await task
    assert plugin.closed


async def test_no_audio_and_recording(env, monkeypatch):
    mgr, source, host, _ = env
    monkeypatch.setattr(ses, "SCAN_AUDIO_TIMEOUT_S", 0.02)
    with pytest.raises(Conflict, match="音声が届かない"):
        await host.press("w", "up", mgr)
    assert source.tuned[-1].freq_khz == 7010
    mgr.start_recording()
    tuned = len(source.tuned)
    with pytest.raises(Conflict, match="録音中"):
        await host.press("w", "up", mgr)
    assert len(source.tuned) == tuned
