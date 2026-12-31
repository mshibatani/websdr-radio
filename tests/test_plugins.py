import asyncio
import threading
import time

import pytest
from fakes import FakeClock, FakeStatus, SourceFactory, status, wait_until
from fastapi.testclient import TestClient

from websdr_radio import plugins as pl
from websdr_radio.api import create_app
from websdr_radio.config import Settings
from websdr_radio.plugins import (
    InvalidOption,
    ModeNotSupported,
    PluginFailed,
    PluginHost,
    load_plugins,
)
from websdr_radio.session import Conflict, NotConnected, SessionManager
from websdr_radio.sources.kiwi.directory import DirectoryCache
from websdr_radio.sources.kiwi.station import kiwi_stations

PCM = b"\x01\x00" * 512


class EchoPlugin:
    """受け取った合図を記録し、音声1つごとに「x」を返す。"""

    title = "エコー"
    modes = {"cw": True, "usb": False}

    def __init__(self):
        self.calls = []
        self.streams = []
        self.threads = set()
        self.fail_on = None
        self.gate = None  # Event を入れると feed が止まる

    def _note(self, name):
        self.calls.append(name)
        self.threads.add(threading.current_thread().name)
        if self.fail_on == name:
            raise ValueError("壊れた")

    def start(self, stream):
        self.streams.append(stream)
        self._note("start")

    def feed(self, pcm, rssi_dbm):
        if self.gate is not None:
            self.gate.wait(5)
        self._note("feed")
        return [{"type": "text", "text": "x"}, {"type": "status", "wpm": 20}]

    def gap(self):
        self._note("gap")
        return []

    def stop(self):
        self._note("stop")
        return [{"type": "text", "text": "."}]


@pytest.fixture
async def env(tmp_path):
    clock = FakeClock()
    factory = SourceFactory()
    mgr = SessionManager(
        kiwi_stations(factory, FakeStatus(status(users=0, users_max=8))), tmp_path / "rec",
        clock=clock, tick=0.002, waterfall_grace=0.02,
    )
    plugin = EchoPlugin()
    host = PluginHost({"echo": plugin}, tmp_path / "data", clock)
    mgr.observer = host
    yield mgr, clock, factory, host, plugin
    await mgr.shutdown()
    await host.close()


async def _start(mgr, mode="cw", freq=7010):
    return await mgr.start("h", 8073, freq_khz=freq, mode=mode)


def _types(host):
    return [e["type"] for e in host.results("echo")]


async def test_cw_starts_automatically_and_delivers_in_order(env):
    mgr, _, factory, host, plugin = env
    await _start(mgr)
    listener = host.add_listener("echo", since=0)
    factory.last.feed(PCM)
    factory.last.feed(PCM)
    await wait_until(lambda: _types(host) == ["start", "text", "text"])
    await mgr.stop()
    await wait_until(lambda: _types(host)[-1] == "end")
    # X3: 溜まっている分を確定してから終わる
    assert _types(host) == ["start", "text", "text", "text", "end"]
    assert host.results("echo")[-2]["text"] == "."
    got = [listener.queue.get_nowait() for _ in range(listener.queue.qsize())]
    assert got[0]["type"] == "state" and got[-1]["type"] == "end"
    assert [e["type"] for e in got].count("text") == 3
    info = plugin.streams[0]
    assert (info.mode, info.freq_khz, info.carrier_khz, info.sample_rate) == ("cw", 7010, 7009.5, 12000.0)
    assert threading.main_thread().name not in plugin.threads  # P4: 別のスレッドで動く


async def test_usb_runs_only_when_switched_on(env):
    mgr, _, factory, host, plugin = env
    await _start(mgr, "usb")
    factory.last.feed(PCM)
    await asyncio.sleep(0.03)
    assert plugin.calls == [] and host._entries["echo"].runner._thread is None  # P6
    assert host.configure("echo", enabled=True)["active"]
    factory.last.feed(PCM)
    await wait_until(lambda: "feed" in plugin.calls)
    assert not host.configure("echo", enabled=False)["active"]
    await wait_until(lambda: plugin.calls[-1] == "stop")


async def test_unsupported_mode_and_no_session(env):
    mgr, _, _, host, _ = env
    with pytest.raises(ModeNotSupported):
        host.configure("echo", enabled=True)
    await _start(mgr, "am")
    assert host.states()[0]["supported"] is False
    with pytest.raises(ModeNotSupported):
        host.configure("echo", enabled=True)


async def test_tuning_starts_over(env):
    # C4: 周波数・モードが変わったら区切る。同じ値なら続ける
    mgr, _, _, host, plugin = env
    await _start(mgr)
    await mgr.tune(freq_khz=7010)
    await mgr.tune(freq_khz=7020)
    await wait_until(lambda: plugin.calls == ["start", "stop", "start"])
    assert plugin.streams[-1].freq_khz == 7020
    await mgr.tune(mode="usb")  # USB では自動で動かない
    await wait_until(lambda: plugin.calls[-1] == "stop")
    assert not host.states()[0]["active"]


async def test_source_swap_reports_gap(env):
    mgr, _, _, _, plugin = env  # X1
    await _start(mgr)
    await mgr.open_waterfall()
    await wait_until(lambda: "gap" in plugin.calls)
    assert plugin.calls.count("start") == 1


@pytest.mark.parametrize("where", ["start", "feed", "gap", "stop"])
async def test_broken_plugin_stops_without_stopping_reception(env, where):
    mgr, _, factory, host, plugin = env  # P5
    plugin.fail_on = where
    audio = None
    await _start(mgr)
    audio = mgr.add_listener()
    factory.last.feed(PCM)
    host.on_gap()
    if where == "stop":
        await mgr.tune(freq_khz=7020)
    await wait_until(lambda: host.states()[0]["error"])
    assert "壊れた" in host.states()[0]["error"] and not host.states()[0]["active"]
    factory.last.feed(PCM)
    await wait_until(lambda: audio.queue.qsize() == 2)
    assert mgr.connected
    # スイッチを入れ直せばもう一度試す
    plugin.fail_on = None
    assert host.configure("echo", enabled=True)["error"] is None
    starts = plugin.calls.count("start")
    await wait_until(lambda: plugin.calls.count("start") >= starts and host.states()[0]["active"])
    factory.last.feed(PCM)
    await wait_until(lambda: plugin.calls[-1] == "feed")


async def test_broken_observer_does_not_stop_reception(env):
    mgr, _, factory, host, _ = env
    await _start(mgr)
    host.on_frame = None  # 呼ぶと例外になる
    audio = mgr.add_listener()
    factory.last.feed(PCM)
    await wait_until(lambda: audio.queue.qsize() == 1)
    assert mgr.connected


async def test_slow_plugin_drops_audio_and_gets_gap(env, monkeypatch):
    mgr, _, factory, host, plugin = env  # P4
    monkeypatch.setattr(pl, "MAX_PENDING_FRAMES", 5)
    plugin.gate = threading.Event()
    await _start(mgr)
    audio = mgr.add_listener()
    t = time.monotonic()
    for _ in range(20):
        factory.last.feed(PCM)
    await wait_until(lambda: audio.queue.qsize() == 20)  # 音声の配信は待たされない
    assert time.monotonic() - t < 1
    plugin.gate.set()
    await wait_until(lambda: "gap" in plugin.calls)
    await mgr.stop()
    await wait_until(lambda: _types(host)[-1] == "end")
    assert plugin.calls.count("feed") < 20 and plugin.calls[0] == "start" and plugin.calls[-1] == "stop"


async def test_decoding_alone_does_not_prevent_idle_disconnect(env):
    mgr, clock, factory, host, _ = env  # D2
    await _start(mgr)
    factory.last.feed(PCM)
    clock.advance(minutes=3)
    await wait_until(lambda: not mgr.connected)
    assert mgr.status()["last_end"]["reason"] == "idle"


async def test_watching_results_prevents_idle_only_while_active(env):
    mgr, clock, _, host, _ = env  # D2
    await _start(mgr)
    listener = host.add_listener("echo")
    clock.advance(minutes=3)
    await asyncio.sleep(0.03)
    assert mgr.connected
    host.configure("echo", enabled=False)  # 止めたら、受け取っていても聴取者とはみなさない
    await wait_until(lambda: not mgr.connected)
    await wait_until(lambda: listener not in host._entries["echo"].listeners)


async def test_late_end_of_previous_session_is_not_sent_to_new_listener(env):
    mgr, _, factory, host, plugin = env
    plugin.gate = threading.Event()
    await _start(mgr)
    factory.last.feed(PCM)
    old = host.add_listener("echo")
    await _start(mgr, freq=7020)  # 前の解析がまだ終わっていないうちに次の接続
    new = host.add_listener("echo")
    plugin.gate.set()
    await wait_until(lambda: old not in host._entries["echo"].listeners)
    assert new in host._entries["echo"].listeners
    got = [new.queue.get_nowait() for _ in range(new.queue.qsize())]
    assert "end" not in [e["type"] for e in got]


async def test_results_since_and_status(env):
    mgr, _, factory, host, _ = env
    await _start(mgr)
    factory.last.feed(PCM)
    factory.last.feed(PCM)
    await wait_until(lambda: len(_types(host)) == 3)
    first = host.results("echo")[0]["id"]
    assert [e["type"] for e in host.results("echo", since=first)] == ["text", "text"]
    assert "status" not in _types(host)  # 今の状態は履歴に残さない
    assert len(host.results("echo", since=10_000)) == 3  # 再起動で番号が振り直されたとき
    late = host.add_listener("echo", since=first)
    kinds = [late.queue.get_nowait()["type"] for _ in range(late.queue.qsize())]
    assert kinds == ["state", "text", "text", "status"]


async def test_save_only_when_switched_on(env, tmp_path):
    mgr, _, factory, host, _ = env  # D3, O3
    out = tmp_path / "data" / "echo"
    await _start(mgr)
    factory.last.feed(PCM)
    await wait_until(lambda: "text" in _types(host))
    assert not out.exists()
    host.configure("echo", save=True)
    factory.last.feed(PCM)
    await wait_until(lambda: _types(host).count("text") == 2)
    await mgr.stop()
    await wait_until(lambda: _types(host)[-1] == "end")
    (path,) = out.iterdir()
    header, line = path.read_text(encoding="utf-8").splitlines()
    assert header.startswith("# ") and header.endswith("h:8073 7010.000 kHz CW")
    assert line.split(" ", 1)[1] == "x."


async def test_save_failure_keeps_results(env, tmp_path):
    mgr, _, factory, host, _ = env  # X4
    (tmp_path / "data").write_text("フォルダを作れない")
    await _start(mgr)
    host.configure("echo", save=True)
    factory.last.feed(PCM)
    await wait_until(lambda: "text" in _types(host))
    host.configure("echo", save=False)
    host.configure("echo", save=True)
    factory.last.feed(PCM)
    await wait_until(lambda: _types(host).count("text") == 2)
    await mgr.stop()
    await wait_until(lambda: _types(host)[-1] == "end")
    assert host.states()[0]["save"] is False and "保存できません" in host.states()[0]["save_error"]


async def test_options_are_checked_and_passed(env):
    mgr, _, _, host, plugin = env
    entry = host._entries["echo"]
    entry.options = {"script": {"title": "文字", "values": {"auto": "自動", "wabun": "和文"}, "default": "auto"}}
    entry.values = {"script": "auto"}
    got = []
    plugin.set_option = lambda name, value: got.append((name, value))
    with pytest.raises(pl.InvalidOption):
        host.configure("echo", options={"script": "x"})
    host.configure("echo", options={"script": "wabun"})  # 受信していなくても選んでおける
    assert got == []
    await _start(mgr)
    await wait_until(lambda: got == [("script", "wabun")])
    assert host.configure("echo", options={"script": "auto"})["options"]["script"]["value"] == "auto"
    await wait_until(lambda: got[-1] == ("script", "auto"))
    assert plugin.calls.count("start") == 1


# ---------------------------------------------------------------- ボタン


class ButtonOnly:
    title = "ボタン"
    modes = {"cw": False}
    buttons = {"up": "上へ"}

    def __init__(self):
        self.answer = {"freq_khz": 7020.5, "detail": "移りました"}
        self.pressed = []

    def press(self, button, stream, spectrum):
        self.pressed.append((button, stream, spectrum))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


@pytest.fixture
async def button_env(tmp_path):
    factory = SourceFactory()
    mgr = SessionManager(kiwi_stations(factory, FakeStatus(status(users=0, users_max=8))), tmp_path / "rec",
                         clock=FakeClock(), tick=0.002)
    plugin = ButtonOnly()
    host = PluginHost({"b": plugin}, tmp_path / "data", FakeClock())
    mgr.observer = host
    yield mgr, factory, host, plugin
    await mgr.shutdown()
    await host.close()


async def test_button_plugin_gets_no_audio_and_is_not_an_audience(button_env):
    mgr, factory, host, plugin = button_env
    with pytest.raises(NotConnected):
        await host.press("b", "up", mgr)
    await _start(mgr)
    factory.last.feed(PCM)
    state = host.states()[0]
    assert (state["listens"], state["active"], state["supported"]) == (False, False, True)
    host.add_listener("b")
    assert host.watchers() == 0  # D2: ボタンを出しているだけでは、聴いている人に数えない
    with pytest.raises(InvalidOption):
        host.configure("b", enabled=True)


async def test_button_answer_and_refusals(button_env):
    mgr, _, host, plugin = button_env
    await _start(mgr)
    assert await host.press("b", "up", mgr) == plugin.answer
    button, stream, spectrum = plugin.pressed[0]
    assert (button, stream.freq_khz, spectrum) == ("up", 7010, None)
    assert mgr.status()["freq_khz"] == 7010  # P3: 答えるだけで、プラグインからは同調しない
    with pytest.raises(InvalidOption):
        await host.press("b", "left", mgr)
    plugin.answer = ValueError("壊れた")
    with pytest.raises(PluginFailed, match="壊れた"):
        await host.press("b", "up", mgr)
    await mgr.tune(mode="usb")
    with pytest.raises(ModeNotSupported):
        await host.press("b", "up", mgr)


async def test_button_answer_is_dropped_when_tuning_changed_meanwhile(button_env):
    mgr, _, host, plugin = button_env
    await _start(mgr)
    gate = threading.Event()
    plugin.press = lambda *a: gate.wait(5) and plugin.answer
    task = asyncio.create_task(host.press("b", "up", mgr))
    await asyncio.sleep(0.01)
    await mgr.tune(freq_khz=7015)
    gate.set()
    with pytest.raises(Conflict):
        await task


# ---------------------------------------------------------------- 読み込み

GOOD = """
from .core import TITLE
class P:
    title = TITLE
    modes = {"cw": True}
    def start(self, stream): self.n = 0
    def feed(self, pcm, rssi_dbm): return [{"type": "text", "text": "E"}]
    def gap(self): return []
    def stop(self): return []
def create_plugin(): return P()
"""


def _make(folder, **files):
    folder.mkdir(parents=True)
    for name, text in files.items():
        (folder / f"{name}.py").write_text(text, encoding="utf-8")


def test_load_plugins(tmp_path):
    assert load_plugins(tmp_path / "none") == {}  # P1: なければプラグインなし
    _make(tmp_path / "p" / "good", __init__=GOOD, core="TITLE = 'よい'")
    _make(tmp_path / "p" / "bad", __init__="import no_such_module")
    _make(tmp_path / "p" / "empty", __init__="")
    (tmp_path / "p" / "notes").mkdir()
    found = load_plugins(tmp_path / "p")
    assert set(found) == {"good", "bad", "empty"}
    assert found["good"].title == "よい"
    assert "no_such_module" in found["bad"] and isinstance(found["empty"], str)


def test_loading_again_picks_up_changes(tmp_path):
    _make(tmp_path / "p" / "good", __init__=GOOD, core="TITLE = 'まえ'")
    assert load_plugins(tmp_path / "p")["good"].title == "まえ"
    (tmp_path / "p" / "good" / "core.py").write_text("TITLE = 'あとから変更'", encoding="utf-8")
    assert load_plugins(tmp_path / "p")["good"].title == "あとから変更"


def test_api(tmp_path):
    _make(tmp_path / "p" / "good", __init__=GOOD, core="TITLE = 'よい'")
    _make(tmp_path / "p" / "bad", __init__="1/0")
    factory = SourceFactory()
    st = FakeStatus(status(users=1, users_max=8))
    mgr = SessionManager(kiwi_stations(factory, st), tmp_path / "rec", clock=FakeClock(), tick=0.002)

    async def fetch():
        return "var kiwisdr_com = [];"

    app = create_app(
        Settings(recordings_dir=tmp_path / "rec", data_dir=tmp_path / "data", plugins_dir=tmp_path / "p"),
        manager=mgr, directory=DirectoryCache(fetch), status_fetcher=st,
    )
    with TestClient(app) as client:
        states = {p["name"]: p for p in client.get("/api/plugins").json()["plugins"]}
        assert "読み込めません" in states["bad"]["error"] and states["good"]["error"] is None
        assert client.patch("/api/plugins/none", json={"save": True}).status_code == 404
        assert client.patch("/api/plugins/good", json={"enabled": True}).status_code == 409
        with client.websocket_connect("/api/plugins/good/events") as ws:
            assert ws.receive_json()["type"] == "error"  # 接続していない
        client.post("/api/session", json={"host": "a", "port": 8073, "freq_khz": 7010, "mode": "cw"})
        with client.websocket_connect("/api/plugins/good/events?since=0") as ws:
            assert ws.receive_json()["active"] is True
            assert ws.receive_json()["type"] == "start"
            client.portal.call(factory.last.feed, PCM)
            event = ws.receive_json()
            assert (event["type"], event["text"]) == ("text", "E") and event["id"] and event["at"]
            assert client.patch("/api/plugins/good", json={"save": True}).json()["save"] is True
            assert ws.receive_json()["save"] is True
            client.delete("/api/session")
            assert ws.receive_json()["type"] == "end"
        results = client.get("/api/plugins/good/results").json()["results"]
        assert [e["type"] for e in results] == ["start", "text", "end"]
