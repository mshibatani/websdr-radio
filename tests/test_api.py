import io
import time
import wave

import pytest
from fakes import FakeClock, FakeStatus, SourceFactory, status
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from websdr_radio.api import create_app
from websdr_radio.config import Settings
from websdr_radio.session import SessionManager
from websdr_radio.sources.base import ReceiverAuthRequired, ReceiverUnreachable
from websdr_radio.sources.kiwi.directory import DirectoryCache
from websdr_radio.sources.kiwi.station import kiwi_stations

LISTING = """var kiwisdr_com = [
 {"id":"a","status":"active","offline":"no","name":"Chiba SDR","loc":"Chiba, Japan",
  "bands":"0-30000000","users":"1","users_max":"8","url":"http://a.example:8073"},
 {"id":"b","status":"active","offline":"no","name":"Full SDR","loc":"Tokyo, Japan",
  "bands":"0-30000000","users":"4","users_max":"4","url":"http://b.example:8073"},
 {"id":"c","status":"active","offline":"no","name":"UK SDR","loc":"London UK",
  "bands":"0-30000000","users":"0","users_max":"4","url":"http://c.example:8073"},
];"""

PCM = b"\x01\x00" * 1200
START = {"host": "a.example", "port": 8073, "freq_khz": 7074, "mode": "usb"}


@pytest.fixture
def ctx(tmp_path):
    factory = SourceFactory()
    st = FakeStatus(status(users=1, users_max=8))
    clock = FakeClock()
    mgr = SessionManager(kiwi_stations(factory, st), tmp_path / "rec", clock=clock, tick=0.002)

    async def fetch():
        return LISTING

    app = create_app(
        Settings(recordings_dir=tmp_path / "rec", data_dir=tmp_path / "data"),
        manager=mgr,
        directory=DirectoryCache(fetch, clock),
        status_fetcher=st,
    )
    with TestClient(app) as client:
        yield client, mgr, factory, st, clock


def _wait(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > end:
            raise AssertionError("タイムアウト")
        time.sleep(0.005)


def test_receivers_search(ctx):
    client, *_ = ctx
    r = client.get("/api/receivers", params={"q": "japan"}).json()
    assert [x["id"] for x in r["receivers"]] == ["a", "b"]
    assert r["stale"] is False
    r = client.get("/api/receivers", params={"q": "JAPAN", "available": True}).json()
    assert [x["id"] for x in r["receivers"]] == ["a"]
    assert r["receivers"][0]["free_slots"] == 7
    assert client.get("/api/receivers", params={"limit": 1}).json()["total"] == 3


def test_receiver_status(ctx):
    client, _, _, st, _ = ctx
    r = client.get("/api/receivers/status", params={"host": "a.example"}).json()
    assert (r["users"], r["users_max"], r["free_slots"]) == (1, 8, 7)
    st.value = OSError("down")
    assert client.get("/api/receivers/status", params={"host": "a.example"}).status_code == 504


def test_session_lifecycle(ctx):
    client, _, factory, _, _ = ctx
    assert client.get("/api/session").json() == {"connected": False, "last_end": None}
    r = client.post("/api/session", json=START)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["connected"] and body["remaining_seconds"] == 3600
    r = client.patch("/api/session", json={"freq_khz": 7030, "mode": "cw"}).json()
    assert (r["freq_khz"], r["mode"], r["low_cut"]) == (7030, "cw", 300)
    r = client.delete("/api/session").json()
    assert r["connected"] is False
    assert r["last_end"]["reason"] == "user"
    assert factory.last.closed


def test_validation_errors(ctx):
    client, *_ = ctx
    assert client.post("/api/session", json={**START, "mode": "fm"}).status_code == 422
    assert client.post("/api/session", json={**START, "freq_khz": 50000}).status_code == 422
    assert client.post("/api/session", json={**START, "max_minutes": 61}).status_code == 422
    r = client.post("/api/session", json={**START, "low_cut": 3000, "high_cut": 100})
    assert r.status_code == 422 and r.json()["code"] == "invalid_tuning"


def test_error_codes(ctx):
    client, _, factory, st, _ = ctx
    st.value = status(users=4, users_max=4)
    r = client.post("/api/session", json=START)
    assert (r.status_code, r.json()["code"]) == (409, "receiver_busy")
    st.value = status(users=0, users_max=4)
    factory.fail = ReceiverAuthRequired("pw")
    assert client.post("/api/session", json=START).status_code == 403
    factory.fail = ReceiverUnreachable("timeout")
    assert client.post("/api/session", json=START).status_code == 504
    # E5: 接続していない
    for method, path in [("patch", "/api/session"), ("delete", "/api/session"),
                         ("get", "/api/audio/snapshot"), ("post", "/api/recordings"),
                         ("post", "/api/recordings/stop")]:
        kwargs = {"json": {"freq_khz": 7000}} if method == "patch" else {}
        r = getattr(client, method)(path, **kwargs)
        assert (r.status_code, r.json()["code"]) == (409, "not_connected"), path


def test_operations_reset_idle_timer(ctx):
    client, mgr, _, _, clock = ctx
    client.post("/api/session", json=START)
    clock.advance(minutes=1, seconds=50)
    client.patch("/api/session", json={"freq_khz": 7075})  # 操作はリセットする
    clock.advance(minutes=1)
    time.sleep(0.05)
    assert mgr.connected
    clock.advance(minutes=1)
    _wait(lambda: not mgr.connected)
    assert client.get("/api/session").json()["last_end"]["reason"] == "idle"


def test_status_polling_does_not_keep_session_alive(ctx):
    # R17: 画面が状態を取得し続けても、聴取者も録音もなければ2分で切断する
    client, mgr, _, _, clock = ctx
    client.post("/api/session", json=START)
    for _ in range(4):
        clock.advance(seconds=40)
        client.get("/api/session")
        client.get("/api/recordings")
        client.get("/api/receivers")
    _wait(lambda: not mgr.connected)
    assert client.get("/api/session").json()["last_end"]["reason"] == "idle"


def test_snapshot_resets_idle_timer(ctx):
    client, mgr, factory, _, clock = ctx
    client.post("/api/session", json=START)
    client.portal.call(factory.last.feed, PCM)
    _wait(lambda: len(mgr._session.ring) > 0)
    clock.advance(minutes=1, seconds=50)
    assert client.get("/api/audio/snapshot", params={"seconds": 1}).status_code == 200
    clock.advance(minutes=1)
    time.sleep(0.05)
    assert mgr.connected
    client.delete("/api/session")


def test_audio_websocket(ctx):
    client, mgr, factory, _, _ = ctx
    client.post("/api/session", json=START)
    with client.websocket_connect("/api/audio") as ws:
        meta = ws.receive_json()
        assert meta == {"type": "meta", "format": "s16le", "channels": 1, "sample_rate": 12000.0}
        _wait(lambda: mgr.status()["listeners"] == 1)
        client.portal.call(factory.last.feed, PCM)
        # 音声の直前に、その時点のSメーター値が届く（モールスに合わせて針を動かすため）
        assert ws.receive_json() == {"type": "s", "rssi_dbm": -80.0}
        assert ws.receive_bytes() == PCM
        client.portal.call(factory.last.feed, PCM, None)  # 値がないときは音声だけ
        assert ws.receive_bytes() == PCM
        client.delete("/api/session")
        end = ws.receive_json()
        assert end["type"] == "end" and end["reason"] == "user"


def test_audio_websocket_listener_leaving_is_detected(ctx):
    client, mgr, _, _, _ = ctx
    client.post("/api/session", json=START)
    with client.websocket_connect("/api/audio") as ws:
        ws.receive_json()
        _wait(lambda: mgr.status()["listeners"] == 1)
    _wait(lambda: mgr.status()["listeners"] == 0)  # 音声が流れていなくても検知する


def test_audio_websocket_requires_connection(ctx):
    client, *_ = ctx
    with client.websocket_connect("/api/audio") as ws:
        assert ws.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4409


def test_snapshot_and_recordings(ctx):
    client, mgr, factory, _, _ = ctx
    client.post("/api/session", json=START)
    assert client.get("/api/audio/snapshot").json()["code"] == "no_audio"
    assert client.get("/api/audio/snapshot", params={"seconds": 61}).status_code == 422
    rec = client.post("/api/recordings").json()
    assert client.post("/api/recordings").status_code == 409
    client.portal.call(factory.last.feed, PCM)
    _wait(lambda: mgr.status()["recording"]["bytes"] == len(PCM))
    r = client.get("/api/audio/snapshot", params={"seconds": 5})
    assert r.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(r.content)) as w:
        assert w.getnframes() == 1200
    stopped = client.post("/api/recordings/stop").json()
    assert stopped["name"] == rec["name"]
    listing = client.get("/api/recordings").json()["recordings"]
    assert [x["name"] for x in listing] == [rec["name"]]
    r = client.get(f"/api/recordings/{rec['name']}")
    assert r.status_code == 200 and r.content[:4] == b"RIFF"
    assert client.get("/api/recordings/nothing.wav").status_code == 404
    assert client.get("/api/recordings/..%2Fsecret.wav").status_code == 404


def test_index_page(ctx):
    client, *_ = ctx
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text.lower()


def test_shutdown_closes_receiver(tmp_path):
    factory = SourceFactory()
    mgr = SessionManager(kiwi_stations(factory, FakeStatus()), tmp_path, tick=0.01)
    app = create_app(Settings(recordings_dir=tmp_path, data_dir=tmp_path), manager=mgr, status_fetcher=FakeStatus())
    with TestClient(app) as client:
        client.post("/api/session", json=START)
    assert factory.last.closed
    assert mgr.status()["last_end"]["reason"] == "shutdown"


# ---------------------------------------------------------------- ウォーターフォール


def test_waterfall_websocket(ctx):
    client, mgr, factory, _, _ = ctx
    client.post("/api/session", json=START)
    with client.websocket_connect("/api/waterfall") as ws:
        assert ws.receive_json()["mode"] == "pending"
        mode = ws.receive_json()
        assert mode["type"] == "mode" and mode["mode"] == "wide"
        assert mode["view"]["zoom"] == 7
        src = factory.last
        assert src.waterfall is not None
        client.portal.call(src.feed_wf, b"\x80" * 1024)
        line = ws.receive_json()
        assert line == {"type": "line", "start_khz": 7000.0, "span_khz": 234.375, "bins": 1024}
        assert ws.receive_bytes() == b"\x80" * 1024
        client.portal.call(src.feed_wf, b"\x81" * 1024)
        assert ws.receive_bytes() == b"\x81" * 1024  # 範囲が同じなら line は送らない

        r = client.patch("/api/waterfall", json={"zoom": 9, "speed": "fast"})
        assert r.status_code == 200 and r.json()["view"]["zoom"] == 9
        assert ws.receive_json()["view"]["speed"] == "fast"
        assert client.patch("/api/waterfall", json={"speed": "turbo"}).status_code == 422
        assert client.get("/api/session").json()["waterfall"]["listeners"] == 1


def test_waterfall_peaks_endpoint(ctx):
    client, mgr, factory, _, _ = ctx
    client.post("/api/session", json=START)
    assert client.get("/api/waterfall/peaks").json()["code"] == "no_audio"
    with client.websocket_connect("/api/waterfall") as ws:
        ws.receive_json()  # pending
        ws.receive_json()  # wide
        bins = bytearray([135] * 1024)
        bins[100] = 200
        client.portal.call(factory.last.feed_wf, bytes(bins))
        ws.receive_json()
        ws.receive_bytes()
        r = client.get("/api/waterfall/peaks", params={"min_snr_db": 20}).json()
        assert r["source"] == "waterfall"
        assert r["peaks"][0]["level_db"] == -55


def test_waterfall_websocket_requires_connection(ctx):
    client, *_ = ctx
    with client.websocket_connect("/api/waterfall") as ws:
        assert ws.receive_json()["type"] == "error"
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_json()
        assert e.value.code == 4409
    assert client.get("/api/waterfall").json()["code"] == "not_connected"


def test_still_listening_endpoint(ctx):
    from websdr_radio.sources.base import ReceiverLimit
    client, mgr, factory, _, _ = ctx
    assert client.post("/api/session/still-listening").json()["code"] == "not_connected"
    client.post("/api/session", json=START)
    assert client.post("/api/session/still-listening").status_code == 409  # 制限のない受信機
    factory.last.receiver_limit = ReceiverLimit("inactivity", 40)
    r = client.post("/api/session/still-listening")
    assert r.status_code == 200 and factory.last.acks == 1
    assert r.json()["receiver_limit"]["kind"] == "inactivity"


def test_connected_receiver_gets_star(ctx, tmp_path):
    client, mgr, factory, _, _ = ctx
    rows = client.get("/api/receivers", params={"q": "japan"}).json()["receivers"]
    assert not any(r["starred"] for r in rows)
    assert client.post("/api/session", json=START).status_code == 200
    favs = client.get("/api/favorites").json()["favorites"]
    assert [(f["host"], f["port"], f["name"], f["location"], f["connect_count"]) for f in favs] == [
        ("a.example", 8073, "Fake Kiwi", "Chiba, Japan", 1)  # 名前は受信機の /status から
    ]
    assert (tmp_path / "data" / "favorites.json").exists()  # 再起動しても残る
    rows = client.get("/api/receivers").json()["receivers"]
    assert rows[0]["host"] == "a.example" and rows[0]["starred"]  # ⭐は先頭
    assert [r["host"] for r in client.get("/api/receivers", params={"starred": True}).json()["receivers"]] == ["a.example"]


def test_failed_connection_gets_no_star(ctx):
    client, mgr, factory, _, _ = ctx
    factory.fail = ReceiverUnreachable("no answer")
    client.post("/api/session", json=START)
    assert client.get("/api/favorites").json()["favorites"] == []


def test_manual_star_and_unstar(ctx):
    client, *_ = ctx
    r = client.put("/api/favorites", json={"host": "c.example", "port": 8073})
    assert r.json()["name"] == "UK SDR" and r.json()["connect_count"] == 0
    assert client.get("/api/receivers", params={"starred": True}).json()["total"] == 1
    assert client.delete("/api/favorites", params={"host": "c.example", "port": 8073}).json() == {"removed": True}
    assert client.delete("/api/favorites", params={"host": "c.example", "port": 8073}).status_code == 404
