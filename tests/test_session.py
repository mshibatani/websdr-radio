import asyncio
import io
import wave

import pytest
from fakes import FakeClock, FakeStatus, SourceFactory, status, wait_until

from websdr_radio.session import (
    Conflict,
    EndInfo,
    EndReason,
    NoAudio,
    NotConnected,
    SessionManager,
)
from websdr_radio.sources.base import (
    InvalidTuning,
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverDown,
)
from websdr_radio.sources.kiwi.station import kiwi_stations

PCM = b"\x01\x00" * 1200  # 0.1秒分


@pytest.fixture
def env(tmp_path):
    clock = FakeClock()
    factory = SourceFactory()
    st = FakeStatus(status(users=0, users_max=4))
    mgr = SessionManager(kiwi_stations(factory, st), tmp_path / "rec", clock=clock, tick=0.002)
    yield mgr, clock, factory, st


async def _start(mgr, host="h", **kw):
    args = dict(freq_khz=7074, mode="usb")
    args.update(kw)
    return await mgr.start(host, 8073, **args)


async def settle():
    """監視タスクが何回か回るのを待つ。"""
    await asyncio.sleep(0.03)


def _remaining_minutes(s):
    return round(s["remaining_seconds"] / 60)


# ---------------------------------------------------------------- 接続


async def test_start_and_status(env):
    mgr, _, factory, _ = env
    s = await _start(mgr)
    assert s["connected"]
    assert (s["freq_khz"], s["mode"], s["low_cut"], s["high_cut"]) == (7074, "usb", 300, 2700)
    assert s["receiver"]["name"] == "Fake Kiwi"
    assert s["receiver"]["users"] == 1  # 自分を含める
    assert factory.last.params.freq_khz == 7074
    await mgr.shutdown()


@pytest.mark.parametrize("users, users_max, minutes", [(0, 4, 60), (2, 4, 30), (3, 4, 10)])
async def test_time_limit_depends_on_free_slots(env, users, users_max, minutes):
    mgr, _, _, st = env
    st.value = status(users=users, users_max=users_max)
    assert _remaining_minutes(await _start(mgr)) == minutes  # R13
    await mgr.shutdown()


async def test_unknown_status_uses_safe_limit(env):
    mgr, _, factory, st = env
    st.value = OSError("no status")
    s = await _start(mgr)
    assert _remaining_minutes(s) == 10  # R13: わからないときは10分
    assert factory.created
    await mgr.shutdown()


async def test_requested_minutes_only_shorten(env):
    mgr, _, _, _ = env
    assert _remaining_minutes(await _start(mgr, max_minutes=5)) == 5  # R15
    await mgr.shutdown()


async def test_full_receiver_is_refused_without_connecting(env):
    mgr, _, factory, st = env
    st.value = status(users=4, users_max=4)
    with pytest.raises(ReceiverBusy):  # R12, E1
        await _start(mgr)
    assert not factory.created
    assert not mgr.connected


async def test_offline_receiver_is_refused(env):
    mgr, _, factory, st = env
    st.value = status(offline=True)
    with pytest.raises(ReceiverDown):
        await _start(mgr)
    assert not factory.created


async def test_out_of_band_frequency_is_refused(env):
    mgr, _, factory, st = env
    st.value = status(band=(1600, 30000))
    with pytest.raises(InvalidTuning):  # E4
        await _start(mgr, freq_khz=1000)
    assert not factory.created


async def test_connect_failure_is_reported(env):
    mgr, _, factory, _ = env
    factory.fail = ReceiverAuthRequired("password")
    with pytest.raises(ReceiverAuthRequired):  # E2
        await _start(mgr)
    assert factory.last.closed
    assert not mgr.connected


async def test_switching_receiver_closes_previous(env):
    mgr, _, factory, _ = env
    await _start(mgr, host="a")
    first = factory.last
    await _start(mgr, host="b")
    assert first.closed  # R11: 接続は1本だけ
    s = mgr.status()
    assert s["receiver"]["host"] == "b"
    assert s["last_end"]["reason"] == "switched"
    await mgr.shutdown()


async def test_busy_new_receiver_keeps_current_connection(env):
    mgr, _, factory, st = env
    await _start(mgr, host="a")
    st.value = status(users=4, users_max=4)
    with pytest.raises(ReceiverBusy):
        await _start(mgr, host="b")
    assert mgr.status()["receiver"]["host"] == "a"
    assert not factory.last.closed
    await mgr.shutdown()


async def test_user_stop(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    s = await mgr.stop()
    assert not s["connected"]
    assert s["last_end"]["reason"] == "user"
    assert factory.last.closed
    with pytest.raises(NotConnected):  # E5
        await mgr.stop()


# ---------------------------------------------------------------- 節度ルールの監視


async def test_time_limit_disconnects(env):
    mgr, clock, factory, _ = env
    await _start(mgr, max_minutes=3)
    mgr.add_listener()  # 無人切断にならないように
    clock.advance(minutes=2, seconds=59)
    await settle()
    assert mgr.connected
    clock.advance(seconds=1)
    await wait_until(lambda: not mgr.connected)  # R16
    assert mgr.status()["last_end"]["reason"] == "time_limit"
    assert factory.last.closed


async def test_crowding_shrinks_deadline_but_never_extends(env):
    mgr, clock, _, st = env
    await _start(mgr)  # 0/4 → 60分
    mgr.add_listener()
    st.value = status(users=4, users_max=4)  # 満室になった（自分を含む）
    clock.advance(minutes=1)
    await wait_until(lambda: _remaining_minutes(mgr.status()) == 10)  # R14
    st.value = status(users=1, users_max=8)  # 空いても延長しない
    clock.advance(minutes=1)
    calls = st.calls
    await wait_until(lambda: st.calls > calls)
    assert _remaining_minutes(mgr.status()) == 9
    await mgr.shutdown()


async def test_status_check_failure_keeps_deadline(env):
    mgr, clock, _, st = env
    await _start(mgr)
    mgr.add_listener()
    st.value = OSError("timeout")
    clock.advance(minutes=1)
    calls = st.calls
    await wait_until(lambda: st.calls > calls)
    assert mgr.connected  # E8: 失敗だけで切断しない
    assert _remaining_minutes(mgr.status()) == 59
    await mgr.shutdown()


async def test_status_checked_once_per_minute(env):
    mgr, clock, _, st = env
    await _start(mgr)
    mgr.add_listener()
    assert st.calls == 1
    clock.advance(seconds=30)
    await settle()
    await settle()
    assert st.calls == 1
    clock.advance(seconds=30)
    await wait_until(lambda: st.calls == 2)
    await mgr.shutdown()


async def test_idle_disconnects_after_two_minutes(env):
    mgr, clock, _, _ = env
    await _start(mgr)
    clock.advance(minutes=1, seconds=59)
    await settle()
    assert mgr.connected
    clock.advance(seconds=1)
    await wait_until(lambda: not mgr.connected)  # R17
    assert mgr.status()["last_end"]["reason"] == "idle"


async def test_api_activity_resets_idle_timer(env):
    mgr, clock, _, _ = env
    await _start(mgr)
    clock.advance(minutes=1, seconds=50)
    mgr.touch()
    clock.advance(minutes=1, seconds=50)
    await settle()
    assert mgr.connected
    clock.advance(seconds=10)
    await wait_until(lambda: not mgr.connected)


async def test_listener_and_recording_prevent_idle(env):
    mgr, clock, _, _ = env
    await _start(mgr)
    listener = mgr.add_listener()
    clock.advance(minutes=10)
    await settle()
    assert mgr.connected
    mgr.start_recording()
    mgr.remove_listener(listener)  # 最後の聴取者が去った時点から数える
    clock.advance(minutes=10)
    await settle()
    assert mgr.connected
    mgr.stop_recording()
    clock.advance(minutes=2)
    await wait_until(lambda: not mgr.connected)


async def test_remote_disconnect_does_not_reconnect(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    factory.last.kick()
    await wait_until(lambda: not mgr.connected)
    assert mgr.status()["last_end"]["reason"] == "remote_disconnect"  # E10
    assert len(factory.created) == 1  # R19


async def test_remote_disconnect_reports_receiver_reason(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    factory.last.kick("受信機の無操作時間の制限（30分間 周波数を変えないと切断）で切断されました")
    await wait_until(lambda: not mgr.connected)
    assert "無操作" in mgr.status()["last_end"]["detail"]


async def test_source_error_ends_with_error(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    factory.last._queue.put_nowait(RuntimeError("broken frame"))
    await wait_until(lambda: not mgr.connected)
    end = mgr.status()["last_end"]
    assert end["reason"] == "error"
    assert "broken frame" in end["detail"]


# ---------------------------------------------------------------- チューニング


async def test_tune_keeps_passband_unless_mode_changes(env):
    mgr, _, factory, _ = env
    await _start(mgr, low_cut=500, high_cut=2000)
    s = await mgr.tune(freq_khz=7080)
    assert (s["freq_khz"], s["low_cut"], s["high_cut"]) == (7080, 500, 2000)
    s = await mgr.tune(mode="cw")
    assert (s["mode"], s["low_cut"], s["high_cut"]) == ("cw", 300, 700)
    assert len(factory.last.tuned) == 2
    assert len(factory.created) == 1  # R7: 再接続しない
    await mgr.shutdown()


async def test_tune_checks_band(env):
    mgr, _, _, st = env
    st.value = status(band=(1600, 30000))
    await _start(mgr)
    with pytest.raises(InvalidTuning):
        await mgr.tune(freq_khz=1000)
    await mgr.shutdown()


async def test_tune_racing_with_stop_reports_not_connected(env):
    # 切断と同時の周波数変更は「接続していない」になる（内部エラーにしない）
    mgr, _, factory, _ = env
    await _start(mgr)
    factory.last.tune_gate = asyncio.Event()
    task = asyncio.create_task(mgr.tune(freq_khz=7080))
    await settle()
    await mgr.stop()
    factory.last.tune_gate.set()
    with pytest.raises(NotConnected):
        await task


async def test_tune_requires_connection(env):
    mgr, _, _, _ = env
    with pytest.raises(NotConnected):
        await mgr.tune(freq_khz=7000)


# ---------------------------------------------------------------- 音声の取り出し


async def test_listeners_receive_frames_and_end(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    a, b = mgr.add_listener(), mgr.add_listener()
    factory.last.feed(PCM)
    await wait_until(lambda: a.queue.qsize() == 1 and b.queue.qsize() == 1)
    frame = await a.queue.get()
    assert (frame.pcm, frame.rssi_dbm) == (PCM, -80.0)  # 音声とSメーター値を一緒に受け取る
    assert mgr.status()["rssi_dbm"] == -80.0
    await mgr.stop()
    await wait_until(lambda: a.queue.qsize() == 1)
    end = await a.queue.get()
    assert isinstance(end, EndInfo) and end.reason == EndReason.USER


async def test_slow_listener_drops_old_frames(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    slow = mgr.add_listener()
    for i in range(100):
        factory.last.feed(bytes([i, 0]))
    await wait_until(lambda: slow.dropped == 100 - 64)  # E11
    assert (await slow.queue.get()).pcm == bytes([100 - 64, 0])
    await mgr.shutdown()


async def test_snapshot(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    with pytest.raises(NoAudio):  # E6
        mgr.snapshot(5)
    for _ in range(3):
        factory.last.feed(PCM)
    await wait_until(lambda: len(mgr._session.ring) == 3 * len(PCM))
    with wave.open(io.BytesIO(mgr.snapshot(60))) as w:
        assert w.getnframes() == 3600  # あるだけ返す
        assert w.getframerate() == 12000
    with wave.open(io.BytesIO(mgr.snapshot(0.1))) as w:
        assert w.getnframes() == 1200
    await mgr.shutdown()
    with pytest.raises(NotConnected):
        mgr.snapshot(5)


async def test_recording(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    info = mgr.start_recording()
    with pytest.raises(Conflict):  # E9
        mgr.start_recording()
    factory.last.feed(PCM)
    await wait_until(lambda: mgr.status()["recording"]["bytes"] == len(PCM))
    assert mgr.list_recordings()[0]["recording"]
    done = mgr.stop_recording()
    assert done["name"] == info["name"]
    assert done["seconds"] == 0.1
    with pytest.raises(Conflict):
        mgr.stop_recording()
    path = mgr.recording_path(info["name"])
    with wave.open(str(path)) as w:
        assert w.getnframes() == 1200
    assert mgr.recording_path("../secret.wav") is None
    assert mgr.recording_path("missing.wav") is None
    await mgr.shutdown()


async def test_recording_stops_when_session_ends(env):
    mgr, _, factory, _ = env
    await _start(mgr)
    info = mgr.start_recording()
    factory.last.feed(PCM)
    await wait_until(lambda: mgr.status()["recording"]["bytes"] > 0)
    factory.last.kick()
    await wait_until(lambda: not mgr.connected)
    with wave.open(str(mgr.recording_path(info["name"]))) as w:  # R24
        assert w.getnframes() == 1200
    assert not mgr.list_recordings()[0]["recording"]


async def test_recording_requires_connection(env):
    mgr, _, _, _ = env
    with pytest.raises(NotConnected):
        mgr.start_recording()
    with pytest.raises(NotConnected):
        mgr.add_listener()
    assert mgr.list_recordings() == []


async def test_recording_names_are_unique(env):
    mgr, _, _, _ = env
    await _start(mgr)
    a = mgr.start_recording()["name"]
    mgr.stop_recording()
    b = mgr.start_recording()["name"]
    mgr.stop_recording()
    assert a != b
    assert a.endswith("_h_7074.0kHz_usb.wav")
    await mgr.shutdown()


async def test_shutdown_records_reason(env):
    mgr, clock, _, _ = env
    await _start(mgr)
    clock.advance(seconds=1)
    await mgr.shutdown()
    assert mgr.status()["last_end"]["reason"] == "shutdown"
    assert mgr.status()["last_end"]["at"] == clock.now.isoformat()


async def test_status_shows_receiver_limit_and_ack(env):
    from websdr_radio.sources.base import ReceiverLimit
    mgr, _, factory, _ = env
    await _start(mgr)
    assert mgr.status()["receiver_limit"] is None
    factory.last.receiver_limit = ReceiverLimit("inactivity", 50)
    assert mgr.status()["receiver_limit"] == {"kind": "inactivity", "remaining_seconds": 50, "can_extend": True}
    await mgr.ack_inactivity()
    assert factory.last.acks == 1


async def test_24h_limit_cannot_be_extended(env):
    from websdr_radio.sources.base import ReceiverLimit
    from websdr_radio.session import Conflict
    mgr, _, factory, _ = env
    await _start(mgr)
    factory.last.receiver_limit = ReceiverLimit("24h", 50)
    assert mgr.status()["receiver_limit"]["can_extend"] is False
    with pytest.raises(Conflict):
        await mgr.ack_inactivity()
    assert factory.last.acks == 0
