import asyncio

import numpy as np
import pytest
from fakes import FakeClock, FakeStatus, SourceFactory, status, wait_until

from websdr_radio import waterfall as wfcalc
from websdr_radio.session import EndInfo, NoAudio, NotConnected, SessionManager
from websdr_radio.sources.base import (
    InvalidTuning,
    NoMultipleConnections,
    ReceiverUnreachable,
    TuneParams,
    WaterfallFrame,
    WaterfallUnavailable,
    WaterfallView,
)
from websdr_radio.sources.kiwi.station import NO_DUP_DETAIL, kiwi_stations

# ---------------------------------------------------------------- 計算


def test_default_view_fits_a_band():
    v = wfcalc.default_view(TuneParams.build(7074, "usb"), 30000)
    assert (v.zoom, v.center_khz, v.speed) == (7, 7075.5, "med")  # USB 300〜2700Hz の中央
    assert wfcalc.default_view(TuneParams.build(7074, "lsb"), 30000).center_khz == 7072.5
    assert wfcalc.view_span_khz(v, 30000) == pytest.approx(234.375)


def test_find_peaks_groups_runs_and_sorts_by_snr():
    values = np.full(100, -120.0)
    values[10:13] = [-90, -80, -95]
    values[50] = -100
    r = wfcalc.find_peaks(values, start_khz=7000, span_khz=100, min_snr_db=10)
    assert r["noise_db"] == -120
    assert [p["freq_khz"] for p in r["peaks"]] == [7011.5, 7050.5]
    assert r["peaks"][0]["width_khz"] == 3.0
    assert r["peaks"][0]["snr_db"] == 40
    assert wfcalc.find_peaks(values, 7000, 100, min_snr_db=30)["peaks"][0]["freq_khz"] == 7011.5
    assert wfcalc.find_peaks(np.array([]), 0, 1)["peaks"] == []


def test_waterfall_peaks_uses_dbm():
    bins = bytearray([135] * 1024)
    bins[512] = 195
    r = wfcalc.waterfall_peaks(WaterfallFrame(7000, 102.4, bytes(bins)), 10, 5)
    assert r["unit"] == "dBm" and r["noise_db"] == -120
    assert r["peaks"][0]["freq_khz"] == pytest.approx(7051.25, abs=0.01)
    assert r["peaks"][0]["level_db"] == -60


def _tone(freq_hz, rate=12000, seconds=1.0, amp=8000):
    n = int(rate * seconds)
    x = (amp * np.sin(2 * np.pi * freq_hz * np.arange(n) / rate)).astype("<i2")
    noise = np.random.default_rng(0).normal(0, 30, n).astype("<i2")
    return (x + noise).astype("<i2").tobytes()


@pytest.mark.parametrize(
    "mode, low, high, expected",
    [("usb", 300, 2700, 7075.0), ("lsb", -2700, -300, 7073.0), ("cw", 300, 1500, 7074.1)],
)
def test_audio_peaks_maps_to_rf(mode, low, high, expected):
    # CW では 7074 が信号の周波数で、ダイヤルはパスバンド中央（0.9 kHz）だけ下の 7073.1
    params = TuneParams.build(7074, mode, low, high)
    r = wfcalc.audio_peaks(_tone(1000), 12000, params, 20, 3)
    assert r["unit"] == "dB"
    top = r["peaks"][0]
    assert top["audio_hz"] == pytest.approx(1000, abs=10)
    assert top["freq_khz"] == pytest.approx(expected, abs=0.01)


# ---------------------------------------------------------------- セッション

PCM = b"\x01\x00" * 1200


@pytest.fixture
def env(tmp_path):
    clock = FakeClock()
    factory = SourceFactory()
    st = FakeStatus(status(users=0, users_max=8))
    mgr = SessionManager(kiwi_stations(factory, st), tmp_path / "rec", clock=clock, tick=0.002, waterfall_grace=0.02)
    yield mgr, clock, factory


async def _start(mgr):
    return await mgr.start("h", 8073, freq_khz=7074, mode="usb")


async def next_mode(listener):
    """pending を読み飛ばして、次の方式の知らせを返す。"""
    while True:
        item = await asyncio.wait_for(listener.queue.get(), 2)
        if isinstance(item, dict) and item["mode"] != "pending":
            return item


async def open_wf(mgr):
    """ウォーターフォールを開き、方式が決まるまで待つ。"""
    listener = await mgr.open_waterfall()
    event = await next_mode(listener)
    return listener, event


async def test_opening_waterfall_moves_to_waterfall_slot(env):
    mgr, _, factory = env
    await _start(mgr)
    deadline = mgr.status()["ends_at"]
    audio = mgr.add_listener()
    wf = await mgr.open_waterfall()
    pending = await wf.queue.get()
    assert pending["mode"] == "pending"  # 枠の確保中はすぐに知らせる
    event = await next_mode(wf)

    assert len(factory.created) == 2
    old, new = factory.created
    assert new.waterfall == WaterfallView(7, 7075.5, "med")
    assert old.closed and not new.closed
    assert mgr.status()["waterfall"]["mode"] == "wide"
    assert mgr.status()["ends_at"] == deadline  # 時間上限は引き継ぐ
    assert event["type"] == "mode" and event["mode"] == "wide"
    assert event["view"]["span_khz"] == pytest.approx(234.375)

    new.feed_wf(b"\x80" * 1024)
    frame = await wf.queue.get()
    assert isinstance(frame, WaterfallFrame)
    new.feed(PCM)  # 新しい接続の音声も聴取者に届く
    await wait_until(lambda: audio.queue.qsize() > 0)
    await mgr.shutdown()


async def test_waterfall_unavailable_falls_back_to_audio(env):
    mgr, _, factory = env
    await _start(mgr)
    factory.wf_fail = WaterfallUnavailable("busy")
    wf, event = await open_wf(mgr)
    assert event["mode"] == "audio" and event["detail"] == "busy"
    assert len(factory.created) == 2 and factory.created[1].closed
    assert not factory.created[0].closed  # 今の接続はそのまま
    await mgr.shutdown()


async def test_closing_waterfall_releases_slot_after_grace(env):
    mgr, _, factory = env
    await _start(mgr)
    wf, _ = await open_wf(mgr)
    mgr.close_waterfall(wf)
    await wait_until(lambda: len(factory.created) == 3)
    await wait_until(lambda: mgr.status()["waterfall"]["mode"] == "off")
    assert factory.created[1].closed  # ウォーターフォール付きの枠を手放した
    assert factory.created[2].waterfall is None
    assert mgr.connected
    await mgr.shutdown()


async def test_reopening_within_grace_keeps_slot(env):
    mgr, _, factory = env
    await _start(mgr)
    wf, _ = await open_wf(mgr)
    mgr.close_waterfall(wf)
    await mgr.open_waterfall()  # 再読み込みなど
    await asyncio.sleep(0.05)
    assert len(factory.created) == 2
    assert mgr.status()["waterfall"]["mode"] == "wide"
    await mgr.shutdown()


async def test_release_failure_stops_only_waterfall(env):
    mgr, _, factory = env
    await _start(mgr)
    wf, _ = await open_wf(mgr)
    factory.fail = ReceiverUnreachable("full")
    mgr.close_waterfall(wf)
    await wait_until(lambda: mgr.status()["waterfall"]["mode"] == "off")
    assert factory.created[1].waterfall_stopped
    assert not factory.created[1].closed  # 音声はその枠のまま続ける
    await mgr.shutdown()


async def test_receiver_dropping_waterfall_falls_back(env):
    mgr, _, factory = env
    await _start(mgr)
    wf, _ = await open_wf(mgr)
    factory.created[1].drop_wf()
    event = await next_mode(wf)
    assert event["mode"] == "audio"
    assert mgr.connected
    await mgr.shutdown()


async def test_view_changes_and_follow_tuning(env):
    mgr, _, factory = env
    await _start(mgr)
    await open_wf(mgr)
    src = factory.created[1]
    s = await mgr.set_waterfall_view(zoom=9, speed="fast")
    assert s["view"]["zoom"] == 9 and s["view"]["speed"] == "fast"
    assert src.views[-1] == WaterfallView(9, 7075.5, "fast")
    with pytest.raises(InvalidTuning):
        await mgr.set_waterfall_view(speed="turbo")
    await mgr.tune(freq_khz=7080)  # 左右の中央を常に聞いている周波数にする
    assert src.views[-1] == WaterfallView(9, 7081.5, "fast")
    await mgr.tune(freq_khz=7200)
    assert src.views[-1].center_khz == 7201.5
    n = len(src.views)
    await mgr.tune(mode="lsb")  # LSB ではパスバンドがダイヤルの下なので中心が移る
    assert src.views[-1].center_khz == 7198.5
    n = len(src.views)
    await mgr.tune(mode="lsb")  # 変わらなければ送り直さない
    assert len(src.views) == n
    await mgr.shutdown()


async def test_view_is_remembered_when_off(env):
    mgr, _, factory = env
    await _start(mgr)
    s = await mgr.set_waterfall_view(zoom=5, center_khz=7100)
    assert s["mode"] == "off" and s["view"]["zoom"] == 5
    await open_wf(mgr)
    assert factory.created[1].waterfall == WaterfallView(5, 7100, "med")
    await mgr.shutdown()


async def test_peaks_from_waterfall_and_audio(env):
    mgr, _, factory = env
    await _start(mgr)
    with pytest.raises(NoAudio):
        mgr.waterfall_peaks()
    factory.created[0].feed(_tone(1500))
    await wait_until(lambda: len(mgr._session.ring) > 0)
    r = mgr.waterfall_peaks(min_snr_db=20)
    assert r["source"] == "audio"
    assert r["peaks"][0]["freq_khz"] == pytest.approx(7075.5, abs=0.01)

    wf, _ = await open_wf(mgr)
    bins = bytearray([135] * 1024)
    bins[600] = 200
    factory.created[1].feed_wf(bytes(bins), start_khz=7000, span_khz=102.4)
    await wait_until(lambda: mgr._session.wf_last is not None)
    r = mgr.waterfall_peaks()
    assert r["source"] == "waterfall"
    assert r["peaks"][0]["freq_khz"] == pytest.approx(7060.05, abs=0.01)
    mgr.close_waterfall(wf)
    await mgr.shutdown()


async def test_waterfall_viewer_prevents_idle_and_gets_end(env):
    mgr, clock, _ = env
    await _start(mgr)
    wf, _ = await open_wf(mgr)
    clock.advance(minutes=5)
    await asyncio.sleep(0.03)
    assert mgr.connected  # ウォーターフォールを見ている人がいれば無人ではない
    await mgr.stop()
    end = await wf.queue.get()
    assert isinstance(end, EndInfo)


async def test_waterfall_requires_connection(env):
    mgr, _, _ = env
    with pytest.raises(NotConnected):
        await mgr.open_waterfall()
    with pytest.raises(NotConnected):
        mgr.waterfall_peaks()


async def test_closing_while_pending_cancels_waterfall(env):
    mgr, _, factory = env
    await _start(mgr)
    wf = await mgr.open_waterfall()
    mgr.close_waterfall(wf)  # 確保中に閉じた
    await wait_until(lambda: mgr.status()["waterfall"]["mode"] in ("off",))
    await asyncio.sleep(0.05)
    assert mgr.status()["waterfall"]["mode"] == "off"
    # 確保できていた場合も、最後は音声だけの枠に戻っている
    assert factory.created[-1].waterfall is None or factory.created[-1].closed
    await mgr.shutdown()


async def test_view_center_follows_tuning_while_off(env):
    mgr, _, factory = env
    await _start(mgr)
    await mgr.set_waterfall_view(zoom=5)
    await mgr.tune(freq_khz=7150)
    await open_wf(mgr)
    assert factory.created[1].waterfall.center_khz == 7151.5
    await mgr.shutdown()


async def test_full_waterfall_slots_are_not_tried(env):
    mgr, _, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    factory.last.busy_channels = frozenset({0, 1, 2, 5})  # ウォーターフォール枠 0〜2 が使用中
    listener = await mgr.open_waterfall()
    event = await asyncio.wait_for(listener.queue.get(), 2)
    assert event["mode"] == "audio"  # pending を経ずにすぐ「表示できない」
    assert event["slots"] == {"auto_retry": True, "wf_total": 3, "wf_used": 3, "users": 4, "users_max": 8}
    assert "3枠すべて使用中" in event["detail"]
    assert len(factory.created) == 1  # 受信機に枠を取りに行っていない
    await mgr.shutdown()


async def test_retries_when_a_waterfall_slot_frees(env):
    mgr, clock, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    first = factory.last
    first.busy_channels = frozenset({0, 1, 2})
    listener = await mgr.open_waterfall()
    assert (await asyncio.wait_for(listener.queue.get(), 2))["mode"] == "audio"
    first.busy_channels = frozenset({0, 2})  # 1つ空いた
    event = await next_mode(listener)  # すぐに取りに行く（まだ一度も取りに行っていないため）
    assert event["mode"] == "wide" and factory.created[-1].waterfall is not None
    await mgr.shutdown()


async def test_auto_retry_waits_a_minute_between_tries(env):
    mgr, clock, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    factory.wf_fail = WaterfallUnavailable("ウォーターフォール付きの枠が空いていません")
    factory.last.busy_channels = frozenset({0})  # 一覧上は空いているが、取りに行くと断られる
    listener, event = await open_wf(mgr)
    assert event["mode"] == "audio"
    tries = len(factory.created)
    await asyncio.sleep(0.05)
    assert len(factory.created) == tries  # 1分たつまで取りに行かない
    clock.advance(minutes=1)
    await wait_until(lambda: len(factory.created) > tries)
    await mgr.shutdown()


async def test_manual_retry(env):
    mgr, _, factory = env
    await _start(mgr)
    factory.wf_fail = WaterfallUnavailable("ウォーターフォール付きの枠が空いていません")
    listener, event = await open_wf(mgr)
    assert event["mode"] == "audio"
    factory.wf_fail = None
    mgr.retry_waterfall()
    assert (await next_mode(listener))["mode"] == "wide"
    await mgr.shutdown()


def test_cw_listen_center_is_the_signal_frequency():
    # CW の周波数は信号そのもの。ウォーターフォールの中央もそこ
    assert wfcalc.listen_center_khz(TuneParams.build(7010, "cw")) == pytest.approx(7010)


# ---------------------------------------------------------------- 今の接続への付け足し・複数接続の禁止


async def test_attaches_waterfall_to_current_connection_when_channel_can(env):
    # 今の枠（1番）がウォーターフォールを使える枠（0〜2番）なら、2本目の接続を開かずに付け足す
    mgr, _, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    src = factory.last
    src.rx_chan = 1
    src.busy_channels = frozenset({0, 1, 2})  # 自分の枠も数に入っているので「満室」に見えるが、付け足せる
    listener, event = await open_wf(mgr)
    assert event["mode"] == "wide"
    assert len(factory.created) == 1 and src.attached == 1
    src.feed_wf(b"\x80" * 1024)
    assert isinstance(await asyncio.wait_for(listener.queue.get(), 2), WaterfallFrame)
    await mgr.shutdown()


async def test_attach_failure_is_not_retried_automatically(env):
    mgr, clock, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    src = factory.last
    src.rx_chan = 0
    src.busy_channels = frozenset({0})
    src.attach_fail = WaterfallUnavailable("ウォーターフォールを付け足せませんでした（受信機の応答なし）")
    listener, event = await open_wf(mgr)
    assert event["mode"] == "audio" and "付け足せません" in event["detail"]
    assert event["slots"]["auto_retry"] is False
    clock.advance(minutes=2)
    await asyncio.sleep(0.05)
    assert len(factory.created) == 1  # 2本目の接続も開かない
    src.attach_fail = None
    mgr.retry_waterfall()  # 人が押せば付け足し直す
    assert (await next_mode(listener))["mode"] == "wide"
    await mgr.shutdown()


async def test_no_multiple_connections_stops_trying(env):
    # 2本目の接続を禁止している受信機（badp=5）には、自動で取りに行かない
    mgr, clock, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    factory.last.rx_chan = 5  # ウォーターフォールを使えない枠
    factory.last.busy_channels = frozenset({5})
    factory.wf_fail = NoMultipleConnections("この受信機は、同じIPアドレスからの複数の接続を禁止しています")
    listener, event = await open_wf(mgr)
    assert event["mode"] == "audio" and event["detail"] == NO_DUP_DETAIL
    assert event["slots"]["auto_retry"] is False
    tries = len(factory.created)
    clock.advance(minutes=2)
    await asyncio.sleep(0.05)
    mgr.retry_waterfall()  # 押しても、断られるとわかっているので受信機には取りに行かない
    await asyncio.sleep(0.05)
    assert len(factory.created) == tries
    assert mgr.status()["waterfall"]["detail"] == NO_DUP_DETAIL
    await mgr.shutdown()


async def test_release_on_no_dup_receiver_pauses_instead_of_swapping(env):
    mgr, _, factory = env
    await _start(mgr)
    mgr.set_waterfall_slots(3)
    src = factory.last
    src.rx_chan = 1
    listener, _ = await open_wf(mgr)
    mgr._session.station.no_dup = True
    mgr.close_waterfall(listener)
    await wait_until(lambda: mgr.status()["waterfall"]["mode"] == "off")
    assert len(factory.created) == 1 and src.waterfall_stopped and not src.closed
    listener, event = await open_wf(mgr)  # 開き直すと、止めてあったウォーターフォールを再開する
    assert event["mode"] == "wide" and src.attached == 2 and len(factory.created) == 1
    await mgr.shutdown()


async def test_unreadable_waterfall_shows_the_reason(env):
    mgr, *_ = env
    await _start(mgr)
    listener, event = await open_wf(mgr)
    assert event["mode"] == "wide"

    async def unreadable():
        raise WaterfallUnavailable("読めない形式です")
        yield

    session = mgr._session
    session.source.waterfall_frames = unreadable
    await mgr._wf_reader(session)
    event = await next_mode(listener)
    assert (event["mode"], event["detail"]) == ("audio", "読めない形式です")
    assert mgr.connected
