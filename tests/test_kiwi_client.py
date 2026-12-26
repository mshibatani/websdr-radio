import array
import asyncio
import socket

import pytest
from fakes import FakeKiwiServer, wait_until

from internet_radio.sources.base import (
    InvalidTuning,
    NoMultipleConnections,
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverDown,
    ReceiverUnreachable,
    TuneParams,
)
from internet_radio.sources.kiwi.client import KiwiClient

PARAMS = TuneParams.build(7074, "usb")


async def _collect(client: KiwiClient, n: int):
    frames = []
    async for frame in client.frames():
        frames.append(frame)
        if len(frames) >= n:
            break
    return frames


async def test_handshake_sends_expected_messages():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port, keepalive_interval=0.02)
        await client.connect(PARAMS)
        await wait_until(lambda: server.sent("SET keepalive"))
        await client.close()

    assert server.paths[0].endswith("/SND")
    assert server.received[0] == "SET auth t=kiwi p="
    assert server.sent("SET AR OK") == ["SET AR OK in=12000 out=44100"]
    assert server.sent("SET compression=1")  # R20
    assert server.sent("SET mod=") == ["SET mod=usb low_cut=300 high_cut=2700 freq=7074.000"]
    assert not server.sent("SET ident_user")  # R10: 既定は匿名
    assert client.sample_rate == pytest.approx(12001.135)
    assert "internet-radio" in server.headers[0].get("user-agent", "")
    # R21: 送るのは接続設定と keepalive だけ
    allowed = ("SET auth", "SET AR OK", "SET compression", "SET mod", "SET agc",
               "SET squelch", "SET genattn", "SET gen", "SET keepalive")
    assert all(m.startswith(allowed) for m in server.received)


async def test_ident_user_is_sent_when_configured():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port, ident_user="JA1XXX")
        await client.connect(PARAMS)
        await client.close()
    assert server.sent("SET ident_user") == ["SET ident_user=JA1XXX"]


@pytest.mark.parametrize("real_order", [True, False])
async def test_audio_starts_regardless_of_message_order(real_order):
    # 実機は sample_rate → audio_rate の順。どちらの順でも AR OK を返して音声が始まること
    async with FakeKiwiServer(real_order=real_order) as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        frames = await asyncio.wait_for(_collect(client, 2), 2)
        await client.close()
    assert len(frames) == 2
    assert server.sent("SET AR OK") == ["SET AR OK in=12000 out=44100"]


@pytest.mark.parametrize("compressed", [True, False])
async def test_frames_are_decoded_to_le_pcm(compressed):
    async with FakeKiwiServer(compressed=compressed) as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        frames = await _collect(client, 4)
        await client.close()

    assert frames[0].rssi_dbm == pytest.approx(-73.0)
    samples = array.array("h")
    samples.frombytes(b"".join(f.pcm for f in frames))
    assert len(samples) == 4 * 512
    original = server.sent_samples[: len(samples)]
    tolerance = 800 if compressed else 0
    assert max(abs(a - b) for a, b in zip(original[256:], samples[256:])) <= tolerance


async def test_tune_sends_mod_without_reconnecting():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        await client.tune(TuneParams.build(3573, "lsb"))
        await wait_until(lambda: len(server.sent("SET mod=")) == 2)
        await client.close()
    assert server.sent("SET mod=")[1] == "SET mod=lsb low_cut=-2700 high_cut=-300 freq=3573.000"
    assert len(server.paths) == 1


async def test_frequency_offset_and_bandwidth_are_respected():
    async with FakeKiwiServer(freq_offset_khz=7000, bandwidth_hz=1_000_000) as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(TuneParams.build(7074, "usb"))
        with pytest.raises(InvalidTuning):  # E4
            await client.tune(TuneParams.build(14074, "usb"))
        await client.close()
    assert server.sent("SET mod=") == ["SET mod=usb low_cut=300 high_cut=2700 freq=74.000"]


@pytest.mark.parametrize(
    "behavior, error",
    [("busy", ReceiverBusy), ("badp", ReceiverAuthRequired), ("down", ReceiverDown)],
)
async def test_refusals_raise(behavior, error):
    async with FakeKiwiServer(behavior=behavior) as server:
        client = KiwiClient("127.0.0.1", server.port)
        with pytest.raises(error):  # E1, E2
            await client.connect(PARAMS)


async def test_silent_receiver_times_out():
    async with FakeKiwiServer(behavior="silent") as server:
        client = KiwiClient("127.0.0.1", server.port, connect_timeout=0.2)
        with pytest.raises(ReceiverUnreachable):  # E3
            await client.connect(PARAMS)


async def test_connection_refused_is_unreachable():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = KiwiClient("127.0.0.1", port, connect_timeout=2)
    with pytest.raises(ReceiverUnreachable):
        await client.connect(PARAMS)


async def test_frames_end_when_receiver_disconnects():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)

        async def consume():
            count = 0
            async for _ in client.frames():
                count += 1
                if count == 2:
                    await server.kick()
            return count

        count = await asyncio.wait_for(consume(), 2)  # E10: 切られたら終わる
        await client.close()
    assert count >= 2


async def test_follows_http_redirect_from_proxy():
    """*.proxy.kiwisdr.com は http:// のアドレスへ 307 で転送してくる。"""
    from http import HTTPStatus

    from websockets.asyncio.server import serve

    async with FakeKiwiServer() as kiwi:
        def redirect(connection, request):
            response = connection.respond(HTTPStatus.TEMPORARY_REDIRECT, "")
            response.headers["Location"] = f"http://127.0.0.1:{kiwi.port}{request.path}"
            return response

        async def never(conn):  # 転送するだけなので呼ばれない
            pass

        async with serve(never, "127.0.0.1", 0, process_request=redirect) as proxy:
            proxy_port = proxy.sockets[0].getsockname()[1]
            client = KiwiClient("127.0.0.1", proxy_port)
            await client.connect(PARAMS)
            frames = await _collect(client, 1)
            await client.close()
    assert frames and kiwi.paths[0].endswith("/SND")


async def test_tune_after_close_raises_source_error():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        await client.close()
        with pytest.raises(ReceiverUnreachable):
            await client.tune(TuneParams.build(7000, "usb"))


# ---------------------------------------------------------------- ウォーターフォール

from internet_radio.sources.base import WaterfallUnavailable, WaterfallView  # noqa: E402

VIEW = WaterfallView(7, 7100.0, "med")


async def _collect_wf(client: KiwiClient, n: int):
    frames = []
    async for frame in client.waterfall_frames():
        frames.append(frame)
        if len(frames) >= n:
            break
    return frames


async def test_waterfall_opens_wf_first_with_same_timestamp():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        await client.connect(PARAMS)
        frames = await asyncio.wait_for(_collect_wf(client, 2), 2)
        audio = await asyncio.wait_for(_collect(client, 1), 2)
        await client.close()

    # ウォーターフォール付きの枠をもらうため W/F を先に開き、同じタイムスタンプで SND を開く
    assert server.paths[0].endswith("/W/F") and server.paths[1].endswith("/SND")
    assert server.paths[0].split("/")[1] == server.paths[1].split("/")[1]
    assert server.wf_received[0] == "SET auth t=kiwi p="
    assert server.wf_sent("SET zoom=") == ["SET zoom=7 cf=7100.000"]
    assert server.wf_sent("SET wf_speed=") == ["SET wf_speed=3"]
    assert server.wf_sent("SET wf_comp=1")
    assert audio
    f = frames[0]
    assert f.span_khz == pytest.approx(234.375)
    assert f.start_khz == pytest.approx(7100 - 234.375 / 2, abs=0.01)
    assert len(f.bins) == 1024
    # 校正値 wf_cal=-13 を足した値になる。ADPCM の誤差は数dB
    assert abs(f.bins[300] - (195 - 13)) <= 6
    assert abs(f.bins[100] - (135 - 13)) <= 6
    assert client.wf_fps == 13


async def test_waterfall_unavailable_does_not_open_audio():
    async with FakeKiwiServer(wf_available=False) as server:
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        with pytest.raises(WaterfallUnavailable):
            await client.connect(PARAMS)
    assert [p.rsplit("/", 1)[1] for p in server.paths] == ["F"]  # W/F だけ。SND は開かない


async def test_audio_only_client_does_not_open_waterfall():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        assert not client.has_waterfall
        await client.close()
    assert all(p.endswith("/SND") for p in server.paths)


async def test_waterfall_view_change_and_clamp():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW, keepalive_interval=0.05)
        await client.connect(PARAMS)
        view = await client.set_waterfall_view(WaterfallView(9, 14074.0, "fast"))
        assert view == WaterfallView(9, 14074.0, "fast")
        # 受信帯域の端からはみ出す中心は内側に寄せる
        view = await client.set_waterfall_view(WaterfallView(7, 10.0, "1hz"))
        assert view.center_khz == pytest.approx(234.375 / 2)
        await wait_until(lambda: len(server.wf_sent("SET zoom=")) == 3)
        await client.stop_waterfall()
        assert not client.has_waterfall
        with pytest.raises(WaterfallUnavailable):
            await client.set_waterfall_view(VIEW)
        # W/F の接続は閉じずに速度 0 にする（閉じると KiwiSDR は音声も理由なしで切る）。keepalive も続ける
        await wait_until(lambda: server.wf_sent("SET wf_speed=")[-1] == "SET wf_speed=0")
        kept = len(server.wf_sent("SET keepalive"))
        await wait_until(lambda: len(server.wf_sent("SET keepalive")) > kept)
        await client.close()
    assert server.wf_sent("SET zoom=")[1] == "SET zoom=9 cf=14074.000"
    assert server.wf_sent("SET wf_speed=")[-2] == "SET wf_speed=1"


async def test_nonstandard_waterfall_compression_is_turned_off():
    """圧縮の形式が標準と違う受信機。解凍するとでたらめな値になるので、圧縮なしで受け直す。"""
    async with FakeKiwiServer() as server:
        server.wf_odd = True
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        await client.connect(PARAMS)
        rows = client.waterfall_frames()
        for _ in range(3):
            f = await asyncio.wait_for(anext(rows), 2)
            assert len(f.bins) == 1024  # 読めない行は渡さない
            assert (f.bins[300], f.bins[100]) == (195 - 13, 135 - 13)
        await client.close()
    assert server.wf_sent("SET wf_comp=") == ["SET wf_comp=1", "SET wf_comp=0"]


async def test_unreadable_waterfall_is_given_up(monkeypatch):
    monkeypatch.setattr("internet_radio.sources.kiwi.client.WF_MAX_UNREADABLE", 3)
    async with FakeKiwiServer() as server:
        server.wf_odd, server.wf_plain_ok = True, False
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        await client.connect(PARAMS)
        with pytest.raises(WaterfallUnavailable, match="読めない形式"):
            await asyncio.wait_for(anext(client.waterfall_frames()), 2)
        assert client.waterfall_paused  # 送信を止めさせ、音声は続ける
        await wait_until(lambda: server.wf_sent("SET wf_speed=")[-1] == "SET wf_speed=0")
        await client.close()


async def test_silent_waterfall_refusal_times_out_quickly():
    # 実機では、ウォーターフォール付きの枠が空いていないとき何も返さないことがある
    async with FakeKiwiServer(wf_silent=True) as server:
        client = KiwiClient("127.0.0.1", server.port, waterfall=VIEW, waterfall_timeout=0.2)
        with pytest.raises(WaterfallUnavailable):
            await asyncio.wait_for(client.connect(PARAMS), 2)
    assert not any(p.endswith("/SND") for p in server.paths)


async def _kicked_reason(**kick) -> str | None:
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)

        async def consume():
            async for _ in client.frames():
                await server.kick(**kick)

        await asyncio.wait_for(consume(), 2)
        await client.close()
    return client.end_reason


async def test_remembers_inactivity_timeout_reason():
    reason = await _kicked_reason(msg="inactivity_timeout=30")
    assert "無操作" in reason and "30分" in reason


async def test_remembers_24h_limit_without_showing_ip():
    reason = await _kicked_reason(msg="ip_limit=60,203.0.113.5")
    assert "24時間に60分" in reason and "203.0.113.5" not in reason


async def test_remembers_admin_kick_text():
    reason = await _kicked_reason(msg="kiwi_kick=1,You%20were%20kicked!")
    assert "管理者" in reason and "You were kicked!" in reason


async def test_uses_websocket_close_reason_when_no_msg():
    reason = await _kicked_reason(close_reason="maintenance")
    assert "maintenance" in reason


async def test_own_close_leaves_no_reason():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port)
        await client.connect(PARAMS)
        await client.close()
    assert client.end_reason is None


async def test_reads_receiver_limit_and_acks_inactivity():
    async with FakeKiwiServer() as server:
        client = KiwiClient("127.0.0.1", server.port, keepalive_interval=0.05)
        await client.connect(PARAMS)

        async def read_until(pred):
            async for _ in client.frames():
                if pred():
                    return

        await asyncio.wait_for(read_until(lambda: client.receiver_limit is not None), 2)
        assert client.rx_chan == 2
        assert client.receiver_limit.kind == "inactivity"
        assert 295 <= client.receiver_limit.remaining_seconds <= 300
        assert not server.sent("SET inactivity_ack")  # 人が押すまでは送らない

        await client.ack_inactivity()
        await asyncio.wait_for(read_until(lambda: client.receiver_limit.remaining_seconds > 500), 2)
        assert len(server.sent("SET inactivity_ack")) == 1
        await client.close()


async def test_no_limit_when_receiver_has_none():
    async with FakeKiwiServer() as server:
        server.limit = (0, 0)
        client = KiwiClient("127.0.0.1", server.port, keepalive_interval=0.05)
        await client.connect(PARAMS)

        async def read_until_users():
            async for _ in client.frames():
                if server.sent("SET GET_USERS") and len(server.sent("SET GET_USERS")) >= 2:
                    return

        await asyncio.wait_for(read_until_users(), 2)
        assert client.receiver_limit is None
        await client.close()


async def test_each_client_uses_its_own_tstamp():
    # 同じ瞬間に作った接続でも URL のタイムスタンプは重ならない。
    # 重なると KiwiSDR は新しい W/F を今の SND と対にし、W/F を閉じたときに今の音声まで切ってしまう
    async with FakeKiwiServer() as server:
        old = KiwiClient("127.0.0.1", server.port)
        new = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        await old.connect(PARAMS)
        await new.connect(PARAMS)
        await new.close()
        await old.close()
    stamps = [p.split("/")[1] for p in server.paths]
    assert len(set(stamps)) == 2
    snd = {p.split("/")[1] for p in server.paths if p.endswith("/SND")}
    wf = {p.split("/")[1] for p in server.paths if p.endswith("/W/F")}
    assert len(snd) == 2 and wf <= snd and len(wf) == 1


async def test_attach_waterfall_pairs_with_current_connection():
    # 同じタイムスタンプで W/F を開き、今の音声の接続にウォーターフォールを付け足す。
    # 2本目の接続を禁止している受信機でも断られない
    async with FakeKiwiServer() as server:
        server.no_dup_ip = True
        client = KiwiClient("127.0.0.1", server.port, keepalive_interval=0.05)
        await client.connect(PARAMS)
        reader = asyncio.create_task(_collect(client, 10_000))  # 枠の番号は受信中の MSG で届く
        await wait_until(lambda: client.rx_chan == 2)
        assert not client.has_waterfall
        view = await client.attach_waterfall(VIEW)
        assert view == VIEW and client.has_waterfall
        snd, wf = server.paths
        assert snd.split("/")[1] == wf.split("/")[1] and wf.endswith("/W/F")
        await wait_until(lambda: server.wf_frames_sent > 0)
        reader.cancel()
        await client.close()


async def test_second_connection_is_refused_by_no_dup_receiver():
    async with FakeKiwiServer() as server:
        server.no_dup_ip = True
        first = KiwiClient("127.0.0.1", server.port)
        await first.connect(PARAMS)
        second = KiwiClient("127.0.0.1", server.port, waterfall=VIEW)
        with pytest.raises(NoMultipleConnections):
            await second.connect(PARAMS)
        await first.close()


async def test_failed_attach_keeps_audio_alive():
    # 付け足しが応答なしで失敗しても W/F を閉じない（閉じると受信機は音声まで切る）
    async with FakeKiwiServer(wf_silent=True) as server:
        server.kick_pair = True
        client = KiwiClient("127.0.0.1", server.port, waterfall_timeout=0.2, keepalive_interval=0.05)
        await client.connect(PARAMS)
        with pytest.raises(WaterfallUnavailable):
            await client.attach_waterfall(VIEW)
        assert client.waterfall_paused
        await asyncio.sleep(0.2)
        frames = await _collect(client, 2)  # 音声は続いている
        assert len(frames) == 2
        await client.close()
