import asyncio
import struct

import pytest
from fake_icom import FakeIcom

from rig_link import IcomReceiver, RigBusy, RigLoginRefused, RigUnreachable, icom_lan
from rig_link.icom_lan import ALLOWED, _Stream, meter_dbm, parse_scope, scramble, width_hz


@pytest.fixture
async def radio():
    async with FakeIcom() as r:
        yield r


@pytest.fixture
async def rig(radio):
    receiver = IcomReceiver("127.0.0.1", "user", "secret", radio.port)
    await receiver.connect()
    yield receiver
    await receiver.close()


async def until(cond, seconds=3.0):
    async with asyncio.timeout(seconds):
        while not cond():
            await asyncio.sleep(0.01)


async def take(stream, n):
    out = []
    async with asyncio.timeout(3):
        async for item in stream:
            out.append(item)
            if len(out) == n:
                return out
    return out


async def test_connects_and_reads_the_dial(radio, rig):
    assert rig.name == "IC-705"
    d = rig.dial
    assert (d.freq_khz, d.mode, d.width_hz, d.pitch_hz) == (7014.0, "CW", 500, 600)
    assert radio.login[0x40:0x44] == scramble("user") and radio.login[0x50:0x56] == scramble("secret")
    await until(lambda: rig.meter_dbm is not None)
    assert rig.meter_dbm == -73


async def test_cannot_transmit(radio, rig):
    """送信音声は使わないと伝え、送信の命令はどこから呼んでも送れない。"""
    assert radio.tx_enable == 0
    # 1C 00 01=PTT、17=CW文の送出、05=周波数の設定、1C 01=チューナー
    for body in ("1c0001", "1c00", "17414141", "050000100700", "1c0102", "0603", "16 47 01"):
        with pytest.raises(ValueError):
            rig._send_civ(bytes.fromhex(body))
    assert all(c[0] in (0x03, 0x04, 0x14, 0x15, 0x1A, 0x27) for c in ALLOWED)
    await rig.scope_on()
    await asyncio.sleep(0.5)
    assert {bytes.fromhex(c) for c in radio.civ_seen} <= ALLOWED
    assert radio.sound_seen == []


async def test_follows_the_dial(radio, rig):
    radio.freq_khz, radio.mode, radio.filter = 144120.5, 0x01, 0x20
    await until(lambda: rig.dial.freq_khz == 144120.5 and rig.dial.width_hz == 1600)
    assert rig.dial.mode == "USB"
    radio.answer(b"\x00" + radio.bcd(7030.0), to=0x00)  # 尋ねなくても届く知らせ
    await until(lambda: rig.dial.freq_khz == 7030.0)


async def test_audio_in_order_with_a_resend(radio, rig):
    for i in range(1, 6):
        radio.play(i, lose=i == 3)
    got = await take(rig.audio(), 5)
    assert [struct.unpack_from("<h", p)[0] for p in got] == [1, 2, 3, 4, 5]
    assert rig.lost_packets == 0


async def test_lost_audio_becomes_silence_of_the_same_length(radio, rig):
    radio.resends = False
    for i in range(1, 6):
        radio.play(i, lose=i == 3)
    got = await take(rig.audio(), 5)
    assert [struct.unpack_from("<h", p)[0] for p in got] == [1, 2, 0, 4, 5]
    assert {len(p) for p in got} == {640} and rig.lost_packets == 1


async def test_scope_is_switched_on_and_put_back(radio, rig):
    radio.switches[0x10] = 1  # 表示はもともとオン。波形の出力だけオフ
    await rig.scope_on()
    assert radio.switches == {0x10: 1, 0x11: 1}
    radio.wave(7014.0, 5.0, bytes(range(100)))
    radio.wave(7014.0, 5.0, bytes(5), out=1)  # 範囲外は使わない
    radio.wave(7000.0, 7200.0, b"\x05" * 10, mode=1)
    a, b = await take(rig.scope(), 2)
    assert (a.start_khz, a.span_khz, a.levels) == (7009.0, 10.0, bytes(range(100)))
    assert (b.start_khz, b.span_khz) == (7000.0, 200.0)
    await rig.scope_off()
    assert radio.switches == {0x10: 1, 0x11: 0}
    await rig.scope_on()
    await rig.close()  # 閉じるときも戻す
    assert radio.switches == {0x10: 1, 0x11: 0}


async def test_close_tells_the_radio(radio, rig):
    await rig.close()
    await asyncio.sleep(0.05)
    assert radio.tokens == [2, 1]
    assert radio.ctrl.disconnected and radio.civ.disconnected and radio.sound.disconnected
    assert rig.end_reason is None


@pytest.mark.parametrize("error, kind", [(0xFEFFFFFF, RigLoginRefused), (0xFFFFFFFF, RigBusy)])
async def test_login_refused(radio, error, kind):
    radio.login_error = error
    receiver = IcomReceiver("127.0.0.1", "user", "secret", radio.port)
    with pytest.raises(kind) as e:
        await receiver.connect()
    assert "secret" not in str(e.value)
    await asyncio.sleep(0.05)
    assert radio.ctrl.disconnected


async def test_used_by_another_machine(radio):
    radio.status_error = 0xFDFFFFFF
    with pytest.raises(RigBusy):
        await IcomReceiver("127.0.0.1", "user", "secret", radio.port).connect()
    await asyncio.sleep(0.05)
    assert radio.tokens == [2, 1]  # 借りた札を返す


async def test_no_answer(radio):
    radio.silent = True
    with pytest.raises(RigUnreachable):
        await IcomReceiver("127.0.0.1", "user", "secret", radio.port).connect()


async def test_silence_ends_the_connection(radio, monkeypatch):
    receiver = IcomReceiver("127.0.0.1", "user", "secret", radio.port)
    await receiver.connect()
    monkeypatch.setattr(icom_lan, "LOST_S", 0.3)
    for p in (radio.ctrl, radio.civ, radio.sound):
        p.transport.close()
    assert await take(receiver.audio(), 1) == []
    assert "途絶えました" in receiver.end_reason
    await receiver.close()


async def test_token_is_renewed(radio, monkeypatch):
    monkeypatch.setattr(icom_lan, "TOKEN_S", 0.1)
    receiver = IcomReceiver("127.0.0.1", "user", "secret", radio.port)
    await receiver.connect()
    await until(lambda: 5 in radio.tokens)
    await receiver.close()


def test_sequence_numbers_wrap():
    s = _Stream("t", lambda *_: None)
    assert [s._number(n) for n in (65534, 65535, 1, 0, 0, 2)] == [65534, 65535, 65537, 65536, None, 65538]
    assert not s.missing
    assert s._number(1000) == 65536 + 1000 and not s.missing  # 大きく飛んだら、抜けとみなさない


def test_values():
    assert [meter_dbm(v) for v in (0, 120, 241)] == [-127, -73, -13]
    assert [width_hz("CW", i) for i in (0, 9, 10, 40)] == [50, 500, 600, 3600]
    assert width_hz("AM", 29) == 6000 and width_hz("FM", 0) is None
    # 実機から届いた頭の部分（7014 kHz 中心、±5 kHz）
    head = bytes.fromhex("0001010000400107000050000000000002")
    line = parse_scope(head)
    assert (line.start_khz, line.span_khz, line.levels) == (7009.0, 10.0, b"\0\2")
    assert parse_scope(b"\0\1\1") is None and parse_scope(b"\0\1\1\0" + b"\xff" * 20) is None
