import struct

import pytest

from internet_radio.sources.base import (
    InvalidTuning,
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverDown,
    ReceiverRefused,
    TuneParams,
)
from internet_radio.sources.kiwi import protocol


def test_tune_params_defaults_and_validation():
    p = TuneParams.build(7074, "USB")
    assert (p.mode, p.low_cut, p.high_cut) == ("usb", 300, 2700)
    assert TuneParams.build(7000, "cw", 400, 800).low_cut == 400
    with pytest.raises(InvalidTuning):
        TuneParams.build(7000, "fm")
    with pytest.raises(InvalidTuning):
        TuneParams.build(30001, "am")  # E4
    with pytest.raises(InvalidTuning):
        TuneParams.build(0, "am")
    with pytest.raises(InvalidTuning):
        TuneParams.build(7000, "usb", 2000, 1000)


def test_mod_message_with_offset():
    p = TuneParams.build(7074.5, "usb")
    assert protocol.mod(p) == "SET mod=usb low_cut=300 high_cut=2700 freq=7074.500"
    assert protocol.mod(p, freq_offset_khz=7000) == "SET mod=usb low_cut=300 high_cut=2700 freq=74.500"


def test_basic_messages():
    assert protocol.auth() == "SET auth t=kiwi p="
    assert protocol.compression(True) == "SET compression=1"
    assert protocol.ar_ok(12000) == "SET AR OK in=12000 out=44100"
    assert protocol.ident_user("JA1XXX") == "SET ident_user=JA1XXX"


def test_parse_msg():
    tag, body = protocol.split_tag(b"MSG sample_rate=12001.135 down name=a%20b")
    assert tag == "MSG"
    assert protocol.parse_msg(body) == [
        ("sample_rate", "12001.135"),
        ("down", None),
        ("name", "a b"),
    ]


def test_parse_snd():
    body = struct.pack("<BI", 0x10, 42) + struct.pack(">H", 540) + b"\x12\x34"
    snd = protocol.parse_snd(body)
    assert snd.seq == 42
    assert snd.compressed
    assert snd.rssi_dbm == pytest.approx(-73.0)
    assert snd.data == b"\x12\x34"
    with pytest.raises(ValueError):
        protocol.parse_snd(b"\x00")


def test_error_for_msg():
    assert isinstance(protocol.error_for_msg("too_busy", "4"), ReceiverBusy)
    assert isinstance(protocol.error_for_msg("badp", "1"), ReceiverAuthRequired)
    assert isinstance(protocol.error_for_msg("badp", "5"), ReceiverRefused)
    assert protocol.error_for_msg("badp", "0") is None  # 0 は成功
    assert isinstance(protocol.error_for_msg("down", None), ReceiverDown)
    assert isinstance(protocol.error_for_msg("redirect", "http://x"), ReceiverRefused)
    assert protocol.error_for_msg("sample_rate", "12000") is None


def test_parse_user_limit_picks_own_channel():
    from internet_radio.sources.kiwi.protocol import parse_user_limit
    users = '[{"i":0,"rt":2,"rn":100},{"i":1,"rt":1,"rn":250,"n":"a%22b"},{"i":2}]'
    limit = parse_user_limit(users, 1)
    assert (limit.kind, limit.remaining_seconds) == ("inactivity", 250)
    assert parse_user_limit(users, 0).kind == "24h"
    assert parse_user_limit(users, 2) is None  # 制限なし
    assert parse_user_limit(users, None) is None  # 枠番号がわからない
    assert parse_user_limit("not json", 1) is None
    assert parse_user_limit('[{"i":1,"rt":0,"rn":0}]', 1) is None


def test_parse_busy_channels():
    from internet_radio.sources.kiwi.protocol import parse_busy_channels
    assert parse_busy_channels('[{"i":0,"n":"a"},{"i":1},{"i":2,"f":7074000}]') == frozenset({0, 2})
    assert parse_busy_channels("broken") is None


def test_cw_sends_dial_below_the_signal():
    # KiwiSDR 公式画面と同じく、CW の周波数は信号の周波数。ダイヤルはパスバンド中央（500 Hz）だけ下に置く
    assert protocol.mod(TuneParams.build(7010, "cw")) == "SET mod=cw low_cut=300 high_cut=700 freq=7009.500"
    assert protocol.mod(TuneParams.build(7010, "usb")).endswith("freq=7010.000")
    assert protocol.mod(TuneParams.build(7010, "cw"), freq_offset_khz=0.5).endswith("freq=7009.000")
