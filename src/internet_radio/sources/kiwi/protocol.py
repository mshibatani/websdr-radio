"""KiwiSDR の WebSocket プロトコルのメッセージ組み立てと解析（I/Oなし）。

受信するメッセージは先頭3バイトがタグ（"MSG" / "SND" など）:
- MSG: タグの後に1バイト（空白）を挟み、"name=value name2 ..." が続く
- SND: タグの直後に flags(1) / seq(uint32 LE) / smeter(uint16 BE) / 音声データ
"""

from __future__ import annotations

import json
import struct
import urllib.parse
from dataclasses import dataclass

from ..base import (
    ReceiverLimit,
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverDown,
    NoMultipleConnections,
    ReceiverRefused,
    SourceError,
    TuneParams,
)

SND_FLAG_COMPRESSED = 0x10
WF_FLAG_COMPRESSED = 0x1  # flags_x_zoom の上位16ビット
WF_BINS = 1024
WF_COMPRESSED_BYTES = (WF_BINS + 10) // 2  # 先頭に10点の詰め物が付き、2点で1バイト

KEEPALIVE = "SET keepalive"
# 利用者一覧（自分の接続の、受信機側の制限の残り時間を含む）。公式画面も定期的に送っている
GET_USERS = "SET GET_USERS"
# 公式画面で「あと1分」の警告を人が閉じたときに送る合図。無操作タイマーが戻る
INACTIVITY_ACK = "SET inactivity_ack"
AUDIO_OUT_RATE = 44100


def auth(password: str = "") -> str:
    return f"SET auth t=kiwi p={password}"


def ident_user(name: str) -> str:
    return f"SET ident_user={name}"


def compression(enabled: bool) -> str:
    return f"SET compression={1 if enabled else 0}"


def ar_ok(audio_rate: int) -> str:
    return f"SET AR OK in={audio_rate} out={AUDIO_OUT_RATE}"


def mod(params: TuneParams, freq_offset_khz: float = 0.0) -> str:
    # KiwiSDR には周波数オフセットを引いたベースバンドの周波数を送る
    freq = params.carrier_khz - freq_offset_khz
    return f"SET mod={params.mode} low_cut={params.low_cut} high_cut={params.high_cut} freq={freq:.3f}"


AGC_DEFAULT = "SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50"
SQUELCH_OFF = "SET squelch=0 max=0"
GEN_OFF = ("SET genattn=0", "SET gen=0 mix=-1")


# ---------------------------------------------------------------- ウォーターフォール

# 画面の速度の選択肢 → KiwiSDR の wf_speed（1=1Hz, 2=slow, 3=med, 4=fast）
WF_SPEEDS = {"1hz": 1, "med": 3, "fast": 4}


def wf_view(zoom: int, center_khz: float) -> str:
    return f"SET zoom={zoom} cf={center_khz:.3f}"


WF_SPEED_OFF = "SET wf_speed=0"  # 送信を止める（接続は保つ）


def wf_speed(speed: str) -> str:
    return f"SET wf_speed={WF_SPEEDS[speed]}"


WF_SETUP = (
    "SET maxdb=-10 mindb=-110",  # 受信機側の色の範囲（値そのものには影響しない）
    "SET wf_comp=1",  # 回線を節約するため圧縮して受ける
    "SET interp=13",  # 受信機の画面の既定値
)


WF_UNCOMPRESSED = "SET wf_comp=0"


@dataclass(frozen=True)
class WfFrame:
    x_bin: int
    zoom: int
    compressed: bool
    seq: int
    data: bytes


def parse_wf(body: bytes) -> WfFrame:
    """W/F の本体（タグの後の1バイトを含む）を解析する。"""
    body = body[1:]
    if len(body) < 12:
        raise ValueError("W/F フレームが短すぎます")
    x_bin, flags_zoom, seq = struct.unpack("<III", body[:12])
    return WfFrame(
        x_bin=x_bin,
        zoom=flags_zoom & 0xFFFF,
        compressed=bool((flags_zoom >> 16) & WF_FLAG_COMPRESSED),
        seq=seq,
        data=body[12:],
    )


def split_tag(message: bytes | str) -> tuple[str, bytes]:
    if isinstance(message, str):
        message = message.encode("utf-8")
    return message[:3].decode("ascii", "replace"), message[3:]


def parse_msg(body: bytes) -> list[tuple[str, str | None]]:
    """MSG の本体を (name, value) の並びにする。値はURLデコードする。"""
    text = body[1:].decode("utf-8", "replace")
    params: list[tuple[str, str | None]] = []
    for pair in text.split(" "):
        if not pair:
            continue
        if "=" in pair:
            name, value = pair.split("=", 1)
            params.append((name, urllib.parse.unquote(value)))
        else:
            params.append((pair, None))
    return params


def error_for_msg(name: str, value: str | None) -> SourceError | None:
    """接続を拒否されたことを示す MSG なら例外を返す。"""
    if name == "too_busy":
        return ReceiverBusy(f"受信機が満室です（全{value}枠使用中）")
    if name == "badp" and value not in (None, "0"):
        if value == "1":
            return ReceiverAuthRequired("パスワードが必要な受信機か、パスワード不要の枠が満室です")
        if value == "5":
            return NoMultipleConnections("この受信機は、同じIPアドレスからの複数の接続を禁止しています")
        return ReceiverRefused(f"受信機に接続を拒否されました（badp={value}）")
    if name == "down":
        return ReceiverDown("受信機が停止中です")
    if name == "redirect":
        return ReceiverRefused(f"受信機から別のアドレスへの転送を指示されました: {value}")
    return None


def parse_busy_channels(value: str | None) -> frozenset[int] | None:
    """user_cb から使用中の枠の番号を取り出す（空き枠は {"i":N} だけが入っている）。"""
    try:
        users = json.loads(value or "")
    except ValueError:
        return None
    if not isinstance(users, list):
        return None
    return frozenset(
        u["i"] for u in users if isinstance(u, dict) and isinstance(u.get("i"), int) and len(u) > 1
    )


def parse_user_limit(value: str | None, rx_chan: int | None) -> ReceiverLimit | None:
    """user_cb（利用者一覧のJSON）から自分の枠の制限を取り出す。制限がなければ None。"""
    if value is None or rx_chan is None:
        return None
    try:
        users = json.loads(value)
    except ValueError:
        return None
    for user in users if isinstance(users, list) else []:
        if not isinstance(user, dict) or user.get("i") != rx_chan:
            continue
        kind = {1: "inactivity", 2: "24h"}.get(user.get("rt"))
        remaining = user.get("rn")
        if kind is None or not isinstance(remaining, int):
            return None
        return ReceiverLimit(kind, remaining)
    return None


def disconnect_reason(name: str, value: str | None) -> str | None:
    """受信機が切断の直前に送ってくる MSG なら、利用者向けの理由を返す。"""
    if name == "inactivity_timeout":
        return f"受信機の無操作時間の制限（{value}分間 周波数を変えないと切断）で切断されました"
    if name == "ip_limit":
        mins = (value or "").split(",", 1)[0]  # 値の後半は自分のIPなので表示しない
        return f"受信機の利用時間の制限（同じIPから24時間に{mins}分まで）に達しました"
    if name == "kiwi_kick":
        parts = (value or "").split(",", 1)
        text = parts[1] if len(parts) > 1 else ""
        return "受信機の管理者に切断されました" + (f"（{text}）" if text else "")
    if name == "password_timeout":
        return "パスワード入力待ちの時間切れで切断されました"
    if name == "reason_disabled":
        return "受信機が停止されました" + (f"（{value}）" if value else "")
    if name == "too_busy":
        return f"受信機が満室になったため切断されました（全{value}枠）"
    return None


@dataclass(frozen=True)
class SndFrame:
    flags: int
    seq: int
    rssi_dbm: float
    data: bytes

    @property
    def compressed(self) -> bool:
        return bool(self.flags & SND_FLAG_COMPRESSED)


def parse_snd(body: bytes) -> SndFrame:
    if len(body) < 7:
        raise ValueError("SND フレームが短すぎます")
    flags, seq = struct.unpack("<BI", body[0:5])
    (smeter,) = struct.unpack(">H", body[5:7])
    return SndFrame(flags, seq, 0.1 * smeter - 127, body[7:])
