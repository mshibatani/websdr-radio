"""アイコムのネットワーク方式（UDP 50001 管理 / 50002 CI-V / 50003 音声）で、無線機の受信音とスコープ波形を受ける。

受信専用。接続のときに送信音声を使わないと伝え、音声は一切送らず、CI-V は ALLOWED にある命令しか送れない。
IC-705 の実機で確かめた。通信手順には公式に公開された資料がないので、有志の解析（wfview など）をもとにした野良実装。
ファームウェアの更新で使えなくなる可能性がある。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import struct
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from .commander import RigError, RigUnreachable

log = logging.getLogger(__name__)

CONTROL_PORT = 50001
RATE = 16000  # 音声は16ビット・モノラル
RIG_ADDRESS = 0xA4  # IC-705
MY_ADDRESS = 0xE1  # USB 側のソフトがよく使う E0 とは別にする

_FREQ, _MODE, _FILTER = b"\x03", b"\x04", b"\x1a\x03"
_PITCH, _METER = b"\x14\x09", b"\x15\x02"
_SCOPE, _SCOPE_DATA, _WAVE = b"\x27\x10", b"\x27\x11", b"\x27\x00"
# 送ってよい CI-V 命令の全部。読み取りと、スコープの表示・波形出力の入り切りだけ
ALLOWED = frozenset(
    {_FREQ, _MODE, _FILTER, _PITCH, _METER}
    | {_SCOPE, _SCOPE + b"\0", _SCOPE + b"\1", _SCOPE_DATA, _SCOPE_DATA + b"\0", _SCOPE_DATA + b"\1"}
)

MODES = {
    0x00: "LSB", 0x01: "USB", 0x02: "AM", 0x03: "CW", 0x04: "RTTY",
    0x05: "FM", 0x06: "WFM", 0x07: "CW-R", 0x08: "RTTY-R", 0x17: "DV",
}  # fmt: skip

TICK_S = 0.02
LOST_S = 8.0  # 何も届かないまま、これだけたったら切れたとみなす
REORDER_S = 0.4  # 抜けた音声を、送り直してもらって待つ長さ
RESEND_S, RESENDS = 0.1, 4
TOKEN_S = 60.0
STATE_S, METER_S, SLOW_S = 0.4, 0.2, 3.0  # 周波数・モード・フィルター / Sメーター / CWピッチ を尋ねる間隔
GAP_MAX = 50  # 番号がこれより飛んだら、抜けではなく中断とみなす

# 文字を置き換える表（文字コード 32〜126）。隠すためのものではなく、無線機がこの形しか受け付けない
_SUBSTITUTE = bytes.fromhex(
    "475d4c42662023464e57453d677660416239592d687e7c657d4929727378216e5a5e4a3e712c2a54"
    "3c3a634f437527795b3570486b566f34326c30616d7b2f4b64382b2e50403f55333725772426746a"
    "28534d69225c443136583b7a515f52"
)


class RigLoginRefused(RigError):
    """ユーザー名かパスワードが違う。"""


class RigBusy(RigError):
    """ほかの機械がネットワークで使っている。"""


@dataclass(frozen=True)
class Dial:
    """無線機の今の設定。"""

    freq_khz: float
    mode: str  # MODES の値
    filter_no: int = 1  # FIL1〜FIL3
    width_hz: int | None = None  # フィルターの幅。FM などでは None
    pitch_hz: int = 600  # CW の音の高さ


@dataclass(frozen=True)
class ScopeLine:
    start_khz: float
    span_khz: float
    levels: bytes  # 1点ごとの強さ。0〜160


def scramble(text: str) -> bytes:
    out = bytearray()
    for i, ch in enumerate(text.encode("ascii")[:16]):
        p = ch + i
        out.append(_SUBSTITUTE[(p if p <= 126 else 32 + p % 127) - 32])
    return bytes(out)


def _bcd(raw: bytes) -> int:
    return int(raw.hex())  # 10進でない桁があれば ValueError


def _little_bcd(raw: bytes) -> int:
    return _bcd(raw[::-1])


def width_hz(mode: str, index: int) -> int | None:
    if mode == "AM":
        return 200 * (index + 1)
    if mode in ("FM", "WFM", "DV"):
        return None
    return 50 * (index + 1) if index < 10 else 100 * (index - 4)


def meter_dbm(raw: int) -> float:
    """Sメーターの読み（0=S0、120=S9、241=S9+60）を dBm の目安にする。"""
    if raw <= 120:
        return -127 + 54 * raw / 120
    return -73 + 60 * min(raw - 120, 121) / 121


def parse_scope(body: bytes) -> ScopeLine | None:
    """`27 00` に続く部分。ネットワークでは1行が1つの電文で届く。範囲外の表示中などは None。"""
    if len(body) < 16 or body[1:3] != b"\x01\x01":
        return None
    try:
        a, b = _little_bcd(body[4:9]) / 1000, _little_bcd(body[9:14]) / 1000
    except ValueError:
        return None
    # 中央表示（0）は中心と片側の幅、それ以外は両端の周波数
    start, span = (a - b, 2 * b) if body[3] == 0 else (a, b - a)
    if body[14] or span <= 0:
        return None
    return ScopeLine(start, span, body[15:])


class _Stream(asyncio.DatagramProtocol):
    """UDP の1本。呼びかけ・生存確認・送り直しを受け持つ。"""

    def __init__(self, name: str, on_data: Callable[[int, bytes], None]) -> None:
        self.name = name
        self.on_data = on_data
        self.me = int.from_bytes(os.urandom(4), "little") | 1
        self.peer = 0
        self.ready = self.dropped = False
        self.last_rx = 0.0
        self.missing: dict[int, tuple[float, int]] = {}  # 通し番号 -> (最後に頼んだ時刻, 回数)
        self.high: int | None = None
        self._seq = 1
        self._sent: dict[int, bytes] = {}
        self._pings = 0
        self._last_ping = self._last_tracked = 0.0
        self._transport: asyncio.DatagramTransport | None = None

    async def bind(self, host: str, port: int) -> None:
        loop = asyncio.get_running_loop()
        await loop.create_datagram_endpoint(lambda: self, remote_addr=(host, port))

    def connection_made(self, transport) -> None:
        self._transport = transport

    def error_received(self, exc: Exception) -> None:
        log.debug("%s: %s", self.name, exc)

    @property
    def local_port(self) -> int:
        return self._transport.get_extra_info("sockname")[1]

    def raw(self, packet: bytes) -> None:
        if self._transport is not None and not self._transport.is_closing():
            self._transport.sendto(packet)

    def control(self, kind: int, seq: int = 0) -> bytes:
        return struct.pack("<IHHII", 16, kind, seq, self.me, self.peer)

    def tracked(self, packet: bytes | bytearray) -> None:
        packet = bytearray(packet)
        struct.pack_into("<H", packet, 6, self._seq)
        self._sent[self._seq] = bytes(packet)
        self._sent.pop((self._seq - 500) & 0xFFFF, None)
        self._seq = (self._seq + 1) & 0xFFFF
        self._last_tracked = asyncio.get_running_loop().time()
        self.raw(bytes(packet))

    def tick(self, now: float, idle: bool) -> None:
        if now - self._last_ping > 0.5:
            self._last_ping = now
            clock = int(now * 1000) & 0xFFFFFFFF
            self.raw(struct.pack("<IHHIIBI", 21, 7, self._pings, self.me, self.peer, 0, clock))
            self._pings = (self._pings + 1) & 0xFFFF
        if idle and now - self._last_tracked > 0.1:
            self.tracked(self.control(0))
        for seq, (asked, times) in list(self.missing.items()):
            if now - asked > RESEND_S:
                if times >= RESENDS:
                    del self.missing[seq]
                else:
                    self.missing[seq] = (now, times + 1)
                    self.raw(self.control(1, seq & 0xFFFF))

    def _number(self, seq: int) -> int | None:
        """一周しても増え続ける番号。もう受け取ったものは None。"""
        if self.high is None:
            self.high = seq
            return seq
        step = ((seq - self.high + 0x8000) & 0xFFFF) - 0x8000
        number = self.high + step
        if step > 0:
            if step <= GAP_MAX:
                self.missing.update(dict.fromkeys(range(self.high + 1, number), (0.0, 0)))
            self.high = number
            return number
        return number if self.missing.pop(number, None) is not None else None

    def datagram_received(self, data: bytes, addr) -> None:
        if len(data) < 16:
            return
        self.last_rx = asyncio.get_running_loop().time()
        kind, seq, sender = struct.unpack_from("<HHI", data, 4)
        if kind == 7 and len(data) >= 21:
            if data[16] == 0:  # 相手からの生存確認に答える
                self.raw(struct.pack("<IHHII", 21, 7, seq, self.me, self.peer or sender) + b"\1" + data[17:21])
        elif kind == 1:
            if len(data) == 16:
                wanted = [seq]
            else:
                pairs = data[16 : 16 + (len(data) - 16) // 4 * 4]
                wanted = [w for w, _ in struct.iter_unpack("<HH", pairs)]
            for w in wanted:
                self.raw(self._sent.get(w) or self.control(0, w))
        elif kind == 4:
            self.peer = sender
        elif kind == 6:
            self.ready = True
        elif kind == 5:
            self.dropped = True
        elif kind == 0:
            number = self._number(seq)
            if number is not None and len(data) > 16:
                self.on_data(number, data)

    def close(self) -> None:
        if self._transport is None:
            return
        if self.peer:
            for _ in range(2):  # 届かないと無線機が1分ほど「使用中」のままになるので、2回送る
                self.raw(self.control(5))
        self._transport.close()


class IcomReceiver:
    """無線機1台への接続。connect したあと、audio と scope を読む。close は必ず呼ぶ。"""

    def __init__(self, host: str, user: str, password: str, port: int = CONTROL_PORT) -> None:
        self.host, self.port = host, port
        self._user, self._password = user, password
        self.name = ""
        self.dial: Dial | None = None
        self.meter_dbm: float | None = None
        self.lost_packets = 0  # 送り直してもらっても届かず、無音で埋めた音声の数
        self.end_reason: str | None = None
        self._ctrl = _Stream("管理", self._on_control)
        self._civ = _Stream("CI-V", self._on_civ)
        self._sound = _Stream("音声", self._on_sound)
        self._streams = (self._ctrl, self._civ, self._sound)
        self._live: list[_Stream] = []
        self._replies: dict[int, bytes] = {}  # 電文の長さ -> 最後の内容
        self._token = self._token_request = self._inner = 0
        self._civ_seq = 0
        self._civ_rest = b""
        self._values: dict[bytes, bytes] = {}  # 命令 -> 最後の返事
        self._news = asyncio.Event()
        self._held: dict[int, bytes] = {}
        self._next: int | None = None
        self._gap_since: float | None = None
        self._last_size = 0
        self._audio: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=500)
        self._lines: asyncio.Queue[ScopeLine | None] = asyncio.Queue(maxsize=50)
        self._scope_on = False
        self._restore: list[bytes] = []
        self._task: asyncio.Task | None = None
        self._closed = False

    # ------------------------------------------------------------ 接続と切断

    async def connect(self) -> None:
        """ログインし、音声と周波数が読めるようになるまで待つ。失敗したら RigError（後始末もする）。"""
        try:
            await self._connect()
        except OSError as e:
            await self.close()
            raise RigUnreachable(f"無線機（{self.host}）につながりません: {e}") from e
        except BaseException:
            await self.close()
            raise

    async def _connect(self) -> None:
        self._task = asyncio.create_task(self._run())
        await self._open(self._ctrl, self.port)
        self._token_request = int.from_bytes(os.urandom(2), "little")
        login = self._request(0x80, 0x00)
        for at, value in ((0x40, scramble(self._user)), (0x50, scramble(self._password)), (0x60, b"rig-link")):
            login[at : at + len(value)] = value
        self._ctrl.tracked(login)
        reply = await self._control_reply(0x60, 5, "ログイン")
        error = struct.unpack_from("<I", reply, 0x30)[0]
        if error == 0xFEFFFFFF:
            raise RigLoginRefused("無線機にログインを断られました。ユーザー名とパスワードを確かめてください")
        if error == 0xFFFFFFFF:
            raise RigBusy("前の接続が無線機に残っています。1分ほど待ってから、もう一度つないでください")
        self._token = struct.unpack_from("<I", reply, 0x1C)[0]
        self._send_token(0x02)

        about = await self._control_reply(0x90, 4, "無線機の情報")
        self.name = about[0x40:0x60].split(b"\0")[0].decode("ascii", "replace")
        await self._civ.bind(self.host, self.port + 1)
        await self._sound.bind(self.host, self.port + 2)
        ask = self._request(0x90, 0x03)
        ask[0x20:0x30], ask[0x40:0x60] = about[0x20:0x30], about[0x40:0x60]
        user = scramble(self._user)
        ask[0x60 : 0x60 + len(user)] = user
        ask[0x70:0x74] = bytes([1, 0, 4, 4])  # 受信音声あり、送信音声なし、16ビット・モノラル
        struct.pack_into(">5I", ask, 0x74, RATE, RATE, self._civ.local_port, self._sound.local_port, 150)
        ask[0x88] = 1
        self._ctrl.tracked(ask)
        status = await self._control_reply(0x50, 6, "受信の割り当て")
        error = struct.unpack_from("<I", status, 0x30)[0]
        civ_port, sound_port = (struct.unpack_from(">H", status, at)[0] for at in (0x42, 0x46))
        if error or not civ_port:
            raise RigBusy(f"無線機に接続を断られました。ほかの機械がネットワークで使っていないか確かめてください（{error:#x}）")
        if (civ_port, sound_port) != (self.port + 1, self.port + 2):
            raise RigError(f"無線機のポートの設定に対応していません（CI-V {civ_port}、音声 {sound_port}）")

        await self._open(self._civ)
        self._open_civ(True)
        await self._open(self._sound)
        await self._ask(_FREQ)
        await self._ask(_MODE)
        for optional in (_PITCH, _FILTER):
            with contextlib.suppress(RigUnreachable):
                await self._ask(optional)
        self._refresh_dial()
        if self.dial is None:
            raise RigError("無線機の周波数を読めませんでした")

    async def _open(self, stream: _Stream, port: int | None = None) -> None:
        if port is not None:
            await stream.bind(self.host, port)
        for kind, seq, done in ((3, 0, lambda: stream.peer), (6, 1, lambda: stream.ready)):
            for _ in range(8):
                stream.raw(stream.control(kind, seq))
                if await self._until(done, 0.7):
                    break
            else:
                if kind == 3:
                    raise RigUnreachable(
                        f"無線機（{self.host}）が答えません。電源と Wi-Fi、ネットワーク制御の設定を確かめてください"
                    )
        self._live.append(stream)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._civ in self._live and self.end_reason is None:
                with contextlib.suppress(RigError):
                    await self.scope_off()
                self._open_civ(False)
                await asyncio.sleep(0.1)
            self._sound.close()
            self._civ.close()
            if self._token:
                self._send_token(0x01)
                await asyncio.sleep(0.3)  # 届かなかったときに、送り直しの求めに答える間
        finally:
            for stream in self._streams:
                stream.close()
            if self._task is not None:
                self._task.cancel()
            self._finish(None)

    def _finish(self, reason: str | None) -> None:
        if reason and self.end_reason is None and not self._closed:
            self.end_reason = reason
        for queue in (self._audio, self._lines):
            _put(queue, None)

    # ------------------------------------------------------------ 受信したもの

    async def audio(self) -> AsyncIterator[bytes]:
        """受信音（16ビット・モノラル、RATE）。切れたら終わり、理由は end_reason に入る。"""
        while (pcm := await self._audio.get()) is not None:
            yield pcm

    async def scope(self) -> AsyncIterator[ScopeLine]:
        """スコープ波形。scope_off か切断で終わる。"""
        while (line := await self._lines.get()) is not None:
            yield line

    async def scope_on(self) -> None:
        """波形の出力を始める。無線機の設定を変えたときは、scope_off で元に戻す。"""
        self._lines = asyncio.Queue(maxsize=50)
        for switch in (_SCOPE, _SCOPE_DATA):
            if (await self._ask(switch))[:1] == b"\0":
                self._restore.append(switch + b"\0")
                if not await self._switch(switch, b"\1"):
                    raise RigError("無線機のスコープの波形を出力できませんでした")
        self._scope_on = True

    async def scope_off(self) -> None:
        self._scope_on = False
        _put(self._lines, None)
        while self._restore:
            back = self._restore.pop()
            if not await self._switch(back[:2], back[2:]):
                log.warning("無線機のスコープの設定を元に戻せませんでした（%s）", back.hex())

    async def _switch(self, command: bytes, value: bytes) -> bool:
        """設定し、読み直してその値になったかを返す。"""
        for _ in range(3):
            self._send_civ(command + value)
            with contextlib.suppress(RigUnreachable):
                if (await self._ask(command, tries=1))[:1] == value:
                    return True
        return False

    # ------------------------------------------------------------ 管理の電文

    def _request(self, size: int, kind: int) -> bytearray:
        packet = bytearray(size)
        struct.pack_into("<IHHII", packet, 0, size, 0, 0, self._ctrl.me, self._ctrl.peer)
        struct.pack_into(">IBBH", packet, 0x10, size - 16, 1, kind, self._inner)
        struct.pack_into("<HI", packet, 0x1A, self._token_request, self._token)
        self._inner = (self._inner + 1) & 0xFFFF
        return packet

    def _send_token(self, kind: int) -> None:
        """2=受け取った、5=続ける、1=返す。"""
        packet = self._request(0x40, kind)
        struct.pack_into(">H", packet, 0x24, 0x0798)
        self._ctrl.tracked(packet)

    def _on_control(self, _: int, data: bytes) -> None:
        self._replies[len(data)] = data
        self._news.set()

    async def _control_reply(self, size: int, seconds: float, what: str) -> bytes:
        if not await self._until(lambda: size in self._replies, seconds):
            raise RigUnreachable(f"無線機から{what}の返事がありません")
        return self._replies.pop(size)

    async def _until(self, done: Callable[[], object], seconds: float) -> bool:
        loop = asyncio.get_running_loop()
        end = loop.time() + seconds
        while not done():
            if loop.time() >= end:
                return False
            self._news.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._news.wait(), TICK_S)
        return True

    # ------------------------------------------------------------ CI-V

    def _open_civ(self, on: bool) -> None:
        packet = bytearray(0x16)
        struct.pack_into("<IHHII", packet, 0, 0x16, 0, 0, self._civ.me, self._civ.peer)
        packet[0x10:0x12] = b"\xc0\x01"
        struct.pack_into(">H", packet, 0x13, self._civ_seq)
        packet[0x15] = 4 if on else 0
        self._civ_seq = (self._civ_seq + 1) & 0xFFFF
        self._civ.tracked(packet)

    def _send_civ(self, body: bytes) -> None:
        if body not in ALLOWED:
            raise ValueError(f"許していない命令です: {body.hex()}")
        frame = b"\xfe\xfe" + bytes([RIG_ADDRESS, MY_ADDRESS]) + body + b"\xfd"
        head = struct.pack(
            "<IHHIIBH", 0x15 + len(frame), 0, 0, self._civ.me, self._civ.peer, 0xC1, len(frame)
        ) + struct.pack(">H", self._civ_seq)
        self._civ_seq = (self._civ_seq + 1) & 0xFFFF
        self._civ.tracked(head + frame)

    async def _ask(self, command: bytes, tries: int = 3) -> bytes:
        for _ in range(tries):
            self._values.pop(command, None)
            self._send_civ(command)
            if await self._until(lambda: command in self._values, 1.5):
                return self._values[command]
        raise RigUnreachable("無線機が読み取りの命令に答えません")

    def _on_civ(self, _: int, data: bytes) -> None:
        if len(data) <= 0x15 or data[0x10] != 0xC1:
            return
        *frames, self._civ_rest = (self._civ_rest + data[0x15:]).split(b"\xfd")
        for frame in frames:
            at = frame.rfind(b"\xfe\xfe")
            if at >= 0 and len(frame) > at + 4 and frame[at + 3] == RIG_ADDRESS:
                self._on_frame(frame[at + 4 :])

    def _on_frame(self, body: bytes) -> None:
        if body.startswith(_WAVE):
            line = parse_scope(body[2:]) if self._scope_on else None
            if line is not None:
                _put(self._lines, line)
            return
        if body[0] in (0x00, 0x01):  # ダイヤルを回したときに、尋ねなくても届く知らせ
            body = (_FREQ if body[0] == 0 else _MODE) + body[1:]
        for command in (_FREQ, _MODE, _FILTER, _PITCH, _METER, _SCOPE, _SCOPE_DATA):
            if body.startswith(command) and len(body) > len(command):
                self._values[command] = body[len(command) :]
                if command == _METER:
                    with contextlib.suppress(ValueError):
                        self.meter_dbm = meter_dbm(_bcd(self._values[_METER][:2]))
                elif self.dial is not None:
                    self._refresh_dial()
                self._news.set()
                return

    def _refresh_dial(self) -> None:
        v = self._values
        try:
            freq = _little_bcd(v[_FREQ][:5]) / 1000
            mode = MODES[v[_MODE][0]]
            filter_no = v[_MODE][1] if len(v[_MODE]) > 1 else 1
            width = width_hz(mode, _bcd(v[_FILTER][:1])) if _FILTER in v else None
            pitch = round((300 + _bcd(v[_PITCH][:2]) * 600 / 255) / 5) * 5 if _PITCH in v else 600
        except (KeyError, ValueError):
            return  # 読めない値（メモリーが空など）のときは、前の値のまま
        if freq > 0:
            self.dial = Dial(freq, mode, filter_no, width, pitch)

    # ------------------------------------------------------------ 音声

    def _on_sound(self, number: int, data: bytes) -> None:
        pcm = data[0x18:]
        if not pcm or (self._next is not None and number < self._next):
            return
        if self._next is None or number - self._next > GAP_MAX:
            self._held.clear()
            self._next, self._gap_since = number, None
        self._held[number] = pcm[: len(pcm) // 2 * 2]
        self._release(asyncio.get_running_loop().time())

    def _release(self, now: float) -> None:
        """番号の順に渡す。抜けは少し待ち、届かなければ同じ長さの無音で埋める（時刻がずれないように）。"""
        while self._held:
            pcm = self._held.pop(self._next, None)
            if pcm is None:
                if self._gap_since is None:
                    self._gap_since = now
                if now - self._gap_since < REORDER_S:
                    return
                pcm = bytes(self._last_size)
                self.lost_packets += 1
            else:
                self._gap_since = None
                self._last_size = len(pcm)
            self._next += 1
            _put(self._audio, pcm)

    # ------------------------------------------------------------ 裏の仕事

    async def _run(self) -> None:
        loop = asyncio.get_running_loop()
        due = {"state": 0.0, "meter": 0.0, "slow": 0.0}
        token_at = loop.time() + TOKEN_S
        while True:
            await asyncio.sleep(TICK_S)
            now = loop.time()
            for stream in self._live:
                stream.tick(now, idle=stream is not self._sound)
            self._release(now)
            if self._closed or self.dial is None:
                continue
            if any(s.dropped for s in self._live):
                self._finish("無線機から接続を切られました")
                return
            if now - max(s.last_rx for s in self._live) > LOST_S:
                self._finish("無線機からの電波（Wi-Fi）が途絶えました")
                return
            if now >= token_at:
                token_at = now + TOKEN_S
                self._send_token(0x05)
            for key, every, commands in (
                ("state", STATE_S, (_FREQ, _MODE, _FILTER)),
                ("meter", METER_S, (_METER,)),
                ("slow", SLOW_S, (_PITCH,)),
            ):
                if now >= due[key]:
                    due[key] = now + every
                    for command in commands:
                        self._send_civ(command)


def _put(queue: asyncio.Queue, item: object) -> None:
    """読み手が遅れているときは、古いものを捨てる。"""
    if queue.full():
        queue.get_nowait()
    queue.put_nowait(item)
