"""DXLab Commander 互換の TCP 通信で、周波数とモードを読み書きする。RUMlogNG で確かめた。

命令は `<command:名前の長さ>名前<parameters:長さ>引数`、返事は `<名前:長さ>値`。設定の命令には返事がない。
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from dataclasses import dataclass

DEFAULT_PORT = 7374
TIMEOUT_S = 3.0
FOLLOW_S = 2.0  # 設定してから、無線機がその値になるのを待つ長さ
FOLLOW_POLL_S = 0.1
SAME_KHZ = 0.0105  # 無線機の周波数の刻み（10 Hz など）で丸められても、同じとみなす差

# 送ってよい命令はこれだけ。送信（CmdTX など）は、どこから呼ばれても送れないようにする
ALLOWED = frozenset({"CmdGetFreq", "CmdSendMode", "CmdSetFreq", "CmdSetMode"})

_HEADER = re.compile(rb"<(\w+):(\d{1,4})>")
_FREQ = re.compile(r"\d+(\.\d+)?")
_MODE = re.compile(r"[A-Z][A-Z0-9\-]{0,9}")


class RigError(Exception):
    """無線機とのやり取りの失敗。"""


class RigUnreachable(RigError):
    """つながらない、または返事がない。"""


class RigNotFollowing(RigError):
    """設定を送ったが、無線機がその値にならなかった。"""


@dataclass(frozen=True)
class RigState:
    freq_khz: float  # 無線機に出ている周波数
    mode: str  # "CW" "USB" "DATA-U" など、相手の呼び方のまま


def _field(name: str, value: str) -> str:
    return f"<{name}:{len(value)}>{value}"


def encode(command: str, parameters: str = "") -> bytes:
    if command not in ALLOWED:
        raise ValueError(f"許していない命令です: {command}")
    return (_field("command", command) + _field("parameters", parameters)).encode("ascii")


class Commander:
    """1台の無線機。最初の操作でつながり、切れたら次の操作でつなぎ直す。"""

    def __init__(self, host: str, port: int = DEFAULT_PORT, timeout: float = TIMEOUT_S) -> None:
        self.host, self.port, self._timeout = host, port, timeout
        self._streams: tuple[asyncio.StreamReader, asyncio.StreamWriter] | None = None
        self._lock = asyncio.Lock()  # 返事には番号がないので、1つずつ順に送る

    async def read(self) -> RigState:
        async with self._lock:
            return await self._read()

    async def set_frequency(self, freq_khz: float) -> RigState:
        """周波数を変え、無線機がその値になったことを確かめて返す。"""
        if not 0 < freq_khz < 1e8:
            raise ValueError(f"周波数が正しくありません: {freq_khz}")
        return await self._set(
            "CmdSetFreq", _field("xcvrfreq", f"{freq_khz:10.3f}"), lambda s: abs(s.freq_khz - freq_khz) <= SAME_KHZ
        )

    async def set_mode(self, mode: str) -> RigState:
        mode = mode.upper()
        if not _MODE.fullmatch(mode):
            raise ValueError(f"モードが正しくありません: {mode}")
        return await self._set("CmdSetMode", _field("1", mode), lambda s: s.mode == mode)

    async def close(self) -> None:
        async with self._lock:
            self._drop()

    # ------------------------------------------------------------ 中の処理

    async def _set(self, command: str, parameters: str, done) -> RigState:
        async with self._lock:
            await self._exchange(command, parameters)
            loop = asyncio.get_running_loop()
            end = loop.time() + FOLLOW_S
            while not done(state := await self._read()):
                if loop.time() > end:
                    raise RigNotFollowing(f"無線機が設定に従いませんでした（今は {state.freq_khz:.3f} kHz {state.mode}）")
                await asyncio.sleep(FOLLOW_POLL_S)
            return state

    async def _read(self) -> RigState:
        freq = (await self._exchange("CmdGetFreq", reply="CmdFreq")).strip()
        mode = (await self._exchange("CmdSendMode", reply="CmdMode")).strip().upper()
        if not _FREQ.fullmatch(freq):
            self._drop()
            raise RigError(f"周波数を読めません: {freq!r}")
        return RigState(float(freq), mode)

    async def _exchange(self, command: str, parameters: str = "", reply: str | None = None) -> str:
        """命令を送り、reply の名前の返事を待つ。失敗したら切る（遅れて届いた返事を、次の返事と取り違えないため）。"""
        data = encode(command, parameters)
        try:
            async with asyncio.timeout(self._timeout):
                if self._streams is None:
                    self._streams = await asyncio.open_connection(self.host, self.port)
                reader, writer = self._streams
                writer.write(data)
                await writer.drain()
                if reply is None:
                    return ""
                header = await reader.readuntil(b">")
                match = _HEADER.fullmatch(header)
                if match is None or match[1].decode() != reply:
                    raise RigError(f"思わぬ返事です: {header[:80]!r}")
                return (await reader.readexactly(int(match[2]))).decode("ascii", "replace")
        except (OSError, TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError) as e:
            self._drop()
            raise RigUnreachable(f"無線機と通信できません（{self.host}:{self.port}）: {type(e).__name__}") from e
        except BaseException:
            self._drop()
            raise

    def _drop(self) -> None:
        if self._streams is not None:
            with contextlib.suppress(Exception):
                self._streams[1].close()
            self._streams = None
