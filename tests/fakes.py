"""テスト用の偽物: 時計、受信元、/status、KiwiSDR サーバー、ADPCM エンコーダ。"""

from __future__ import annotations

import asyncio
import json
import math
import struct
from datetime import datetime, timedelta, timezone

from websockets.asyncio.server import ServerConnection, serve

from internet_radio.audio import INDEX_ADJUST, STEP_SIZES
from internet_radio.sources.base import AudioFrame, TuneParams
from internet_radio.sources.kiwi.directory import ReceiverStatus


class FakeClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


def status(users: int | None = 0, users_max: int | None = 4, offline: bool = False,
           band: tuple[float, float] | None = (0.0, 30000.0), name: str = "Fake Kiwi") -> ReceiverStatus:
    return ReceiverStatus(
        users=users, users_max=users_max, offline=offline, name=name,
        band_low_khz=band[0] if band else None, band_high_khz=band[1] if band else None,
    )


class FakeStatus:
    """/status の偽物。値か例外を返す。呼ばれた回数を数える。"""

    def __init__(self, value: ReceiverStatus | Exception | None = None) -> None:
        self.value = value if value is not None else status()
        self.calls = 0

    async def __call__(self, host: str, port: int) -> ReceiverStatus:
        self.calls += 1
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


class FakeSource:
    sample_rate = 12000.0
    full_span_khz = 30000.0
    zoom_max = 14
    wf_fps = 13

    def __init__(self, host: str = "h", port: int = 8073, fail: Exception | None = None,
                 waterfall=None) -> None:
        self.host, self.port = host, port
        self.fail = fail
        self.waterfall = waterfall
        self.has_waterfall = waterfall is not None
        self.views = []
        self.waterfall_stopped = False
        self._wf_queue: asyncio.Queue = asyncio.Queue()
        self.params: TuneParams | None = None
        self.tuned: list[TuneParams] = []
        self.closed = False
        self.end_reason = None
        self.receiver_limit = None
        self.busy_channels = None
        self.rx_chan = None  # 受信機が割り当てた枠の番号（None なら付け足しは使わない）
        self.attach_fail: Exception | None = None
        self.attached = 0  # 今の接続にウォーターフォールを付け足した回数
        self.waterfall_paused = False
        self.acks = 0
        self.tune_gate: asyncio.Event | None = None
        self._queue: asyncio.Queue = asyncio.Queue()

    async def connect(self, params: TuneParams) -> None:
        if self.fail:
            raise self.fail
        self.params = params

    async def tune(self, params: TuneParams) -> None:
        if self.tune_gate is not None:
            await self.tune_gate.wait()  # テストで「送信中」の状態を作る
        if self.closed:
            raise ConnectionError("closed")
        self.tuned.append(params)

    async def set_waterfall_view(self, view):
        self.views.append(view)
        self.waterfall = view
        return view

    async def attach_waterfall(self, view):
        if self.attach_fail is not None:
            raise self.attach_fail
        self.attached += 1
        self.waterfall_paused = False
        self.has_waterfall = True
        self.waterfall = view
        self._wf_queue = asyncio.Queue()
        return view

    async def stop_waterfall(self) -> None:
        self.waterfall_stopped = True
        self.has_waterfall = False
        self.waterfall_paused = True
        self._wf_queue.put_nowait(None)

    async def waterfall_frames(self):
        while True:
            item = await self._wf_queue.get()
            if item is None:
                return
            yield item

    def feed_wf(self, bins: bytes, start_khz: float = 7000.0, span_khz: float = 234.375) -> None:
        from internet_radio.sources.base import WaterfallFrame
        self._wf_queue.put_nowait(WaterfallFrame(start_khz, span_khz, bins))

    def drop_wf(self) -> None:
        """受信機がウォーターフォールだけ切ったことを真似る。"""
        self._wf_queue.put_nowait(None)

    async def frames(self):
        while True:
            item = await self._queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def feed(self, pcm: bytes, rssi: float | None = -80.0) -> None:
        self._queue.put_nowait(AudioFrame(pcm, rssi))

    async def ack_inactivity(self) -> None:
        self.acks += 1

    def kick(self, reason: str | None = None) -> None:
        """受信機側からの切断を真似る。"""
        self.end_reason = reason
        self._queue.put_nowait(None)

    async def close(self) -> None:
        self.closed = True
        self._queue.put_nowait(None)
        self._wf_queue.put_nowait(None)


class SourceFactory:
    """作った FakeSource を覚えておく工場。"""

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail
        self.wf_fail: Exception | None = None  # ウォーターフォール付きの接続だけ失敗させる
        self.created: list[FakeSource] = []

    def __call__(self, host: str, port: int, waterfall=None) -> FakeSource:
        fail = self.wf_fail if waterfall is not None and self.wf_fail else self.fail
        src = FakeSource(host, port, fail, waterfall)
        self.created.append(src)
        return src

    @property
    def last(self) -> FakeSource:
        return self.created[-1]


async def wait_until(cond, timeout: float = 2.0) -> None:
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not cond():
        if loop.time() > end:
            raise AssertionError("条件が満たされないままタイムアウトしました")
        await asyncio.sleep(0.005)


# ---------------------------------------------------------------- ADPCM


def adpcm_encode(samples: list[int], state: list[int] | None = None,
                 low: int = -32768, high: int = 32767) -> bytes:
    """IMA ADPCM エンコード（下位ニブルが先）。state=[index, prev] は呼び出しをまたいで更新される。"""
    state = state if state is not None else [0, 0]
    index, prev = state
    codes = []
    for s in samples:
        step = STEP_SIZES[index]
        diff = s - prev
        code = 0
        if diff < 0:
            code = 8
            diff = -diff
        if diff >= step:
            code |= 4
            diff -= step
        if diff >= step >> 1:
            code |= 2
            diff -= step >> 1
        if diff >= step >> 2:
            code |= 1
        # デコーダと同じ計算で予測値を更新する
        d = step >> 3
        if code & 1:
            d += step >> 2
        if code & 2:
            d += step >> 1
        if code & 4:
            d += step
        if code & 8:
            d = -d
        prev = max(low, min(high, prev + d))
        index = max(0, min(len(STEP_SIZES) - 1, index + INDEX_ADJUST[code]))
        codes.append(code)
    state[0], state[1] = index, prev
    if len(codes) % 2:
        codes.append(0)
    return bytes(codes[i] | (codes[i + 1] << 4) for i in range(0, len(codes), 2))


def sine(n: int, start: int = 0, freq: float = 600.0, rate: float = 12000.0, amp: int = 8000) -> list[int]:
    return [int(amp * math.sin(2 * math.pi * freq * (start + i) / rate)) for i in range(n)]


# ---------------------------------------------------------------- KiwiSDR サーバー


class FakeKiwiServer:
    """KiwiSDR の音声チャンネルの偽物。

    behavior: "ok" / "busy" / "badp" / "down" / "silent"
    """

    def __init__(self, behavior: str = "ok", compressed: bool = True,
                 sample_rate: str = "12001.135", bandwidth_hz: int = 30_000_000,
                 freq_offset_khz: float = 0.0, real_order: bool = True,
                 wf_available: bool = True, wf_cal: int = -13, wf_silent: bool = False) -> None:
        self.behavior = behavior
        # 実機の順番: sample_rate → (設定類) → audio_rate。False なら audio_rate が先
        self.real_order = real_order
        self.compressed = compressed
        self.sample_rate = sample_rate
        self.bandwidth_hz = bandwidth_hz
        self.freq_offset_khz = freq_offset_khz
        self.wf_available = wf_available
        self.wf_silent = wf_silent
        self.rx_chan = 2
        self.smeter_dbm = lambda seq: -73.0  # 音声フレームごとのSメーター値（seq はフレーム番号）
        self.frame_interval = 0.01  # 音声フレームを送る間隔（実機は 512 サンプル ≒ 43 ミリ秒）
        # 同じIPからの2本目の接続を禁止する（KiwiSDR の no_dup_ip）。同じタイムスタンプの組は1本とみなす
        self.no_dup_ip = False
        # 実機と同じく、対になった W/F が閉じられたら SND も切る
        self.kick_pair = False
        self._live: dict = {}  # conn -> タイムスタンプ
        self.limit = (1, 300)  # (rt, rn): 1=無操作時間, 2=24時間, 0=制限なし  # 空きがないとき何も返さずに待たせる受信機（実機で観測）
        self.wf_cal = wf_cal
        self.wf_odd = False  # 圧縮したウォーターフォールを、標準と違う形式（512バイト）で送る受信機
        self.wf_plain_ok = True  # 圧縮なしの頼みを聞くか
        self.wf_received: list[str] = []
        self.wf_frames_sent = 0
        self.received: list[str] = []
        self.paths: list[str] = []
        self.headers: list[dict] = []
        self.frames_sent = 0
        self.sent_samples: list[int] = []
        self._conns: set[ServerConnection] = set()
        self._server = None
        self.port = 0

    async def __aenter__(self) -> "FakeKiwiServer":
        self._server = await serve(self._handler, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc) -> None:
        self._server.close()
        await self._server.wait_closed()

    async def kick(self, msg: str | None = None, close_reason: str = "") -> None:
        """受信機側から切る。msg があれば、本物と同じく切る直前に MSG で理由を送る。"""
        for conn in list(self._conns):
            if msg is not None:
                await conn.send(b"MSG " + msg.encode())
            await conn.close(reason=close_reason)

    def user_cb(self) -> str:
        rt, rn = self.limit
        if self.sent("SET inactivity_ack") and rt == 1:
            rn = 600
        users = [{"i": i} for i in range(4)]
        users[self.rx_chan] = {"i": self.rx_chan, "n": "name%20with%20%22quote%22",
                               "f": 7074000, "rt": rt, "rn": rn, "rs": "0:05:00"}
        return json.dumps(users, separators=(",", ":"))

    def sent(self, prefix: str) -> list[str]:
        return [m for m in self.received if m.startswith(prefix)]

    def wf_sent(self, prefix: str) -> list[str]:
        return [m for m in self.wf_received if m.startswith(prefix)]

    def _dup_ip(self, conn: ServerConnection) -> bool:
        """別のタイムスタンプの接続がすでにあるか（同じIPからの2本目）。"""
        ts = self._live.get(conn)
        return any(t != ts for c, t in self._live.items() if c is not conn)

    async def _handler(self, conn: ServerConnection) -> None:
        self._conns.add(conn)
        self.paths.append(conn.request.path)
        self.headers.append(dict(conn.request.headers))
        self._live[conn] = conn.request.path.split("/")[1]
        if conn.request.path.endswith("/W/F"):
            try:
                await self._wf_handler(conn)
            finally:
                self._conns.discard(conn)
                ts = self._live.pop(conn, None)
                if self.kick_pair:
                    for c, t in list(self._live.items()):
                        if t == ts:
                            asyncio.create_task(c.close())  # 待たない（相手が読んでいないと閉じ終わるまで時間がかかる）
            return
        try:
            first = await conn.recv()
            self.received.append(first)
            if self.behavior == "busy":
                await conn.send(b"MSG too_busy=4")
                return
            if self.behavior == "badp":
                await conn.send(b"MSG badp=1")
                return
            if self.behavior == "down":
                await conn.send(b"MSG down")
                return
            if self.behavior == "silent":
                await conn.wait_closed()  # 何も返さない
                return
            if self.no_dup_ip and self._dup_ip(conn):
                await conn.send(b"MSG badp=5")
                return
            if self.real_order:
                await conn.send(f"MSG sample_rate={self.sample_rate}".encode())
                await conn.send(b"MSG badp=0")
                await conn.send(b"MSG version_maj=1 version_min=902 freq_offset=%.3f" % self.freq_offset_khz)
                await conn.send(b"MSG center_freq=15000000 bandwidth=%d" % self.bandwidth_hz)
                await conn.send(b"MSG audio_init=0 audio_rate=12000")
            else:
                await conn.send(b"MSG version_maj=1 version_min=902")
                await conn.send(f"MSG bandwidth={self.bandwidth_hz} freq_offset={self.freq_offset_khz:.3f}".encode())
                await conn.send(b"MSG audio_rate=12000")
                while True:
                    msg = await conn.recv()
                    self.received.append(msg)
                    if msg.startswith("SET AR OK"):
                        break
                await conn.send(b"MSG badp=0")
                await conn.send(f"MSG sample_rate={self.sample_rate}".encode())
            await conn.send(b"MSG rx_chan=%d" % self.rx_chan)
            streaming = None
            async for msg in conn:
                self.received.append(msg)
                if msg == "SET GET_USERS":
                    await conn.send(b"MSG user_cb=" + self.user_cb().encode())
                    continue
                # 実機と同じく、AR OK と mod の両方がそろうまで音声を流さない
                if streaming is None and self.sent("SET AR OK") and self.sent("SET mod="):
                    streaming = asyncio.create_task(self._stream(conn))
        except Exception:  # noqa: BLE001 — 接続が切れたら終わり
            pass
        finally:
            self._conns.discard(conn)
            self._live.pop(conn, None)

    async def _wf_handler(self, conn: ServerConnection) -> None:
        """W/F（ウォーターフォール）の偽物。空きがなければ too_busy を返す。"""
        try:
            self.wf_received.append(await conn.recv())
            if self.wf_silent:
                await conn.wait_closed()
                return
            if not self.wf_available:
                await conn.send(b"MSG too_busy=8")
                return
            if self.no_dup_ip and self._dup_ip(conn):
                await conn.send(b"MSG badp=5")
                return
            await conn.send(
                b"MSG wf_fft_size=1024 wf_fps=13 wf_fps_max=23 zoom_max=14 rx_chans=8 "
                b"wf_chans=3 wf_chans_real=3 wf_cal=%d wf_setup" % self.wf_cal
            )
            streaming = None
            async for msg in conn:
                self.wf_received.append(msg)
                if msg.startswith("SET zoom=") and streaming is None:
                    streaming = asyncio.create_task(self._wf_stream(conn))
        except Exception:  # noqa: BLE001
            pass

    def _wf_view(self) -> tuple[int, float]:
        zoom, cf = 0, 15000.0
        for m in self.wf_sent("SET zoom="):
            parts = dict(p.split("=") for p in m[4:].split())
            zoom, cf = int(parts["zoom"]), float(parts["cf"])
        return zoom, cf

    async def _wf_stream(self, conn: ServerConnection) -> None:
        seq = 0
        try:
            while True:
                zoom, cf = self._wf_view()
                half_hz = 30e6 / (1 << zoom) / 2
                hz_per_start = 30e6 / (1024 << 14)
                x_bin = int((cf * 1000 - half_hz) / hz_per_start)
                # 雑音 -120dBm（値135）に、ビン300に -60dBm（値195）の信号
                bins = [135] * 1024
                for i in range(297, 304):
                    bins[i] = 195
                data = adpcm_encode([bins[0]] * 10 + bins, low=0, high=255)
                plain = self.wf_plain_ok and self.wf_sent("SET wf_comp=")[-1:] == ["SET wf_comp=0"]
                if plain:
                    data = bytes(bins)
                elif self.wf_odd:
                    data = bytes(range(256)) * 2
                header = struct.pack("<III", x_bin, (0 if plain else 1 << 16) | zoom, seq)
                await conn.send(b"W/F " + header + data)
                self.wf_frames_sent += 1
                seq += 1
                await asyncio.sleep(self.frame_interval)
        except Exception:  # noqa: BLE001
            pass

    async def _stream(self, conn: ServerConnection) -> None:
        state = [0, 0]
        seq = 0
        try:
            while True:
                samples = sine(512, start=seq * 512)
                self.sent_samples.extend(samples)
                if self.compressed:
                    data = adpcm_encode(samples, state)
                    flags = 0x10
                else:
                    data = struct.pack(f">{len(samples)}h", *samples)
                    flags = 0
                smeter = int((self.smeter_dbm(seq) + 127) * 10)
                frame = b"SND" + struct.pack("<BI", flags, seq) + struct.pack(">H", smeter) + data
                await conn.send(frame)
                self.frames_sent += 1
                seq += 1
                await asyncio.sleep(self.frame_interval)
        except Exception:  # noqa: BLE001
            pass
