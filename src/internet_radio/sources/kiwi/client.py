"""KiwiSDR の音声チャンネルに接続するクライアント。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import AsyncIterator

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import (
    ConnectionClosed,
    InvalidHandshake,
    InvalidStatus,
    InvalidURI,
)

from ...audio import ImaAdpcmDecoder, be16_to_le16, decode_waterfall
from ...config import USER_AGENT
from ..base import (
    AudioFrame,
    InvalidTuning,
    ReceiverBusy,
    ReceiverLimit,
    ReceiverUnreachable,
    SourceError,
    TuneParams,
    WaterfallFrame,
    WaterfallUnavailable,
    WaterfallView,
)
from . import protocol

log = logging.getLogger(__name__)

# 圧縮なしで送るように頼んだ後、読めない行がこれだけ続いたら諦める（毎秒23回で約2秒）
WF_MAX_UNREADABLE = 46


class _KiwiConnect(connect):
    """KiwiSDR のプロキシ（*.proxy.kiwisdr.com）は http:// のアドレスへ転送してくるので、
    ws:// に読み替えて転送に従う。"""

    def process_redirect(self, exc: Exception) -> Exception | str:
        if isinstance(exc, InvalidStatus):
            headers = exc.response.headers
            location = headers.get("Location", "")
            if location.startswith(("http://", "https://")):
                del headers["Location"]
                headers["Location"] = "ws" + location[len("http"):]
        return super().process_redirect(exc)


async def _close_ws(ws: ClientConnection, timeout: float = 3.0) -> None:
    """WebSocket を閉じる。閉じ終わるまで、届いたデータを読み捨てる。

    受信を止めた後も受信機は音声を送ってくるので、読まないでいると受け取り口が詰まり、
    受信機からの「閉じる」の返事を受け取れずに時間切れまで待たされる。
    """

    async def drain() -> None:
        with contextlib.suppress(Exception):
            async for _ in ws:
                pass

    drainer = asyncio.create_task(drain())
    try:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), timeout)
    finally:
        drainer.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await drainer


_last_tstamp = 0


def _new_tstamp() -> int:
    """接続ごとに重ならない URL のタイムスタンプ（ミリ秒）。

    KiwiSDR は同じ IP・同じタイムスタンプの SND と W/F を「対」として扱う（rx_server.cpp）。
    ウォーターフォール付きの枠に移るとき、今の接続を開いたまま新しい接続を開くので、
    タイムスタンプが重なると新しい W/F が今の SND と対にされる。その W/F を閉じると（枠の確保に失敗したときなど）、
    受信機は今の SND まで理由を送らずに切ってしまう。秒単位だと同じ秒に作った接続で重なるため、
    ミリ秒にして、さらに前の値より必ず大きくする。
    """
    global _last_tstamp
    _last_tstamp = max(int(time.time() * 1000), _last_tstamp + 1)
    return _last_tstamp


class KiwiClient:
    """KiwiSDR の1チャンネル（受信枠1つ）を使う接続。

    waterfall=True のときは、ウォーターフォール付きの枠をもらうために W/F を先に開き、
    同じタイムスタンプで SND を開く。受信機は同じタイムスタンプの2本を1つの枠として扱う。
    waterfall=False のときは SND だけを開く（受信機はウォーターフォールのない枠を優先して割り当てる）。
    """

    def __init__(
        self,
        host: str,
        port: int,
        ident_user: str = "",
        password: str = "",
        connect_timeout: float = 20.0,  # 遠い受信機やプロキシ経由は数秒かかることがある
        keepalive_interval: float = 5.0,
        waterfall: WaterfallView | None = None,
        waterfall_timeout: float = 5.0,
    ) -> None:
        self.host = host
        self.port = port
        self.ident_user = ident_user
        self.password = password
        self.connect_timeout = connect_timeout
        self.keepalive_interval = keepalive_interval
        self.waterfall = waterfall
        self.waterfall_timeout = waterfall_timeout
        self.sample_rate: float = 12000.0
        self.freq_offset_khz = 0.0
        self.bandwidth_khz: float | None = None
        self.zoom_max = 14
        self.wf_cal = 0
        self.wf_fps: int | None = None
        self._ws: ClientConnection | None = None
        self._wf_ws: ClientConnection | None = None
        self._wf_paused = False
        self._wf_plain = False  # 圧縮なしで送るように頼んだか
        self._wf_unreadable = 0  # 読めない行が続いた数
        self._keepalive_task: asyncio.Task | None = None
        self._decoder = ImaAdpcmDecoder()
        self._closed = False
        self._ts = _new_tstamp()
        # 受信機側から切られたときの理由（受信機が送ってきた MSG か、WebSocket の close）
        self.end_reason: str | None = None
        self.rx_chan: int | None = None  # 受信機が割り当てた枠の番号
        self._limit: ReceiverLimit | None = None
        self.busy_channels: frozenset[int] | None = None  # 使用中の枠の番号（利用者一覧から）
        self._limit_at = 0.0  # _limit を受け取った時刻（time.monotonic）

    def _url(self, stream: str) -> str:
        return f"ws://{self.host}:{self.port}/{self._ts}/{stream}"

    @property
    def url(self) -> str:
        return self._url("SND")

    async def connect(self, params: TuneParams) -> None:
        try:
            await asyncio.wait_for(self._handshake(params), self.connect_timeout)
        except SourceError:
            await self.close()
            raise
        except (asyncio.TimeoutError, TimeoutError) as e:
            await self.close()
            raise ReceiverUnreachable(
                f"受信機が {self.connect_timeout:.0f} 秒以内に応答しませんでした"
            ) from e
        except (OSError, InvalidHandshake, InvalidURI, ConnectionClosed) as e:
            await self.close()
            raise ReceiverUnreachable(f"受信機に接続できませんでした: {e}") from e
        self._keepalive_task = asyncio.create_task(self._keepalive_loop())

    async def _open(self, stream: str) -> ClientConnection:
        return await _KiwiConnect(
            self._url(stream),
            user_agent_header=USER_AGENT,
            ping_interval=None,  # 生存確認は KiwiSDR 流の keepalive で行う
            max_size=None,
            open_timeout=None,  # 全体を connect_timeout で区切る
        )

    async def _handshake(self, params: TuneParams) -> None:
        if self.waterfall is not None:
            try:
                await asyncio.wait_for(self._open_waterfall(), self.waterfall_timeout)
            except (asyncio.TimeoutError, TimeoutError) as e:
                # 空きがないとき、受信機は何も返さずに待たせることがある
                raise WaterfallUnavailable(
                    "ウォーターフォール付きの枠を確保できませんでした（受信機の応答なし）"
                ) from e
        self._ws = await self._open("SND")
        await self._send(protocol.auth(self.password))
        # sample_rate と audio_rate の両方を受け取ったら受信を始める。
        # 実機は sample_rate → (freq_offset, bandwidth など) → audio_rate の順に送ってくるので、
        # audio_rate まで待てば周波数オフセットと帯域もわかっている
        got_sample_rate = got_audio_rate = False
        while not (got_sample_rate and got_audio_rate):
            tag, body = protocol.split_tag(await self._ws.recv())
            if tag != "MSG":
                continue
            for name, value in protocol.parse_msg(body):
                error = protocol.error_for_msg(name, value)
                if error is not None:
                    raise error
                self._apply_param(name, value)
                if name == "audio_rate" and value:
                    # AR OK を返さないと音声が流れてこない
                    await self._send(protocol.ar_ok(int(float(value))))
                    got_audio_rate = True
                elif name == "sample_rate" and value:
                    got_sample_rate = True
        await self._start_receiving(params)
        if self.waterfall is not None:
            await self._start_waterfall(self.waterfall)

    async def _open_waterfall(self) -> None:
        """ウォーターフォール付きの枠をもらう。空いていなければ WaterfallUnavailable。"""
        try:
            self._wf_ws = await self._open("W/F")
            await self._send_wf(protocol.auth(self.password))
            while True:
                tag, body = protocol.split_tag(await self._wf_ws.recv())
                if tag != "MSG":
                    continue
                params = protocol.parse_msg(body)
                for name, value in params:
                    error = protocol.error_for_msg(name, value)
                    if isinstance(error, ReceiverBusy):
                        raise WaterfallUnavailable("ウォーターフォール付きの枠が空いていません")
                    if error is not None:
                        raise error
                    self._apply_param(name, value)
                if any(name == "wf_setup" for name, _ in params):
                    return
        except ConnectionClosed as e:
            # 空きがないとき、受信機は理由を告げずに切ることがある
            raise WaterfallUnavailable("ウォーターフォール付きの枠が空いていません") from e

    async def _start_receiving(self, params: TuneParams) -> None:
        self._check_range(params)
        # R20: 受信機の回線を節約するため ADPCM 圧縮で受ける
        await self._send(protocol.compression(True))
        if self.ident_user:
            await self._send(protocol.ident_user(self.ident_user))
        await self._send(protocol.mod(params, self.freq_offset_khz))
        await self._send(protocol.AGC_DEFAULT)
        await self._send(protocol.SQUELCH_OFF)
        for msg in protocol.GEN_OFF:
            await self._send(msg)
        await self._send(protocol.KEEPALIVE)

    async def _start_waterfall(self, view: WaterfallView) -> None:
        for msg in protocol.WF_SETUP:
            await self._send_wf(msg)
        await self.set_waterfall_view(view)
        await self._send_wf(protocol.KEEPALIVE)

    def _note_msg(self, stream: str, name: str, value: str | None) -> None:
        """受信中の MSG を処理する。切断理由の MSG は覚えておく。"""
        reason = protocol.disconnect_reason(name, value)
        if reason is not None:
            log.info("受信機からの通知（%s %s）: %s=%s", self.url, stream, name, value)
            if self.end_reason is None:
                self.end_reason = reason
            return
        self._apply_param(name, value)

    def _note_users(self, value: str) -> None:
        self._limit = protocol.parse_user_limit(value, self.rx_chan)
        self.busy_channels = protocol.parse_busy_channels(value)
        self._limit_at = time.monotonic()

    @property
    def receiver_limit(self) -> ReceiverLimit | None:
        """受信機側の時間制限の残り。最後に受け取ってからの経過時間を差し引く。"""
        if self._limit is None:
            return None
        elapsed = int(time.monotonic() - self._limit_at)
        return ReceiverLimit(self._limit.kind, max(0, self._limit.remaining_seconds - elapsed))

    async def ack_inactivity(self) -> None:
        """人が「まだ聴いています」と押したときだけ呼ぶ。公式画面の警告を閉じたときと同じ合図を送る。"""
        await self._send(protocol.INACTIVITY_ACK)
        await self._send(protocol.GET_USERS)  # 戻った残り時間をすぐ受け取る

    def _note_close(self, stream: str, ws: ClientConnection) -> None:
        """WebSocket が閉じられたことを記録する。理由がまだなければ close の内容を理由にする。"""
        if self._closed:
            return  # 自分から閉じた
        code, text = ws.close_code, ws.close_reason or ""  # 1006 = 終了の通知なしに途切れた
        log.info("受信機が %s を閉じました（%s） code=%s reason=%r", stream, self.url, code, text)
        if self.end_reason is None and stream == "SND":
            if text:
                self.end_reason = f"受信機側から接続が切られました（{text}）"
            elif code == 1006:
                self.end_reason = "受信機との通信が途切れました（終了の通知なし）"
            else:
                self.end_reason = f"受信機側から接続が切られました（理由の通知なし、code={code}）"

    def _apply_param(self, name: str, value: str | None) -> None:
        if value is None:
            return
        try:
            if name == "sample_rate":
                self.sample_rate = float(value)
            elif name == "freq_offset":
                self.freq_offset_khz = float(value)
            elif name == "bandwidth":
                self.bandwidth_khz = float(value) / 1000
            elif name == "zoom_max":
                self.zoom_max = int(value)
            elif name == "wf_cal":
                self.wf_cal = int(value)
            elif name == "wf_fps":
                self.wf_fps = int(value)
            elif name == "rx_chan":
                self.rx_chan = int(value)
        except ValueError:
            log.warning("解釈できない値: %s=%s", name, value)

    def _check_range(self, params: TuneParams) -> None:
        if self.bandwidth_khz is None:
            return
        low = self.freq_offset_khz
        high = self.freq_offset_khz + self.bandwidth_khz
        if not (low <= params.freq_khz <= high):
            raise InvalidTuning(
                f"この受信機で受けられるのは {low:.0f}〜{high:.0f} kHz です: {params.freq_khz}"
            )

    async def tune(self, params: TuneParams) -> None:
        self._check_range(params)
        await self._send(protocol.mod(params, self.freq_offset_khz))

    # ------------------------------------------------------------ ウォーターフォール

    @property
    def has_waterfall(self) -> bool:
        return self._wf_ws is not None and not self._closed and not self._wf_paused

    @property
    def full_span_khz(self) -> float:
        return self.bandwidth_khz or 30000.0

    def clamp_view(self, view: WaterfallView) -> WaterfallView:
        """ズームを受信機の範囲に収め、表示範囲が受信帯域からはみ出さないように中心を寄せる。"""
        zoom = max(0, min(self.zoom_max, int(view.zoom)))
        span = self.full_span_khz / (1 << zoom)
        low = self.freq_offset_khz + span / 2
        high = self.freq_offset_khz + self.full_span_khz - span / 2
        center = min(max(view.center_khz, low), high)
        return WaterfallView(zoom, center, view.speed)

    async def set_waterfall_view(self, view: WaterfallView) -> WaterfallView:
        if not self.has_waterfall:
            raise WaterfallUnavailable("ウォーターフォールを受信していません")
        view = self.clamp_view(view)
        self.waterfall = view
        await self._send_wf(protocol.wf_view(view.zoom, view.center_khz - self.freq_offset_khz))
        await self._send_wf(protocol.wf_speed(view.speed))
        return view

    @property
    def waterfall_paused(self) -> bool:
        """止めてある（開いたままの）ウォーターフォールの接続があるか。"""
        return self._wf_ws is not None and self._wf_paused and not self._closed

    async def attach_waterfall(self, view: WaterfallView) -> WaterfallView:
        """今の音声の接続にウォーターフォールを付け足す（KiwiSDR 公式画面と同じやり方）。

        同じタイムスタンプで W/F を開くと、受信機は今の SND と一組として扱い、今の枠でウォーターフォールを送る。
        2本目の接続を開かないので、同じIPからの複数の接続を禁止している受信機でも使える。
        今の枠がウォーターフォールを使える番号（0〜wf_chans-1）のときだけ呼ぶこと。
        失敗しても W/F は閉じない（閉じると受信機は対になった音声まで理由なしに切る）。止めたまま開いておく。
        """
        if self._closed:
            raise WaterfallUnavailable("受信機に接続していません")
        if self._wf_ws is None:
            try:
                await asyncio.wait_for(self._open_waterfall(), self.waterfall_timeout)
            except (asyncio.TimeoutError, TimeoutError) as e:
                self._wf_paused = True
                raise WaterfallUnavailable(
                    "ウォーターフォールを付け足せませんでした（受信機の応答なし）"
                ) from e
            except SourceError:
                self._wf_paused = True
                raise
        self._wf_paused = False
        self._wf_plain, self._wf_unreadable = False, 0
        await self._start_waterfall(view)
        return self.waterfall or view

    async def stop_waterfall(self) -> None:
        """ウォーターフォールの受信だけを止める（音声は続ける）。

        ウォーターフォールの WebSocket は閉じない。KiwiSDR は対になった W/F の接続が閉じられると、
        音声の接続も理由を送らずに切ってしまう（rx_waterfall.cpp: kick → 音声側の stop_data）。
        そこで速度 0（送信停止）を送って開いたままにし、keepalive も続ける。
        """
        if self._wf_ws is None or self._wf_paused:
            return
        self._wf_paused = True
        with contextlib.suppress(Exception):
            await self._send_to(self._wf_ws, protocol.WF_SPEED_OFF)

    async def _readable(self, wf: protocol.WfFrame) -> bool:
        """読める形の行か。圧縮の形式が標準と違う受信機には、圧縮なしで送るように1回だけ頼む。

        標準と違うものをそのまま解凍すると、でたらめな値になり、ウォーターフォールが真っ白に見える。
        """
        if len(wf.data) == (protocol.WF_COMPRESSED_BYTES if wf.compressed else protocol.WF_BINS):
            self._wf_unreadable = 0
            return True
        self._wf_unreadable += 1
        if not self._wf_plain:
            self._wf_plain = True
            log.info(
                "%s:%d のウォーターフォールは圧縮の形式が標準と違うため、圧縮なしで受けます（圧縮=%s %dバイト 先頭 %s）",
                self.host, self.port, wf.compressed, len(wf.data), wf.data[:48].hex(),
            )  # fmt: skip
            await self._send_wf(protocol.WF_UNCOMPRESSED)
        elif self._wf_unreadable > WF_MAX_UNREADABLE:
            log.warning("%s:%d のウォーターフォールを読めません（%dバイト）", self.host, self.port, len(wf.data))
            await self.stop_waterfall()
            raise WaterfallUnavailable("この受信機のウォーターフォールは、読めない形式で送られてきます")
        return False

    def _wf_frame(self, wf: protocol.WfFrame) -> WaterfallFrame:
        bins = decode_waterfall(wf.data) if wf.compressed else wf.data
        if self.wf_cal:
            cal = self.wf_cal
            bins = bytes(min(255, max(0, b + cal)) for b in bins)
        full = self.full_span_khz
        start = wf.x_bin * full / (protocol.WF_BINS << self.zoom_max)
        return WaterfallFrame(
            start_khz=self.freq_offset_khz + start,
            span_khz=full / (1 << wf.zoom),
            bins=bins[: protocol.WF_BINS],
        )

    async def waterfall_frames(self) -> AsyncIterator[WaterfallFrame]:
        ws = self._wf_ws
        if ws is None:
            return
        try:
            async for message in ws:
                tag, body = protocol.split_tag(message)
                if tag == "W/F":
                    try:
                        wf = protocol.parse_wf(body)
                    except ValueError:
                        continue
                    if await self._readable(wf):
                        yield self._wf_frame(wf)
                elif tag == "MSG":
                    for name, value in protocol.parse_msg(body):
                        self._note_msg("W/F", name, value)
        except ConnectionClosed:
            pass
        # 正常な close では例外にならずに for を抜けるので、どちらの場合もここで記録する
        self._note_close("W/F", ws)

    # ------------------------------------------------------------ 音声

    async def frames(self) -> AsyncIterator[AudioFrame]:
        ws = self._ws
        if ws is None:
            return
        try:
            async for message in ws:
                tag, body = protocol.split_tag(message)
                if tag == "SND":
                    try:
                        snd = protocol.parse_snd(body)
                    except ValueError:
                        continue
                    if snd.compressed:
                        pcm = self._decoder.decode(snd.data)
                    else:
                        pcm = be16_to_le16(snd.data)
                    yield AudioFrame(pcm, snd.rssi_dbm)
                elif tag == "MSG":
                    if body[1:].startswith(b"user_cb="):
                        # JSON の中の文字列はURLエンコード済みなので、デコードせずにそのまま読む
                        self._note_users(body[9:].decode("utf-8", "replace"))
                        continue
                    for name, value in protocol.parse_msg(body):
                        self._note_msg("SND", name, value)
        except ConnectionClosed:
            pass
        self._note_close("SND", ws)

    async def _keepalive_loop(self) -> None:
        # R21: 接続維持に必要な keepalive だけを定期的に送る
        try:
            while True:
                await asyncio.sleep(self.keepalive_interval)
                await self._send(protocol.KEEPALIVE)
                await self._send(protocol.GET_USERS)  # 受信機側の制限の残り時間を知るため
                if self._wf_ws is not None:
                    await self._send_wf(protocol.KEEPALIVE)
        except (SourceError, asyncio.CancelledError):
            pass

    async def _send(self, message: str) -> None:
        await self._send_to(self._ws, message)

    async def _send_wf(self, message: str) -> None:
        await self._send_to(self._wf_ws, message)

    async def _send_to(self, ws: ClientConnection | None, message: str) -> None:
        if ws is None or self._closed:
            raise ReceiverUnreachable("受信機との接続は閉じています")
        try:
            await ws.send(message)
        except ConnectionClosed as e:
            raise ReceiverUnreachable("受信機との接続が切れました") from e

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._keepalive_task
        for ws in (self._wf_ws, self._ws):
            if ws is not None:
                await _close_ws(ws)
