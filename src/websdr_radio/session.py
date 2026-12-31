"""受信接続（常に1本だけ）の管理。

- 節度ルール（時間上限・混雑時の短縮・無人切断）の監視
- 複数の聴取者への配信、直近の音声の保持、録音
- 切断理由の記録
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import re
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from pathlib import Path
from typing import AsyncIterator, Awaitable, Callable, Protocol

from . import policy
from . import waterfall as wfcalc
from .audio import RingBuffer, WavRecorder, wav_bytes
from .sources.base import (
    AudioFrame,
    AudioSource,
    InvalidTuning,
    NoMultipleConnections,
    ReceiverBusy,
    ReceiverDown,
    ReceiverUnreachable,
    SourceError,
    TuneParams,
    WaterfallFrame,
    WaterfallView,
)
from .sources.kiwi.directory import ReceiverStatus, StatusFetcher

log = logging.getLogger(__name__)

# factory(host, port, waterfall) waterfall=None なら音声だけの接続
SourceFactory = Callable[..., AudioSource]

# ウォーターフォールを最後の人が閉じてから、ウォーターフォール付きの枠を手放すまでの猶予（再読み込み対策）
WATERFALL_RELEASE_GRACE = 10.0
WATERFALL_RETRY_INTERVAL = timedelta(minutes=1)
# 同じIPからの2本目の接続を禁止している受信機で、今の枠がウォーターフォールを使えない枠のとき
NO_DUP_DETAIL = (
    "この受信機は同じIPアドレスからの複数の接続を禁止しているため、"
    "ウォーターフォールを使える枠に移れません（今の枠はウォーターフォールを使えない枠です）"
)
Clock = Callable[[], datetime]


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class EndReason(str, Enum):
    USER = "user"  # 利用者による切断
    TIME_LIMIT = "time_limit"  # 時間上限
    IDLE = "idle"  # 無人
    REMOTE = "remote_disconnect"  # 受信機側から切断
    SWITCHED = "switched"  # 別の受信機への切替
    ERROR = "error"
    SHUTDOWN = "shutdown"  # このサーバーの停止


class NotConnected(Exception):
    """接続していないのに接続が必要な操作をした（E5）。"""


class Conflict(Exception):
    """状態と合わない操作（録音中に録音開始など、E9）。"""


def _limit_dict(limit) -> dict | None:
    if limit is None:
        return None
    return {
        "kind": limit.kind,
        "remaining_seconds": limit.remaining_seconds,
        "can_extend": limit.kind == "inactivity",  # 24時間の制限は延ばせない
    }


class ScanStopped(Exception):
    """人の操作で、信号を探すのを途中で止めた。"""


class NoAudio(Exception):
    """まだ音声がない（E6）。"""


@dataclass(frozen=True)
class EndInfo:
    reason: EndReason
    at: datetime
    host: str
    port: int
    detail: str | None = None

    def to_dict(self) -> dict:
        return {
            "reason": self.reason.value,
            "at": self.at.isoformat(),
            "receiver": {"host": self.host, "port": self.port},
            "detail": self.detail,
        }


_LISTENER_CLOSED = object()


class Listener:
    """音声を受け取る1人の聴取者。追いつかないときは古いデータを捨てる（E11）。"""

    def __init__(self, maxsize: int = 64) -> None:
        self.queue: asyncio.Queue = asyncio.Queue(maxsize)
        self.dropped = 0

    def push(self, item: object) -> None:
        if self.queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self.queue.get_nowait()
                self.dropped += 1
        self.queue.put_nowait(item)

    def close(self) -> None:
        """聴取者側が切断したことをキューの読み手に知らせる。"""
        self.push(_LISTENER_CLOSED)

    @staticmethod
    def is_closed_marker(item: object) -> bool:
        return item is _LISTENER_CLOSED


@dataclass
class _Recording:
    recorder: WavRecorder
    started_at: datetime

    def to_dict(self) -> dict:
        return {
            "name": self.recorder.path.name,
            "started_at": self.started_at.isoformat(),
            "seconds": round(self.recorder.seconds, 1),
            "bytes": self.recorder.bytes_written,
        }


# 信号を探して周波数を移った直後に、読み捨てる音の長さ（移る前の音がまだ届くため）。
# 短いと、遅れの大きい受信機で前の場所の音を聞いて判断してしまう
SCAN_SETTLE_S = 1.2
SCAN_AUDIO_TIMEOUT_S = 5.0


@dataclass
class _Scan:
    """信号を探している間の音声の受け取り口。None は中止または切断の合図。"""

    queue: asyncio.Queue[bytes | None] = field(default_factory=asyncio.Queue)
    stopped: bool = False
    hearing: dict | None = None  # 今聞いている範囲（画面に出す）
    finished: asyncio.Event = field(default_factory=asyncio.Event)  # 元の周波数に戻し終えた

    def stop(self) -> None:
        self.stopped = True
        self.queue.put_nowait(None)


@dataclass
class _Session:
    host: str
    port: int
    name: str
    params: TuneParams
    source: AudioSource
    started_at: datetime
    deadline: datetime
    last_activity: datetime
    last_status_check: datetime
    users: int | None
    users_max: int | None
    band: tuple[float, float] | None
    ring: RingBuffer
    listeners: set[Listener] = field(default_factory=set)
    recording: _Recording | None = None
    scan: _Scan | None = None  # 信号を探している間だけ
    rssi_dbm: float | None = None
    reader_task: asyncio.Task | None = None
    watchdog_task: asyncio.Task | None = None
    ended: bool = False
    # ウォーターフォール
    wf_listeners: set[Listener] = field(default_factory=set)
    # off / pending（枠を確保中） / wide（受信機のウォーターフォール） / audio（受信音から計算）
    wf_mode: str = "off"
    wf_detail: str | None = None
    wf_view: WaterfallView | None = None
    wf_last: WaterfallFrame | None = None
    wf_recent: deque[tuple[datetime, WaterfallFrame]] = field(default_factory=lambda: deque(maxlen=200))
    wf_task: asyncio.Task | None = None
    wf_release_task: asyncio.Task | None = None
    wf_chans: int | None = None  # この受信機のウォーターフォール枠の数（公開一覧から）
    wf_last_try: datetime | None = None  # 最後にウォーターフォール枠を取りに行った時刻
    wf_no_dup: bool = False  # 受信機が同じIPからの2本目の接続を禁止している（badp=5 で断られた）

    def tasks(self) -> list[asyncio.Task]:
        return [
            t
            for t in (self.reader_task, self.watchdog_task, self.wf_task, self.wf_release_task)
            if t is not None
        ]


class StreamObserver(Protocol):
    """受信の流れを知らせる相手（解析プラグイン）。受け取るだけで、受信機は操作しない。"""

    def on_start(self, params: TuneParams, sample_rate: float, label: str) -> None: ...

    def on_tune(self, params: TuneParams, sample_rate: float) -> None: ...

    def on_frame(self, frame: AudioFrame) -> None: ...

    def on_gap(self) -> None: ...

    def on_end(self, info: EndInfo) -> None: ...

    def watchers(self) -> int: ...


_RECORDING_NAME = re.compile(r"^[A-Za-z0-9._\-]+\.wav$")


class SessionManager:
    def __init__(
        self,
        source_factory: SourceFactory,
        status_fetcher: StatusFetcher,
        recordings_dir: Path,
        clock: Clock = utcnow,
        tick: float = 1.0,
        status_interval: timedelta = policy.STATUS_CHECK_INTERVAL,
        waterfall_grace: float = WATERFALL_RELEASE_GRACE,
    ) -> None:
        self._source_factory = source_factory
        self._status_fetcher = status_fetcher
        self.recordings_dir = recordings_dir
        self._clock = clock
        self._tick = tick
        self._status_interval = status_interval
        self._waterfall_grace = waterfall_grace
        self._session: _Session | None = None
        self._last_end: EndInfo | None = None
        self._lock = asyncio.Lock()
        self.observer: StreamObserver | None = None

    def _notify(self, method: str, *args: object) -> None:
        """解析プラグインに受信の流れを知らせる。そちらの不具合で受信を止めない。"""
        if self.observer is None:
            return
        try:
            getattr(self.observer, method)(*args)
        except Exception:  # noqa: BLE001
            log.exception("解析プラグインへの通知に失敗しました: %s", method)

    # ------------------------------------------------------------ 接続と切断

    async def start(
        self,
        host: str,
        port: int,
        freq_khz: float,
        mode: str,
        low_cut: int | None = None,
        high_cut: int | None = None,
        max_minutes: int | None = None,
    ) -> dict:
        params = TuneParams.build(freq_khz, mode, low_cut, high_cut)
        async with self._lock:
            # R12: 接続前に空きを確認する。満室・停止中なら今の接続は残したまま断る
            status = await self._fetch_status(host, port)
            band = None
            if status is not None:
                if status.offline:
                    raise ReceiverDown("受信機は停止中です")
                if status.full:
                    raise ReceiverBusy(
                        f"受信機が満室です（{status.users}/{status.users_max}）"
                    )
                if status.band_low_khz is not None and status.band_high_khz is not None:
                    band = (status.band_low_khz, status.band_high_khz)
            _check_band(params, band)
            free = (
                policy.free_slots_before_join(status.users, status.users_max)
                if status is not None
                else None
            )

            # R11: 接続は全体で1本だけ。別の受信機に移るときは前の接続を切る
            if self._session is not None:
                await self._end(self._session, EndReason.SWITCHED)

            source = self._source_factory(host, port, waterfall=None)
            try:
                await source.connect(params)
            except SourceError:
                await source.close()
                raise
            except Exception as e:  # noqa: BLE001
                await source.close()
                raise ReceiverUnreachable(f"受信機に接続できませんでした: {e}") from e

            now = self._clock()
            session = _Session(
                host=host,
                port=port,
                name=status.name if status is not None else "",
                params=params,
                source=source,
                started_at=now,
                deadline=policy.initial_deadline(now, free, max_minutes),
                last_activity=now,
                last_status_check=now,
                # 接続後の /status には自分も数えられるので、表示もそれに合わせる
                users=None if status is None or status.users is None else status.users + 1,
                users_max=None if status is None else status.users_max,
                band=band,
                ring=RingBuffer(source.sample_rate),
            )
            self._session = session
            self._notify("on_start", params, source.sample_rate, f"{host}:{port}")
            session.reader_task = asyncio.create_task(self._reader(session))
            session.watchdog_task = asyncio.create_task(self._watchdog(session))
            log.info(
                "接続: %s:%d %.3f kHz %s（終了予定 %s）",
                host, port, params.freq_khz, params.mode, session.deadline.isoformat(),
            )
            return self.status()

    async def stop(self, reason: EndReason = EndReason.USER) -> dict:
        async with self._lock:
            session = self._require()
            await self._end(session, reason)
            return self.status()

    async def shutdown(self) -> None:
        if self._session is not None:
            await self._end(self._session, EndReason.SHUTDOWN)

    async def ack_inactivity(self) -> dict:
        """受信機の無操作時間の制限を、人の操作で延ばす（公式画面の警告を閉じるのと同じ）。"""
        session = self._require()
        limit = getattr(session.source, "receiver_limit", None)
        if limit is None or limit.kind != "inactivity":
            raise Conflict("この受信機には延ばせる無操作時間の制限がありません")
        try:
            await session.source.ack_inactivity()
        except Exception:
            if session.ended:
                raise NotConnected("受信機に接続していません") from None
            raise
        return self.status()

    async def tune(
        self,
        freq_khz: float | None = None,
        mode: str | None = None,
        low_cut: int | None = None,
        high_cut: int | None = None,
    ) -> dict:
        session = self._require()
        current = session.params
        new_mode = (mode or current.mode).lower()
        if new_mode == current.mode:
            # モードが同じなら、指定のないパスバンドは今の値を保つ
            low_cut = current.low_cut if low_cut is None else low_cut
            high_cut = current.high_cut if high_cut is None else high_cut
        params = TuneParams.build(
            current.freq_khz if freq_khz is None else freq_khz, new_mode, low_cut, high_cut
        )
        _check_band(params, session.band)
        if session.scan is not None:
            # 探している途中でも、人の操作を優先する。元に戻す指示が後から届かないように、終わるのを待つ
            scan = session.scan
            scan.stop()
            await scan.finished.wait()
        try:
            await session.source.tune(params)
        except Exception:
            # 切断と同時に操作した場合は「接続していない」として返す
            if session.ended:
                raise NotConnected("受信機に接続していません") from None
            raise
        if session.ended:
            raise NotConnected("受信機に接続していません")
        session.params = params
        if params != current:
            self._notify("on_tune", params, session.source.sample_rate)
        self.touch()
        await self._follow_tuning(session)
        return self.status()

    # ------------------------------------------------------------ 信号を探す

    @contextlib.asynccontextmanager
    async def scan(self) -> AsyncIterator[Callable[[TuneParams, float, float | None], Awaitable[bytes]]]:
        """あちこちの周波数を短く聞く。with の中で listen(params, 秒数) を呼ぶと、そこの音声が返る。

        人がボタンを押したときだけ使うこと。回数と時間は呼ぶ側で限る。
        この間は、解析プラグインに音声を渡さず、画面の周波数も変えない。終わると元の周波数に戻る。
        """
        session = self._require()
        if session.recording is not None:
            raise Conflict("録音中は、周波数を動かして信号を探せません")
        if session.scan is not None:
            raise Conflict("もう信号を探しています")
        scan = session.scan = _Scan()
        self.touch()
        try:
            yield lambda params, seconds, checking_khz=None: self._listen_at(
                session, scan, params, seconds, checking_khz
            )
        finally:
            try:
                if not session.ended:
                    with contextlib.suppress(Exception):
                        await session.source.tune(session.params)
            finally:
                session.scan = None
                scan.finished.set()
                self._notify("on_gap")
                self.touch()

    async def _listen_at(
        self, session: _Session, scan: _Scan, params: TuneParams, seconds: float,
        checking_khz: float | None,
    ) -> bytes:
        _check_band(params, session.band)
        if scan.stopped:
            raise ScanStopped()
        if session.ended:
            raise NotConnected("受信機に接続していません")
        scan.hearing = {
            "low_khz": round(params.carrier_khz + params.low_cut / 1000, 2),
            "high_khz": round(params.carrier_khz + params.high_cut / 1000, 2),
            "checking_khz": checking_khz,
        }
        await session.source.tune(params)
        while not scan.queue.empty():
            scan.queue.get_nowait()
        if scan.stopped:
            raise ScanStopped()
        rate = session.source.sample_rate
        skip, want = (int(s * rate) * 2 for s in (SCAN_SETTLE_S, seconds))
        heard = b""
        while len(heard) < skip + want:
            try:
                pcm = await asyncio.wait_for(scan.queue.get(), SCAN_AUDIO_TIMEOUT_S)
            except TimeoutError:
                raise Conflict("音声が届かないため、探すのをやめました") from None
            if pcm is None:
                if session.ended:
                    raise NotConnected("受信機に接続していません")
                raise ScanStopped()
            heard += pcm
        return heard[skip : skip + want]

    def stop_scan(self) -> bool:
        """探すのを途中で止める。探していなければ False。"""
        session = self._require()
        if session.scan is None:
            return False
        session.scan.stop()
        return True

    # ------------------------------------------------------------ ウォーターフォール

    async def open_waterfall(self) -> Listener:
        """ウォーターフォールを見る人を加える。最初の1人で受信機のウォーターフォールを使い始める。"""
        session = self._require()
        listener = Listener(maxsize=16)
        session.wf_listeners.add(listener)
        self.touch()
        if session.wf_release_task is not None:
            session.wf_release_task.cancel()
            session.wf_release_task = None
        if session.wf_mode == "off":
            self._try_wide(session)
        else:
            listener.push(self._waterfall_event(session))
        return listener

    def retry_waterfall(self) -> dict:
        """表示できなかったウォーターフォールを、もう一度取りに行く（人のボタン操作）。"""
        session = self._require()
        if session.wf_mode == "audio" and session.wf_listeners:
            self._try_wide(session)
        return self.waterfall_status()

    def set_waterfall_slots(self, wf_chans: int | None) -> None:
        """受信機のウォーターフォール枠の数を知らせる（公開一覧の「rx8.wf3」の 3）。"""
        if self._session is not None and wf_chans is not None:
            self._session.wf_chans = wf_chans

    def _wf_usage(self, session: _Session) -> tuple[int, int] | None:
        """(使用中, 全体) のウォーターフォール枠の数。わからなければ None。"""
        busy = getattr(session.source, "busy_channels", None)
        if session.wf_chans is None or busy is None:
            return None
        return sum(1 for i in busy if i < session.wf_chans), session.wf_chans

    def _can_attach(self, session: _Session) -> bool:
        """今の接続にウォーターフォールを付け足せるか（今の枠がウォーターフォールを使える番号か）。"""
        source = session.source
        if not hasattr(source, "attach_waterfall"):
            return False
        if getattr(source, "waterfall_paused", False):
            return True  # 止めてあるウォーターフォールを再開する
        rx_chan = getattr(source, "rx_chan", None)
        return session.wf_chans is not None and rx_chan is not None and rx_chan < session.wf_chans

    def _try_wide(self, session: _Session) -> None:
        # 今の枠でウォーターフォールを使えるなら、使用中の枠の数は関係ない（自分の枠も数に入っている）
        if not self._can_attach(session):
            if session.wf_no_dup:
                # 2本目の接続は断られるとわかっているので、受信機に取りに行かない
                self._set_wf_mode(session, "audio", NO_DUP_DETAIL)
                return
            usage = self._wf_usage(session)
            if usage is not None and usage[0] >= usage[1]:
                # 空いていないとわかっているときは、受信機に枠を取りに行かない
                self._set_wf_mode(session, "audio", f"ウォーターフォール枠が{usage[1]}枠すべて使用中です")
                return
        session.wf_last_try = self._clock()
        # 枠の確保には数秒かかることがあるので、待っている間は pending を知らせる
        self._set_wf_mode(session, "pending", "ウォーターフォール付きの枠を確保しています")
        session.wf_task = asyncio.create_task(self._enable_wide(session))

    def close_waterfall(self, listener: Listener) -> None:
        """ウォーターフォールを見る人を外す。誰もいなくなったら少し待ってから枠を手放す。"""
        session = self._session
        if session is None or listener not in session.wf_listeners:
            return
        session.wf_listeners.discard(listener)
        self.touch()
        if not session.wf_listeners and session.wf_mode != "off" and session.wf_release_task is None:
            session.wf_release_task = asyncio.create_task(self._release_after_grace(session))

    async def set_waterfall_view(
        self,
        zoom: int | None = None,
        center_khz: float | None = None,
        speed: str | None = None,
    ) -> dict:
        session = self._require()
        if speed is not None and speed not in wfcalc.SPEEDS:
            raise InvalidTuning(f"速度は {', '.join(wfcalc.SPEEDS)} のどれかです: {speed}")
        base = session.wf_view or self._default_view(session)
        view = WaterfallView(
            base.zoom if zoom is None else zoom,
            base.center_khz if center_khz is None else center_khz,
            base.speed if speed is None else speed,
        )
        await self._apply_view(session, view)
        self.touch()
        return self.waterfall_status()

    def waterfall_status(self) -> dict:
        return self._waterfall_event(self._require())

    def waterfall_peaks(self, min_snr_db: float = 10.0, limit: int = 20) -> dict:
        """いまどこに信号が出ているか。受信機のウォーターフォールがあればそれを、なければ受信音を使う。"""
        session = self._require()
        if session.wf_mode == "wide" and session.wf_last is not None:
            return {"source": "waterfall", **wfcalc.waterfall_peaks(session.wf_last, min_snr_db, limit)}
        rate = session.source.sample_rate
        pcm = session.ring.last_seconds(1.0, rate)
        if not pcm:
            raise NoAudio("まだ音声を受信していません")
        return {"source": "audio", **wfcalc.audio_peaks(pcm, rate, session.params, min_snr_db, limit)}

    def recent_waterfall(self, seconds: float = 5.0) -> list[WaterfallFrame] | None:
        """直近の受信機のウォーターフォールの行（古い順）。使っていなければ None。"""
        session = self._require()
        if session.wf_mode == "pending":
            raise Conflict("ウォーターフォールの準備中です。数秒待ってから押してください")
        if session.wf_mode != "wide":
            return None
        since = self._clock() - timedelta(seconds=seconds)
        return [frame for at, frame in session.wf_recent if at >= since]

    def _full_span(self, session: _Session) -> float:
        return float(getattr(session.source, "full_span_khz", 30000.0))

    def _default_view(self, session: _Session) -> WaterfallView:
        return wfcalc.default_view(
            session.params, self._full_span(session), getattr(session.source, "zoom_max", 14)
        )

    def _waterfall_event(self, session: _Session) -> dict:
        view = session.wf_view or self._default_view(session)
        span = wfcalc.view_span_khz(view, self._full_span(session))
        return {
            "type": "mode",
            "mode": session.wf_mode,
            "detail": session.wf_detail,
            "view": {
                "zoom": view.zoom,
                "center_khz": view.center_khz,
                "start_khz": view.center_khz - span / 2,
                "span_khz": span,
                "speed": view.speed,
            },
            "fps": getattr(session.source, "wf_fps", None) if session.wf_mode == "wide" else None,
            "slots": self._slots(session),
            "listeners": len(session.wf_listeners),
        }

    def _auto_retry(self, session: _Session) -> bool:
        """枠に空きが出たら自動で取りに行くか。

        2本目の接続を禁止している受信機には取りに行かない。今の枠に付け足せる場合は、
        付け足しに失敗した理由が枠の空きとは関係ないので、自動では繰り返さない（「もう一度試す」は使える）。
        """
        return session.wf_chans is not None and not session.wf_no_dup and not self._can_attach(session)

    def _slots(self, session: _Session) -> dict:
        usage = self._wf_usage(session)
        busy = getattr(session.source, "busy_channels", None)
        return {
            "auto_retry": self._auto_retry(session),
            "wf_total": session.wf_chans,
            "wf_used": usage[0] if usage else None,
            "users": len(busy) if busy is not None else session.users,
            "users_max": session.users_max,
        }

    def _set_wf_mode(self, session: _Session, mode: str, detail: str | None = None) -> None:
        session.wf_mode = mode
        session.wf_detail = detail
        if mode != "wide":
            session.wf_last = None
            session.wf_recent.clear()
        event = self._waterfall_event(session)
        for listener in session.wf_listeners:
            listener.push(event)

    async def _apply_view(self, session: _Session, view: WaterfallView) -> None:
        if session.wf_mode == "wide":
            view = await session.source.set_waterfall_view(view)
        session.wf_view = view
        event = self._waterfall_event(session)
        for listener in session.wf_listeners:
            listener.push(event)

    async def _follow_tuning(self, session: _Session) -> None:
        """ウォーターフォールの左右の中央を、聞いている周波数（パスバンドの中央）に合わせる。"""
        view = session.wf_view
        if view is None:
            return
        center = wfcalc.listen_center_khz(session.params)
        if session.wf_mode != "wide":
            # 受信機のウォーターフォールを使っていないときは、次に使い始めるときの中心だけ合わせておく
            session.wf_view = WaterfallView(view.zoom, center, view.speed)
            return
        if abs(center - view.center_khz) > 0.001:
            with contextlib.suppress(SourceError):
                await self._apply_view(session, WaterfallView(view.zoom, center, view.speed))

    async def _enable_wide(self, session: _Session) -> None:
        """ウォーターフォール付きの枠に移る。空いていなければ受信音から計算する方式にする。"""
        async with self._lock:
            if session.ended or session.wf_mode != "pending":
                return
            view = session.wf_view or self._default_view(session)
            if self._can_attach(session):
                await self._attach_wide(session, view)
                return
            new = self._source_factory(session.host, session.port, waterfall=view)
            try:
                await new.connect(session.params)
            except SourceError as e:
                await new.close()
                log.info("ウォーターフォールを使えないため受信音から計算します: %s", e)
                detail = str(e)
                if isinstance(e, NoMultipleConnections):
                    session.wf_no_dup = True
                    detail = NO_DUP_DETAIL
                self._set_wf_mode(session, "audio", detail)
                return
            if session.ended or session.wf_mode != "pending":
                await new.close()
                return
            await self._swap_source(session, new)
            session.wf_view = getattr(new, "waterfall", None) or view
            self._set_wf_mode(session, "wide")
            log.info("ウォーターフォール付きの枠に移りました")

    async def _attach_wide(self, session: _Session, view: WaterfallView) -> None:
        """今の接続にウォーターフォールを付け足す（2本目の接続を開かない）。"""
        source = session.source
        try:
            view = await source.attach_waterfall(view)
        except SourceError as e:
            log.info("今の接続にウォーターフォールを付け足せませんでした: %s", e)
            self._set_wf_mode(session, "audio", str(e))
            return
        if session.ended or session.wf_mode != "pending" or session.source is not source:
            # 付け足している間に閉じられた。W/F は閉じずに止める（閉じると音声まで切られる）
            with contextlib.suppress(Exception):
                await source.stop_waterfall()
            return
        session.wf_view = view
        session.wf_task = asyncio.create_task(self._wf_reader(session))
        self._set_wf_mode(session, "wide")
        log.info("今の接続にウォーターフォールを付け足しました（枠 %s）", getattr(source, "rx_chan", "?"))

    async def _pause_wide(self, session: _Session) -> None:
        """ウォーターフォールの受信だけ止め、今の枠を使い続ける（W/F の接続は閉じない）。"""
        if session.wf_task is not None:
            session.wf_task.cancel()
            session.wf_task = None
        with contextlib.suppress(Exception):
            await session.source.stop_waterfall()
        self._set_wf_mode(session, "off")

    async def _release_after_grace(self, session: _Session) -> None:
        await asyncio.sleep(self._waterfall_grace)
        session.wf_release_task = None
        if session.ended or session.wf_listeners:
            return
        await self._disable_wide(session)

    async def _disable_wide(self, session: _Session) -> None:
        """ウォーターフォール付きの枠を手放し、音声だけの枠に戻る。"""
        async with self._lock:
            if session.ended or session.wf_listeners:
                return
            if session.wf_mode != "wide":
                self._set_wf_mode(session, "off")  # pending のまま閉じられた場合は確保を取りやめる
                return
            if session.wf_no_dup:
                # 2本目の接続は断られるので、音声だけの枠には移らずにウォーターフォールの受信だけ止める
                await self._pause_wide(session)
                log.info("ウォーターフォールの受信を止めました（同じIPからの複数の接続を禁止している受信機）")
                return
            new = self._source_factory(session.host, session.port, waterfall=None)
            try:
                await new.connect(session.params)
            except SourceError as e:
                await new.close()
                if isinstance(e, NoMultipleConnections):
                    session.wf_no_dup = True
                # 枠を移れなかったときは、ウォーターフォールの受信だけ止めて今の枠を使い続ける
                log.info("音声だけの枠に移れなかったため、ウォーターフォールの受信だけ止めます: %s", e)
                await self._pause_wide(session)
                return
            if session.ended:
                await new.close()
                return
            await self._swap_source(session, new)
            self._set_wf_mode(session, "off")
            log.info("ウォーターフォール付きの枠を手放しました")

    async def _swap_source(self, session: _Session, new: AudioSource) -> None:
        """受信接続を入れ替える。新しい接続を先に開いてから古い接続を閉じる（音の途切れを短くする）。"""
        old = session.source
        current = asyncio.current_task()
        old_tasks = [
            t for t in (session.reader_task, session.wf_task) if t is not None and t is not current
        ]
        # ここまで同期的に入れ替える（途中で _end が走っても新しい接続が閉じられるように）
        session.source = new
        self._notify("on_gap")  # 入れ替えの間、音声が短く途切れる
        session.reader_task = asyncio.create_task(self._reader(session))
        session.wf_task = (
            asyncio.create_task(self._wf_reader(session))
            if getattr(new, "has_waterfall", False)
            else None
        )
        for task in old_tasks:
            task.cancel()
        await asyncio.gather(*old_tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await old.close()
        # 接続し直している間に周波数が変わっていたら合わせる
        with contextlib.suppress(SourceError):
            await new.tune(session.params)

    async def _wf_reader(self, session: _Session) -> None:
        source = session.source
        detail = "受信機からウォーターフォールが切られました"
        try:
            async for frame in source.waterfall_frames():
                session.wf_last = frame
                session.wf_recent.append((self._clock(), frame))
                for listener in session.wf_listeners:
                    listener.push(frame)
        except asyncio.CancelledError:
            raise
        except SourceError as e:
            detail = str(e)
        except Exception:  # noqa: BLE001
            log.exception("ウォーターフォールの受信中のエラー")
        if not session.ended and session.source is source and session.wf_mode == "wide":
            # 音声は続いているがウォーターフォールだけ切られた
            self._set_wf_mode(session, "audio", detail)

    # ------------------------------------------------------------ 状態

    def touch(self) -> None:
        """R17: API操作があったことを記録し、無人タイマーをリセットする。"""
        if self._session is not None:
            self._session.last_activity = self._clock()

    @property
    def connected(self) -> bool:
        return self._session is not None

    @property
    def sample_rate(self) -> float:
        return self._require().source.sample_rate

    def status(self) -> dict:
        session = self._session
        last_end = self._last_end.to_dict() if self._last_end else None
        if session is None:
            return {"connected": False, "last_end": last_end}
        now = self._clock()
        p = session.params
        return {
            "connected": True,
            "receiver": {
                "host": session.host,
                "port": session.port,
                "name": session.name,
                "users": session.users,
                "users_max": session.users_max,
                "free_slots": policy.free_slots_while_connected(
                    session.users, session.users_max
                ),
            },
            "freq_khz": p.freq_khz,
            "mode": p.mode,
            "carrier_khz": round(p.carrier_khz, 3),
            "low_cut": p.low_cut,
            "high_cut": p.high_cut,
            "sample_rate": session.source.sample_rate,
            "started_at": session.started_at.isoformat(),
            "ends_at": session.deadline.isoformat(),
            "remaining_seconds": max(0, int((session.deadline - now).total_seconds())),
            "idle_seconds": int((now - session.last_activity).total_seconds()),
            "rssi_dbm": None if session.rssi_dbm is None else round(session.rssi_dbm, 1),
            "receiver_limit": _limit_dict(getattr(session.source, "receiver_limit", None)),
            "listeners": len(session.listeners),
            "recording": session.recording.to_dict() if session.recording else None,
            "scanning": session.scan is not None,
            "scan": session.scan.hearing if session.scan else None,
            "waterfall": {
                "mode": session.wf_mode,
                "detail": session.wf_detail,
                "listeners": len(session.wf_listeners),
                "slots": self._slots(session),
            },
            "last_end": last_end,
        }

    # ------------------------------------------------------------ 音声の取り出し

    def add_listener(self) -> Listener:
        session = self._require()
        listener = Listener()
        session.listeners.add(listener)
        self.touch()
        return listener

    def remove_listener(self, listener: Listener) -> None:
        session = self._session
        if session is not None and listener in session.listeners:
            session.listeners.discard(listener)
            # 最後の聴取者が去った時点から無人の2分を数える
            self.touch()

    def snapshot(self, seconds: float) -> bytes:
        session = self._require()
        self.touch()
        pcm = session.ring.last_seconds(seconds, session.source.sample_rate)
        if not pcm:
            raise NoAudio("まだ音声を受信していません")
        return wav_bytes(pcm, session.source.sample_rate)

    def start_recording(self) -> dict:
        session = self._require()
        if session.recording is not None:
            raise Conflict("すでに録音中です")
        if session.scan is not None:
            raise Conflict("信号を探している間は録音を始められません")
        now = self._clock()
        path = self._unique_recording_path(session, now)
        session.recording = _Recording(WavRecorder(path, session.source.sample_rate), now)
        self.touch()
        return session.recording.to_dict()

    def stop_recording(self) -> dict:
        session = self._require()
        if session.recording is None:
            raise Conflict("録音していません")
        info = self._finish_recording(session)
        self.touch()
        return info

    def list_recordings(self) -> list[dict]:
        if not self.recordings_dir.is_dir():
            return []
        active = self._session.recording.recorder.path if (
            self._session is not None and self._session.recording is not None
        ) else None
        files = sorted(
            self.recordings_dir.glob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True
        )
        return [
            {
                "name": f.name,
                "bytes": f.stat().st_size,
                "modified_at": datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat(),
                "recording": f == active,
            }
            for f in files
        ]

    def recording_path(self, name: str) -> Path | None:
        if not _RECORDING_NAME.match(name):
            return None
        path = self.recordings_dir / name
        return path if path.is_file() else None

    # ------------------------------------------------------------ 内部

    def _require(self) -> _Session:
        if self._session is None:
            raise NotConnected("受信機に接続していません")
        return self._session

    async def _fetch_status(self, host: str, port: int) -> ReceiverStatus | None:
        try:
            return await self._status_fetcher(host, port)
        except Exception as e:  # noqa: BLE001 — わからないときは R13 の安全側（10分）で扱う
            log.info("/status を取得できませんでした（%s:%d）: %s", host, port, e)
            return None

    async def _reader(self, session: _Session) -> None:
        source = session.source
        try:
            async for frame in source.frames():
                self._on_frame(session, frame)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001
            if session.source is not source:
                return  # 入れ替え済みの古い接続
            log.exception("受信中のエラー")
            await self._end(session, EndReason.ERROR, str(e))
            return
        if session.source is not source:
            return  # 入れ替え済みの古い接続
        # R19: 受信機側から切られても再接続はしない
        detail = getattr(source, "end_reason", None) or "受信機側から接続が切られました（理由の通知なし）"
        await self._end(session, EndReason.REMOTE, detail)

    def _on_frame(self, session: _Session, frame: AudioFrame) -> None:
        session.ring.append(frame.pcm)
        if frame.rssi_dbm is not None:
            session.rssi_dbm = frame.rssi_dbm
        if session.recording is not None:
            try:
                session.recording.recorder.write(frame.pcm)
            except OSError:
                log.exception("録音の書き込みに失敗したため録音を止めます")
                self._finish_recording(session)
        for listener in session.listeners:
            listener.push(frame)  # 音声とSメーターの値を一緒に渡す（モールスに合わせて針を動かすため）
        if session.scan is not None:
            session.scan.queue.put_nowait(frame.pcm)  # あちこちの音なので、解析には渡さない
        else:
            self._notify("on_frame", frame)

    async def _watchdog(self, session: _Session) -> None:
        while True:
            await asyncio.sleep(self._tick)
            now = self._clock()
            if now >= session.deadline:
                await self._end(session, EndReason.TIME_LIMIT)
                return
            if policy.is_idle(
                now,
                session.last_activity,
                len(session.listeners) + len(session.wf_listeners) + self._watchers(),
                session.recording is not None,
            ):
                await self._end(session, EndReason.IDLE)
                return
            if now - session.last_status_check >= self._status_interval:
                session.last_status_check = now
                await self._recheck_status(session)
            self._retry_wide_when_free(session, now)

    def _watchers(self) -> int:
        """解析の結果を受け取っている人の数。解析が動いているだけでは数えない（居座らないため）。"""
        return self.observer.watchers() if self.observer is not None else 0

    def _retry_wide_when_free(self, session: _Session, now: datetime) -> None:
        """表示できなかったウォーターフォールの枠に空きが出たら、もう一度取りに行く（1分に1回まで）。"""
        if session.wf_mode != "audio" or not session.wf_listeners:
            return
        if not self._auto_retry(session):
            return
        usage = self._wf_usage(session)
        if usage is None or usage[0] >= usage[1]:
            return
        if session.wf_last_try is not None and now - session.wf_last_try < WATERFALL_RETRY_INTERVAL:
            return
        log.info("ウォーターフォール枠に空きが出たので、もう一度取りに行きます（%d/%d 使用中）", *usage)
        self._try_wide(session)

    async def _recheck_status(self, session: _Session) -> None:
        """R14: 混んできたら上限を縮める。確認に失敗したら何もしない（E8）。"""
        try:
            status = await self._status_fetcher(session.host, session.port)
        except Exception as e:  # noqa: BLE001
            log.info("/status の再確認に失敗しました: %s", e)
            return
        free = policy.free_slots_while_connected(status.users, status.users_max)
        if free is None:
            return
        session.users, session.users_max = status.users, status.users_max
        new_deadline = policy.shrink_deadline(self._clock(), session.deadline, free)
        if new_deadline < session.deadline:
            log.info("受信機が混んできたため終了予定を %s に早めます", new_deadline.isoformat())
            session.deadline = new_deadline

    async def _end(self, session: _Session, reason: EndReason, detail: str | None = None) -> None:
        if session.ended:
            return
        session.ended = True
        if self._session is session:
            self._session = None
        if session.scan is not None:
            session.scan.stop()
        info = EndInfo(reason, self._clock(), session.host, session.port, detail)
        self._last_end = info
        self._notify("on_end", info)
        log.info("切断: %s:%d 理由=%s %s", session.host, session.port, reason.value, detail or "")

        current = asyncio.current_task()
        others = [t for t in session.tasks() if t is not current]
        for task in others:
            task.cancel()
        if session.recording is not None:
            self._finish_recording(session)  # R24: 接続の終了で録音も確定する
        with contextlib.suppress(Exception):
            await session.source.close()
        for listener in list(session.listeners) + list(session.wf_listeners):
            listener.push(info)
        session.listeners.clear()
        session.wf_listeners.clear()
        await asyncio.gather(*others, return_exceptions=True)

    def _finish_recording(self, session: _Session) -> dict:
        rec = session.recording
        session.recording = None
        assert rec is not None
        with contextlib.suppress(Exception):
            rec.recorder.close()
        return rec.to_dict()

    def _unique_recording_path(self, session: _Session, now: datetime) -> Path:
        host = re.sub(r"[^A-Za-z0-9.\-]", "_", session.host)
        p = session.params
        base = f"{now:%Y%m%d-%H%M%S}Z_{host}_{p.freq_khz:.1f}kHz_{p.mode}"
        for i in itertools.count():
            name = f"{base}.wav" if i == 0 else f"{base}_{i}.wav"
            path = self.recordings_dir / name
            if not path.exists():
                return path
        raise AssertionError("unreachable")


def _check_band(params: TuneParams, band: tuple[float, float] | None) -> None:
    """E4: 受信機の対応帯域がわかっていれば、その外の周波数を断る。"""
    if band is None:
        return
    low, high = band
    if not (low <= params.freq_khz <= high):
        raise InvalidTuning(
            f"この受信機で受けられるのは {low:.0f}〜{high:.0f} kHz です: {params.freq_khz}"
        )
