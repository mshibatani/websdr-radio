"""KiwiSDR の公開受信機への接続の決まり。空き枠の確認、時間の上限、ウォーターフォール枠の使い方。

公開受信機に迷惑をかけないための決まりなので、KiwiClient はここを通して使う。
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Callable

from ... import policy
from ..base import AudioSource, NoMultipleConnections, ReceiverBusy, ReceiverDown, SourceError, WaterfallView
from .directory import ReceiverStatus, StatusFetcher

log = logging.getLogger(__name__)

# factory(host, port, waterfall) waterfall=None なら音声だけの接続
SourceFactory = Callable[..., AudioSource]

# 同じIPからの2本目の接続を禁止している受信機で、今の枠がウォーターフォールを使えない枠のとき
NO_DUP_DETAIL = (
    "この受信機は同じIPアドレスからの複数の接続を禁止しているため、"
    "ウォーターフォールを使える枠に移れません（今の枠はウォーターフォールを使えない枠です）"
)


class KiwiStation:
    """接続先の受信機1台。Station（sources/base.py）の KiwiSDR 版。"""

    tunable = True

    def __init__(
        self,
        host: str,
        port: int,
        source_factory: SourceFactory,
        status_fetcher: StatusFetcher,
        recheck_interval: timedelta = policy.STATUS_CHECK_INTERVAL,
    ) -> None:
        self.host, self.port = host, port
        self.recheck_interval = recheck_interval
        self.name = ""
        self.users: int | None = None
        self.users_max: int | None = None
        self.band: tuple[float, float] | None = None
        self.no_dup = False  # 同じIPからの2本目の接続を禁止している（badp=5 で断られた）
        self._wf_chans: int | None = None  # ウォーターフォール枠の数（公開一覧から）
        self._source_factory = source_factory
        self._status_fetcher = status_fetcher

    # ------------------------------------------------------------ 接続と時間の上限

    async def check(self) -> None:
        """R12: 接続前に空きを確認する。満室・停止中なら断る。"""
        try:
            status: ReceiverStatus = await self._status_fetcher(self.host, self.port)
        except Exception as e:  # noqa: BLE001 — わからないときは R13 の安全側（10分）で扱う
            log.info("/status を取得できませんでした（%s:%d）: %s", self.host, self.port, e)
            return
        if status.offline:
            raise ReceiverDown("受信機は停止中です")
        if status.full:
            raise ReceiverBusy(f"受信機が満室です（{status.users}/{status.users_max}）")
        self.name = status.name
        self.users, self.users_max = status.users, status.users_max
        if status.band_low_khz is not None and status.band_high_khz is not None:
            self.band = (status.band_low_khz, status.band_high_khz)

    def open(self, waterfall: WaterfallView | None = None) -> AudioSource:
        return self._source_factory(self.host, self.port, waterfall=waterfall)

    def joined(self, now: datetime, max_minutes: int | None) -> datetime:
        """接続できた。終了予定時刻を返す（R13、R15）。"""
        free = policy.free_slots_before_join(self.users, self.users_max)
        if self.users is not None:
            self.users += 1  # 接続後の /status には自分も数えられるので、表示もそれに合わせる
        return policy.initial_deadline(now, free, max_minutes)

    async def recheck(self, deadline: datetime, clock: Callable[[], datetime]) -> datetime:
        """R14: 混んできたら上限を縮める。確認に失敗したら何もしない（E8）。"""
        try:
            status = await self._status_fetcher(self.host, self.port)
        except Exception as e:  # noqa: BLE001
            log.info("/status の再確認に失敗しました: %s", e)
            return deadline
        free = policy.free_slots_while_connected(status.users, status.users_max)
        if free is None:
            return deadline
        self.users, self.users_max = status.users, status.users_max
        return policy.shrink_deadline(clock(), deadline, free)

    @property
    def free_slots(self) -> int | None:
        return policy.free_slots_while_connected(self.users, self.users_max)

    # ------------------------------------------------------------ ウォーターフォール枠

    def set_waterfall_slots(self, wf_chans: int) -> None:
        """ウォーターフォール枠の数（公開一覧の「rx8.wf3」の 3）。"""
        self._wf_chans = wf_chans

    def _usage(self, source: AudioSource) -> tuple[int, int] | None:
        """(使用中, 全体) のウォーターフォール枠の数。わからなければ None。"""
        busy = getattr(source, "busy_channels", None)
        if self._wf_chans is None or busy is None:
            return None
        return sum(1 for i in busy if i < self._wf_chans), self._wf_chans

    def can_attach(self, source: AudioSource) -> bool:
        """今の接続にウォーターフォールを付け足せるか（今の枠がウォーターフォールを使える番号か）。"""
        if not hasattr(source, "attach_waterfall"):
            return False
        if getattr(source, "waterfall_paused", False):
            return True  # 止めてあるウォーターフォールを再開する
        rx_chan = getattr(source, "rx_chan", None)
        return self._wf_chans is not None and rx_chan is not None and rx_chan < self._wf_chans

    def waterfall_refusal(self, source: AudioSource) -> str | None:
        """受信機に取りに行くまでもなく、ウォーターフォールを使えないとわかっている理由。"""
        # 今の枠でウォーターフォールを使えるなら、使用中の枠の数は関係ない（自分の枠も数に入っている）
        if self.can_attach(source):
            return None
        if self.no_dup:
            return NO_DUP_DETAIL  # 2本目の接続は断られる
        usage = self._usage(source)
        if usage is not None and usage[0] >= usage[1]:
            return f"ウォーターフォール枠が{usage[1]}枠すべて使用中です"
        return None

    @property
    def can_reconnect(self) -> bool:
        """別の枠に移るために、2本目の接続を開いてよいか。"""
        return not self.no_dup

    def reconnect_failed(self, error: SourceError) -> str:
        """別の枠に移れなかった。画面に出す理由を返す。"""
        if isinstance(error, NoMultipleConnections):
            self.no_dup = True
            return NO_DUP_DETAIL
        return str(error)

    def _auto_retry(self, source: AudioSource) -> bool:
        """枠に空きが出たら自動で取りに行くか。

        2本目の接続を禁止している受信機には取りに行かない。今の枠に付け足せる場合は、
        付け足しに失敗した理由が枠の空きとは関係ないので、自動では繰り返さない（「もう一度試す」は使える）。
        """
        return self._wf_chans is not None and not self.no_dup and not self.can_attach(source)

    def should_retry(self, source: AudioSource) -> bool:
        """表示できなかったウォーターフォールの枠に空きが出たか。"""
        usage = self._usage(source)
        return self._auto_retry(source) and usage is not None and usage[0] < usage[1]

    def slots(self, source: AudioSource) -> dict:
        usage = self._usage(source)
        busy = getattr(source, "busy_channels", None)
        return {
            "auto_retry": self._auto_retry(source),
            "wf_total": self._wf_chans,
            "wf_used": usage[0] if usage else None,
            "users": len(busy) if busy is not None else self.users,
            "users_max": self.users_max,
        }


def kiwi_stations(
    source_factory: SourceFactory, status_fetcher: StatusFetcher
) -> Callable[[str, int], KiwiStation]:
    return lambda host, port: KiwiStation(host, port, source_factory, status_fetcher)
