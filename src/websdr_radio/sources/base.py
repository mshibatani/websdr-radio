"""受信元の抽象。KiwiSDR 以外（OpenWebRX など）を後から足せるようにしておく。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import AsyncIterator, Callable, Protocol

MODES = ("am", "usb", "lsb", "cw", "nbfm")

# モードごとの既定パスバンド（Hz）。KiwiSDR の既定値に合わせる
DEFAULT_PASSBANDS: dict[str, tuple[int, int]] = {
    "am": (-4900, 4900),
    "usb": (300, 2700),
    "lsb": (-2700, -300),
    "cw": (300, 700),
    "nbfm": (-6000, 6000),
}

MAX_FREQ_KHZ = 30000.0


@dataclass(frozen=True)
class TuneParams:
    freq_khz: float
    mode: str
    low_cut: int
    high_cut: int

    @classmethod
    def build(
        cls,
        freq_khz: float,
        mode: str,
        low_cut: int | None = None,
        high_cut: int | None = None,
    ) -> "TuneParams":
        """値を検証し、省略されたパスバンドをモードの既定値で埋める。"""
        mode = mode.lower()
        if mode not in MODES:
            raise InvalidTuning(f"未対応のモードです: {mode}（対応: {', '.join(MODES)}）")
        if not (0 < freq_khz <= MAX_FREQ_KHZ):
            raise InvalidTuning(f"周波数は 0〜{MAX_FREQ_KHZ:.0f} kHz の範囲で指定してください: {freq_khz}")
        default_low, default_high = DEFAULT_PASSBANDS[mode]
        low = default_low if low_cut is None else int(low_cut)
        high = default_high if high_cut is None else int(high_cut)
        if low >= high:
            raise InvalidTuning(f"low_cut は high_cut より小さくしてください: {low} >= {high}")
        return cls(float(freq_khz), mode, low, high)

    @property
    def carrier_khz(self) -> float:
        """受信機に送るダイヤル周波数。

        CW では freq_khz を信号そのものの周波数とし（KiwiSDR 公式画面と同じ）、
        パスバンドの中央（既定 500 Hz）の分だけ下げてダイヤルを置く。信号はその高さの音で聞こえる。
        ほかのモードでは freq_khz がそのままダイヤル周波数。
        """
        if self.mode == "cw":
            return self.freq_khz - (self.low_cut + self.high_cut) / 2000
        return self.freq_khz


@dataclass(frozen=True)
class AudioFrame:
    pcm: bytes  # 16bit signed little-endian モノラル
    rssi_dbm: float | None = None


@dataclass(frozen=True)
class WaterfallFrame:
    """ウォーターフォールの1行。bins の各値は dBm + 255（0〜255、校正済み）。"""

    start_khz: float
    span_khz: float
    bins: bytes

    @property
    def end_khz(self) -> float:
        return self.start_khz + self.span_khz


@dataclass(frozen=True)
class ReceiverLimit:
    """受信機の持ち主が決めた時間制限の、自分の接続の残り。"""

    kind: str  # "inactivity"（無操作時間）または "24h"（同じIPの24時間あたりの利用時間）
    remaining_seconds: int


@dataclass(frozen=True)
class WaterfallView:
    zoom: int
    center_khz: float
    speed: str  # "1hz" / "med" / "fast"


class SourceError(Exception):
    """受信元への接続・操作の失敗。"""

    code = "source_error"


class ReceiverBusy(SourceError):
    code = "receiver_busy"


class ReceiverAuthRequired(SourceError):
    code = "receiver_auth_required"


class ReceiverRefused(SourceError):
    code = "receiver_refused"


class NoMultipleConnections(ReceiverRefused):
    """受信機が同じIPアドレスからの2本目の接続を禁止している（KiwiSDR の no_dup_ip、badp=5）。"""

    code = "no_multiple_connections"


class ReceiverDown(SourceError):
    code = "receiver_down"


class ReceiverUnreachable(SourceError):
    code = "receiver_unreachable"


class InvalidTuning(SourceError):
    code = "invalid_tuning"


class WaterfallUnavailable(SourceError):
    """ウォーターフォール付きの枠が空いていない。"""

    code = "waterfall_unavailable"


class TuningLocked(SourceError):
    """接続先の側でしか周波数を変えられない（自分の無線機のダイヤルなど）。"""

    code = "tuning_locked"


class AudioSource(Protocol):
    """1本の受信接続。"""

    sample_rate: float
    end_reason: str | None  # 受信機側から切られたときの理由（わからなければ None）
    receiver_limit: ReceiverLimit | None  # 受信機側の時間制限の残り（なければ None）
    busy_channels: frozenset[int] | None  # 受信機の使用中の枠の番号（わからなければ None）
    # 任意: dial（TuneParams）。接続先の側で変わる周波数・モード。あれば、こちらの状態がそれに従う
    # 任意: waterfall_range（(左端 kHz, 幅 kHz)）。ウォーターフォールの範囲を接続先が決めるとき

    async def connect(self, params: TuneParams) -> None:
        """接続し、params で受信を始める。失敗したら SourceError を投げる。"""

    async def tune(self, params: TuneParams) -> None:
        """接続を保ったまま周波数・モード・パスバンドを変える。"""

    def frames(self) -> AsyncIterator[AudioFrame]:
        """音声フレームを返す。受信元から切断されたら終わる。"""

    async def ack_inactivity(self) -> None:
        """人が「まだ聴いています」と押したことを受信機に伝え、無操作タイマーを戻す。"""

    async def close(self) -> None:
        """切断する。何度呼んでもよい。"""


class Station(Protocol):
    """接続先1つ。接続してよいか、いつまで使えるか、ウォーターフォールをどう用意するかを決める。

    公開受信機と自分の無線機では決まりが違うので、SessionManager はその違いを知らずに、ここに尋ねる。
    """

    host: str
    port: int
    name: str
    users: int | None  # 使用中の枠の数（自分を含む）。枠の考え方がなければ None
    users_max: int | None
    free_slots: int | None
    band: tuple[float, float] | None  # 受けられる周波数の範囲（kHz）。わからなければ None
    tunable: bool  # こちらから周波数を変えられるか。False なら tune を呼ばない
    recheck_interval: timedelta  # 接続中に recheck を呼ぶ間隔（時間の上限があるときだけ）

    async def check(self) -> None:
        """接続前に呼ばれる。接続してはいけないなら SourceError を投げる。"""

    def open(self, waterfall: WaterfallView | None = None) -> AudioSource:
        """新しい接続を作る（まだつながない）。waterfall を渡すと、ウォーターフォール付き。"""

    def joined(self, now: datetime, max_minutes: int | None) -> datetime | None:
        """接続できた。終了予定時刻を返す。時間の上限がなければ None。"""

    async def recheck(self, deadline: datetime, clock: Callable[[], datetime]) -> datetime:
        """混み具合を確かめ直し、新しい終了予定時刻を返す。延ばしてはいけない。"""

    def set_waterfall_slots(self, wf_chans: int) -> None:
        """公開一覧でわかったウォーターフォール枠の数。枠の考え方がなければ何もしない。"""

    def waterfall_refusal(self, source: AudioSource) -> str | None:
        """ウォーターフォールを使えないとわかっていれば、その理由。None なら試してよい。"""

    def can_attach(self, source: AudioSource) -> bool:
        """今の接続に付け足せるか。False なら、ウォーターフォール付きの接続を開き直す。"""

    can_reconnect: bool  # ウォーターフォールの有無を変えるために、接続を開き直してよいか

    def reconnect_failed(self, error: SourceError) -> str:
        """開き直せなかった。画面に出す理由を返す。"""

    def should_retry(self, source: AudioSource) -> bool:
        """使えなかったウォーターフォールを、自動でもう一度試してよいか。"""

    def slots(self, source: AudioSource) -> dict:
        """画面に出す枠の状況: auto_retry, wf_total, wf_used, users, users_max。"""
