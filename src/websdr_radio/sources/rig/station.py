"""自分の無線機への接続。公開受信機と違い、時間の上限や枠はない。周波数は無線機のダイヤルに従う。"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import AsyncIterator, Callable

from rig_link import Dial, IcomReceiver, RigBusy, RigError, RigLoginRefused, ScopeLine
from rig_link.icom_lan import RATE

from ..base import (
    DEFAULT_PASSBANDS,
    AudioFrame,
    AudioSource,
    ReceiverAuthRequired,
    ReceiverBusy,
    ReceiverUnreachable,
    SourceError,
    TuneParams,
    TuningLocked,
    WaterfallFrame,
    WaterfallView,
)
from .config import RigConfig

# 無線機のモードの呼び方 → websdr-radio のモード
MODES = {
    "LSB": "lsb", "USB": "usb", "AM": "am", "CW": "cw", "CW-R": "cw", "RTTY": "lsb", "RTTY-R": "usb",
    "FM": "nbfm", "WFM": "nbfm", "DV": "nbfm",
}  # fmt: skip
FM_HALF_WIDTHS = {1: 7500, 2: 5000, 3: 3500}  # FIL1〜FIL3
VOICE_CENTER_HZ, RTTY_CENTER_HZ = 1500, 2210
# スコープの1目盛り（0〜160）を 0.5 dB とみなして dBm の並びに置く。強さの差の目安で、校正した値ではない
SCOPE_FLOOR_DBM, SCOPE_STEP_DB = -150, 0.5
_LEVELS = bytes(min(255, round(255 + SCOPE_FLOOR_DBM + v * SCOPE_STEP_DB)) for v in range(256))


def tune_params(dial: Dial) -> TuneParams:
    """無線機の設定を、周波数・モード・パスバンドに直す。30 MHz より上もそのまま通す。"""
    mode = MODES[dial.mode]
    low, high = DEFAULT_PASSBANDS[mode]
    half = (dial.width_hz or 0) // 2
    if mode == "nbfm":
        half = FM_HALF_WIDTHS.get(dial.filter_no, 5000)
        low, high = -half, half
    elif mode == "am" and half:
        low, high = -half, half
    elif mode == "cw":
        half = half or 250
        low, high = dial.pitch_hz - half, dial.pitch_hz + half
    elif half:
        center = RTTY_CENTER_HZ if dial.mode.startswith("RTTY") else VOICE_CENTER_HZ
        low, high = max(0, center - half), center + half
        if mode == "lsb":
            low, high = -high, -low
    return TuneParams(dial.freq_khz, mode, low, high)


class RigSource:
    """AudioSource（sources/base.py）の無線機版。"""

    sample_rate = float(RATE)
    receiver_limit = None
    busy_channels = None
    wf_fps = 10

    def __init__(self, receiver: IcomReceiver) -> None:
        self._rig = receiver
        self.has_waterfall = False
        self.waterfall_range: tuple[float, float] | None = None

    @property
    def dial(self) -> TuneParams | None:
        return None if self._rig.dial is None else tune_params(self._rig.dial)

    @property
    def end_reason(self) -> str | None:
        return self._rig.end_reason

    async def connect(self, params: TuneParams) -> None:
        """params は使わない。無線機の今の周波数をそのまま聞く。"""
        try:
            await self._rig.connect()
        except RigLoginRefused as e:
            raise ReceiverAuthRequired(str(e)) from e
        except RigBusy as e:
            raise ReceiverBusy(str(e)) from e
        except RigError as e:
            raise ReceiverUnreachable(str(e)) from e

    async def tune(self, params: TuneParams) -> None:
        raise TuningLocked("この無線機の周波数は、無線機のダイヤルで変えてください")

    async def frames(self) -> AsyncIterator[AudioFrame]:
        async for pcm in self._rig.audio():
            yield AudioFrame(pcm, self._rig.meter_dbm)

    async def ack_inactivity(self) -> None:
        pass

    async def attach_waterfall(self, view: WaterfallView) -> WaterfallView:
        try:
            await self._rig.scope_on()
        except RigError as e:
            raise SourceError(str(e)) from e
        self.has_waterfall = True
        return view

    async def stop_waterfall(self) -> None:
        self.has_waterfall = False
        self.waterfall_range = None
        await self._rig.scope_off()

    async def waterfall_frames(self) -> AsyncIterator[WaterfallFrame]:
        async for line in self._rig.scope():
            self.waterfall_range = (line.start_khz, line.span_khz)
            yield frame_of(line)

    async def close(self) -> None:
        await self._rig.close()


def frame_of(line: ScopeLine) -> WaterfallFrame:
    return WaterfallFrame(line.start_khz, line.span_khz, line.levels.translate(_LEVELS))


class RigStation:
    """Station（sources/base.py）の無線機版。"""

    users = users_max = free_slots = None
    band = None
    tunable = False
    recheck_interval = timedelta(minutes=1)
    can_reconnect = False  # 無線機は1つの接続しか受けないので、開き直さない

    def __init__(self, config: RigConfig, open_receiver: Callable[..., IcomReceiver] = IcomReceiver) -> None:
        self.host, self.port = config.host, config.port
        self._config, self._open_receiver = config, open_receiver
        self.name = "自分の無線機"

    async def check(self) -> None:
        pass

    def open(self, waterfall: WaterfallView | None = None) -> AudioSource:
        c = self._config
        self._receiver = self._open_receiver(c.host, c.user, c.password, c.port)
        return RigSource(self._receiver)

    def joined(self, now: datetime, max_minutes: int | None) -> datetime | None:
        self.name = f"自分の無線機（{self._receiver.name}）" if self._receiver.name else self.name
        return None

    async def recheck(self, deadline: datetime, clock: Callable[[], datetime]) -> datetime:
        return deadline

    def set_waterfall_slots(self, wf_chans: int) -> None:
        pass

    def waterfall_refusal(self, source: AudioSource) -> str | None:
        return None

    def can_attach(self, source: AudioSource) -> bool:
        return True

    def reconnect_failed(self, error: SourceError) -> str:
        return str(error)

    def should_retry(self, source: AudioSource) -> bool:
        return False

    def slots(self, source: AudioSource) -> dict:
        return {"auto_retry": False, "wf_total": None, "wf_used": None, "users": None, "users_max": None}
