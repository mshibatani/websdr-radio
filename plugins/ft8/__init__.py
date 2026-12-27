"""FT8 の解読プラグイン。15秒の枠ごとに、聞こえた局をまとめて出す（docs/specs/plugins-ft8.md）。"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import numpy as np

from .decoder import DecoderFailed, DecoderMissing, decode, ready
from .slots import SlotCutter

# よく使われるダイヤル周波数（USB、kHz）。3531 と 7041 は日本の国内向け
DIALS = (1840, 3531, 3573, 5357, 7041, 7074, 10136, 14074, 18100, 21074, 24915, 28074)
NEAR_KHZ = 0.5
INSTALL = "uv run python plugins/ft8/install.py"


class Ft8Plugin:
    title = "FT8解読"
    modes = {"usb": False}  # USB は音声を聞くのにも使うので、スイッチを入れたときだけ動かす

    def __init__(self, clock=time.time, decode=decode, ready=ready) -> None:
        self._clock = clock
        self._decode = decode
        self._ready = ready

    def start(self, stream) -> None:
        if not self._ready():
            raise DecoderMissing(
                f"解読部品がありません。{INSTALL} を実行してから、スイッチを入れ直してください"
            )
        self._stream = stream
        self._cutter = SlotCutter(stream.sample_rate)
        self._greeted = False

    def feed(self, pcm: bytes, rssi_dbm: float | None) -> list[dict]:
        slot = self._cutter.add(np.frombuffer(pcm, "<i2"), self._clock())
        if slot is not None:
            return self._read(slot)
        if self._greeted:
            return []
        self._greeted = True
        return [self._status("最初の結果まで最長30秒ほどかかります")]

    def gap(self) -> list[dict]:
        # どれだけ途切れたかわからないので、この枠はあきらめて次から数え直す
        self._cutter = SlotCutter(self._stream.sample_rate)
        return []

    def stop(self) -> list[dict]:
        return []

    def _read(self, slot) -> list[dict]:
        at = datetime.fromtimestamp(slot.start, timezone.utc)
        try:
            messages = self._decode(slot.audio, self._stream.sample_rate)
        except DecoderFailed as e:  # 1回の失敗では止めない
            return [self._status(f"{at:%H:%M:%S} の回は解読に失敗しました（{e}）")]
        events = [
            {
                "type": "text",
                "text": f"{at:%H:%M:%S}Z {m.snr_db:+4d} dB {m.tone_hz:5.0f} Hz  {m.text}\n",
                "message": m.text,
                "slot": at.isoformat(),
                "freq_khz": round(self._stream.carrier_khz + m.tone_hz / 1000, 3),
                "tone_hz": m.tone_hz,
                "snr_db": m.snr_db,
                "delay_s": m.delay_s,
            }
            for m in messages
        ]
        return [*events, self._status(f"{at:%H:%M:%S}Z の回は {len(messages)} 件")]

    def _status(self, note: str) -> dict:
        dial = self._stream.carrier_khz
        near = min(DIALS, key=lambda d: abs(d - dial))
        if abs(near - dial) > NEAR_KHZ:
            note += f"。FT8 でよく使う周波数ではありません（近いのは {near} kHz）"
        return {"type": "status", "note": note}


def create_plugin() -> Ft8Plugin:
    return Ft8Plugin()
