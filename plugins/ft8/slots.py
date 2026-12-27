"""届いた音声を、FT8 の15秒の枠（毎分0・15・30・45秒から）に切り分ける。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SLOT_S = 15.0
# 受信の途中から始まった枠は、これだけ音があれば試す（送信は約12.6秒。頭が少し欠けても誤り訂正で読める）
MIN_S = 11.0
# 受信機の時計とこちらの時計の進み方の違いを吸収する速さ（1秒あたりの秒数）
CLOCK_SLACK = 1e-3


@dataclass(frozen=True)
class Slot:
    start: float  # 枠の始まり（UNIX 時刻）
    audio: np.ndarray  # 枠の始まりからの音（15秒以内）。途中から受信したときは、頭を無音で埋めてある


class SlotCutter:
    """音声は通信の都合でまとまって届くことがある。届いた時刻ではなく、音の長さを数えて枠を決める。

    一番遅れずに届いたときを基準にする。通信の遅れ（ふつう1秒前後）の分だけ音は後ろにずれるが、解読器が吸収する。
    """

    def __init__(self, sample_rate: float) -> None:
        self._fs = sample_rate
        self._chunks: list[np.ndarray] = []
        self._count = 0  # 受け取った音の数
        self._first = 0  # 溜めている音の先頭が、何番目の音か
        self._zero: float | None = None  # 0番目の音の時刻
        self._slot = 0

    def add(self, pcm: np.ndarray, now: float) -> Slot | None:
        """音声を加える。枠が終わったら、その枠を返す。"""
        self._chunks.append(pcm)
        self._count += len(pcm)
        seconds = self._count / self._fs
        zero = now - seconds
        if self._zero is None:
            self._zero = zero
            self._slot = math.floor(zero / SLOT_S)
        else:
            self._zero = min(zero, self._zero + CLOCK_SLACK * len(pcm) / self._fs)
        current = math.floor((self._zero + seconds) / SLOT_S)
        if abs(current - self._slot) > 1:  # 時計が大きく直された
            self._restart(current)
            return None
        if current <= self._slot:
            return None
        start = self._slot * SLOT_S
        end = round((start + SLOT_S - self._zero) * self._fs) - self._first
        lead = round((self._zero - start) * self._fs) + self._first  # 枠の始まりから、溜めた音の先頭まで
        audio = np.concatenate(self._chunks)
        end = min(max(end, 0), len(audio))
        done, rest = audio[:end], audio[end:]
        self._chunks, self._first, self._slot = [rest], self._first + end, current
        if len(done) < MIN_S * self._fs:
            return None
        size = int(SLOT_S * self._fs)
        done = np.concatenate([np.zeros(max(0, lead), done.dtype), done])[-size:]
        return Slot(start, done)

    def _restart(self, slot: int) -> None:
        self._chunks, self._first, self._slot = [], self._count, slot
