"""音声データの共通処理: IMA ADPCMデコード、リングバッファ、WAV書き出し。

内部の音声形式は 16bit signed little-endian モノラルの PCM（bytes）で統一する。
"""

from __future__ import annotations

import array
import io
import sys
import wave
from collections import deque
from pathlib import Path

# IMA ADPCM の標準テーブル
STEP_SIZES = (
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34,
    37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143,
    157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494,
    544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552,
    1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026,
    4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493, 10442,
    11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623,
    27086, 29794, 32767,
)
INDEX_ADJUST = (-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8)
_MAX_INDEX = len(STEP_SIZES) - 1


class ImaAdpcmDecoder:
    """KiwiSDR の音声圧縮（IMA ADPCM, 1バイトに2サンプル、下位ニブルが先）のデコーダ。

    音声では状態をフレームをまたいで引き継ぐ。
    ウォーターフォールでは 0〜255 に収める8ビット版として使う（low/high を指定）。
    """

    def __init__(self, low: int = -32768, high: int = 32767) -> None:
        self.index = 0
        self.prev = 0
        self.low = low
        self.high = high

    def decode(self, data: bytes) -> bytes:
        return to_le_bytes(self.decode_samples(data))

    def decode_samples(self, data: bytes) -> array.array:
        index, prev, low, high = self.index, self.prev, self.low, self.high
        out = array.array("h")
        append = out.append
        for byte in data:
            for code in (byte & 0x0F, byte >> 4):
                step = STEP_SIZES[index]
                diff = step >> 3
                if code & 1:
                    diff += step >> 2
                if code & 2:
                    diff += step >> 1
                if code & 4:
                    diff += step
                if code & 8:
                    diff = -diff
                prev += diff
                if prev > high:
                    prev = high
                elif prev < low:
                    prev = low
                append(prev)
                index += INDEX_ADJUST[code]
                if index < 0:
                    index = 0
                elif index > _MAX_INDEX:
                    index = _MAX_INDEX
        self.index, self.prev = index, prev
        return out


WF_ADPCM_PAD = 10  # 圧縮されたウォーターフォールの先頭に付く詰め物のサンプル数


def decode_waterfall(data: bytes) -> bytes:
    """KiwiSDR のウォーターフォール1行（8ビットADPCM、フレームごとに状態を初期化）をデコードする。"""
    samples = ImaAdpcmDecoder(0, 255).decode_samples(data)
    return bytes(samples[WF_ADPCM_PAD:].tolist())  # 値は 0〜255 に収まっている


def to_le_bytes(samples: array.array) -> bytes:
    if sys.byteorder != "little":
        samples = array.array("h", samples)
        samples.byteswap()
    return samples.tobytes()


def be16_to_le16(data: bytes) -> bytes:
    """KiwiSDR の非圧縮音声（big-endian）を little-endian に変換する。"""
    samples = array.array("h")
    samples.frombytes(data[: len(data) // 2 * 2])
    if sys.byteorder == "little":
        samples.byteswap()
    return samples.tobytes()


class RingBuffer:
    """直近 max_seconds 秒分の PCM を保持する（R23）。"""

    def __init__(self, sample_rate: float, max_seconds: float = 120.0) -> None:
        self.max_bytes = int(sample_rate * max_seconds) * 2
        self._chunks: deque[bytes] = deque()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def append(self, pcm: bytes) -> None:
        if not pcm:
            return
        self._chunks.append(pcm)
        self._size += len(pcm)
        while self._size - len(self._chunks[0]) >= self.max_bytes:
            self._size -= len(self._chunks.popleft())

    def tail(self, num_bytes: int) -> bytes:
        """末尾から num_bytes バイト（足りなければあるだけ）を返す。"""
        num_bytes = min(num_bytes - num_bytes % 2, self._size)
        parts: list[bytes] = []
        need = num_bytes
        for chunk in reversed(self._chunks):
            if need <= 0:
                break
            parts.append(chunk[-need:] if len(chunk) > need else chunk)
            need -= len(chunk)
        return b"".join(reversed(parts))

    def last_seconds(self, seconds: float, sample_rate: float) -> bytes:
        return self.tail(int(seconds * sample_rate) * 2)


def wav_rate(sample_rate: float) -> int:
    return max(1, int(round(sample_rate)))


def wav_bytes(pcm: bytes, sample_rate: float) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(wav_rate(sample_rate))
        w.writeframes(pcm)
    return buf.getvalue()


class WavRecorder:
    """録音（R24）。WAVファイルに追記していき、close で確定する。"""

    def __init__(self, path: Path, sample_rate: float) -> None:
        self.path = path
        self.sample_rate = sample_rate
        self.bytes_written = 0
        path.parent.mkdir(parents=True, exist_ok=True)
        self._wav = wave.open(str(path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(wav_rate(sample_rate))

    @property
    def seconds(self) -> float:
        return self.bytes_written / 2 / self.sample_rate

    def write(self, pcm: bytes) -> None:
        self._wav.writeframes(pcm)
        self.bytes_written += len(pcm)

    def close(self) -> None:
        self._wav.close()
