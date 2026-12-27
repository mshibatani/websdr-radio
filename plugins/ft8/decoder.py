"""ft8_lib（https://github.com/kgoba/ft8_lib、MIT）の decode_ft8 を別のプロセスで呼ぶ。

別のプロセスにするのは、C の部品が異常終了しても、受信中のサーバーを巻き込まないため。
"""

from __future__ import annotations

import re
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BINARY = Path(__file__).parent / "bin" / "decode_ft8"
RATE = 12000  # decode_ft8 が受け取れる長さは、12 kHz で15秒まで
TIMEOUT_S = 10.0
TONE_WIDTH_HZ = 50.0  # 1局の幅（6.25 Hz × 8）
SNR_BAND_HZ = 2500.0  # SN比を表すときの雑音の幅（WSJT-X と同じ）

# 例: 000000 +16.5 +1.12 1741 ~  BA4IAW RA6ABC KN96（2つ目は同期の点数で、SN比ではない）
_LINE = re.compile(r"^\d{6}\s+\S+\s+([+-][\d.]+)\s+(\d+)\s+~\s+(.+?)\s*$")


class DecoderMissing(Exception):
    """解読部品がまだ作られていない。"""


class DecoderFailed(Exception):
    """解読部品が正しく終わらなかった。"""


@dataclass(frozen=True)
class Message:
    text: str
    tone_hz: float  # 一番低い音の高さ
    delay_s: float  # 枠の始まりから数えた送信の始まり。遅れなしなら約0.5秒
    snr_db: int  # 2500 Hz 幅の雑音に対する強さの目安


def ready(binary: Path = BINARY) -> bool:
    return binary.is_file()


def decode(audio: np.ndarray, sample_rate: float, binary: Path = BINARY) -> list[Message]:
    """1枠分の音（16bit）を解読し、音の低い順に返す。"""
    audio = _resample(audio, sample_rate)
    with tempfile.TemporaryDirectory(prefix="websdr-ft8-") as folder:
        path = Path(folder) / "slot.wav"
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(RATE)
            w.writeframes(audio.astype("<i2").tobytes())
        try:
            done = subprocess.run(
                [str(binary), str(path)], capture_output=True, timeout=TIMEOUT_S, check=True
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise DecoderFailed(f"{type(e).__name__}: {e}") from e
    level = _levels(audio)
    found: dict[str, Message] = {}
    for line in done.stdout.decode("utf-8", "replace").splitlines():
        if m := _LINE.match(line):
            tone = float(m[2])
            found.setdefault(m[3], Message(m[3], tone, float(m[1]), level(tone)))
    return sorted(found.values(), key=lambda x: x.tone_hz)


def _resample(audio: np.ndarray, rate: float) -> np.ndarray:
    size = int(15 * RATE)
    if abs(rate - RATE) > 0.001 * RATE:  # 11999 Hz などのわずかな違いは、そのままで読める
        t = np.arange(int(len(audio) * RATE / rate)) * (rate / RATE)
        audio = np.interp(t, np.arange(len(audio)), audio)
    return audio[:size]


def _levels(audio: np.ndarray):
    """音の高さ → SN比の目安。雑音の強さは、FT8 の範囲で静かなほうから10%の所とする（混んでいると、空いた所は少ない）。"""
    n = 3840  # 3.125 Hz 刻み
    rows = len(audio) // n
    if rows == 0:
        return lambda tone: 0
    x = audio[: rows * n].reshape(rows, n) * np.hanning(n)
    power = (np.abs(np.fft.rfft(x, axis=1)) ** 2).mean(0)
    hz = np.fft.rfftfreq(n, 1 / RATE)
    band = power[(hz >= 300) & (hz <= 2700)]
    noise = max(float(np.percentile(band, 10)), 1e-9)

    def snr(tone: float) -> int:
        inside = power[(hz >= tone - 3) & (hz <= tone + TONE_WIDTH_HZ - 3)]
        signal = max(float(inside.mean()) - noise, noise * 0.05) * TONE_WIDTH_HZ
        return round(10 * np.log10(signal / (noise * SNR_BAND_HZ)))

    return snr
