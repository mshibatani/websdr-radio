"""Waterfall calculations: default view, finding where signals are, spectrum from audio."""

from __future__ import annotations

import math

import numpy as np

from .sources.base import TuneParams, WaterfallFrame, WaterfallView

DEFAULT_SPAN_KHZ = 234.0  # wide enough to fit one amateur band (zoom 7 on a 30 MHz receiver)
DEFAULT_SPEED = "med"
SPEEDS = ("1hz", "med", "fast")


def listen_center_khz(params: TuneParams) -> float:
    """聞いている周波数＝パスバンドの中央（USB ならダイヤルの少し上、LSB なら少し下、CW なら指定の周波数）。"""
    return params.carrier_khz + (params.low_cut + params.high_cut) / 2000


def default_view(params: TuneParams, full_span_khz: float, zoom_max: int = 14) -> WaterfallView:
    zoom = round(math.log2(max(full_span_khz, 1.0) / DEFAULT_SPAN_KHZ))
    return WaterfallView(max(0, min(zoom_max, zoom)), listen_center_khz(params), DEFAULT_SPEED)


def view_span_khz(view: WaterfallView, full_span_khz: float) -> float:
    return full_span_khz / (1 << view.zoom)


def frame_dbm(frame: WaterfallFrame) -> np.ndarray:
    return np.frombuffer(frame.bins, dtype=np.uint8).astype(np.float32) - 255.0


def find_peaks(
    values: np.ndarray,
    start_khz: float,
    span_khz: float,
    min_snr_db: float = 10.0,
    limit: int = 20,
) -> dict:
    """Group runs of bins that rise at least min_snr_db above the noise floor (median) into signals."""
    if values.size == 0:
        return {"noise_db": None, "peaks": []}
    noise = float(np.median(values))
    above = values > noise + min_snr_db
    edges = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(np.int8), [0]))))
    bin_khz = span_khz / values.size
    peaks = []
    for s, e in edges.reshape(-1, 2):
        i = int(s + np.argmax(values[s:e]))
        peaks.append(
            {
                "freq_khz": round(start_khz + (i + 0.5) * bin_khz, 3),
                "width_khz": round(float((e - s) * bin_khz), 3),
                "level_db": round(float(values[i]), 1),
                "snr_db": round(float(values[i]) - noise, 1),
            }
        )
    peaks.sort(key=lambda p: -p["snr_db"])
    return {"noise_db": round(noise, 1), "peaks": peaks[:limit]}


def waterfall_peaks(frame: WaterfallFrame, min_snr_db: float, limit: int) -> dict:
    result = find_peaks(frame_dbm(frame), frame.start_khz, frame.span_khz, min_snr_db, limit)
    return {"start_khz": frame.start_khz, "span_khz": frame.span_khz, "unit": "dBm", **result}


def stack_frames(frames: list[WaterfallFrame]) -> tuple[float, float, np.ndarray]:
    """直近の行を、最後の行の周波数の並びにそろえて重ねる。(左端 kHz, 1点の幅 kHz, 行×点の dBm) を返す。

    同調すると表示範囲がずれるので、前の行は重なる部分だけを使う。ない所は NaN。拡大率の違う行は使わない。
    """
    last = frames[-1]
    n = len(last.bins)
    step = last.span_khz / n
    same = [f for f in frames if len(f.bins) == n and abs(f.span_khz - last.span_khz) < 1e-6 * last.span_khz]
    levels = np.full((len(same), n), np.nan, np.float32)
    for row, frame in zip(levels, same, strict=True):
        shift = round((frame.start_khz - last.start_khz) / step)
        a, b = max(0, shift), min(n, n + shift)
        if a < b:
            row[a:b] = frame_dbm(frame)[a - shift : b - shift]
    return last.start_khz, step, levels


def audio_band(params: TuneParams) -> tuple[float, float, int]:
    """Audio frequency range (Hz) of the passband, and the direction that maps it to RF (+1 / -1)."""
    low, high = params.low_cut, params.high_cut
    if params.mode == "lsb":
        return float(-high), float(-low), -1
    if params.mode in ("am", "nbfm"):
        return 0.0, float(max(abs(low), abs(high))), +1
    return float(max(0, low)), float(high), +1


def audio_spectrum(pcm: bytes, sample_rate: float, nfft: int = 2048) -> tuple[np.ndarray, np.ndarray]:
    """Averaged spectrum (Welch's method). Returns (frequency in Hz, relative level in dB)."""
    x = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
    if x.size < nfft:
        x = np.pad(x, (0, nfft - x.size))
    window = np.hanning(nfft).astype(np.float32)
    step = nfft // 2
    segments = [x[i : i + nfft] * window for i in range(0, x.size - nfft + 1, step)]
    power = np.mean([np.abs(np.fft.rfft(s)) ** 2 for s in segments], axis=0)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    return freqs, 10 * np.log10(power + 1e-12)


def audio_peaks(
    pcm: bytes, sample_rate: float, params: TuneParams, min_snr_db: float, limit: int
) -> dict:
    """Find signal positions from the received audio (only the narrow range inside the passband)."""
    freqs, level = audio_spectrum(pcm, sample_rate)
    lo, hi, direction = audio_band(params)
    mask = (freqs >= lo) & (freqs <= hi)
    band_freqs, band_level = freqs[mask], level[mask]
    if band_freqs.size == 0:
        return {"start_khz": params.carrier_khz, "span_khz": 0.0, "unit": "dB", "noise_db": None, "peaks": []}
    span_khz = (hi - lo) / 1000
    result = find_peaks(band_level, lo / 1000, span_khz, min_snr_db, limit)
    for p in result["peaks"]:
        # convert audio frequency (kHz) to RF
        p["audio_hz"] = round(p["freq_khz"] * 1000)
        p["freq_khz"] = round(params.carrier_khz + direction * p["freq_khz"], 3)
    start = params.carrier_khz + (lo / 1000 if direction > 0 else -hi / 1000)
    return {"start_khz": round(start, 3), "span_khz": span_khz, "unit": "dB", **result}
