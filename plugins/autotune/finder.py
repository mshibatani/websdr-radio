"""ウォーターフォールの直近数秒、または受信した音から信号を見つけ、合わせる周波数を決める。サーバーから独立している。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_ROWS = 3  # これだけの行がそろった点だけを使う
RISE_DB = 6.0  # 雑音よりこれだけ強ければ信号とみなす
RISE_FEW_DB = (
    10.0  # 行が少ないと雑音のばらつきが大きいので、これを行数で割った分だけ厳しくする
)
NOISE_KHZ = 20.0  # 雑音の強さを求める範囲の幅
NOISE_BINS = 129  # その最小の点数
FILLED = 0.3  # 1つの信号とみなした範囲のうち、雑音より強い点の割合の下限
CROWD_KHZ, CROWD = (
    0.5,
    3,
)  # この距離の中に、ほかの細い山がこれだけあれば、声の倍音や FT8 とみなす
CLICK_KHZ, CLICK_DB = 0.7, 15.0  # キークリックとみなす、強い局からの距離と強さの差
NOISE_QUANTILE = 0.3  # その範囲の、下から何割のところを雑音とみなすか


@dataclass(frozen=True)
class _Mode:
    join_khz: float  # これより狭い切れ目は、1つの信号の中とみなす
    min_khz: float  # これより狭いものは、このモードの信号とみなさない
    max_khz: float  # 山の上から10 dB 以内の幅がこれより広いものも同じ
    apart_khz: float  # 今の周波数からこれだけ離れたものを「次」とみなす
    grid_khz: float  # 合わせる周波数の刻み
    band_khz: float  # 雑音の強さを比べる幅。細かく見るほど弱い信号まで見えるので、聞き取れない弱さのものを除くのに使う


MODES = {
    # 狭い信号だけに止まる。FT8 の集まりや音声では止まらない
    "cw": _Mode(0.1, 0.0, 1.0, 0.25, 0.01, 0.5),
    # 声の幅のある信号だけに止まる
    "usb": _Mode(0.7, 0.8, np.inf, 1.0, 0.5, 0.0),
    "lsb": _Mode(0.7, 0.8, np.inf, 1.0, 0.5, 0.0),
    "am": _Mode(1.5, 0.0, np.inf, 2.5, 1.0, 2.0),
    "nbfm": _Mode(3.0, 0.0, np.inf, 5.0, 1.0, 2.0),
}


@dataclass(frozen=True)
class Signal:
    tune_khz: float  # 合わせる周波数（USB / LSB ではダイヤル、CW と AM では信号の中心）
    snr_db: float


def find_signals(
    levels: np.ndarray,
    start_khz: float,
    step_khz: float,
    mode: str,
    low_cut: int,
    high_cut: int,
) -> list[Signal]:
    """levels は 行×点 の dBm（データのない所は NaN）。周波数の低い順に返す。

    USB では下の端、LSB では上の端が levels の範囲で切れている信号は、合わせる位置がわからないので返さない。
    """
    rule = MODES[mode]
    rows = np.isfinite(levels).sum(0)
    known = rows >= MIN_ROWS
    if not known.any():
        return []
    # 数秒分を電力で平均する。モールスや声の切れ目に当たっても見落とさず、雑音の一瞬の山にも止まらない
    power = np.where(np.isfinite(levels), 10 ** (np.nan_to_num(levels) / 10), 0).sum(0)
    level = 10 * np.log10(power / np.maximum(rows, 1) + 1e-30)
    level[~known] = np.median(level[known])
    rise = level - _noise(level, step_khz)
    need = RISE_DB
    if (
        rule.band_khz > step_khz
    ):  # モールスは半分ほどの時間しか鳴らないので、平均では3 dB 弱く見える
        need = max(need, 10 * np.log10(rule.band_khz / step_khz) - 3)
    above = known & (rise > need + RISE_FEW_DB / np.maximum(rows, 1))

    edges = np.flatnonzero(np.diff(np.concatenate(([0], above.astype(np.int8), [0]))))
    runs: list[list[int]] = []
    for a, b in edges.reshape(-1, 2).tolist():
        if runs and (a - runs[-1][1]) * step_khz <= rule.join_khz:
            runs[-1][1] = b
        else:
            runs.append([a, b])

    found = []
    for a, b in runs:
        top = a + int(level[a:b].argmax())
        strong = np.flatnonzero(level[a:b] > level[top] - 10)
        width = (strong[-1] - strong[0] + 1) * step_khz
        # 表示が粗いときは、狭い信号でも数点に広がって見える
        if (b - a) * step_khz < rule.min_khz or width > max(rule.max_khz, 4 * step_khz):
            continue
        if rule.min_khz and above[a:b].mean() < FILLED:
            continue  # 離れた細い音がつながって、幅の広い信号に見えているだけ
        if (mode == "usb" and a == 0) or (mode == "lsb" and b == len(level)):
            continue
        if mode == "usb":  # 声の低い端が、パスバンドの下の端に来るように
            tune = start_khz + a * step_khz - low_cut / 1000
        elif mode == "lsb":
            tune = start_khz + b * step_khz - high_cut / 1000
        else:
            tune = start_khz + (top + 0.5 + _summit(level, top)) * step_khz
        tune = round(round(tune / rule.grid_khz) * rule.grid_khz, 3)
        found.append(Signal(tune, float(rise[top])))
    return _stations(found) if mode == "cw" else found


def _stations(found: list[Signal]) -> list[Signal]:
    """モールスの局らしいものだけを残す。声の倍音や FT8 の集まり、強い局のキークリック（打鍵の縁で広がる音）を除く。"""
    at = np.array([s.tune_khz for s in found])
    snr = np.array([s.snr_db for s in found])
    apart = np.abs(at[:, None] - at)
    near = apart < CROWD_KHZ
    crowded = near.sum(1) > CROWD  # 自分も数に入っている
    in_crowd = (near & crowded).any(1)  # 集まりの端は、片側にしか仲間がいない
    click = ((apart < CLICK_KHZ) & (snr > snr[:, None] + CLICK_DB)).any(1)
    return [s for s, drop in zip(found, in_crowd | click, strict=True) if not drop]


def audio_levels(audio: np.ndarray, sample_rate: float) -> tuple[float, np.ndarray]:
    """音声を、約23 Hz刻みの強さの並びにする。(1点の幅 kHz, 行×点 の dB) を返す。i 番目の点の中央は i×幅。"""
    size = 2 ** round(np.log2(sample_rate / 23.4))
    rows = np.lib.stride_tricks.sliding_window_view(audio.astype(float), size)[
        :: size // 2
    ]
    power = np.abs(np.fft.rfft(rows * np.hanning(size), axis=1)) ** 2
    return sample_rate / size / 1000, 10 * np.log10(power + 1e-3)


def next_signal(
    signals: list[Signal], now_khz: float, up: bool, mode: str, step_khz: float
) -> Signal | None:
    """今の周波数から見て、上（下）で一番近い信号。今聞いている信号は数えない。"""
    apart = max(MODES[mode].apart_khz, 1.5 * step_khz)
    if up:
        return min(
            (s for s in signals if s.tune_khz >= now_khz + apart),
            key=lambda s: s.tune_khz,
            default=None,
        )
    return max(
        (s for s in signals if s.tune_khz <= now_khz - apart),
        key=lambda s: s.tune_khz,
        default=None,
    )


def _noise(level: np.ndarray, step_khz: float) -> np.ndarray:
    """周波数ごとの雑音の強さ。バンドによって雑音の高さが違うので、近くの点から求める。"""
    n = len(level)
    size = min(n, max(NOISE_BINS, round(NOISE_KHZ / step_khz)))
    windows = np.lib.stride_tricks.sliding_window_view(level, size)
    low = np.quantile(windows, NOISE_QUANTILE, axis=1)
    return low[np.clip(np.arange(n) - size // 2, 0, len(low) - 1)]


def _summit(level: np.ndarray, top: int) -> float:
    """山の頂上の位置を、両隣との強さから1点より細かく求める（放物線の頂点）。"""
    if not 0 < top < len(level) - 1:
        return 0.0
    a, b, c = level[top - 1 : top + 2]
    bend = a - 2 * b + c
    return float(np.clip(0.5 * (a - c) / bend, -0.5, 0.5)) if bend < 0 else 0.0
