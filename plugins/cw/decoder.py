"""CW（モールス）の音声を、短点・長点の並び（文字ごとの符号）にする（docs/specs/plugins-cw.md「CW の解読方式」）。

サーバーから独立していて、音声を順に渡すだけで使える（C5）。
短点・長点1つ分の音を位相までそろえてまとめて測り、長さ・間隔の確率と符号表を合わせて、
全体として最も確からしい読み方を選ぶ（セミマルコフ・ビタビ）。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .words import SURE

FRAME_RATE = 200  # 時間の刻み（毎秒）
WPM = 5.3 * 1.12 ** np.arange(20)  # 速度の候補（5〜46 WPM）
BLOCK = 20  # まとめて処理するフレーム数
DECIDE = 50  # 速度を選び直し、文字を確定する間隔（フレーム）

LOOKAHEAD_S = 0.5  # 信号の強さの推定に使う、先の音の長さ
LAG_S = 1.2  # 読み方を確定するまで待つ長さ
LAG_UNITS = 12  # 遅い信号では、短点のこの倍数だけ待つ
ACQUIRE_S = 4.0  # 最初の確定まで待つ長さ（速度を見極めるため）
SPEED_WINDOW_S = 6.0  # 速度を選ぶときに見る長さ
LEVEL_WINDOW = 80  # 信号の強さを推定する範囲（フレーム）。長いと、1秒ほどの速い波で弱まった音を落とす
LEVEL_QUANTILE = 0.88  # その範囲の、下から何割のところを信号の強さとみなすか
LEVEL_MEMORY = 300  # 直前の強さを覚えておく長さ（フレーム）
LEVEL_FLOOR = 0.1  # 覚えている強さの、この割合を下限にする
LONE_DOT = 0.6  # 短点が1つだけのときの、上位5%の強さにかける値
SPEED_UNIT = 10.0  # 速度を探すときに仮定する短点の長さ（フレーム。24 WPM 相当）
REFINE_AFTER = 8  # 短点・長点をこの数だけ読んだら、その長さから速度を細かく合わせる
SPEED_ENERGY = 300.0  # 速度を探すときの、上限（鳴っている音の途中に間があるとみなす読み方を選ばないよう、高くする）
SPEED_MARGIN = 20.0  # 今の速度から乗り換えるのに必要な差
HISTORY_S = 5.0  # 残しておく音声の長さ（まだ確定していない分とは別に）

TONE_FAST_S = 0.5  # 相手局に交代したかを見る長さ
TONE_NEAR_HZ = 150.0  # 交信の相手とみなす音程の差
CHAR_TONE_HZ = 40  # 文字ごとの音程を測るときに、解読に使った音程から離れてよい幅

MARK_SD = 0.20  # 短点・長点の長さの揺れ（対数）
SPACE_SD = 0.26  # 短点・長点の間の揺れ
WORD = 1.45  # 語の区切りとみなす、文字の間との比
WORD_FLOOR = 4.3  # ただし短点のこの倍数以上
WIDE_GAPS = (5.5, 9.0)  # 文字の間を広く取る打ち方（短点の何倍か）
GAPS_KNOWN = 3  # 文字の間をこの数だけ見たら、その長さを使う
WIDE_MARGIN = 6.0  # 始まったばかりのとき、広い打ち方とみなすのに必要な差
GAP_MIN = 2.8  # 文字の間とみなす長さの下限（短点の何倍か）
GAP_SD = 0.30  # 文字の間の揺れ
MARK_COST = 1.0  # 短点・長点1つごとに引く点数
LEVELS = (
    (1.0, 0.6),
    (0.6, 0.3),
    (0.35, 0.1),
)  # 推定した強さより弱まっている場合とその割合
LONG_MARK = 40  # これより長い音は、前半と後半で位相が違ってもよい（フレーム）
PHASE_COST = 3.0  # そのかわりに引く点数
MAX_ENERGY = 60.0  # 短点1つのエネルギーと雑音の比の上限（雑音のない音声で、波形の細かい違いを気にしすぎないため）
MIN_EVIDENCE = 6.0  # 短点・長点1つあたりの確からしさがこれより低い文字は出さない（C3）

_NEVER = -1e18


@dataclass(frozen=True)
class Symbol:
    """読み終わった1文字分の符号。code が空なら語の区切り。"""

    code: str
    time_s: float  # 符号の終わり（語の区切りでは直前の文字の終わり）
    evidence: float  # 短点・長点1つあたりの確からしさ
    gap: float | None = None  # 直前の文字との間（短点の何倍か）。最初の文字では None
    usual_gap: float = 3.0  # この人のふだんの文字の間
    weakest: float = 0.0  # 一番聞き取りにくい短点・長点の、短点1つ分の長さあたりの確からしさ
    tone_hz: float | None = None  # この文字だけから測った音程
    mark_s: float = 0.0  # 短点・長点の長さの合計（長いほど tone_hz が正確）


def _log_i0(x: np.ndarray) -> np.ndarray:
    """ln I0(x) の近似（Olivares ほか 2018 の式）。"""
    x2 = x * x
    return (
        x + np.log1p(np.exp(-2 * x)) - 0.6931
        - 0.25 * np.log1p(0.25 * x2) + np.log((1 + 0.24273 * x2) / (1 + 0.43023 * x2))
    )  # fmt: skip


def _length(
    d: np.ndarray, expect: np.ndarray, sd: float, low: float, high: float
) -> np.ndarray:
    """長さ d の対数確率（対数正規分布）。expect の low〜high 倍の外は認めない。"""
    p = -0.5 * (np.log(d / expect) / sd) ** 2 - np.log(sd * d) - 0.92
    return np.where((d < low * expect) | (d > high * expect), _NEVER, p)


class _CodeTree:
    """符号表を、短点・長点を1つずつたどる木にしたもの。"""

    def __init__(self, weights: dict[str, float]) -> None:
        self.codes = [""]
        parent, dash, index = [0], [False], {"": 0}
        for code in sorted(weights, key=len):
            for n in range(1, len(code) + 1):
                if code[:n] not in index:
                    index[code[:n]] = len(self.codes)
                    self.codes.append(code[:n])
                    parent.append(index[code[: n - 1]])
                    dash.append(code[n - 1] == "-")
        self.parent = np.array(parent)
        is_dash = np.array(dash)
        self.dots = np.flatnonzero(~is_dash)[1:]
        self.dashes = np.flatnonzero(is_dash)
        total = sum(weights.values())
        self.log_prior = np.array(
            [
                np.log(weights[c] / total) * 0.5 if c in weights else _NEVER
                for c in self.codes
            ]
        )


class _Reader:
    """速度を1つに決めて、符号表に沿って読む。begin のフレームから始める。"""

    def __init__(
        self,
        tree: _CodeTree,
        unit: float,
        gap: float,
        sway: float,
        begin: int,
        after_char: bool,
    ) -> None:
        self.tree, self.unit, self.gap = tree, unit, gap
        self.begin = self.t = begin
        d = np.arange(1, int(4.6 * unit) + 2)

        def usable(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            i = np.flatnonzero(p > _NEVER)
            return i + 1, p[i]

        half = self.p_unfinished = np.log(0.5) - MARK_COST
        self.dot, self.p_dot = usable(
            _length(d, unit, sway * MARK_SD, 0.45, 2.1) + half
        )
        self.dash, self.p_dash = usable(
            _length(d, 3 * unit, sway * MARK_SD, 0.57, 1.53) + half
        )
        self.space, self.p_space = usable(_length(d, unit, sway * SPACE_SD, 0.35, 2.3))
        g = np.arange(1, int(max(2.3 * gap, 7) * unit) + 2)
        self.letter, p = usable(
            np.where(g < 1.6 * unit, _NEVER, _length(g, gap * unit, GAP_SD, 0.4, 2.3))
        )
        self.p_letter = p + np.log(0.8)
        self.word = int(max(WORD_FLOOR, WORD * gap) * unit)
        self.p_word = np.log(0.2) - np.log(4 * unit)
        self.pad = max(self.dash[-1], self.letter[-1], self.word) + 1
        self._allocate(6 * FRAME_RATE)
        r = self.pad
        if after_char:
            self.end[r] = 0.0
        else:
            self.idle[: r + 1] = 0.0
            self.ready[: r + 1, 0] = 0.0

    def _allocate(self, frames: int) -> None:
        shape = (self.pad + frames, len(self.tree.codes))
        self.mark, self.ready = np.full(shape, _NEVER), np.full(shape, _NEVER)
        self.mark_len, self.space_len = (
            np.zeros(shape, np.int32),
            np.zeros(shape, np.int32),
        )
        self.end, self.idle = np.full(shape[0], _NEVER), np.full(shape[0], _NEVER)
        self.end_node, self.gap_len = (
            np.zeros(shape[0], np.int32),
            np.zeros(shape[0], np.int32),
        )
        self.idle_from = np.full(shape[0], self.begin, np.int64)

    def _grow(self) -> None:
        for name in ("mark", "ready", "end", "idle"):
            a = getattr(self, name)
            setattr(self, name, np.concatenate([a, np.full_like(a, _NEVER)]))
        for name in ("mark_len", "space_len", "end_node", "gap_len", "idle_from"):
            a = getattr(self, name)
            setattr(self, name, np.concatenate([a, np.zeros_like(a)]))

    def step(self, evidence: np.ndarray) -> None:
        """evidence[d-1]: 直前の d フレームがずっと音だったことの確からしさ。"""
        self.t += 1
        self.last = evidence
        r = self.t - self.begin + self.pad
        if r >= len(self.end):
            self._grow()
        tree = self.tree
        for lengths, p, nodes in (
            (self.dot, self.p_dot, tree.dots),
            (self.dash, self.p_dash, tree.dashes),
        ):
            s = (
                self.ready[r - lengths][:, tree.parent[nodes]]
                + (p + evidence[lengths - 1])[:, None]
            )
            i = s.argmax(0)
            self.mark[r, nodes] = s[i, np.arange(len(nodes))]
            self.mark_len[r, nodes] = lengths[i]
        s = self.mark[r - self.space] + self.p_space[:, None]
        i = s.argmax(0)
        self.ready[r] = s[i, np.arange(s.shape[1])]
        self.space_len[r] = self.space[i]

        s = self.mark[r] + tree.log_prior
        node = int(s.argmax())
        if s[node] > self.end[r]:
            self.end[r], self.end_node[r] = s[node], node
        enter = self.end[r - self.word] + self.p_word
        if enter > self.idle[r - 1]:
            self.idle[r], self.idle_from[r] = enter, self.t - self.word
        else:
            self.idle[r], self.idle_from[r] = self.idle[r - 1], self.idle_from[r - 1]
        s = self.end[r - self.letter] + self.p_letter
        i = int(s.argmax())
        if s[i] > self.idle[r]:
            self.ready[r, 0], self.gap_len[r] = s[i], self.letter[i]
        else:
            self.ready[r, 0], self.gap_len[r] = self.idle[r], 0

    @property
    def score(self) -> float:
        r = self.t - self.begin + self.pad
        return float(max(self.mark[r].max(), self.ready[r].max()))

    def trace(self) -> list[tuple[str, int, list[tuple[int, int]]]]:
        """今までで最も確からしい読み方。(符号, 終わりのフレーム, [(始まり, 終わり), ...]) を古い順に返す。空の符号は語の区切り。"""
        r = self.t - self.begin + self.pad
        # 途中の文字は確定しないので、どの状態で終わっていてもよい
        inside_mark, inside_ready = (
            int(self.mark[r].argmax()),
            int(self.ready[r].argmax()),
        )
        t, node, mode = self.t, 0, "gap"
        best = self.ready[r, 0]
        if self.mark[r, inside_mark] > best:
            best, node, mode = self.mark[r, inside_mark], inside_mark, "mark"
        if self.ready[r, inside_ready] > best:
            best, node, mode = self.ready[r, inside_ready], inside_ready, "space"
        # 打っている途中の短点・長点。どこまで伸びるかはまだわからない
        unfinished = 0
        if self.t > self.begin:
            n = np.arange(1, min(len(self.last), self.pad - 1) + 1)
            for nodes, longest in (
                (self.tree.dots, int(self.unit)),
                (self.tree.dashes, int(3 * self.unit)),
            ):
                s = (
                    self.ready[r - n[:longest]][:, self.tree.parent[nodes]]
                    + self.last[n[:longest] - 1][:, None]
                )
                i, k = np.unravel_index(int(s.argmax()), s.shape)
                if s[i, k] + self.p_unfinished > best:
                    best, node, mode = (
                        s[i, k] + self.p_unfinished,
                        int(nodes[k]),
                        "mark",
                    )
                    unfinished = int(n[i])
        out, marks, open_char, end = [], [], True, t
        self.open_from = t  # 読みかけの文字の始まり
        while t > self.begin:
            r = t - self.begin + self.pad
            if mode == "gap":
                if self.gap_len[r]:
                    t -= int(self.gap_len[r])
                else:
                    t = int(self.idle_from[r])
                    out.append(("", t, []))
                    if t <= self.begin:
                        break
                if t <= self.begin:
                    break
                node, end, marks, open_char, mode = (
                    int(self.end_node[t - self.begin + self.pad]),
                    t,
                    [],
                    False,
                    "mark",
                )
            elif mode == "mark":
                n, unfinished = unfinished or int(self.mark_len[r, node]), 0
                marks.append((t - n, t))
                t -= n
                parent = int(self.tree.parent[node])
                if parent == 0:
                    if open_char:
                        self.open_from = t
                    else:
                        code = self.tree.codes[
                            int(self.end_node[end - self.begin + self.pad])
                        ]
                        out.append((code, end, marks[::-1]))
                    mode = "gap"
                else:
                    mode = "space"
                node = parent
            else:
                t -= int(self.space_len[r, node])
                mode = "mark"
        return out[::-1]


class _SpeedFinder:
    """速度の候補を並べて、どれが一番合うかを比べる（符号表は使わない）。"""

    def __init__(self, begin: int) -> None:
        self.unit = 1.2 / WPM * FRAME_RATE
        u, n = self.unit, len(WPM)
        self.longest = int(4.6 * u.max()) + 1
        d = np.arange(1, self.longest + 1)[:, None]
        half = np.log(0.5) - MARK_COST
        self.p_dot = _length(d, u, 0.22, 0.5, 2.0) + half
        self.p_dash = _length(d, 3 * u, 0.22, 0.6, 1.53) + half
        self.p_space = _length(d, u, 0.28, 0.4, 2.1) + np.log(0.62)
        self.gap = np.ceil(1.9 * u).astype(int)
        self.p_gap = np.log(0.38) - 1.0 - np.log(u)
        self.rows = 4 * self.longest
        self.r = self.longest + 1
        self.mark, self.ready = (
            np.full((self.rows, n), _NEVER),
            np.zeros((self.rows, n)),
        )
        self.idle = np.zeros(n)
        self.lanes = np.arange(n)
        # 途中の音と途中の無音は、どの速度でも同じように数える。短点や間として短すぎるからと数えないと、
        # 比べる区間の始まりがちょうどそこに当たったとき、遅い速度ほど点数の伸びが大きく見えてしまう
        self.unfinished = d <= 3 * u
        self.p_unfinished = np.log(0.5) - MARK_COST
        self.last = np.zeros(self.longest)
        self.scores: list[np.ndarray] = [np.zeros(n)]
        self.best: int | None = None

    def step(self, evidence: np.ndarray) -> None:
        self.r += 1
        if self.r >= self.rows:
            keep = self.longest + 1
            for a in (self.mark, self.ready):
                a[:keep] = a[self.r - keep : self.r].copy()
            self.r = keep
        r, past = self.r, slice(self.r - 1, self.r - self.longest - 1, -1)
        self.last = evidence[: self.longest]
        e = self.last[:, None]
        self.mark[r] = (self.ready[past] + np.maximum(self.p_dot, self.p_dash) + e).max(
            0
        )
        self.idle = np.maximum(
            self.idle, self.mark[r - self.gap, self.lanes] + self.p_gap
        )
        self.ready[r] = np.maximum(self.idle, (self.mark[past] + self.p_space).max(0))

    def choose(self) -> None:
        """速度を選び直す。"""
        past = slice(self.r - 1, self.r - self.longest - 1, -1)
        sounding = self.ready[past] + self.last[:, None] + self.p_unfinished
        unfinished = np.where(
            self.unfinished, np.maximum(sounding, self.mark[past]), _NEVER
        ).max(0)
        finished = np.maximum(self.mark[self.r], self.ready[self.r])
        self.scores.append(np.maximum(finished, unfinished))
        del self.scores[: -int(SPEED_WINDOW_S * FRAME_RATE / DECIDE) - 1]
        growth = self.scores[-1] - self.scores[0]
        best = int(growth.argmax())
        if self.best is None or growth[best] > growth[self.best] + SPEED_MARGIN:
            self.best = best


class CwDecoder:
    """音声（12 kHz 前後のモノラル）を feed で順に渡すと、確定した符号を返す。確定したものは変わらない（C1）。

    weights は符号ごとの出やすさ。ここにない符号は読まない。
    """

    def __init__(
        self,
        sample_rate: float,
        low_hz: float,
        high_hz: float,
        weights: dict[str, float],
    ) -> None:
        self.fs = float(sample_rate)
        self._tree = _CodeTree(weights)
        self._nfft = 2 ** round(np.log2(0.17 * self.fs))
        self._window = np.hanning(self._nfft)
        freqs = np.fft.rfftfreq(4 * self._nfft, 1 / self.fs)
        self._band = (freqs >= low_hz) & (freqs <= high_hz)
        self._freqs = freqs[self._band]
        # スペクトルの値を、1フレーム分を積分した雑音の大きさに直す
        self._noise_scale = self.fs / FRAME_RATE / (self._window**2).sum() / np.log(2)
        self._slowest = 1.15 * 1.2 / WPM[0] * FRAME_RATE  # 短点の長さの上限（フレーム）
        self._longest = int(4.6 * self._slowest) + 2
        self.tone_hz: float | None = None
        self._restart()

    @property
    def wpm(self) -> float | None:
        return None if self._unit is None else round(1.2 * FRAME_RATE / self._unit, 1)

    @property
    def snr_db(self) -> float | None:
        """キーを押している間の信号と、500 Hz 幅の雑音の比（直近3秒の最大）。"""
        return (
            10 * float(np.log10(max(v for _, v in self._snrs))) if self._snrs else None
        )

    def set_weights(self, weights: dict[str, float]) -> None:
        """符号ごとの出やすさを変える。まだ確定していない分から読み直す。"""
        self._tree = _CodeTree(weights)
        self._reader = None

    def feed(self, audio: np.ndarray) -> list[Symbol]:
        out: list[Symbol] = []
        for i in range(0, len(audio), self._nfft // 4):
            part = np.asarray(audio[i : i + self._nfft // 4], float)
            self._audio = np.concatenate([self._audio, part])
            self._samples += len(part)
            self._track_tone()
            out += self._advance(
                int((self._samples / self.fs - LOOKAHEAD_S) * FRAME_RATE), final=False
            )
        return out

    def flush(self) -> list[Symbol]:
        """受信の終わり・途切れ。溜まっている分を確定して返す。音程は次の音声にも引き継ぐ。"""
        out = self._advance(int(self._samples / self.fs * FRAME_RATE), final=True)
        self._restart()
        return out

    def _restart(self) -> None:
        self._audio = np.zeros(0)
        self._audio_from = 0  # _audio[0] の標本番号
        self._samples = 0
        self._spectra: list[np.ndarray] = []
        self._next_spectrum = self._nfft
        self._noises: list[tuple[float, float]] = []  # (時刻のフレーム, 雑音の大きさ)
        self._hold_until = 0.0
        # (このフレームから, 音程)
        self._tones: list[tuple[int, float]] = (
            [] if self.tone_hz is None else [(0, self.tone_hz)]
        )
        self._t = 0  # ここまで速度探しに使った
        self._speed = _SpeedFinder(0)
        self._reader: _Reader | None = None
        self._unit: float | None = None
        self._gap = 3.0
        self._sway = 1.0  # 手打ちの揺れの大きさ（標準を1とする）
        self._units: list[float] = []  # 直近の短点・長点から求めた短点の長さ
        self._gaps: list[float] = []
        self._begin, self._after_char = 0, False  # ここまで確定した
        self._last_end: int | None = None  # 直前の文字の終わり
        self._word_sent = True
        self._recent = 0.0
        self._snrs: list[tuple[int, float]] = []

    # ------------------------------------------------------------ 音程

    def _track_tone(self) -> None:
        hop = self._nfft // 2
        while self._next_spectrum <= self._samples:
            at = self._next_spectrum - self._nfft - self._audio_from
            block = self._audio[at : at + self._nfft] * self._window
            self._spectra.append(
                np.abs(np.fft.rfft(block, 4 * self._nfft))[self._band] ** 2
            )
            now = self._next_spectrum
            tone = self.tone_hz or float(self._freqs[int(self._spectra[-1].argmax())])
            near = np.abs(self._freqs - tone)
            ring = (near > 25) & (near < 200)
            quiet = float(
                np.median(self._spectra[-1][ring if ring.sum() > 20 else slice(None)])
            )
            self._noises.append(
                ((now - hop) * FRAME_RATE / self.fs, quiet * self._noise_scale + 1e-9)
            )
            self._next_spectrum += hop
            del self._spectra[: -int(3 * self.fs / hop)]
            if len(self._spectra) < 4:
                continue
            fast = self._spectra[-max(2, int(TONE_FAST_S * self.fs / hop) - 1) :]
            old = self.tone_hz
            tone = self._choose_tone(
                np.mean(self._spectra, axis=0), np.mean(fast, axis=0), now
            )
            if old is None or abs(tone - old) >= 8:
                # 離れた音程へ移った。まだ使っていない分から新しい音程で読む
                self.tone_hz = tone
                self._tones.append((self._t, tone))
                if self._t < ACQUIRE_S * FRAME_RATE and not self._after_char:
                    self._tones = [(0, tone)]
                    self._t, self._speed, self._reader = 0, _SpeedFinder(0), None
            elif now // hop % 4 == 0:
                self.tone_hz = self._fine_tone(tone)
                self._tones.append((self._t, self.tone_hz))

    def _choose_tone(self, slow: np.ndarray, fast: np.ndarray, now: int) -> float:
        """slow は直前3秒、fast は直前0.5秒の平均スペクトル。"""

        def around(spectrum: np.ndarray, hz: float) -> float:
            return float(spectrum[np.abs(self._freqs - hz) <= 6].max(initial=0))

        old = self.tone_hz
        best = float(self._freqs[int(slow.argmax())])
        if old is None:
            return best
        near = np.where(np.abs(self._freqs - old) <= TONE_NEAR_HZ, fast, 0)
        if (
            near.max() > 4 * around(fast, old)  # 今の音は止んでいて
            and near.max() > 0.3 * around(slow, old)  # 同じくらいの強さの音が
            and near.max() > 20 * np.median(fast)  # 雑音からはっきり浮いて出てきた
        ):
            self._hold_until = now + 3 * self.fs
            return float(self._freqs[int(near.argmax())])  # 交信の相手に代わった
        if now < self._hold_until:
            return old  # 直前3秒の平均には、まだ前の局の音が残っている
        if abs(best - old) < 40 or slow.max() > 4 * around(slow, old):
            return best
        return old

    def _fine_tone(self, tone: float) -> float:
        """位相をそろえて積分できるように、音程を1 Hz 以下まで細かく求める。

        短点・長点ごとに位相が切れる音源もあるので、長い区間のスペクトルではなく、20ミリ秒で位相がどれだけ進むかを見る。
        """
        x = self._audio[
            -int((1.5 if self._samples < self._hold_until else 3) * self.fs) :
        ]
        step = max(1, int(self.fs / 2000))
        lag = round(0.02 * self.fs / step)
        x = x[: len(x) // step * step]
        y = (
            (x * np.exp(-2j * np.pi * tone / self.fs * np.arange(len(x))))
            .reshape(-1, step)
            .sum(1)
        )
        z = np.concatenate([[0], np.cumsum(y)])
        z = z[lag:] - z[:-lag]
        turn = np.angle(np.sum(z[lag:] * np.conj(z[:-lag])))
        return tone + float(np.clip(turn / (2 * np.pi * lag * step / self.fs), -8, 8))

    # ------------------------------------------------------------ 確からしさ

    def _baseband(self, first: int, last: int) -> np.ndarray:
        """フレーム first〜last について、音程を0に移した信号の積分値（累積）。"""
        at = (np.arange(first, last + 1) * self.fs / FRAME_RATE).astype(int)
        x = self._audio[at[0] - self._audio_from : at[-1] - self._audio_from]
        tone = np.empty(last - first)
        tone[:] = self._tones[0][1]
        for frame, hz in self._tones:
            tone[max(0, frame - first) :] = hz
        phase = np.cumsum(np.repeat(tone, np.diff(at))) * (2 * np.pi / self.fs)
        z = np.concatenate([[0], np.cumsum(x * np.exp(-1j * phase))])
        return z[at - at[0]]

    def _noise(self, first: int, last: int) -> np.ndarray:
        """フレーム first〜last の雑音の大きさ。自動音量調整で急に持ち上がった分も追う。"""
        at, level = np.array(self._noises).T
        slow = np.array(
            [np.median(level[max(0, i - 24) : i + 9]) for i in range(len(level))]
        )
        if len(level) >= 3:
            padded = np.concatenate([level[:1], level, level[-1:]])
            now = (padded[:-2] + padded[1:-1] + padded[2:]) / 3
            slow = np.where(now > 1.6 * slow, now, slow)
        return np.interp(np.arange(first, last) + 0.5, at, slow)

    def _evidence(
        self, first: int, last: int, unit: float, limit: float | None = None
    ) -> np.ndarray:
        """フレーム first+1〜last について、直前の d フレームがずっと音だったことの対数尤度比（行: フレーム、列: d-1）。"""
        ahead = min(
            int(self._samples / self.fs * FRAME_RATE),
            last + int(LOOKAHEAD_S * FRAME_RATE),
        )
        start = max(
            0,
            first - self._longest - LEVEL_MEMORY,
            int(np.ceil(self._audio_from * FRAME_RATE / self.fs)),
        )
        z = self._baseband(start, ahead)
        noise = self._noise(start, last)
        # 信号の強さ: 前後0.2秒の、短点1つ分ずつの大きさの上のほう。弱まったり強まったりするのを追う
        k = max(5, int(0.8 * unit))
        a = np.abs(z[k:] - z[:-k]) / k
        if len(a) < 2:
            a = np.zeros(2)
        half = LEVEL_WINDOW // 2
        a = np.concatenate([np.full(half + k // 2, a[0]), a, np.full(half + k, a[-1])])
        grid = np.arange(-(start % 10), last - start + 10, 10)
        window = np.lib.stride_tricks.sliding_window_view(a, LEVEL_WINDOW)[
            np.clip(grid, 0, len(a) - LEVEL_WINDOW)
        ]
        nth = int(LEVEL_QUANTILE * LEVEL_WINDOW)
        peak = int(0.95 * LEVEL_WINDOW)
        window = np.partition(window, (nth, peak), axis=1)
        top = np.maximum(
            window[:, nth], LONE_DOT * window[:, peak]
        )  # 短点が1つだけのときは、上のほうだけに出る
        # 無音の間も直前の強さを覚えておき、小さな雑音を短点と間違えないようにする
        steps = LEVEL_MEMORY // 10
        before = np.lib.stride_tricks.sliding_window_view(
            np.concatenate([np.zeros(steps), top]), steps + 1
        )
        top = np.maximum(top, LEVEL_FLOOR * before.max(axis=1))
        amp2 = np.interp(np.arange(last - start) + 0.5, grid, top) ** 2
        amp2 = np.maximum(amp2 - noise / k, 2.5 * noise / k)
        snr = float(amp2[-1] / noise[-1]) * FRAME_RATE / 500
        self._snrs = [(t, v) for t, v in self._snrs if t > last - 3 * FRAME_RATE] + [
            (last, snr)
        ]
        local = np.maximum(noise, amp2 * unit / (limit or MAX_ENERGY))
        matched = np.concatenate(
            [[0], np.cumsum(np.diff(z[: last - start + 1]) * np.sqrt(amp2) / local)]
        )
        energy = np.concatenate([[0], np.cumsum(amp2 / local)])

        n = self._longest
        missing = max(0, n - (first - start))
        matched = np.concatenate([np.zeros(missing), matched])
        energy = np.concatenate([np.zeros(missing), energy])
        rows = np.arange(1, last - first + 1)[:, None] + first - start + missing
        cols = rows - np.arange(1, n + 1)

        def likelihood(begin: np.ndarray, end: np.ndarray) -> np.ndarray:
            e = energy[end] - energy[begin]
            # 予想より強い音（空電など）は、予想どおりの強さとして扱う
            q = np.minimum(np.abs(matched[end] - matched[begin]), 1.5 * e)
            parts = [np.log(w) - c * c * e + _log_i0(2 * c * q) for c, w in LEVELS]
            best = np.maximum(np.maximum(parts[0], parts[1]), parts[2])
            return best + np.log(sum(np.exp(np.maximum(p - best, -50)) for p in parts))

        whole = likelihood(cols, rows)
        # 長い音は、途中で位相がずれていてもよい（音程の推定の誤差や、周波数の揺れ）
        long = cols[:, LONG_MARK:]
        middle = (long + rows) // 2
        halves = likelihood(long, middle) + likelihood(middle, rows) - PHASE_COST
        whole[:, LONG_MARK:] = np.maximum(whole[:, LONG_MARK:], halves)
        return whole

    # ------------------------------------------------------------ 読む

    def _advance(self, until: int, final: bool) -> list[Symbol]:
        out: list[Symbol] = []
        if self.tone_hz is None or not self._noises:
            return out
        while self._t < until and (final or self._t + BLOCK <= until):
            last = min(until, self._t + BLOCK - self._t % BLOCK)
            for row in self._evidence(self._t, last, SPEED_UNIT, SPEED_ENERGY):
                self._speed.step(row)
            if self._reader is not None:
                for row in self._evidence(self._t, last, self._reader.unit):
                    self._reader.step(row)
            before, self._t = self._t, last
            if before // DECIDE != last // DECIDE:
                out += self._decide(final=False)
        if final and self._t > 0:
            out += self._decide(final=True)
        self._forget()
        return out

    def _decide(self, final: bool) -> list[Symbol]:
        self._speed.choose()
        unit = float(self._speed.unit[self._speed.best])
        if self._unit is None or abs(np.log(unit / self._unit)) > (
            0.25 if self._units else 0.0
        ):
            self._unit = unit
            self._units, self._reader = [], None
        if not final and self._t < ACQUIRE_S * FRAME_RATE:
            return []
        if self._reader is None or abs(np.log(self._reader.unit / self._unit)) > 0.04:
            self._reread()
        limit = (
            self._t
            if final
            else self._t - int(max(LAG_S * FRAME_RATE, LAG_UNITS * self._unit))
        )
        out: list[Symbol] = []
        read, silent = False, False
        path = self._reader.trace()
        first_mark = self._reader.open_from
        for code, end, marks in path:
            if code and end <= limit:
                out += self._accept(code, end, marks)
                read, silent = True, False
            elif not code and (final or end + self._reader.word <= limit):
                silent = True
            else:
                if marks:
                    first_mark = marks[0][0]
                break
        # 語の区切りかどうかは、次の文字が来たときに間隔と一緒に渡して決めてもらう。十分長く空いたら先に区切る
        if self._last_end is not None and not self._word_sent:
            quiet = min(limit, first_mark) - self._last_end
            if final or quiet >= SURE * self._gap * self._unit:
                out.append(Symbol("", self._last_end / FRAME_RATE, 0.0))
                self._word_sent = True
        rest = min(limit, first_mark - int(self._unit))
        if silent and rest - self._begin > 2 * FRAME_RATE:
            self._begin, self._after_char = rest, False  # 無音が続いている
            read = True
        if read and not final:
            self._reread()
        return out

    def _accept(
        self, code: str, end: int, marks: list[tuple[int, int]]
    ) -> list[Symbol]:
        gap, usual = None, self._gap
        if self._last_end is not None:
            gap = (marks[0][0] - self._last_end) / self._unit
        self._last_end = end
        first = max(0, marks[0][0] - 1)
        e = self._evidence(first, end, self._unit)
        each = [float(e[b - first - 1, b - a - 1]) for a, b in marks]
        evidence = float(np.mean(each))
        weakest = min(
            v / (3 if s == "-" else 1) for s, v in zip(code, each, strict=True)
        )
        if self._after_char:
            self._gaps.append(min(14.0, (marks[0][0] - self._begin) / self._unit))
            del self._gaps[:-24]
        self._begin, self._after_char = end, True
        keep = 0.7 ** min(len(marks), 4)
        self._recent = keep * self._recent + (1 - keep) * evidence
        if (
            min(evidence, self._recent)
            if len(marks) == 1
            else max(evidence, self._recent)
        ) < MIN_EVIDENCE:
            return []
        self._units += [
            (b - a) / (3 if s == "-" else 1)
            for s, (a, b) in zip(code, marks, strict=True)
        ]
        del self._units[:-16]
        if len(self._units) >= REFINE_AFTER:
            self._sway = float(np.clip(np.std(np.log(self._units)) / 0.17, 0.8, 1.4))
            self._unit = min(self._slowest, float(np.exp(np.mean(np.log(self._units)))))
        if len(self._gaps) >= GAPS_KNOWN:
            self._gap = float(np.clip(np.quantile(self._gaps, 0.35), GAP_MIN, 10))
        self._word_sent = False
        tone = self._tone_of(marks)
        mark_s = sum(b - a for a, b in marks) / FRAME_RATE
        return [
            Symbol(code, end / FRAME_RATE, evidence, gap, usual, weakest, tone, mark_s)
        ]

    def _tone_of(self, marks: list[tuple[int, int]]) -> float:
        """1文字の短点・長点だけから測った音程。局を見分けるのに使う。

        短点・長点ごとに位相が切れてもよいように、1つずつのスペクトルの強さを足して、一番強い所を選ぶ。
        """
        used = [hz for frame, hz in self._tones if frame <= marks[-1][1]]
        base = used[-1] if used else self._tones[0][1]
        step = max(1, int(self.fs / 1000))
        offsets = np.arange(-CHAR_TONE_HZ, CHAR_TONE_HZ + 1)
        power = np.zeros(len(offsets))
        for a, b in marks:
            first, last = (int(f * self.fs / FRAME_RATE) for f in (a, b))
            x = self._audio[max(0, first - self._audio_from) : last - self._audio_from]
            x = x[: len(x) // step * step]
            y = x * np.exp(-2j * np.pi * base / self.fs * np.arange(len(x)))
            y = y.reshape(-1, step).sum(1)
            t = np.arange(len(y)) * step / self.fs
            power += np.abs(np.exp(-2j * np.pi * np.outer(offsets, t)) @ y) ** 2
        i = int(power.argmax())
        peak = float(offsets[i])
        if 0 < i < len(offsets) - 1:
            low, mid, high = power[i - 1 : i + 2]
            if low + high < 2 * mid:
                peak += 0.5 * (low - high) / (low - 2 * mid + high)
        return base + peak

    def _reread(self) -> None:
        """まだ確定していない分を、今の速度で読み直す。"""
        # 文字の間がどれくらい広いか、まだわからないうちは、両方で読んで合うほうにする
        gaps = (self._gap,) if len(self._gaps) >= GAPS_KNOWN else (3.0, *WIDE_GAPS)
        args = [
            (self._tree, self._unit, gap, self._sway, self._begin, self._after_char)
            for gap in gaps
        ]
        readers = [_Reader(*a) for a in args]
        for first in range(self._begin, self._t, 100):
            for row in self._evidence(first, min(self._t, first + 100), self._unit):
                for reader in readers:
                    reader.step(row)
        self._reader = readers[0]
        wide = max(readers, key=lambda reader: reader.score)
        if wide.score > self._reader.score + WIDE_MARGIN:
            self._reader = wide

    def _forget(self) -> None:
        """もう使わない音声を捨てる。"""
        keep = min(self._begin, self._t) - self._longest - int(HISTORY_S * FRAME_RATE)
        keep = min(int(keep * self.fs / FRAME_RATE), self._next_spectrum - self._nfft)
        if keep - self._audio_from > self.fs:
            self._audio = self._audio[keep - self._audio_from :]
            self._audio_from = keep
            first = int(keep * FRAME_RATE / self.fs)
            old = [i for i, (frame, _) in enumerate(self._tones) if frame <= first]
            del self._tones[: old[-1] if old else 0]
            old = [i for i, (frame, _) in enumerate(self._noises) if frame <= first]
            del self._noises[: max(0, len(old) - 24)]
