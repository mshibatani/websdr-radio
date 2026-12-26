"""続けて2回打たれたコールサインを、文字にする前の確からしさのまま合わせて読む（docs/specs/plugins-cw.md「繰り返しからの候補」）。

解読（decoder.py）の横で、出てきた符号と音声を見るだけで、解読には何も返さない。
DE・CQ・TEST の後だけで動き、1回目と2回目が同じだと言い切れなければ何も出さない。
"""

from __future__ import annotations

import copy
import logging
import re
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass

import numpy as np

from .decoder import FRAME_RATE, CwDecoder, Symbol, _CodeTree, _Reader
from .tables import LATIN

log = logging.getLogger(__name__)

ANCHORS = frozenset({"DE", "CQ", "TEST"})
KEEP_S = 28.0  # 残しておく音声の長さ
REACH_S = 22.0  # 手がかりの語から、この長さまでを見る
MIN_CHARS = 6  # 2回分の符号がこれより少なければ試さない
CALL_UNITS = (22, 110)  # コールサイン1回分の長さ（短点の何倍か）
SAME_LENGTH = 0.14  # 1回目と2回目の長さの違い（対数）の上限
SPLITS = 3  # 切れ目の候補を、長さが近い順にいくつ試すか
MARGIN_UNITS = 2.5  # 前後に余分に見る長さ
BEAM = 8
LONGEST_CALL = 7  # 候補の文字数の上限
LONGEST_ALONE = 9  # 1回ずつ読むときの上限。短くすると、長すぎる区間で失う点が小さく見え、諦めなくなる

# 諦める基準。合成信号で決めた
HEAD_LOSS = 10.0  # 出だしの1文字を共通にすることで失う点
LOSS = 25.0  # 全体を共通にすることで失う点
LEAD = 5.0  # 2位の候補との差

MAX_WAITING = 8  # 計算待ちの上限
FINISH_S = 3.0  # 受信の終わりに、計算を待つ長さの上限

_NEVER = -1e18
_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
_CODES = {ch: code for code, ch in LATIN.items() if ch in set(_CHARS)}
_TREE = _CodeTree({code: 1.0 for code in _CODES.values()})
_NODES = {ch: _TREE.codes.index(code) for ch, code in _CODES.items()}
_PREFIX = r"(?:[A-Z]{1,2}|\d[A-Z]|[A-Z]\d)"
_CALL = re.compile(_PREFIX + r"\d[A-Z]{1,4}")
_CALL_BEGINNING = re.compile(rf"\d|{_PREFIX}|{_PREFIX}\d[A-Z]{{0,4}}")


class _Copy:
    """1回分の送信。どの時刻に、どの長さの短点・長点があったらしいかを、決めつけずに点数で持つ。"""

    def __init__(self, sound: CwDecoder, unit: float, first: int, last: int) -> None:
        reader = _Reader(_TREE, unit, 3.0, 1.0, 0, False)
        evidence = sound._evidence(first, last, unit)
        self.frames = len(evidence)
        self.pad = int(max(reader.dash[-1], reader.letter[-1], reader.space[-1])) + 1
        self.rows = np.arange(self.pad, self.pad + self.frames)
        self.space, self.p_space = reader.space, reader.p_space
        self.letter, self.p_letter = reader.letter, reader.p_letter

        def score(lengths: np.ndarray, p: np.ndarray) -> np.ndarray:
            s = evidence[:, lengths - 1] + p
            s[np.arange(1, self.frames + 1)[:, None] < lengths] = _NEVER
            return s

        self.marks = {
            ".": (reader.dot, score(reader.dot, reader.p_dot)),
            "-": (reader.dash, score(reader.dash, reader.p_dash)),
        }
        self.rest = self._rest()

    def _rest(self) -> np.ndarray:
        """各時刻で文字が終わったとして、残りの音を（文字を気にせず）一番うまく説明したときの点。

        途中まで読んだ候補どうしを、残りの長さが違っても公平に比べるために足す。
        """
        n = self.frames
        gaps = np.concatenate([self.space, self.letter])
        p_gaps = np.concatenate([self.p_space, self.p_letter])
        begin, rest = np.full(n + 1, _NEVER), np.zeros(n + 1)
        for t in range(n, -1, -1):
            for lengths, score in self.marks.values():
                k = np.flatnonzero(t + lengths <= n)
                if len(k):
                    end = t + lengths[k]
                    begin[t] = max(begin[t], (score[end - 1, k] + rest[end]).max())
            k = t + gaps <= n
            if k.any():
                rest[t] = max(0.0, (begin[t + gaps[k]] + p_gaps[k]).max())
        return np.concatenate([np.zeros(self.pad - 1), rest])

    def _step(self, before: np.ndarray, lengths: np.ndarray, p) -> np.ndarray:
        out = np.full(self.pad + self.frames, _NEVER)
        out[self.rows] = (before[self.rows[:, None] - lengths] + p).max(1)
        return out

    def start(self) -> np.ndarray:
        """どこから始まってもよい。"""
        out = np.full(self.pad + self.frames, _NEVER)
        out[self.pad - 1 :] = 0.0
        return out

    def after(self, end: np.ndarray) -> np.ndarray:
        """文字の終わりから、次の文字の始まりへ。"""
        return self._step(end, self.letter, self.p_letter)

    def extend(self, ready: np.ndarray) -> dict[str, np.ndarray]:
        """次の1文字ごとに、その文字がどの時刻で終わるかの点。"""
        begins, marks = [ready], [ready]
        for node in range(1, len(_TREE.codes)):
            lengths, score = self.marks[_TREE.codes[node][-1]]
            mark = self._step(begins[_TREE.parent[node]], lengths, score)
            marks.append(mark)
            begins.append(self._step(mark, self.space, self.p_space))
        return {ch: marks[i] + _TREE.log_prior[i] for ch, i in _NODES.items()}


def _read(
    copies: list[_Copy],
    longest: int,
    beginning: re.Pattern | None = None,
    whole: re.Pattern | None = None,
) -> list[tuple[float, str]]:
    """すべての回に共通する文字列を、点の合計が高い順に返す。"""
    live = [("", [c.start() for c in copies])]
    done: list[tuple[float, str]] = []
    for _ in range(longest):
        found = []
        for text, begins in live:
            nexts = [c.extend(b) for c, b in zip(copies, begins, strict=True)]
            for ch in _CHARS:
                longer = text + ch
                if beginning is not None and not beginning.fullmatch(longer):
                    continue
                ends = [n[ch] for n in nexts]
                score = sum(float(e.max()) for e in ends)
                if score < -1e17:
                    continue
                hope = sum(
                    float((e + c.rest).max()) for e, c in zip(ends, copies, strict=True)
                )
                found.append((hope, longer, ends))
                if whole is None or whole.fullmatch(longer):
                    done.append((score, longer))
        found.sort(key=lambda f: -f[0])
        live = [
            (text, [c.after(e) for c, e in zip(copies, ends, strict=True)])
            for _, text, ends in found[:BEAM]
        ]
        if not live:
            break
    return sorted(done, reverse=True)[:2]


def _head_loss(copies: list[_Copy]) -> float:
    """出だしの1文字を共通にすることで失う点。"""
    scores = []
    for c in copies:
        ends = c.extend(c.start())
        scores.append([float((ends[ch] + c.rest).max()) for ch in _CHARS])
    each = np.array(scores)
    return float(each.max(1).sum() - each.sum(0).max())


def read_together(
    sound: CwDecoder, unit: float, spans: list[tuple[int, int]]
) -> tuple[float, str] | None:
    """spans（フレーム）の送信が同じコールサインなら、(失った点, コールサイン)。言い切れなければ None。"""
    copies = [_Copy(sound, unit, a, b) for a, b in spans]
    if _head_loss(copies) > HEAD_LOSS:
        return None
    best = _read(copies, LONGEST_CALL, _CALL_BEGINNING, _CALL)
    if not best or (len(best) > 1 and best[0][0] - best[1][0] < LEAD):
        return None
    alone = [_read([c], LONGEST_ALONE) for c in copies]
    loss = sum(a[0][0] for a in alone if a) - best[0][0]
    return (loss, best[0][1]) if loss <= LOSS else None


class _Tape:
    """解読器と同じ音声を長めに残す。解読器は使い終わった音声をすぐ捨てるため。"""

    def __init__(self) -> None:
        self._parts: deque[tuple[int, np.ndarray]] = deque()  # (始まりの標本番号, 音声)
        self._tones: list[tuple[int, float]] = []
        self._noises: list[tuple[float, float]] = []

    def add(self, decoder: CwDecoder, at: int, audio: np.ndarray) -> None:
        """audio は、標本番号 at から decoder に渡し終えたところ。"""
        self._parts.append((at, np.array(audio, float)))
        oldest = decoder._samples - KEEP_S * decoder.fs
        while self._parts[0][0] + len(self._parts[0][1]) < oldest:
            self._parts.popleft()
        frame = self._parts[0][0] * FRAME_RATE / decoder.fs
        self._tones = self._join(self._tones, decoder._tones, frame)
        self._noises = self._join(self._noises, decoder._noises, frame)

    @staticmethod
    def _join(old: list, new: list, oldest: float) -> list:
        """解読器が捨てた古い分に、今の分をつなぐ。oldest の直前の1つは残す。"""
        if not new:
            return []
        joined = [v for v in old if v[0] < new[0][0]] + new
        before = sum(v[0] <= oldest for v in joined)
        return joined[max(0, before - 1) :]

    def snapshot(self, decoder: CwDecoder) -> CwDecoder:
        """今の時点の音声を持った、確からしさの計算だけに使う写し。元の解読器には影響しない。"""
        sound = copy.copy(decoder)
        sound._audio_from = self._parts[0][0]
        sound._audio = np.concatenate([p for _, p in self._parts])
        sound._tones, sound._noises = self._tones, self._noises
        sound._snrs = []
        return sound


@dataclass(frozen=True)
class _Seen:
    """解読された1文字。時刻はフレーム。"""

    char: str
    begin: float
    end: float
    new_word: bool


class RepeatFinder:
    """解読と並べて動かす。add に音声と符号を渡し、見つかったコールサインを results で受け取る。

    計算は1つの別スレッドで行い、解読を待たせない。
    """

    def __init__(self) -> None:
        self._pool: ThreadPoolExecutor | None = None
        self._cancel = threading.Event()
        self._jobs: deque[tuple[int, Future]] = deque()
        self._anchor = 0  # 手がかりの語の通し番号
        self._answered = 0  # 答えを出した、最後の手がかり
        self._reset()

    def _reset(self) -> None:
        self._tape = _Tape()
        self._word: list[_Seen] = []  # 今の語
        self._after: list[_Seen] | None = None  # 手がかりの後の文字
        self._tried = 0  # after の何文字目までを試したか

    def add(
        self, decoder: CwDecoder, at: int, audio: np.ndarray, symbols: list[Symbol]
    ) -> None:
        """decoder に標本番号 at からの audio を渡して、symbols が確定した。"""
        self._tape.add(decoder, at, audio)
        if symbols and decoder._unit is not None:
            self._see(symbols, decoder._unit, lambda: self._tape.snapshot(decoder))

    def flush(self, decoder: CwDecoder) -> list[Symbol]:
        """decoder.flush() の代わりに呼ぶ。最後の分も見てから、次の音声に備える。"""
        unit = decoder._unit
        sound = None
        if unit is not None and self._tape._parts:
            sound = self._tape.snapshot(decoder)
            sound._t = int(decoder._samples / decoder.fs * FRAME_RATE)
        symbols = decoder.flush()
        if sound is not None:
            self._see([*symbols, Symbol("", 0.0, 0.0)], unit, lambda: sound)
        self._reset()
        return symbols

    def results(self, wait_s: float = 0.0) -> list[str]:
        """計算が終わったもの。1つの手がかりにつき1つだけ出す。"""
        if wait_s and self._jobs:
            wait([job for _, job in self._jobs], timeout=wait_s)
        out = []
        while self._jobs and self._jobs[0][1].done():
            anchor, job = self._jobs.popleft()
            try:
                call = job.result()
            except Exception:  # おまけの計算の失敗で、解読まで止めない
                log.exception("繰り返しからの候補を計算できませんでした")
                continue
            if call is not None and anchor > self._answered:
                self._answered = anchor
                out.append(call)
        return out

    def close(self) -> None:
        """終わっていない計算は捨てる。"""
        self._cancel.set()
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------ 繰り返しの場所

    def _see(
        self, symbols: list[Symbol], unit: float, sound: Callable[[], CwDecoder]
    ) -> None:
        for s in symbols:
            if not s.code:
                self._try(self._after, unit, sound)
                continue
            end = s.time_s * FRAME_RATE
            length = sum(3 if m == "-" else 1 for m in s.code) + len(s.code) - 1
            new_word = s.gap is None or s.gap >= max(4.0, 1.3 * s.usual_gap)
            seen = _Seen(LATIN.get(s.code, "?"), end - length * unit, end, new_word)
            self._word = [seen] if new_word else [*self._word, seen]
            if self._after is not None:
                self._after.append(seen)
                if seen.end - self._after[0].begin > REACH_S * FRAME_RATE:
                    self._after = None
            word = "".join(c.char for c in self._word)
            if word in ANCHORS:
                if self._after is not None:
                    self._try(self._after[: -len(word)], unit, sound)
                self._after, self._tried = [], 0
                self._anchor += 1
            elif new_word and self._after is not None:
                self._try(self._after[:-1], unit, sound)

    def _try(
        self, seen: list[_Seen] | None, unit: float, sound: Callable[[], CwDecoder]
    ) -> None:
        """seen の終わりを2回目の終わりとみて、長さが同じになる切れ目があれば計算に回す。"""
        if not seen or len(seen) < MIN_CHARS or len(seen) <= self._tried:
            return
        self._tried = len(seen)
        shortest, longest = (n * unit for n in CALL_UNITS)
        splits = []
        for i in range(2, len(seen) - 1):
            first = seen[i - 1].end - seen[0].begin
            second = seen[-1].end - seen[i].begin
            if not seen[i].new_word or min(first, second) < shortest:
                continue
            differ = abs(np.log(first / second))
            if max(first, second) <= longest and differ <= SAME_LENGTH:
                splits.append((differ, i))
        if not splits or len(self._jobs) >= MAX_WAITING:
            return
        heard = sound()
        oldest = int(np.ceil(heard._audio_from * FRAME_RATE / heard.fs))
        margin = MARGIN_UNITS * unit
        pairs = []
        for _, i in sorted(splits)[:SPLITS]:
            ends = ((seen[0], seen[i - 1]), (seen[i], seen[-1]))
            spans = [
                (int(max(0, a.begin - margin)), int(min(heard._t, b.end + margin)))
                for a, b in ends
            ]
            if spans[0][0] >= oldest:
                pairs.append(spans)
        if self._pool is None:
            self._pool = ThreadPoolExecutor(1, thread_name_prefix="cw-repeat")
        job = self._pool.submit(self._search, heard, unit, pairs)
        self._jobs.append((self._anchor, job))

    def _search(
        self, sound: CwDecoder, unit: float, pairs: list[list[tuple[int, int]]]
    ) -> str | None:
        found = []
        for spans in pairs:
            if self._cancel.is_set():
                return None
            answer = read_together(sound, unit, spans)
            if answer is not None:
                found.append(answer)
        return min(found)[1] if found else None
