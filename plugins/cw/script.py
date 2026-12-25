"""符号を文字にする。欧文か和文かを見分け、濁点・半濁点をまとめる。"""

from __future__ import annotations

import math
import unicodedata

from .tables import FLOOR, HORE, LATIN, LATIN_FREQ, RATA, UNKNOWN, WABUN, WABUN_FREQ
from .words import MIN_UNITS, WABUN_BREAK, is_break

DECAY = 0.93  # 古い文字ほど軽くみる
LIMIT = 12.0
SWITCH = 5.0  # これだけ差がついたら切り替える
OTHER_SCRIPT = 0.05  # 今と違う種類の文字の出やすさ（%）
REREAD = 24  # 切り替えたときに、読み直して付け足す文字数の上限

_MARKS = {"゛": "\u3099", "゜": "\u309a"}
_MARK_CODES = frozenset(code for code, ch in WABUN.items() if ch in _MARKS)


def _compose(base: str, mark: str) -> str | None:
    """カ＋゛ → ガ。合わせられない文字なら None。"""
    joined = unicodedata.normalize("NFC", base + _MARKS[mark])
    return joined if len(joined) == 1 else None


class _Kana:
    """濁点が続くかもしれないので、付けられる文字だけ次の符号まで待つ（確定後は書き換えないため）。"""

    def __init__(self) -> None:
        self.held = ""

    def add(self, ch: str) -> str:
        if ch in _MARKS and self.held:
            joined = _compose(self.held, ch)
            self.held, held = "", self.held
            return joined or held + ch
        out, self.held = self.held, ""
        if len(ch) == 1 and any(_compose(ch, m) for m in _MARKS):
            self.held = ch
            return out
        return out + ch

    def flush(self) -> str:
        out, self.held = self.held, ""
        return out


def _read(code: str, script: str, kana: _Kana) -> str:
    if not code:
        return kana.flush() + " "
    if script == "latin":
        return LATIN.get(code, UNKNOWN)
    return kana.add(WABUN.get(code, UNKNOWN))


def code_weights(script: str, auto: bool) -> dict[str, float]:
    """解読器に渡す、符号ごとの出やすさ。自動判別では、もう一方の符号も切り替えに気づけるように少しだけ残す。"""
    main, other = (
        (LATIN_FREQ, WABUN_FREQ) if script == "latin" else (WABUN_FREQ, LATIN_FREQ)
    )
    if not auto:
        return dict(main)
    return {**dict.fromkeys([*other, HORE, RATA], OTHER_SCRIPT), **main}


class Transcriber:
    """符号を順に受け取り、確定した文字を返す。空の符号は語の区切り。"""

    def __init__(self, choice: str = "auto") -> None:
        self.script = "latin"
        self._auto = True
        self._kana = _Kana()
        self._score = 0.0  # 正なら和文らしい
        self._recent: list[str] = []  # 今の種類に切り替わってからの符号
        self._word = ""  # 今の語のここまでの文字（欧文のとき、語の区切りを決めるため）
        self.choose(choice)

    def choose(self, choice: str) -> None:
        self._auto = choice == "auto"
        if not self._auto:
            self.script = choice
        self._score = 0.0
        self._recent = []

    @property
    def weights(self) -> dict[str, float]:
        return code_weights(self.script, self._auto)

    def add(self, code: str, gap: float | None = None, usual_gap: float = 3.0) -> str:
        """gap は直前の文字との間、usual_gap はふだんの文字の間（どちらも短点の何倍か）。"""
        if not code:
            self._word = ""
            return self._add("")
        out = ""
        if gap is not None and self._word and self._is_break(code, gap, usual_gap):
            self._word = ""
            out = self._add("")
        text = LATIN.get(code, UNKNOWN)
        self._word = text if len(text) > 1 else self._word + text
        return out + self._add(code)

    def _is_break(self, code: str, gap: float, usual_gap: float) -> bool:
        if self.script == "latin":
            return is_break(self._word, LATIN.get(code, UNKNOWN), gap, usual_gap)
        # 濁点・半濁点は前の文字の一部
        return code not in _MARK_CODES and gap >= max(
            MIN_UNITS, WABUN_BREAK * usual_gap
        )

    def _add(self, code: str) -> str:
        if self._auto and code == HORE:
            return self._switch("wabun", 6.0) + "〔和文〕"
        if self._auto and code == RATA and self.script == "wabun":
            return self._switch("latin", -6.0) + "〔欧文〕"
        out = _read(code, self.script, self._kana)
        if not self._auto:
            return out
        self._recent = [*self._recent, code][-REREAD:]
        if code:
            gain = math.log(WABUN_FREQ.get(code, FLOOR) / LATIN_FREQ.get(code, FLOOR))
            self._score = max(
                -LIMIT, min(LIMIT, self._score * DECAY + max(-3.0, min(3.0, gain)))
            )
        other = "wabun" if self.script == "latin" else "latin"
        if (self._score > SWITCH) if other == "wabun" else (self._score < -SWITCH):
            # 出した文字は書き換えず、読み違えていた分を読み直して付け足す
            # 欧文のつもりで濁点の前に入れた空白は、読み直すときに除く
            following = [*self._recent[1:], None]
            recent = [
                c
                for c, after in zip(self._recent, following, strict=True)
                if c or after not in _MARK_CODES
            ]
            name = "和文" if other == "wabun" else "欧文"
            out += self._switch(other, self._score)
            # 最後の文字に濁点が続くかもしれないので、保留は残しておく
            again = "".join(_read(c, other, self._kana) for c in recent).lstrip()
            out += f"\n〔{name}〕{again}"
        return out

    def _switch(self, script: str, score: float) -> str:
        out = self._kana.flush()
        self.script, self._score, self._recent = script, score, []
        return out

    def flush(self) -> str:
        return self._kana.flush()
