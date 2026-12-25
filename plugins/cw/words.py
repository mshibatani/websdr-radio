"""語の区切りを決める手がかり。交信でよく使う略語と、コールサインの形（docs/specs/plugins-cw.md「語の区切り」）。

手打ちでは、語の間と文字の間の長さが重なっていて、長さだけでは区切れない。そこで、直前までの語によって基準を変える。
変えるのは空白を入れるかどうかだけで、文字は決して変えない。
"""

from __future__ import annotations

import re

WORDS = frozenset(
    """
    CQ DE K KN BK R RR TNX TKS TU FER UR URS RST RPT REPT REPORT 599 5NN 589 579 569 559 NAME OP IS QTH HR HERE
    HW HW? CPY COPY? COPY WX TEMP RIG TX RX TRX PWR ANT W WATT WATTS KW DIPOLE DP YAGI VERTICAL GP LOOP ES FB OM DR
    SAN GM GA GE GN GD GUD AGN AGE PSE QSL QSL? QSO QRZ QRZ? QRM QRN QSB QRP QRO QRT QRS QRQ QRV QSY QRX QRL QRL? QRU
    VIA BURO BUREAU DIRECT LOTW EQSL CARD 73 88 CUAGN CU CUL SN HPE MNI INFO DX TEST SRI OK ALL CALL MY NW NOW NR ABT
    FM FROM FRM IN ON AT TO FOR AND THE SOLID FINE CLOUDY RAIN SUNNY SNOW CLEAR WARM COLD COOL HOT WINDY C YRS HAM
    WKD WRK WID WITH VY NICE MEET FIRST 1ST LONG SHORT BEAM EL ELE MH HIGH UP M MTR MTRS MHZ KHZ BAND HI SKED STN CITY
    PREF NEAR LAST TIME DAY YEAR GOOD LUCK BEST WISHES FAMILY YOU YOUR ARE AM I THIS THAT HAVE HV BEEN VERY MUCH MANY
    SAME BUT NOT NO YES SO IF U B4 BCNU GL CONGRATS HNY MERRY XMAS HOME MADE KEY PADDLE BUG STRAIGHT ELBUG WPM
    /P /M /QRP /1 /2 /3 /4 /5 /6 /7 /8 /9 /0
    """.split()
)
_BEGINNINGS = frozenset(w[:i] for w in WORDS for i in range(1, len(w)))
_PREFIX = r"(?:[A-Z]{1,2}|\d[A-Z]|[A-Z]\d)\d"
_CALL = re.compile(_PREFIX + r"[A-Z]{3,4}")
_CALL_BEGINNING = re.compile(_PREFIX + r"[A-Z]?")

# 語の区切りとみなす間隔（その人のふだんの文字の間の何倍か）
USUAL = 1.45
COMPLETE = 1.15  # 知っている語が完成していて、それより長い語の途中ではない
MAYBE_COMPLETE = 1.4  # 完成しているが、もっと長い語の途中かもしれない
AFTER_CALL = 1.35
UNFINISHED = 1.9  # 知っている語やコールサインの途中
BEFORE_MARK = 3.0  # ? , . / は前の語につける
AFTER_MARK = 1.1
SURE = BEFORE_MARK  # これだけ空いたら、次の文字を待たずに区切る
WABUN_BREAK = 1.7  # 和文では語のリストを使わず、間隔だけで決める
MIN_UNITS = 4.3  # 短点の何倍より短ければ区切らないか


def break_at(word: str) -> float:
    """word まで読んだところで、次の文字との間がこの倍率以上なら語の区切りとする。"""
    if word in WORDS:
        return MAYBE_COMPLETE if word in _BEGINNINGS else COMPLETE
    if _CALL.fullmatch(word):
        return AFTER_CALL
    if word in _BEGINNINGS or _CALL_BEGINNING.fullmatch(word):
        return UNFINISHED
    return USUAL


def is_break(word: str, following: str, gap: float, usual_gap: float) -> bool:
    """word と following の間に空白を入れるか。gap と usual_gap（ふだんの文字の間）は短点の何倍か。"""
    if not word:
        return False
    if any(
        len(ch) > 1 or ch in "=+"
        for ch in (word, following)
        if ch.startswith(("<", "=", "+"))
    ):
        return True  # <KN> や = などの略符号は、1つで1語
    ratio = break_at(word)
    if following in "?,." or following == "/":
        ratio = BEFORE_MARK
    elif word.endswith(("?", ",")):
        ratio = AFTER_MARK
    return gap >= ratio * usual_gap and gap >= MIN_UNITS * min(1.0, ratio / USUAL)
