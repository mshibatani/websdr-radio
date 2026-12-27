"""文字ごとの音程から、どの局が打っているかを見分ける（docs/specs/plugins-cw.md「局の見分け」）。"""

from __future__ import annotations

from dataclasses import dataclass

MAX_STATIONS = 6  # 覚えておく局の数。画面の色の数と同じ
SAME_HZ = 8.0  # 同じ局とみなす音程の差
SHORT_HZ_S = 0.4  # 短い文字ほど音程を正確に測れないので、音の長さ（秒）でこれを割った分だけ広げる
CLEAR_MARK_S = 0.2  # 音程をあてにしてよい、1文字の中の音の長さの合計（秒）
CLEAR_SURE = 0.6  # 同じく、文字を正しく読めた見込み
FOLLOW = 0.3  # 局の音程のゆっくりしたずれに付いていく速さ


@dataclass
class _Station:
    tone_hz: float
    heard: int  # 最後に聞いた順番


class Stations:
    """局に1からの番号を付ける。同じ音程に戻れば、同じ番号に戻る。"""

    def __init__(self) -> None:
        self.current = 1
        self._known: dict[int, _Station] = {}
        self._count = 0

    def tone_of(self, number: int) -> float | None:
        station = self._known.get(number)
        return None if station is None else station.tone_hz

    def add(self, tone_hz: float, mark_s: float, sure: float) -> int:
        """1文字の音程、音の長さの合計、正しく読めた見込みを渡すと、局の番号を返す。"""
        self._count += 1
        # 短い文字や怪しい文字だけでは、新しい局とは決めず、局の音程も動かさない
        clear = mark_s >= CLEAR_MARK_S and sure >= CLEAR_SURE
        near = SAME_HZ + SHORT_HZ_S / max(mark_s, 0.02)
        away = {n: abs(s.tone_hz - tone_hz) for n, s in self._known.items()}
        if away.get(self.current, near + 1) > near:
            closest = min(away, key=away.__getitem__, default=None)
            if closest is not None and away[closest] <= near:
                self.current = closest
            elif clear or not self._known:
                self.current = self._free()
                self._known[self.current] = _Station(tone_hz, self._count)
            else:
                return self.current
        station = self._known[self.current]
        station.heard = self._count
        if clear:
            station.tone_hz += FOLLOW * (tone_hz - station.tone_hz)
        return self.current

    def _free(self) -> int:
        for number in range(1, MAX_STATIONS + 1):
            if number not in self._known:
                return number
        return min(self._known, key=lambda n: self._known[n].heard)
