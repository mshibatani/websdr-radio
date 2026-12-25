"""公開受信機に迷惑をかけないための節度ルール（R13〜R17）。

時刻はすべて引数で受け取る純粋関数にして、テストで差し替えやすくしている。
"""

from __future__ import annotations

from datetime import datetime, timedelta

# R17: 無人（聴取者0・録音なし・API操作なし）がこれだけ続いたら切断する
IDLE_TIMEOUT = timedelta(minutes=2)
# R14: 接続中に受信機の /status を確認する間隔
STATUS_CHECK_INTERVAL = timedelta(minutes=1)
# R15: 利用者が指定できる上限の最大値
MAX_MINUTES = 60


def free_slots_before_join(users: int | None, users_max: int | None) -> int | None:
    """接続前の /status から「自分が入った後に空いている枠の数」を求める。"""
    if users is None or users_max is None:
        return None
    return users_max - users - 1


def free_slots_while_connected(users: int | None, users_max: int | None) -> int | None:
    """接続中の /status から空き枠の数を求める（users に自分が含まれている）。"""
    if users is None or users_max is None:
        return None
    return users_max - users


def limit_for_free_slots(free: int | None) -> timedelta:
    """R13: 空き枠の数から接続時間の上限を決める。わからないときは安全側の10分。"""
    if free is None or free <= 0:
        return timedelta(minutes=10)
    if free == 1:
        return timedelta(minutes=30)
    return timedelta(minutes=MAX_MINUTES)


def initial_deadline(
    now: datetime, free: int | None, requested_minutes: int | None = None
) -> datetime:
    """R13, R15: 接続時の終了予定時刻。利用者の指定は短くする方向にだけ効く。"""
    limit = limit_for_free_slots(free)
    if requested_minutes is not None:
        limit = min(limit, timedelta(minutes=max(1, requested_minutes)))
    return now + limit


def shrink_deadline(now: datetime, current: datetime, free: int | None) -> datetime:
    """R14: 混んできたら上限を縮める。空いてきても延長はしない。"""
    return min(current, now + limit_for_free_slots(free))


def is_idle(
    now: datetime, last_activity: datetime, listeners: int, recording: bool
) -> bool:
    """R17: 無人状態が IDLE_TIMEOUT 以上続いているか。"""
    if listeners > 0 or recording:
        return False
    return now - last_activity >= IDLE_TIMEOUT
