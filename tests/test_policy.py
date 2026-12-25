from datetime import datetime, timedelta, timezone

import pytest

from internet_radio import policy

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    "free, minutes",
    [(None, 10), (-1, 10), (0, 10), (1, 30), (2, 60), (7, 60)],
)
def test_limit_for_free_slots(free, minutes):
    # R13: 残り0枠→10分、1枠→30分、2枠以上→60分、不明→10分
    assert policy.limit_for_free_slots(free) == timedelta(minutes=minutes)


def test_free_slots_before_and_while_connected():
    assert policy.free_slots_before_join(1, 4) == 2  # 自分が入ると 2/4 → 残り2
    assert policy.free_slots_while_connected(2, 4) == 2  # 自分を含めて 2/4
    assert policy.free_slots_before_join(None, 4) is None
    assert policy.free_slots_while_connected(2, None) is None


def test_initial_deadline_uses_shorter_requested_minutes():
    # R15: 短くはできる
    assert policy.initial_deadline(NOW, 5, 15) == NOW + timedelta(minutes=15)


def test_initial_deadline_cannot_be_extended_by_request():
    # R15: 長くはできない
    assert policy.initial_deadline(NOW, 0, 60) == NOW + timedelta(minutes=10)
    assert policy.initial_deadline(NOW, 1, 999) == NOW + timedelta(minutes=30)


def test_shrink_deadline_shortens_when_crowded():
    current = NOW + timedelta(minutes=50)
    # R14: 満室になったら「今から10分」と現在の上限の早い方
    assert policy.shrink_deadline(NOW, current, 0) == NOW + timedelta(minutes=10)
    assert policy.shrink_deadline(NOW, current, 1) == NOW + timedelta(minutes=30)


def test_shrink_deadline_never_extends():
    current = NOW + timedelta(minutes=5)
    assert policy.shrink_deadline(NOW, current, 5) == current
    assert policy.shrink_deadline(NOW, current, 0) == current


def test_is_idle():
    last = NOW - timedelta(minutes=2)
    assert policy.is_idle(NOW, last, listeners=0, recording=False)
    assert not policy.is_idle(NOW, last + timedelta(seconds=1), listeners=0, recording=False)
    assert not policy.is_idle(NOW, last, listeners=1, recording=False)
    assert not policy.is_idle(NOW, last, listeners=0, recording=True)
