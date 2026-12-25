from datetime import datetime, timedelta, timezone

from internet_radio.favorites import FavoriteStore


def test_record_counts_and_persists(tmp_path):
    t = [datetime(2026, 12, 24, tzinfo=timezone.utc)]
    path = tmp_path / "d" / "favorites.json"
    store = FavoriteStore(path, clock=lambda: t[0])
    store.record_connected("A.example ", 8073, "A", "Tokyo")
    t[0] += timedelta(hours=1)
    store.record_connected("a.example", 8073)  # 大文字小文字・空白の違いは同じ受信機
    t[0] += timedelta(hours=1)
    store.record_connected("b.example", 8074, "B")
    again = FavoriteStore(path)
    a = again.get("a.example", 8073)
    assert (a.name, a.location, a.connect_count) == ("A", "Tokyo", 2)
    assert a.first_connected_at < a.last_connected_at
    assert [f.host for f in again.list()] == ["b.example", "A.example"]  # 新しい順


def test_broken_file_starts_empty(tmp_path):
    path = tmp_path / "favorites.json"
    path.write_text("{broken")
    assert FavoriteStore(path).list() == []
