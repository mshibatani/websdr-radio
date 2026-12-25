import pytest
from fakes import FakeClock

from internet_radio.sources.kiwi.directory import (
    DirectoryCache,
    DirectoryUnavailable,
    filter_receivers,
    parse_listing,
    parse_status,
)

LISTING = """// KiwiSDR.com receiver list for dyatlov map maker
var kiwisdr_com =
[
	{
		"id":"a1", "status":"active", "offline":"no",
		"name":"0-30 MHz SDR | Chiba, Japan", "sdr_hw":"KiwiSDR 2 v1.902 ⏳ Limits",
		"bands":"0-30000000", "users":"2", "users_max":"8",
		"loc":"Chiba, Japan", "antenna":"Dipole", "updated":"x",
		"url":"http://22299.proxy.kiwisdr.com"
	},
	{
		"id":"b2", "status":"active", "offline":"no",
		"name":"Sapporo SDR", "sdr_hw":"KiwiSDR 1",
		"bands":"1600000-30000000", "users":"4", "users_max":"5",
		"loc":"Sapporo,Hokkaido,JAPAN", "url":"http://sdrsapporo.example:8073"
	},
	{
		"id":"c3", "status":"active", "offline":"no",
		"name":"Full one", "bands":"0-30000000", "users":"4", "users_max":"4",
		"loc":"Tokyo, Japan", "url":"http://full.example:8074"
	},
	{
		"id":"d4", "status":"active", "offline":"yes",
		"name":"Offline", "bands":"0-30000000", "users":"0", "users_max":"4",
		"loc":"Osaka, Japan", "url":"http://off.example:8073"
	},
	{
		"id":"e5", "status":"active", "offline":"no",
		"name":"UK, with a comma, ] in name", "bands":"0-30000000", "users":"0", "users_max":"4",
		"loc":"Chichester UK", "url":"http://uk.example:8079"
	},
]
;"""


def test_parse_listing_handles_trailing_comma_and_urls():
    receivers = parse_listing(LISTING)
    assert [r.id for r in receivers] == ["a1", "b2", "c3", "d4", "e5"]
    chiba = receivers[0]
    assert (chiba.host, chiba.port) == ("22299.proxy.kiwisdr.com", 80)
    assert chiba.free_slots == 6
    assert chiba.has_time_limits
    assert (chiba.band_low_khz, chiba.band_high_khz) == (0, 30000)
    assert receivers[1].port == 8073
    assert receivers[1].band_low_khz == 1600
    assert receivers[3].offline
    assert receivers[4].name == "UK, with a comma, ] in name"


def test_filter_by_keyword_and_availability():
    receivers = parse_listing(LISTING)
    # R3: キーワードは大文字小文字を区別せず、名前と場所を探す。空きの多い順
    japan = filter_receivers(receivers, "japan")
    assert [r.id for r in japan] == ["a1", "b2", "c3"]  # オフラインは除く
    assert [r.id for r in filter_receivers(receivers, "japan", available=True)] == ["a1", "b2"]
    assert [r.id for r in filter_receivers(receivers, "chiba japan")] == ["a1"]
    assert filter_receivers(receivers)[0].id == "a1"


async def test_cache_fetches_at_most_once_per_hour():
    clock = FakeClock()
    calls = 0

    async def fetch():
        nonlocal calls
        calls += 1
        return LISTING

    cache = DirectoryCache(fetch, clock)
    await cache.get()
    clock.advance(minutes=59)
    listing = await cache.get()
    assert calls == 1  # R2
    assert not listing.stale
    clock.advance(minutes=2)
    await cache.get()
    assert calls == 2


async def test_cache_returns_stale_on_failure_and_backs_off():
    clock = FakeClock()
    calls = 0
    fail = False

    async def fetch():
        nonlocal calls
        calls += 1
        if fail:
            raise OSError("network down")
        return LISTING

    cache = DirectoryCache(fetch, clock)
    await cache.get()
    fail = True
    clock.advance(hours=2)
    listing = await cache.get()
    assert listing.stale  # E7
    assert len(listing.receivers) == 5
    clock.advance(minutes=1)
    await cache.get()
    assert calls == 2  # 失敗後5分は取りに行かない
    clock.advance(minutes=5)
    await cache.get()
    assert calls == 3


async def test_cache_raises_without_any_data():
    async def fetch():
        raise OSError("network down")

    cache = DirectoryCache(fetch, FakeClock())
    with pytest.raises(DirectoryUnavailable):
        await cache.get()
    with pytest.raises(DirectoryUnavailable):
        await cache.get()


def test_parse_status():
    s = parse_status(
        "status=active\noffline=no\nname=Sapporo\nbands=1600000-30000000\nusers=1\nusers_max=5\n"
    )
    assert (s.users, s.users_max, s.free_slots, s.full, s.offline) == (1, 5, 4, False, False)
    assert s.band_low_khz == 1600
    assert parse_status("users=4\nusers_max=4\n").full
    assert parse_status("offline=yes\nusers=0\nusers_max=4").offline
    with pytest.raises(ValueError):
        parse_status("<html>not a kiwi</html>")


def test_waterfall_slot_count_from_mode():
    from internet_radio.sources.kiwi.directory import parse_listing
    text = """var kiwisdr_com = [
 {"id":"a","name":"A","url":"http://a.example:8073","mode":"rx8.wf3"},
 {"id":"b","name":"B","url":"http://b.example:8073","mode":"rx4_wf4"},
 {"id":"c","name":"C","url":"http://c.example:8073"},
];"""
    assert [r.wf_chans for r in parse_listing(text)] == [3, 4, None]
