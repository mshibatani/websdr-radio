"""KiwiSDR の公開受信機一覧と、個々の受信機の /status。

一覧の取得元は rx.linkfanel.net/kiwisdr_com.js（kiwisdr.com から定期生成される
マップ作成ツール向けのミラー）。kiwisdr.com/public には自動取得を防ぐゲートがあるため使わない。
"""

from __future__ import annotations

import asyncio
import json
import re
import urllib.parse
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Awaitable, Callable

import httpx

from ...config import USER_AGENT

LISTING_TTL = timedelta(hours=1)  # R2
RETRY_AFTER_FAILURE = timedelta(minutes=5)
STATUS_TIMEOUT = 10.0


def _int(value: object) -> int | None:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def parse_bands(value: str | None) -> tuple[float, float] | None:
    """'0-30000000'（Hz）を (下限kHz, 上限kHz) にする。"""
    if not value:
        return None
    m = re.match(r"\s*(\d+)\s*-\s*(\d+)", value)
    if not m:
        return None
    return int(m.group(1)) / 1000, int(m.group(2)) / 1000


def split_url(url: str) -> tuple[str, int] | None:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "") or not parsed.hostname:
        return None
    return parsed.hostname, parsed.port or 80


@dataclass(frozen=True)
class ReceiverInfo:
    id: str
    name: str
    location: str
    antenna: str
    host: str
    port: int
    users: int | None
    users_max: int | None
    offline: bool
    has_time_limits: bool
    band_low_khz: float | None
    band_high_khz: float | None
    updated: str
    wf_chans: int | None = None  # ウォーターフォールを出せる枠の数（一覧の mode「rx8.wf3」の 3）

    @property
    def free_slots(self) -> int | None:
        if self.users is None or self.users_max is None:
            return None
        return max(0, self.users_max - self.users)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["free_slots"] = self.free_slots
        return d


def _wf_chans(mode) -> int | None:
    m = re.search(r"wf(\d+)", str(mode or ""))
    return int(m.group(1)) if m else None


def parse_listing(text: str) -> list[ReceiverInfo]:
    """kiwisdr_com.js（`var kiwisdr_com = [...];`、末尾カンマあり）を解析する。"""
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start:
        raise ValueError("受信機一覧の形式が想定と違います")
    # 配列の最後の要素の後ろのカンマだけを取り除く（文字列の中身は触らない）
    body = re.sub(r",\s*\]$", "]", text[start : end + 1])
    receivers = []
    for entry in json.loads(body):
        if not isinstance(entry, dict):
            continue
        addr = split_url(str(entry.get("url", "")))
        if addr is None:
            continue
        bands = parse_bands(entry.get("bands"))
        receivers.append(
            ReceiverInfo(
                id=str(entry.get("id", "")),
                name=str(entry.get("name", "")),
                location=str(entry.get("loc", "")),
                antenna=str(entry.get("antenna", "")),
                host=addr[0],
                port=addr[1],
                users=_int(entry.get("users")),
                users_max=_int(entry.get("users_max")),
                offline=str(entry.get("offline", "no")).lower() == "yes"
                or str(entry.get("status", "active")).lower() != "active",
                has_time_limits="Limits" in str(entry.get("sdr_hw", "")),
                band_low_khz=bands[0] if bands else None,
                band_high_khz=bands[1] if bands else None,
                updated=str(entry.get("updated", "")),
                wf_chans=_wf_chans(entry.get("mode")),
            )
        )
    return receivers


def filter_receivers(
    receivers: list[ReceiverInfo], q: str | None = None, available: bool = False
) -> list[ReceiverInfo]:
    """R3: キーワード（名前・場所、大文字小文字無視）と空きありで絞り込み、空きの多い順に並べる。"""
    result = [r for r in receivers if not r.offline]
    if q:
        words = q.lower().split()
        result = [
            r for r in result if all(w in f"{r.name} {r.location}".lower() for w in words)
        ]
    if available:
        result = [r for r in result if (r.free_slots or 0) > 0]
    return sorted(result, key=lambda r: (-(r.free_slots or 0), r.name))


class DirectoryUnavailable(Exception):
    pass


@dataclass(frozen=True)
class Listing:
    receivers: list[ReceiverInfo]
    fetched_at: datetime
    stale: bool  # 取得に失敗し、古いキャッシュを返しているか（E7）


Fetcher = Callable[[], Awaitable[str]]


class DirectoryCache:
    """一覧のキャッシュ。取得は1時間に1回まで（R2）、失敗後は5分空ける。"""

    def __init__(
        self,
        fetch: Fetcher,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        ttl: timedelta = LISTING_TTL,
    ) -> None:
        self._fetch = fetch
        self._clock = clock
        self._ttl = ttl
        self._listing: Listing | None = None
        self._last_failure: datetime | None = None
        self._lock = asyncio.Lock()

    async def get(self) -> Listing:
        async with self._lock:
            now = self._clock()
            cached = self._listing
            if cached is not None and now - cached.fetched_at < self._ttl:
                return cached
            recently_failed = (
                self._last_failure is not None
                and now - self._last_failure < RETRY_AFTER_FAILURE
            )
            if not recently_failed:
                try:
                    receivers = parse_listing(await self._fetch())
                except Exception as e:  # noqa: BLE001 — 取得・解析の失敗はまとめて扱う
                    self._last_failure = now
                    if cached is None:
                        raise DirectoryUnavailable(f"受信機一覧を取得できませんでした: {e}") from e
                else:
                    self._last_failure = None
                    self._listing = Listing(receivers, now, stale=False)
                    return self._listing
            if cached is None:
                raise DirectoryUnavailable("受信機一覧を取得できませんでした（少し待ってから再試行してください）")
            return Listing(cached.receivers, cached.fetched_at, stale=True)


def http_fetcher(client: httpx.AsyncClient, url: str) -> Fetcher:
    async def fetch() -> str:
        resp = await client.get(url, headers={"User-Agent": USER_AGENT}, timeout=30.0)
        resp.raise_for_status()
        return resp.text

    return fetch


@dataclass(frozen=True)
class ReceiverStatus:
    users: int | None
    users_max: int | None
    offline: bool
    name: str
    band_low_khz: float | None
    band_high_khz: float | None

    @property
    def free_slots(self) -> int | None:
        if self.users is None or self.users_max is None:
            return None
        return max(0, self.users_max - self.users)

    @property
    def full(self) -> bool:
        return self.free_slots == 0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["free_slots"] = self.free_slots
        return d


def parse_status(text: str) -> ReceiverStatus:
    """/status の key=value 行を解析する。"""
    values: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    if "users" not in values and "users_max" not in values:
        raise ValueError("/status の形式が想定と違います")
    bands = parse_bands(values.get("bands"))
    return ReceiverStatus(
        users=_int(values.get("users")),
        users_max=_int(values.get("users_max")),
        offline=values.get("offline", "no").lower() == "yes"
        or values.get("status", "active").lower() not in ("active", ""),
        name=values.get("name", ""),
        band_low_khz=bands[0] if bands else None,
        band_high_khz=bands[1] if bands else None,
    )


StatusFetcher = Callable[[str, int], Awaitable[ReceiverStatus]]


def http_status_fetcher(client: httpx.AsyncClient) -> StatusFetcher:
    async def fetch(host: str, port: int) -> ReceiverStatus:
        resp = await client.get(
            f"http://{host}:{port}/status",
            headers={"User-Agent": USER_AGENT},
            timeout=STATUS_TIMEOUT,
        )
        resp.raise_for_status()
        return parse_status(resp.text)

    return fetch
