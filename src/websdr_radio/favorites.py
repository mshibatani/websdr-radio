"""接続できた受信機（⭐）の記録。JSON ファイルに保存し、サーバーを再起動しても残す。"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)


def receiver_key(host: str, port: int) -> str:
    return f"{host.strip().lower()}:{port}"


@dataclass
class Favorite:
    host: str
    port: int
    name: str = ""
    location: str = ""
    first_connected_at: str | None = None  # 初めて接続できた日時（手動で付けただけなら None）
    last_connected_at: str | None = None
    connect_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class FavoriteStore:
    def __init__(self, path: Path, clock: Callable[[], datetime] | None = None) -> None:
        self._path = path
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._items: dict[str, Favorite] = self._load()

    def _load(self) -> dict[str, Favorite]:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            log.warning("⭐の記録を読めませんでした（%s）: %s", self._path, e)
            return {}
        items = {}
        for entry in data.get("favorites", []):
            try:
                fav = Favorite(**entry)
            except TypeError:
                continue
            items[receiver_key(fav.host, fav.port)] = fav
        return items

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        body = {"favorites": [f.to_dict() for f in self.list()]}
        tmp.write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)  # 書きかけのファイルが残らないように

    def list(self) -> list[Favorite]:
        """新しく接続した順。"""
        return sorted(
            self._items.values(),
            key=lambda f: f.last_connected_at or f.first_connected_at or "",
            reverse=True,
        )

    def get(self, host: str, port: int) -> Favorite | None:
        return self._items.get(receiver_key(host, port))

    def record_connected(self, host: str, port: int, name: str = "", location: str = "") -> Favorite:
        """接続できたら⭐を付ける（すでにあれば回数と日時を更新する）。"""
        now = self._clock().isoformat()
        fav = self._items.get(receiver_key(host, port)) or Favorite(host.strip(), port)
        fav.name = name or fav.name
        fav.location = location or fav.location
        fav.first_connected_at = fav.first_connected_at or now
        fav.last_connected_at = now
        fav.connect_count += 1
        self._items[receiver_key(host, port)] = fav
        self._save()
        return fav

    def add(self, host: str, port: int, name: str = "", location: str = "") -> Favorite:
        """手動で⭐を付ける。"""
        fav = self._items.get(receiver_key(host, port)) or Favorite(host.strip(), port)
        fav.name = name or fav.name
        fav.location = location or fav.location
        self._items[receiver_key(host, port)] = fav
        self._save()
        return fav

    def remove(self, host: str, port: int) -> bool:
        if self._items.pop(receiver_key(host, port), None) is None:
            return False
        self._save()
        return True
