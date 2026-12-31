"""自分の無線機につなぐための設定。パスワードが入るので、git に入らない data フォルダに、本人だけが読める形で置く。"""

from __future__ import annotations

import getpass
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

FILE_NAME = "rig.json"


class RigConfigError(Exception):
    pass


@dataclass(frozen=True)
class RigConfig:
    host: str
    user: str = field(repr=False)
    password: str = field(repr=False)
    port: int = 50001

    def __post_init__(self) -> None:
        for label, value in (("ユーザー名", self.user), ("パスワード", self.password)):
            if not (isinstance(value, str) and 0 < len(value) <= 16 and value.isascii() and value.isprintable()):
                raise RigConfigError(f"{label}は、半角の英数字と記号で1〜16文字にしてください")
        if not isinstance(self.host, str) or not self.host:
            raise RigConfigError("無線機のアドレスがありません")
        if type(self.port) is not int or not 1 <= self.port <= 65533:
            raise RigConfigError("ポートの値が正しくありません")


def load(path: Path) -> RigConfig | None:
    """まだ設定していなければ None。"""
    try:
        raw = json.loads(path.read_text("utf-8"))
        return RigConfig(raw["host"], raw["user"], raw["password"], raw.get("port", 50001))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        # 中身（パスワード）が出ないように、種類だけを伝える
        raise RigConfigError(f"無線機の設定（{path}）を読めません: {type(e).__name__}") from None


def save(path: Path, config: RigConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new = path.with_suffix(".tmp")
    new.unlink(missing_ok=True)
    with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
        json.dump(asdict(config), f, ensure_ascii=False, indent=1)
    new.replace(path)


def setup(path: Path) -> None:
    """ターミナルで尋ねて保存する。"""
    host = input("IC-705 の IP アドレス: ").strip()
    user = input("ネットワークユーザー名: ").strip()
    password = getpass.getpass("パスワード（表示されません）: ")
    try:
        save(path, RigConfig(host, user, password))
    except RigConfigError as e:
        raise SystemExit(f"保存しませんでした。{e}") from None
    print(f"保存しました: {path}")
