"""環境変数から読む設定。"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DIRECTORY_URL = "http://rx.linkfanel.net/kiwisdr_com.js"
USER_AGENT = "internet-radio/0.1 (KiwiSDR listener)"

_IDENT_ALLOWED = re.compile(r"[^A-Za-z0-9/_.\-]")


def sanitize_ident(value: str) -> str:
    """KiwiSDR の ident_user に送れる文字だけを残す（空白などは除く）。"""
    return _IDENT_ALLOWED.sub("", value.strip())[:32]


@dataclass(frozen=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = 8000
    # 受信機の管理者に表示される名前。既定は空（匿名）。コールサインなどを設定できる（R10）
    ident_user: str = ""
    recordings_dir: Path = Path("recordings")
    # ⭐（接続できた受信機）などの記録を置く場所
    data_dir: Path = Path("data")
    # 解析プラグインを置く場所（中のPythonをそのまま実行するので、信頼できるものだけを置く）
    plugins_dir: Path = Path("plugins")
    directory_url: str = DEFAULT_DIRECTORY_URL

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            host=env.get("IR_HOST", cls.host),
            port=int(env.get("IR_PORT", cls.port)),
            ident_user=sanitize_ident(env.get("IR_IDENT_USER", "")),
            recordings_dir=Path(env.get("IR_RECORDINGS_DIR", str(cls.recordings_dir))),
            data_dir=Path(env.get("IR_DATA_DIR", str(cls.data_dir))),
            plugins_dir=Path(env.get("IR_PLUGINS_DIR", str(cls.plugins_dir))),
            directory_url=env.get("IR_DIRECTORY_URL", cls.directory_url),
        )
