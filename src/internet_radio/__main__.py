"""`uv run python -m internet_radio` で起動する。"""

import logging
from logging.handlers import RotatingFileHandler

import uvicorn

from .api import create_app
from .config import Settings


def main() -> None:
    settings = Settings.from_env()
    # 切断の原因を後から調べられるように、画面に出すログをファイルにも残す（data/internet-radio.log、1MB×3世代）
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.data_dir / "internet-radio.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(), file_handler],
    )
    # R27: 認証がないため既定は 127.0.0.1 だけで待ち受ける
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
