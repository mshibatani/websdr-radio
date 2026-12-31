"""`uv run python -m websdr_radio` で起動する。"""

import argparse
import logging
from logging.handlers import RotatingFileHandler

import uvicorn

from .api import create_app
from .config import Settings
from .sources.rig import config as rig_config


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m websdr_radio")
    parser.add_argument("--setup-rig", action="store_true", help="自分の無線機（IC-705）の IP アドレスとパスワードを設定する。Icom Server（ネットワーク接続）のみ対応")
    args = parser.parse_args()
    settings = Settings.from_env()
    if args.setup_rig:
        rig_config.setup(settings.data_dir / rig_config.FILE_NAME)
        return
    # 切断の原因を後から調べられるように、画面に出すログをファイルにも残す（data/websdr-radio.log、1MB×3世代）
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        settings.data_dir / "websdr-radio.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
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
