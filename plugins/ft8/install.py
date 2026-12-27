"""FT8 の解読部品（ft8_lib の decode_ft8）を取得して、この Mac / Linux 用にコンパイルする。最初に1回だけ実行する。

    uv run python plugins/ft8/install.py

git、make、C コンパイラが要る（Mac は `xcode-select --install`）。中身を確かめた版に固定して取得する。
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

URL = "https://github.com/kgoba/ft8_lib.git"
COMMIT = "9fec6ca39886edbf96f4f5e71edc76da5074e871"  # 2025-08-23
# stdio.h の読み込みを補う（新しいコンパイラでは、ないとエラーになる）
CFLAGS = "-O3 -DHAVE_STPCPY -I. -include stdio.h"
TARGET = Path(__file__).resolve().parent / "bin"


def main() -> None:
    for tool in ("git", "make", "cc"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} が見つかりません。入れてからもう一度実行してください")
    with tempfile.TemporaryDirectory(prefix="ft8_lib-") as folder:

        def run(*command: str) -> None:
            done = subprocess.run(command, cwd=folder, capture_output=True, text=True)
            if done.returncode:
                raise SystemExit(f"失敗しました: {' '.join(command)}\n{done.stderr[-2000:]}")

        print("ft8_lib を取得しています…")
        run("git", "init", "-q")
        run("git", "fetch", "-q", "--depth", "1", URL, COMMIT)
        run("git", "checkout", "-q", "FETCH_HEAD")
        print("コンパイルしています…")
        run("make", "decode_ft8", f"CFLAGS={CFLAGS}")
        TARGET.mkdir(exist_ok=True)
        shutil.copy2(Path(folder) / "LICENSE", TARGET / "LICENSE")
        # 使用中のファイルを書き換えないよう、置いてから名前を変える
        shutil.copy2(Path(folder) / "decode_ft8", TARGET / "decode_ft8.new")
        (TARGET / "decode_ft8.new").replace(TARGET / "decode_ft8")
    print(f"できました: {TARGET / 'decode_ft8'}")


if __name__ == "__main__":
    main()
