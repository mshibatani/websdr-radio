"""`python -m rig_link <ログソフトのMacのIPアドレス>` で、今の周波数とモードを出す（読むだけ）。"""

import argparse
import asyncio

from .commander import DEFAULT_PORT, Commander, RigError


async def _show(host: str, port: int) -> None:
    rig = Commander(host, port)
    try:
        state = await rig.read()
        print(f"{state.freq_khz:.3f} kHz {state.mode}")
    finally:
        await rig.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="今の周波数とモードを出す（読むだけ）")
    parser.add_argument("host")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    try:
        asyncio.run(_show(args.host, args.port))
    except RigError as e:
        raise SystemExit(str(e)) from None
