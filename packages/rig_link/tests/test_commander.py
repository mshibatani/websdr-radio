"""周波数・モードのやり取り。偽の RUMlogNG を使い、実機にはつながない。"""

import ast
import asyncio
import re
from pathlib import Path

import pytest

import rig_link
from rig_link import Commander, RigError, RigNotFollowing, RigState, RigUnreachable, commander


class FakeRumlog:
    def __init__(self):
        self.freq, self.mode, self.got, self.connections = "7001.500", "CW", [], 0
        self.stuck = self.silent = False
        self.split = False  # 返事を細切れに送る

    async def __call__(self, reader, writer):
        self.connections += 1
        try:
            while True:
                name = await self._field(reader)
                params = await self._field(reader)
                self.got.append((name, params))
                if name == "CmdSetFreq" and not self.stuck:
                    self.freq = f"{float(re.fullmatch(r'<xcvrfreq:10>(.{10})', params)[1]):.3f}"
                elif name == "CmdSetMode" and not self.stuck:
                    self.mode = re.fullmatch(r"<1:\d+>(.+)", params)[1]
                answer = {"CmdGetFreq": ("CmdFreq", self.freq), "CmdSendMode": ("CmdMode", self.mode)}.get(name)
                if answer and not self.silent:
                    data = f"<{answer[0]}:{len(answer[1])}>{answer[1]}".encode()
                    for part in [data[i : i + 1] for i in range(len(data))] if self.split else [data]:
                        writer.write(part)
                        await writer.drain()
                        await asyncio.sleep(0)
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    @staticmethod
    async def _field(reader):
        size = int((await reader.readuntil(b">")).decode().rstrip(">").split(":")[1])
        return (await reader.readexactly(size)).decode()


@pytest.fixture
async def env(monkeypatch):
    monkeypatch.setattr(commander, "FOLLOW_S", 0.05)
    monkeypatch.setattr(commander, "FOLLOW_POLL_S", 0.005)
    fake = FakeRumlog()
    server = await asyncio.start_server(fake, "127.0.0.1", 0)
    rig = Commander("127.0.0.1", server.sockets[0].getsockname()[1], timeout=0.2)
    yield fake, rig, server
    await rig.close()
    server.close()


def test_format_on_the_wire():
    """実機で返事のあった書式と、WSJT-X が送る書式。"""
    assert commander.encode("CmdGetFreq") == b"<command:10>CmdGetFreq<parameters:0>"
    assert commander.encode("CmdSetMode", "<1:2>CW") == b"<command:10>CmdSetMode<parameters:7><1:2>CW"


@pytest.mark.parametrize("split", [False, True])
async def test_read_over_one_connection(env, split):
    fake, rig, _ = env
    fake.split = split
    assert await rig.read() == RigState(7001.5, "CW")
    fake.freq, fake.mode = "14074.000", "DATA-U"
    assert await rig.read() == RigState(14074.0, "DATA-U")
    assert fake.connections == 1


async def test_set_is_confirmed(env):
    fake, rig, _ = env
    assert await rig.set_frequency(7025.12) == RigState(7025.12, "CW")
    assert ("CmdSetFreq", "<xcvrfreq:10>  7025.120") in fake.got
    assert await rig.set_mode("usb") == RigState(7025.12, "USB")
    fake.stuck = True
    with pytest.raises(RigNotFollowing, match="7025.120 kHz USB"):
        await rig.set_frequency(7030)


async def test_calls_at_the_same_time_do_not_mix_replies(env):
    fake, rig, _ = env
    states = await asyncio.gather(*(rig.read() for _ in range(20)))
    assert set(states) == {RigState(7001.5, "CW")} and fake.connections == 1


async def test_silence_then_recovery(env):
    fake, rig, _ = env
    fake.silent = True
    with pytest.raises(RigUnreachable):
        await rig.read()
    fake.silent = False
    assert (await rig.read()).freq_khz == 7001.5 and fake.connections == 2  # つなぎ直す


async def test_nobody_there(env):
    _, rig, server = env
    server.close()
    with pytest.raises(RigUnreachable):
        await rig.read()


async def test_unreadable_frequency(env):
    fake, rig, _ = env
    fake.freq = "7.001,500"
    with pytest.raises(RigError, match="読めません"):
        await rig.read()


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
async def test_bad_frequency_is_not_sent(env, bad):
    fake, rig, _ = env
    with pytest.raises(ValueError):
        await rig.set_frequency(bad)
    with pytest.raises(ValueError):
        await rig.set_mode("CW><command:5>CmdTX")
    assert not fake.got


def test_cannot_transmit():
    assert commander.ALLOWED == {"CmdGetFreq", "CmdSendMode", "CmdSetFreq", "CmdSetMode"}
    for name in ("CmdTX", "CmdRX", "CmdSendTx", "CmdTune", "CmdSetFreqMode", "CmdQSXSplit"):
        with pytest.raises(ValueError):
            commander.encode(name)


def test_does_not_depend_on_the_radio_app():
    for path in Path(rig_link.__file__).parent.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [getattr(node, "module", "") or ""]
            assert not any(n.startswith("websdr_radio") for n in names), path
