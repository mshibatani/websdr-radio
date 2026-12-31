"""接続先（Station）の境界。SessionManager が、公開受信機の決まりを知らずに動くこと。"""

import ast
from datetime import timedelta
from pathlib import Path

import pytest
from fakes import FakeClock, FakeSource, wait_until

import websdr_radio.session as ses
from websdr_radio.session import SessionManager
from websdr_radio.sources.base import InvalidTuning


class OwnRig:
    """自分の無線機。枠も時間の上限もなく、ウォーターフォールは使えない。"""

    name, users, users_max, free_slots = "自分の無線機", None, None, None
    band = (1800.0, 30000.0)
    recheck_interval = timedelta(minutes=1)
    can_reconnect = False
    tunable = True

    def __init__(self, host, port):
        self.host, self.port = host, port
        self.opened = []

    async def check(self):
        pass

    def open(self, waterfall=None):
        self.opened.append(FakeSource(self.host, self.port, waterfall=waterfall))
        return self.opened[-1]

    def joined(self, now, max_minutes):
        return None

    async def recheck(self, deadline, clock):
        raise AssertionError("時間の上限がなければ呼ばれない")

    def set_waterfall_slots(self, wf_chans):
        pass

    def waterfall_refusal(self, source):
        return "この無線機では使えません"

    def can_attach(self, source):
        return False

    def reconnect_failed(self, error):
        return str(error)

    def should_retry(self, source):
        return False

    def slots(self, source):
        return {"auto_retry": False, "wf_total": None, "wf_used": None, "users": None, "users_max": None}


@pytest.fixture
async def env(tmp_path):
    made, clock = [], FakeClock()

    def stations(host, port):
        made.append(OwnRig(host, port))
        return made[-1]

    mgr = SessionManager(stations, tmp_path / "rec", clock=clock, tick=0.002)
    yield mgr, made, clock
    await mgr.shutdown()


async def test_no_time_limit(env):
    mgr, made, clock = env
    st = await mgr.start("rig", 7374, freq_khz=7010, mode="cw")
    assert st["ends_at"] is None and st["remaining_seconds"] is None
    assert st["receiver"]["name"] == "自分の無線機" and st["receiver"]["free_slots"] is None
    mgr.add_listener()
    clock.advance(hours=5)  # 公開受信機なら、とっくに切れている
    ticks = mgr._session.watchdog_task
    made[0].opened[0].feed(b"\0\0" * 100)
    await wait_until(lambda: mgr._session is not None and len(mgr._session.ring) > 0)
    for _ in range(5):
        await ses.asyncio.sleep(0.005)
    assert mgr.connected and not ticks.done()


async def test_waterfall_falls_back_without_a_second_connection(env):
    mgr, made, _ = env
    await mgr.start("rig", 7374, freq_khz=7010, mode="cw")
    await mgr.open_waterfall()
    status = mgr.waterfall_status()
    assert (status["mode"], status["detail"]) == ("audio", "この無線機では使えません")
    assert len(made[0].opened) == 1


async def test_band_of_the_station_is_respected(env):
    mgr, made, _ = env
    with pytest.raises(InvalidTuning):
        await mgr.start("rig", 7374, freq_khz=500, mode="am")
    assert not made[0].opened and not mgr.connected


def test_session_does_not_depend_on_a_receiver_kind():
    """session.py が、特定の受信元（kiwi など）を読み込まないこと。"""
    tree = ast.parse(Path(ses.__file__).read_text())
    modules = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert "sources.base" in modules
    assert not [m for m in modules if m.startswith("sources.") and m != "sources.base"]
