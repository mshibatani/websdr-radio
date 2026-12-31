"""オートチューニングのプラグイン（plugins/autotune）。合成したウォーターフォールで確かめる。"""

import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fakes import FakeStatus, SourceFactory, status, wait_until
from fastapi.testclient import TestClient

from websdr_radio.api import create_app
from websdr_radio.config import Settings
from websdr_radio.plugins import MAX_PROBES, Heard, Spectrum, StreamInfo, load_plugins
from websdr_radio.session import SessionManager
from websdr_radio.sources.base import DEFAULT_PASSBANDS, WaterfallFrame
from websdr_radio.sources.kiwi.directory import DirectoryCache
from websdr_radio.sources.kiwi.station import kiwi_stations
from websdr_radio.waterfall import stack_frames

PLUGINS = Path(__file__).parent.parent / "plugins"
BINS, SPAN = 1024, 234.375
STEP = SPAN / BINS


@pytest.fixture(scope="module")
def plugin():
    found = load_plugins(PLUGINS)["autotune"]
    assert not isinstance(found, str), found
    return found


def spectrum(signals=(), rows=60, start=7000.0, seed=0, tilt=0.0):
    """signals: (下の端 kHz, 上の端 kHz, 雑音より何 dB 強いか, 鳴っている割合)。雑音は1行ごとにばらつく。"""
    rng = np.random.default_rng(seed)
    f = start + (np.arange(BINS) + 0.5) * STEP
    power = rng.exponential(1.0, (rows, BINS))
    for low, high, snr, duty in signals:
        inside = (f + STEP / 2 > low) & (f - STEP / 2 < high)
        on = rng.random((rows, 1)) < duty
        power += np.where(on & inside, 10 ** (snr / 10) * rng.uniform(0.5, 1.5, (rows, BINS)), 0)
    levels = -120 + 10 * np.log10(power) + tilt * np.linspace(0, 1, BINS)
    return Spectrum(start, STEP, np.round(levels).astype(np.float32))


def press(plugin, button, freq, mode, spec):
    low, high = DEFAULT_PASSBANDS[mode]
    return plugin.press(button, StreamInfo(12000.0, freq, freq, mode, low, high), spec)


def cw(khz, snr=20, duty=0.45):
    return (khz - 0.02, khz + 0.02, snr, duty)


def test_cw_goes_to_the_nearest_signal_each_way(plugin):
    spec = spectrum([cw(7012.3), cw(7025.1), cw(7031.8, 35), cw(7090.4)])
    walk, now = [], 7025.1
    for button in ("up", "up", "down", "down", "down"):
        now = press(plugin, button, now, "cw", spec)["freq_khz"]
        walk.append(now)
    assert walk == pytest.approx([7031.8, 7090.4, 7031.8, 7025.1, 7012.3], abs=0.15)


def test_cw_skips_voice_and_ssb_skips_cw(plugin):
    spec = spectrum([cw(7020), (7040.3, 7042.7, 20, 0.5), cw(7060), (7080.3, 7082.7, 20, 0.5)])
    assert press(plugin, "up", 7021, "cw", spec)["freq_khz"] == pytest.approx(7060, abs=0.15)
    # USB はパスバンドの下の端、LSB は上の端に声が来るダイヤルに合わせる
    assert press(plugin, "up", 7010, "usb", spec)["freq_khz"] == pytest.approx(7040, abs=0.5)
    assert press(plugin, "up", 7010, "lsb", spec)["freq_khz"] == pytest.approx(7043, abs=0.5)
    # 続けて押すと、同じ信号に止まらず次へ進む
    first = press(plugin, "up", 7010, "lsb", spec)["freq_khz"]
    assert press(plugin, "up", first, "lsb", spec)["freq_khz"] == pytest.approx(7083, abs=0.5)


@pytest.mark.parametrize("rows", [3, 5, 15, 60])
@pytest.mark.parametrize("mode", ["cw", "usb", "am"])
def test_noise_is_not_a_signal(plugin, rows, mode):
    """雑音の一瞬の山や、周波数による雑音の高さの違いには止まらない。"""
    moved = [
        press(plugin, button, 7117, mode, spectrum(rows=rows, seed=seed, tilt=15))["freq_khz"]
        for seed in range(20)
        for button in ("up", "down")
    ]
    assert sum(f is not None for f in moved) <= 2


def test_nothing_that_way_and_not_ready(plugin):
    spec = spectrum([cw(7020)])
    answer = press(plugin, "up", 7020, "cw", spec)
    assert answer["freq_khz"] is None and "上（7234 kHz まで）" in answer["detail"]
    for early in (None, spectrum([cw(7020)], rows=2)):
        assert "数秒待って" in press(plugin, "down", 7100, "cw", early)["detail"]


def test_rows_are_aligned_after_the_view_moves():
    def frame(start, hot):
        bins = bytearray([100] * 10)
        bins[hot] = 200
        return WaterfallFrame(start, 10.0, bytes(bins))

    start, step, levels = stack_frames([frame(7000, 5), frame(7003, 2), WaterfallFrame(7000, 20.0, b"\0" * 10)][:2])
    assert (start, step, levels.shape) == (7003, 1, (2, 10))
    assert levels[0, 2] == levels[1, 2] == -55
    assert np.isnan(levels[0, 7:]).all() and not np.isnan(levels[0, :7]).any()
    # 拡大率を変えた直後は、前の行を使わない
    assert stack_frames([WaterfallFrame(7000, 20.0, b"\0" * 10), frame(7003, 2)])[2].shape == (1, 10)


# ---------------------------------------------------------------- ウォーターフォールがないとき

FS = 12000


def on_air(signals, dial, low_cut, high_cut, seconds, at=0.0, seed=0, gate=None):
    """USB で dial に合わせたときに聞こえる音。signals: (種類, kHz, 雑音より何 dB 強いか)。

    強さは、CW と搬送波では500 Hz幅、声では声の幅（2.4 kHz）の雑音との比。声の kHz は下の端。
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = at + np.arange(n) / FS
    x = noise = rng.normal(0, 1, n)  # 1 Hz あたりの電力は 2/FS
    x = x.copy()
    for kind, khz, snr in signals:
        hz = (khz - dial) * 1000
        if kind in ("cw", "carrier") and not 0 < hz < FS / 2:
            continue
        gain = 10 ** (snr / 20)
        if kind == "cw":
            dots = np.random.default_rng(int(khz * 10)).random(4000) < 0.45
            key = np.convolve(dots[(t / 0.06).astype(int) % 4000], np.hanning(60) / np.hanning(60).sum(), "same")
            x += key * gain * np.sqrt(4 * 500 / FS) * np.cos(2 * np.pi * hz * t)
        elif kind == "carrier":
            x += gain * np.sqrt(4 * 500 / FS) * np.cos(2 * np.pi * hz * t)
        else:  # 声: 130 Hz おきの倍音。低い声ほど強く（LSB では上下が逆）、音節ごとに途切れる
            pitch = np.arange(0, 2400, 130.0)
            shape = 10 ** (-pitch / 2400 * 12 / 20)
            shape *= gain * np.sqrt(4 * 2400 / FS / (shape**2).sum())
            if kind == "lsb":
                shape = shape[::-1]
            voice = sum(a * np.cos(2 * np.pi * (hz + p) * t + p) for a, p in zip(shape, pitch, strict=True) if 0 < hz + p < FS / 2)
            x += voice * (np.sin(2 * np.pi * 3 * t) > -0.3)
    if gate is not None:  # 休みのある局。gate(時刻) が真の間だけ鳴る
        x = noise + (x - noise) * gate(t)
    spectrum_, f = np.fft.rfft(x), np.fft.rfftfreq(n, 1 / FS)
    spectrum_[(f < low_cut) | (f > high_cut)] = 0
    x = np.fft.irfft(spectrum_, n)
    return (x / np.abs(x).max() * 12000).astype("<i2")


def scan(plugin, button, freq, mode, signals, seed=0, gate=None):
    """探し終えるまで動かす。(答え, 聞いた回数)"""
    low, high = DEFAULT_PASSBANDS[mode]
    steps = plugin.scan(button, StreamInfo(FS, freq, freq, mode, low, high))
    heard, n = None, 0
    while True:
        try:
            p = steps.send(heard)
        except StopIteration as e:
            return e.value, n
        n += 1
        assert p.mode == "usb" and n < MAX_PROBES
        heard = Heard(on_air(signals, p.freq_khz, p.low_cut, p.high_cut, p.seconds, n * 3.7, seed * 100 + n, gate), FS)


@pytest.mark.parametrize("seed", range(6))
def test_scan_cw_both_ways(plugin, seed):
    signals = [("cw", 7008.37, 10), ("cw", 7020.0, 15), ("cw", 7041.62, 8), ("voice", 7030.0, 15)]
    answer, n = scan(plugin, "up", 7020.0, "cw", signals, seed)
    assert answer["freq_khz"] == pytest.approx(7041.62, abs=0.03) and n <= 12
    answer, _ = scan(plugin, "down", 7020.0, "cw", signals, seed)
    assert answer["freq_khz"] == pytest.approx(7008.37, abs=0.03)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("offset", [0.0, 1.3, 2.6, 3.9])
def test_scan_voice(plugin, seed, offset):
    """聞く範囲の端にかかっても、声の端を正しく見つける。"""
    here, there = 7100.0, round(7112 + offset)
    # USB: ダイヤルの0.3 kHz 上から声が始まる
    signals = [("voice", here + 0.3, 15), ("voice", there + 0.3, 12), ("cw", 7106, 15)]
    assert scan(plugin, "up", here, "usb", signals, seed)[0]["freq_khz"] == pytest.approx(there, abs=0.5)
    assert scan(plugin, "down", there, "usb", signals, seed)[0]["freq_khz"] == pytest.approx(here, abs=0.5)
    # LSB: 同じ範囲の声でも、合わせるのは上の端
    signals = [("lsb", here - 2.7, 15), ("lsb", there - 2.7, 12), ("cw", 7106, 15)]
    assert scan(plugin, "up", here, "lsb", signals, seed)[0]["freq_khz"] == pytest.approx(there, abs=0.5)
    assert scan(plugin, "down", there, "lsb", signals, seed)[0]["freq_khz"] == pytest.approx(here, abs=0.5)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("mode, kind, offset", [("cw", "cw", 0.0), ("usb", "voice", 0.3)])
def test_scan_finds_a_station_that_pauses(plugin, mode, kind, offset, seed):
    """語の間や息継ぎで1.5秒黙る局も、通り過ぎない。"""
    signals = [(kind, 7018 + offset, 20)]

    def gate(t):
        return (t + seed * 0.4) % 2.4 > 1.5

    answer, _ = scan(plugin, "up", 7000.0, mode, signals, seed, gate)
    assert answer["freq_khz"] == pytest.approx(7018, abs=0.03 if mode == "cw" else 0.5)


def test_scan_continues_from_a_signal_it_had_no_time_to_check(plugin):
    steps = plugin.scan("up", StreamInfo(FS, 7000.0, 7000.0, "cw", 300, 700))
    probe = next(steps)
    for n in range(1, 11):
        probe = steps.send(Heard(on_air([], probe.freq_khz, 200, 5400, 2.5, seed=n), FS))
    low = probe.freq_khz + 0.3
    last = on_air([("cw", low + 2, 20)], probe.freq_khz, 200, 5400, 2.5)
    with pytest.raises(StopIteration) as end:
        steps.send(Heard(last, FS))
    assert end.value.value["freq_khz"] is None
    again = next(plugin.scan("up", StreamInfo(FS, 7000.0, 7000.0, "cw", 300, 700)))
    assert again.freq_khz == pytest.approx(probe.freq_khz)


def test_scan_ignores_key_clicks_of_a_strong_station(plugin):
    rng = np.random.default_rng(0)
    levels = rng.normal(0, 1, (40, 213)) + 10
    levels[:, 100] = 60
    levels[:, [85, 116]] = 40  # 0.35 kHz 離れた、20 dB 弱い山
    finder = sys.modules["websdr_radio_plugins_autotune.finder"]
    found = finder.find_signals(levels, 7000, 0.0234375, "cw", 300, 700)
    assert [s.tune_khz for s in found] == [pytest.approx(7002.36, abs=0.02)]


def test_scan_am(plugin):
    signals = [("carrier", 9500, 30), ("carrier", 9525, 25), ("cw", 9510, -5)]
    assert scan(plugin, "up", 9500, "am", signals)[0]["freq_khz"] == 9525


@pytest.mark.parametrize("mode", ["cw", "usb", "lsb", "am"])
def test_scan_noise_finds_nothing_and_continues(plugin, mode):
    before = 7000.0
    for _ in range(3):  # 押すたびに、前に聞いたところの先から探す
        answer, n = scan(plugin, "up", 7000.0, mode, [])
        assert answer["freq_khz"] is None and n == 11
        reached = plugin._resume[3]
        assert reached > before + 40
        before = reached
    assert scan(plugin, "down", 7000.0, mode, [])[0]["freq_khz"] is None
    assert plugin._resume[3] < 7000  # 向きを変えたら、今の周波数から


# ---------------------------------------------------------------- API を通して


@pytest.fixture
def client(tmp_path):
    factory, st = SourceFactory(), FakeStatus(status(users=1, users_max=8))
    mgr = SessionManager(kiwi_stations(factory, st), tmp_path / "rec", tick=0.002)

    async def fetch():
        return "var kiwisdr_com = [];"

    app = create_app(
        Settings(recordings_dir=tmp_path / "rec", data_dir=tmp_path / "data", plugins_dir=PLUGINS),
        manager=mgr, directory=DirectoryCache(fetch), status_fetcher=st,
    )
    with TestClient(app) as c:
        c.mgr, c.factory = mgr, factory
        yield c


URL = "/api/plugins/autotune/buttons/"


def connect(client, freq=7020):
    client.post("/api/session", json={"host": "a", "port": 8073, "freq_khz": freq, "mode": "cw"})
    return client.factory.last


def test_button_with_waterfall_tunes_only_once(client):
    assert client.post(URL + "up").status_code == 409  # 接続していない
    connect(client)
    assert client.post(URL + "left").status_code == 422
    with client.websocket_connect("/api/waterfall"):
        client.portal.call(wait_until, lambda: client.mgr.waterfall_status()["mode"] == "wide")
        source = client.factory.last
        for row in spectrum([cw(7031.8, 30)], rows=20).levels:
            client.portal.call(source.feed_wf, bytes((row + 255).astype(np.uint8)))
        client.portal.call(wait_until, lambda: len(client.mgr.recent_waterfall()) == 20)
        before = len(source.tuned)
        answer = client.post(URL + "up").json()
        assert answer["moved"] and answer["session"]["freq_khz"] == pytest.approx(7031.8, abs=0.15)
        assert len(source.tuned) == before + 1  # あちこち聞いて回らない
        assert not client.post(URL + "up").json()["moved"] and len(source.tuned) == before + 1


def make_live(source, signals, stale=1.0):
    """同調するたびに、その場所の音を送ってくる受信機。始めの stale 秒は、移る前の場所の音が届く。"""
    tune, previous = source.tune, []

    async def live(params):
        await tune(params)
        for p, seconds in ((previous[-1] if previous else params, stale), (params, 3.0)):
            pcm = on_air(signals, p.carrier_khz, p.low_cut, p.high_cut, seconds, seed=len(previous)).tobytes()
            for i in range(0, len(pcm), 4096):
                source.feed(pcm[i : i + 4096])
        previous.append(params)

    source.tune = live


def test_button_without_waterfall_listens_around(client):
    source = connect(client)
    make_live(source, [("cw", 7020, 15), ("cw", 7031.8, 15)])
    tune, shown = source.tune, []

    async def watched(params):
        shown.append(client.mgr.status()["scan"])
        await tune(params)

    source.tune = watched
    answer = client.post(URL + "up").json()
    assert answer["moved"] and answer["session"]["mode"] == "cw"
    assert answer["session"]["freq_khz"] == pytest.approx(7031.8, abs=0.03)
    assert answer["session"]["scanning"] is False and answer["session"]["scan"] is None
    # 探す範囲は上へ進み、見つけた信号は確かめ直していることがわかる
    around = [s["low_khz"] for s in shown if s and s["checking_khz"] is None]
    assert len(around) >= 2 and around == sorted(around)
    assert any(s and s["checking_khz"] == pytest.approx(7031.8, abs=0.03) for s in shown)
    assert (source.tuned[-1].mode, source.tuned[-1].low_cut, source.tuned[-1].high_cut) == ("cw", 300, 700)
    # CW の解読には、探している間の音を渡さない（見出しは、前の周波数と移った先の2つだけ）
    for _ in range(200):  # 解読は別のスレッドで動く
        results = client.get("/api/plugins/cw/results").json()["results"]
        starts = [round(e["freq_khz"]) for e in results if e["type"] == "start"]
        if len(starts) >= 2:
            break
        time.sleep(0.01)
    assert starts == [7020, 7032]
