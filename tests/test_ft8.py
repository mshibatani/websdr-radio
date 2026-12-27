"""FT8 解読プラグイン。枠の切り分けは偽の時計で、解読は合成信号で試す（解読部品がなければ飛ばす）。"""

import sys
from pathlib import Path

import numpy as np
import pytest

from websdr_radio.plugins import StreamInfo, load_plugins

PLUGINS = Path(__file__).parent.parent / "plugins"
T0 = 1_800_000_000.0  # 15秒の枠の始まり
# ft8_lib の gen_ft8 が出した、送信の音の並び（0〜7 が79個）
TONES = {
    "CQ JA1ABC PM95": "3140652000000001107505376116451424723140652224654431520546504745206206533140652",
    "JA1ABC DL1XYZ -07": "3140652524031245545316505417462026173140652170416344631506444042134737643140652",
}


@pytest.fixture(scope="module")
def ft8():
    assert not isinstance(load_plugins(PLUGINS)["ft8"], str)
    return sys.modules["websdr_radio_plugins_ft8"]


@pytest.fixture
def real(ft8):
    if not ft8.ready():
        pytest.skip("解読部品がない（uv run python plugins/ft8/install.py で作る）")


def info(fs=12000.0, dial=14074.0):
    return StreamInfo(fs, dial, dial, "usb", 300, 2700)


def signal(message, hz, fs):
    """8つの高さの音を、位相をつないで並べる。"""
    n = int(0.16 * fs)
    tones = np.repeat([int(c) for c in TONES[message]], n)
    return np.sin(2 * np.pi * np.cumsum(hz + 6.25 * tones) / fs)


def air(seconds, signals, fs=12000.0, noise=300.0, seed=1):
    """signals: (メッセージ, 音の高さ, 始まり秒, 2500 Hz 幅のSN比 dB)。"""
    x = np.random.default_rng(seed).normal(0, noise, int(seconds * fs))
    for message, hz, at, snr in signals:
        s = signal(message, hz, fs)
        power = noise**2 * 2500 / (fs / 2) * 10 ** (snr / 10)
        i = int(at * fs)
        x[i : i + len(s)] += np.sqrt(2 * power) * s
    return np.clip(x, -32000, 32000).astype("<i2")


def play(plugin, clock, audio, fs, began, jitter=None):
    """実際と同じく512個ずつ渡す。jitter は届くのが遅れる秒数を返す関数。"""
    events = []
    for i in range(0, len(audio), 512):
        part = audio[i : i + 512]
        clock[0] = began + (i + len(part)) / fs + (jitter(i / fs) if jitter else 0)
        events += plugin.feed(part.tobytes(), None)
    return events


def make(ft8, decode=None):
    clock, seen = [0.0], []

    def fake(audio, rate):
        seen.append((len(audio), audio))
        return []

    plugin = ft8.Ft8Plugin(lambda: clock[0], decode or fake, lambda: True)
    return plugin, clock, seen


def texts(events):
    return [e["message"] for e in events if e["type"] == "text"]


# ---------------------------------------------------------------- 枠の切り分け


def test_cuts_at_quarter_minutes(ft8):
    plugin, clock, seen = make(ft8)
    plugin.start(info())
    marks = np.zeros(12000 * 50, "<i2")
    marks[[12000 * s for s in (15, 30, 45)]] = 1000  # 枠の境目の音
    events = play(plugin, clock, marks, 12000, T0)
    assert [n for n, _ in seen] == [180000] * 3
    assert [int(a.argmax()) for _, a in seen[1:]] == [0, 0]
    assert "00:00:30" not in events[-1]["note"] and "Z の回は 0 件" in events[-1]["note"]


def test_bursty_arrival_does_not_move_the_boundary(ft8):
    """通信の都合で最大0.8秒遅れて届いても、枠の位置はほとんど動かない。"""
    plugin, clock, seen = make(ft8)
    plugin.start(info())
    marks = np.zeros(12000 * 50, "<i2")
    marks[[12000 * s + 1200 for s in (15, 30)]] = 1000
    play(plugin, clock, marks, 12000, T0, lambda t: 0.8 if 12 < t % 15 or t % 15 < 0.5 else 0.0)
    assert len(seen) == 3
    assert all(abs(int(a.argmax()) - 1200) < 0.05 * 12000 for _, a in seen[1:])


def test_partial_first_slot(ft8):
    """枠の途中からでも、11秒以上あれば頭を無音で埋めて試す。足りなければ飛ばす。"""
    plugin, clock, seen = make(ft8)
    plugin.start(info())
    play(plugin, clock, np.full(12000 * 14, 5, "<i2"), 12000, T0 + 3)
    assert len(seen) == 1 and abs(int((seen[0][1] == 0).sum()) - 36000) < 100
    plugin.start(info())
    play(plugin, clock, np.full(12000 * 12, 5, "<i2"), 12000, T0 + 6)
    assert len(seen) == 1


def test_gap_and_clock_change_start_over(ft8):
    plugin, clock, seen = make(ft8)
    plugin.start(info())
    ten = np.full(120000, 5, "<i2")
    play(plugin, clock, ten, 12000, T0)
    assert plugin.gap() == []
    play(plugin, clock, ten, 12000, T0 + 11)  # 途切れた枠は使わない
    assert seen == []
    play(plugin, clock, ten, 12000, T0 + 5000)  # 時計が大きく直された
    play(plugin, clock, np.full(12000 * 25, 5, "<i2"), 12000, T0 + 5010)
    assert [n for n, _ in seen][-1:] == [180000]


# ---------------------------------------------------------------- プラグインとしての動き


def test_modes_and_missing_decoder(ft8):
    assert ft8.Ft8Plugin.modes == {"usb": False}
    plugin = ft8.Ft8Plugin(ready=lambda: False)
    with pytest.raises(ft8.DecoderMissing, match="install.py"):
        plugin.start(info())


def test_failure_is_reported_and_goes_on(ft8):
    results = [ft8.DecoderFailed("壊れた"), []]

    def flaky(audio, rate):
        r = results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    plugin, clock, _ = make(ft8, flaky)
    plugin.start(info())
    events = play(plugin, clock, np.zeros(12000 * 31, "<i2"), 12000, T0)
    notes = [e["note"] for e in events]
    assert "失敗" in notes[1] and "0 件" in notes[2]


def test_unusual_frequency_is_pointed_out(ft8):
    plugin, clock, _ = make(ft8)
    plugin.start(info(dial=14100.0))
    assert "14074" in play(plugin, clock, np.zeros(512, "<i2"), 12000, T0)[0]["note"]
    plugin.start(info(dial=7074.0))
    assert "よく使う" not in play(plugin, clock, np.zeros(512, "<i2"), 12000, T0)[0]["note"]


def test_broken_binary(ft8, tmp_path):
    decoder = sys.modules["websdr_radio_plugins_ft8.decoder"]
    bad = tmp_path / "decode_ft8"
    bad.write_text("#!/bin/sh\nkill -SEGV $$\n")
    bad.chmod(0o755)
    with pytest.raises(ft8.DecoderFailed):
        decoder.decode(np.zeros(180000, "<i2"), 12000, bad)


# ---------------------------------------------------------------- 解読（ft8_lib が要る）


@pytest.mark.parametrize("fs", [11999.0, 12001.135, 20250.0])
@pytest.mark.parametrize("latency", [0.0, 1.5])
def test_reads_stations(ft8, real, fs, latency):
    clock = [0.0]
    plugin = ft8.Ft8Plugin(lambda: clock[0])
    plugin.start(info(fs))
    sent = [("CQ JA1ABC PM95", 800, 0.5 + latency, -5), ("JA1ABC DL1XYZ -07", 1500, 0.5 + latency, -10)]
    events = play(plugin, clock, air(15.5, sent, fs), fs, T0)
    assert texts(events) == ["CQ JA1ABC PM95", "JA1ABC DL1XYZ -07"]
    first, second = [e for e in events if e["type"] == "text"]
    assert first["freq_khz"] == pytest.approx(14074.8, abs=0.005)
    assert first["snr_db"] == pytest.approx(-5, abs=2) and second["snr_db"] == pytest.approx(-10, abs=2)
    assert first["text"].endswith("CQ JA1ABC PM95\n")


def test_weak_signal(ft8, real):
    """耳では聞こえない強さ（-16 dB）でも、10本中8本以上は読める。"""
    got = 0
    for seed in range(10):
        audio = air(15, [("CQ JA1ABC PM95", 1200.0 + 7 * seed, 1.0, -16)], seed=seed)
        got += [m.text for m in ft8.decode(audio, 12000)] == ["CQ JA1ABC PM95"]
    assert got >= 8


def test_noise_and_silence(ft8, real):
    for seed in range(20):
        assert ft8.decode(air(15, [], seed=seed), 12000) == []
    assert ft8.decode(np.zeros(180000, "<i2"), 12000) == []
