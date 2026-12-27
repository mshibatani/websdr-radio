"""CW 解読プラグイン（plugins/cw）。合成信号だけで確かめる。"""

import sys
from pathlib import Path

import numpy as np
import pytest

from websdr_radio.plugins import StreamInfo, load_plugins

PLUGINS = Path(__file__).parent.parent / "plugins"
FS = 12001.135  # 実際の受信機のように、ちょうど12000ではない値（X2）


@pytest.fixture(scope="module")
def cw():
    plugin = load_plugins(PLUGINS)["cw"]
    assert not isinstance(plugin, str), plugin
    return sys.modules["websdr_radio_plugins_cw"]


def keyed(
    codes,
    wpm=20,
    snr=12.0,
    tone=500.0,
    jitter=0.0,
    seed=1,
    lead=1.0,
    tail=1.5,
    squeeze=None,
    fade=0.0,
    fade_hz=0.3,
):
    """符号の並び（空文字列は語の区切り）を音にする。snr は500 Hz幅の雑音に対する、キーを押している間の信号（dB）。"""
    rng = np.random.default_rng(seed)
    unit = 1.2 / wpm
    vary = lambda n: n * unit * float(np.exp(rng.normal(0, jitter)))
    t, marks = lead, []
    for i, code in enumerate(codes):
        if not code:
            t += 4 * unit
            continue
        for sym in code:
            d = vary(1 if sym == "." else 3)
            marks.append((t, t + d))
            t += d + vary(1)
        t += vary((squeeze or {}).get(i, 3) - 1)
    n = int((t + tail) * FS)
    key = np.zeros(n)
    for a, b in marks:
        key[int(a * FS) : int(b * FS)] = 1
    ramp = np.hanning(int(0.006 * FS))
    key = np.convolve(key, ramp / ramp.sum(), "same")
    key *= 10 ** (
        -fade / 20 * (0.5 - 0.5 * np.cos(2 * np.pi * fade_hz * np.arange(n) / FS))
    )
    x = key * np.sin(2 * np.pi * tone * np.arange(n) / FS) * np.sqrt(2)
    x += rng.normal(0, np.sqrt(10 ** (-snr / 10) * FS / 1000), n)
    spectrum, f = np.fft.rfft(x), np.fft.rfftfreq(n, 1 / FS)
    spectrum[(f < 300) | (f > 700)] = 0
    x = np.fft.irfft(spectrum, n)
    return (x / np.abs(x).max() * 12000).astype("<i2")


def codes_of(cw, text, table="LATIN"):
    reverse = {v: k for k, v in getattr(cw.script, table).items()}
    return ["" if ch == " " else reverse[ch] for ch in text]


def stream(mode="cw", low=300, high=700):
    return StreamInfo(FS, 7010.0, 7009.5, mode, low, high)


def play(cw, audio, choice="auto", info=None, chunk=512):
    plugin = cw.create_plugin()
    plugin.set_option("script", choice)
    plugin.start(info or stream())
    events = []
    for i in range(0, len(audio), chunk):
        events += plugin.feed(audio[i : i + chunk].tobytes(), -80.0)
    return events + plugin.stop()


def text_of(events):
    return "".join(e["text"] for e in events if e["type"] == "text").strip()


def error_rate(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, c in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (c != h)))
        prev = cur
    return prev[-1] / len(ref)


QSO = "CQ CQ DE JA1ZZZ JA1ZZZ K JA1ZZZ DE 7K1QQQ GM UR RST 599 5NN NAME TARO QTH TOKYO HW? BK"


@pytest.mark.parametrize(
    "condition",
    [
        {"snr": 30},
        {"snr": 6},
        {"wpm": 12, "snr": 6},
        {"wpm": 40, "snr": 12},
        {"jitter": 0.12, "snr": 12},
        {"tone": 620, "snr": 10},
        {"snr": 0},  # 耳でも聞き取りにくい弱さ
        {"snr": 3, "wpm": 35},
        {"snr": 12, "fade": 15},  # 3秒ごとに 15 dB 弱まる
    ],
)
def test_latin(cw, condition):
    events = play(cw, keyed(codes_of(cw, QSO), **condition))
    assert error_rate(QSO, text_of(events)) <= 0.05
    wpm = [e["wpm"] for e in events if e["type"] == "status"][-1]
    assert wpm == pytest.approx(condition.get("wpm", 20), rel=0.15)
    tone = [e["tone_hz"] for e in events if e["type"] == "status"][-1]
    assert tone == pytest.approx(condition.get("tone", 500), abs=5)


@pytest.mark.parametrize("wpm, gap", [(12, 5), (15, 5), (18, 5)])
def test_slow_with_wide_gaps(cw, wpm, gap):
    """ゆっくりで文字の間が広くても、約半分の速度に読み違えない。"""
    text = "ANY THEN SOUND MATTER TWO MEN SOON WORK TOWARD MONTH NOTE COMMON MOMENT"
    codes = codes_of(cw, text)
    wide = {i: gap for i in range(len(codes))}
    audio = keyed(codes, wpm=wpm, snr=40, squeeze=wide)
    assert (
        error_rate(text.replace(" ", ""), text_of(play(cw, audio)).replace(" ", ""))
        <= 0.02
    )
    decoder = cw.decoder.CwDecoder(FS, 300, 700, cw.script.Transcriber("latin").weights)
    speeds = []
    for i in range(0, len(audio), 512):
        decoder.feed(audio[i : i + 512])
        speeds.append(decoder.wpm)
    settled = speeds[int(6 * FS / 512) :]
    assert min(settled) > 0.7 * wpm


@pytest.mark.parametrize("wpm", [12, 20])
def test_fast_fading(cw, wpm):
    """1秒ごとに 12 dB 弱まる速い波でも、弱まった音を落とさない。"""
    errors = [
        error_rate(
            QSO,
            text_of(
                play(
                    cw,
                    keyed(codes_of(cw, QSO), wpm=wpm, seed=seed, fade=12, fade_hz=1),
                )
            ),
        )
        for seed in (1, 2, 3)
    ]
    assert np.mean(errors) <= 0.02


def test_other_station_at_another_speed(cw):
    """相手局の速度が大きく違っても、すぐに合わせる。"""
    first, second = (
        "TNX FER CALL UR RST 599 HW? K",
        "GM TNX FB RPRT NAME TARO QTH TOKYO K",
    )
    audio = np.concatenate(
        [
            keyed(codes_of(cw, first), wpm=25, snr=15, tail=0.5),
            keyed(codes_of(cw, second), wpm=12, snr=15, seed=2, lead=0.5),
        ]
    )
    text = text_of(play(cw, audio))
    assert error_rate(f"{first} {second}", text) <= 0.08


WABUN = "コチラハ トウキョウ テ゛ス アリカ゛トウコ゛サ゛イマス テンキハ ハレ テ゛ス ト゛ウソ゛"


def test_wabun_is_detected_and_reread(cw):
    kana = WABUN.replace("キョ", "キヨ")
    events = play(cw, keyed(codes_of(cw, kana, "WABUN"), snr=10))
    text = text_of(events)
    # C1: 出した文字は書き換えず、和文とわかったところで読み直しを付け足す
    assert "〔和文〕" in text
    assert "アリガトウゴザイマス テンキハ ハレ デス ドウゾ" in text
    assert events[-1]["script"] == "wabun"


def test_wabun_chosen_by_hand(cw):
    events = play(
        cw, keyed(codes_of(cw, "ハ゜ソコン カ゛キ", "WABUN"), snr=20), choice="wabun"
    )
    assert text_of(events) == "パソコン ガキ"


def test_hore_and_rata_switch(cw):
    t = cw.script.Transcriber()
    codes = [
        *codes_of(cw, "DE JA1ZZZ "),
        cw.script.HORE,
        *codes_of(cw, "カ゛", "WABUN"),
        cw.script.RATA,
        *codes_of(cw, "K"),
    ]
    assert (
        "".join(t.add(c) for c in codes) + t.flush() == "DE JA1ZZZ 〔和文〕ガ〔欧文〕K"
    )


def test_latin_qso_is_not_taken_for_wabun(cw):
    t = cw.script.Transcriber()
    assert "〔" not in "".join(t.add(c) for c in codes_of(cw, " ".join([QSO] * 5)))


def test_letters_run_together_are_split(cw):
    # 表にない符号（..-.-.）は読まない。U と R を詰めて打っても2文字にする
    codes = codes_of(cw, "TNX FER QSO UR RST 599")
    at = codes.index("..-", 8)
    unit, gap = 0.06, 1.8
    audio = keyed(codes, snr=20, squeeze={at: gap}, wpm=1.2 / unit)
    assert text_of(play(cw, audio)) == "TNX FER QSO UR RST 599"


def test_voiced_mark_across_the_switch(cw):
    # 切り替えの境目の濁点もまとめる
    t = cw.script.Transcriber()
    codes = codes_of(cw, "アリカ゛トウコ゛サ゛イマス ト゛ウソ゛", "WABUN")
    text = "".join(t.add(c) for c in codes) + t.flush()
    assert text.endswith("アリガトウゴザイマス ドウゾ")


def test_wide_gap_before_a_voiced_mark(cw):
    # 濁点の前が空いても、前の文字とまとめる（切り替えの前後とも）
    codes = codes_of(cw, "アリカ゛トウコ゛サ゛イマス ト゛ウソ゛", "WABUN")
    for choice in ("auto", "wabun"):
        t = cw.script.Transcriber(choice)
        text = "".join(t.add(c, 9.0 if c == ".." else 3.0) for c in codes) + t.flush()
        assert text.endswith("アリガトウゴザイマス ドウゾ")


def run_on(cw, text):
    """濁点を、文字の中と同じ間で前の文字に続けて打つ。"""
    return {i: 1 for i, ch in enumerate(text[1:]) if ch == "゛"}


@pytest.mark.parametrize("snr", [12, 2])
def test_voiced_mark_run_on(cw, snr):
    # デ（.-.--..）を ロホ（.-.- -..）と読まない
    kana = "アリカ゛トウコ゛サ゛イマス テンキハ ハレ テ゛ス サムイノテ゛ス ト゛ウソ゛"
    audio = keyed(
        codes_of(cw, kana, "WABUN"), wpm=18, snr=snr, squeeze=run_on(cw, kana)
    )
    want = "アリガトウゴザイマス テンキハ ハレ デス サムイノデス ドウゾ"
    assert text_of(play(cw, audio, choice="wabun")) == want


def test_run_on_codes_do_not_hide_other_letters(cw):
    tables = sys.modules[f"{cw.__name__}.tables"]
    # ダ＝ハ、ボ＝6 は今までどおり。間を空けて打った ロホ や イヱ は デ にしない
    assert "-..." not in tables.VOICED and "-...." not in tables.VOICED
    assert not set(tables.VOICED) & set(tables.WABUN)
    kana = "イロホ ソロホ イヱ ナフキン ワカレ"
    audio = keyed(codes_of(cw, kana, "WABUN"), wpm=18, snr=12)
    assert text_of(play(cw, audio, choice="wabun")) == kana


def test_run_on_codes_are_only_for_wabun(cw):
    tables = sys.modules[f"{cw.__name__}.tables"]
    for auto in (True, False):
        latin = cw.script.code_weights("latin", auto)
        assert not (set(tables.VOICED) - set(tables.LATIN)) & set(latin)
        assert set(tables.VOICED) <= set(cw.script.code_weights("wabun", auto))
    t = cw.script.Transcriber("wabun")
    assert t.add_pieces(".-.--..", sure=0.7) == [("デ", 0.7)]


def test_partner_on_another_tone(cw):
    # 相手局は音程が少し違う。交代した直後の文字も読む
    a = keyed(codes_of(cw, "CQ DE JA1ZZZ K"), snr=15, tone=480, tail=0.8)
    b = keyed(codes_of(cw, "JA1ZZZ DE 7K1QQQ K"), snr=15, tone=510, lead=0.5, seed=2)
    c = keyed(codes_of(cw, "R 7K1QQQ DE JA1ZZZ"), snr=15, tone=480, lead=0.5, seed=3)
    text = text_of(play(cw, np.concatenate([a, b, c])))
    assert text == "CQ DE JA1ZZZ K JA1ZZZ DE 7K1QQQ K R 7K1QQQ DE JA1ZZZ"


def test_slow_speed(cw):
    assert (
        text_of(play(cw, keyed(codes_of(cw, "CQ DE JA1ZZZ K"), wpm=6, snr=10)))
        == "CQ DE JA1ZZZ K"
    )


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_noise_makes_almost_no_text(cw, seed):
    # C3: 雑音だけの1分で2文字まで
    noise = keyed([], snr=0, seed=seed, lead=60)
    assert len(text_of(play(cw, noise)).replace(" ", "")) <= 2


def test_signal_after_long_noise(cw):
    audio = keyed(codes_of(cw, QSO), snr=10, lead=50)
    assert error_rate(QSO, text_of(play(cw, audio))) <= 0.1


def test_chunk_size_does_not_matter(cw):
    audio = keyed(codes_of(cw, "CQ DE JA1ZZZ K"), snr=15)
    assert (
        text_of(play(cw, audio, chunk=512))
        == text_of(play(cw, audio, chunk=100_000))
        == "CQ DE JA1ZZZ K"
    )


def test_end_in_the_middle_flushes(cw):
    # X3: 受信が終わったら、待っている分を確定する
    audio = keyed(codes_of(cw, "CQ DE JA1ZZZ"), snr=20, tail=0.05)
    assert text_of(play(cw, audio)) == "CQ DE JA1ZZZ"


def test_gap_and_restart(cw):
    plugin = cw.create_plugin()
    a = keyed(codes_of(cw, "CQ DE JA1ZZZ"), snr=20)
    out = []
    plugin.start(stream())
    for _ in range(2):
        out.append(text_of(plugin.feed(a.tobytes(), None) + plugin.gap()))
    plugin.start(stream())
    out.append(text_of(plugin.feed(a.tobytes(), None) + plugin.stop()))
    assert out == ["CQ DE JA1ZZZ"] * 3
    # ごく短い受信のあとの途切れ
    assert plugin.feed(a[:500].tobytes(), None) + plugin.gap() == []


def test_silence_and_lsb(cw):
    assert text_of(play(cw, np.zeros(int(FS * 10), "<i2"))) == ""
    audio = keyed(codes_of(cw, "CQ DE JA1ZZZ"), snr=20)
    assert text_of(play(cw, audio, info=stream("lsb", -2700, -300))) == "CQ DE JA1ZZZ"


def test_known_words_help_only_the_spaces(cw):
    # 同じ長さの間（ふだんの1.3倍）でも、語が完成していれば区切り、途中なら区切らない
    def text(*parts, gap):
        t = cw.script.Transcriber("latin")
        out = ""
        for i, part in enumerate(parts):
            for j, code in enumerate(codes_of(cw, part)):
                out += t.add(code, None if i == j == 0 else gap if j == 0 else 3.4, 3.4)
        return out

    assert text("TNX", "FER", gap=4.4) == "TNX FER"
    assert text("QT", "H", gap=5.5) == "QTH"
    assert text("JA1ZZZ", "/3", gap=6.0) == "JA1ZZZ/3"
    assert text("HW", "?", gap=6.0) == "HW?"
    # 知らない語は、今までどおり間隔だけで決める。文字は変えない
    assert text("TNZ", "FEB", gap=4.4) == "TNZFEB"
    assert text("TNZ", "FEB", gap=6.0) == "TNZ FEB"



# ---------------------------------------------------------------- 文字ごとの確からしさ


def chars_of(events):
    return [c for e in events if e["type"] == "text" for c in e["chars"]]


def test_chars_make_up_the_text(cw):
    events = play(cw, keyed(codes_of(cw, QSO), snr=20))
    assert "".join(text for text, _ in chars_of(events)).strip() == text_of(events)
    assert all((sure is None) == (text == " ") for text, sure in chars_of(events))
    assert min(sure for _, sure in chars_of(events) if sure is not None) > 0.95


def test_misread_characters_look_less_sure(cw):
    """とても弱い信号では見込みが下がり、強い信号では下がらない。"""

    def mean(snr):
        events = play(cw, keyed(codes_of(cw, QSO), snr=snr, jitter=0.08))
        return np.mean([sure for _, sure in chars_of(events) if sure is not None])

    assert mean(10) > 0.97
    assert mean(-4) < 0.85


def test_sure_of_voiced_kana_and_reread(cw):
    t = cw.script.Transcriber("wabun")
    ka, ga_mark = codes_of(cw, "カ゛", "WABUN")
    assert t.add_pieces(ka, sure=0.9) == []
    assert t.add_pieces(ga_mark, sure=0.4) == [("ガ", 0.4)]
    # 和文に切り替わって読み直した文字は、元の符号の見込みを引き継ぐ
    t, pieces = cw.script.Transcriber("auto"), []
    for i, code in enumerate(codes_of(cw, "アリマスノテシタ" * 3, "WABUN")):
        pieces += t.add_pieces(code, sure=i / 100)
    pieces += t.flush_pieces()
    assert t.script == "wabun"
    mark = next(i for i, (text, _) in enumerate(pieces) if "〔和文〕" in text)
    assert pieces[mark][1] is None
    after = pieces[mark + 1 :]
    assert "".join(text for text, _ in after) in "アリマスノテシタ" * 3
    assert [sure for _, sure in after] == [
        (24 - len(after) + i) / 100 for i in range(len(after))
    ]


# ---------------------------------------------------------------- 繰り返しからの候補


def repeated(cw, first, second, seed, hidden=0.25, snr=8.0):
    """CQ CQ DE <first> <second> K。1回目と2回目の別々の所を、強い雑音で隠す。"""
    text = f"CQ CQ DE {first} {second} K"
    audio = keyed(codes_of(cw, text), snr=snr, seed=seed).astype(float)
    units = [
        sum(3 if m == "-" else 1 for m in c) + len(c) + 2 if c else 4
        for c in codes_of(cw, text)
    ]
    starts = np.concatenate([[0], np.cumsum(units)]) * 1.2 / 20 + 1.0
    rng = np.random.default_rng(seed)
    noise = audio[: int(0.8 * FS)].std() * 8
    for word, where in ((3, 0.15), (4, 0.6)):
        i = sum(len(w) + 1 for w in text.split()[:word])
        a, b = starts[i], starts[i + len(text.split()[word])]
        a, b = a + where * (b - a), a + (where + hidden) * (b - a)
        n = int(b * FS) - int(a * FS)
        # 雑音も解読する幅の中だけにする
        spectrum, f = np.fft.rfft(rng.normal(0, 1, n)), np.fft.rfftfreq(n, 1 / FS)
        spectrum[(f < 300) | (f > 700)] = 0
        burst = np.fft.irfft(spectrum, n)
        audio[int(a * FS) : int(b * FS)] += burst / burst.std() * noise
    return (audio / np.abs(audio).max() * 12000).astype("<i2")


def play_repeat(cw, audio, value="on", script="latin"):
    plugin = cw.create_plugin()
    plugin.set_option("script", script)
    plugin.set_option("repeat", value)
    plugin.start(stream())
    events = []
    for i in range(0, len(audio), 2048):
        events += plugin.feed(audio[i : i + 2048].tobytes(), -80.0)
    return events + plugin.stop()


def calls_of(events):
    return [e["call"] for e in events if e["type"] == "candidate"]


def test_repeat_reads_what_neither_copy_shows(cw):
    found = 0
    for seed, call in enumerate(["JA1XYZ", "JH7QRP", "JR2FKB", "JE6LVW"]):
        audio = repeated(cw, call, call, seed)
        events = play_repeat(cw, audio)
        assert set(calls_of(events)) <= {call}  # 間違った候補は出さない
        found += calls_of(events) == [call]
        # 解読した文字は、オンでもオフでも変わらない
        off = play_repeat(cw, audio, "off")
        assert calls_of(off) == []
        assert text_of(events) == text_of(off)
        assert call not in text_of(off).replace(" ", "")
    assert found >= 3


@pytest.mark.parametrize(
    "text",
    [
        "CQ CQ DE JA1XYZ JA1XWV K",  # 似た別の局
        "JA1XYZ DE JH7QRP K JA1XYZ",  # 1回ずつ
        "UR RST 599 599 QTH TOKYO TOKYO",  # 手がかりの語がない
    ],
)
def test_repeat_gives_up(cw, text):
    audio = keyed(codes_of(cw, text), snr=15)
    assert calls_of(play_repeat(cw, audio)) == []


def test_repeat_is_off_by_default(cw):
    assert cw.create_plugin().options["repeat"]["default"] == "off"
    audio = keyed(codes_of(cw, "CQ DE JA1XYZ JA1XYZ K"), snr=15)
    assert calls_of(play(cw, audio)) == []
    assert calls_of(play_repeat(cw, audio)) == ["JA1XYZ"]


def test_repeat_failure_does_not_stop_decoding(cw, monkeypatch):
    def broken(*_):
        raise ValueError("試験")

    monkeypatch.setattr(cw.repeat, "read_together", broken)
    audio = keyed(codes_of(cw, "CQ DE JA1XYZ JA1XYZ K"), snr=15)
    events = play_repeat(cw, audio)
    assert text_of(events) == "CQ DE JA1XYZ JA1XYZ K"
    assert calls_of(events) == []


# ---------------------------------------------------------------- 局の見分け


def by_station(events):
    """続いている同じ局の文字をまとめた [(局の番号, 文字)]。"""
    out = []
    for e in events:
        if e["type"] == "text":
            if out and out[-1][0] == e["station"]:
                out[-1][1] += e["text"]
            else:
                out.append([e["station"], e["text"]])
    return [(n, text.strip()) for n, text in out if text.strip()]


@pytest.mark.parametrize("other", [515, 460, 620])
def test_stations_are_told_apart_by_tone(cw, other):
    a = keyed(codes_of(cw, "CQ DE JA1ZZZ K"), snr=15, tone=500, tail=0.8)
    b = keyed(codes_of(cw, "JA1ZZZ DE 7K1QQQ K"), snr=15, tone=other, lead=0.5, seed=2)
    c = keyed(codes_of(cw, "R 7K1QQQ DE JA1ZZZ"), snr=15, tone=500, lead=0.5, seed=3)
    events = play(cw, np.concatenate([a, b, c]))
    assert by_station(events) == [
        (1, "CQ DE JA1ZZZ K"),
        (2, "JA1ZZZ DE 7K1QQQ K"),
        (1, "R 7K1QQQ DE JA1ZZZ"),
    ]
    tones = {e["station"]: e["tone_hz"] for e in events if e["type"] == "text"}
    assert tones == {1: pytest.approx(500, abs=2), 2: pytest.approx(other, abs=2)}


@pytest.mark.parametrize(
    "condition",
    [{"snr": 15}, {"snr": 3}, {"wpm": 35, "snr": 6}, {"snr": 12, "fade": 15}],
)
def test_one_station_stays_one(cw, condition):
    events = play(cw, keyed(codes_of(cw, f"{QSO} {QSO}"), jitter=0.12, **condition))
    assert {e["station"] for e in events if e["type"] == "text"} == {1}


def test_station_numbers(cw):
    s = sys.modules["websdr_radio_plugins_cw.stations"].Stations()
    assert s.add(500, 0.5, 1) == 1
    assert s.add(560, 0.06, 1) == 1  # 短点1つだけ、読めたか怪しい文字だけでは決めない
    assert s.add(560, 0.5, 0.3) == 1
    assert s.add(560, 0.5, 1) == 2
    assert s.add(501, 0.06, 1) == 1  # 知っている局には、短い文字でも戻る
    for i in range(40):  # ゆっくりずれても同じ局
        assert s.add(500 + i, 0.5, 1) == 1
    assert [s.add(hz, 0.5, 1) for hz in (700, 750, 800, 850)] == [3, 4, 5, 6]
    assert s.add(900, 0.5, 1) == 2  # 番号が足りなければ、一番長く聞いていない局のものを使う


def test_voiced_mark_waits_only_within_a_station(cw):
    a = keyed(codes_of(cw, "アメカ", "WABUN"), snr=15, tone=500, tail=0.3)
    b = keyed(codes_of(cw, "ヌネ", "WABUN"), snr=15, tone=560, lead=0.3, seed=2)
    assert by_station(play(cw, np.concatenate([a, b]), "wabun")) == [(1, "アメカ"), (2, "ヌネ")]
