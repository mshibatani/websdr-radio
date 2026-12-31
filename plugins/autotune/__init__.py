"""オートチューニング。ボタンを押すと、今の周波数の上（下）にある次の信号へ移る（docs/specs/plugins-autotune.md）。"""

from __future__ import annotations

from typing import Generator

from websdr_radio.plugins import Heard, Probe

from .finder import Signal, audio_levels, find_signals, next_signal

WORDS = {"down": "下", "up": "上"}

# ウォーターフォールがないときは、受信幅を広げて（USB）少しずつ聞いていく
LOW_HZ, HIGH_HZ = 300, 5300  # 一度に聞く幅
OVERLAP_KHZ = 1.0  # 隣と重ねる幅（端にかかった信号を見落とさないため）
LISTEN_S = 2.5  # モールスの語の間や、話の息継ぎに当たっても見落とさない長さ
MAX_LISTENS = 11  # ボタン1回で聞く回数（確かめ直しを含む）。読み捨てる分を入れて約41秒で、サーバーの上限の45秒に収まる
SKIP_KHZ = (
    1.0  # 確かめたら違ったとき、続けて飛ばす幅（声の倍音などを1つずつ確かめないため）
)
SAME_KHZ = {
    "cw": 0.1,
    "usb": 0.6,
    "lsb": 0.6,
    "am": 1.0,
    "nbfm": 1.5,
}  # 確かめるとき、同じ信号とみなす差


class AutoTunePlugin:
    title = "オートチューニング"
    modes = {"cw": False, "usb": False, "lsb": False, "am": False, "nbfm": False}
    buttons = {"down": "▼ 下へ", "up": "上へ ▲"}

    def __init__(self) -> None:
        # 見つからなかったとき、続きから探せるように覚えておく: (ボタン, 周波数, モード, 次に聞く位置)
        self._resume: tuple[str, float, str, float] | None = None

    def scan(self, button: str, stream) -> Generator[Probe, Heard, dict]:
        """ウォーターフォールがないとき。場所をずらしながら短く聞き、信号があったら止まる。"""
        up, now = button == "up", stream.freq_khz
        width = (HIGH_HZ - LOW_HZ) / 1000
        edge = now  # ここから先を聞く（上へなら聞く範囲の下の端、下へなら上の端）
        if self._resume is not None and self._resume[:3] == (button, now, stream.mode):
            edge = self._resume[3]
        elif not up and stream.mode == "usb":
            edge = now + HIGH_HZ / 2000  # USB の声はダイヤルの上に広がる
        elif up and stream.mode == "lsb":
            edge = now - HIGH_HZ / 2000
        elif (
            stream.mode == "cw"
        ):  # 今の局のキークリックを、隣の局と間違えないように、今の局も一緒に聞く
            edge = now + (-0.5 if up else 0.5)
        self._resume = None
        listens = 0
        while listens < MAX_LISTENS:
            low = edge if up else edge - width
            listens += 1
            signals = _signals_in((yield _probe(low)), low, stream)
            passed = now
            while (
                found := next_signal(signals, passed, up, stream.mode, 0.0)
            ) is not None:
                if listens >= MAX_LISTENS:  # 確かめる回数が残っていない。次に押したとき、ここから聞き直す
                    return self._give_up(button, now, stream.mode, edge)
                # 移る前の音が残っていたり、一瞬の雑音だったりしないか、聞く位置を変えて確かめる
                listens += 1
                low_again = found.tune_khz - width / 2 + (0.4 if up else -0.4)
                again = _signals_in((yield _probe(low_again, found.tune_khz)), low_again, stream)
                same = [
                    s
                    for s in again
                    if abs(s.tune_khz - found.tune_khz) <= SAME_KHZ[stream.mode]
                ]
                if same:
                    return _move(max(same, key=lambda s: s.snr_db))
                passed = found.tune_khz + (SKIP_KHZ if up else -SKIP_KHZ)
            edge += (width - OVERLAP_KHZ) * (1 if up else -1)
        return self._give_up(button, now, stream.mode, edge)

    def _give_up(self, button: str, now: float, mode: str, edge: float) -> dict:
        self._resume = (button, now, mode, edge)
        return _stay(
            f"{WORDS[button]}へ {edge:.0f} kHz まで聞きましたが、信号は見つかりませんでした。"
            "もう一度押すと、その先を探します"
        )

    def press(self, button: str, stream, spectrum) -> dict:
        if spectrum is None or len(spectrum.levels) < 3:
            return _stay(
                "ウォーターフォールが届き始めたところです。数秒待ってから押してください"
            )
        signals = find_signals(
            spectrum.levels,
            spectrum.start_khz,
            spectrum.step_khz,
            stream.mode,
            stream.low_cut,
            stream.high_cut,
        )
        found = next_signal(
            signals, stream.freq_khz, button == "up", stream.mode, spectrum.step_khz
        )
        if found is None:
            left = spectrum.start_khz
            edge = (
                left + spectrum.levels.shape[1] * spectrum.step_khz
                if button == "up"
                else left
            )
            return _stay(
                f"{WORDS[button]}（{edge:.0f} kHz まで）に信号が見つかりません。"
                "ウォーターフォールを「広く」すると、もっと遠くまで探せます"
            )
        return _move(found)


def _probe(low_khz: float, checking_khz: float | None = None) -> Probe:
    """low_khz から上を、一度に聞ける幅だけ聞く。"""
    return Probe(
        low_khz - LOW_HZ / 1000,
        "usb",
        LOW_HZ - 100,
        HIGH_HZ + 100,
        LISTEN_S,
        checking_khz,
    )


def _signals_in(heard: Heard, low_khz: float, stream) -> list[Signal]:
    step, levels = audio_levels(heard.audio, heard.sample_rate)
    first, last = round(LOW_HZ / 1000 / step), round(HIGH_HZ / 1000 / step)
    start = low_khz - LOW_HZ / 1000 + (first - 0.5) * step
    return find_signals(
        levels[:, first:last], start, step, stream.mode, stream.low_cut, stream.high_cut
    )


def _move(found: Signal) -> dict:
    return {
        "freq_khz": found.tune_khz,
        "detail": f"{found.tune_khz:.2f} kHz に移りました（雑音より {found.snr_db:.0f} dB 強い信号）",
    }


def _stay(detail: str) -> dict:
    return {"freq_khz": None, "detail": detail}


def create_plugin() -> AutoTunePlugin:
    return AutoTunePlugin()
