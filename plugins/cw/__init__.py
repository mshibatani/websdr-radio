"""CW（モールス）の解読プラグイン。欧文と和文に対応する。"""

from __future__ import annotations

import numpy as np

from .decoder import CwDecoder
from .repeat import FINISH_S, RepeatFinder
from .script import Transcriber

STATUS_SECONDS = 1.0


def _sure(weakest: float) -> float:
    """1文字の中で一番聞き取りにくい短点・長点から、その文字を正しく読めた見込み（0〜1）を求める。

    係数は、正解のわかっている合成信号の約6,900文字に合わせた（docs/specs/plugins-cw.md「文字ごとの確からしさ」）。
    """
    return float(1 / (1 + np.exp(3.39 - 2.30 * np.log(max(1.0, weakest)))))


class CwPlugin:
    title = "CW解読"
    modes = {"cw": True, "usb": False, "lsb": False}
    options = {
        "script": {
            "title": "文字",
            "values": {
                "auto": "欧文・和文を自動判別",
                "latin": "欧文",
                "wabun": "和文",
            },
            "default": "auto",
        },
        "repeat": {
            "title": "候補",
            "values": {"off": "出さない", "on": "繰り返しから出す"},
            "default": "off",
        },
    }

    def __init__(self) -> None:
        self._choice = "auto"
        self._decoder: CwDecoder | None = None
        self._repeat = False
        self._finder: RepeatFinder | None = None
        self._text = Transcriber()
        self._weights = self._text.weights

    def set_option(self, name: str, value: str) -> None:
        if name == "script":
            self._choice = value
            self._text.choose(value)
            self._use_script()
        elif name == "repeat":
            self._repeat = value == "on"
            self._new_finder()

    def _new_finder(self) -> None:
        """前の計算を捨てて、始めからにする。"""
        if self._finder is not None:
            self._finder.close()
        self._finder = RepeatFinder() if self._repeat else None

    def start(self, stream) -> None:
        # 音の高さの範囲。LSB ではパスバンドが負の値になる
        edges = sorted((abs(stream.low_cut), abs(stream.high_cut)))
        low = max(150.0, edges[0] if stream.low_cut * stream.high_cut > 0 else 0)
        self._text = Transcriber(self._choice)
        self._weights = self._text.weights
        self._decoder = CwDecoder(
            stream.sample_rate, low, max(low + 100, edges[1]), self._weights
        )
        self._new_finder()
        self._since_status = 0.0

    def feed(self, pcm: bytes, rssi_dbm: float | None) -> list[dict]:
        assert self._decoder is not None
        audio = np.frombuffer(pcm, "<i2")
        at = self._decoder._samples
        symbols = self._decoder.feed(audio)
        events = self._events(symbols, final=False)
        if self._finder is not None:
            if len(audio):  # 和文の間は、音声だけ残して符号は見ない
                latin = self._text.script == "latin"
                self._finder.add(self._decoder, at, audio, symbols if latin else [])
            events += self._candidates()
        self._since_status += len(audio) / self._decoder.fs
        if self._since_status >= STATUS_SECONDS:
            self._since_status = 0.0
            events.append(self._status())
        return events

    def gap(self) -> list[dict]:
        if self._decoder is None:
            return []
        if self._finder is None:
            return self._events(self._decoder.flush(), final=True)
        events = self._events(self._finder.flush(self._decoder), final=True)
        return events + self._candidates()

    def stop(self) -> list[dict]:
        events = self.gap()
        if self._finder is not None:
            events += self._candidates(FINISH_S)
            self._finder.close()
            self._finder = None
        return events

    def _candidates(self, wait_s: float = 0.0) -> list[dict]:
        """繰り返しから読んだコールサイン。確定した文字とは別に出し、文字は書き換えない（C1）。"""
        return [
            {"type": "candidate", "call": call, "copies": 2}
            for call in self._finder.results(wait_s)
        ]

    def _use_script(self) -> None:
        """今の文字の種類に合わせて、解読器の符号の出やすさを変える。"""
        if self._decoder is not None and self._text.weights != self._weights:
            self._weights = self._text.weights
            self._decoder.set_weights(self._weights)

    def _events(self, symbols, final: bool) -> list[dict]:
        pieces = []
        for s in symbols:
            sure = round(_sure(s.weakest), 2) if s.code else None
            pieces += self._text.add_pieces(s.code, s.gap, s.usual_gap, sure)
        self._use_script()
        if final:
            pieces += self._text.flush_pieces()
        if not pieces:
            return []
        event = {
            "type": "text",
            "text": "".join(text for text, _ in pieces),
            "chars": [[text, sure] for text, sure in pieces],
            "script": self._text.script,
        }
        scores = [sure for _, sure in pieces if sure is not None]
        if scores:
            event["confidence"] = round(float(np.mean(scores)), 2)
        if self._decoder.wpm is not None:
            event["wpm"] = self._decoder.wpm
        if self._decoder.tone_hz is not None:
            event["tone_hz"] = round(self._decoder.tone_hz, 1)
        return [event]

    def _status(self) -> dict:
        d = self._decoder
        snr = None if d.snr_db is None else round(max(-10.0, min(60.0, d.snr_db)))
        note = "和文" if self._text.script == "wabun" else "欧文"
        return {
            "type": "status",
            "wpm": d.wpm,
            "tone_hz": None if d.tone_hz is None else round(d.tone_hz, 1),
            "snr_db": snr,
            "script": self._text.script,
            "note": note if snr is None else f"{note}、信号の強さ {snr} dB",
        }


def create_plugin() -> CwPlugin:
    return CwPlugin()
