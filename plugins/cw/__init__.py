"""CW（モールス）の解読プラグイン。欧文と和文に対応する。"""

from __future__ import annotations

import numpy as np

from .decoder import CwDecoder
from .script import Transcriber

STATUS_SECONDS = 1.0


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
        }
    }

    def __init__(self) -> None:
        self._choice = "auto"
        self._decoder: CwDecoder | None = None
        self._text = Transcriber()
        self._weights = self._text.weights

    def set_option(self, name: str, value: str) -> None:
        if name == "script":
            self._choice = value
            self._text.choose(value)
            self._use_script()

    def start(self, stream) -> None:
        # 音の高さの範囲。LSB ではパスバンドが負の値になる
        edges = sorted((abs(stream.low_cut), abs(stream.high_cut)))
        low = max(150.0, edges[0] if stream.low_cut * stream.high_cut > 0 else 0)
        self._text = Transcriber(self._choice)
        self._weights = self._text.weights
        self._decoder = CwDecoder(
            stream.sample_rate, low, max(low + 100, edges[1]), self._weights
        )
        self._since_status = 0.0

    def feed(self, pcm: bytes, rssi_dbm: float | None) -> list[dict]:
        assert self._decoder is not None
        audio = np.frombuffer(pcm, "<i2")
        events = self._events(self._decoder.feed(audio), final=False)
        self._since_status += len(audio) / self._decoder.fs
        if self._since_status >= STATUS_SECONDS:
            self._since_status = 0.0
            events.append(self._status())
        return events

    def gap(self) -> list[dict]:
        return self._events(self._decoder.flush(), final=True) if self._decoder else []

    def stop(self) -> list[dict]:
        return self.gap()

    def _use_script(self) -> None:
        """今の文字の種類に合わせて、解読器の符号の出やすさを変える。"""
        if self._decoder is not None and self._text.weights != self._weights:
            self._weights = self._text.weights
            self._decoder.set_weights(self._weights)

    def _events(self, symbols, final: bool) -> list[dict]:
        text = "".join(self._text.add(s.code, s.gap, s.usual_gap) for s in symbols)
        self._use_script()
        if final:
            text += self._text.flush()
        if not text:
            return []
        scores = [s.evidence for s in symbols if s.code]
        event = {"type": "text", "text": text, "script": self._text.script}
        if scores:
            # 確からしさ 6（出力する下限）で 0、強い信号で 1 に近づく
            event["confidence"] = round(
                float(1 - np.exp(-max(0.0, np.mean(scores) - 6) / 20)), 2
            )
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
