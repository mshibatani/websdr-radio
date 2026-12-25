"""解析プラグインの読み込みと実行（docs/specs/plugins-cw.md）。

プラグインは受信中の音声とSメーター値を受け取り、結果をイベント（dict）で返す。受信機を操作する手段は渡さない（P3）。
解析はプラグインごとのスレッドで動かし、音声の配信を遅らせない（P4）。

プラグインの作り方: `plugins/<name>/__init__.py` に、`Plugin` の形のものを返す `create_plugin()` を置く。
"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import re
import sys
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping, Protocol

from .session import EndInfo, Listener, utcnow
from .sources.base import AudioFrame, TuneParams

log = logging.getLogger(__name__)

# 解析が追いつかないとき、これだけ溜まったら捨てる（1つ約43ミリ秒なので約10秒分）
MAX_PENDING_FRAMES = 240
# 直近の結果として覚えておくイベントの数
HISTORY = 1000
# 保存するファイルの1行の長さの目安
LINE_CHARS = 60

_NAME = re.compile(r"^[a-z0-9][a-z0-9_\-]*$")


@dataclass(frozen=True)
class StreamInfo:
    """プラグインに渡す受信の条件。読み取り専用で、受信機を操作する手段は持たせない（P3）。"""

    sample_rate: float
    freq_khz: float  # 画面に出ている周波数（CW では信号の周波数）
    carrier_khz: float  # ダイヤル周波数。音の高さ（Hz）を足すと電波の周波数になる（USB / CW）
    mode: str
    low_cut: int
    high_cut: int

    @classmethod
    def of(cls, params: TuneParams, sample_rate: float) -> "StreamInfo":
        return cls(
            sample_rate, params.freq_khz, params.carrier_khz, params.mode, params.low_cut, params.high_cut
        )


class Plugin(Protocol):
    """解析プラグイン。start 〜 stop はすべて同じスレッドから順に呼ばれる。

    イベントは {"type": ..., ...} の dict。type の意味:
      "text"   確定した文字 {"text": str, ...}。履歴に残り、保存の対象になる
      "status" 今の状態（推定速度など）。最新のものだけを覚え、履歴に残さない
      ほか     履歴に残す。"start" "gap" "end" "state" "error" はサーバーが使うので返さないこと
    """

    title: str  # 画面に出す名前
    modes: Mapping[str, bool]  # 対応するモード → 自動で動かすか（D1）
    # 任意: 画面と API から選べる設定。名前 → {"title": 見出し, "values": {値: 表示名}, "default": 値}
    # これを持つプラグインは set_option(name, value) も持つこと。start の前と、変えられたときに呼ばれる
    # options: Mapping[str, dict]

    def start(self, stream: StreamInfo) -> None:
        """新しい受信が始まった。前の状態はすべて捨てる。"""

    def feed(self, pcm: bytes, rssi_dbm: float | None) -> list[dict]:
        """音声のかたまり（16bit LE モノラル）と、同じ時点のSメーター値。"""

    def gap(self) -> list[dict]:
        """音声が途切れた（長さはわからない）。受信の条件は変わらない。"""

    def stop(self) -> list[dict]:
        """受信が終わった。溜まっている分を確定して返す。"""


class PluginNotFound(Exception):
    """その名前のプラグインがない。"""


class InvalidOption(Exception):
    """プラグインにない設定、または選べない値。"""


class ModeNotSupported(Exception):
    """プラグインが今のモードに対応していない。"""


def load_plugins(directory: Path) -> dict[str, Plugin | str]:
    """フォルダを順に読み込む（P1）。名前 → プラグイン、読み込めなければ理由の文字列（P5）。"""
    found: dict[str, Plugin | str] = {}
    if not directory.is_dir():
        return found
    for folder in sorted(directory.iterdir()):
        init = folder / "__init__.py"
        if not init.is_file() or not _NAME.match(folder.name):
            continue
        module_name = f"internet_radio_plugins_{folder.name.replace('-', '_')}"
        # 前に読み込んだものが残っていると、分割したファイルだけ古いままになる
        for old in [m for m in sys.modules if m == module_name or m.startswith(module_name + ".")]:
            del sys.modules[old]
        try:
            spec = importlib.util.spec_from_file_location(
                module_name, init, submodule_search_locations=[str(folder)]
            )
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module  # プラグインの中の相対 import のため
            spec.loader.exec_module(module)
            found[folder.name] = module.create_plugin()
            log.info("プラグインを読み込みました: %s", folder.name)
        except Exception as e:  # noqa: BLE001
            sys.modules.pop(module_name, None)
            log.exception("プラグインを読み込めませんでした: %s", folder.name)
            found[folder.name] = f"読み込めませんでした: {e}"
    return found


# ---------------------------------------------------------------- 保存


class TextSaver:
    """確定した文字を、日付ごとのファイルに時刻・受信機・周波数付きで書く（O3）。"""

    def __init__(self, directory: Path, clock: Callable[[], datetime]) -> None:
        self._dir = directory
        self._clock = clock
        self._header: str | None = None
        self._header_written_to: Path | None = None
        self._line = ""
        self._line_at: datetime | None = None

    def begin(self, label: str) -> None:
        """新しい受信。次に書くときに見出しを付ける。"""
        self.flush()
        self._header = label
        self._header_written_to = None

    def write(self, text: str) -> None:
        if self._line_at is None:
            text = text.lstrip()
            if not text:
                return
            self._line_at = self._clock().astimezone()
        self._line += text
        if "\n" in text or (len(self._line) >= LINE_CHARS and self._line[-1:].isspace()):
            self.flush()

    def flush(self) -> None:
        line, at = " ".join(self._line.split()), self._line_at
        self._line, self._line_at = "", None
        if not line or at is None:
            return
        path = self._dir / f"{at:%Y-%m-%d}.txt"
        self._dir.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            if self._header is not None and self._header_written_to != path:
                f.write(f"# {at:%Y-%m-%d %H:%M:%S} {self._header}\n")
                self._header_written_to = path
            f.write(f"{at:%H:%M:%S} {line}\n")


# ---------------------------------------------------------------- 実行


@dataclass
class _Stream:
    """今の受信。gen は接続ごとに増える番号で、前の接続の遅れてきた終わりの合図を見分けるのに使う。"""

    gen: int
    info: StreamInfo
    label: str  # 受信機（host:port）

    def describe(self) -> dict:
        return {"receiver": self.label, "freq_khz": self.info.freq_khz, "mode": self.info.mode}


class _Runner:
    """1つのプラグインを、専用のスレッドで動かす。

    スレッドの外から呼ぶもの（activate / feed / ...）は、合図をキューに積むだけですぐ戻る。
    結果は emit で返す（スレッドの中から呼ばれる）。
    """

    def __init__(self, name: str, plugin: Plugin, emit: Callable[["_Runner", int, dict], None]) -> None:
        self.name = name
        self._plugin = plugin
        self._emit = emit
        self._cond = threading.Condition()
        self._items: deque[tuple] = deque()
        self._pending_frames = 0
        self._closing = False
        self._thread: threading.Thread | None = None

    def begin(self, stream: _Stream, options: Mapping[str, str]) -> None:
        self._put(("start", stream, dict(options)))

    def set_option(self, name: str, value: str) -> None:
        self._put(("option", name, value))

    def feed(self, frame: AudioFrame) -> None:
        with self._cond:
            if self._pending_frames >= MAX_PENDING_FRAMES:
                # P4: 追いつかない。溜まった音声を捨て、途切れたことを知らせる（開始・終了の合図は残す）
                log.warning("プラグイン %s の解析が追いつかないため、音声を捨てました", self.name)
                self._items = deque(i for i in self._items if i[0] != "feed")
                self._items.append(("gap",))
                self._pending_frames = 0
            self._items.append(("feed", frame))
            self._pending_frames += 1
            self._cond.notify()

    def gap(self) -> None:
        self._put(("gap",))

    def finish(self) -> None:
        self._put(("stop",))

    def end(self, gen: int, event: dict) -> None:
        """溜まっている分の結果を出し終えてから、終わりのイベントを出す（X3）。"""
        self._put(("end", gen, event))

    def close(self) -> None:
        with self._cond:
            self._closing = True
            self._cond.notify()

    def join(self, timeout: float) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def _put(self, item: tuple) -> None:
        with self._cond:
            if self._thread is None:  # P6: 一度も使わないプラグインにはスレッドを作らない
                self._thread = threading.Thread(target=self._run, name=f"plugin-{self.name}", daemon=True)
                self._thread.start()
            self._items.append(item)
            self._cond.notify()

    def _run(self) -> None:
        stream: _Stream | None = None  # None の間は音声を渡さない（止めている、または例外を出した）
        while True:
            with self._cond:
                while not self._items and not self._closing:
                    self._cond.wait()
                if not self._items:
                    return
                item = self._items.popleft()
                if item[0] == "feed":
                    self._pending_frames -= 1
            kind = item[0]
            if kind == "end":
                self._emit(self, item[1], item[2])
                continue
            try:
                if kind == "start":
                    stream = item[1]
                    for name, value in item[2].items():
                        self._plugin.set_option(name, value)
                    self._plugin.start(stream.info)
                    events = [{"type": "start", **stream.describe()}]
                elif stream is None:
                    continue
                elif kind == "option":
                    self._plugin.set_option(item[1], item[2])
                    events = []
                elif kind == "feed":
                    events = self._plugin.feed(item[1].pcm, item[1].rssi_dbm)
                elif kind == "gap":
                    events = [*(self._plugin.gap() or ()), {"type": "gap"}]
                else:  # stop
                    gen, stopping, stream = stream.gen, True, None
                    events = self._plugin.stop()
                    for event in events or ():
                        self._emit(self, gen, event)
                    continue
                for event in events or ():
                    self._emit(self, stream.gen, event)
            except Exception as e:  # noqa: BLE001 — P5: 受信と他のプラグインは続ける
                log.exception("プラグイン %s でエラーが起きたため止めます", self.name)
                gen = stream.gen if stream is not None else 0
                stream = None
                self._emit(self, gen, {"type": "error", "detail": f"{type(e).__name__}: {e}"})


@dataclass
class _Entry:
    name: str
    title: str
    modes: dict[str, bool]
    runner: _Runner | None
    saver: TextSaver
    options: dict[str, dict] = field(default_factory=dict)  # 選べる設定
    values: dict[str, str] = field(default_factory=dict)  # 今の設定
    error: str | None = None
    choices: dict[str, bool] = field(default_factory=dict)  # モードごとに人が選んだオン・オフ
    active: bool = False
    save: bool = False
    save_error: str | None = None
    status: dict | None = None  # 最新の "status" イベント
    history: deque[dict] = field(default_factory=lambda: deque(maxlen=HISTORY))
    listeners: dict[Listener, int] = field(default_factory=dict)  # 受け取る人 → 接続の番号

    def enabled(self, mode: str) -> bool:
        return self.choices.get(mode, self.modes.get(mode, False))


class PluginHost:
    """プラグインに受信の流れを渡し、結果を配る。SessionManager の observer として使う。

    メソッドはすべてイベントループのスレッドから呼ぶ。
    """

    def __init__(
        self,
        plugins: Mapping[str, Plugin | str],
        data_dir: Path,
        clock: Callable[[], datetime] = utcnow,
    ) -> None:
        self._clock = clock
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stream: _Stream | None = None
        self._gen = 0
        self._last_id = 0
        self._entries: dict[str, _Entry] = {}
        for name, plugin in plugins.items():
            saver = TextSaver(data_dir / name, clock)
            if isinstance(plugin, str):
                self._entries[name] = _Entry(name, name, {}, None, saver, error=plugin)
            else:
                self._entries[name] = _Entry(
                    name, plugin.title, dict(plugin.modes), _Runner(name, plugin, self._emit), saver
                )
                options = dict(getattr(plugin, "options", {}))
                self._entries[name].options = options
                self._entries[name].values = {k: o["default"] for k, o in options.items()}

    # ------------------------------------------------------------ 受信の流れ（SessionManager から）

    def on_start(self, params: TuneParams, sample_rate: float, label: str) -> None:
        self._loop = asyncio.get_running_loop()
        self._gen += 1
        self._stream = _Stream(self._gen, StreamInfo.of(params, sample_rate), label)
        for entry in self._entries.values():
            self._sync(entry, restart=True)

    def on_tune(self, params: TuneParams, sample_rate: float) -> None:
        """C4: 周波数・モードが変わったら、それまでを区切って新しく始める。"""
        if self._stream is None:
            return
        self._stream = _Stream(self._stream.gen, StreamInfo.of(params, sample_rate), self._stream.label)
        for entry in self._entries.values():
            self._sync(entry, restart=True)

    def on_frame(self, frame: AudioFrame) -> None:
        for entry in self._entries.values():
            if entry.active and entry.runner is not None:
                entry.runner.feed(frame)

    def on_gap(self) -> None:
        for entry in self._entries.values():
            if entry.active and entry.runner is not None:
                entry.runner.gap()

    def on_end(self, info: EndInfo) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        event = {"type": "end", **info.to_dict()}
        for entry in self._entries.values():
            if entry.active and entry.runner is not None:
                entry.active = False
                entry.status = None
                entry.runner.finish()
                entry.runner.end(stream.gen, event)
            else:
                self._deliver(entry, stream.gen, event)

    def watchers(self) -> int:
        """D2: 動いているプラグインの結果を受け取っている人の数（無人かどうかの判定に使う）。"""
        return sum(len(e.listeners) for e in self._entries.values() if e.active)

    async def close(self) -> None:
        runners = [e.runner for e in self._entries.values() if e.runner is not None]
        for runner in runners:
            runner.close()
        for runner in runners:
            await asyncio.to_thread(runner.join, 2.0)
        await asyncio.sleep(0)  # スレッドが最後に返した結果を配り終える
        for entry in self._entries.values():
            self._save(entry, entry.saver.flush)

    # ------------------------------------------------------------ 操作（API から）

    def states(self) -> list[dict]:
        return [self._state(e) for e in self._entries.values()]

    def configure(
        self,
        name: str,
        enabled: bool | None = None,
        save: bool | None = None,
        options: Mapping[str, str] | None = None,
    ) -> dict:
        """オン・オフ（今のモードについて）、ファイルに保存するか、プラグインごとの設定を変える。"""
        entry = self._entry(name)
        for key, value in (options or {}).items():
            if key not in entry.options or value not in entry.options[key]["values"]:
                raise InvalidOption(f"{entry.title}にない設定です: {key}={value}")
        if enabled is not None:
            if self._stream is None:
                raise ModeNotSupported("受信中に切り替えてください（モードごとに切り替わります）")
            mode = self._stream.info.mode
            if mode not in entry.modes:
                raise ModeNotSupported(f"{entry.title}は {mode.upper()} モードでは使えません")
            entry.choices[mode] = enabled
            if enabled and entry.runner is not None:
                entry.error = None  # 例外で止まったものは、入れ直せばもう一度試す
            self._sync(entry, restart=False)
        for key, value in (options or {}).items():
            entry.values[key] = value
            if entry.active and entry.runner is not None:
                entry.runner.set_option(key, value)
        if options:
            self._push_state(entry)
        if save is not None:
            if entry.save and not save:
                self._save(entry, entry.saver.flush)
            entry.save = save
            entry.save_error = None
            self._push_state(entry)
        return self._state(entry)

    def results(self, name: str, since: int = 0, limit: int = HISTORY) -> list[dict]:
        entry = self._entry(name)
        if since > self._last_id:
            since = 0  # サーバーが再起動して番号が振り直された
        return [e for e in entry.history if e["id"] > since][-limit:]

    def add_listener(self, name: str, since: int | None = None) -> Listener:
        """結果をリアルタイムに受け取る。最初に今の状態と、since より後の結果を渡す。"""
        entry = self._entry(name)
        backlog = [] if since is None else self.results(name, since)
        listener = Listener(maxsize=len(backlog) + 256)
        listener.push(self._state_event(entry))
        for event in backlog:
            listener.push(event)
        if entry.status is not None:
            listener.push(entry.status)
        entry.listeners[listener] = self._gen
        return listener

    def remove_listener(self, name: str, listener: Listener) -> None:
        self._entry(name).listeners.pop(listener, None)

    # ------------------------------------------------------------ 中の処理

    def _entry(self, name: str) -> _Entry:
        try:
            return self._entries[name]
        except KeyError:
            raise PluginNotFound(f"プラグインがありません: {name}") from None

    def _sync(self, entry: _Entry, restart: bool) -> None:
        """今の受信とスイッチに合わせて、動かす・止める・始め直す。"""
        runner = entry.runner
        if runner is None:
            return
        stream = self._stream
        want = stream is not None and entry.error is None and entry.enabled(stream.info.mode)
        was = entry.active
        entry.active = want
        if was and (restart or not want):
            runner.finish()
        if want and (restart or not was):
            assert stream is not None
            runner.begin(stream, entry.values)
        if not want:
            entry.status = None
        self._push_state(entry)

    def _state(self, entry: _Entry) -> dict:
        mode = self._stream.info.mode if self._stream is not None else None
        return {
            "name": entry.name,
            "title": entry.title,
            "modes": entry.modes,
            "supported": mode in entry.modes,  # 今のモードで使えるか
            "enabled": mode is not None and entry.enabled(mode),
            "active": entry.active,
            "options": {k: {**o, "value": entry.values[k]} for k, o in entry.options.items()},
            "error": entry.error,
            "save": entry.save,
            "save_error": entry.save_error,
            "listeners": len(entry.listeners),
        }

    def _state_event(self, entry: _Entry) -> dict:
        return {"type": "state", **self._state(entry)}

    def _push_state(self, entry: _Entry) -> None:
        event = self._state_event(entry)
        for listener in entry.listeners:
            listener.push(event)

    def _emit(self, runner: _Runner, gen: int, event: dict) -> None:
        """プラグインのスレッドから呼ばれる。結果をイベントループに渡す。"""
        loop = self._loop
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(self._deliver, self._entries[runner.name], gen, event)
        except RuntimeError:  # ループはもう閉じている（サーバーの終了中）
            pass

    def _deliver(self, entry: _Entry, gen: int, event: dict) -> None:
        kind = event.get("type")
        event = {"at": self._clock().isoformat(), **event}
        if kind == "status":
            if entry.active:
                entry.status = event
        else:
            self._last_id += 1
            event = {"id": self._last_id, **event}
            entry.history.append(event)

        if kind == "error":
            entry.error = event["detail"]
            entry.active = False
            entry.status = None
        elif kind == "start":
            entry.status = None
            label = f"{event['receiver']} {event['freq_khz']:.3f} kHz {event['mode'].upper()}"
            self._save(entry, lambda: entry.saver.begin(label), always=True)
        elif kind == "text" and entry.save:
            self._save(entry, lambda: entry.saver.write(event["text"]))
        elif kind == "end":
            self._save(entry, entry.saver.flush)

        for listener, joined in list(entry.listeners.items()):
            if kind == "end" and joined != gen:
                continue  # 前の接続の終わり。もう次の接続で受け取っている人には渡さない
            listener.push(event)
            if kind == "end":
                entry.listeners.pop(listener, None)
        if kind == "error":
            self._push_state(entry)

    def _save(self, entry: _Entry, action: Callable[[], None], always: bool = False) -> None:
        """X4: ファイルに書けなくても、保存を止めるだけで、画面と API への出力は続ける。"""
        if not entry.save and not always:
            return
        try:
            action()
        except OSError as e:
            log.exception("プラグイン %s の結果を保存できませんでした", entry.name)
            entry.save = False
            entry.save_error = f"保存できませんでした: {e}"
            self._push_state(entry)
