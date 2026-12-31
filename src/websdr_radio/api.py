"""REST API と WebSocket の定義。"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.websockets import WebSocketDisconnect, WebSocketState

from . import policy
from .config import Settings
from .favorites import FavoriteStore, receiver_key
from .plugins import (
    InvalidOption,
    ModeNotSupported,
    PluginFailed,
    PluginHost,
    PluginNotFound,
    load_plugins,
)
from .session import Conflict, EndInfo, Listener, NoAudio, NotConnected, SessionManager
from .sources.base import MODES, SourceError, WaterfallFrame
from .sources.kiwi.client import KiwiClient
from .sources.kiwi.directory import (
    DirectoryCache,
    DirectoryUnavailable,
    StatusFetcher,
    filter_receivers,
    http_fetcher,
    http_status_fetcher,
)
from .sources.kiwi.station import kiwi_stations
from .sources.rig import config as rig_config
from .sources.rig.station import RigStation

log = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

Mode = Literal["am", "usb", "lsb", "cw", "nbfm"]
assert set(MODES) == {"am", "usb", "lsb", "cw", "nbfm"}

_SOURCE_ERROR_STATUS = {
    "receiver_busy": 409,
    "receiver_auth_required": 403,
    "receiver_refused": 403,
    "receiver_down": 503,
    "receiver_unreachable": 504,
    "invalid_tuning": 422,
    "waterfall_unavailable": 409,
    "tuning_locked": 409,
}


class StartRequest(BaseModel):
    host: str = Field(min_length=1, max_length=253)
    port: int = Field(8073, ge=1, le=65535)
    freq_khz: float = Field(gt=0, le=30000)
    mode: Mode
    low_cut: int | None = None
    high_cut: int | None = None
    max_minutes: int | None = Field(None, ge=1, le=policy.MAX_MINUTES)


class WaterfallViewRequest(BaseModel):
    zoom: int | None = Field(None, ge=0, le=14)
    center_khz: float | None = Field(None, ge=0, le=30000)
    speed: Literal["1hz", "med", "fast"] | None = None


class TuneRequest(BaseModel):
    freq_khz: float | None = Field(None, gt=0, le=30000)
    mode: Mode | None = None
    low_cut: int | None = None
    high_cut: int | None = None


def create_app(
    settings: Settings | None = None,
    manager: SessionManager | None = None,
    directory: DirectoryCache | None = None,
    status_fetcher: StatusFetcher | None = None,
    favorites: FavoriteStore | None = None,
    plugins: PluginHost | None = None,
) -> FastAPI:
    settings = settings or Settings()
    http = httpx.AsyncClient(follow_redirects=True)
    status_fetcher = status_fetcher or http_status_fetcher(http)
    directory = directory or DirectoryCache(http_fetcher(http, settings.directory_url))
    favorites = favorites or FavoriteStore(settings.data_dir / "favorites.json")
    rig_file = settings.data_dir / rig_config.FILE_NAME
    manager = manager or SessionManager(
        stations=kiwi_stations(
            lambda host, port, waterfall=None: KiwiClient(
                host, port, ident_user=settings.ident_user, waterfall=waterfall
            ),
            status_fetcher,
        ),
        recordings_dir=settings.recordings_dir,
    )
    plugins = plugins or PluginHost(load_plugins(settings.plugins_dir), settings.data_dir)
    manager.observer = plugins

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        # 終了時は受信機との接続をきちんと閉じる
        await manager.shutdown()
        await plugins.close()
        await http.aclose()

    app = FastAPI(title="websdr-radio", lifespan=lifespan)
    app.state.manager = manager
    app.state.directory = directory
    app.state.favorites = favorites

    @app.middleware("http")
    async def touch_on_api(request: Request, call_next):
        # R17: 操作（チューニング・録音・WAV取得など）があれば無人タイマーをリセットする。
        # 状態の取得など読むだけの GET は数えない（画面を開いたままでも無人なら切断するため）
        if _counts_as_activity(request):
            manager.touch()
        return await call_next(request)

    @app.exception_handler(SourceError)
    async def on_source_error(_: Request, exc: SourceError):
        return JSONResponse(
            {"detail": str(exc), "code": exc.code},
            status_code=_SOURCE_ERROR_STATUS.get(exc.code, 502),
        )

    @app.exception_handler(NotConnected)
    async def on_not_connected(_: Request, exc: NotConnected):
        return JSONResponse({"detail": str(exc), "code": "not_connected"}, status_code=409)

    @app.exception_handler(Conflict)
    async def on_conflict(_: Request, exc: Conflict):
        return JSONResponse({"detail": str(exc), "code": "conflict"}, status_code=409)

    @app.exception_handler(PluginNotFound)
    async def on_plugin_not_found(_: Request, exc: PluginNotFound):
        return JSONResponse({"detail": str(exc), "code": "plugin_not_found"}, status_code=404)

    @app.exception_handler(InvalidOption)
    async def on_invalid_option(_: Request, exc: InvalidOption):
        return JSONResponse({"detail": str(exc), "code": "invalid_option"}, status_code=422)

    @app.exception_handler(PluginFailed)
    async def on_plugin_failed(_: Request, exc: PluginFailed):
        return JSONResponse({"detail": str(exc), "code": "plugin_failed"}, status_code=500)

    @app.exception_handler(ModeNotSupported)
    async def on_mode_not_supported(_: Request, exc: ModeNotSupported):
        return JSONResponse({"detail": str(exc), "code": "mode_not_supported"}, status_code=409)

    @app.exception_handler(NoAudio)
    async def on_no_audio(_: Request, exc: NoAudio):
        return JSONResponse({"detail": str(exc), "code": "no_audio"}, status_code=409)

    @app.exception_handler(DirectoryUnavailable)
    async def on_directory(_: Request, exc: DirectoryUnavailable):
        return JSONResponse({"detail": str(exc), "code": "directory_unavailable"}, status_code=503)

    # ------------------------------------------------------------ 受信機

    @app.get("/api/receivers")
    async def list_receivers(
        q: str | None = None,
        available: bool = False,
        starred: bool = False,
        limit: int = Query(100, ge=1, le=1000),
    ):
        listing = await directory.get()
        found = filter_receivers(listing.receivers, q, available)
        if starred:
            found = [r for r in found if favorites.get(r.host, r.port)]
        # ⭐（接続できた受信機）を先頭に。それぞれの中は今までどおり空きの多い順
        found.sort(key=lambda r: favorites.get(r.host, r.port) is None)
        return {
            "fetched_at": listing.fetched_at.isoformat(),
            "stale": listing.stale,
            "total": len(found),
            "receivers": [_with_star(r.to_dict(), favorites) for r in found[:limit]],
        }

    @app.get("/api/receivers/status")
    async def receiver_status(host: str, port: int = Query(8073, ge=1, le=65535)):
        try:
            status = await status_fetcher(host, port)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(504, f"受信機の状況を取得できませんでした: {e}") from e
        return status.to_dict()

    @app.get("/api/favorites")
    async def list_favorites():
        return {"favorites": [f.to_dict() for f in favorites.list()]}

    @app.put("/api/favorites")
    async def add_favorite(req: FavoriteRequest):
        info = await _find_receiver(directory, req.host, req.port)
        name = req.name or (info.name if info else "")
        location = info.location if info else ""
        return favorites.add(req.host, req.port, name, location).to_dict()

    @app.delete("/api/favorites")
    async def remove_favorite(host: str, port: int = Query(8073, ge=1, le=65535)):
        if not favorites.remove(host, port):
            raise HTTPException(404, "⭐の付いていない受信機です")
        return {"removed": True}

    # ------------------------------------------------------------ 接続

    @app.post("/api/session")
    async def start_session(req: StartRequest):
        status = await manager.start(
            req.host, req.port, req.freq_khz, req.mode, req.low_cut, req.high_cut, req.max_minutes
        )
        # 接続できた受信機に⭐を付けて覚えておく
        name, location = status["receiver"].get("name") or "", ""
        info = await _find_receiver(directory, req.host, req.port)
        if info is not None:
            name, location = name or info.name, info.location
            manager.set_waterfall_slots(info.wf_chans)
            status = manager.status()
        try:
            favorites.record_connected(req.host, req.port, name, location)
        except OSError:
            log.exception("⭐の記録を保存できませんでした")
        return status

    # ------------------------------------------------------------ 自分の無線機

    @app.get("/api/rig")
    async def get_rig():
        """自分の無線機が設定してあるか。ユーザー名とパスワードは返さない。"""
        try:
            config = rig_config.load(rig_file)
        except rig_config.RigConfigError as e:
            return {"configured": False, "detail": str(e)}
        return {"configured": config is not None, "detail": None}

    @app.post("/api/rig/session")
    async def start_rig_session():
        """自分の無線機につなぐ。周波数とモードは、無線機の今の設定に従う。"""
        try:
            config = rig_config.load(rig_file)
        except rig_config.RigConfigError as e:
            raise HTTPException(409, str(e)) from e
        if config is None:
            raise HTTPException(
                409, "無線機の設定がありません。`uv run python -m websdr_radio --setup-rig` で設定してください"
            )
        return await manager.start_station(RigStation(config))

    @app.get("/api/session")
    async def get_session():
        return manager.status()

    @app.patch("/api/session")
    async def tune_session(req: TuneRequest):
        return await manager.tune(req.freq_khz, req.mode, req.low_cut, req.high_cut)

    @app.post("/api/session/still-listening")
    async def still_listening():
        # 受信機の「あと1分」警告に、人がボタンで答えたときだけ呼ぶ（自動で呼ばない）
        return await manager.ack_inactivity()

    @app.delete("/api/session")
    async def stop_session():
        return await manager.stop()

    # ------------------------------------------------------------ 音声

    @app.get("/api/audio/snapshot")
    async def snapshot(seconds: float = Query(10, ge=1, le=60)):
        return Response(manager.snapshot(seconds), media_type="audio/wav")

    @app.websocket("/api/audio")
    async def audio_ws(ws: WebSocket):
        await ws.accept()
        try:
            listener = manager.add_listener()
        except NotConnected as e:
            await ws.send_json({"type": "error", "detail": str(e)})
            await ws.close(code=4409)
            return
        await ws.send_json(
            {
                "type": "meta",
                "format": "s16le",
                "channels": 1,
                "sample_rate": manager.sample_rate,
            }
        )
        watcher = asyncio.create_task(_watch_disconnect(ws, listener))
        try:
            while True:
                item = await listener.queue.get()
                if Listener.is_closed_marker(item):
                    break
                if isinstance(item, EndInfo):
                    await ws.send_json({"type": "end", **item.to_dict()})
                    await ws.close()
                    break
                if item.rssi_dbm is not None:
                    # 直後の音声と同じ時点のSメーター値。画面ではその音声を鳴らす瞬間に針を動かす
                    await ws.send_text(f'{{"type":"s","rssi_dbm":{item.rssi_dbm:.1f}}}')
                await ws.send_bytes(item.pcm)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            watcher.cancel()
            manager.remove_listener(listener)
            if ws.client_state == WebSocketState.CONNECTED:
                with contextlib.suppress(Exception):
                    await ws.close()

    # ------------------------------------------------------------ ウォーターフォール

    @app.get("/api/waterfall")
    async def get_waterfall():
        return manager.waterfall_status()

    @app.patch("/api/waterfall")
    async def set_waterfall(req: WaterfallViewRequest):
        return await manager.set_waterfall_view(req.zoom, req.center_khz, req.speed)

    @app.post("/api/waterfall/retry")
    async def retry_waterfall():
        # 枠が埋まっていて表示できなかったウォーターフォールを、もう一度取りに行く
        return manager.retry_waterfall()

    @app.get("/api/waterfall/peaks")
    async def waterfall_peaks(
        min_snr_db: float = Query(10, ge=0, le=60),
        limit: int = Query(20, ge=1, le=200),
    ):
        return manager.waterfall_peaks(min_snr_db, limit)

    @app.websocket("/api/waterfall")
    async def waterfall_ws(ws: WebSocket):
        """ウォーターフォールの配信。開いている間だけ受信機のウォーターフォール枠を使う。

        テキスト: {"type":"mode", ...}（方式・表示範囲が変わったとき）、{"type":"line", ...}
        （次のバイナリ行の周波数範囲が変わったとき）、{"type":"end", ...}
        バイナリ: 1行分の各ビンの値（dBm + 255、0〜255）
        """
        await ws.accept()
        try:
            listener = await manager.open_waterfall()
        except NotConnected as e:
            await ws.send_json({"type": "error", "detail": str(e)})
            await ws.close(code=4409)
            return
        watcher = asyncio.create_task(_watch_disconnect(ws, listener))
        last_range: tuple[float, float, int] | None = None
        try:
            while True:
                item = await listener.queue.get()
                if Listener.is_closed_marker(item):
                    break
                if isinstance(item, EndInfo):
                    await ws.send_json({"type": "end", **item.to_dict()})
                    await ws.close()
                    break
                if isinstance(item, WaterfallFrame):
                    rng = (item.start_khz, item.span_khz, len(item.bins))
                    if rng != last_range:
                        last_range = rng
                        await ws.send_json(
                            {"type": "line", "start_khz": rng[0], "span_khz": rng[1], "bins": rng[2]}
                        )
                    await ws.send_bytes(item.bins)
                elif isinstance(item, dict):
                    last_range = None
                    await ws.send_json(item)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            watcher.cancel()
            manager.close_waterfall(listener)
            if ws.client_state == WebSocketState.CONNECTED:
                with contextlib.suppress(Exception):
                    await ws.close()

    # ------------------------------------------------------------ 解析プラグイン

    @app.get("/api/plugins")
    async def list_plugins():
        return {"plugins": plugins.states()}

    @app.patch("/api/plugins/{name}")
    async def configure_plugin(name: str, req: PluginRequest):
        return plugins.configure(name, req.enabled, req.save, req.options)

    @app.post("/api/plugins/{name}/buttons/{button}")
    async def press_plugin_button(name: str, button: str):
        """人がボタンを押した。プラグインが周波数を答えたら同調する。信号を探すときは、答えまで数十秒かかる。"""
        answer = await plugins.press(name, button, manager)
        freq = answer["freq_khz"]
        if freq is None:
            manager.touch()
            session = manager.status()
        else:
            session = await manager.tune(freq_khz=freq)
        return {"moved": freq is not None, "detail": answer["detail"], "session": session}

    @app.post("/api/scan/stop")
    async def stop_scan():
        """ボタンで始めた信号探しを途中で止め、元の周波数に戻す。"""
        return {"stopped": manager.stop_scan()}

    @app.get("/api/plugins/{name}/results")
    async def plugin_results(
        name: str, since: int = Query(0, ge=0), limit: int = Query(200, ge=1, le=1000)
    ):
        return {"results": plugins.results(name, since, limit)}

    @app.websocket("/api/plugins/{name}/events")
    async def plugin_events(ws: WebSocket, name: str, since: int | None = None):
        """解析の結果をリアルタイムに送る。since を付けると、それより後の結果から送る。"""
        await ws.accept()
        try:
            if not manager.connected:
                raise NotConnected("受信機に接続していません")
            listener = plugins.add_listener(name, since)
        except (NotConnected, PluginNotFound) as e:
            await ws.send_json({"type": "error", "detail": str(e)})
            await ws.close(code=4409 if isinstance(e, NotConnected) else 4404)
            return
        manager.touch()
        watcher = asyncio.create_task(_watch_disconnect(ws, listener))
        try:
            while True:
                item = await listener.queue.get()
                if Listener.is_closed_marker(item):
                    break
                await ws.send_json(item)
                if item["type"] == "end":
                    await ws.close()
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            watcher.cancel()
            plugins.remove_listener(name, listener)
            manager.touch()  # 最後の人が去った時点から無人の2分を数える
            if ws.client_state == WebSocketState.CONNECTED:
                with contextlib.suppress(Exception):
                    await ws.close()

    # ------------------------------------------------------------ 録音

    @app.post("/api/recordings")
    async def start_recording():
        return manager.start_recording()

    @app.post("/api/recordings/stop")
    async def stop_recording():
        return manager.stop_recording()

    @app.get("/api/recordings")
    async def list_recordings():
        return {"recordings": manager.list_recordings()}

    @app.get("/api/recordings/{name}")
    async def download_recording(name: str):
        path = manager.recording_path(name)
        if path is None:
            raise HTTPException(404, "録音が見つかりません")
        return FileResponse(path, media_type="audio/wav", filename=name)

    # ------------------------------------------------------------ 簡易UI

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


class PluginRequest(BaseModel):
    enabled: bool | None = None
    save: bool | None = None
    options: dict[str, str] | None = None


class FavoriteRequest(BaseModel):
    host: str = Field(min_length=1, max_length=253)
    port: int = Field(8073, ge=1, le=65535)
    name: str = Field("", max_length=200)


def _with_star(d: dict, favorites: FavoriteStore) -> dict:
    fav = favorites.get(d["host"], d["port"])
    d["starred"] = fav is not None
    d["last_connected_at"] = fav.last_connected_at if fav else None
    d["connect_count"] = fav.connect_count if fav else 0
    return d


async def _find_receiver(directory: DirectoryCache, host: str, port: int):
    """公開一覧から受信機を探す（取得済みの一覧を使う。取れなければ None）。"""
    try:
        listing = await directory.get()
    except Exception:  # noqa: BLE001
        return None
    key = receiver_key(host, port)
    return next((r for r in listing.receivers if receiver_key(r.host, r.port) == key), None)


def _counts_as_activity(request: Request) -> bool:
    path = request.url.path
    if not path.startswith("/api/"):
        return False
    return request.method != "GET" or path == "/api/audio/snapshot"


async def _watch_disconnect(ws: WebSocket, listener: Listener) -> None:
    """聴取者が去ったことを、音声が流れていなくても検知する。"""
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                break
    except Exception:  # noqa: BLE001
        pass
    listener.close()
