# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import contextlib
from dataclasses import dataclass

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from fastvideo.entrypoints.streaming.router.config import RouterConfig
from fastvideo.entrypoints.streaming.router.registry import ReplicaRegistry, run_health_check_loop
from fastvideo.logger import init_logger

logger = init_logger(__name__)


@dataclass
class _RouterState:
    config: RouterConfig
    registry: ReplicaRegistry
    stop_event: asyncio.Event
    health_task: asyncio.Task | None = None


def _to_ws_url(base_url: str) -> str:
    if base_url.startswith("https://"):
        return "wss://" + base_url[8:]
    if base_url.startswith("http://"):
        return "ws://" + base_url[7:]
    return base_url


def _is_expected_close(exc: BaseException) -> bool:
    return isinstance(exc, (asyncio.CancelledError, WebSocketDisconnect)) or type(exc).__name__.startswith(
        "ConnectionClosed"
    )


async def _pump_client_to_backend(client: WebSocket, backend) -> None:
    try:
        while True:
            ev = await client.receive()
            if ev.get("type") == "websocket.disconnect":
                break
            if ev.get("text") is not None:
                await backend.send(ev["text"])
            elif ev.get("bytes") is not None:
                await backend.send(ev["bytes"])
    finally:
        with contextlib.suppress(Exception):
            await backend.close()


async def _pump_backend_to_client(backend, client: WebSocket) -> None:
    try:
        async for payload in backend:
            if isinstance(payload, bytes):
                await client.send_bytes(payload)
            else:
                await client.send_text(payload)
    finally:
        with contextlib.suppress(Exception):
            await client.close()


async def _proxy_ws(client: WebSocket, backend_ws_base: str) -> None:
    try:
        import websockets
    except ImportError as exc:
        raise RuntimeError("router requires the `websockets` package for backend proxying") from exc

    async with websockets.connect(backend_ws_base + "/v1/stream") as backend:
        up = asyncio.create_task(_pump_client_to_backend(client, backend))
        down = asyncio.create_task(_pump_backend_to_client(backend, client))
        try:
            done, _ = await asyncio.wait({up, down}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for t in (up, down):
                if not t.done():
                    t.cancel()
            await asyncio.gather(up, down, return_exceptions=True)
        for t in done:
            err = t.exception()
            if err is not None and not _is_expected_close(err):
                raise err


def build_router_app(config: RouterConfig, *, registry: ReplicaRegistry | None = None) -> FastAPI:
    reg = registry or ReplicaRegistry(config.replicas)
    state = _RouterState(config=config, registry=reg, stop_event=asyncio.Event())

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI):
        state.health_task = asyncio.create_task(
            run_health_check_loop(registry=state.registry, config=state.config, stop_event=state.stop_event)
        )
        try:
            yield
        finally:
            state.stop_event.set()
            if state.health_task is not None:
                with contextlib.suppress(asyncio.CancelledError):
                    await state.health_task

    app = FastAPI(title="FastVideo Streaming Router", lifespan=_lifespan)

    @app.get("/status")
    async def _status() -> JSONResponse:
        return JSONResponse(
            {
                "replicas": [
                    {
                        "url": r.url,
                        "primary": r.primary,
                        "status": r.health.status.value,
                        "last_ok_at": r.health.last_ok_at,
                        "last_latency_ms": r.health.last_latency_ms,
                        "consecutive_failures": r.health.consecutive_failures,
                    }
                    for r in state.registry.all()
                ]
            }
        )

    @app.websocket("/v1/stream")
    async def _stream_proxy(websocket: WebSocket) -> None:
        await websocket.accept()
        target = state.registry.select()
        if target is None:
            await websocket.send_json(
                {
                    "type": "error",
                    "code": "gpu_unavailable",
                    "message": "router: no healthy replica available",
                    "retryable": True,
                }
            )
            await websocket.close(code=1013, reason="no_healthy_replica")
            return
        try:
            await _proxy_ws(websocket, _to_ws_url(target.url))
        except WebSocketDisconnect:
            logger.info("router: client disconnected")
        except Exception as exc:
            logger.exception("router: bridge failed: %s", exc)
            with contextlib.suppress(RuntimeError):
                await websocket.send_json(
                    {
                        "type": "error",
                        "code": "worker_failed",
                        "message": f"router bridge failed: {exc}",
                        "retryable": True,
                    }
                )
            with contextlib.suppress(RuntimeError):
                await websocket.close(code=1011)

    app.state.router_state = state
    return app


def run_router(config: RouterConfig) -> None:
    import uvicorn

    uvicorn.run(build_router_app(config), host=config.host, port=config.port)


__all__ = ["build_router_app", "run_router"]
