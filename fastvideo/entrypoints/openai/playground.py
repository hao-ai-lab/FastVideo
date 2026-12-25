# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse

from fastvideo.api.compat import explicit_request_updates
from fastvideo.entrypoints.openai.state import get_default_request, get_served_model_name, get_server_args
from fastvideo.registry import get_preset_selection

ASSETS = Path(__file__).with_name("static")
HEADERS = {
    "Cache-Control":
    "no-store",
    "X-Content-Type-Options":
    "nosniff",
    "Content-Security-Policy":
    ("default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
     "media-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
}


def require_h3() -> None:
    args = get_server_args()
    _, family = get_preset_selection(args.model_path)
    ov = getattr(args, "override_pipeline_cls_name", None)
    if family != "minimax_h3" or (ov and ov != "MiniMaxH3ModularPipeline"):
        raise HTTPException(404, "The playground requires an H3 text-to-video/audio server.")


router = APIRouter(prefix="/playground", dependencies=[Depends(require_h3)], include_in_schema=False)


@router.get("/")
async def playground() -> FileResponse:
    return FileResponse(ASSETS / "playground.html", headers=HEADERS)


@router.get("/config")
async def playground_config(raw_request: Request) -> dict:
    req = get_default_request()
    vals = explicit_request_updates(req) if req is not None else {}
    return {
        "model": get_served_model_name(),
        "runtime": raw_request.app.state.runtime,
        "defaults": {
            k: vals.get(k)
            for k in ("width", "height", "num_frames", "fps", "seed")
        },
    }


@router.get("/{asset}")
async def playground_asset(asset: str) -> FileResponse:
    if asset not in {"playground.css", "playground.js"}:
        raise HTTPException(404, "Playground asset not found.")
    return FileResponse(ASSETS / asset, headers=HEADERS)
