# Adapted from SGLang
from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import ORJSONResponse
from pydantic import BaseModel, Field

from fastvideo.entrypoints.openai.generation_capabilities import video_output_capabilities
from fastvideo.entrypoints.openai.state import get_served_model_name, get_server_args, get_serving_engine
from fastvideo.logger import init_logger

router = APIRouter(prefix="/v1")
logger = init_logger(__name__)


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "fastvideo"
    root: str | None = None


class ModelLoadRequest(BaseModel):
    model: str
    task: str | None = None


def _idle_catalog(busy_msg: str):
    eng = get_serving_engine()
    if eng.model_manager is None:
        raise HTTPException(404, "This server has no model catalog")
    if eng.busy:
        raise HTTPException(409, busy_msg)
    return eng, eng.model_manager


@router.get("/models", response_class=ORJSONResponse)
async def available_models():
    mgr = get_serving_engine().model_manager
    if mgr is not None:
        now, active = int(time.time()), mgr.active.model if mgr.active else None
        grouped: dict[str, dict[str, Any]] = {}
        for p in mgr.catalog.profiles.values():
            row = grouped.setdefault(
                p.model,
                {"id": p.model, "object": "model", "created": now, "owned_by": "fastvideo", "tasks": [], "installed": False, "loaded": active == p.model},
            )
            row["tasks"].append(p.task)
            row["installed"] = row["installed"] or p.installed
        return {"object": "list", "data": list(grouped.values())}
    return {"object": "list", "data": [ModelCard(id=get_served_model_name(), root=get_server_args().model_path).model_dump()]}


@router.get("/model_state")
async def model_state(model: str | None = None):
    eng = get_serving_engine()
    mgr = eng.model_manager
    if mgr is None:
        return {"loaded_model": get_served_model_name(), "busy": eng.busy, "managed": False}
    profs = [p for p in mgr.catalog.profiles.values() if model is None or p.model == model]
    if not profs:
        raise HTTPException(404, "Model is not configured")
    return {**mgr.status(), "busy": eng.busy, "managed": True, "installed": any(p.installed for p in profs)}


@router.post("/models/load")
async def load_model(request: ModelLoadRequest):
    eng, mgr = _idle_catalog("Generation is running; change models after it finishes")
    try:
        prof = mgr.catalog.resolve(request.model, request.task)
        await eng.run_serialized(mgr.activate, prof)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    return mgr.status()


@router.post("/models/unload")
async def unload_model(request: ModelLoadRequest):
    eng, mgr = _idle_catalog("Generation is running; unload after it finishes")
    if mgr.active is not None and mgr.active.model != request.model:
        raise HTTPException(409, f"A different model is loaded: {mgr.active.model}")
    await eng.run_serialized(mgr.unload)
    return mgr.status()


@router.get("/models/{model:path}", response_class=ORJSONResponse)
async def retrieve_model(model: str):
    if get_serving_engine().model_manager is not None:
        for row in (await available_models())["data"]:
            if row["id"] == model:
                return row
    if model != get_served_model_name():
        return ORJSONResponse(
            status_code=404,
            content={"error": {"message": f"The model '{model}' does not exist", "type": "invalid_request_error", "param": "model", "code": "model_not_found"}},
        )
    return ModelCard(id=model, root=get_server_args().model_path).model_dump()


@router.get("/model_info")
async def model_info(model: str | None = None, task: str | None = None):
    eng = get_serving_engine()
    mgr = eng.model_manager
    if mgr is not None and model is not None:
        try:
            p = mgr.catalog.resolve(model, task)
        except ValueError as err:
            raise HTTPException(404, str(err)) from err
        gen = p.config.generator
        p_args = SimpleNamespace(model_path=gen.model_path, override_pipeline_cls_name=gen.pipeline.components.override_pipeline_cls_name)
        return {
            "model_path": gen.model_path,
            "served_model_name": p.model,
            "video_output_capabilities": video_output_capabilities(p_args),
            "lora": None,
            "installed": p.installed,
            "loaded": mgr.active is not None and mgr.active.path == p.path,
        }
    args = get_server_args()
    rt = eng.lora_runtime
    lora_info = rt.info() if rt is not None else ({"name": args.lora_nickname, "path": args.lora_path, "scale": args.lora_strength} if args.lora_path else None)
    return {
        "model_path": args.model_path,
        "served_model_name": get_served_model_name(),
        "video_output_capabilities": video_output_capabilities(args),
        "lora": lora_info,
    }
