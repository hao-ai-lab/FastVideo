import argparse
import os
from pathlib import Path

import gradio as gr

from fastvideo import SamplingParam
from fastvideo.configs.pipelines.base import PipelineConfig
from fastvideo.entrypoints.video_generator import VideoGenerator
from fastvideo.layers.quantization.nvfp4_config import NVFP4Config
from fastvideo.utils import maybe_download_model

from .config import (
    GENERATED_CLIP_ROOT,
    MODEL_ID,
    apply_ltx2_defaults,
    resolve_model_path,
    resolve_refine_upsampler_path,
    setup_model_environment,
)
from .ui import create_gradio_interface

_STATIC_HEADERS = {"Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*"}


def _index_html(base_url: str) -> str:
    return (
        "<!DOCTYPE html><html lang=\"en\"><head>"
        "<meta charset=\"UTF-8\" /><meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\" />"
        "<title>FastLTX-2.3</title>"
        "<meta name=\"title\" content=\"FastLTX-2.3\">"
        "<meta name=\"description\" content=\"Make video generation go blurrrrrrr\">"
        "<meta name=\"keywords\" content=\"FastVideo, video generation, AI, machine learning, FastLTX-2.3\">"
        f"<meta property=\"og:type\" content=\"website\"><meta property=\"og:url\" content=\"{base_url}/\">"
        "<meta property=\"og:title\" content=\"FastLTX-2.3\">"
        "<meta property=\"og:description\" content=\"Make video generation go blurrrrrrr\">"
        f"<meta property=\"og:image\" content=\"{base_url}/logo.png\">"
        "<meta property=\"og:image:width\" content=\"1200\"><meta property=\"og:image:height\" content=\"630\">"
        "<meta property=\"og:site_name\" content=\"FastLTX-2.3\">"
        f"<meta property=\"twitter:card\" content=\"summary_large_image\"><meta property=\"twitter:url\" content=\"{base_url}/\">"
        "<meta property=\"twitter:title\" content=\"FastLTX-2.3\">"
        "<meta property=\"twitter:description\" content=\"Make video generation go blurrrrrrr\">"
        f"<meta property=\"twitter:image\" content=\"{base_url}/logo.png\">"
        "<link rel=\"icon\" type=\"image/png\" sizes=\"32x32\" href=\"/favicon.ico\">"
        "<link rel=\"icon\" type=\"image/png\" sizes=\"16x16\" href=\"/favicon.ico\">"
        "<link rel=\"apple-touch-icon\" href=\"/favicon.ico\">"
        "<style>html,body{margin:0;padding:0;min-height:100%;width:100%;background:#000;scroll-behavior:smooth;}"
        "iframe{display:block;width:100%;height:100vh;background:#000;border:none;}</style>"
        "</head><body><iframe src=\"/gradio\" width=\"100%\" height=\"100%\" style=\"border: none;\"></iframe></body></html>"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="FastVideo Gradio Local Demo")
    ap.add_argument("--t2v_model_paths", type=str, default=MODEL_ID)
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=7860)
    cli = ap.parse_args()

    tmp_dir = os.path.abspath("outputs/gradio_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    os.environ["GRADIO_TEMP_DIR"] = tmp_dir

    generators: dict[str, VideoGenerator] = {}
    default_params: dict[str, SamplingParam] = {}
    for mpath in cli.t2v_model_paths.split(","):
        print(f"Loading model: {mpath}")
        setup_model_environment(mpath)
        root = Path(maybe_download_model(str(resolve_model_path(mpath))))
        pcfg = PipelineConfig.from_pretrained(str(root))
        pcfg.dit_config.quant_config = NVFP4Config()
        upsampler = resolve_refine_upsampler_path(root)
        print(f"Using refine upsampler: {upsampler}")

        generators[mpath] = VideoGenerator.from_pretrained(
            str(root),
            num_gpus=1,
            ltx2_refine_enabled=True,
            ltx2_refine_upsampler_path=str(upsampler),
            ltx2_refine_lora_path="",
            ltx2_refine_num_inference_steps=2,
            ltx2_refine_guidance_scale=1.0,
            ltx2_refine_add_noise=True,
            pipeline_config=pcfg,
            enable_torch_compile=True,
            enable_torch_compile_text_encoder=True,
            torch_compile_kwargs={
                "backend": "inductor",
                "fullgraph": True,
                "mode": "max-autotune-no-cudagraphs",
                "dynamic": False,
            },
            dit_cpu_offload=False,
            vae_cpu_offload=False,
            text_encoder_cpu_offload=False,
            ltx2_vae_tiling=False,
        )
        default_params[mpath] = apply_ltx2_defaults(SamplingParam.from_pretrained(str(root)))

    demo = create_gradio_interface(default_params, generators)
    print(f"Starting Gradio frontend at http://{cli.host}:{cli.port}")
    print(f"T2V Models: {cli.t2v_model_paths}")

    import uvicorn
    from fastapi import FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, HTMLResponse

    app = FastAPI()

    @app.get("/logo.png")
    def get_logo():
        return FileResponse("assets/full.svg", media_type="image/svg+xml", headers=_STATIC_HEADERS)

    @app.get("/nvidia.png")
    def get_nvidia_logo():
        return FileResponse("assets/nv.png", media_type="image/png", headers=_STATIC_HEADERS)

    @app.get("/favicon.ico")
    def get_favicon():
        icon = "assets/icon-simple.svg"
        if not os.path.exists(icon):
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(icon, media_type="image/svg+xml", headers=_STATIC_HEADERS)

    @app.get("/generated-clips/{clip_path:path}")
    def get_generated_clip(clip_path: str):
        root = GENERATED_CLIP_ROOT.resolve()
        target = (root / clip_path).resolve()
        if root not in target.parents or not target.is_file():
            raise HTTPException(status_code=404, detail="Clip not found")
        return FileResponse(
            target,
            media_type="video/mp4",
            headers={"Cache-Control": "no-store", "Access-Control-Allow-Origin": "*"},
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return _index_html(str(request.base_url).rstrip("/"))

    app = gr.mount_gradio_app(
        app,
        demo,
        path="/gradio",
        allowed_paths=[
            os.path.abspath("outputs"),
            os.path.abspath("outputs_video"),
            os.path.abspath("fastvideo-logos"),
        ],
    )
    uvicorn.run(app, host=cli.host, port=cli.port)
