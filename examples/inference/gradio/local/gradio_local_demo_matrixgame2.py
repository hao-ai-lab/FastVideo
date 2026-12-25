import argparse
import asyncio
import os
import time

import gradio as gr
import torch
import uvicorn
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse, FileResponse

from fastvideo.entrypoints.streaming_generator import StreamingVideoGenerator
from fastvideo.models.dits.matrixgame2.utils import expand_action_to_frames

DEMO_IMAGES_URL = "https://raw.githubusercontent.com/SkyworkAI/Matrix-Game/main/Matrix-Game-2/demo_images"
VARIANT_CONFIG = {
    "Matrix-Game-2.0-Base": {
        "model_path": "FastVideo/Matrix-Game-2.0-Base-Distilled-Diffusers",
        "keyboard_dim": 4,
        "mode": "universal",
        "image_url": f"{DEMO_IMAGES_URL}/universal/0000.png",
    },
    "Matrix-Game-2.0-GTA": {
        "model_path": "FastVideo/Matrix-Game-2.0-GTA-Distilled-Diffusers",
        "keyboard_dim": 2,
        "mode": "gta_drive",
        "image_url": f"{DEMO_IMAGES_URL}/gta_drive/0000.png",
    },
    "Matrix-Game-2.0-TempleRun": {
        "model_path": "FastVideo/Matrix-Game-2.0-TempleRun-Distilled-Diffusers",
        "keyboard_dim": 7,
        "mode": "templerun",
        "image_url": f"{DEMO_IMAGES_URL}/temple_run/0000.png",
    },
}

CAM_VALUE = 0.1
# mode -> (keyboard label -> action, camera label -> action); templerun has no camera control.
CONTROLS = {
    "universal": ({
        "W (Forward)": [1, 0, 0, 0],
        "S (Back)": [0, 1, 0, 0],
        "A (Left)": [0, 0, 1, 0],
        "D (Right)": [0, 0, 0, 1],
        "Q (Stop)": [0, 0, 0, 0],
    }, {
        "U (Center)": [0, 0],
        "I (Up)": [CAM_VALUE, 0],
        "K (Down)": [-CAM_VALUE, 0],
        "J (Left)": [0, -CAM_VALUE],
        "L (Right)": [0, CAM_VALUE],
    }),
    "gta_drive": ({
        "W (Forward)": [1, 0],
        "S (Back)": [0, 1],
        "Q (Stop)": [0, 0],
    }, {
        "Q (Straight)": [0, 0],
        "A (Steer Left)": [0, -CAM_VALUE],
        "D (Steer Right)": [0, CAM_VALUE],
    }),
    "templerun": ({
        "Q (Run)": [1, 0, 0, 0, 0, 0, 0],
        "W (Jump)": [0, 1, 0, 0, 0, 0, 0],
        "S (Slide)": [0, 0, 1, 0, 0, 0, 0],
        "Z (Turn Left)": [0, 0, 0, 1, 0, 0, 0],
        "C (Turn Right)": [0, 0, 0, 0, 1, 0, 0],
        "A (Left)": [0, 0, 0, 0, 0, 1, 0],
        "D (Right)": [0, 0, 0, 0, 0, 0, 1],
    }, {}),
}
NEUTRAL_KEY = {"universal": "Q (Stop)", "gta_drive": "Q (Stop)", "templerun": "Q (Run)"}

STATIC_HEADERS = {"Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*"}

HEADER_HTML = """
<div style="text-align: center; margin-bottom: 10px;">
    <p style="font-size: 18px;"> Make Video Generation Go Blurrrrrrr </p>
    <p style="font-size: 18px;"> <a href="https://github.com/hao-ai-lab/FastVideo/tree/main" target="_blank">Code</a> | <a href="https://hao-ai-lab.github.io/blogs/fastvideo_post_training/" target="_blank">Blog</a> | <a href="https://hao-ai-lab.github.io/FastVideo/" target="_blank">Docs</a>  </p>
</div>
"""

ABOUT_HTML = """
<div style="padding: 20px; line-height: 1.6;">
    <p style="font-size: 16px; margin-bottom: 15px;">
        FastVideo is an inference and post-training framework for diffusion models. It features an end-to-end unified pipeline for accelerating diffusion models, starting from data preprocessing to model training, finetuning, distillation, and inference. FastVideo is designed to be modular and extensible, allowing users to easily add new optimizations and techniques. Whether it is training-free optimizations or post-training optimizations, FastVideo has you covered.
    </p>
</div>
"""

STYLE_HTML = """
<style>
.center-button {
  display: flex !important; justify-content: center !important; height: 100% !important;
  padding-top: 1.4em !important;
}
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.main { max-width: 1200px !important; margin: 0 auto !important; }
.gr-form, .gr-box, .gr-group { max-width: 1200px !important; }
.gr-video { max-width: 500px !important; margin: 0 auto !important; }
.main-content-row {
  display: flex !important; align-items: flex-start !important; min-height: 500px !important; gap: 20px !important;
}
.advanced-options-column, .video-column {
  display: flex !important; flex-direction: column !important; flex: 1 !important; min-height: 400px !important;
  align-items: stretch !important;
}
.video-column > * { margin-top: 0 !important; }
.video-column .gr-video, .video-component { margin-top: 0 !important; padding-top: 0 !important; }
.video-column .gr-video .gr-form { margin-top: 0 !important; }
.advanced-options-column .gr-group, .video-column .gr-video {
  margin-top: 0 !important; vertical-align: top !important;
}
.advanced-options-column > *:last-child, .video-column > *:last-child { flex-grow: 0 !important; }
@media (max-width: 1400px) {
  .main-content-row { min-height: 600px !important; }
  .advanced-options-column, .video-column { min-height: 600px !important; }
}
@media (max-width: 1200px) {
  .main-content-row { flex-direction: column !important; align-items: stretch !important; }
  .advanced-options-column, .video-column { min-height: auto !important; width: 100% !important; }
}
.timing-card {
  background: var(--background-fill-secondary) !important; border: 1px solid var(--border-color-primary) !important;
  color: var(--body-text-color) !important; padding: 10px; border-radius: 8px; text-align: center; min-height: 80px;
  display: flex; flex-direction: column; justify-content: center;
}
.timing-card-highlight {
  background: var(--background-fill-primary) !important; border: 2px solid var(--color-accent) !important;
}
.performance-card {
  background: var(--background-fill-secondary) !important; border: 1px solid var(--border-color-primary) !important;
  color: var(--body-text-color) !important; padding: 10px; border-radius: 6px; text-align: center;
}
.gr-number input[readonly] {
  background-color: var(--background-fill-secondary) !important;
  border: 1px solid var(--border-color-primary) !important; color: var(--body-text-color-subdued) !important;
  cursor: default !important; text-align: center !important; font-weight: 500 !important;
}
</style>
"""

FOOTER_HTML = """
<div style="text-align: center; margin-top: 10px; margin-bottom: 15px;">
    <p style="font-size: 16px; margin: 0;">Note that this demo is meant to showcase Matrix Game's quality and that under a large number of requests, generation speed may be affected.</p>
</div>
"""

INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>FastVideo - Matrix Game 2.0</title>
    <meta name="title" content="MatrixGame2.0">
    <meta name="description" content="Make video generation go blurrrrrrr">
    <meta name="keywords" content="FastVideo, video generation, AI, machine learning, Matrix Game 2.0">
    <meta property="og:type" content="website">
    <meta property="og:url" content="{base_url}/">
    <meta property="og:title" content="FastVideo - Matrix Game 2.0">
    <meta property="og:description" content="Make video generation go blurrrrrrr">
    <meta property="og:image" content="{base_url}/logo.png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:site_name" content="MatrixGame2.0">
    <meta property="twitter:card" content="summary_large_image">
    <meta property="twitter:url" content="{base_url}/">
    <meta property="twitter:title" content="MatrixGame2.0">
    <meta property="twitter:description" content="Make video generation go blurrrrrrr">
    <meta property="twitter:image" content="{base_url}/logo.png">
    <link rel="icon" type="image/png" sizes="32x32" href="/favicon.ico">
    <link rel="icon" type="image/png" sizes="16x16" href="/favicon.ico">
    <link rel="apple-touch-icon" href="/favicon.ico">
    <style>
        body, html {{ margin: 0; padding: 0; height: 100%; overflow: hidden; }}
        iframe {{ width: 100%; height: 100vh; border: none; }}
    </style>
</head>
<body>
    <iframe src="/gradio" width="100%" height="100%" style="border: none;"></iframe>
</body>
</html>
"""


def setup_model_environment(model_path: str) -> None:
    os.environ["FASTVIDEO_ATTENTION_BACKEND"] = "FLASH_ATTN"
    os.environ["FASTVIDEO_STAGE_LOGGING"] = "1"


def get_action_tensors(mode: str, keyboard_key: str, mouse_key: str | None):
    if mode not in CONTROLS:
        raise ValueError(f"Unknown mode: {mode}")
    keyboard_map, camera_map = CONTROLS[mode]
    keyboard = torch.tensor(keyboard_map.get(keyboard_key, keyboard_map[NEUTRAL_KEY[mode]])).cuda()
    mouse = torch.tensor(camera_map.get(mouse_key, [0, 0])).cuda() if camera_map else None
    return {"keyboard": keyboard, "mouse": mouse}


def get_control_choices(model_name: str) -> tuple[list[str], list[str]]:
    """Keyboard and camera labels of a variant; an empty camera list hides the camera controls."""
    config = VARIANT_CONFIG.get(model_name, VARIANT_CONFIG["Matrix-Game-2.0-Base"])
    keyboard_map, camera_map = CONTROLS[config["mode"]]
    return list(keyboard_map), list(camera_map)


def create_gradio_interface(generators: dict[str, StreamingVideoGenerator], loaded_model_name: str):
    initial_kb_choices, initial_mouse_choices = get_control_choices(loaded_model_name)

    theme = gr.themes.Base().set(
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_text_color="white",
        slider_color="#2563eb",
        checkbox_background_color_selected="#2563eb",
    )

    with gr.Blocks(title="FastVideo - Matrix Game 2.0", theme=theme) as demo:
        game_state = gr.State({"initialized": False, "current_model": None, "block_idx": 0, "max_blocks": 50})

        gr.Image("assets/full.svg", show_label=False, container=False, height=80)

        gr.HTML(HEADER_HTML)

        with gr.Accordion("🎥 What Is FastVideo?", open=False):
            gr.HTML(ABOUT_HTML)

        with gr.Row():
            model_selection = gr.Dropdown(choices=[loaded_model_name],
                                          value=loaded_model_name,
                                          label="Select Model",
                                          interactive=False)

        with gr.Row(equal_height=True, elem_classes="main-content-row"):
            with gr.Column(scale=1, elem_classes="advanced-options-column"):
                with gr.Group():
                    gr.HTML("<div style='margin: 0 0 15px 0; text-align: center; font-size: 16px;'>Game Controls</div>")

                    with gr.Group():
                        gr.HTML(
                            "<div style='font-size: 14px; margin-bottom: 5px; font-weight: bold;'>🎮 Keyboard Control</div>"
                        )
                        keyboard_action = gr.Radio(choices=initial_kb_choices,
                                                   value=initial_kb_choices[0],
                                                   label="Movement",
                                                   show_label=False,
                                                   interactive=True)

                    with gr.Group(visible=bool(initial_mouse_choices)) as mouse_group:
                        gr.HTML(
                            "<div style='font-size: 14px; margin-bottom: 5px; font-weight: bold;'>🖱️ Mouse/Camera Control</div>"
                        )
                        mouse_action = gr.Radio(choices=initial_mouse_choices,
                                                value=initial_mouse_choices[0] if initial_mouse_choices else None,
                                                label="Camera",
                                                show_label=False,
                                                interactive=True)

                    with gr.Row():
                        action_btn = gr.Button("Start", variant="primary")
                        stop_btn = gr.Button("Stop", variant="stop")

                    gr.HTML("<div style='margin-top: 15px;'></div>")

                    seed = gr.Slider(label="Seed", minimum=0, maximum=1000000, step=1, value=1024)
                    randomize_seed = gr.Checkbox(label="Randomize seed", value=False)
                    seed_output = gr.Number(label="Used Seed")

                    block_counter = gr.Textbox(label="Progress", value="Block: 0 / 50", interactive=False, lines=1)

            with gr.Column(scale=1, elem_classes="video-column"):
                video_output = gr.Video(label="Generated Video",
                                        show_label=True,
                                        height=466,
                                        width=600,
                                        container=True,
                                        elem_classes="video-component",
                                        autoplay=True)

        gr.HTML(STYLE_HTML)

        def on_model_change(model_name):
            kb_choices, mouse_choices = get_control_choices(model_name)
            mouse_visible = bool(mouse_choices)
            return (
                gr.update(choices=kb_choices, value=kb_choices[0]),
                gr.update(choices=mouse_choices,
                          value=mouse_choices[0] if mouse_choices else None,
                          visible=mouse_visible),
                gr.update(visible=mouse_visible),
            )

        model_selection.change(fn=on_model_change,
                               inputs=model_selection,
                               outputs=[keyboard_action, mouse_action, mouse_group])

        def start_game(model_name, seed_val, randomize, state):
            if randomize:
                seed_val = torch.randint(0, 1000000, (1, )).item()

            config = VARIANT_CONFIG.get(model_name)
            generator = generators.get(config["model_path"]) if config else None
            if not generator:
                return state, seed_val, "Block: 0 / 50", None, "", gr.update(), gr.update()

            num_latent_frames_per_block = 3
            max_blocks = 50
            num_frames = (num_latent_frames_per_block * max_blocks - 1) * 4 + 1

            output_dir = os.path.abspath("outputs/matrixgame2")
            os.makedirs(output_dir, exist_ok=True)
            video_path = os.path.join(output_dir, f"video_{int(time.time())}.mp4")

            generator.reset(
                prompt="",
                image_path=config["image_url"],
                mouse_cond=torch.zeros((1, num_frames, 2)),
                keyboard_cond=torch.zeros((1, num_frames, config["keyboard_dim"])),
                grid_sizes=torch.tensor([150, 44, 80]),
                num_frames=num_frames,
                height=352,
                width=640,
                num_inference_steps=50,
                output_path=video_path,
            )

            new_state = {
                "initialized": True,
                "current_model": model_name,
                "block_idx": 0,
                "max_blocks": max_blocks,
                "video_path": video_path,
                "frames_per_block": num_latent_frames_per_block * 4,
                "mode": config["mode"],
                "seed": seed_val,
            }

            return new_state, seed_val, "Block: 0 / 50", None, gr.update(value="Step"), gr.update(interactive=True)

        async def step_game(keyboard_key, mouse_key, model_name, state):
            generator = generators.get(VARIANT_CONFIG.get(model_name)["model_path"])
            action = get_action_tensors(state["mode"], keyboard_key, mouse_key)
            keyboard_cond, mouse_cond = expand_action_to_frames(action, state["frames_per_block"])
            _, block_future = await generator.step_async(keyboard_cond, mouse_cond)

            # wait for block file to be written
            block_path = await asyncio.to_thread(block_future.result) if block_future else None
            state["block_idx"] = generator.block_idx
            block_str = f"Block: {state['block_idx']} / {state['max_blocks']}"
            return state, state.get("seed", 0), block_str, block_path, gr.update(), gr.update()

        def stop_game(model_name, state):
            seed_val, final_path = 0, None
            if state.get("initialized"):
                seed_val, final_path = state.get("seed", 0), state.get("video_path")
                generators.get(VARIANT_CONFIG.get(model_name)["model_path"]).finalize(final_path)

            return {
                "initialized": False
            }, seed_val, "Block: 0 / 50", final_path, gr.update(value="Start"), gr.update(interactive=False)

        async def handle_action(keyboard_key, mouse_key, model_name, seed_val, randomize, state):
            if not state.get("initialized"):
                return start_game(model_name, seed_val, randomize, state)
            return await step_game(keyboard_key, mouse_key, model_name, state)

        action_btn.click(fn=handle_action,
                         inputs=[keyboard_action, mouse_action, model_selection, seed, randomize_seed, game_state],
                         outputs=[game_state, seed_output, block_counter, video_output, action_btn, stop_btn])

        stop_btn.click(fn=stop_game,
                       inputs=[model_selection, game_state],
                       outputs=[game_state, seed_output, block_counter, video_output, action_btn, stop_btn])

        gr.HTML(FOOTER_HTML)

    return demo


def main():
    parser = argparse.ArgumentParser(description="Matrix Game Gradio Demo")
    parser.add_argument("--model",
                        type=str,
                        default="Matrix-Game-2.0-Base",
                        choices=list(VARIANT_CONFIG.keys()),
                        help="Model variant to load")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    model_path = VARIANT_CONFIG[args.model]["model_path"]
    print(f"Loading model: {model_path}")
    setup_model_environment(model_path)
    generator = StreamingVideoGenerator.from_pretrained(
        model_path,
        num_gpus=1,
        use_fsdp_inference=True,
        dit_cpu_offload=True,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )

    demo = create_gradio_interface({model_path: generator}, args.model)
    print(f"Starting Gradio at http://{args.host}:{args.port}")

    app = FastAPI()

    @app.get("/logo.png")
    def get_logo():
        return FileResponse("assets/full.svg", media_type="image/svg+xml", headers=STATIC_HEADERS)

    @app.get("/favicon.ico")
    def get_favicon():
        favicon_path = "assets/icon-simple.svg"
        if not os.path.exists(favicon_path):
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(favicon_path, media_type="image/svg+xml", headers=STATIC_HEADERS)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return INDEX_HTML.format(base_url=str(request.base_url).rstrip('/'))

    app = gr.mount_gradio_app(app,
                              demo,
                              path="/gradio",
                              allowed_paths=[os.path.abspath("outputs"),
                                             os.path.abspath("fastvideo-logos")])

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
