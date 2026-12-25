import argparse
import os
import requests
import base64
import time
import json
from pathlib import Path
import tempfile

import gradio as gr

from fastvideo.api.sampling_param import SamplingParam

MODEL_PATH_MAPPING = {
    "FastWan2.1-T2V-1.3B": "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
    "FastWan2.2-TI2V-5B-FullAttn": "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
    "CausalWan2.2-I2V-A14B-Preview": "FastVideo/SFWan2.2-I2V-A14B-Preview-Diffusers",
}

IMAGE_MIME_TYPES = {
    '.jpg': 'image/jpeg',
    '.jpeg': 'image/jpeg',
    '.png': 'image/png',
    '.gif': 'image/gif',
    '.webp': 'image/webp',
}
STATIC_HEADERS = {"Cache-Control": "public, max-age=3600", "Access-Control-Allow-Origin": "*"}

HEADER_HTML = """
<div style="text-align: center; margin-bottom: 10px;">
    <p style="font-size: 18px;"> Make Video Generation Go Blurrrrrrr </p>
    <p style="font-size: 18px;"> <a href="https://github.com/hao-ai-lab/FastVideo/tree/main" target="_blank">Code</a> | <a href="https://hao-ai-lab.github.io/blogs/fastvideo_causalwan_preview/" target="_blank">Blog</a> | <a href="https://hao-ai-lab.github.io/FastVideo/" target="_blank">Docs</a>  </p>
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
.gradio-container { max-width: 1400px !important; margin: 0 auto !important; }
.gr-number input[readonly] {
  background-color: var(--background-fill-secondary) !important;
  border: 1px solid var(--border-color-primary) !important; color: var(--body-text-color-subdued) !important;
  cursor: default !important; text-align: center !important; font-weight: 500 !important;
}
</style>
"""

FOOTER_HTML = """
<div style="text-align: center; margin-top: 10px; margin-bottom: 15px;">
    <p style="font-size: 16px; margin: 0;">The compute for this demo is generously provided by <a href="https://www.gmicloud.ai/" target="_blank">GMI Cloud</a>.  Note that this demo is meant as a preview of our distilled I2V model. Outside of few-step distillation, we have not yet fully optimized it for speed. Stay tuned for updates!</p>
</div>
"""

INDEX_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>CausalWan</title>
    <meta name="title" content="CausalWan">
    <meta name="description" content="Make video generation go blurrrrrrr">
    <meta name="keywords" content="FastVideo, video generation, AI, machine learning, CausalWan">
    <meta property="og:type" content="website">
    <meta property="og:url" content="{base_url}/">
    <meta property="og:title" content="CausalWan">
    <meta property="og:description" content="Make video generation go blurrrrrrr">
    <meta property="og:image" content="{base_url}/logo.svg">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:site_name" content="CausalWan">
    <meta property="twitter:card" content="summary_large_image">
    <meta property="twitter:url" content="{base_url}/">
    <meta property="twitter:title" content="CausalWan">
    <meta property="twitter:description" content="Make video generation go blurrrrrrr">
    <meta property="twitter:image" content="{base_url}/logo.svg">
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


class RayServeClient:

    def __init__(self, backend_url: str):
        self.backend_url = backend_url
        self.session = requests.Session()

    def check_health(self) -> bool:
        try:
            return self.session.get(f"{self.backend_url}/health", timeout=5).status_code == 200
        except requests.exceptions.RequestException:
            return False

    def generate_video(self, request_data: dict) -> dict:
        start_time = time.time()
        try:
            response = self.session.post(
                f"{self.backend_url}/generate_video",
                json=request_data,
                headers={"Content-Type": "application/json"},
                timeout=900  # 15 minutes timeout for longer video generation
            )
            round_trip_time = time.time() - start_time

            if response.status_code != 200:
                return {"success": False, "error_message": f"HTTP {response.status_code}: {response.text}"}
            result = response.json()
            result["network_time"] = round_trip_time - result.get("total_time", 0)
            return result

        except requests.exceptions.RequestException as e:
            return {"success": False, "error_message": f"Request failed: {str(e)}"}


def save_video_from_base64(video_data: str, output_dir: str, prompt: str) -> str | None:
    if not video_data:
        return None

    try:
        if video_data.startswith('data:video/'):
            video_data = video_data.split(',')[1]
        video_bytes = base64.b64decode(video_data)

        safe_prompt = prompt[:50].replace(' ', '_').replace('/', '_').replace('\\', '_')
        video_path = os.path.join(output_dir, f"{safe_prompt}.mp4")
        os.makedirs(output_dir, exist_ok=True)
        with open(video_path, 'wb') as f:
            f.write(video_bytes)
        return video_path

    except Exception as e:
        print(f"Failed to save video: {e}")
        return None


def encode_image_to_base64(image_path: str) -> str | None:
    if not image_path or not os.path.exists(image_path):
        return None

    try:
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        mime_type = IMAGE_MIME_TYPES.get(os.path.splitext(image_path)[1].lower(), 'image/jpeg')
        return f"data:{mime_type};base64,{image_base64}"

    except Exception as e:
        print(f"Failed to encode image: {e}")
        return None


def load_example_prompts():
    prompts_file = "examples/inference/gradio/serving/prompts.txt"
    examples, example_labels = [], []
    try:
        with open(prompts_file, "r", encoding='utf-8') as f:
            for line in map(str.strip, f):
                # Skip prompts written in Chinese.
                if line and not any('\u4e00' <= char <= '\u9fff' for char in line):
                    example_labels.append(line[:100] + "..." if len(line) > 100 else line)
                    examples.append(line)
    except Exception as e:
        print(f"Warning: Could not read {prompts_file}: {e}")

    if not examples:
        examples = [
            "A crowded rooftop bar buzzes with energy, the city skyline twinkling like a field of stars in the background."
        ]
        example_labels = ["Crowded rooftop bar at night"]

    # Load the prompt -> image mapping; image paths are relative to the repository root.
    prompt_to_image = {}
    project_root = Path(__file__).resolve().parents[4]
    json_name = Path("assets/prompts/mixkit_i2v.jsonl")
    json_path = next((path for path in (json_name, project_root / json_name) if path.exists()), None)
    if json_path:
        try:
            with open(json_path, "r", encoding='utf-8') as f:
                for item in json.load(f):
                    prompt_text = item.get("prompt", "").strip()
                    image_path = item.get("image_path", "")
                    if prompt_text and image_path and (project_root / image_path).exists():
                        prompt_to_image[prompt_text] = str((project_root / image_path).absolute())
        except Exception as e:
            print(f"Warning: Could not load image mappings from {json_path}: {e}")

    def normalize(text):
        return " ".join(text.split()).lower()

    def find_image(prompt):
        # Exact match first, then case-insensitive and whitespace normalized.
        image_path = prompt_to_image.get(prompt) or next(
            (path for text, path in prompt_to_image.items() if normalize(text) == normalize(prompt)), None)
        return image_path if image_path and os.path.exists(image_path) else None

    return examples, example_labels, [find_image(prompt) for prompt in examples]


def create_gradio_interface(backend_url: str, default_params: dict[str, SamplingParam]):

    client = RayServeClient(backend_url)

    def is_i2v_model(model_name: str) -> bool:
        return "I2V" in model_name

    def generate_video(prompt, negative_prompt, use_negative_prompt, guidance_scale, num_frames, height, width,
                       model_selection, input_image, progress):
        """Return ``(video path, used seed)``, or ``(None, error message)``."""
        seed = 1000

        def report(fraction, desc):
            if progress:
                progress(fraction, desc=desc)

        if not client.check_health():
            return None, f"Backend is not available. Please check if Ray Serve is running at {backend_url}"
        if is_i2v_model(model_selection) and not input_image:
            return None, "I2V models require an input image. Please upload an image."
        if height * width > 720 * 1280:
            return None, "Video dimensions too large. Maximum: 720x1280 pixels"

        report(0.1, "Checking backend health...")

        image_data = None
        if input_image:
            report(0.2, "Encoding input image...")
            image_data = encode_image_to_base64(input_image)
            if not image_data:
                return None, "Failed to encode input image"

        request_data = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "use_negative_prompt": use_negative_prompt,
            "seed": seed,
            "guidance_scale": guidance_scale,
            "num_frames": num_frames,
            "height": height,
            "width": width,
            "randomize_seed": False,
            "return_frames": False,
            "image_data": image_data,
            "model_path": MODEL_PATH_MAPPING.get(model_selection, "FastVideo/FastWan2.1-T2V-1.3B-Diffusers")
        }

        report(0.4, "Generating video...")
        response = client.generate_video(request_data)
        report(0.8, "Processing response...")

        if not response.get("success", False):
            return None, f"Generation failed: {response.get('error_message', 'Unknown error occurred')}"
        video_data = response.get("video_data", "")
        if not video_data:
            return None, "No video data received from backend"

        report(0.9, "Saving video...")
        video_path = save_video_from_base64(video_data, "outputs", prompt)
        report(1.0, "Generation complete!")

        if video_path and os.path.exists(video_path):
            return video_path, response.get("seed", seed)
        return None, "Failed to save video"

    examples, example_labels, example_images = load_example_prompts()

    theme = gr.themes.Base().set(
        button_primary_background_fill="#2563eb",
        button_primary_background_fill_hover="#1d4ed8",
        button_primary_text_color="white",
        slider_color="#2563eb",
        checkbox_background_color_selected="#2563eb",
    )

    # Only offer the models that are loaded; the first one is the default.
    available_models = [name for name, path in MODEL_PATH_MAPPING.items() if path in default_params]
    default_model = available_models[0] if available_models else "FastWan2.1-T2V-1.3B"

    with gr.Blocks(title="CausalWan", theme=theme) as demo:
        gr.Image("assets/logos/logo.svg", show_label=False, container=False, height=80)
        gr.HTML(HEADER_HTML)

        with gr.Accordion("🎥 What Is FastVideo?", open=False):
            gr.HTML(ABOUT_HTML)

        with gr.Row():
            model_selection = gr.Dropdown(choices=available_models,
                                          value=default_model,
                                          label="Select Model",
                                          interactive=True)

        with gr.Row():
            example_dropdown = gr.Dropdown(choices=example_labels,
                                           label="Example Prompts",
                                           value=None,
                                           interactive=True,
                                           allow_custom_value=False)

        with gr.Row():
            with gr.Column(scale=6):
                prompt = gr.Text(
                    label="Prompt",
                    show_label=False,
                    max_lines=3,
                    placeholder="Describe your scene...",
                    container=False,
                    lines=3,
                    autofocus=True,
                )
            with gr.Column(scale=1, min_width=120, elem_classes="center-button"):
                run_button = gr.Button("Run", variant="primary", size="lg")

        with gr.Row():
            with gr.Column():
                error_output = gr.Text(label="Error", visible=False)

        with gr.Row(equal_height=False):
            with gr.Column(scale=1):
                with gr.Tabs():
                    with gr.Tab("Input Image", visible=is_i2v_model(default_model)) as image_tab:
                        gr.Markdown("**Please make sure you upload a 480x832 image**")
                        input_image = gr.Image(label="", type="filepath", height=400)

                    with gr.Tab("Advanced Options"):
                        with gr.Group():
                            with gr.Row():
                                height = gr.Number(label="Height", value=480, interactive=False, container=True)
                                width = gr.Number(label="Width", value=832, interactive=False, container=True)

                            with gr.Row():
                                num_frames = gr.Number(label="Number of Frames", value=73, interactive=False, container=True)
                                guidance_scale = gr.Number(label="Guidance Scale", value=1.0, interactive=False, container=True)

                            with gr.Row():
                                use_negative_prompt = gr.Checkbox(label="Use negative prompt", value=False)
                                negative_prompt = gr.Text(
                                    label="Negative prompt",
                                    max_lines=3,
                                    lines=3,
                                    placeholder="Enter a negative prompt",
                                    visible=False,
                                )

                            seed_output = gr.Number(label="Used Seed", value=1000)

            with gr.Column(scale=1):
                result = gr.Video(label="Generated Video", show_label=True, height=500, container=True, autoplay=True)

        gr.HTML(STYLE_HTML)

        def on_example_select(example_label):
            if example_label and example_label in example_labels:
                index = example_labels.index(example_label)
                return examples[index], example_images[index]
            return "", None

        example_dropdown.change(fn=on_example_select, inputs=example_dropdown, outputs=[prompt, input_image])

        gr.HTML(FOOTER_HTML)

        use_negative_prompt.change(
            fn=lambda x: gr.update(visible=x),
            inputs=use_negative_prompt,
            outputs=negative_prompt,
        )

        def on_model_selection_change(selected_model):
            if not selected_model:
                selected_model = "FastWan2.1-T2V-1.3B"

            params = default_params.get(MODEL_PATH_MAPPING.get(selected_model))
            values = (params.height, params.width, params.num_frames,
                      params.guidance_scale) if params else (448, 832, 20, 3.0)
            return (*(gr.update(value=value) for value in values),
                    gr.update(visible=is_i2v_model(selected_model)))

        model_selection.change(
            fn=on_model_selection_change,
            inputs=model_selection,
            outputs=[height, width, num_frames, guidance_scale, image_tab],
        )

        def handle_generation(*args, progress=None, request: gr.Request = None):
            model_selection, prompt, negative_prompt, use_negative_prompt, guidance_scale, num_frames, height, width, input_image = args

            result_path, seed_or_error = generate_video(prompt, negative_prompt, use_negative_prompt, guidance_scale,
                                                        num_frames, height, width, model_selection, input_image,
                                                        progress)

            if result_path:
                return result_path, seed_or_error, gr.update(visible=False)
            return None, seed_or_error, gr.update(visible=True, value=seed_or_error)

        run_button.click(
            fn=handle_generation,
            inputs=[
                model_selection,
                prompt,
                negative_prompt,
                use_negative_prompt,
                guidance_scale,
                num_frames,
                height,
                width,
                input_image,
            ],
            outputs=[result, seed_output, error_output],
            concurrency_limit=20,
        )

    return demo


def main():
    parser = argparse.ArgumentParser(description="FastVideo Gradio Frontend")
    parser.add_argument("--backend_url", type=str, default="http://localhost:8000", help="URL of the Ray Serve backend")
    parser.add_argument("--t2v_model_paths",
                        type=str,
                        default="",
                        help="Comma separated list of paths to the T2V model(s)")
    parser.add_argument("--i2v_model_paths",
                        type=str,
                        default="FastVideo/SFWan2.2-I2V-A14B-Preview-Diffusers",
                        help="Comma separated list of paths to the I2V model(s)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind to")

    args = parser.parse_args()

    default_params = {}
    for model_paths in (args.t2v_model_paths, args.i2v_model_paths):
        for model_path in (p.strip() for p in model_paths.split(",") if p.strip()):
            default_params[model_path] = SamplingParam.from_pretrained(model_path)

    demo = create_gradio_interface(args.backend_url, default_params)

    print(f"Starting Gradio frontend at http://{args.host}:{args.port}")
    print(f"Backend URL: {args.backend_url}")
    print(f"T2V Models: {args.t2v_model_paths}")
    if args.i2v_model_paths:
        print(f"I2V Models: {args.i2v_model_paths}")

    from fastapi import FastAPI, Request, HTTPException
    from fastapi.responses import HTMLResponse, FileResponse
    import uvicorn

    app = FastAPI()

    @app.get("/logo.svg")
    def get_logo():
        return FileResponse("assets/logos/logo.svg", media_type="image/svg+xml", headers=STATIC_HEADERS)

    @app.get("/favicon.ico")
    def get_favicon():
        favicon_path = "assets/logos/icon_simple.svg"
        if not os.path.exists(favicon_path):
            raise HTTPException(status_code=404, detail="Favicon not found")
        return FileResponse(favicon_path, media_type="image/svg+xml", headers=STATIC_HEADERS)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return INDEX_HTML.format(base_url=str(request.base_url).rstrip('/'))

    app = gr.mount_gradio_app(app,
                              demo,
                              path="/gradio",
                              allowed_paths=[
                                  os.path.abspath("outputs"),
                                  os.path.abspath("fastvideo-logos"),
                                  os.path.abspath("assets/prompts"),
                                  os.path.abspath("assets/images"),
                                  os.path.abspath(tempfile.gettempdir()),
                                  os.path.abspath(os.path.join(tempfile.gettempdir(), "gradio")),
                              ])

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
