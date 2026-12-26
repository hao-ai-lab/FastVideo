# SPDX-License-Identifier: Apache-2.0
"""Run the Diffusers Kandinsky S2V modular pipeline and save every link the parity test compares.

Run in its own process by ``test_kandinsky_s2v_pipeline_parity.py``: a Diffusers
checkout that provides Kandinsky S2V must not share a process with the installed
Diffusers that FastVideo's own classes were built from.

    python diffusers_reference.py MODEL_DIR IMAGE AUDIO PROMPT_FILE NUM_STEPS SEED OUT.pt [DIFFUSERS_REPO]

Exits with code 3 when no Diffusers with Kandinsky S2V can be imported.
"""
from __future__ import annotations

import sys
from pathlib import Path

NO_REFERENCE_EXIT_CODE = 3


def main(argv: list[str]) -> int:
    model_dir, image_path, audio_path, prompt_file, num_steps, seed, out_path = argv[:7]
    if len(argv) > 7 and argv[7]:
        sys.path.insert(0, str(Path(argv[7]) / "src"))

    import torch

    try:
        import diffusers
        if not hasattr(diffusers, "KandinskyS2VTransformer3DModel"):
            return NO_REFERENCE_EXIT_CODE
    except ImportError:
        return NO_REFERENCE_EXIT_CODE
    import librosa
    from diffusers import ModularPipeline
    from diffusers.utils import load_image

    # As in every FastVideo process (fastvideo/platforms/cuda.py), so both sides pick the same attention kernels.
    torch.backends.cuda.enable_cudnn_sdp(False)

    pipe = ModularPipeline.from_pretrained(model_dir)
    pipe.load_components(dtype=torch.bfloat16)
    pipe.to("cuda")
    audio, _ = librosa.load(audio_path, sr=16000)
    keys = ["prompt_embeds", "pooled_prompt_embeds", "audio_embeds", "reference_latents", "latent_chunks", "videos"]
    with torch.inference_mode():
        out = pipe(prompt=Path(prompt_file).read_text(),
                   image=load_image(image_path),
                   audio=audio,
                   num_inference_steps=int(num_steps),
                   generator=torch.Generator("cpu").manual_seed(int(seed)),
                   output=keys,
                   output_type="pt")
    result = {key: [v.cpu() for v in out[key]] if isinstance(out[key], list) else out[key].cpu() for key in keys}
    # postprocess_video gives (B, T, C, H, W); FastVideo's output is (B, C, T, H, W).
    result["videos"] = result["videos"].permute(0, 2, 1, 3, 4).float()
    torch.save(result, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
