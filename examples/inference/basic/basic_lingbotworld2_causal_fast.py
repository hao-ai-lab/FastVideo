# SPDX-License-Identifier: Apache-2.0
import os
from pathlib import Path

from fastvideo import VideoGenerator


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    data_dir = root / "examples" / "dataset" / "lingbotworld2"
    out_file = root / "outputs" / "lingbotworld2_causal_fast.mp4"
    gen = VideoGenerator.from_pretrained(
        os.environ["LINGBOTWORLD2_MODEL_PATH"],
        **{
            "num_gpus": 8,
            "sp_size": 8,
            "hsdp_shard_dim": 8,
            "use_fsdp_inference": True,
            "dit_layerwise_offload": False,
            "dit_cpu_offload": False,
            "vae_cpu_offload": False,
            "text_encoder_cpu_offload": False,
            "pin_cpu_memory": True,
            "override_pipeline_cls_name": "LingBotWorld2CausalFastPipeline",
        },
    )
    try:
        gen.generate_video(
            "A serene lakeside scene with a lone tree standing in calm water, surrounded by distant snow-capped mountains under a bright blue sky with drifting white clouds; gentle ripples reflect the tree and sky, creating a tranquil, meditative atmosphere.",
            **{
                "image_path": str(data_dir / "image.jpg"),
                "action_path": str(data_dir),
                "output_path": str(out_file),
                "save_video": True,
                "height": 480,
                "width": 832,
                "num_frames": 65,
                "num_inference_steps": 4,
                "guidance_scale": 1.0,
                "negative_prompt": "",
                "fps": 16,
                "seed": 42,
            },
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
