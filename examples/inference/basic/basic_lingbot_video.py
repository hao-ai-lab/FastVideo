"""Generate a five-second Dense LingBot-Video clip with the official defaults."""

import argparse
from pathlib import Path

from fastvideo import VideoGenerator


def _read_cli() -> argparse.Namespace:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model-path", type=Path, required=True, help="Path to a converted Dense LingBot-Video checkpoint.")
    cli.add_argument("--output-path", type=Path, default=Path("outputs/lingbot-video/dense-t2v"), help="Directory for the generated video.")
    return cli.parse_args()


def main() -> None:
    opts = _read_cli()
    gen = VideoGenerator.from_pretrained(
        str(opts.model_path),
        **{"num_gpus": 1, "use_fsdp_inference": False, "text_encoder_cpu_offload": True, "vae_cpu_offload": False, "pin_cpu_memory": True},
    )
    try:
        req = {
            "prompt": "A red fox runs through fresh snow at sunrise.",
            "output": {"output_path": str(opts.output_path), "save_video": True, "return_frames": False},
        }
        gen.generate(req)
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
