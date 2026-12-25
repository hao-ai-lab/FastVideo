import argparse

from fastvideo import VideoGenerator
from fastvideo.models.dits.hyworld.resolution_utils import get_resolution_from_image

SCENE_PROMPT = (
    "A paved pathway leads towards a stone arch bridge spanning a calm body of water.  "
    "Lush green trees and foliage line the path and the far bank of the water. A traditional-style "
    "pavilion with a tiered, reddish-brown roof sits on the far shore. The water reflects the "
    "surrounding greenery and the sky.  The scene is bathed in soft, natural light, creating a "
    "tranquil and serene atmosphere. The pathway is composed of large, rectangular stones, and the "
    "bridge is constructed of light gray stone.  The overall composition emphasizes the peaceful "
    "and harmonious nature of the landscape."
)
SAMPLE_IMAGE = "https://raw.githubusercontent.com/Tencent-Hunyuan/HY-WorldPlay/main/assets/img/test.png"


def main() -> None:
    cli = argparse.ArgumentParser(description="HYWorld video generation with FastVideo")
    cli.add_argument("--prompt", type=str, default=SCENE_PROMPT)
    cli.add_argument("--image", type=str, default=SAMPLE_IMAGE)
    cli.add_argument("--pose", type=str, default="w-31")
    cli.add_argument("--output_path", type=str, default="video_samples_hyworld")
    cli.add_argument("--num-frames", type=int, default=125)
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--resolution", type=str, default="480p")
    opts = cli.parse_args()

    h, w = get_resolution_from_image(opts.image, opts.resolution)
    print(f"Image: {opts.image}\nPose: {opts.pose}\nResolution: {h}x{w} (from {opts.resolution} buckets)\nNum frames: {opts.num_frames}\nOutput path: {opts.output_path}")
    print("\nInitializing VideoGenerator for HYWorld...")
    gen = VideoGenerator.from_pretrained(
        "FastVideo/HY-WorldPlay-Bidirectional-Diffusers",
        **{"num_gpus": 1, "use_fsdp_inference": True, "dit_cpu_offload": True, "vae_cpu_offload": True, "text_encoder_cpu_offload": True, "pin_cpu_memory": True, "image_encoder_cpu_offload": True},
    )
    print("\nGenerating video...")
    gen.generate_video(
        **{
            "prompt": opts.prompt,
            "image_path": opts.image,
            "pose": opts.pose,
            "output_path": opts.output_path,
            "save_video": True,
            "negative_prompt": "",
            "num_frames": opts.num_frames,
            "fps": 24,
            "height": h,
            "width": w,
            "seed": opts.seed,
        }
    )
    print(f"\nVideo saved to: {opts.output_path}")


if __name__ == "__main__":
    main()
