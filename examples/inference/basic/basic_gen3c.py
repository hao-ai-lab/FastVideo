import argparse

from fastvideo import VideoGenerator

DEFAULT_NEG_PROMPT = (
    "The video captures a series of frames showing ugly scenes, static with no motion, motion blur, "
    "over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, "
    "underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, "
    "jerky movements, low frame rate, artifacting, color banding, unnatural transitions, outdated special "
    "effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, visual noise, and "
    "flickering. Overall, the video is of poor quality."
)


def main() -> None:
    ap = argparse.ArgumentParser(description="GEN3C video generation")
    ap.add_argument("--model_path", type=str, default="converted_weights/GEN3C-Cosmos-7B")
    ap.add_argument("--image_path", type=str, default=None)
    ap.add_argument("--prompt", type=str, default="A slow camera pan over a sunlit landscape.")
    ap.add_argument("--negative_prompt", type=str, default=DEFAULT_NEG_PROMPT)
    ap.add_argument(
        "--trajectory",
        type=str,
        default="left",
        choices=("left", "right", "up", "down", "zoom_in", "zoom_out", "clockwise", "counterclockwise", "none"),
    )
    ap.add_argument("--movement_distance", type=float, default=0.3)
    ap.add_argument(
        "--camera_rotation",
        type=str,
        default="center_facing",
        choices=("center_facing", "no_rotation", "trajectory_aligned"),
    )
    ap.add_argument("--height", type=int, default=704)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--num_frames", type=int, default=121)
    ap.add_argument("--num_inference_steps", type=int, default=35)
    ap.add_argument("--guidance_scale", type=float, default=1.0)
    ap.add_argument("--output_path", type=str, default="outputs_video/gen3c.mp4")
    ap.add_argument("--seed", type=int, default=42)
    cli = ap.parse_args()

    gen = VideoGenerator.from_pretrained(
        cli.model_path,
        num_gpus=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=True,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    try:
        gen.generate_video(
            cli.prompt,
            negative_prompt=cli.negative_prompt,
            image_path=cli.image_path,
            trajectory_type=cli.trajectory,
            movement_distance=cli.movement_distance,
            camera_rotation=cli.camera_rotation,
            height=cli.height,
            width=cli.width,
            num_frames=cli.num_frames,
            num_inference_steps=cli.num_inference_steps,
            guidance_scale=cli.guidance_scale,
            fps=24,
            seed=cli.seed,
            output_path=cli.output_path,
            save_video=True,
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
