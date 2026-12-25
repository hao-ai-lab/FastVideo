from fastvideo import VideoGenerator


def main() -> None:
    gen = VideoGenerator.from_pretrained(
        "FastVideo/Matrix-Game-3.0-Base-Distilled-Diffusers",
        **{"num_gpus": 1, "use_fsdp_inference": False, "dit_cpu_offload": False, "vae_cpu_offload": False, "text_encoder_cpu_offload": True, "pin_cpu_memory": True},
    )
    gen.generate_video(
        **{
            "prompt": "A colorful, animated cityscape with a gas station and various buildings.",
            "image_path": "https://raw.githubusercontent.com/SkyworkAI/Matrix-Game/main/Matrix-Game-3/demo_images/001/image.png",
            "height": 720,
            "width": 1280,
            "num_frames": 57,
            "num_inference_steps": 3,
            "guidance_scale": 1.0,
            "seed": 42,
            "output_path": "video_samples_matrixgame3",
            "save_video": True,
        },
    )


if __name__ == "__main__":
    main()
