from fastvideo import VideoGenerator


def main() -> None:
    gen = VideoGenerator.from_pretrained(
        "FastVideo/LingBot-World-Fast-Diffusers",
        **{"num_gpus": 1, "use_fsdp_inference": False, "dit_cpu_offload": True, "vae_cpu_offload": False, "text_encoder_cpu_offload": True, "pin_cpu_memory": True},
    )
    dataset_dir = "examples/datasets/lingbotworld2"
    scene = (
        "A serene lakeside scene with a lone tree standing in calm water, "
        "surrounded by distant snow-capped mountains under a bright blue sky "
        "with drifting white clouds — gentle ripples reflect the tree and sky, "
        "creating a tranquil, meditative atmosphere."
    )
    gen.generate_video(
        scene,
        **{
            "image_path": f"{dataset_dir}/image.jpg",
            "action_path": dataset_dir,
            "output_path": "video_samples_lingbotworld_fast",
            "save_video": True,
            "num_frames": 81,
            "height": 480,
            "width": 832,
        },
    )


if __name__ == "__main__":
    main()
