from fastvideo import VideoGenerator

SCENES = (
    "A large metal cylinder is seen pressing down on a pile of Oreo cookies, flattening them as if they were under a hydraulic press.",
    "A large metal cylinder is seen compressing colorful clay into a compact shape, demonstrating the power of a hydraulic press.",
)


def main() -> None:
    gen = VideoGenerator.from_pretrained(
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        **{
            "num_gpus": 1,
            "dit_cpu_offload": False,
            "vae_cpu_offload": True,
            "text_encoder_cpu_offload": True,
            "pin_cpu_memory": True,
            "lora_path": "checkpoints/wan_t2v_finetune_lora/checkpoint-160/transformer",
            "lora_nickname": "crush_smol",
        },
    )
    gen.unmerge_lora_weights()
    render_cfg = {"height": 480, "width": 832, "num_frames": 77, "guidance_scale": 6.0, "num_inference_steps": 50, "seed": 42, "output_path": "./lora_out", "save_video": True}
    for text in SCENES:
        gen.generate_video(text, **render_cfg)


if __name__ == "__main__":
    main()
