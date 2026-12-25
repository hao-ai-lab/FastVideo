from fastvideo import VideoGenerator

PROMPTS = (
    "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes "
    "wide with interest. The playful yet serene atmosphere is complemented by soft "
    "natural light filtering through the petals. Mid-shot, warm and cheerful tones.",
    "A majestic lion strides across the golden savanna, its powerful frame "
    "glistening under the warm afternoon sun. The tall grass ripples gently in "
    "the breeze, enhancing the lion's commanding presence. The tone is vibrant, "
    "embodying the raw energy of the wild. Low angle, steady tracking shot, "
    "cinematic.",
)


def main() -> None:
    engine_opts = dict(
        num_gpus=2,
        use_fsdp_inference=False,  # set to True if GPU is out of memory
        dit_cpu_offload=True,  # DiT need to be offloaded for MoE
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        # Set pin_cpu_memory to false if CPU RAM is limited and there're no frequent CPU-GPU transfer
        pin_cpu_memory=True,
    )
    gen = VideoGenerator.from_pretrained("Wan-AI/Wan2.2-T2V-A14B-Diffusers", **engine_opts)
    render_opts = dict(output_path="video_samples_wan2_2_14B_t2v", save_video=True, height=720, width=1280, num_frames=81)
    for text in PROMPTS:
        gen.generate_video(text, **render_opts)


if __name__ == "__main__":
    main()
