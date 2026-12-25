from fastvideo import VideoGenerator

# I2V is triggered just by passing in an image_path argument
REQUESTS = (
    (
        "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. The fluffy-furred feline gazes directly at the camera with a relaxed expression. Blurred beach scenery forms the background featuring crystal-clear waters, distant green hills, and a blue sky dotted with white clouds. The cat assumes a naturally relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot highlights the feline's intricate details and the refreshing atmosphere of the seaside.",
        {"image_path": "https://huggingface.co/datasets/YiYiXu/testing-images/resolve/main/wan_i2v_input.JPG"},
    ),
    (
        "A majestic lion strides across the golden savanna, its powerful frame "
        "glistening under the warm afternoon sun. The tall grass ripples gently in "
        "the breeze, enhancing the lion's commanding presence. The tone is vibrant, "
        "embodying the raw energy of the wild. Low angle, steady tracking shot, "
        "cinematic.",
        {},
    ),
)


def main() -> None:
    load_cfg = dict(
        num_gpus=1,
        use_fsdp_inference=False,  # set to True if GPU is out of memory
        dit_cpu_offload=True,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,  # set to false if low CPU RAM or hit obscure "CUDA error: Invalid argument"
    )
    gen = VideoGenerator.from_pretrained("Wan-AI/Wan2.2-TI2V-5B-Diffusers", **load_cfg)
    for text, extra in REQUESTS:
        gen.generate_video(text, output_path="video_samples_wan2_2_5B_ti2v", save_video=True, **extra)


if __name__ == "__main__":
    main()
