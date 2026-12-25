from fastvideo import VideoGenerator

OUTPUT_PATH = "video_samples_kandinsky5_i2v"
IMAGE_PATH = "assets/girl.png"
# Alternatives: kandinskylab/Kandinsky-5.0-I2V-Pro-sft-5s-Diffusers, kandinskylab/Kandinsky-5.0-I2V-Lite-5s-Diffusers
MODEL_ID = "kandinskylab/Kandinsky-5.0-I2V-Pro-distilled-5s-Diffusers"


def main() -> None:
    gen = VideoGenerator.from_pretrained(
        MODEL_ID,
        num_gpus=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    gen.generate_video(
        "A woman stands up and walks away",
        image_path=IMAGE_PATH,
        output_path=OUTPUT_PATH,
        save_video=True,
        height=1024,
        width=1024,
        num_frames=121,
    )


if __name__ == "__main__":
    main()
