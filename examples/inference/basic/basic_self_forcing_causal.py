from fastvideo import SamplingParam, VideoGenerator


def main() -> None:
    repo = "wlsaidhi/SFWan2.1-T2V-1.3B-Diffusers"
    gen = VideoGenerator.from_pretrained(
        repo,
        num_gpus=1,
        use_fsdp_inference=False,  # set to True if GPU is out of memory
        text_encoder_cpu_offload=False,
        dit_cpu_offload=False,
    )
    sp = SamplingParam.from_pretrained(repo)
    scene = (
        "A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes "
        "wide with interest. The playful yet serene atmosphere is complemented by soft "
        "natural light filtering through the petals. Mid-shot, warm and cheerful tones."
    )
    gen.generate_video(scene, output_path="video_samples_causal", save_video=True, sampling_param=sp)


if __name__ == "__main__":
    main()
