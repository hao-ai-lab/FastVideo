from fastvideo import PipelineConfig, VideoGenerator
from fastvideo.api.sampling_param import SamplingParam

SCENES = (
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
    repo = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
    pipe_cfg = PipelineConfig.from_pretrained(repo)
    pipe_cfg.text_encoder_precisions = ["fp16"]

    gen = VideoGenerator.from_pretrained(
        repo,
        **{
            "pipeline_config": pipe_cfg,
            "use_fsdp_inference": False,
            "dit_cpu_offload": True,
            "text_encoder_cpu_offload": True,
            "pin_cpu_memory": True,
            "disable_autocast": False,
            "num_gpus": 1,
        },
    )
    sp = SamplingParam.from_pretrained(repo)
    sp.num_frames, sp.height, sp.width = 25, 256, 256
    for text in SCENES:
        gen.generate_video(text, sampling_param=sp)


if __name__ == "__main__":
    main()
