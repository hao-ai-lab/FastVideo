import os
import time

from fastvideo import VideoGenerator
from fastvideo.api.sampling_param import SamplingParam

OUTPUT_PATH = "video_samples_dmd2"
MODEL_ID = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"
PROMPT_1 = (
    "A neon-lit alley in futuristic Tokyo during a heavy rainstorm at night. The puddles reflect glowing signs in kanji, "
    "advertising ramen, karaoke, and VR arcades. A woman in a translucent raincoat walks briskly with an LED umbrella. "
    "Steam rises from a street food cart, and a cat darts across the screen. Raindrops are visible on the camera lens, "
    "creating a cinematic bokeh effect."
)
PROMPT_2 = (
    "A majestic lion strides across the golden savanna, its powerful frame glistening under the warm afternoon sun. "
    "The tall grass ripples gently in the breeze, enhancing the lion's commanding presence. The tone is vibrant, "
    "embodying the raw energy of the wild. Low angle, steady tracking shot, cinematic."
)


def main() -> None:
    os.environ["FASTVIDEO_ATTENTION_BACKEND"] = "VIDEO_SPARSE_ATTN"

    t0 = time.perf_counter()
    gen = VideoGenerator.from_pretrained(
        MODEL_ID,
        num_gpus=1,
        use_fsdp_inference=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        VSA_sparsity=0.8,
    )
    t_load = time.perf_counter() - t0

    param = SamplingParam.from_pretrained(MODEL_ID)
    param.num_frames = 81

    t1 = time.perf_counter()
    gen.generate_video(PROMPT_1, output_path=OUTPUT_PATH, save_video=True, sampling_param=param)
    t_gen1 = time.perf_counter() - t1

    t2 = time.perf_counter()
    gen.generate_video(PROMPT_2, output_path=OUTPUT_PATH, save_video=True, num_frames=81)
    t_gen2 = time.perf_counter() - t2

    print(f"Time taken to load model: {t_load} seconds")
    print(f"Time taken to generate video: {t_gen1} seconds")
    print(f"Time taken to generate video2: {t_gen2} seconds")


if __name__ == "__main__":
    main()
