# SPDX-License-Identifier: Apache-2.0
from fastvideo import VideoGenerator
from fastvideo.api.sampling_param import SamplingParam

MODEL_ID = "KyleShao/Cosmos-Predict2.5-2B-Diffusers"
PROMPT = (
    "A nighttime city bus terminal gradually shifts from stillness to subtle movement. "
    "At first, multiple double-decker buses are parked under the glow of overhead lights, "
    "with a central bus labeled '87D' facing forward and stationary. "
    "As the video progresses, the bus in the middle moves ahead slowly, its headlights brightening the surrounding area "
    "and casting reflections onto adjacent vehicles. "
    "The motion creates space in the lineup, signaling activity within the otherwise quiet station. "
    "It then comes to a smooth stop, resuming its position in line. "
    "Overhead signage in Chinese characters remains illuminated, enhancing the vibrant, urban night scene."
)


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
    try:
        param = SamplingParam.from_pretrained(MODEL_ID)
        gen.generate_video(
            PROMPT,
            sampling_param=param,
            image_path="assets/images/bus_terminal.jpg",
            num_cond_frames=1,
            output_path="outputs_video/cosmos2_5_i2w.mp4",
            save_video=True,
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
