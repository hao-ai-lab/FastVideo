# SPDX-License-Identifier: Apache-2.0
from fastvideo import VideoGenerator


def main() -> None:
    gen = VideoGenerator.from_pretrained("FastVideo/stable-audio-open-small-Diffusers", num_gpus=1)
    try:
        gen.generate_video(
            prompt="Lo-fi hip hop instrumental with vinyl crackle and gentle piano.",
            output_path="outputs_audio/stable_audio_small/output_stable_audio_small.wav",
            save_video=True,
            audio_end_in_s=6.0,
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
