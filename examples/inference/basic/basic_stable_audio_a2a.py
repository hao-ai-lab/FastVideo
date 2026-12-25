# SPDX-License-Identifier: Apache-2.0
from fastvideo import VideoGenerator

INIT_AUDIO_PATH: str | None = None
INIT_AUDIO_STRENGTH = 0.6


def main() -> None:
    gen = VideoGenerator.from_pretrained("FastVideo/stable-audio-open-1.0-Diffusers", num_gpus=1)
    try:
        gen.generate_video(
            prompt="Change the piano to a cello playing the same notes",
            output_path="outputs_audio/stable_audio_a2a/output_a2a.wav",
            save_video=True,
            audio_end_in_s=6.0,
            init_audio=INIT_AUDIO_PATH,
            init_audio_strength=INIT_AUDIO_STRENGTH,
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
