# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from fastvideo import VideoGenerator

REFERENCE_AUDIO_PATH = "path/to/your/loop.wav"
KEEP_SECONDS = 6.0
TOTAL_SECONDS = 12.0


def main() -> None:
    if not Path(REFERENCE_AUDIO_PATH).is_file():
        raise FileNotFoundError(
            f"REFERENCE_AUDIO_PATH={REFERENCE_AUDIO_PATH!r} does not exist. "
            "Edit this script to point at a real audio file (wav/mp3/mp4/m4a/flac) before running."
        )
    gen = VideoGenerator.from_pretrained("FastVideo/stable-audio-open-1.0-Diffusers", num_gpus=1)
    try:
        gen.generate_video(
            prompt="Steady lo-fi hip hop drum loop with vinyl crackle.",
            output_path="outputs_audio/stable_audio_inpaint/output_inpaint.wav",
            save_video=True,
            audio_end_in_s=TOTAL_SECONDS,
            inpaint_audio=REFERENCE_AUDIO_PATH,
            inpaint_mask=(KEEP_SECONDS, TOTAL_SECONDS),
        )
    finally:
        gen.shutdown()


if __name__ == "__main__":
    main()
