import os

from fastvideo import VideoGenerator
from fastvideo.pipelines.basic.kandinsky_s2v.stages import DEFAULT_PROMPT

# Kandinsky S2V 1.0: an avatar video from a reference frame plus a speech track.
# The output size follows the reference frame (the closest of 512x512, 768x512
# and 512x768) and the length follows the track, in 5 s chunks at 25 fps; the
# saved video carries the input track.
#
# Lite-distill (2B) runs on one 80 GB GPU with the text encoder offloaded. For
# Pro-distill (21B), set KANDINSKY_S2V_MODEL_PATH to
# kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers.
MODEL_PATH = os.environ.get("KANDINSKY_S2V_MODEL_PATH", "kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers")

IMAGE_PATH = os.environ.get("IMAGE_PATH", "https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/examples/i2v_input.JPG")
AUDIO_PATH = os.environ.get("AUDIO_PATH", "https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/examples/talk.wav")

OUTPUT_PATH = "video_samples_kandinsky_s2v"


def main():
    generator = VideoGenerator.from_pretrained(
        MODEL_PATH,
        num_gpus=1,
        use_fsdp_inference=False,
        dit_cpu_offload=False,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )

    # DEFAULT_PROMPT is the reference prompt the checkpoints were tuned with; describe the scene to change it.
    generator.generate_video(
        DEFAULT_PROMPT,
        image_path=IMAGE_PATH,
        audio_path=AUDIO_PATH,
        output_path=OUTPUT_PATH,
        save_video=True,
        seed=1024,
    )


if __name__ == "__main__":
    main()
