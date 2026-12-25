# SPDX-License-Identifier: Apache-2.0
from fastvideo import VideoGenerator


def main() -> None:
    load_cfg = dict(
        num_gpus=1,
        use_fsdp_inference=False,
        dit_cpu_offload=True,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        pin_cpu_memory=True,
    )
    gen = VideoGenerator.from_pretrained("FastVideo/Wan2.2-S2V-14B-Diffusers", **load_cfg)
    scene = (
        "A woman in a recording studio singing into a condenser microphone, "
        "warm key light from the left, shallow depth of field, medium close-up, "
        "subtle head movement in time with the music."
    )
    render_cfg = dict(
        image_path="https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/examples/i2v_input.JPG",
        audio_path="https://raw.githubusercontent.com/Wan-Video/Wan2.2/main/examples/talk.wav",
        output_path="video_samples_wan_s2v",
        save_video=True,
        height=480,
        width=832,
        num_frames=81,
        fps=16,
        guidance_scale=5.0,
        num_inference_steps=40,
    )
    gen.generate_video(scene, **render_cfg)


if __name__ == "__main__":
    main()
