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
    gen = VideoGenerator.from_pretrained("Wan-AI/Wan2.2-Animate-14B-Diffusers", **load_cfg)
    render_cfg = dict(
        image_path="preprocessed/src_ref.png",
        pose_video_path="preprocessed/src_pose.mp4",
        face_video_path="preprocessed/src_face.mp4",
        output_path="video_samples_wan_animate",
        save_video=True,
        height=720,
        width=1280,
        num_frames=77,
        fps=30,
        guidance_scale=1.0,
        num_inference_steps=20,
    )
    gen.generate_video("视频中的人在做动作", **render_cfg)


if __name__ == "__main__":
    main()
