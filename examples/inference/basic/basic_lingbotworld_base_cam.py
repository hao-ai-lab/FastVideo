from fastvideo import VideoGenerator
from fastvideo.models.dits.lingbotworld.cam_utils import prepare_camera_embedding


def main() -> None:
    gen = VideoGenerator.from_pretrained(
        "FastVideo/LingBot-World-Base-Cam-Diffusers",
        **{"num_gpus": 1, "use_fsdp_inference": False, "dit_cpu_offload": True, "vae_cpu_offload": False, "text_encoder_cpu_offload": True, "pin_cpu_memory": True},
    )
    plucker, frames = prepare_camera_embedding(
        action_path="examples/inference/basic/lingbotworld_examples/00",
        num_frames=81,
        height=480,
        width=832,
        spatial_scale=8,
    )
    scene = (
        "The video presents a soaring journey through a fantasy jungle. The wind whips past the rider's "
        "blue hands gripping the reins, causing the leather straps to vibrate. The ancient gothic castle "
        "approaches steadily, its stone details becoming clearer against the backdrop of floating islands "
        "and distant waterfalls."
    )
    gen.generate_video(
        scene,
        **{
            "image_path": "https://raw.githubusercontent.com/Robbyant/lingbot-world/main/examples/00/image.jpg",
            "output_path": "video_samples_lingbotworld",
            "save_video": True,
            "num_frames": frames,
            "height": 480,
            "width": 832,
            "c2ws_plucker_emb": plucker,
        },
    )


if __name__ == "__main__":
    main()
