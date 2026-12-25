import asyncio

import torch

from fastvideo.entrypoints.streaming_generator import StreamingVideoGenerator
from fastvideo.models.dits.matrixgame2.utils import expand_action_to_frames, get_current_action_async

DEMO_ROOT = "https://raw.githubusercontent.com/SkyworkAI/Matrix-Game/main/Matrix-Game-2/demo_images"
SELECTED_VARIANT = "base_distilled_model"
# variant: (model path, keyboard_dim, mode, image URL); templerun is keyboard only, no mouse
VARIANTS = {
    "base_distilled_model": ("FastVideo/Matrix-Game-2.0-Base-Distilled-Diffusers", 4, "universal", f"{DEMO_ROOT}/universal/0000.png"),
    "gta_distilled_model": ("FastVideo/Matrix-Game-2.0-GTA-Distilled-Diffusers", 2, "gta_drive", f"{DEMO_ROOT}/gta_drive/0000.png"),
    "templerun_distilled_model": ("FastVideo/Matrix-Game-2.0-TempleRun-Distilled-Diffusers", 7, "templerun", f"{DEMO_ROOT}/temple_run/0000.png"),
}


async def main() -> None:
    repo, kbd_dim, control_mode, init_img = VARIANTS[SELECTED_VARIANT]
    stream = StreamingVideoGenerator.from_pretrained(
        repo,
        num_gpus=1,
        use_fsdp_inference=False,  # set to True if GPU is out of memory
        dit_cpu_offload=True,  # DiT need to be offloaded for MoE
        vae_cpu_offload=False,
        text_encoder_cpu_offload=True,
        # Set pin_cpu_memory to false if CPU RAM is limited and there're no frequent CPU-GPU transfer
        pin_cpu_memory=True,
    )
    total_frames, block_limit = 597, 50
    stream.reset(
        **{
            "prompt": "",
            "image_path": init_img,
            "mouse_cond": torch.zeros((1, total_frames, 2)),
            "keyboard_cond": torch.zeros((1, total_frames, kbd_dim)),
            "grid_sizes": torch.tensor([150, 44, 80]),
            "num_frames": total_frames,
            "height": 352,
            "width": 640,
            "num_inference_steps": 50,
            "output_path": "video_samples_matrixgame2",
            "save_video": True,
        },
    )
    print("Initialization complete.")

    for idx in range(1, block_limit + 1):
        print(f"\n=== Block {idx}/{block_limit} ===")
        ctrl = await get_current_action_async(control_mode)
        kbd_step, mouse_step = expand_action_to_frames(ctrl, 12)
        await stream.step_async(kbd_step, mouse_step)
        reply = await asyncio.to_thread(input, "\nContinue? (y/n): ")
        if reply.lower() == "n":
            break

    stream.finalize()
    stream.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
