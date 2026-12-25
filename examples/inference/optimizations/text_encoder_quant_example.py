from __future__ import annotations

import argparse


def main(text_encoder_path: str) -> None:
    from fastvideo import VideoGenerator

    gen = VideoGenerator.from_pretrained(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        num_gpus=1,
        use_fsdp_inference=True,
        dit_cpu_offload=True,
        vae_cpu_offload=False,
        text_encoder_cpu_offload=False,
        override_text_encoder_quant="AbsMaxFP8",
        override_text_encoder_safetensors=text_encoder_path,
        pin_cpu_memory=True,
    )
    gen.generate_video(
        (
            "Summer beach vacation style, a white cat wearing sunglasses sits on a surfboard. "
            "The fluffy-furred feline gazes directly at the camera with a relaxed expression. "
            "Blurred beach scenery forms the background featuring crystal-clear waters, distant "
            "green hills, and a blue sky dotted with white clouds. The cat assumes a naturally "
            "relaxed posture, as if savoring the sea breeze and warm sunlight. A close-up shot "
            "highlights the feline's intricate details and the refreshing atmosphere of the seaside."
        ),
        output_path="video_samples_wan2_2_5B_ti2v",
        save_video=True,
        image_path="https://huggingface.co/datasets/YiYiXu/testing-images/resolve/main/wan_i2v_input.JPG",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text_encoder_path", type=str, required=True)
    main(ap.parse_args().text_encoder_path)
