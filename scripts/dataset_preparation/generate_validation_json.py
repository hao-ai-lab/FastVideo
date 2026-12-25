import argparse
import json
from pathlib import Path
import random


def generate_merged_validation_json(
    input_dir: str,
    output_file: str,
    num_elements: int = 64,
    num_frames: int = 77,
    height: int = 480,
    width: int = 832,
    num_inference_steps: int = 40,
) -> None:
    entries = json.loads((Path(input_dir) / "video2caption_replace.json").read_text(encoding="utf-8"))
    print(f"Number of elements in video2caption.json: {len(entries)}")

    rows = []
    for item in random.sample(entries, num_elements):
        assert item.get("cap") is not None, f"Caption is None for element: {item}"
        rows.append({
            "caption": item["cap"],
            "video_path": item.get("path", ""),
            "num_inference_steps": num_inference_steps,
            "height": height,
            "width": width,
            "num_frames": num_frames,
        })

    Path(output_file).write_text(json.dumps({"data": rows}, indent=2), encoding="utf-8")
    print(f"Generated validation JSON with {len(rows)} entries and saved to {output_file}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_type", choices=["merged"], required=True)
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--num_elements", type=int, default=64)
    parser.add_argument("--num_frames", type=int, default=77)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_inference_steps", type=int, default=40)
    args = parser.parse_args()

    if args.dataset_type == "merged":
        generate_merged_validation_json(
            args.input_dir,
            args.output_file,
            num_elements=args.num_elements,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width,
            num_inference_steps=args.num_inference_steps,
        )


if __name__ == "__main__":
    main()
