# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
import time
from multiprocessing import Pool, cpu_count
from pathlib import Path

from tqdm import tqdm

from fastvideo.dataset.utils import read_video_tchw


def probe_video_fps(video_path: str | Path) -> float | None:
    """Read average FPS from a video container header via PyAV with decord fallback."""
    path_str = str(video_path)
    try:
        import av

        with av.open(path_str) as container:
            if container.streams.video:
                stream = container.streams.video[0]
                rate = stream.average_rate or stream.guessed_rate
                if rate and float(rate) > 0:
                    return float(rate)
    except Exception:
        pass
    try:
        import decord

        fps = float(decord.VideoReader(path_str).get_avg_fps())
        if fps > 0:
            return fps
    except Exception:
        pass
    return None


def get_video_info(video_path):
    num_frames, _, height, width = read_video_tchw(str(video_path)).shape
    fps = probe_video_fps(video_path) or 0
    # Only <root>/<folder>/<videos dir>/<name> paths are accepted.
    _, _, _, video_name = str(video_path).split("/")
    return {
        "path": video_name,
        "resolution": {"width": width, "height": height},
        "size": os.path.getsize(video_path),
        "fps": fps,
        "duration": num_frames / fps if fps > 0 else 0,
        "num_frames": num_frames
    }


def _read_lines(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} not found in {path.parent}")
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def prepare_dataset_json(folder_path, output_name="videos2caption.json", num_workers=None) -> None:
    """Prepare dataset information from a folder containing videos.txt and prompt.txt."""
    folder_path = Path(folder_path)
    prompts = _read_lines(folder_path / "prompt.txt")
    video_paths = _read_lines(folder_path / "videos.txt")
    if len(prompts) != len(video_paths):
        raise ValueError(f"Number of prompts ({len(prompts)}) does not match number of videos ({len(video_paths)})")

    process_args = [folder_path / video_path for video_path in video_paths]
    if num_workers is None:
        num_workers = max(1, cpu_count() - 1)  # Leave one CPU free

    start_time = time.time()
    with Pool(num_workers) as pool:
        dataset_info = list(
            tqdm(pool.imap(get_video_info, process_args), total=len(process_args), desc="Processing videos",
                 unit="video"))
    for result, prompt in zip(dataset_info, prompts):
        result["cap"] = [prompt]

    total_time = time.time() - start_time
    total_videos = len(dataset_info)
    print("\nProcessing completed:")
    print(f"Total videos processed: {total_videos}")
    print(f"Total time: {total_time:.2f} seconds")
    print(f"Average time per video: {total_time / total_videos if total_videos > 0 else 0:.2f} seconds")

    output_file = folder_path / output_name
    with open(output_file, 'w') as f:
        json.dump(dataset_info, f, indent=2)
    merge_file = folder_path / "merge.txt"
    with open(merge_file, 'w') as f:
        f.write(f"{folder_path}/videos,{output_file}\n")
    print(f"Dataset information saved to {output_file}")
    print(f"Merge file created at {merge_file}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Prepare video dataset information in JSON format')
    parser.add_argument('--data_folder', type=str, required=True,
                        help='Path to the folder containing videos and prompt.txt')
    parser.add_argument('--output', type=str, default='videos2caption.json',
                        help='Name of the output JSON file (default: videos2caption.json)')
    parser.add_argument('--workers', type=int, default=32, help='Number of worker processes (default: 16)')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_dataset_json(args.data_folder, args.output, args.workers)
