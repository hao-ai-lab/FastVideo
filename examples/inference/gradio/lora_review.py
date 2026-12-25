# SPDX-License-Identifier: Apache-2.0
"""Review whether a FastH3 adapter reproduces the checkpoint it was extracted from.

The question this page answers is not "is the video good" but "does base + adapter land
where the real checkpoint lands". So each row is one checkpoint, and the two players in
it are the checkpoint itself and base MiniMax-H3 with that checkpoint's adapter merged
in. They share a seed and a prompt, so anything you can see between them is the
adapter's approximation error and nothing else.

The base model at four steps sits at the top as the floor. It is not distilled, so it
should look clearly worse than everything below it -- if an adapter row looks like the
floor instead of like its checkpoint, the adapter did not land.

    python examples/inference/gradio/lora_review.py --runs /path/to/lora_review

Expects one directory per arm, each holding ``<index>_<case_id>.mp4``:

    <runs>/base/            <runs>/v1-true/     <runs>/v1-lora-r64/    ...
"""
from __future__ import annotations

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import gradio as gr

BASELINE_ARM = "base"


def _group_arms(arms: list[str]) -> tuple[list[tuple[str, str, str]], list[str]]:
    ordered = sorted(arms)
    paired: list[tuple[str, str, str]] = []
    consumed: set[str] = {BASELINE_ARM}
    for name in ordered:
        if not name.endswith("-true"):
            continue
        stem = name.removesuffix("-true")
        adapter = next((cand for cand in ordered if cand.startswith(f"{stem}-lora")), None)
        if adapter is None:
            continue
        paired.append((stem, name, adapter))
        consumed.update((name, adapter))
    unpaired = [a for a in ordered if a not in consumed]
    return paired, unpaired


def _video_meta(mp4: Path) -> str:
    size_mib = mp4.stat().st_size / float(1 << 20)
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,nb_read_packets,duration",
        "-count_packets", "-of", "json", str(mp4),
    ]
    try:
        raw = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
        stream = json.loads(raw)["streams"][0]
        frames = stream.get("nb_read_packets", "?")
        secs = float(stream.get("duration") or 0.0)
        return f"{stream['width']}x{stream['height']} · {frames}f · {secs:.1f}s · {size_mib:.1f} MiB"
    except (subprocess.CalledProcessError, KeyError, IndexError, json.JSONDecodeError, ValueError):
        return f"{size_mib:.1f} MiB"


class ReviewIndex:
    def __init__(self, root: Path, prompts_path: Path | None) -> None:
        self.root = root
        self.arms = sorted(p.name for p in root.iterdir() if p.is_dir())
        self.prompts: dict[str, str] = {}
        if prompts_path and prompts_path.exists():
            for idx, raw in enumerate(prompts_path.read_text(encoding="utf-8").splitlines()):
                if raw.strip():
                    self.prompts[f"{idx:03d}"] = json.loads(raw).get("prompt", "")

        self.clips: dict[str, dict[str, Path]] = {}
        for arm in self.arms:
            for clip in sorted((root / arm).glob("*.mp4")):
                case_idx = clip.stem.split("_", 1)[0]
                self.clips.setdefault(case_idx, {})[arm] = clip
        if not self.clips:
            raise SystemExit(f"no clips under {root}")

        self.labels: dict[str, str] = {}
        for idx in self.clips:
            snippet = " ".join(self.prompts.get(idx, "").split())[:90]
            self.labels[idx] = f"[{idx}] {snippet}..." if snippet else f"[{idx}]"
        self.label_to_idx = {lbl: idx for idx, lbl in self.labels.items()}


def _build_app(index: ReviewIndex, video_h: int) -> gr.Blocks:
    @lru_cache(maxsize=512)
    def _meta(path_str: str) -> str:
        return _video_meta(Path(path_str))

    def _slot_update(case_idx: str, arm: str, title: str):
        clip = index.clips.get(case_idx, {}).get(arm)
        if clip is None:
            return gr.update(value=None, label=f"{title} — not rendered")
        return gr.update(value=str(clip), label=f"{title} — {_meta(str(clip))}")

    vid_opts = {"height": video_h, "loop": True, "autoplay": False, "interactive": False}
    choices = list(index.labels.values())

    with gr.Blocks(title="FastH3 adapter review") as app:
        gr.Markdown(
            "# FastH3 adapter review\n"
            "Each row is one checkpoint: **left** is the real checkpoint, **right** is base "
            "MiniMax-H3 with that checkpoint's rank-64 adapter merged in. Same prompt, same "
            "seed, same sampler. Differences between the two are the adapter's approximation error.\n\n"
            "The top player is undistilled base MiniMax-H3 at four steps — the floor. Every "
            "row below it should look clearly better than that; an adapter that landed looks "
            "like its own left-hand player, not like the floor."
        )
        picker = gr.Dropdown(choices=choices, value=choices[0], label="Prompt")
        prompt_view = gr.Textbox(label="Prompt", lines=4, max_lines=6, interactive=False, show_copy_button=True)

        with gr.Row():
            floor_vid = gr.Video(label="base MiniMax-H3, 4 steps (floor)", **vid_opts)

        paired, unpaired = _group_arms(index.arms)
        slots: list[tuple[gr.Video, str, str]] = []
        for stem, ref_arm, lora_arm in paired:
            gr.Markdown(f"### {stem}")
            with gr.Row():
                v_ref = gr.Video(label=f"{stem} — checkpoint", **vid_opts)
                v_lora = gr.Video(label=f"{stem} — base + adapter", **vid_opts)
            slots.extend(((v_ref, ref_arm, "checkpoint"), (v_lora, lora_arm, "base + adapter")))

        if unpaired:
            gr.Markdown("### Other adapters (no matching checkpoint to compare against)")
            with gr.Row():
                for arm in unpaired:
                    slots.append((gr.Video(label=arm, **vid_opts), arm, arm))

        def _refresh(selected: str):
            cid = index.label_to_idx[selected]
            return [
                _slot_update(cid, BASELINE_ARM, "base, 4 steps"),
                gr.update(value=index.prompts.get(cid, "")),
                *[_slot_update(cid, arm, prefix) for _, arm, prefix in slots],
            ]

        targets = [floor_vid, prompt_view, *[widget for widget, _, _ in slots]]
        gr.on(triggers=[picker.change, app.load], fn=_refresh, inputs=picker, outputs=targets)

    return app


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--runs", default="/mnt/lustre/vlm-s4duan/arena_arms/lora_review")
    cli.add_argument("--prompts-file", default="/mnt/lustre/vlm-s4duan/FastVideo/prompts.jsonl")
    cli.add_argument("--host", default="0.0.0.0")
    cli.add_argument("--port", type=int, default=7865)
    cli.add_argument("--share", action="store_true")
    cli.add_argument("--video-height", type=int, default=420)
    opts = cli.parse_args()

    idx = ReviewIndex(Path(opts.runs).resolve(), Path(opts.prompts_file))
    print(f"arms: {idx.arms}\nprompts with output: {sorted(idx.clips)}")
    _build_app(idx, opts.video_height).launch(
        server_name=opts.host,
        server_port=opts.port,
        share=opts.share,
        allowed_paths=[str(idx.root)],
    )


if __name__ == "__main__":
    main()
