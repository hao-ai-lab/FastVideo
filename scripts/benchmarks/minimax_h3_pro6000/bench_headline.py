"""Headline e2e benchmark for the FastH3 local release: 480p 5 s and 768p 10 s.

usage: python bench_headline.py <run_name> <model_dir> <num_gpus> <nvfp4_profile|none> [--settings 480p5s,768p10s]

Protocol (RELEASE_PLAN §5): prompts latency-ceramics-005 + latency-harbor-005, one untimed warmup per
setting, then each prompt timed twice; e2e = generate_video wall time (encode + DiT + decode + mp4 write).
Per-stage times come from FASTVIDEO_STAGE_LOGGING. Clips and results.json go to <out>/<run_name>/,
and one W&B run per invocation (group headline-<model tag>) when WANDB_PROJECT is set.
"""
import argparse, json, os, statistics, time
from pathlib import Path

SETTINGS = {"480p5s": (832, 480, 124), "768p5s": (1344, 768, 124), "768p10s": (1344, 768, 243)}  # 17n+5 frames at 24 fps
PROMPT_IDS = ("latency-ceramics-005", "latency-harbor-005")


def _read_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    env_get = os.environ.get
    ap = argparse.ArgumentParser()
    ap.add_argument("run_name")
    ap.add_argument("model_dir")
    ap.add_argument("num_gpus", type=int)
    ap.add_argument("nvfp4_profile")
    ap.add_argument("--settings", default=env_get("HEADLINE_SETTINGS", "480p5s,768p10s"))
    ap.add_argument("--showcase", default=env_get("HEADLINE_SHOWCASE"),
                    help="JSON {key: prompt}: after timing, render each prompt at 480p5s for every seed")
    ap.add_argument("--showcase-seeds", default=env_get("HEADLINE_SHOWCASE_SEEDS", "1234,42"))
    ap.add_argument("--clip-prefix", default=env_get("HEADLINE_CLIP_PREFIX", "model"))
    ap.add_argument("--prompts", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "headline_prompts.json"))
    ap.add_argument("--out", default=env_get("HEADLINE_OUT", "headline"))
    ap.add_argument("--timed", type=int, default=2)
    ap.add_argument("--sparsity", type=float, help="default: the checkpoint contract's vsa_sparsity")
    a = ap.parse_args()
    if a.timed < 1:
        ap.error("--timed must be at least 1")

    contract = _read_json(os.path.join(a.model_dir, "fastvideo_inference.json"))
    steps = contract["dmd_denoising_steps"]
    sparsity = a.sparsity if a.sparsity is not None else float(contract.get("vsa_sparsity", 0.8))
    texts = _read_json(a.prompts)
    out_dir = os.path.join(a.out, a.run_name)
    os.makedirs(out_dir, exist_ok=True)

    engine = {
        "num_gpus": a.num_gpus, "use_fsdp_inference": False, "parallelism": {"tp_size": 1, "sp_size": a.num_gpus},
        "offload": dict.fromkeys(("dit", "dit_layerwise", "text_encoder", "vae", "pin_cpu_memory", "lazy_module_load"),
                                 False),
        "compile": {"enabled": False, "vae_enabled": env_get("HEADLINE_VAE_COMPILE", "1") == "1"},
    }
    if env_get("HEADLINE_BACKEND"):
        engine["execution_backend"] = env_get("HEADLINE_BACKEND")  # "ray" for multi-node
    if a.nvfp4_profile != "none":
        engine["quantization"] = {"transformer_quant": "NVFP4", "layer_profile": a.nvfp4_profile}
    experimental = {"attention_backend": "VIDEO_SPARSE_ATTN_H3", "VSA_sparsity": sparsity, "VSA_tile_size": 64,
                    "h3_sequential_load": False, "inference_torch_compile": False}
    if env_get("HEADLINE_VAE_PARALLEL") == "1" and a.num_gpus > 1:
        # Decode VAE tiles on every GPU instead of rank 0 only.
        experimental.update(vae_parallel_decode=True, vae_parallel_decode_strategy="gather")
    # Placement overrides for memory-limited GPUs, e.g. on a 32 GB RTX 5090:
    # HEADLINE_ENGINE_JSON='{"offload": {"text_encoder": true, "pin_cpu_memory": true}}'
    # HEADLINE_EXPERIMENTAL_JSON='{"h3_sequential_load": true}'
    for key, value in json.loads(env_get("HEADLINE_ENGINE_JSON", "{}")).items():
        if isinstance(value, dict) and isinstance(engine.get(key), dict):
            engine[key].update(value)
        else:
            engine[key] = value
    experimental.update(json.loads(env_get("HEADLINE_EXPERIMENTAL_JSON", "{}")))
    # HEADLINE_* switches (VAE_PARALLEL, ENGINE_JSON, ...) change the run, so record them with the rest.
    env = {k: v for k, v in os.environ.items() if k.startswith(("FASTVIDEO_", "PYTORCH_CUDA", "HEADLINE_"))}
    ids = {"model_dir": a.model_dir, "num_gpus": a.num_gpus, "nvfp4_profile": a.nvfp4_profile}
    run = None
    if env_get("WANDB_PROJECT"):
        import wandb
        run = wandb.init(project=env_get("WANDB_PROJECT"), entity=env_get("WANDB_ENTITY"), name=a.run_name,
                         group=env_get("HEADLINE_GROUP", "headline"), job_type="benchmark", dir=out_dir,
                         config={**ids, "dmd_steps": steps, "vsa_sparsity": sparsity, "settings": a.settings,
                                 "engine": engine, "experimental": experimental, "env": env,
                                 "device": env_get("HEADLINE_DEVICE", "")})

    from fastvideo import VideoGenerator
    t0 = time.perf_counter()
    generator = VideoGenerator.from_config(
        {"model_path": a.model_dir, "engine": engine, "pipeline": {"experimental": experimental}})
    results = {"run_name": a.run_name, **ids, "load_s": round(time.perf_counter() - t0, 1), "env": env,
               "engine": engine, "experimental": experimental, "settings": {}}

    def save():
        Path(out_dir, "results.json").write_text(json.dumps(results, indent=1))

    def render(prompt, setting, seed, path):
        width, height, frames = SETTINGS[setting]
        t = time.perf_counter()
        generator.generate_video(prompt=prompt, height=height, width=width, num_frames=frames, fps=24,
                                 guidance_scale=1.0, num_inference_steps=len(steps) + 1, seed=seed,
                                 output_path=path, save_video=True)
        return round(time.perf_counter() - t, 2)

    try:
        for name in a.settings.split(","):
            width, height, frames = SETTINGS[name]
            runs = []
            plan = [(PROMPT_IDS[0], True)] + [(pid, False) for _ in range(a.timed) for pid in PROMPT_IDS]
            for i, (pid, warmup) in enumerate(plan):
                path = os.path.join(out_dir, f"{name}_{pid}_{'warmup' if warmup else i}.mp4")
                wall = render(texts[pid], name, 1234, path)
                runs.append({"prompt": pid, "warmup": warmup, "e2e_s": wall, "path": path})
                print("RUN", name, pid, "warmup" if warmup else "timed", wall, flush=True)
                if run is not None and not warmup:
                    run.log({f"{name}/e2e_s": wall, f"{name}/{pid}": wandb.Video(path, fps=24, format="mp4")})
            timed = [r["e2e_s"] for r in runs if not r["warmup"]]
            median = statistics.median(timed)
            results["settings"][name] = {"width": width, "height": height, "frames": frames, "e2e_median_s": median,
                                         "e2e_min_s": min(timed), "runs": runs}
            print("SETTING", name, json.dumps(results["settings"][name]), flush=True)
            if run is not None:
                run.summary[f"{name}_e2e_median_s"] = median
            save()
        if a.showcase:
            # Gallery candidates: one clip per (prompt, seed) at 480p 5 s, named <prefix>-<key>[-s<seed>].mp4.
            showcase = _read_json(a.showcase)
            seeds = [int(x) for x in a.showcase_seeds.split(",")]
            os.makedirs(os.path.join(out_dir, "showcase"), exist_ok=True)
            results["showcase"] = []
            for seed in seeds:
                suffix = "" if seed == 1234 else f"-s{seed}"
                for key, text in showcase.items():
                    path = os.path.join(out_dir, "showcase", f"{a.clip_prefix}-{key}{suffix}.mp4")
                    wall = render(text, "480p5s", seed, path)
                    results["showcase"].append({"prompt": key, "seed": seed, "e2e_s": wall, "path": path})
                    print("SHOWCASE", key, seed, wall, flush=True)
                    save()
    finally:
        generator.shutdown()
    if run is not None:
        run.summary["load_s"] = results["load_s"]
        run.finish()
    print("HEADLINE_DONE", a.run_name, flush=True)


if __name__ == "__main__":
    main()
