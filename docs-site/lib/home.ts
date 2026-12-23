/** Drawn by components/ProjectMark.astro. */
export type Mark = "fastvideo" | "uniserve" | "dreamverse" | "apps" | "eval";

interface Project {
  name: string;
  mark: Mark;
  href: string;
  what: string;
  detail: string;
}

/** Our own repositories. The first is shown largest. */
export const repositories: Project[] = [
  {
    name: "FastVideo",
    mark: "fastvideo",
    href: "https://github.com/hao-ai-lab/FastVideo",
    what: "The core engine. Inference, distillation, quantization and fine-tuning for leading open video models.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "UniServe",
    mark: "uniserve",
    href: "https://github.com/hao-ai-lab/uniserve",
    what: "High-throughput serving for FastH3. Runs production API traffic at Reactor and Nuva Lab.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "Dreamverse Harness",
    mark: "dreamverse",
    href: "https://github.com/fastvideo-project/dreamverse-harness",
    what: "AI filmmaking on your own GPUs, with an agent, a canvas and a timeline.",
    detail: "TypeScript, MIT",
  },
  {
    name: "FastVideo Apps",
    mark: "apps",
    href: "https://github.com/fastvideo-project/fastvideo-apps",
    what: "Interactive applications on FastVideo: Dreamverse, FastVideo Studio and Infinite Livestream.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "FastVideo Eval",
    mark: "eval",
    href: "https://github.com/fastvideo-project/fastvideo-eval",
    what: "Evaluation for video models. VBench, FVD, SSIM, audio metrics and video judges in one Python API.",
    detail: "Python, Apache 2.0",
  },
];

/** What the engine does, each with the guide that explains it. */
export const jobs = [
  {
    name: "Generate",
    what: "Text, image, video and audio to video with synchronized sound. Run it from Python, the command line, an OpenAI-compatible server or ComfyUI.",
    href: "/inference/inference_quick_start",
  },
  {
    name: "Distill",
    what: "Reduce 50-step models to 8 steps or fewer with DMD2, AnyFlow and Self-Forcing, combined with Video Sparse Attention.",
    href: "/distillation/dmd",
  },
  {
    name: "Quantize",
    what: "Quantization-aware training and distillation for NVFP4 and FP8, bringing large models to consumer GPUs.",
    href: "/training/attn_qat",
  },
  {
    name: "Fine-tune",
    what: "Full and LoRA fine-tuning on your own data, scaling to multi-node clusters with FSDP2 and sequence parallelism.",
    href: "/training/finetune",
  },
];

/** Shown in the thank-you section. Each is thanked for its support in README.md or in our posts. */
export const sponsors = [
  { name: "NVIDIA", logo: "nvidia", href: "https://www.nvidia.com/" },
  { name: "MBZUAI", logo: "mbzuai", href: "https://mbzuai.ac.ae/" },
  { name: "vLLM", logo: "vllm", href: "https://vllm.ai/" },
  { name: "Anyscale", logo: "anyscale", href: "https://www.anyscale.com/" },
];

/** The projects shown on the home page. Every project is in lib/used-by.ts. */
export const builtWith = [
  {
    name: "NVIDIA Dynamo",
    by: "NVIDIA",
    logo: "nvidia",
    href: "https://docs.nvidia.com/dynamo/v1.3.0/user-guides/diffusion/fastvideo",
    what: "Integrates FastVideo as a video generation backend for datacenter-scale serving.",
  },
  {
    name: "SGLang Diffusion",
    by: "SGLang",
    logo: "sglang",
    href: "https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen",
    what: "Image and video serving in SGLang, with major components forked from FastVideo.",
  },
  {
    name: "vLLM-Omni",
    by: "vLLM",
    logo: "vllm",
    href: "https://github.com/vllm-project/vllm-omni/tree/main/recipes/FastVideo",
    what: "Serves FastH3 and FastPAN2, with FastVideo's sparse attention built in.",
  },
  {
    name: "HY-WorldPlay",
    by: "Tencent Hunyuan",
    logo: "hunyuan",
    href: "https://github.com/Tencent-Hunyuan/HY-WorldPlay",
    what: "A real-time interactive world model, trained with FastVideo.",
  },
  {
    name: "MixGRPO",
    by: "Tencent Hunyuan",
    logo: "hunyuan",
    href: "https://github.com/Tencent-Hunyuan/MixGRPO",
    what: "Efficient reinforcement learning for flow-matching models. ECCV 2026.",
  },
  {
    name: "DanceGRPO",
    by: "Zeyue Xue and others",
    href: "https://github.com/XueZeyue/DanceGRPO",
    what: "Reinforcement learning for image and video generation, developed on FastVideo.",
  },
];

const venv = `uv venv --python 3.12 --seed
source .venv/bin/activate
`;
const clone = `git clone https://github.com/hao-ai-lab/FastVideo.git
cd FastVideo
`;

/** Shortened from docs/getting_started/installation/. */
export const install = [
  { name: "CUDA 12", lang: "bash", code: `${venv}\nUV_TORCH_BACKEND=cu126 uv pip install fastvideo` },
  { name: "CUDA 13", lang: "bash", code: `${venv}\nUV_TORCH_BACKEND=cu130 uv pip install fastvideo` },
  {
    name: "DGX Spark",
    lang: "bash",
    code: `${clone}
uv venv --python 3.12 --python-preference only-managed --seed
source .venv/bin/activate
git submodule update --init --recursive \\
    fastvideo-kernel/include/cutlass fastvideo-kernel/include/tk

UV_TORCH_BACKEND=cu130 uv pip install -e .`,
  },
  {
    name: "Apple silicon",
    lang: "bash",
    code: `${clone}
brew install ffmpeg
${venv}
uv pip install -e ".[mlx]"`,
  },
] as const;

export const usage = [
  {
    name: "Generate",
    lang: "python",
    code: `from fastvideo import VideoGenerator

generator = VideoGenerator.from_pretrained(
    "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
    num_gpus=1,
)
generator.generate_video(
    "A raccoon peers through a field of sunflowers.",
    output_path="videos/",
    save_video=True,
)`,
  },
  {
    name: "Distill",
    lang: "bash",
    code: `# Fewer steps for Wan2.1, with DMD2
NUM_GPUS=4 bash examples/train/run.sh \\
    examples/train/configs/distribution_matching/wan/dmd2_t2v.yaml`,
  },
  {
    name: "Fine-tune",
    lang: "bash",
    code: `# Wan2.1 on your own videos
NUM_GPUS=8 bash examples/train/run.sh \\
    examples/train/configs/fine_tuning/wan/t2v.yaml`,
  },
] as const;
