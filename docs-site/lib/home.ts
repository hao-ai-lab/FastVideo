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
    what: "The engine. Run, fine-tune, distill and quantize open video models from one codebase.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "UniServe",
    mark: "uniserve",
    href: "https://github.com/hao-ai-lab/uniserve",
    what: "A serving engine built for FastH3 in production. Preview release.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "Dreamverse Harness",
    mark: "dreamverse",
    href: "https://github.com/fastvideo-project/dreamverse-harness",
    what: "An agent, a canvas and a timeline for making whole films on your own GPUs.",
    detail: "TypeScript, MIT",
  },
  {
    name: "FastVideo Apps",
    mark: "apps",
    href: "https://github.com/fastvideo-project/fastvideo-apps",
    what: "Realtime Dreamverse, FastVideo Studio and the endless livestream.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "FastVideo Eval",
    mark: "eval",
    href: "https://github.com/fastvideo-project/fastvideo-eval",
    what: "VBench, FVD, SSIM, audio metrics and video judges behind one Python API.",
    detail: "Python, Apache 2.0",
  },
];

/** What the engine does, each with the guide that explains it. */
export const jobs = [
  {
    name: "Generate",
    what: "Text, images, clips or a voice in, video with sound out. From Python, the command line, a server or ComfyUI.",
    href: "/inference/inference_quick_start",
  },
  {
    name: "Distill",
    what: "Cut a model from 50 steps to 8 or fewer, with sparse attention trained in.",
    href: "/distillation/dmd",
  },
  {
    name: "Quantize",
    what: "Train the 4-bit model instead of only converting it, so it fits a consumer GPU and still looks right.",
    href: "/training/attn_qat",
  },
  {
    name: "Fine-tune",
    what: "Full or LoRA training on your own videos, from one GPU to a cluster.",
    href: "/training/finetune",
  },
];

/** Shown in the thank-you section. Each is thanked for its support in README.md or in our posts. */
export const sponsors = [
  { name: "NVIDIA", logo: "nvidia", href: "https://www.nvidia.com/" },
  { name: "MBZUAI", logo: "mbzuai", href: "https://mbzuai.ac.ae/" },
  { name: "vLLM", logo: "vllm", href: "https://vllm.ai/" },
  { name: "Anyscale", logo: "anyscale", href: "https://www.anyscale.com/" },
  { name: "GMI Cloud", logo: "gmi-cloud", href: "https://www.gmicloud.ai/" },
];

/** Other teams' projects that build on FastVideo. Each says so in its own README. */
export const builtWith = [
  {
    name: "SGLang Diffusion",
    by: "SGLang",
    logo: "sglang",
    href: "https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen",
    what: "Image and video serving in SGLang. Its major components started as a fork of FastVideo.",
  },
  {
    name: "HY-WorldPlay",
    by: "Tencent Hunyuan",
    logo: "hunyuan",
    href: "https://github.com/Tencent-Hunyuan/HY-WorldPlay",
    what: "A world model you can walk through in real time, trained with FastVideo.",
  },
  {
    name: "DanceGRPO",
    by: "Zeyue Xue and others",
    href: "https://github.com/XueZeyue/DanceGRPO",
    what: "Reinforcement learning for image and video generation, developed on FastVideo.",
  },
  {
    name: "SRPO",
    by: "Tencent Hunyuan",
    logo: "hunyuan",
    href: "https://github.com/Tencent-Hunyuan/SRPO",
    what: "Aligns the whole diffusion trajectory with what people prefer.",
  },
  {
    name: "DCM",
    by: "Vchitect",
    logo: "vchitect",
    href: "https://github.com/Vchitect/DCM",
    what: "Two expert models, one for layout and one for detail, for few-step video.",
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
