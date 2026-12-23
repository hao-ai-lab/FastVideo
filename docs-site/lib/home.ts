const blog = "https://haoailab.com/blogs";

/** Times are end to end and come from the linked post. Update the time, setup and source together. */
export const models = [
  {
    name: "FastH3 V2",
    what: "Text to video with synchronized sound, in eight steps.",
    time: "14.8 s",
    setup: "5 s at 832×480, one RTX 5090",
    source: `${blog}/fasth3-rtx/`,
    guide: "/cookbook/minimax-h3/fasth3-8step",
  },
  {
    name: "FastH3 Omni",
    what: "Video with sound from a prompt plus images, clips and a voice.",
    time: "62 s",
    setup: "5 s at 480p from one photo, one RTX 5090",
    source: `${blog}/fasth3-omni-local/`,
    guide: "/cookbook/minimax-h3/fasth3-omniref",
  },
  {
    name: "FastPAN2",
    what: "A 29B world model that continues from text or a first frame.",
    time: "4.71 s",
    setup: "10 s at 1248×704, eight B300s",
    source: `${blog}/fastpan2/`,
    guide: "/cookbook/pan/fastpan2",
  },
  {
    name: "FastKandinsky 6",
    what: "Text to video with sound, in 4-bit.",
    time: "61.3 s",
    setup: "121 frames at 768×512, one RTX 5090",
    source: `${blog}/fastkandinsky-6-qad/`,
    guide: "/inference/fastkandinsky6",
  },
  {
    name: "FastWan-QAD 1.3B",
    what: "Text to video, small enough for one consumer GPU.",
    time: "1.8 s",
    setup: "5 s at 480p, one RTX 5090",
    source: `${blog}/fastwan-qad/`,
    guide: "/fast-models",
  },
  {
    name: "FastMetal 5B",
    what: "Text to video, built for Apple Silicon.",
    time: "151 s",
    setup: "5 s at 720p, M4 Max with 36 GB",
    source: `${blog}/fastmetal/`,
    guide: "/getting_started/installation/mlx",
  },
];

/** Our own repositories. The first is shown largest. */
export const repositories = [
  {
    name: "FastVideo",
    href: "https://github.com/hao-ai-lab/FastVideo",
    what: "The main repository: inference, fine-tuning, distillation and quantization for open video models.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "UniServe",
    href: "https://github.com/hao-ai-lab/uniserve",
    what: "A serving engine built for FastH3 in production. Preview release.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "Dreamverse Harness",
    href: "https://github.com/fastvideo-project/dreamverse-harness",
    what: "An agent, a canvas and a timeline for making whole films on your own GPUs.",
    detail: "TypeScript, MIT",
  },
  {
    name: "FastVideo Apps",
    href: "https://github.com/fastvideo-project/fastvideo-apps",
    what: "Realtime Dreamverse, FastVideo Studio and the endless livestream.",
    detail: "Python, Apache 2.0",
  },
  {
    name: "FastVideo Eval",
    href: "https://github.com/fastvideo-project/fastvideo-eval",
    what: "VBench, FVD, SSIM, audio metrics and video judges behind one Python API.",
    detail: "Python, Apache 2.0",
  },
];

/** Shown in the thank-you section, in this order. */
export const sponsors = [
  { name: "NVIDIA", href: "https://www.nvidia.com/" },
  { name: "MBZUAI", href: "https://mbzuai.ac.ae/" },
];

/** Other teams' projects that build on FastVideo. */
export const projects = [
  {
    name: "SGLang Diffusion",
    href: "https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen",
    what: "Diffusion serving in SGLang, started from a fork of FastVideo.",
  },
  {
    name: "DanceGRPO",
    href: "https://github.com/XueZeyue/DanceGRPO",
    what: "Reinforcement learning for visual generation.",
  },
  {
    name: "SRPO",
    href: "https://github.com/Tencent-Hunyuan/SRPO",
    what: "Tencent Hunyuan's method for aligning diffusion with human preference.",
  },
  {
    name: "HY-WorldPlay",
    href: "https://github.com/Tencent-Hunyuan/HY-WorldPlay",
    what: "An action-conditioned world model trained with FastVideo.",
  },
  {
    name: "DCM",
    href: "https://github.com/Vchitect/DCM",
    what: "A dual-expert consistency model for video generation.",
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
