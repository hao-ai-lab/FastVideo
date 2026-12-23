/** Projects and papers by others. The README of each one says that it builds on, uses or credits FastVideo. */
export interface Work {
  name: string;
  what: string;
  href: string;
  /** arXiv id. */
  paper?: string;
  venue?: string;
}
const github = (repo: string) => `https://github.com/${repo}`;

export const usedBy: { id: string; name: string; what: string; works: Work[] }[] = [
  {
    id: "serving",
    name: "Serving and kernels",
    what: "Inference systems, kernels and platforms.",
    works: [
      {
        name: "NVIDIA Dynamo",
        what: "Integrates FastVideo as a video generation backend for datacenter-scale serving.",
        href: "https://docs.nvidia.com/dynamo/v1.3.0/user-guides/diffusion/fastvideo",
      },
      {
        name: "SGLang Diffusion",
        what: "Image and video serving in SGLang, with major components forked from FastVideo.",
        href: "https://github.com/sgl-project/sglang/tree/main/python/sglang/multimodal_gen",
      },
      {
        name: "vLLM-Omni",
        what: "Serves FastH3 and FastPAN2, with FastVideo's sparse attention built in as a backend.",
        href: "https://github.com/vllm-project/vllm-omni/tree/main/recipes/FastVideo",
      },
      {
        name: "Infinite Livestream",
        what: "A continuous FastH3 livestream by Reactor.",
        href: github("reactor-team/infinite-livestream"),
      },
      {
        name: "Anyscale AI infra cookbook",
        what: "Text-to-video serving with FastVideo, Ray Serve and Gradio.",
        href: github("anyscale/ai-infra-cookbook"),
      },
      {
        name: "HummingbirdXT",
        what: "Video diffusion acceleration by AMD, with a ROCm-optimized Video Sparse Attention kernel.",
        href: github("AMD-AGI/HummingbirdXT"),
      },
      {
        name: "KsanaDiT",
        what: "High-performance inference for video and image diffusion transformers, by Tencent.",
        href: github("Tencent/KsanaDiT"),
      },
      {
        name: "flex-block-attn",
        what: "A block sparse attention library by Tencent Hunyuan.",
        href: github("Tencent-Hunyuan/flex-block-attn"),
      },
    ],
  },
  {
    id: "worlds",
    name: "World models",
    what: "Interactive and controllable video generation.",
    works: [
      {
        name: "HY-WorldPlay",
        what: "A real-time interactive world model by Tencent Hunyuan, trained with FastVideo.",
        href: github("Tencent-Hunyuan/HY-WorldPlay"),
        paper: "2512.14614",
      },
      {
        name: "BiWM",
        what: "A training framework for bidirectional autoregressive video world models, built on FastVideo.",
        href: github("LynnReal-AI/BiWM"),
        paper: "2606.10135",
      },
      {
        name: "AnyWorld",
        what: "Egocentric world models that generalize across robot embodiments, by XPeng Robotics.",
        href: github("xpeng-robotics/AnyWorld"),
        paper: "2608.29242",
      },
      {
        name: "YUME",
        what: "Text-controlled interactive world generation.",
        href: github("stdstu12/YUME"),
        paper: "2512.22096",
      },
      {
        name: "minWM",
        what: "A full-stack open-source framework for real-time interactive world models.",
        href: github("shengshu-ai/minWM"),
        paper: "2605.30263",
      },
      {
        name: "DecMem",
        what: "Minute-long consistent world generation by Kling AI, using the Video Sparse Attention kernel.",
        href: github("KlingAIResearch/DecMem"),
        paper: "2605.31336",
        venue: "AAAI 2027",
      },
    ],
  },
  {
    id: "rewards",
    name: "Reinforcement learning",
    what: "Reward-based post-training for image and video models.",
    works: [
      {
        name: "DanceGRPO",
        what: "Reinforcement learning for image and video generation, developed on FastVideo.",
        href: github("XueZeyue/DanceGRPO"),
        paper: "2505.07818",
      },
      {
        name: "MixGRPO",
        what: "Efficient flow-based GRPO with mixed ODE and SDE sampling, by Tencent Hunyuan.",
        href: github("Tencent-Hunyuan/MixGRPO"),
        paper: "2507.21802",
        venue: "ECCV 2026",
      },
      {
        name: "SRPO",
        what: "Aligns the full diffusion trajectory with fine-grained human preference, by Tencent Hunyuan.",
        href: github("Tencent-Hunyuan/SRPO"),
        paper: "2509.06942",
      },
      {
        name: "BranchGRPO",
        what: "Stable and efficient GRPO with structured branching.",
        href: github("Fredreic1849/BranchGRPO"),
        paper: "2509.06040",
      },
      {
        name: "Granular-GRPO",
        what: "Fine-grained GRPO for precise preference alignment in flow models.",
        href: github("bcmi/Granular-GRPO"),
        paper: "2510.01982",
        venue: "CVPR 2026",
      },
      {
        name: "E-GRPO",
        what: "Reinforcement learning focused on high-entropy denoising steps.",
        href: github("shengjun-zhang/VisualGRPO"),
        paper: "2601.00423",
      },
      {
        name: "LeapAlign",
        what: "Post-training for flow-matching models at any generation step.",
        href: github("RockeyCoss/LeapAlign_Code"),
        paper: "2604.15311",
        venue: "CVPR 2026",
      },
      {
        name: "PhyMotion",
        what: "A structured 3D motion reward for physics-grounded human video.",
        href: github("h6kplus/PhyMotion"),
        paper: "2605.14269",
        venue: "NeurIPS 2026",
      },
      {
        name: "HY-Video-PRFL",
        what: "Video generation models as latent reward models, by Tencent Hunyuan.",
        href: github("Tencent-Hunyuan/HY-Video-PRFL"),
        paper: "2511.21541",
      },
      {
        name: "Auto-Rubric as Reward",
        what: "Explicit, rubric-based rewards for multimodal generation.",
        href: github("OpenEnvision/AutoRubric-as-Reward"),
        paper: "2605.08354",
      },
      {
        name: "FAIL",
        what: "Adversarial imitation learning for image generation.",
        href: github("HansPolo113/FAIL"),
        paper: "2602.12155",
      },
    ],
  },
  {
    id: "fast",
    name: "Distillation and efficiency",
    what: "Few-step generation and sparse attention.",
    works: [
      {
        name: "AAD-1",
        what: "One-step autoregressive video generation with asymmetric adversarial distillation.",
        href: github("AutoLab-SAI-SJTU/AAD-1"),
        paper: "2606.03972",
        venue: "ICML 2026",
      },
      {
        name: "DCM",
        what: "A dual-expert consistency model for efficient, high-quality video.",
        href: github("Vchitect/DCM"),
        paper: "2506.03123",
        venue: "ICCV 2025",
      },
      {
        name: "CausVid",
        what: "Fast autoregressive video models distilled from bidirectional diffusion.",
        href: github("tianweiy/CausVid"),
        paper: "2412.07772",
        venue: "CVPR 2025",
      },
      {
        name: "AccVideo",
        what: "Accelerated video diffusion with a synthetic dataset, built on FastVideo.",
        href: github("aejion/AccVideo"),
        paper: "2503.19462",
      },
      {
        name: "Perceptual Flow Matching",
        what: "Few-step generation with perceptual flow matching, built on FastVideo.",
        href: github("ZhaoChuyang/PFM"),
        paper: "2607.03524",
      },
      {
        name: "VORTA",
        what: "Efficient video diffusion with routed sparse attention.",
        href: github("wenhao728/VORTA"),
        paper: "2505.18809",
      },
    ],
  },
  {
    id: "models",
    name: "Models and training",
    what: "Video models and training frameworks.",
    works: [
      {
        name: "MoviiGen 1.1",
        what: "Cinematic-quality video generation, with a training framework built on FastVideo.",
        href: github("ZulutionAI/MoviiGen1.1"),
      },
      {
        name: "EditaLive",
        what: "Unified character video editing for live streaming, using FastVideo kernels.",
        href: github("GVCLab/EditaLive"),
        paper: "2608.27123",
        venue: "ICLR 2027",
      },
      {
        name: "UniVerse-1",
        what: "Unified audio and video generation by stitching expert models.",
        href: github("Dorniwang/UniVerse-1-code"),
        paper: "2509.06155",
      },
      {
        name: "MedGen",
        what: "Medical video generation with granular annotations.",
        href: github("FreedomIntelligence/MedGen"),
        paper: "2507.05675",
      },
      {
        name: "Zero-to-Wan",
        what: "A minimal codebase for fine-tuning Wan, by Bria.",
        href: github("Bria-AI/Zero-to-Wan"),
      },
    ],
  },
];

export const works = usedBy.flatMap((group) => group.works);
