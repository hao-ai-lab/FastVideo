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

export const projects = [
  {
    name: "Dreamverse Harness",
    href: "https://github.com/fastvideo-project/dreamverse-harness",
    what: "An agent, a canvas and a timeline for making whole films locally.",
  },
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
