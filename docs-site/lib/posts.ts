/** FastVideo posts published on the Hao AI Lab blog, newest first. New posts go in docs/blog/ instead. */
const labBlog = "https://haoailab.com/blogs";

export interface Post {
  slug: string;
  title: string;
  /** YYYY-MM-DD */
  date: string;
  summary: string;
  href: string;
}

const lab: Omit<Post, "href">[] = [
  {
    slug: "fastpan2",
    title: "FastPAN2: Distilling a 29B World Model to 8 Steps with VSA2",
    date: "2026-12-09",
    summary:
      "How PAN 2's 100-forward sampler became 8 sparse forwards: the recipe, the attention, the data and the results.",
  },
  {
    slug: "fastkandinsky-6-qad",
    title: "FastKandinsky 6 QAD",
    date: "2026-11-24",
    summary: "Kandinsky 6 Pro in 4-bit on an RTX 5090: 30× faster than the BF16 base model, with 39% less peak memory.",
  },
  {
    slug: "dreamverse-harness",
    title: "Dreamverse Harness: Local-First AI Filmmaking on Your Own GPUs",
    date: "2026-11-19",
    summary: "An open-source agent harness that takes local video generation from single clips to complete films.",
  },
  {
    slug: "pika-h3-flex",
    title: "Pika H3 Flex in FastVideo: 7x Faster, and Near Real Time in 4-bit",
    date: "2026-11-03",
    summary:
      "Pika H3 Flex runs up to 7x faster than the official code, with new NVFP4 weights trained by distillation.",
  },
  {
    slug: "fasth3-omni-local",
    title: "FastH3 Omni Goes Local: DGX Spark, RTX and Apple Silicon",
    date: "2026-10-21",
    summary: "The same reference-to-video requests, run end to end on DGX Spark, RTX GPUs and an Apple M5 Max.",
  },
  {
    slug: "fastvideo-omniref-update",
    title: "FastH3 Omni: Open-Source Reference-to-Video with Sound",
    date: "2026-10-20",
    summary: "Generate a finished video from a prompt plus images, video clips and a voice reference.",
  },
  {
    slug: "fasth3-v21",
    title: "FastH3-QAD-v2 and NVFP4 VAE Decoders",
    date: "2026-10-19",
    summary: "Training the 4-bit model instead of only calibrating it raises quality at the same size and memory use.",
  },
  {
    slug: "fasth3-rtx",
    title: "FastH3 on Consumer Hardware: RTX GPUs, DGX Spark and Macs",
    date: "2026-10-06",
    summary: "FastH3 V2 fits on one consumer machine. Also introduces FastH3 Trim, an experimental smaller model.",
  },
  {
    slug: "uniserve-fasth3",
    title: "FastVideo UniServe: Production Serving for FastH3 on NVIDIA Blackwell",
    date: "2026-09-29",
    summary:
      "The kernel, decoding and scheduling work behind serving FastH3 faster than real time on eight GB200 GPUs.",
  },
  {
    slug: "fasth3-local",
    title: "FastH3 Goes Local: DGX Spark and Apple Silicon",
    date: "2026-09-02",
    summary: "The first local release of FastH3, on one or two DGX Sparks and on Macs through MLX.",
  },
  {
    slug: "fasth3-preview",
    title: "FastH3 V1: Open-Weight 4-Step Sparse Distilled MiniMax H3",
    date: "2026-08-27",
    summary: "A four-step text-to-video-and-audio model distilled from MiniMax H3 with Video Sparse Attention.",
  },
  {
    slug: "fastmetal",
    title: "FastMetal-QAD: Fast Local Video Generation on Apple Silicon",
    date: "2026-08-10",
    summary: "Three open video models, 1.3B, 5B and 14B, that run natively on Macs through a new MLX runtime.",
  },
  {
    slug: "fastwan-qad",
    title: "FastWan-QAD: A 5-Second Video in 1.8 Seconds on One RTX 5090",
    date: "2026-06-15",
    summary: "Quantization-aware distillation, and the three Wan2.1 1.3B checkpoints trained with it.",
  },
  {
    slug: "fastvideo-dreamverse-release",
    title: "Open-Sourcing Dreamverse: Real-Time Vibe Directing",
    date: "2026-05-26",
    summary: "A self-hostable frontend and backend for real-time video generation with LTX-2 on one B200.",
  },
  {
    slug: "attn-qat",
    title: "Attn-QAT: Making 4-Bit Attention Actually Work",
    date: "2026-04-08",
    summary: "A systematic study of 4-bit quantization-aware training for attention.",
  },
  {
    slug: "dreamverse",
    title: "Into the Dreamverse: Vibe Directing in FastVideo",
    date: "2026-03-15",
    summary: "A prototype interface for steering a video in conversation while it generates.",
  },
  {
    slug: "fastvideo_realtime_1080p",
    title: "Create a 5s 1080p Video in 4.5s with FastVideo on a Single GPU",
    date: "2026-03-11",
    summary: "LTX-2.3 with sound, generated faster than it plays on one B200.",
  },
  {
    slug: "fastvideo_causalwan_preview",
    title: "CausalWan-MoE Preview: Applying Self-Forcing Distillation to Wan2.2",
    date: "2025-11-18",
    summary: "Progress on distilling Wan2.2-A14B into an autoregressive model, with a preview checkpoint.",
  },
  {
    slug: "fastvideo_post_training",
    title: "FastWan: Generating a 5-Second Video in 5 Seconds via Sparse Distillation",
    date: "2025-08-04",
    summary: "Sparse attention and step distillation trained together, with weights, recipe and dataset.",
  },
  {
    slug: "fastvideo",
    title: "FastVideo V1: A Unified Framework for Accelerated Video Generation",
    date: "2025-04-24",
    summary: "One consistent API across popular open video models.",
  },
  {
    slug: "sta",
    title: "Fast Video Generation with Sliding Tile Attention",
    date: "2025-02-18",
    summary: "The attention method that started the project.",
  },
];

export const labPosts: Post[] = lab.map((post) => ({ ...post, href: `${labBlog}/${post.slug}/` }));

const dayFormat = new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric", timeZone: "UTC" });
export const formatDay = (date: string) => dayFormat.format(new Date(date));
