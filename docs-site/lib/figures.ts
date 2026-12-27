/** Speed and usage figures. Each comes from the page it links to; counts were read on the date given. */
export const counted = "22 December 2026";
const post = (slug: string) => `https://haoailab.com/blogs/${slug}/`;

/** The four that open the page. */
export const figures = [
  {
    value: "6.7M+",
    what: "downloads of our models",
    detail: `91 models on Hugging Face, counted ${counted}`,
    href: "https://huggingface.co/FastVideo",
  },
  {
    value: "94×",
    what: "faster on one RTX 5090",
    detail: "A 5-second 480p clip: 170 s with Wan2.1 1.3B, 1.8 s with FastWan-QAD",
    href: post("fastwan-qad"),
  },
  {
    value: "4.6×",
    what: "faster in seven weeks, same DGX Spark",
    detail: "A 5-second FastH3 clip with sound: 243 s in September, 52.6 s in October",
    href: post("fasth3-omni-local"),
  },
  {
    value: "11,000",
    what: "videos a day on eight GB200 GPUs",
    detail: "UniServe, on a mix of 5- to 15-second clips",
    href: post("uniserve-fasth3"),
  },
];

/** The same clip on the same GPU, before and after. Times are in seconds. */
export const results = [
  {
    date: "Feb 2025",
    model: "HunyuanVideo",
    clip: "720p, 5 s",
    gpu: "H100",
    before: 945,
    after: 317,
    against: "FlashAttention-3, denoising only",
    href: post("sta"),
  },
  {
    date: "Aug 2025",
    model: "FastWan2.1 14B",
    clip: "720p",
    gpu: "H200",
    before: 1746.5,
    after: 13,
    against: "Wan2.1, denoising only",
    href: post("fastvideo_post_training"),
  },
  {
    date: "Aug 2025",
    model: "FastWan2.1 1.3B",
    clip: "480p, 5 s",
    gpu: "H200",
    before: 95.21,
    after: 0.98,
    against: "Wan2.1, denoising only",
    href: post("fastvideo_post_training"),
  },
  {
    date: "Jun 2026",
    model: "FastWan-QAD 1.3B",
    clip: "480p, 5 s",
    gpu: "RTX 5090",
    before: 170,
    after: 1.8,
    against: "Wan2.1, start to finish",
    href: post("fastwan-qad"),
  },
  {
    date: "Aug 2026",
    model: "FastH3 Preview",
    clip: "768p with sound, 15 s",
    gpu: "B200",
    before: 678.7,
    after: 47.2,
    against: "MiniMax H3, start to finish",
    href: post("fasth3-preview"),
  },
  {
    date: "Sep 2026",
    model: "FastH3 Preview",
    clip: "576p with sound, 5 s",
    gpu: "DGX Spark",
    before: 1881,
    after: 268,
    against: "vLLM-Omni's public recipe",
    href: post("fasth3-local"),
  },
  {
    date: "Oct 2026",
    model: "FastH3",
    clip: "480p with sound, 5 s",
    gpu: "DGX Spark",
    before: 243,
    after: 52.6,
    against: "FastVideo, September release",
    href: post("fasth3-omni-local"),
  },
];

/** Seconds of work for each second of video, start to finish. `month` counts from January 2025. */
export const speeds = [
  { month: 1.5, rate: 960 / 5, name: "HunyuanVideo 720p", gpu: "1 × H100", ours: false },
  { month: 1.5, rate: 960 / 5 / 2.98, name: "with our attention", gpu: "1 × H100", ours: true },
  { month: 7, rate: 21 / 5, name: "FastWan 480p", gpu: "1 × RTX 4090", ours: true },
  { month: 7, rate: 5 / 5, name: "FastWan 480p", gpu: "1 × H200", ours: true },
  { month: 14.3, rate: 4.55 / 5, name: "LTX-2.3 1080p", gpu: "1 × B200", ours: true },
  { month: 17.5, rate: 170 / 5, name: "Wan2.1 480p", gpu: "1 × RTX 5090", ours: false },
  { month: 17.5, rate: 1.8 / 5, name: "FastWan-QAD 480p", gpu: "1 × RTX 5090", ours: true },
  { month: 20.3, rate: 243 / 5, name: "FastH3 480p", gpu: "1 × DGX Spark", ours: true },
  { month: 21.6, rate: 52.6 / 5, name: "FastH3 480p", gpu: "1 × DGX Spark", ours: true },
  { month: 21, rate: 3.1 / 5, name: "FastH3 768p", gpu: "8 × GB200", ours: true },
];
