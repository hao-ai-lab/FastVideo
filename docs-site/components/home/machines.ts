import dgxSpark from "./media/dgx-spark.webp";
import m4Max from "./media/m4-max.webp";
import rtx4090 from "./media/rtx-4090.webp";
import rtx5090 from "./media/rtx-5090.webp";
import rtxPro6000 from "./media/rtx-pro-6000.webp";

const clips =
  "https://github.com/hao-ai-lab/hao-ai-lab.github.io/releases/download/website-demo-media-v2/fasth3-rtx--img--videos--";

/** Clips and end-to-end times published in https://haoailab.com/blogs/fasth3-rtx/ (832x480, 5 s, with sound). */
export const machines = [
  {
    id: "rtx-pro-6000",
    name: "RTX PRO 6000",
    memory: "96 GB",
    model: "FastH3 V2, NVFP4",
    seconds: 13.5,
    clip: "rtx-pro-6000--v2-nvfp4",
    poster: rtxPro6000,
  },
  {
    id: "rtx-5090",
    name: "RTX 5090",
    memory: "32 GB",
    model: "FastH3 V2, NVFP4",
    seconds: 14.8,
    clip: "rtx5090--v2-nvfp4",
    poster: rtx5090,
  },
  {
    id: "rtx-4090",
    name: "RTX 4090",
    memory: "24 GB",
    model: "FastH3 V2, FP8",
    seconds: 54.6,
    clip: "rtx4090-24gb--v2-fp8",
    poster: rtx4090,
  },
  {
    id: "dgx-spark",
    name: "DGX Spark",
    memory: "128 GB unified",
    model: "FastH3 V2, NVFP4",
    seconds: 141.4,
    clip: "spark-1x--v2-nvfp4",
    poster: dgxSpark,
  },
  {
    id: "m4-max",
    name: "Mac, M4 Max",
    memory: "36 GB unified",
    model: "FastH3 Trim, INT6",
    seconds: 925.2,
    clip: "m4max--trim-int6",
    poster: m4Max,
  },
].map((machine) => ({ ...machine, clip: `${clips}${machine.clip}-corgi-weather.mp4` }));
