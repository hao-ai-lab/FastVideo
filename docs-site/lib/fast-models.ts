/** Every fast model we have released, by the family it was made from. Used by the home page and the model catalog. */
export interface FastModel {
  name: string;
  what: string;
  /** Hugging Face ids by format. The first is the main one. */
  weights: Record<string, string>;
}

export interface Family {
  name: string;
  /** A file in components/home/logos/. */
  logo: string;
  summary: string;
  collection: string;
  guide: string;
  models: FastModel[];
}

export const huggingFace = (id: string) => `https://huggingface.co/${id}`;
export const mainWeights = (model: FastModel) => Object.values(model.weights)[0];

export const families: Family[] = [
  {
    name: "MiniMax H3",
    logo: "minimax",
    summary: "Video with synchronized sound, from text, image, video and audio inputs.",
    collection: "https://huggingface.co/collections/FastVideo/fasth3-v2",
    guide: "/cookbook/minimax-h3",
    models: [
      {
        name: "FastH3 V2",
        what: "Text to video with sound, in 8 steps.",
        weights: {
          BF16: "FastVideo/FastVideo-FastH3-8-Step-V2",
          FP8: "FastVideo/FastVideo-FastH3-8-Step-V2-FP8",
          NVFP4: "FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4",
          "NVFP4 for consumer GPUs": "FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Consumer",
          ComfyUI: "FastVideo/FastVideo-FastH3-Comfy",
          "NVFP4 for ComfyUI": "FastVideo/FastVideo-FastH3-8-Step-V2-NVFP4-Comfy",
        },
      },
      {
        name: "FastH3 QAD v2",
        what: "Quantization-aware FastH3 V2 for a single GPU.",
        weights: {
          NVFP4: "FastVideo/FastH3-QAD-v2",
        },
      },
      {
        name: "FastH3 Omni",
        what: "Image, video and audio references to video, in 8 steps.",
        weights: {
          BF16: "FastVideo/FastVideo-FastH3-Omni-8-Step-V1",
          FP8: "FastVideo/FastH3-Omni-FP8",
          NVFP4: "FastVideo/FastH3-Omni-NVFP4-QAD",
          ComfyUI: "FastVideo/FastH3-Omni-Comfy",
          "FP8 for ComfyUI": "FastVideo/FastH3-Omni-FP8-Comfy",
          "NVFP4 for ComfyUI": "FastVideo/FastH3-Omni-NVFP4-QAD-Comfy",
          MLX: "FastVideo/FastH3-Omni-MLX",
        },
      },
      {
        name: "FastH3 Trim",
        what: "4.2× smaller than MiniMax H3, for GPUs from 8 GB.",
        weights: {
          BF16: "FastVideo/FastVideo-FastH3-Trim-8-Step",
          FP8: "FastVideo/FastVideo-FastH3-Trim-8-Step-FP8",
          NVFP4: "FastVideo/FastVideo-FastH3-Trim-8-Step-NVFP4",
          ComfyUI: "FastVideo/FastVideo-FastH3-Trim-Comfy",
          "MLX INT6": "FastVideo/FastVideo-FastH3-Trim-8-Step-MLX-INT6",
        },
      },
      {
        name: "FastH3 V1",
        what: "Text to video with sound, in 4 steps.",
        weights: {
          Sparse: "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree",
          "Sparse NVFP4": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree-NVFP4",
          Dense: "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree",
          LoRA: "FastVideo/FastVideo-FastH3-4-step-Preview-v1-LoRA",
          "MLX INT8": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree-MLX-INT8",
          "MLX INT6": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree-MLX-INT6",
          "MLX INT4": "FastVideo/FastVideo-FastH3-4-step-Preview-v1-Dense-DataFree-MLX-INT4",
        },
      },
      {
        name: "FastH3 VAE decoder",
        what: "NVFP4 video decoders, up to 15× faster.",
        weights: {
          NVFP4: "FastVideo/FastH3-NVFP4-VAE-Decoder",
        },
      },
    ],
  },
  {
    name: "Wan",
    logo: "wan",
    summary: "Text and image to video from 1.3B to 14B, on NVIDIA GPUs and Apple silicon.",
    collection: "https://huggingface.co/collections/FastVideo/fastwan",
    guide: "/cookbook/wan",
    models: [
      {
        name: "FastWan 2.2 5B",
        what: "Text and image to video at 720p, in 3 steps.",
        weights: {
          BF16: "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        },
      },
      {
        name: "FastWan 2.1 14B",
        what: "Text to video in 3 steps, with sparse attention.",
        weights: {
          BF16: "FastVideo/FastWan2.1-T2V-14B-Diffusers",
        },
      },
      {
        name: "FastWan 2.1 1.3B",
        what: "Compact text to video in 3 steps, with sparse attention.",
        weights: {
          FP32: "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
        },
      },
      {
        name: "FastWan QAD 1.3B",
        what: "Real-time 480p on one RTX 5090, in 3 steps.",
        weights: {
          NVFP4: "FastVideo/FastWan-QAD-1.3B",
          "NVFP4 with SageAttention2": "FastVideo/FastWan-QAD-1.3B-SA2",
          FP8: "FastVideo/FastWan-QAD-FP8-1.3B",
        },
      },
      {
        name: "FastMetal",
        what: "Quantized for Apple silicon, in 3 steps.",
        weights: {
          "1.3B": "FastVideo/FastMetal-1.3B-QAD",
          "5B": "FastVideo/FastMetal-5B-QAD",
          "14B": "FastVideo/FastMetal-14B-QAD",
        },
      },
      {
        name: "CausalWan 2.2 14B",
        what: "Autoregressive image to video. Preview release.",
        weights: {
          Preview: "FastVideo/CausalWan2.2-I2V-A14B-Preview-Diffusers",
        },
      },
    ],
  },
  {
    name: "Pika H3 Flex",
    logo: "pika",
    summary: "Pika's post-trained MiniMax H3, quantized to NVFP4.",
    collection: "https://huggingface.co/FastVideo/Pika-H3-Flex-NVFP4-QAD",
    guide: "/inference/pika_h3_flex",
    models: [
      {
        name: "Pika H3 Flex QAD",
        what: "Text and keyframes to video, NVFP4, in 6 steps.",
        weights: {
          NVFP4: "FastVideo/Pika-H3-Flex-NVFP4-QAD",
          "NVFP4 with 4-bit attention": "FastVideo/Pika-H3-Flex-NVFP4-FP4Attn-QAD",
        },
      },
    ],
  },
  {
    name: "PAN 2",
    logo: "ifm",
    summary: "IFM's world model, from text or a first frame.",
    collection: "https://huggingface.co/IFM/FastPAN2",
    guide: "/cookbook/pan/fastpan2",
    models: [
      {
        name: "FastPAN2",
        what: "World model with 5 to 20 second clips, in 8 steps.",
        weights: {
          BF16: "IFM/FastPAN2",
        },
      },
    ],
  },
  {
    name: "Kandinsky 6",
    logo: "kandinsky",
    summary: "Five-second clips with sound, from text or an image.",
    collection: "https://huggingface.co/collections/FastVideo/fastkandinsky-60-pro",
    guide: "/inference/fastkandinsky6",
    models: [
      {
        name: "FastKandinsky 6.0 Pro",
        what: "Video with sound, NVFP4, in 8 steps.",
        weights: {
          NVFP4: "kandinskylab/FastKandinsky-6.0-Pro-NVPF4-QAD",
        },
      },
    ],
  },
  {
    name: "HunyuanVideo",
    logo: "hunyuan",
    summary: "Tencent's text to video model.",
    collection: "https://huggingface.co/FastVideo/FastHunyuan",
    guide: "/cookbook/hunyuan",
    models: [
      {
        name: "FastHunyuan",
        what: "Text to video in 6 steps, down from 50.",
        weights: {
          Diffusers: "FastVideo/FastHunyuan-diffusers",
          "Original format": "FastVideo/FastHunyuan",
        },
      },
    ],
  },
  {
    name: "Mochi",
    logo: "mochi",
    summary: "Genmo's text to video model.",
    collection: "https://huggingface.co/FastVideo/FastMochi-diffusers",
    guide: "https://huggingface.co/FastVideo/FastMochi-diffusers",
    models: [
      {
        name: "FastMochi",
        what: "Text to video in 8 steps, down from 64.",
        weights: {
          Diffusers: "FastVideo/FastMochi-diffusers",
        },
      },
    ],
  },
];
