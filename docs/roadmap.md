# Roadmap

What we are working on, by release. We aim for a release every two weeks. Work
that is not ready moves to the next one, so dates do not slip.

:::note
This is a draft. The maintainers have not agreed on it yet.
:::

## Direction

FastVideo makes open video models fast enough to use on hardware people own. Three
things follow from that:

- **Fewer steps.** Distillation that keeps quality while cutting the number of
  model calls.
- **Cheaper steps.** Sparse attention, low-precision weights and kernels tuned for
  each chip.
- **Real machines.** One RTX card, a DGX Spark or a Mac matters as much as a
  data-center node.

## Now: 0.3.0

- Regular releases from version tags, with release candidates and a
  [changelog](https://github.com/hao-ai-lab/FastVideo/releases).
- Merge the reviewed bug fixes that are waiting, starting with hangs, wrong output
  and lost training state.
- A new website, clearer contribution rules and a shorter review queue.

## Next: 0.4.0

- Batched requests in the inference server.
- Checked settings for each supported machine, with speed and memory.
- Performance tests for Wan, LTX and Cosmos on every release.
- Image-to-video distillation.

## Later

- TDM distillation.
- Low-precision training and distillation for LTX-2.3.
- Fused kernels for LTX, Cosmos and Kandinsky.
- A FlashInfer attention backend.
- The Muon optimizer in the trainer.

## Not planned

- Supporting every new video model. See the [model policy](contributing/model_policy.md).
- New work in the older `fastvideo/training` stack. New training work goes in
  `fastvideo/train`.

## Change this list

Open an issue that says who needs it and how we would know it worked. If you want
to build it yourself, say so.
