# Build with FastVideo

FastVideo is the inference and post-training framework. The full applications
built on it live in their own repositories, so this page maps the library to
those apps.

Use it when you want to run or build a complete video application rather than
call the library directly. To generate a video with the Python API or CLI, start
with the [quick start](getting_started/quick_start.md).

## DreamVerse Harness

[DreamVerse Harness](https://github.com/fastvideo-project/dreamverse-harness)
is the open-source AI filmmaking app built on FastVideo. It streams a video as it
is generated and lets a director edit the prompt while generation runs ("vibe
directing"), on your own GPUs.

- [Repository and quick start](https://github.com/fastvideo-project/dreamverse-harness)
- [Live demo](https://dreamverse.fastvideo.org/)
- [Release blog](https://haoailab.com/blogs/dreamverse-harness/)

Install and launch instructions live in the Harness repository and move faster
than this guide, so follow its README rather than a copy here.

### Reference runtime

FastVideo keeps the first-party reference runtime in this repository under
[`apps/dreamverse/`](https://github.com/hao-ai-lab/FastVideo/tree/main/apps/dreamverse).
It ships a backend (`dreamverse-server`) and a web UI, and it covers a local GPU,
a self-hosted B200 server over SSH, Docker, and serverless Modal. New app work
belongs in the Harness repository; the in-tree runtime stays as a reference.

## Serving engines

- [UniServe](https://github.com/hao-ai-lab/uniserve): a unified serving engine
  for FastH3-class video models, released alongside FastVideo.
- FastVideo's own OpenAI-compatible server and streaming WebSocket contract are
  documented under [Server contracts](design/server_contracts/index.md), for
  serving FastVideo from your own app.

## Next steps

- [Quick start](getting_started/quick_start.md): generate your first video with
  the library.
- [Installation](getting_started/installation.md): platform-specific installs.
- [Server contracts](design/server_contracts/index.md): build your own client or
  service on top of FastVideo.
