# Adapted from SGLang (https://github.com/sgl-project/sglang)
"""``fastvideo bench``: benchmark a running FastVideo OpenAI-compatible server."""

import argparse
from typing import cast

from fastvideo.entrypoints.cli.cli_types import CLISubcommand
from fastvideo.logger import init_logger
from fastvideo.utils import FlexibleArgumentParser

logger = init_logger(__name__)


class BenchSubcommand(CLISubcommand):

    def __init__(self) -> None:
        self.name = "bench"
        super().__init__()

    def cmd(self, args: argparse.Namespace) -> None:
        import asyncio
        from fastvideo.entrypoints.cli.bench_serving import benchmark
        asyncio.run(benchmark(args))

    def validate(self, args: argparse.Namespace) -> None:
        pass

    def subparser_init(self, subparsers: argparse._SubParsersAction) -> FlexibleArgumentParser:
        parser = subparsers.add_parser(
            "bench",
            help="Benchmark a running FastVideo server",
            usage="fastvideo bench [--dataset vbench] [--num-prompts N] [--port PORT]",
        )
        add = parser.add_argument
        add("--backend", type=str, default=None, help="DEPRECATED: will be ignored.")
        add("--base-url",
            type=str,
            default=None,
            help="Base URL of the server (e.g., http://localhost:8000). Overrides host/port.")
        add("--host", type=str, default="localhost")
        add("--port", type=int, default=8000)
        add("--model", type=str, default="default")
        add("--dataset", type=str, default="vbench", choices=["vbench", "random"])
        add("--task",
            type=str,
            default=None,
            choices=["text-to-video", "image-to-video", "text-to-image", "image-to-image", "video-to-video"])
        add("--dataset-path", type=str, default=None)
        add("--num-prompts", type=int, default=10)
        add("--max-concurrency", type=int, default=1)
        add("--request-rate", type=float, default=float("inf"))
        for name in ("--width", "--height", "--num-frames", "--fps"):
            add(name, type=int, default=None)
        add("--output-file", type=str, default=None)
        add("--disable-tqdm", action="store_true")
        add("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
        return cast(FlexibleArgumentParser, parser)


def cmd_init() -> list[CLISubcommand]:
    return [BenchSubcommand()]
