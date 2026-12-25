# SPDX-License-Identifier: Apache-2.0
# adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/entrypoints/cli/main.py
from __future__ import annotations

from fastvideo.entrypoints.cli.bench import cmd_init as bench_cmd_init
from fastvideo.entrypoints.cli.cli_types import CLISubcommand
from fastvideo.entrypoints.cli.generate import cmd_init as generate_cmd_init
from fastvideo.entrypoints.cli.router_serve import cmd_init as router_serve_cmd_init
from fastvideo.entrypoints.cli.serve import cmd_init as serve_cmd_init
from fastvideo.utils import FlexibleArgumentParser
from fastvideo.version import __version__


def cmd_init() -> list[CLISubcommand]:
    return [
        *generate_cmd_init(),
        *serve_cmd_init(),
        *router_serve_cmd_init(),
        *bench_cmd_init(),
    ]


def main() -> None:
    parser = FlexibleArgumentParser(description="FastVideo CLI")
    parser.add_argument("-v", "--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(required=False, dest="subparser")

    registry: dict[str, CLISubcommand] = {}
    for sub in cmd_init():
        sub.subparser_init(subparsers).set_defaults(dispatch_function=sub.cmd)
        registry[sub.name] = sub

    args, unknown = parser.parse_known_args()
    if unknown and args.subparser not in {"generate", "serve"}:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    args._unknown = unknown

    target = registry.get(args.subparser)
    if target is not None:
        target.validate(args)
        args.dispatch_function(args)
        return
    parser.print_help()


if __name__ == "__main__":
    main()
