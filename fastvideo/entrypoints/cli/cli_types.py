# SPDX-License-Identifier: Apache-2.0
# adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/entrypoints/cli/types.py
from __future__ import annotations

import argparse

from fastvideo.utils import FlexibleArgumentParser


class CLISubcommand:
    name: str

    def cmd(self, args: argparse.Namespace) -> None:
        raise NotImplementedError

    def validate(self, args: argparse.Namespace) -> None:
        pass

    def subparser_init(self, subparsers: argparse._SubParsersAction) -> FlexibleArgumentParser:
        raise NotImplementedError
