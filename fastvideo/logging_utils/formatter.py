# SPDX-License-Identifier: Apache-2.0
# adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/logging_utils/formatter.py
import logging


class NewLineFormatter(logging.Formatter):
    def __init__(self, fmt, datefmt=None, style="%"):
        super().__init__(fmt, datefmt, style)

    def format(self, record):
        rendered = super().format(record)
        if record.message:
            prefix = rendered.split(record.message)[0]
            rendered = rendered.replace("\n", f"\r\n{prefix}")
        return rendered
