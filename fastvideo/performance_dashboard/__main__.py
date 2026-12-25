# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse

import uvicorn

from fastvideo import envs


def main() -> None:
    cli = argparse.ArgumentParser(description="Run the FastVideo performance dashboard")
    cli.add_argument("--host", default="127.0.0.1")
    cli.add_argument("--port", type=int, default=8000)
    cli.add_argument("--reload", action="store_true")
    cli.add_argument(
        "--frontend-dist",
        default=None,
        help="Path to the built performance_dashboard frontend dist directory (from fastvideo-apps).",
    )
    opts = cli.parse_args()
    if opts.frontend_dist:
        envs.FASTVIDEO_PERFORMANCE_DASHBOARD_FRONTEND_DIST.set(opts.frontend_dist)
    uvicorn.run(
        "fastvideo.performance_dashboard.api:app",
        host=opts.host,
        port=opts.port,
        reload=opts.reload,
    )


if __name__ == "__main__":
    main()
