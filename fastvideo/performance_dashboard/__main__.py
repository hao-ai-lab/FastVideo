# SPDX-License-Identifier: Apache-2.0
"""Run the local performance dashboard server."""

from __future__ import annotations

import argparse

import uvicorn

from fastvideo import envs


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FastVideo performance dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    parser.add_argument(
        "--frontend-dist",
        default=None,
        help="Path to the built performance_dashboard frontend dist directory (from fastvideo-apps).",
    )
    args = parser.parse_args()
    if args.frontend_dist:
        envs.FASTVIDEO_PERFORMANCE_DASHBOARD_FRONTEND_DIST.set(args.frontend_dist)
    uvicorn.run(
        "fastvideo.performance_dashboard.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
