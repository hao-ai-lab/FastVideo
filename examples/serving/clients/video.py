# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import os
import time
from pathlib import Path

from openai import OpenAI


def main() -> None:
    env = os.environ
    with OpenAI(
        base_url=env.get("FASTVIDEO_BASE_URL", "http://127.0.0.1:8000/v1"),
        api_key=env.get("FASTVIDEO_API_KEY", "local"),
        timeout=60.0,
        max_retries=0,
    ) as api:
        job = api.videos.create(
            model=env.get("FASTVIDEO_MODEL", "fasth3"),
            prompt="A fox runs through fresh snow.",
        )
        print(f"Submitted {job.id}")

        end_at = time.monotonic() + 1800
        while job.status in ("queued", "in_progress"):
            left = end_at - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"Polling timed out; job {job.id} may still be running")
            time.sleep(min(2.0, left))
            left = end_at - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"Polling timed out; job {job.id} may still be running")
            job = api.videos.retrieve(job.id, timeout=min(60.0, left))

        if job.status != "completed":
            reason = job.error.message if job.error else job.status
            raise RuntimeError(f"Video {job.id} failed: {reason}")

        dest = Path(f"{job.id}.mp4")
        api.videos.download_content(job.id).write_to_file(dest)
        print(f"Saved {dest}")


if __name__ == "__main__":
    main()
