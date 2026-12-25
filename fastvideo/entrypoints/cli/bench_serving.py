# Adapted from SGLang
# (https://github.com/sgl-project/sglang/blob/main/python/sglang/multimodal_gen/benchmarks/bench_serving.py)
"""
Benchmark online serving for diffusion models (Image/Video Generation).

Example usage:
    fastvideo serve --config serve.yaml
    # the port must be the same as the server's port
    fastvideo bench --dataset vbench --num-prompts 20 --port 8000
"""

import argparse
import asyncio
import glob
import json
import os
import re
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import aiofiles
import aiohttp
import numpy as np
import requests
from tqdm.asyncio import tqdm

from fastvideo.logger import init_logger

logger = init_logger(__name__)


def is_dir_not_empty(path: str) -> bool:
    return os.path.isdir(path) and bool(os.listdir(path))


@dataclass
class RequestFuncInput:
    prompt: str
    api_url: str
    model: str
    width: int | None = None
    height: int | None = None
    num_frames: int | None = None
    fps: int | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    image_paths: list[str] | None = None
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class RequestFuncOutput:
    success: bool = False
    latency: float = 0.0
    error: str = ""
    start_time: float = 0.0
    response_body: dict[str, Any] = field(default_factory=dict)
    peak_memory_mb: float = 0.0
    queue_wait: float = 0.0


class BaseDataset(ABC):

    def __init__(self, args, api_url: str, model: str):
        self.args = args
        self.api_url = api_url
        self.model = model

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    def __getitem__(self, idx: int) -> RequestFuncInput:
        pass

    def _request(self, prompt: str, image_paths: list[str] | None = None) -> RequestFuncInput:
        return RequestFuncInput(
            prompt=prompt,
            api_url=self.api_url,
            model=self.model,
            width=self.args.width,
            height=self.args.height,
            num_frames=self.args.num_frames,
            fps=self.args.fps,
            image_paths=image_paths,
        )

    @abstractmethod
    def get_requests(self) -> list[RequestFuncInput]:
        pass


class VBenchDataset(BaseDataset):
    """Dataset loader for VBench prompts. Supports t2v, i2v."""

    T2V_PROMPT_URL = "https://raw.githubusercontent.com/Vchitect/VBench/master/prompts/prompts_per_dimension/subject_consistency.txt"
    I2V_DOWNLOAD_SCRIPT_URL = "https://raw.githubusercontent.com/Vchitect/VBench/master/vbench2_beta_i2v/download_data.sh"

    def __init__(self, args, api_url: str, model: str):
        super().__init__(args, api_url, model)
        self.cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "fastvideo")
        self.items = self._load_data()

    def _load_data(self) -> list[dict[str, Any]]:
        if self.args.task_name in ("text-to-video", "text-to-image", "video-to-video"):
            return self._load_t2v_prompts()
        if self.args.task_name in ("image-to-video", "image-to-image"):
            return self._load_i2v_data()
        raise ValueError(f"Illegal task name is found in VBenchDataset {self.args.task_name}")

    def _download_file(self, url: str, dest_path: str) -> None:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        resp = requests.get(url)
        resp.raise_for_status()
        with open(dest_path, "w") as f:
            f.write(resp.text)

    def _load_t2v_prompts(self) -> list[dict[str, Any]]:
        path = self.args.dataset_path
        if not path:
            path = os.path.join(self.cache_dir, "vbench_subject_consistency.txt")
            if not os.path.exists(path):
                logger.info("Downloading VBench T2V prompts to %s...", path)
                try:
                    self._download_file(self.T2V_PROMPT_URL, path)
                except Exception as e:
                    logger.info("Failed to download VBench prompts: %s", e)
                    return [{"prompt": "A cat sitting on a bench"}] * 50
        with open(path) as f:
            return self._resize_data([{"prompt": line.strip()} for line in f if line.strip()])

    def _auto_download_i2v_dataset(self) -> str | None:
        """Auto-download VBench I2V dataset and return the dataset directory."""
        cache_root = os.path.join(self.cache_dir, "vbench_i2v")
        vbench_i2v_dir = os.path.join(cache_root, "vbench2_beta_i2v")
        data_dir = os.path.join(vbench_i2v_dir, "data")
        info_json_path = os.path.join(data_dir, "i2v-bench-info.json")
        if (os.path.exists(info_json_path) and is_dir_not_empty(os.path.join(data_dir, "crop"))
                and is_dir_not_empty(os.path.join(data_dir, "origin"))):
            return vbench_i2v_dir

        logger.info("Downloading VBench I2V dataset to %s...", vbench_i2v_dir)
        try:
            script_path = os.path.join(cache_root, "download_data.sh")
            self._download_file(self.I2V_DOWNLOAD_SCRIPT_URL, script_path)
            os.chmod(script_path, 0o755)

            logger.info("Executing download_data.sh (this may take a while)...")
            import subprocess

            result = subprocess.run(["bash", script_path], cwd=cache_root, capture_output=True, text=True)
            if result.returncode != 0:
                raise RuntimeError(f"Download script failed: {result.stderr}")
            missing_packages = set(re.findall(r"(\S+): command not found", result.stderr))
            if missing_packages:
                package_list = ", ".join(f"'{cmd}'" for cmd in missing_packages)
                raise RuntimeError(
                    f"Download script failed because the following commands are not installed: {package_list}.\n"
                    "Please install them (e.g., on Ubuntu: `sudo apt install ...`) and try again.")
            logger.info("Successfully downloaded VBench I2V dataset to %s", vbench_i2v_dir)
        except Exception as e:
            logger.info("Failed to download VBench I2V dataset: %s", e)
            logger.info("Please manually download following instructions at:")
            logger.info("https://github.com/Vchitect/VBench/tree/master/vbench2_beta_i2v#22-download")
            return None

        return vbench_i2v_dir if os.path.exists(info_json_path) else None

    def _load_from_i2v_json(self, json_path: str) -> list[dict[str, Any]]:
        with open(json_path) as f:
            items = json.load(f)

        origin_dir = os.path.join(os.path.dirname(os.path.dirname(json_path)), "data", "origin")
        data = []
        for item in items:
            img_path = os.path.join(origin_dir, item.get("file_name", ""))
            if os.path.exists(img_path):
                data.append({"prompt": item.get("caption", ""), "image_path": img_path})
            else:
                logger.warning("Image not found: %s", img_path)

        logger.info("Loaded %d I2V samples from VBench I2V dataset", len(data))
        return data

    def _scan_directory_for_images(self, path: str) -> list[dict[str, Any]]:
        """Images in ``path`` and its ``data/origin`` subdirectory."""
        origin_dir = os.path.join(path, "data", "origin")
        directories = [path, origin_dir] if os.path.exists(origin_dir) else [path]
        files = [
            f for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp") for directory in directories
            for pattern in (ext, ext.upper()) for f in glob.glob(os.path.join(directory, pattern))
        ]
        return [{"prompt": os.path.splitext(os.path.basename(f))[0], "image_path": f} for f in files]

    def _create_dummy_data(self) -> list[dict[str, Any]]:
        logger.info("No I2V data found. Using dummy placeholders.")
        dummy_image = os.path.join(self.cache_dir, "dummy_image.jpg")
        if not os.path.exists(dummy_image):
            try:
                from PIL import Image

                os.makedirs(self.cache_dir, exist_ok=True)
                Image.new("RGB", (100, 100), color="red").save(dummy_image)
                logger.info("Created dummy image at %s", dummy_image)
            except ImportError:
                logger.info("PIL not installed, cannot create dummy image.")
                return []
        return [{"prompt": "A moving cat", "image_path": dummy_image}] * 10

    def _load_i2v_data(self) -> list[dict[str, Any]]:
        """Load I2V data from the user-provided path or the downloaded VBench dataset, else dummy data."""
        path = self.args.dataset_path or self._auto_download_i2v_dataset()
        if not path:
            return self._resize_data(self._create_dummy_data())

        for json_path in (os.path.join(path, "data", "i2v-bench-info.json"), path if path.endswith(".json") else None):
            if json_path and os.path.exists(json_path):
                try:
                    return self._resize_data(self._load_from_i2v_json(json_path))
                except Exception as e:
                    logger.info("Failed to load %s: %s", json_path, e)

        data = self._scan_directory_for_images(path) if os.path.isdir(path) else []
        return self._resize_data(data or self._create_dummy_data())

    def _resize_data(self, data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Repeat or cut the data to match num_prompts."""
        num_prompts = self.args.num_prompts
        if not num_prompts:
            return data
        if len(data) < num_prompts:
            data = data * ((num_prompts // len(data)) + 1)
        return data[:num_prompts]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> RequestFuncInput:
        item = self.items[idx]
        return self._request(item.get("prompt", ""), [item["image_path"]] if "image_path" in item else None)

    def get_requests(self) -> list[RequestFuncInput]:
        return [self[i] for i in range(len(self))]


class RandomDataset(BaseDataset):

    def __init__(self, args, api_url: str, model: str):
        super().__init__(args, api_url, model)
        self.num_prompts = args.num_prompts or 100

    def __len__(self) -> int:
        return self.num_prompts

    def __getitem__(self, idx: int) -> RequestFuncInput:
        return self._request(f"Random prompt {idx} for benchmarking diffusion models")

    def get_requests(self) -> list[RequestFuncInput]:
        return [self[i] for i in range(len(self))]


async def _add_image(data: aiohttp.FormData, name: str, img_path: str) -> str | None:
    """Attach an image file to the form; returns an error message when it does not exist."""
    if not os.path.exists(img_path):
        return f"Image file not found: {img_path}"
    async with aiofiles.open(img_path, "rb") as f:
        file_bytes = await f.read()
    data.add_field(name, file_bytes, filename=os.path.basename(img_path), content_type="application/octet-stream")
    return None


def _finish(output: RequestFuncOutput, pbar: tqdm | None, error: str | None = None) -> RequestFuncOutput:
    if error is not None:
        output.error, output.success = error, False
    if pbar:
        pbar.update(1)
    return output


async def async_request_image_sglang(
    input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> RequestFuncOutput:
    output = RequestFuncOutput(start_time=time.perf_counter())
    size = f"{input.width}x{input.height}" if input.width and input.height else None
    body: dict[str, Any]

    # Image edits with input images need multipart/form-data; text-to-image sends JSON.
    if input.image_paths:
        data = aiohttp.FormData()
        data.add_field("model", input.model)
        data.add_field("prompt", input.prompt)
        data.add_field("response_format", "b64_json")
        if size:
            data.add_field("size", size)
        for key, value in input.extra_body.items():
            data.add_field(key, str(value))
        for img_path in input.image_paths:
            error = await _add_image(data, "image", img_path)
            if error:
                return _finish(output, pbar, error)
        body = {"data": data}
    else:
        payload = {"model": input.model, "prompt": input.prompt, "n": 1, "response_format": "b64_json"}
        if size:
            payload["size"] = size
        payload.update(input.extra_body)
        body = {"json": payload}

    try:
        async with session.post(input.api_url, **body) as response:
            if response.status == 200:
                resp_json = await response.json()
                output.response_body = resp_json
                output.success = True
                if "peak_memory_mb" in resp_json:
                    output.peak_memory_mb = resp_json["peak_memory_mb"]
            else:
                output.error = f"HTTP {response.status}: {await response.text()}"
    except Exception as e:
        output.error = str(e)
        output.success = False

    output.latency = time.perf_counter() - output.start_time
    return _finish(output, pbar)


async def async_request_video_sglang(
    input: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None = None,
) -> RequestFuncOutput:
    output = RequestFuncOutput(start_time=time.perf_counter())
    size = f"{input.width}x{input.height}" if input.width and input.height else None
    body: dict[str, Any]

    # 1. Submit the job: multipart/form-data to upload an image, JSON otherwise.
    if input.image_paths:
        data = aiohttp.FormData()
        data.add_field("model", input.model)
        data.add_field("prompt", input.prompt)
        if size:
            data.add_field("size", size)
        if input.extra_body:
            data.add_field("extra_body", json.dumps(input.extra_body))
        if input.num_frames:
            data.add_field("num_frames", str(input.num_frames))
        if input.fps:
            data.add_field("fps", str(input.fps))
        error = await _add_image(data, "input_reference", input.image_paths[0])
        if error:
            return _finish(output, pbar, error)
        body = {"data": data}
    else:
        payload: dict[str, Any] = {"model": input.model, "prompt": input.prompt}
        if size:
            payload["size"] = size
        if input.num_frames:
            payload["num_frames"] = input.num_frames
        if input.fps:
            payload["fps"] = input.fps
        payload.update(input.extra_body)
        body = {"json": payload}

    try:
        async with session.post(input.api_url, **body) as response:
            if response.status != 200:
                return _finish(output, pbar, f"Submit failed HTTP {response.status}: {await response.text()}")
            job_id = (await response.json()).get("id")
    except Exception as e:
        return _finish(output, pbar, f"Submit exception: {str(e)}")
    if not job_id:
        return _finish(output, pbar, "No job_id returned")

    # 2. Poll for completion
    while True:
        try:
            async with session.get(f"{input.api_url}/{job_id}") as response:
                if response.status != 200:
                    output.success = False
                    output.error = f"Poll failed HTTP {response.status}: {await response.text()}"
                    break
                status_data = await response.json()
                status = status_data.get("status")
                if status == "completed":
                    output.success = True
                    output.response_body = status_data
                    if "peak_memory_mb" in status_data:
                        output.peak_memory_mb = status_data["peak_memory_mb"]
                    break
                if status == "failed":
                    output.success = False
                    output.error = f"Job failed: {status_data.get('error')}"
                    break
                await asyncio.sleep(1.0)  # queued or processing
        except Exception as e:
            output.success = False
            output.error = f"Poll exception: {str(e)}"
            break

    output.latency = time.perf_counter() - output.start_time
    return _finish(output, pbar)


async def limited_request(
    request_func: Callable[[RequestFuncInput, aiohttp.ClientSession, tqdm | None], Awaitable[RequestFuncOutput]],
    req: RequestFuncInput,
    session: aiohttp.ClientSession,
    pbar: tqdm | None,
    semaphore: asyncio.Semaphore | None,
    arrival_time: float,
) -> RequestFuncOutput:
    """Send `req` once a concurrency slot is free; `queue_wait` counts from `arrival_time`."""
    if semaphore is None:
        output = await request_func(req, session, pbar)
    else:
        async with semaphore:
            output = await request_func(req, session, pbar)
    output.queue_wait = output.start_time - arrival_time
    return output


def calculate_metrics(outputs: list[RequestFuncOutput], total_duration: float):
    success_outputs = [o for o in outputs if o.success]
    num_success = len(success_outputs)
    latencies = [o.latency for o in success_outputs]
    e2e_latencies = [o.queue_wait + o.latency for o in success_outputs]
    peak_memories = [o.peak_memory_mb for o in success_outputs if o.peak_memory_mb is not None and o.peak_memory_mb > 0]

    def stat(fn: Callable[..., Any], values: list[float], *args: float):
        return fn(values, *args) if values else 0

    return {
        "duration": total_duration,
        "completed_requests": num_success,
        "failed_requests": len(outputs) - num_success,
        "throughput_qps": num_success / total_duration if total_duration > 0 else 0,
        "latency_mean": stat(np.mean, latencies),
        "latency_median": stat(np.median, latencies),
        "latency_p99": stat(np.percentile, latencies, 99),
        "latency_p50": stat(np.percentile, latencies, 50),
        "e2e_latency_mean": stat(np.mean, e2e_latencies),
        "e2e_latency_median": stat(np.median, e2e_latencies),
        "e2e_latency_p99": stat(np.percentile, e2e_latencies, 99),
        "peak_memory_mb_max": stat(max, peak_memories),
        "peak_memory_mb_mean": stat(np.mean, peak_memories),
        "peak_memory_mb_median": stat(np.median, peak_memories),
    }


async def wait_for_service(base_url: str, timeout: int = 1200) -> None:
    logger.info("Waiting for service at %s...", base_url)
    start_time = time.time()
    async with aiohttp.ClientSession() as session:
        while True:
            try:
                async with session.get(f"{base_url}/health", timeout=aiohttp.ClientTimeout(total=1)) as resp:
                    if resp.status == 200:
                        logger.info("Service is ready.")
                        return
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass

            if time.time() - start_time > timeout:
                raise TimeoutError(f"Service at {base_url} did not start within {timeout} seconds.")
            await asyncio.sleep(1)


async def benchmark(args: argparse.Namespace) -> None:
    from huggingface_hub import model_info

    if args.base_url is None:
        args.base_url = f"http://{args.host}:{args.port}"
    await wait_for_service(args.base_url)

    try:
        async with aiohttp.ClientSession() as session, session.get(f"{args.base_url}/v1/model_info",
                                                                   timeout=aiohttp.ClientTimeout(total=5)) as resp:
            if resp.status == 200:
                info = await resp.json()
                if info.get("served_model_name"):
                    args.model = info["served_model_name"]
                elif info.get("model_path"):
                    args.model = info["model_path"]
                    logger.info("Updated model name from server: %s", args.model)
    except Exception as e:
        logger.info("Failed to fetch model info: %s. Using default: %s", e, args.model)

    task_name = model_info(args.model).pipeline_tag
    if args.task != task_name:
        logger.warning("Task from args %s is different from huggingface pipeline_tag %s, args.task will be ignored!",
                       args.task, task_name)

    if task_name in ("text-to-video", "image-to-video", "video-to-video"):
        api_url = f"{args.base_url}/v1/videos"
        request_func = async_request_video_sglang
    elif task_name in ("text-to-image", "image-to-image"):
        api_url = f"{args.base_url}/v1/images/{'edits' if task_name == 'image-to-image' else 'generations'}"
        request_func = async_request_image_sglang
    else:
        raise ValueError(
            f"The task name {task_name} of model {args.model} is not a valid task name for multimodal generation. Please check the model path."
        )
    args.task_name = task_name

    dataset: BaseDataset
    if args.dataset == "vbench":
        dataset = VBenchDataset(args, api_url, args.model)
    elif args.dataset == "random":
        dataset = RandomDataset(args, api_url, args.model)
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")

    logger.info("Loading requests...")
    requests_list = dataset.get_requests()
    logger.info("Prepared %d requests from %s dataset.", len(requests_list), args.dataset)

    semaphore = asyncio.Semaphore(args.max_concurrency) if args.max_concurrency is not None else None
    pbar = tqdm(total=len(requests_list), disable=args.disable_tqdm)

    async with aiohttp.ClientSession() as session:
        start_time = time.perf_counter()
        tasks = []
        for req in requests_list:
            arrival_time = start_time
            if args.request_rate != float("inf"):
                # Poisson process: inter-arrival times follow exponential distribution
                await asyncio.sleep(np.random.exponential(1.0 / args.request_rate))
                arrival_time = time.perf_counter()
            tasks.append(asyncio.create_task(limited_request(request_func, req, session, pbar, semaphore,
                                                             arrival_time)))
        outputs = await asyncio.gather(*tasks)
        total_duration = time.perf_counter() - start_time
    pbar.close()

    metrics = calculate_metrics(outputs, total_duration)

    def print_metrics(digits: int, rows: dict[str, str]) -> None:
        for label, key in rows.items():
            print(f"{label:<40} {metrics[key]:<15.{digits}f}")

    print(f"\n{' Serving Benchmark Result ':=^60}")
    print(f"{'Task:':<40} {task_name:<15}")
    print(f"{'Model:':<40} {args.model:<15}")
    print(f"{'Dataset:':<40} {args.dataset:<15}")

    print("-" * 50)
    print_metrics(2, {"Benchmark duration (s):": "duration"})
    print(f"{'Request rate:':<40} {str(args.request_rate):<15}")
    print(f"{'Max request concurrency:':<40} {str(args.max_concurrency) if args.max_concurrency else 'not set':<15}")
    print(f"{'Successful requests:':<40} {metrics['completed_requests']}/{len(requests_list):<15}")

    print("-" * 50)
    print_metrics(2, {"Request throughput (req/s):": "throughput_qps"})
    print_metrics(
        4, {
            "Latency Mean (s):": "latency_mean",
            "Latency Median (s):": "latency_median",
            "Latency P99 (s):": "latency_p99",
            "E2E Latency Mean, incl. queue (s):": "e2e_latency_mean",
            "E2E Latency Median, incl. queue (s):": "e2e_latency_median",
            "E2E Latency P99, incl. queue (s):": "e2e_latency_p99",
        })
    if metrics["peak_memory_mb_max"] > 0:
        print("-" * 50)
        print_metrics(
            2, {
                "Peak Memory Max (MB):": "peak_memory_mb_max",
                "Peak Memory Mean (MB):": "peak_memory_mb_mean",
                "Peak Memory Median (MB):": "peak_memory_mb_median",
            })
    print("=" * 60)

    if args.output_file:
        async with aiofiles.open(args.output_file, "w") as f:
            await f.write(json.dumps(metrics, indent=2))
        print(f"Metrics saved to {args.output_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark serving for diffusion models.")
    add = parser.add_argument
    add("--backend", type=str, default=None, help="DEPRECATED: --backend is deprecated and will be ignored.")
    add("--base-url",
        type=str,
        default=None,
        help="Base URL of the server (e.g., http://localhost:8000). Overrides host/port.")
    add("--host", type=str, default="localhost", help="Server host.")
    add("--port", type=int, default=8000, help="Server port.")
    add("--model", type=str, default="default", help="Model name.")
    add("--dataset", type=str, default="vbench", choices=["vbench", "random"], help="Dataset to use.")
    add("--task",
        type=str,
        choices=["text-to-video", "image-to-video", "text-to-image", "image-to-image", "video-to-video"],
        default=None,
        help="The task will be inferred from huggingface pipeline_tag. When huggingface pipeline_tag is not provided, "
        "--task will be used.")
    add("--dataset-path", type=str, default=None, help="Path to local dataset file (optional).")
    add("--num-prompts", type=int, default=10, help="Number of prompts to benchmark.")
    add("--max-concurrency", type=int, default=1, help="Maximum number of concurrent requests, default to `1`.")
    add("--request-rate",
        type=float,
        default=float("inf"),
        help="Number of requests per second. If this is inf, then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process to synthesize the request arrival times. Default is inf.")
    add("--width", type=int, default=None, help="Image/Video width.")
    add("--height", type=int, default=None, help="Image/Video height.")
    add("--num-frames", type=int, default=None, help="Number of frames (for video).")
    add("--fps", type=int, default=None, help="FPS (for video).")
    add("--output-file", type=str, default=None, help="Output JSON file for metrics.")
    add("--disable-tqdm", action="store_true", help="Disable progress bar.")
    add("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"], help="Log level.")

    asyncio.run(benchmark(parser.parse_args()))


if __name__ == "__main__":
    main()
