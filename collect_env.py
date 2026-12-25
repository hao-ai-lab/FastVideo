# SPDX-License-Identifier: Apache-2.0

# type: ignore
# ruff: noqa
# code borrowed from https://github.com/pytorch/pytorch/blob/main/torch/utils/collect_env.py
# and vllm: https://github.com/vllm-project/vllm/blob/main/vllm/collect_env.py

# This script outputs relevant system environment info.
# Run it with: python collect_env.py
# Requires Python 3.10+ (matches fastvideo); uses shutil.which (Python 3.3+).
import datetime
import importlib.util
import locale
import os
import platform as std_platform
import re
import shutil
import subprocess
import sys
from collections import namedtuple

from fastvideo.envs import environment_variables

try:
    import torch
    TORCH_AVAILABLE = True
except (ImportError, NameError, AttributeError, OSError):
    TORCH_AVAILABLE = False

SystemEnv = namedtuple(
    "SystemEnv",
    [
        "torch_version",
        "is_debug_build",
        "cuda_compiled_version",
        "gcc_version",
        "clang_version",
        "cmake_version",
        "os",
        "libc_version",
        "python_version",
        "python_platform",
        "is_cuda_available",
        "cuda_runtime_version",
        "cuda_module_loading",
        "nvidia_driver_version",
        "nvidia_gpu_models",
        "cudnn_version",
        "pip_version",  # "pip" or "pip3"
        "pip_packages",
        "conda_packages",
        "hip_compiled_version",
        "hip_runtime_version",
        "miopen_runtime_version",
        "caching_allocator_config",
        "is_xnnpack_available",
        "cpu_info",
        "fastvideo_version",
        "fastvideo_build_flags",
        "gpu_topo",
        "env_vars",
    ],
)

DEFAULT_CONDA_PATTERNS = {
    "torch",
    "numpy",
    "mypy"
    "cudatoolkit",
    "soumith",
    "mkl",
    "magma",
    "triton",
    "optree",
    "nccl",
    "transformers",
    "accelerate",
    "peft",
    "zmq",
    "nvidia",
    "pynvml",
}

DEFAULT_PIP_PATTERNS = {
    "torch",
    "numpy",
    "mypy",
    "flake8",
    "triton",
    "optree",
    "onnx",
    "nccl",
    "transformers",
    "accelerate",
    "peft",
    "zmq",
    "nvidia",
    "pynvml",
}

env_info_fmt = ("PyTorch version: {torch_version}\n"
                "Is debug build: {is_debug_build}\n"
                "CUDA used to build PyTorch: {cuda_compiled_version}\n"
                "ROCM used to build PyTorch: {hip_compiled_version}\n\n"
                "OS: {os}\n"
                "GCC version: {gcc_version}\n"
                "Clang version: {clang_version}\n"
                "CMake version: {cmake_version}\n"
                "Libc version: {libc_version}\n\n"
                "Python version: {python_version}\n"
                "Python platform: {python_platform}\n"
                "Is CUDA available: {is_cuda_available}\n"
                "CUDA runtime version: {cuda_runtime_version}\n"
                "CUDA_MODULE_LOADING set to: {cuda_module_loading}\n"
                "GPU models and configuration: {nvidia_gpu_models}\n"
                "Nvidia driver version: {nvidia_driver_version}\n"
                "cuDNN version: {cudnn_version}\n"
                "HIP runtime version: {hip_runtime_version}\n"
                "MIOpen runtime version: {miopen_runtime_version}\n"
                "Is XNNPACK available: {is_xnnpack_available}\n\n"
                "CPU:\n"
                "{cpu_info}\n\n"
                "Versions of relevant libraries:\n"
                "{pip_packages}\n"
                "{conda_packages}\n"
                "FastVideo Version: {fastvideo_version}\n"
                "FastVideo Build Flags:\n"
                "{fastvideo_build_flags}\n"
                "GPU Topology:\n"
                "{gpu_topo}\n\n"
                "{env_vars}")


def get_platform():
    for tag in ("linux", "win32", "cygwin", "darwin"):
        if sys.platform.startswith(tag):
            return tag
    return sys.platform


def run(command):
    """Return (return-code, stdout, stderr)."""
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=type(command) is str)
    raw_out, raw_err = proc.communicate()
    encoding = "oem" if get_platform() == "win32" else locale.getpreferredencoding()
    stdout = raw_out.decode(encoding)
    # Keep the leading whitespace of `nvidia-smi topo -m`: it is meaningful.
    stdout = stdout.rstrip() if command == "nvidia-smi topo -m" else stdout.strip()
    return proc.returncode, stdout, raw_err.decode(encoding).strip()


def run_and_read_all(run_lambda, command):
    """Run command using run_lambda; reads and returns entire output if rc is 0."""
    code, text, _ = run_lambda(command)
    return text if code == 0 else None


def run_and_parse_first_match(run_lambda, command, regex):
    """Run command using run_lambda, returns the first regex match if it exists."""
    text = run_and_read_all(run_lambda, command)
    if text is None:
        return None
    found = re.search(regex, text)
    return found.group(1) if found else None


def run_and_return_first_line(run_lambda, command):
    text = run_and_read_all(run_lambda, command)
    return text.split("\n")[0] if text is not None else None


def get_conda_packages(run_lambda, patterns=None):
    wanted = DEFAULT_CONDA_PATTERNS if patterns is None else patterns
    exe = os.environ.get("CONDA_EXE", "conda")
    raw = run_and_read_all(run_lambda, f"{exe} list")
    if raw is None:
        return None
    return "\n".join(ln for ln in raw.splitlines() if not ln.startswith("#") and any(p in ln for p in wanted))


def get_gcc_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "gcc --version", r"gcc (.*)")


def get_clang_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "clang --version", r"clang version (.*)")


def get_cmake_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "cmake --version", r"cmake (.*)")


def get_nvidia_smi():
    # Note: nvidia-smi is currently available only on Windows and Linux
    if get_platform() != "win32":
        return "nvidia-smi"
    sys_root = os.environ.get("SYSTEMROOT", "C:\\Windows")
    prog_files = os.environ.get("PROGRAMFILES", "C:\\Program Files")
    for candidate in (
            os.path.join(sys_root, "System32", "nvidia-smi"),
            os.path.join(prog_files, "NVIDIA Corporation", "NVSMI", "nvidia-smi"),
    ):
        if os.path.exists(candidate):
            return f'"{candidate}"'
    return "nvidia-smi"


def get_nvidia_driver_version(run_lambda):
    if get_platform() == "darwin":
        return run_and_parse_first_match(run_lambda, "kextstat | grep -i cuda", r"com[.]nvidia[.]CUDA [(](.*?)[)]")
    return run_and_parse_first_match(run_lambda, get_nvidia_smi(), r"Driver Version: (.*?) ")


def get_gpu_info(run_lambda):
    has_hip = TORCH_AVAILABLE and getattr(torch.version, "hip", None) is not None
    if get_platform() == "darwin" or has_hip:
        if not (TORCH_AVAILABLE and torch.cuda.is_available()):
            return None
        suffix = ""
        if has_hip:
            props = torch.cuda.get_device_properties(0)
            suffix = f" ({props.gcnArchName})" if hasattr(props, "gcnArchName") else "NoGCNArchNameOnOldPyTorch"
        return torch.cuda.get_device_name(None) + suffix
    text = run_and_read_all(run_lambda, get_nvidia_smi() + " -L")
    # Anonymize GPUs by removing their UUID
    return None if text is None else re.sub(r" \(UUID: .+?\)", "", text)


def get_running_cuda_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "nvcc --version", r"release .+ V(.*)")


def get_cudnn_version(run_lambda):
    """Return a list of libcudnn.so; it's hard to tell which one is being used."""
    plat = get_platform()
    if plat == "win32":
        sys_root = os.environ.get("SYSTEMROOT", "C:\\Windows")
        cuda_dir = os.environ.get("CUDA_PATH", "%CUDA_PATH%")
        cmd = f'{os.path.join(sys_root, "System32", "where")} /R "{cuda_dir}\\bin" cudnn*.dll'
    elif plat == "darwin":
        # CUDA libraries and drivers can be found in /usr/local/cuda/. See
        # https://docs.nvidia.com/cuda/cuda-installation-guide-mac-os-x/index.html#install
        # https://docs.nvidia.com/deeplearning/sdk/cudnn-install/index.html#installmac
        # Use CUDNN_LIBRARY when cudnn library is installed elsewhere.
        cmd = "ls /usr/local/cuda/lib/libcudnn*"
    else:
        cmd = 'ldconfig -p | grep libcudnn | rev | cut -d" " -f1 | rev'
    code, text, _ = run_lambda(cmd)
    # find will return 1 if there are permission errors or if not found
    if not text or code not in (0, 1):
        env_lib = os.environ.get("CUDNN_LIBRARY")
        return os.path.realpath(env_lib) if env_lib and os.path.isfile(env_lib) else None
    # Sorted because the order is non-deterministic otherwise
    resolved = sorted(p for p in {os.path.realpath(p) for p in text.split("\n")} if os.path.isfile(p))
    if not resolved:
        return None
    if len(resolved) == 1:
        return resolved[0]
    return "Probably one of the following:\n" + "\n".join(resolved)


def get_fastvideo_version():
    return ""


def summarize_fastvideo_build_flags():
    archs = os.environ.get("TORCH_CUDA_ARCH_LIST", "Not Set")
    rocm = "Enabled" if os.environ.get("ROCM_HOME") else "Disabled"
    neuron = "Enabled" if os.environ.get("NEURON_CORES") else "Disabled"
    return f"CUDA Archs: {archs}; ROCm: {rocm}; Neuron: {neuron}"


def get_gpu_topo(run_lambda):
    if get_platform() != "linux":
        return None
    topo = run_and_read_all(run_lambda, "nvidia-smi topo -m")
    return topo if topo is not None else run_and_read_all(run_lambda, "rocm-smi --showtopo")


def get_cpu_info(run_lambda):
    cmds = {
        "linux":
        "lscpu",
        "win32": ("wmic cpu get Name,Manufacturer,Family,Architecture,ProcessorType,DeviceID,         "
                  "CurrentClockSpeed,MaxClockSpeed,L2CacheSize,L2CacheSpeed,Revision /VALUE"),
        "darwin":
        "sysctl -n machdep.cpu.brand_string",
    }
    cmd = cmds.get(get_platform())
    if cmd is None:
        return ""
    code, out, err = run_lambda(cmd)
    return out if code == 0 else err


def get_mac_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "sw_vers -productVersion", r"(.*)")


def get_windows_version(run_lambda):
    sys_root = os.environ.get("SYSTEMROOT", "C:\\Windows")
    wmic = os.path.join(sys_root, "System32", "Wbem", "wmic")
    findstr = os.path.join(sys_root, "System32", "findstr")
    return run_and_read_all(run_lambda, f"{wmic} os get Caption | {findstr} /v Caption")


def get_lsb_version(run_lambda):
    return run_and_parse_first_match(run_lambda, "lsb_release -a", r"Description:\t(.*)")


def check_release_file(run_lambda):
    return run_and_parse_first_match(run_lambda, "cat /etc/*-release", r'PRETTY_NAME="(.*)"')


def get_os(run_lambda):
    plat = get_platform()
    arch = std_platform.machine()
    if plat in ("win32", "cygwin"):
        return get_windows_version(run_lambda)
    if plat == "darwin":
        ver = get_mac_version(run_lambda)
        return None if ver is None else f"macOS {ver} ({arch})"
    if plat == "linux":
        for probe in (get_lsb_version, check_release_file):  # Ubuntu/Debian based first, then /etc/*-release
            desc = probe(run_lambda)
            if desc is not None:
                return f"{desc} ({arch})"
        return f"{plat} ({arch})"
    return plat


def get_python_platform():
    return std_platform.platform()


def get_libc_version():
    return "-".join(std_platform.libc_ver()) if get_platform() == "linux" else "N/A"


def get_pip_packages(run_lambda, patterns=None):
    """Return `pip list` output. Note: will also find conda-installed pytorch and numpy packages."""
    wanted = DEFAULT_PIP_PATTERNS if patterns is None else patterns
    try:
        has_pip = importlib.util.find_spec("pip") is not None
    except ImportError:
        has_pip = False
    if has_pip:
        cmd = [sys.executable, "-mpip", "list", "--format=freeze"]
    elif shutil.which("uv") is not None:
        cmd = ["uv", "pip", "list", "--format=freeze"]
    else:
        raise RuntimeError("Could not collect pip list output (pip or uv module not available)")
    raw = run_and_read_all(run_lambda, cmd)
    filtered = "\n".join(ln for ln in raw.splitlines() if any(p in ln for p in wanted))
    pip_tag = "pip3" if sys.version[0] == "3" else "pip"
    return pip_tag, filtered


def get_cachingallocator_config():
    return os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")


def get_cuda_module_loading_config():
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.init()
        return os.environ.get("CUDA_MODULE_LOADING", "")
    return "N/A"


def is_xnnpack_available():
    if not TORCH_AVAILABLE:
        return "N/A"
    import torch.backends.xnnpack
    return str(torch.backends.xnnpack.enabled)  # type: ignore[attr-defined]


def get_env_vars():
    hidden = ("secret", "token", "api", "access", "password")
    prefixes = ("TORCH", "NCCL", "PYTORCH", "CUDA", "CUBLAS", "CUDNN", "OMP_", "MKL_", "NVIDIA")
    lines = []
    for k, v in os.environ.items():
        if any(word in k.lower() for word in hidden):
            continue
        if k in environment_variables:
            lines.append(f"{k}={v}\n")
        if k.startswith(prefixes):
            lines.append(f"{k}={v}\n")
    return "".join(lines)


def _torch_build_info():
    if not TORCH_AVAILABLE:
        return ("N/A", ) * 7
    ver = torch.__version__
    dbg = str(torch.version.debug)
    cuda_ok = str(torch.cuda.is_available())
    hip = getattr(torch.version, "hip", None)
    if hip is None:
        return ver, dbg, cuda_ok, torch.version.cuda, "N/A", "N/A", "N/A"
    cfg_lines = torch._C._show_config().split("\n")
    hip_rt = next((ln.rsplit(None, 1)[-1] for ln in cfg_lines if "HIP Runtime" in ln), "N/A")
    miopen_rt = next((ln.rsplit(None, 1)[-1] for ln in cfg_lines if "MIOpen" in ln), "N/A")
    return ver, dbg, cuda_ok, "N/A", hip, hip_rt, miopen_rt


def get_env_info():
    pip_ver, pip_pkgs = get_pip_packages(run)
    torch_ver, dbg, cuda_ok, cuda_ver, hip_ver, hip_rt, miopen_rt = _torch_build_info()
    conda_pkgs, gpu_topo = get_conda_packages(run), get_gpu_topo(run)
    py_ver = f"{sys.version.replace(chr(10), ' ')} ({sys.maxsize.bit_length() + 1}-bit runtime)"
    return SystemEnv(
        torch_version=torch_ver,
        is_debug_build=dbg,
        python_version=py_ver,
        python_platform=get_python_platform(),
        is_cuda_available=cuda_ok,
        cuda_compiled_version=cuda_ver,
        cuda_runtime_version=get_running_cuda_version(run),
        cuda_module_loading=get_cuda_module_loading_config(),
        nvidia_gpu_models=get_gpu_info(run),
        nvidia_driver_version=get_nvidia_driver_version(run),
        cudnn_version=get_cudnn_version(run),
        hip_compiled_version=hip_ver,
        hip_runtime_version=hip_rt,
        miopen_runtime_version=miopen_rt,
        pip_version=pip_ver,
        pip_packages=pip_pkgs,
        conda_packages=conda_pkgs,
        os=get_os(run),
        libc_version=get_libc_version(),
        gcc_version=get_gcc_version(run),
        clang_version=get_clang_version(run),
        cmake_version=get_cmake_version(run),
        caching_allocator_config=get_cachingallocator_config(),
        is_xnnpack_available=is_xnnpack_available(),
        cpu_info=get_cpu_info(run),
        fastvideo_version=get_fastvideo_version(),
        fastvideo_build_flags=summarize_fastvideo_build_flags(),
        gpu_topo=gpu_topo,
        env_vars=get_env_vars(),
    )


def pretty_str(envinfo):
    fields = envinfo._asdict()
    models = envinfo.nvidia_gpu_models
    if models is not None and "\n" in models:
        fields["nvidia_gpu_models"] = f"\n{models}\n"

    # If the machine doesn't have CUDA, report some fields as 'No CUDA'
    dyn_cuda = ("cuda_runtime_version", "nvidia_gpu_models", "nvidia_driver_version")
    if TORCH_AVAILABLE and not torch.cuda.is_available() and all(fields[k] is None for k in dyn_cuda):
        for k in (*dyn_cuda, "cudnn_version"):
            fields[k] = "No CUDA"
        if envinfo.cuda_compiled_version is None:
            fields["cuda_compiled_version"] = "None"

    for k, val in list(fields.items()):
        if val is True:
            fields[k] = "Yes"
        elif val is False:
            fields[k] = "No"
        elif val is None:
            fields[k] = "Could not collect"

    # Packages that were None show up as e.g. '[conda] Could not collect'
    for pkg_key, prefix in (("pip_packages", f"[{envinfo.pip_version}] "), ("conda_packages", "[conda] ")):
        text = fields[pkg_key]
        if text == "":
            text = "No relevant packages"
        if text:
            text = "\n".join(prefix + ln for ln in text.split("\n"))
        fields[pkg_key] = text

    fields["cpu_info"] = envinfo.cpu_info
    return env_info_fmt.format(**fields)


def get_pretty_env_info():
    return pretty_str(get_env_info())


def main():
    print("Collecting environment information...")
    print(get_pretty_env_info())

    if TORCH_AVAILABLE and hasattr(torch, "utils") and hasattr(torch.utils, "_crash_handler"):
        dump_dir = torch.utils._crash_handler.DEFAULT_MINIDUMP_DIR
        if sys.platform == "linux" and os.path.exists(dump_dir):
            entries = [os.path.join(dump_dir, name) for name in os.listdir(dump_dir)]
            newest = max(entries, key=os.path.getctime)
            stamp = datetime.datetime.fromtimestamp(os.path.getctime(newest)).strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"\n*** Detected a minidump at {newest} created on {stamp}, "
                "if this is related to your bug please include it when you file a report ***",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
