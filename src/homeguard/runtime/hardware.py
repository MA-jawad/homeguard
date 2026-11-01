"""What machine are we on? GPU vendor and memory, CPU cores, RAM, OS, and which inference
backends are installed. HomeGuard is installed on unknown hardware, so it looks before it decides.

Set HG_FORCE_CPU=1 (or CUDA_VISIBLE_DEVICES="") to pretend there is no NVIDIA GPU, e.g. to test
the CPU-only path on a GPU machine.
"""

from __future__ import annotations

import importlib.util
import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field

import psutil


@dataclass(frozen=True)
class GpuInfo:
    vendor: str        # "nvidia" | "apple"
    name: str
    vram_gb: float     # 0 for Apple (memory is shared with the CPU)


@dataclass(frozen=True)
class HardwareInfo:
    os: str
    machine: str
    cpu_name: str
    cpu_cores: int           # physical cores (logical if unknown)
    cpu_threads: int
    ram_gb: float
    gpus: list[GpuInfo] = field(default_factory=list)
    cuda: bool = False        # PyTorch can use an NVIDIA GPU
    mps: bool = False         # PyTorch can use Apple's Metal GPU
    tensorrt: bool = False    # the TensorRT Python package is installed
    openvino: bool = False
    onnxruntime_providers: tuple[str, ...] = ()
    gpu_hidden: bool = False  # HG_FORCE_CPU / empty CUDA_VISIBLE_DEVICES

    @property
    def nvidia_vram_gb(self) -> float:
        return max((g.vram_gb for g in self.gpus if g.vendor == "nvidia"), default=0.0)

    def as_dict(self) -> dict:
        return asdict(self)


def _installed(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def _cpu_name() -> str:
    if platform.system() == "Linux":
        try:
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _nvidia_smi() -> list[GpuInfo]:
    """Fallback when torch has no CUDA build: ask the driver directly."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.strip().splitlines():
        name, mem = (part.strip() for part in line.rsplit(",", 1))
        gpus.append(GpuInfo("nvidia", name, round(float(mem) / 1024, 1)))
    return gpus


def probe() -> HardwareInfo:
    hidden = os.environ.get("HG_FORCE_CPU") == "1" or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    gpus: list[GpuInfo] = []
    cuda = mps = False
    if _installed("torch"):
        import torch

        cuda = torch.cuda.is_available() and not hidden
        if cuda:
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                gpus.append(GpuInfo("nvidia", p.name, round(p.total_memory / 1024**3, 1)))
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        if mps:
            gpus.append(GpuInfo("apple", "Apple GPU (MPS)", 0.0))
    if not gpus and not hidden:
        gpus = _nvidia_smi()  # driver present, torch without CUDA: still worth reporting
    providers: tuple[str, ...] = ()
    if _installed("onnxruntime"):
        import onnxruntime as ort
        providers = tuple(ort.get_available_providers())
    # Count only the CPUs this process may use (taskset, containers with a CPU limit), not the whole machine.
    threads = psutil.cpu_count() or 1
    try:
        usable = len(psutil.Process().cpu_affinity())
    except (AttributeError, OSError):  # cpu_affinity is not available on macOS
        usable = threads
    physical = psutil.cpu_count(logical=False) or threads
    cores = min(physical, usable)  # with a CPU limit, each usable CPU may be a whole core
    return HardwareInfo(
        os=f"{platform.system()} {platform.release()}",
        machine=platform.machine(),
        cpu_name=_cpu_name(),
        cpu_cores=cores,
        cpu_threads=usable,
        ram_gb=round(psutil.virtual_memory().total / 1024**3, 1),
        gpus=gpus,
        cuda=cuda,
        mps=mps,
        tensorrt=_installed("tensorrt") and cuda,
        openvino=_installed("openvino"),
        onnxruntime_providers=providers,
        gpu_hidden=hidden,
    )
