"""Tests for hardware profiles: which profile each kind of machine gets, and why. No real probing."""

from __future__ import annotations

import pytest

from homeguard.config import ConfigError
from homeguard.runtime.backends import export_path
from homeguard.runtime.hardware import GpuInfo, HardwareInfo, probe
from homeguard.runtime.profiles import choose, load_profiles

PROFILES = load_profiles()


def machine(**kw) -> HardwareInfo:
    base = dict(os="Linux", machine="x86_64", cpu_name="test", cpu_cores=8, cpu_threads=16, ram_gb=16.0)
    return HardwareInfo(**(base | kw))


def test_big_nvidia_with_tensorrt():
    hw = machine(gpus=[GpuInfo("nvidia", "RTX", 8.0)], cuda=True, tensorrt=True, openvino=True)
    assert choose(hw, PROFILES).profile.name == "nvidia_tensorrt"


def test_nvidia_without_tensorrt_falls_back_to_cuda():
    c = choose(machine(gpus=[GpuInfo("nvidia", "RTX", 8.0)], cuda=True), PROFILES)
    assert c.profile.name == "nvidia_cuda"
    assert any("tensorrt" in r and r.startswith("nvidia_tensorrt: no") for r in c.reasons)


def test_small_nvidia_gpu():
    assert choose(machine(gpus=[GpuInfo("nvidia", "MX", 2.0)], cuda=True), PROFILES).profile.name == "nvidia_small"


def test_apple_silicon():
    assert choose(machine(gpus=[GpuInfo("apple", "M2", 0.0)], mps=True), PROFILES).profile.name == "apple_mps"


def test_cpu_only_machines():
    assert choose(machine(openvino=True), PROFILES).profile.name == "cpu_openvino"
    assert choose(machine(openvino=True, cpu_cores=2), PROFILES).profile.name == "cpu_onnx"  # too few cores
    assert choose(machine(), PROFILES).profile.name == "cpu_onnx"                             # nothing extra installed


def test_override_and_unknown_override():
    assert choose(machine(), PROFILES, "nvidia_cuda").profile.name == "nvidia_cuda"
    with pytest.raises(ConfigError):
        choose(machine(), PROFILES, "quantum")


def test_hidden_gpu(monkeypatch):
    monkeypatch.setenv("HG_FORCE_CPU", "1")
    hw = probe()
    assert hw.gpu_hidden and not hw.cuda and not any(g.vendor == "nvidia" for g in hw.gpus)


def test_export_paths_are_per_backend_and_precision(tmp_path):
    w = tmp_path / "yolo26s.pt"
    assert export_path(w, "tensorrt", 640, True, False).name == "yolo26s_640_fp16.engine"
    assert export_path(w, "openvino", 640, False, True).name == "yolo26s_640_int8_openvino_model"
    assert export_path(w, "onnx", 480, False, False).parent == tmp_path / "exports" / "onnx"
