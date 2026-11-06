"""Run a plain PyTorch model (not a YOLO) through TensorRT, ONNX Runtime or OpenVINO.

Ultralytics exports YOLO models for us (backends.py). OSNet (body ReID) is a torchreid model, so we
do the same three steps ourselves, once per machine:
1. torch.onnx.export -> an .onnx file with a dynamic batch dimension (any number of crops per call);
2. for TensorRT: build an FP16 engine from the ONNX file with an optimisation profile for batch
   1..max_batch (TensorRT picks the fastest kernels for this exact GPU, so engines are per machine);
3. load it with a small runner whose `__call__` takes a float32 NCHW numpy batch and returns numpy.

Every runner gives the same output as the PyTorch model up to rounding; docs/metrics.md has the
Market-1501 check (Rank-1 / mAP per backend).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from homeguard.storage.atomic import part_path, publish, write_bytes

log = logging.getLogger(__name__)


def export_onnx(model, path: Path, height: int, width: int) -> Path:
    """Write the model (eval mode, FP32, CPU) to ONNX with a dynamic batch size."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    model = model.float().cpu().eval()
    dummy = torch.zeros(2, 3, height, width)
    tmp = part_path(path)  # an export cut off half-way must not count as "already exported"
    torch.onnx.export(model, dummy, str(tmp), input_names=["images"], output_names=["features"],
                      dynamic_axes={"images": {0: "batch"}, "features": {0: "batch"}}, opset_version=17,
                      dynamo=False)  # the classic exporter: simple graph, supported by all three runtimes
    publish(tmp, path)
    log.info("exported ONNX -> %s", path)
    return path


def build_tensorrt_engine(onnx_path: Path, engine_path: Path, height: int, width: int, max_batch: int,
                          fp16: bool = True) -> Path:
    """Parse the ONNX file and build a serialised TensorRT engine for batch 1..max_batch."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)  # TensorRT 10: explicit batch is the only mode
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT could not parse {onnx_path}: {errors}")
    config = builder.create_builder_config()
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        # Normalisation layers (OSNet-AIN's instance norms) stay FP32: in FP16, TensorRT 10.16's fused
        # instance-norm kernel failed on this GPU (CUDA error 720, NaN output). Everything else is FP16.
        config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type == trt.LayerType.NORMALIZATION:
                layer.precision = trt.float32
                layer.set_output_type(0, trt.float32)
    profile = builder.create_optimization_profile()
    shape = (3, height, width)
    # min / typical / max batch: TensorRT tunes kernels for the typical one, accepts the whole range.
    profile.set_shape("images", (1, *shape), (min(8, max_batch), *shape), (max_batch, *shape))
    config.add_optimization_profile(profile)
    log.info("building TensorRT engine from %s (first run on this machine, about a minute)", onnx_path.name)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    write_bytes(engine_path, bytes(serialized))  # atomic: a truncated engine would fail on every later start
    log.info("TensorRT engine -> %s", engine_path)
    return engine_path


class TensorRTRunner:
    """Run an engine with PyTorch CUDA tensors as its input/output buffers (no extra CUDA library)."""

    def __init__(self, engine_path: Path, device: str = "cuda:0") -> None:
        import tensorrt as trt
        import torch

        self.torch = torch
        self.device = torch.device(device)
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream(self.device)

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(np.ascontiguousarray(batch, np.float32)).to(self.device)
        self.context.set_input_shape("images", tuple(x.shape))
        out = torch.empty(tuple(self.context.get_tensor_shape("features")), dtype=torch.float32, device=self.device)
        self.context.set_tensor_address("images", x.data_ptr())
        self.context.set_tensor_address("features", out.data_ptr())
        # The copy to the GPU ran on PyTorch's default stream: make our stream wait for it.
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        return out.cpu().numpy()


class OnnxRuntimeRunner:
    def __init__(self, onnx_path: Path, threads: int | None = None) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(["features"], {"images": np.ascontiguousarray(batch, np.float32)})[0]


class OpenVINORunner:
    def __init__(self, onnx_path: Path) -> None:
        import openvino as ov

        # OpenVINO reads the ONNX file directly; "LATENCY" suits one small batch at a time.
        self.model = ov.Core().compile_model(str(onnx_path), "CPU", {"PERFORMANCE_HINT": "LATENCY"})

    def __call__(self, batch: np.ndarray) -> np.ndarray:
        return self.model(np.ascontiguousarray(batch, np.float32))[0]
