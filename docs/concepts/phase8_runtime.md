# Phase 8: Hardware-agnostic runtime

Code: `src/homeguard/runtime/` (`hardware.py`, `profiles.py`, `backends.py`), `configs/profiles.yaml`, `src/homeguard/vision/detect.py` (backend support), `src/homeguard/cli.py` (`doctor`), `scripts/bench_profiles.py`, `tests/test_runtime.py`.
Numbers: `docs/metrics.md` (Runtime profiles). Choices: `docs/decisions.md`.

## What it does

HomeGuard is meant for anyone's machine: a gaming PC, a laptop, a mini PC with no GPU. At start-up it:
1. **probes** the machine: NVIDIA GPU and its memory, Apple GPU, CPU cores it may use, RAM, and which inference engines are installed (TensorRT, OpenVINO, ONNX Runtime);
2. **picks a profile**: the first entry in `configs/profiles.yaml` whose requirements hold, writing down each check ("nvidia_tensorrt: no (tensorrt not installed) → nvidia_cuda: YES");
3. **prepares the model** for that profile's backend: it exports the PyTorch weights once to TensorRT / ONNX / OpenVINO, caches the export for this machine, and loads it;
4. applies the profile's **frame skip** and **camera limit**, and turns pose/recognition on or off by default.

`homeguard doctor` shows all of this, and `HG_FORCE_CPU=1` (or `CUDA_VISIBLE_DEVICES=`) tests the CPU path on a GPU machine.

## Key ideas in plain words

### Inference backends
The same network can be run by different engines:
- **PyTorch:** flexible, the reference.
- **TensorRT:** NVIDIA's compiler. It fuses layers and picks the fastest kernels for *this* GPU, so the engine file only works on the GPU and TensorRT version it was built on.
- **ONNX Runtime:** portable, runs anywhere.
- **OpenVINO:** Intel's CPU/GPU runtime, very fast on x86 CPUs.

Ultralytics can export to all of them and load any of them back with the same API, so the "backend layer" is mostly *export once, cache, load*.

### Precision: FP32, FP16, bf16, INT8
- **Fewer bits = faster and smaller, but less exact.** FP16 halves memory and is native on modern NVIDIA GPUs; we measured the same accuracy (mAP 0.553 vs 0.550).
- **INT8** needs **calibration**: running a few hundred real images to choose the scale of each layer. It cost 0.05 mAP with TensorRT here.
- **bf16** keeps FP32's range with fewer mantissa bits. On CPUs with AMX (like the lab Xeon), OpenVINO uses it automatically for "FP32" models. That is why FP32 was fast and INT8 gave nothing on that machine.

### Profiles as data, chosen top-down
An ordered list, checked from the most capable to the most basic, with the last entry requiring nothing. That guarantees some profile always matches. It is easy to explain ("first match wins"), and a new kind of machine is a YAML entry, not code. The probe counts only the CPUs the process may use (`cpu_affinity`), so a container limited to 4 CPUs gets a 4-core profile.

### Why measure accuracy per backend
An export can silently change the results (different resizing, precision, operator support). So each backend was measured on the same 1000 COCO images: accuracy depends on the **model size** (n ≈ 0.41, s ≈ 0.50, m ≈ 0.55 mAP), not on the backend, except INT8.

## Why these choices

- **TensorRT FP16 for NVIDIA:** same mAP, 15 % faster than PyTorch for yolo26m (4.6 vs 5.4 ms). It is optional, because PyTorch works without the proprietary package.
- **TensorRT 10.16, not 11:** Ultralytics' TensorRT 11 export needs NVIDIA ModelOpt, which pins its own onnxruntime-gpu.
- **OpenVINO yolo26s for CPUs:** about 2× faster than ONNX Runtime at the same accuracy, and it ran 2 × 1080p cameras at about 5.7 processed fps each on 4 cores.
- **No INT8 by default:** TensorRT INT8 lost 0.053 mAP and used more VRAM; OpenVINO INT8 was not faster on the AMX CPU.
- **Auto-install off:** a security system shouldn't pip-install packages at run time. Optional backends are explicit uv extras.

## Alternatives

| Option | Why not (now) |
|---|---|
| One fixed model for everyone | Too slow on CPUs, or too weak on big GPUs. |
| Benchmark at install time and pick the fastest | Better in theory, but slow and fragile. Profiles plus `doctor` are predictable; it can be added later. |
| ONNX Runtime with TensorRT/OpenVINO execution providers only | One code path, but less control and slower first runs; Ultralytics' native exports are simpler. |
| TensorRT INT8 by default | −0.05 mAP measured. |
| DeepStream / Triton | Heavy server stacks for a home box. |

## Failure cases

- **Untested hardware:** Apple Silicon (no Mac), CPUs without AMX (INT8 might help there), AMD GPUs (they fall to a CPU profile, because ROCm isn't supported yet), small GPUs (the `nvidia_small` profile is a guess).
- **First-run TensorRT build:** 3–4 minutes per model, so the first start looks hung. `doctor` and the log say it's building.
- **Driver or TensorRT upgrade:** cached engines become invalid. Delete `~/hg-data/weights/exports/tensorrt` to rebuild.
- **Profiles are sized on the lab PC:** a real mini PC may need a lower frame rate. The camera limit only warns; it doesn't refuse.
- **Two processes building the same export at once** could clash (no lock yet).

## Interview Q&A

1. **Q: How does HomeGuard decide what to run on an unknown machine?**
   A: A probe reads the GPU vendor and VRAM (via torch, or nvidia-smi as a fallback), Apple MPS, the CPUs the process may use, RAM, and which engines are installed. Then it walks an ordered profile list and takes the first whose requirements hold, logging each check. The last profile has no requirements, so there is always an answer.

2. **Q: What is TensorRT and why is it faster?**
   A: NVIDIA's inference compiler. It fuses layers, picks the fastest kernels for the exact GPU, and plans memory ahead. For YOLO26m FP16 it was 4.6 ms vs 5.4 ms in PyTorch on the RTX 2000 Ada, with the same mAP. The gain is modest because pre- and post-processing don't get faster.

3. **Q: FP16 vs INT8 — what did you measure?**
   A: FP16 kept accuracy (0.553 vs 0.550 mAP). TensorRT INT8 with 500 calibration images dropped to 0.500 for a 25 % speed-up and used more VRAM, so I don't use it. On the CPU, OpenVINO INT8 wasn't faster at all, because that Xeon has AMX and OpenVINO already runs FP32 models in bf16.

4. **Q: How do you make sure an export doesn't hurt accuracy?**
   A: I measure every backend and precision on the same fixed 1000-image COCO subset with the same metric code. That showed accuracy depends on the model size, not the backend, except for INT8.

5. **Q: How does the CPU-only path perform?**
   A: OpenVINO yolo26s took 14.6 ms per frame on 4 cores and was about 2× faster than ONNX Runtime. The full system with two 1080p cameras ran at about 5.7 processed fps per camera on 4 cores, including tracking, rules, database, clips and alerts. The limit was the single main loop and video decoding, not detection alone.

6. **Q: Why profiles in YAML rather than code?**
   A: Supporting a new kind of machine becomes a reviewed config change, the logic stays a few lines ("first match wins"), and `doctor` can print exactly why a profile was chosen. Users can also force a profile.

7. **Q: How do you test a CPU-only machine on a GPU workstation?**
   A: `CUDA_VISIBLE_DEVICES=` or `HG_FORCE_CPU=1` hides the GPU from the probe and from PyTorch, and `taskset -c 0-3` limits the process to 4 CPUs. I found that the probe ignored the CPU limit at first, and fixed it with `cpu_affinity`.

8. **Q: Why did you pin TensorRT 10 instead of the newest 11?**
   A: TensorRT 11 removed the precision builder flags, so Ultralytics' export goes through NVIDIA ModelOpt, which pins its own onnxruntime-gpu. That could break the face model's runtime. TensorRT 10.16 builds FP16 and INT8 engines directly. It's an optional extra either way.

9. **Q: What's cached, and what breaks the cache?**
   A: Each export is stored per backend, model, size and precision under `~/hg-data/weights/exports/`. A TensorRT engine is tied to the GPU and TensorRT version, so a driver or TensorRT upgrade means deleting and rebuilding it; exports are never committed.

10. **Q: What would you add next?**
    A: Benchmarks on real home hardware (a laptop, a mini PC, a Mac) to tune the profiles. A lock so two processes don't build the same engine. Batching all cameras into one detector call. AMD GPU support. Maybe a quick self-benchmark during `homeguard init` to confirm the profile's frame rate.
