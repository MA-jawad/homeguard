# Phase 2: Object detection

Code: `src/homeguard/vision/detect.py`, `configs/detector.yaml`, `scripts/run_detect_live.py`, `scripts/benchmark_detect.py`, `scripts/make_coco_video.py`, `training/prepare_coco_val.py`, `tests/test_detect.py`.
Numbers: `docs/metrics.md` (Detection). Choices: `docs/decisions.md`.

## What it does

For each frame, the detector answers "where are the people, bicycles, motorcycles and cars, and how sure is it?" The output is a list of boxes `(x1, y1, x2, y2)` in the frame's own pixels, each with a class and a confidence score. Every later phase starts from these boxes: tracking links them over time, faces are searched inside person boxes, and zone rules check where the boxes are.

1. **Model.** YOLO26 from Ultralytics, pretrained on COCO (80 classes). We keep 4 and filter the rest out inside the predictor.
2. **Pre-processing.** The 1280x720 BGR frame is letterboxed to 640: resized while keeping its shape, padded to a square, scaled to 0–1 and moved to the GPU as FP16.
3. **Inference.** One forward pass of the network gives class scores and box coordinates at many positions. YOLO26 is "end-to-end": it is trained to output one box per object, so no separate NMS step is needed to remove duplicates.
4. **Post-processing.** Drop boxes below conf 0.35 and classes we don't want, keep at most 100, and map the boxes back to original frame pixels.
5. **Conversion.** `sv.Detections.from_ultralytics()` turns the result into a `supervision.Detections` object (numpy arrays `xyxy`, `confidence`, `class_id`, and `data["class_name"]`). Only this object leaves the module, so the rest of the code doesn't depend on Ultralytics.
6. **Timing.** `detect_timed()` returns the time for each stage (Ultralytics' GPU-synchronised timers) plus the total wall time.

## Key ideas in plain words

- **Confidence threshold:** a trade-off between missed people (threshold too high) and false alarms (too low). 0.35 is a starting value; it will be tuned on our own data in phase 8. mAP is measured at conf 0.001 because the precision-recall curve needs low-score boxes too.
- **IoU (intersection over union):** the overlap of two boxes divided by their combined area. A detection counts as correct if its IoU with a true box is ≥ 0.5 (for mAP50), or averaged over 0.5 to 0.95 (for mAP50-95, which also rewards tight boxes).
- **mAP:** for each class, sort detections by score, draw the precision-recall curve and take the area under it (AP). The mean over classes is mAP. We report it over our 4 classes only.
- **FP16:** 16-bit floats in place of 32-bit. They take half the memory, and Tensor Cores process them faster. Detection doesn't need 32-bit precision, which is why mAP didn't change (0.527 for m in both).
- **Warm-up:** the first calls are slow (CUDA picks kernels and allocates memory), so the benchmark drops 50 frames before timing.
- **Batch 1:** a live camera gives one frame at a time. Batching frames would increase throughput but add waiting, so we measure the realistic case.

## Why these choices

- **YOLO26 + Ultralytics:** current, fast, easy to fine-tune (phase 8), exports to ONNX/TensorRT (phase 9), and has a pose variant for the behaviour classifier. NMS-free output means fewer settings and a stable latency.
- **Medium size:** best accuracy for an extra 0.5 ms over small at FP16 (because small and nano are limited by fixed overhead at batch 1), and only 266 MB VRAM. See decisions.md.
- **Wrapper returning `supervision.Detections`:** one config file, one output type, and a place to swap in TensorRT later without touching tracker or rules. supervision also gives ByteTrack (phase 3), zones and annotators that use the same type.
- **Synthetic COCO video for speed, COCO val for accuracy:** no home footage on the shared lab PC. Speed depends on resolution and model, not on whose house it is. Accuracy needs labels, which only the COCO val set has.
- **Each benchmark run in a new process:** otherwise leftover GPU memory from the previous model inflates "peak VRAM".

## Alternatives

| Option | Why not (for now) |
|---|---|
| YOLOv8/YOLO11 | Older; YOLO26 is the current Ultralytics model with NMS-free output. Same API, so easy to compare later. |
| RT-DETR / RF-DETR | Transformer detectors with good accuracy, but heavier, and fine-tuning tooling is less familiar. Worth a comparison in phase 8. |
| Detect all 80 classes, filter later | Wasted post-processing, and stray classes (e.g. "dog" boxes) could confuse the rules. |
| Motion detection (frame difference) first | Cheap, but it misses people who stand still and fires on lighting changes. It may come back as a pre-filter to save power. |
| ONNX Runtime / TensorRT now | Planned for phase 9. Get correct results first, then optimise, and compare against these PyTorch numbers. |

## Failure cases

- **Night / IR footage:** COCO is mostly daylight photos. Expect lower recall on grey IR images and on people seen from high CCTV angles. That is the reason for fine-tuning in phase 8.
- **Small or distant people:** a 1280x720 frame shrunk to 640 makes a person 40 px tall into 20 px, so they may be missed. Options: higher imgsz, or tiling for wide scenes.
- **Occlusion and crowds:** people behind cars or gates get partial boxes or none. Tracking (phase 3) helps bridge short gaps.
- **Confusions:** bicycle vs motorcycle (lowest AP: 0.41 for bicycle), and people's reflections in windows or on posters/TVs counted as people. Zone rules and tracking time (an object must persist) reduce false alarms.
- **Box jitter and flicker:** confidence near the threshold makes a box appear and disappear between frames. The tracker smooths this.
- **GPU busy or absent:** if CUDA isn't available, `Detector` raises at start, not silently on CPU. CPU fallback works only if set in the config.
- **Benchmark caveats:** speed came from a static slideshow (no motion blur), and process VRAM covers the detector alone. The full pipeline has to be re-checked against the 5 GB budget on the laptop.

## Interview Q&A

1. **Q: Why YOLO26 and which size did you choose?**
   A: It is the current Ultralytics detector: fast, NMS-free, with easy fine-tuning and export. I benchmarked n, s and m in FP32 and FP16 on the lab GPU. m in FP16 had the best mAP50-95 on my 4 classes (0.527 against 0.486 for s) for only 0.5 ms more per frame and 266 MB of VRAM, so I picked it, with s as the fallback.

2. **Q: Why are n and s the same speed?**
   A: At batch 1 on a GPU, small models are limited by fixed per-call costs (Python, kernel launches, memory copies), not by arithmetic. Both took about 3.3 ms of inference. Only m has enough computation for model size and FP16 to show (6.1 → 4.0 ms with FP16). TensorRT would reduce that overhead.

3. **Q: What is mAP50-95, and why measure it only on 4 classes?**
   A: For each class, AP is the area under the precision-recall curve. mAP50-95 averages it over IoU thresholds 0.5 to 0.95, so it rewards both finding objects and fitting boxes tightly. Our system only uses person, bicycle, car and motorcycle, so the 80-class COCO number would mix in classes we ignore. I kept all 5000 val images, including the 2090 with none of those classes, so false positives still count.

4. **Q: Did FP16 hurt accuracy?**
   A: No, mAP changed by at most 0.002 per class. For m, inference went from 6.1 to 4.0 ms, and process VRAM from 340 to 266 MB.

5. **Q: How did you measure GPU latency correctly?**
   A: GPU calls are asynchronous, so a plain timer can measure only the time to queue work. Ultralytics' stage timers synchronise the GPU, and I also time the whole call by wall clock. I drop 50 warm-up frames, time 300 frames one by one, report p50 and p95, and run each model in a fresh process so memory figures don't mix.

6. **Q: Why report p95 and not just average FPS?**
   A: Alerts depend on the slow frames, not the average. p95 shows the tail: for example, 5.4 ms p50 against 5.6 ms p95 for m FP16 means very stable latency.

7. **Q: How do you know it fits in the 5 GB runtime budget?**
   A: I read the process's GPU memory from nvidia-smi, which includes the CUDA context and PyTorch's cache, not just tensors. The detector peaked at 340 MB (m FP32) and 266 MB in the chosen config. The whole pipeline (faces, ReID, pose) will be measured again in phase 9 on the laptop.

8. **Q: Why wrap the model instead of calling Ultralytics directly?**
   A: One place reads the config, and the rest of the system only sees `supervision.Detections`. When I switch to TensorRT in phase 9, or to a fine-tuned model, the tracker and rule engine don't change. It also gives per-stage timing for the overlay and the benchmark.

9. **Q: You couldn't record home video. How is your benchmark valid?**
   A: Speed depends on resolution, model and box count, so I built a 1280x720 30 fps video from COCO images that contain my classes and used it for speed and for the fake RTSP camera. Accuracy is measured separately on the 5000 labelled COCO val images. The limit is that COCO isn't CCTV: night and high-angle accuracy are unknown until phase 8.

10. **Q: What will make the detector fail at home, and what's the plan?**
    A: IR night images, top-down angles, small distant people, occlusion, and reflections or posters. The plan: fine-tune on my own labelled night and CCTV-angle data (phase 8). Add tracking so an object must persist before it counts. Use zones so detections outside the property are ignored. Keep a per-camera confidence threshold tuned on real false-alarm rates.
