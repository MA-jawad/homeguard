# Training log (auto-written)

Written by the training jobs themselves (`training/progress_log.py`) after every epoch and at the end, then
committed and pushed, so a shutdown never loses a result. Machine: lab PC (RTX 2000 Ada 16 GB, shared with other
users) unless a row says otherwise. Val numbers are on the pre-registered val splits (`configs/eval/accuracy_splits.yaml`)
and are for selection only; test numbers are in `docs/metrics.md`.

| Run | Status | Epoch | Updated | Latest | Best so far | Notes |
|---|---|---|---|---|---|---|
| osnet_ain_market | running | 80/80 | 2026-11-10 16:15 | val R1 0.976 mAP 0.943 | mAP 0.946 @ ep 75 (ep 0 = MSMT17 weights: 0.711) | 2.26 h this session |
| day_x960 | started |  | 2026-11-10 15:15 |  |  | yolo26x@960, COCO(80 cls)+CrowdHuman+MOT20 |
