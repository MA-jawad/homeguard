# Training log (auto-written)

Written by the training jobs themselves (`training/progress_log.py`) after every epoch and at the end, then
committed and pushed, so a shutdown never loses a result. Machine: lab PC (RTX 2000 Ada 16 GB, shared with other
users) unless a row says otherwise. Val numbers are on the pre-registered val splits (`configs/eval/accuracy_splits.yaml`)
and are for selection only; test numbers are in `docs/metrics.md`.

| Run | Status | Epoch | Updated | Latest | Best so far | Notes |
|---|---|---|---|---|---|---|
| osnet_ain_market | running | 20/80 | 2026-11-10 14:35 | val R1 0.932 mAP 0.877 | mAP 0.877 @ ep 20 (ep 0 = MSMT17 weights: 0.711) | 0.59 h this session |
