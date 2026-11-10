# Training log (auto-written)

Written by the training jobs themselves (`training/progress_log.py`) after every epoch and at the end, then
committed and pushed, so a shutdown never loses a result. Machine: lab PC (RTX 2000 Ada 16 GB, shared with other
users) unless a row says otherwise. Val numbers are on the pre-registered val splits (`configs/eval/accuracy_splits.yaml`)
and are for selection only; test numbers are in `docs/metrics.md`.

| Run | Status | Epoch | Updated | Latest | Best so far | Notes |
|---|---|---|---|---|---|---|
| osnet_ain_market | running | 25/80 | 2026-11-10 14:54 | val R1 0.936 mAP 0.894 | mAP 0.894 @ ep 25 (ep 0 = MSMT17 weights: 0.711) | 0.90 h this session |
