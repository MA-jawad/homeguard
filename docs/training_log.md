# Training log (auto-written)

Written by the training jobs themselves (`training/progress_log.py`) after every epoch and at the end, then
committed and pushed, so a shutdown never loses a result. Machine: lab PC (RTX 2000 Ada 16 GB, shared with other
users) unless a row says otherwise. Val numbers are on the pre-registered val splits (`configs/eval/accuracy_splits.yaml`)
and are for selection only; test numbers are in `docs/metrics.md`.

| Run | Status | Epoch | Updated | Latest | Best so far | Notes |
|---|---|---|---|---|---|---|
| osnet_ain_market | done | 80/80 | 2026-11-10 16:15 |  | {"val_rank1": 0.9800000190734863, "val_map": 0.945908784866333, "epoch": 75} |  |
| day_x960 | done | 4/30 | 2026-11-15 01:39 |  | val mAP50-95 0.5750 @ ep 1 | yolo26x@960, COCO(80 cls)+CrowdHuman+MOT20; stopped: budget: no better epoch for 3 epochs (best is epoch 1, patience 3); epoch 4 val 0.5706 |
| video_fight_videomae | done |  | 2026-11-10 19:59 | {"precision": 0.789, "recall": 0.9, "f1": 0.841, "tp": 135, "fp": 36, "fn": 15} | MEVA dev {'alarms': 1, 'hours': 1.334, 'per_hour': 0.75} | 1.68 h (GPU shared) |
| video_fall_videomae | done |  | 2026-11-10 22:45 | {"falls_found": "48/50", "recall": 0.96, "adl_false": "8/50"} | MEVA dev {'alarms': 3, 'hours': 1.334, 'per_hour': 2.25} | 2.76 h (GPU shared) |
| video_fight_videomae_hmdb | done |  | 2026-11-11 02:10 | {"precision": 0.794, "recall": 0.9, "f1": 0.844, "tp": 135, "fp": 35, "fn": 15} | MEVA dev {'alarms': 0, 'hours': 1.334, 'per_hour': 0.0} | 3.41 h (GPU shared) |
| video_fall_videomae_hmdb | done |  | 2026-11-11 06:43 | {"falls_found": "48/50", "recall": 0.96, "adl_false": "4/50"} | MEVA dev {'alarms': 0, 'hours': 1.334, 'per_hour': 0.0} | 4.56 h (GPU shared) |
| video_fight_videomae_hmdb_test | done |  | 2026-11-11 07:48 | {"fresh": 0.4} |  | MEVA test splits, already seen (comparison only), run once |
| video_fall_videomae_hmdb_test | done |  | 2026-11-11 08:23 | {"fresh": 0.4} |  | MEVA test splits, already seen (comparison only), run once |
| decide_day | done |  | 2026-12-14 12:25 | ships finetuned (rule a True, b True) | {"stock": {"val_coco_4cls_map50_95": 0.5519, "val_person_map50_95": 0.4652}, "finetuned": {"val_coco_4cls_map50_95": 0.567, "val_person_map50_95": 0.6371}} |  |
| night_x960 | done | 12/20 | 2026-11-15 12:05 |  | val mAP50-95 0.5367 @ ep 7 | night: from the shipped day model, ExDark(12 cls)+NightOwls only; stopped: training ended (all epochs, or Ultralytics' early stopping) |
| mixed_x960 | done | 6/20 | 2026-11-15 18:54 |  | val mAP50-95 0.5473 @ ep 1 | mixed: from the shipped day model, night + an equal fixed draw of day images; stopped: training ended (all epochs, or Ultralytics' early stopping) |
| night_choice | done |  | 2026-11-15 19:20 | ships day | {"night": {"day": 0.372, "night": 0.4821, "mixed": 0.4219, "routed": 0.4748}, "day": {"day": 0.5519, "night": 0.3379, "mixed": 0.5373, "routed": 0.5185}} | router grey<89.0, bal. acc 0.867 (val) |
| night_test | done |  | 2026-11-15 19:49 | {"day_as_day": 0.818, "night_as_night": 0.9302} |  | test scored once |
| osnet_ain_market_rp | done | 30/30 | 2026-11-16 02:32 |  | {"val_rank1": 0.9200000166893005, "val_map": 0.8409460783004761, "epoch": 30} |  |
| day_x960_full | done | 30/30 | 2026-12-14 12:16 |  | val mAP50-95 0.6075 @ ep 25 | yolo26x@960, COCO(80 cls)+CrowdHuman+MOT20; stopped: training ended (all epochs, or Ultralytics' early stopping) |
| video_fall_videomae_hmdb_hn | done |  | 2026-12-09 21:42 | {"falls_found": "43/50", "recall": 0.86, "adl_false": "44/50"} | MEVA dev {'alarms': 0, 'hours': 1.334, 'per_hour': 0.0} | 12.82 h (GPU shared) |
| decide_fall_hn | done |  | 2026-12-09 22:35 | ships False: {"a_ucf_halved": true, "b_street_halved": true, "c_meva_not_worse": true, "d_gmdcsa_recall": false, "d_gmdcsa_adl": true, "e_caucafall_cv": false} | {"fall_base": {"ucf_normal_test": 27.84, "street_scene_train": 96.59, "meva_seen": 2.22, "gmdcsa24": "74/76"}, "fall_hn": {"ucf_normal_test": 3.0, "street_scene_train": 0.0, "meva_seen": 0.0, "gmdcsa24": "0/76"}} |  |
| actions_large | done | 5/30 | 2026-12-10 08:20 |  | val mean AP 0.7956 @ ep 1 | VideoMAE-large; stopped: patience |
| decide_actions_large | done |  | 2026-12-10 11:23 | ships {"fall": false, "fight": true, "climb": true} | fall 31/35 vs 34; fight 7/8 vs 8; climb 28/30 |  |
| night_llvip | done | 7/20 | 2026-12-14 18:43 |  | val mAP50-95 0.4965 @ ep 2 | night: from the shipped day model, LLVIP visible train + ExDark + NightOwls; stopped: training ended (all epochs, or Ultralytics' early stopping) |
| night_clock_decision | done |  | 2026-12-14 18:48 | ships True: {"a_night_better": true, "b_day_unchanged": true, "c_router": true} | LLVIP test person mAP day 0.4948 night 0.5602 |  |
