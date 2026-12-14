# Weights on the lab PC: manifest and checksums (2026-11-16, re-checked 2026-12-09)

**Re-check 2026-12-09** (lab PC; every file of the raw list hashed again with SHA-256 and compared, plus a search of
`~/hg-data` outside `datasets/` for `.pt .pth .pth.tar-* .onnx .engine .safetensors .ckpt .plan .tflite`):
115 of 115 listed files present and unchanged; exports still 32 files, 422 MiB; ONE model made after the audit,
`runs/climb_gru/climb_gru.pt` (2026-11-17), now in the table below. The size column was always MiB (it said MB).
A stray copy of `yolo26n.pt` (same SHA-256 as `weights/yolo26n.pt` below) also sits in the repo folder at
`weights/yolo26n.pt`: written there by Ultralytics because its user settings (`~/.config/Ultralytics/settings.json`)
set `weights_dir` (and `runs_dir`) to the repo folder. It was never tracked and is not in the history (`*.pt` was
already ignored; `weights/` is now ignored as well).

Weights are never committed (CLAUDE.md). This file is the record of what exists in `~/hg-data` on the lab PC, what each
file is, whether it ships, and its SHA-256, so a later copy can be checked against it. Made by hashing every weight
file on 2026-11-16 10:3x (raw list: `~/hg-data/logs/weights_audit_20261116.json`, 115 files).

- **Public models with a hash known to the code** (`src/homeguard/models.py`): 10 of 10 match.
- **Recorded download checksums** (`<file>.sha256` next to dataset and model downloads): 53 records; 12 files still on
  disk, all 12 verified (20.2 GB); 41 archives were deleted after unpacking and can no longer be checked; 0 mismatches.
- **Per-machine exports** (TensorRT engines, ONNX, OpenVINO: 32 files, 422 MiB under `weights/**/exports/`): rebuilt on
  demand from the models below, never distributed, not hashed.
- **Identical files, expected:** `accuracy_day.pt` = `runs/train/day_x960_full/weights/best.pt` (until 2026-12-14: = `yolo26x.pt`); `accuracy_night.pt` = `runs/train/night_llvip/weights/best.pt`; the two InsightFace packs share one face detector;
  each exported OSNet file equals the training checkpoint it was copied from.

| File (under `~/hg-data/`) | MiB | What it is, and whether it is used | SHA-256 |
|---|---|---|---|
| `weights/accuracy_day.pt` | 113.2 | the accuracy profile's detector: from 2026-12-14 the 30-epoch fine-tune of yolo26x (ours; 112,612 COCO train2017 + 15,000 CrowdHuman + 1,230 MOT20 images, `day_x960_full` best.pt), shipped by its pre-registered rule (metrics.md, task 3); until then a copy of the public yolo26x.pt (`9fdd44a3...`). Not distributed (CrowdHuman is non-commercial) | `a508bb8cc74313feed518ecf4fe996f5c2f71d116a747ee83099cef768e9f23f` |
| `weights/accuracy_night.pt` | 113.2 | the accuracy profiles' NIGHT detector from 2026-12-14 (ours; from accuracy_day.pt, LLVIP visible train 10,532 images + ExDark / NightOwls night list, `night_llvip` best.pt = epoch 2); used only for cameras that configs/night.yaml routes to night (none by default); shipped by its pre-registered rule (metrics.md, task 4). Not distributed (LLVIP and CrowdHuman are non-commercial) | `1c1f35ee476f60d1181b77bd0aa99098f507ab781a9224418df66bfa19bea6a6` |
| `weights/actions/fall_gru.pt` | 0.1 | fall GRU on skeletons (ours; CAUCAFall); used with the fall rule when present; not distributed | `f1f1a36ab073cae17ea31ef091d9f0a9216a57717cf7c91ef5bf8a8caba88a41` |
| `weights/actions/fall_gru.json` | 0.0 | its settings | `6e4f16c0fdbae0f2590a15f627a97fc3cd5163e7a9bad4c826ea87e49c94119a` |
| `weights/actions/fight_gru.pt` | 0.4 | first fight GRU (ours; Surveillance Camera Fight); superseded | `a69c8ed0462b9e30e88284a6f60b0ee26404769d078bef1170b2ed03b3fefc9c` |
| `weights/actions/fight_gru_hardneg.pt` | 0.4 | fight GRU with hard negatives (ours); light profiles, review list only; not distributed | `33ca4f729d15b0d4e932436b3bbd535c17367626808fa1a43445cf10b164cb01` |
| `weights/actions/video_fall_videomae.pt` | 330.2 | VideoMAE fall, without HMDB-51 (ours); lost on dev, not used | `53d14d7b9778b2bf4e84f946a6eace4e98b24c583db32d9fa6c2d3ce34ee376f` |
| `weights/actions/video_fall_videomae_hmdb.pt` | 330.2 | VideoMAE fall + HMDB-51 (ours); accuracy profile; not distributed (non-commercial backbone) | `cd3ba426fff1a37a6755ba0ec7dc71c8fee700e2ac58b5723133ed0ab871103a` |
| `weights/actions/video_fight_videomae.pt` | 330.2 | VideoMAE fight, without HMDB-51 (ours); lost on dev, not used | `9d5e831d7cb90c521434a17117aca29e01fb60c1be13d2ee80707c66a769b9c6` |
| `weights/actions/video_fight_videomae_hmdb.pt` | 330.2 | VideoMAE fight + HMDB-51 (ours); accuracy profile until 2026-12-10 (fight now from video_actions_large.pt); kept for comparison; not distributed | `4f472e351fcccff5fe9defc8276c084374ceab7c359bbca3fb0f8a8ee71c71c7` |
| `weights/actions/video_actions_large.pt` | 1159.3 | VideoMAE-large, 4 classes none / fall / fight / climb (ours, batch 2026-12, best val epoch 1 of 5); accuracy profile for FIGHT (review list) and CLIMB (review list, experimental rule); its fall output is not used (failed the rule); not distributed (CC BY-NC 4.0 backbone, non-commercial data) | `6b1c8663a6e9132d35dba1037eef1c7543e7c8b374ee86ef17c0928a4455a63c` |
| `weights/actions/video_fall_videomae_hmdb_hn.pt` | 330.2 | VideoMAE fall + HMDB-51 + hard negatives (ours, batch 2026-12 task 1); NOT shipped (learned the camera, not the fall); kept as evidence; not distributed | `b33b552197112f00da76b1636b272b23c7474c792c6ba4a1f579c5415189cfef` |
| `weights/insightface/antelopev2/glintr100.onnx` | 248.6 | public InsightFace pack, tested and NOT used (worse on small faces) | `4ab1d6435d639628a6f3e5008dd4f929edf4c4124b1a7169e1048f9fef534cdf` |
| `weights/insightface/antelopev2/scrfd_10g_bnkps.onnx` | 16.1 | same pack's face detector (identical to buffalo_l's) | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| `weights/insightface/buffalo_l/det_10g.onnx` | 16.1 | public InsightFace buffalo_l face detector; used when recognition is on | `5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91` |
| `weights/insightface/buffalo_l/w600k_r50.onnx` | 166.3 | public InsightFace buffalo_l ArcFace R50; used when recognition is on | `4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43` |
| `weights/insightface/buffalo_s/det_500m.onnx` | 2.4 | public InsightFace buffalo_s; small profiles | `5e4447f50245bbd7966bd6c0fa52938c61474a04ec7def48753668a9d8b4ea3a` |
| `weights/insightface/buffalo_s/w600k_mbf.onnx` | 13.0 | public InsightFace buffalo_s; small profiles | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` |
| `weights/osnet/osnet_ain_market.pth` | 29.4 | OSNet-AIN fine-tuned on Market-1501 (ours); NOT shipped (wrong names rose on MEVID) | `29fc01505cc82ad120c835fe3c679f9cfd4caa1e8cf6316d9f31b370b107c5e4` |
| `weights/osnet/osnet_ain_market_rp.pth` | 76.4 | OSNet-AIN + RandPerson (ours); NOT shipped, not tested on MEVID | `864c7a09afa71e208bc33d382d09ba76aece5a86162e70e0c467fb9acb1a750a` |
| `weights/osnet/osnet_ain_x1_0_msmt17.pth` | 16.5 | public OSNet-AIN (MSMT17); the body ReID model in use | `8a07e8da38946f7cee37f4561617bf8b6d2fe8f3a4027852893ea092e46d919f` |
| `weights/osnet/osnet_x0_25_msmt17.pth` | 8.9 | public OSNet x0.25; benchmarked only | `cf55163d78fc44c62c82f85ab62d39f10438679b5abe8c698ae08cfa84aa6e18` |
| `weights/osnet/osnet_x1_0_msmt17.pth` | 16.5 | public OSNet x1.0; benchmarked only | `48df972f72887b95cf3b43b3a07c3a7d2398381aea0f9cae64a7ef11d512b727` |
| `runs/train/day_x960/weights/best.pt` | 113.2 | day detector fine-tune, epoch 1 (ours); NOT shipped (owner's decision, rule missed by 0.0011) | `d0f151f94e1df6f3e9a8c793baa2c477736557af036acafa45268221320ef823` |
| `runs/train/night_x960/weights/best.pt` | 113.2 | night-only detector, epoch 7 (ours); NOT shipped (day -0.214) | `6c2c5271f3639e75f23db319793d33cf84a39b2ce6a3ca107c8271813eb0901d` |
| `runs/train/mixed_x960/weights/best.pt` | 113.2 | mixed day+night detector, epoch 1 (ours); NOT shipped (day -0.0146, limit -0.01) | `7b623bc0805710fc6812620e77c0963ac5a599c556b9df18ffb5641f758f3ada` |
| `runs/climb_gru/climb_gru.pt` | 0.1 | climbing skeleton GRU (ours; HMDB-51 dev, 2026-11-17); NOT shipped (alarms in 23 of 34 normal MEVA dev clips) | `88a0ddff504f7744b9e724beb76822758b48d198cec9aeaa42ee3a04ce037d95` |
| `runs/exdark/yolo26m_ft/weights/best.pt` | 42.2 | night attempt 1 (2026-11-03); rejected | `ed6fd19c17b931c5f244676ffbfe8f6161a952c510d5ff2d59906c4311b4270e` |
| `runs/night_mix/yolo26m_mix/weights/best.pt` | 42.2 | night attempt 2 (2026-11-03); rejected | `002887c705e22bf91a4f36964aaa8fe5705aeb97bf793fb7a5d9b5ba4b915892` |
| `runs/night3/attempt3_a/weights/best.pt` | 42.2 | night attempt 3a (2026-11-08); rejected | `5a2e97062d093ee7b0059c80b0889df0a07988aa5cc56991d3ccc3fa34da894d` |
| `runs/night3/attempt3_b/weights/best.pt` | 42.2 | night attempt 3b (2026-11-08); rejected; also the night model of the rejected brightness router | `a485b1a1aebf607f2bdfc484097dfb2eb7818db348fae085c0ae26ba50d4942c` |
| `weights/yolo26n.pt` | 5.3 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef` |
| `weights/yolo26s.pt` | 19.5 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b` |
| `weights/yolo26m.pt` | 42.2 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7` |
| `weights/yolo26l.pt` | 50.7 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26` |
| `weights/yolo26x.pt` | 113.2 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92` |
| `weights/yolo26n-pose.pt` | 7.5 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9` |
| `weights/yolo26s-pose.pt` | 23.0 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` |
| `weights/yolo26m-pose.pt` | 46.8 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4` |
| `weights/yolo26l-pose.pt` | 55.3 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf` |
| `weights/yolo26x-pose.pt` | 120.4 | public Ultralytics YOLO26 weights (AGPL-3.0); hash verified against the code | `08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d` |

Other checkpoints kept for resuming or inspection, not listed one by one (their hashes are in the raw list):
`runs/train/day_x960` (4 files, 0.88 GB), `night_x960` (6, 1.54 GB), `mixed_x960` (5, 1.21 GB),
`runs/reid/osnet_ain_market` (16 epoch checkpoints `model/model.pth.tar-<epoch>`, 0.44 GB), `osnet_ain_market_rp` (30, 2.16 GB),
`runs/night3` (19, 1.47 GB), `runs/exdark` and `runs/night_mix` (2 each). Nothing else under `~/hg-data` is a model (sizes in this paragraph are GiB).

What a new install gets: only the public files (YOLO26, and InsightFace / OSNet when recognition is turned on).
Every file marked "ours" was trained on this PC and is not distributed (non-commercial training data or backbones).
