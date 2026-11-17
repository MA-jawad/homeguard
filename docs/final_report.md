# HomeGuard: final report

_2026-11-17 (real-video results of the same day added). Every number here comes from a real run on the machine named next to it. Commands, raw files and dates for
each are in [`metrics.md`](metrics.md); choices and their alternatives in [`decisions.md`](decisions.md); what each
alert rule is and is not proven to do in [`evidence_map.md`](evidence_map.md); plain-words limits in
[`limitations.md`](limitations.md)._

## 1. What it is

HomeGuard is an open-source, self-hosted AI system for home CCTV cameras. It reads the RTSP streams of ordinary IP
cameras, finds people and vehicles, follows them, and applies rules: someone in the driveway at night, a parked bike
taken, a camera covered or turned, a person climbing, crouching at a lock, falling, fighting or hitting a car. It sends
the important alerts to the owner's phone (Telegram), puts minor ones in a daily digest, and keeps doubtful ones on a
local dashboard for review. Line counters give daily in/out totals. Recognising family members by face is optional and
off by default.

It is built to run on whatever hardware the owner already has. A probe looks at the GPU, CPU and memory and picks a
profile: a large detector and video models on a good NVIDIA GPU, a mid-size detector on a small GPU, detection only on
a CPU. Everything stays on the owner's machine.

It started as a final-year student project and grew into something meant for a stranger to install. The code is
Python 3.12; 319 automated tests run on CPU.

## 2. Architecture

```
 RTSP cameras ─► reader threads (one per camera; newest frame only, reconnect with backoff)
                     │
                     ▼
 hardware probe ─► profile ─► one shared pipeline process for all cameras
                     │
   detect (YOLO26, TensorRT / CUDA / OpenVINO / ONNX)  ─►  track (ByteTrack + re-link by position)
                     │
   per frame, only what a rule needs:
     • pose (YOLO26-pose) for people a skeleton rule can use ─► action monitor (fall, crouch, climb, run, fast limbs,
       fight GRU) ─ or, in the accuracy profile, whole-frame VideoMAE fall / fight models
     • camera-motion check (phase correlation) ─► holds pose-driven alerts back while the camera itself moves
     • optional: face (SCRFD + ArcFace) at the door camera, body ReID (OSNet) across cameras ─► identity
     • camera health: covered / moved / offline
                     │
   rule engine (zones, lines, loitering, parked objects, actions, vandalism; debounce, cooldown, severity)
                     │
   policy: HIGH ─► instant Telegram alert · LOW ─► daily digest · REVIEW ─► dashboard list
                     │
   storage: SQLite (WAL, fsync), encrypted embeddings (Fernet), clips with a crash-safe spool, outbox with retry
   dashboard: FastAPI on 127.0.0.1 (live view, events, review list, counts, zone drawing)
```

Code layout: `src/homeguard/` (runtime, ingest, vision, events, storage, bot, api), `configs/` (every threshold),
`scripts/` (evaluations and benchmarks), `training/` (data preparation and training), `tests/`.

## 3. Hardware profiles and what each number needs

| Profile | Chosen when | Detector and models | Measured on the lab PC |
|---|---|---|---|
| `accuracy` / `accuracy_cuda` | NVIDIA GPU with 12 GB+ | stock YOLO26x at 960, YOLO26x-pose, VideoMAE fall and fight models (not distributed: trained here on non-commercial data) | stock x@960 48.6 fps batch 1 (PyTorch FP16, 490 MB). Final test: one 10 fps camera processed at 2.7x real time with every model on (4.75 h of video in 1.77 h, GPU otherwise idle) |
| `nvidia_tensorrt` / `nvidia_cuda` | NVIDIA GPU 4 GB+ | YOLO26m at 640, YOLO26s-pose, fight GRU, fall rule (+ GRU) | YOLO26m 4.6 ms TensorRT FP16 / 5.4 ms PyTorch; 4 cameras: ~15 fps per camera (TensorRT), ~10.8 (PyTorch) |
| `nvidia_small` | NVIDIA GPU 1.5 GB+ | YOLO26s | not benchmarked separately |
| `cpu_openvino` / `cpu_onnx` | no NVIDIA GPU | YOLO26s / n; **detection only, no pose alerts** | YOLO26s OpenVINO 14.6 ms on 4 cores; two 1080p cameras ~5.7 fps each on 4 cores |
| `apple_mps` | Apple Silicon | YOLO26s | untested (no Mac) |

The lab PC: Intel Xeon w5-2565X (18 cores), 62 GB RAM, one NVIDIA RTX 2000 Ada 16 GB, Ubuntu, shared with other users.
Training needed the 16 GB GPU; running the light profiles needs a few hundred MB of VRAM.

## 4. Headline numbers

Every number: what was measured, the data and split it comes from, the date. "Seen" = the split had been looked at
before, so the number is a comparison, not a clean test.

### Is it quiet? (false alarms)

| Measurement | Result | Data, split | Date |
|---|---|---|---|
| **Clean final test, whole accuracy pipeline, run once** | **0 instant alerts and 0 review items in 4.75 h**; digest 6.95/h (33 items, checked by eye: 25 true, 7 borderline, 1 false) | MEVA 2018-03-05 + 03-14, 57 clips, registered before download, never seen; code frozen at `4861033` | 2026-11-16 |
| End-to-end accuracy pipeline (before the last two rule fixes) | 11 instant in 7.67 h: 6 real camera moves, 4 real bike ride-offs, **1 false (0.13/h)**; 1 false review item | MEVA test + fresh, **seen** | 2026-11-16 |
| Light profile, unseen days at the time | 0.60 instant/h, **0 false**, 0.4 review items/h | MEVA fresh days (5 h), pre-registered, run once | 2026-11-08 |
| First held-out split, light profile | 55.9 notifications/h before the alert policy → 1.87 instant/h, 0.37 false/h | MEVA test (2.67 h) | 2026-11-06 |

What the clean final test does NOT show: recall. No fall, fight, climb, crouch at a lock, vandalism or bike theft is
known to happen in those clips, and the pan-tilt camera did not move that day, so the camera-motion veto and the
camera-health rules were not exercised. 0 events in 4.75 h is compatible with a true rate up to 0.78 per hour (95 %).

**On cameras unlike MEVA it is not quiet.** UCF-Crime's 6 h of normal shop, office, mall and street CCTV (run once,
2026-11-17, every alert checked by eye): **7.3 clearly false phone alerts an hour** (6.3 of them falls from the video
fall model, which has never seen a counter from above) and 19 false fight review items an hour. The MEVA numbers above
hold for outdoor, mid-height cameras like MEVA's.

### Is it sensitive? (recall on real video)

| Alert | Result | Data, split | Date |
|---|---|---|---|
| Fall, video model (accuracy profile) | **74/76** real falls; but **9/81** daily activities (lying down, sitting) also flagged | GMDCSA-24 (test, seen once before) | 2026-11-11 |
| Fall, rule (+ GRU) (light profiles) | 28/76 real falls, 0/81 daily activities | GMDCSA-24 (held-out test at the time) | 2026-11-08 |
| Fall, rule with the accuracy models' skeletons | 31/76 (test, seen), 13/50 (dev); 0/131 daily activities | GMDCSA-24, CAUCAFall | 2026-11-15 |
| Bike taken | 4 ride-offs found with the accuracy models, 1 with the light ones (all checked by eye; total unknown) | MEVA test (seen) | 2026-11-15 |
| Fight, video model | cross-validated F1 0.844 (GRU 0.687) on short YouTube clips; false review items on CCTV 14.2 → 0.75/h | Surveillance Camera Fight (5 folds); MEVA test (seen) | 2026-11-11 |
| **Climbing** | **0 of 100 real climbing videos** (the rule); a skeleton model trained on dev found 18/30 on test but would alarm in 23 of 34 normal MEVA clips, so it is not shipped | HMDB-51 "climb", official split 1, pre-registered | 2026-11-17 |
| Vandalism, stealing, burglary | **0 of 23 real crimes** by the rules meant for them; the fight model fires during about half of them under the wrong name | UCF-Crime test, pre-registered, run once | 2026-11-17 |
| Fights and robberies (review list) | 5/5 real fights, 3/5 robberies with a struggle | UCF-Crime test | 2026-11-17 |
| Crouching at a lock | no real video exists; synthetic (19/20) and one re-timed real squat (10/10) only | recall suite | 2026-11-15 |
| Camera moved | 6/6 real pan-tilt moves alerted, 0 false | MEVA test + fresh (seen) | 2026-11-16 |

### The parts

| Part | Result | Data | Date |
|---|---|---|---|
| Detector (light), YOLO26m@640 | COCO 4-class mAP50-95 0.527; MOT17 person 0.365 | COCO val2017, MOT17 | 2026-10-30 / 11-10 |
| Detector (accuracy), stock YOLO26x@960 | COCO 0.533; CrowdHuman 0.513; MOT17 0.410 | test sets | 2026-11-15 |
| Night detection (the same day model) | NightOwls night test 0.418 vs 0.533 on COCO by day | NightOwls half never seen before | 2026-11-15 |
| Tracking | MOT17 static HOTA 37.4 (m@640) → 42.5 (x@960) | MOT17 train | 2026-11-10 |
| Line counting | daily total within 3-8 % (39 or 35 vs truth 40 or 38); 71-83 % of single crossings found | MOT17 | 2026-11-01 / 11-14 |
| Event replay | held-out sequence: recall 82-86 %, precision 60-61 % | MOT17-02 (zones drawn before tuning) | 2026-11-14 |
| Face verification (optional) | LFW 99.65 % (10-fold), TAR 0.9987 at FAR 1e-5 | LFW | 2026-11-01 |
| Identity across cameras (optional) | door face names 29 % of tracks (0.9 % wrong); body handover 16 % correct, 0.1 % wrong | MEVID (household of 4) | 2026-11-08 |
| Crash safety | hard kill: 441/441 events kept, 0/345 clips unplayable, back in 7-9 s; simulated power cut: playable clips 0 % → ~100 % after fsync fixes | lab PC, 4 public cameras | 2026-11-06 / 11-08 |
| Telegram outage | 5-minute outage + restart: 0 of 60 alerts lost (30 before the outbox) | simulated | 2026-11-03 |

## 5. Methodology: why the numbers can be trusted

- **Pre-registered splits and ship rules.** Before any training, the splits and the rule that decides whether a new
  model ships were committed to git (`configs/eval/accuracy_splits.yaml`, `meva_splits.yaml`). Changes after a look are
  dated amendments; the old text stays.
- **Choose on dev or val, report test once.** Test sets are scored after the decision and are not acted on. A split
  that has been looked at is labelled "already seen" from then on.
- **Frozen rules before a held-out run.** The fresh days and the final test were run with the code frozen in a named
  commit; nothing was tuned afterwards. The final test's commit is recorded inside its result file.
- **Every alert of a held-out run is checked by eye**, and the verdicts are written next to the numbers.
- **Evidence kinds are never mixed.** Synthetic stick figures prove the logic and timing; real skeletons edited into an
  event prove robustness to real pose noise; only real video proves the whole system. The evidence map says which is
  which for every rule.
- **Mistakes are reported, not quietly fixed.** For example: an early power-cut simulator damaged real model files
  (restored, guarded, reported); a "4 of 6 false firings were camera movement" claim turned out to be 2 of 6; one of my
  own test cases had a construction fault that made it fail (fixed and recorded as a changed test).
- **Real numbers only**, each with its machine, command and date; "GPU shared" when another job used the GPU.

## 6. What was tried and not shipped, and why

| Experiment | Result | Why not shipped |
|---|---|---|
| Day detector fine-tune (YOLO26x@960 on COCO + CrowdHuman + MOT20, 4 epochs under a compute cap) | crowded people val +0.124 (test: CrowdHuman +0.096, MOT17 +0.063), COCO val -0.0061 | pre-registered limit was -0.005: missed by 0.0011. The owner declined to bend a written threshold for a 0.001 difference |
| Night detectors, four attempts (ExDark; ExDark + COCO; head-only / early stop / brightness-routed; YOLO26x on ExDark + NightOwls: night-only, mixed, routed) | best on the clean night test: 0.418 → 0.532 | every one lost more day accuracy than the limit (night-only -0.214, mixed -0.0146 vs -0.01, routed -0.033) |
| Body ReID fine-tuned on Market-1501 | Market mAP 43 → 77 (in-domain) | on other cameras (MEVID) strangers got a family name 0.6 → 4.4 % of the time |
| Largest face pack (antelopev2) | equal on clean LFW | worse on small and blurred faces (16 px: 0.78 vs 0.93) |
| First crouch rule (hips near knees) | 10/10 MEVA alerts were people sitting | replaced by head-down + feet-still + seat map |
| Fall rule v2 (lower head drop) | better on dev | fired on synthetic slow lie-downs; it would have scored best on the test set, and was still not switched to |
| Batched detection across cameras | 8.05 vs 8.54 fps per camera | slower: detection is a small share of the work |
| Camera-motion veto, first version (phase correlation alone) | would have suppressed 4 of 79 real falls | replaced by a version that checks the shift explains the change across the picture |
| Night model routed by image brightness (2026-11-17, after the owner overrode the per-photo day rule for routing) | night +0.062 | a new pre-registered rule failed on 3 of 4 points: dim indoor cameras are routed to "night" 33-100 % of the day |
| Climbing skeleton GRU trained on HMDB-51 | real climbs 0/30 -> 18/30 on test | alarms in 23 of 34 normal MEVA clips |

Training compute: 65.9 GPU-hours of training, of which 13.0 (20 %) produced a model that ships (the two video
models); the rest bought the knowledge that those models should not ship. All jobs, evaluations included: 89.2 GPU
job-hours on one RTX 2000 Ada (metrics.md, "Compute and data used").

## 7. Known gaps

1. **Climbing, burglary, theft and vandalism are not detected on real video** (0/100 climbs, 0/23 crimes), and
   crouching at a lock has no real video at all.
1b. **Noisy on indoor and overhead cameras:** ~7 false phone alerts an hour on UCF-Crime's normal videos.
2. **Night is unproven.** Night detection is the day model's (0.42 vs 0.53 by day) and no night CCTV video was tested.
3. **Fight recall on real CCTV is unknown**; fights go to a review list, never to the phone.
4. **The video fall model flags 11 % of daily activities** (lying down, sitting) on the indoor test set.
5. **A real event during a camera move is not reported** (the veto holds alerts back for 3 s after it moves).
6. **The two latest rule fixes** (climbing needs the hips to rise; people inside a vehicle are ignored) are validated on
   synthetic and edited cases; the final test contained no situation that exercised them.
7. **All held-out footage is one campus by day** (MEVA). Nothing was tested at a real home.
8. **Platforms:** Linux tested; macOS and Windows resolver-checked only; Docker built only in CI.
9. **The best models are not distributed** (non-commercial training data and backbones): a new install gets the
   public detector and pose model, and the rules and GRUs instead of the video models.

Gated datasets that would close gaps 1-3 (NTU RGB+D, RWF-2000, UBI-Fights, VIRAT, MSMT17) need agreements;
draft requests are in [`data_requests.md`](data_requests.md).

## 8. Data

18 public datasets, 152 GB on disk; the largest are MEVID 28 GB, MEVA 25 GB, CrowdHuman 21 GB, COCO train 19 GB,
NightOwls 18 GB. Licences and what may be shown are in [`licenses.md`](licenses.md); several are non-commercial,
which is why the models trained on them stay on the lab PC. No home footage, family photos or face embeddings were
ever stored on the shared lab PC; face features were tested on public data only.

## 9. Where to look next

- Per-rule evidence and what is unproven: [`evidence_map.md`](evidence_map.md)
- Every measurement with its command and date: [`metrics.md`](metrics.md)
- Every design choice with its alternatives: [`decisions.md`](decisions.md)
- Interview questions and answers per phase: [`concepts/`](concepts/) and [`interview_pack.md`](interview_pack.md)
- Model files and their checksums: [`weights_manifest.md`](weights_manifest.md)
