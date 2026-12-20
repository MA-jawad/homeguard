# HomeGuard: final report

_2026-11-17, updated 2026-12-14 with the vacation batch (new day, night, fight and climb models; real-video re-runs) and 2026-12-20 (false-alarm headline rewritten after falls became review items; night verified). Every number here comes from a real run on the machine named next to it. Commands, raw files and dates for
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
Python 3.12; 368 automated tests run on CPU (2026-12-19).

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
| `accuracy` / `accuracy_cuda` | NVIDIA GPU with 12 GB+ | YOLO26x at 960 fine-tuned here (from 2026-12-14; stock before), an LLVIP night detector for cameras set to night by the clock (off by default), YOLO26x-pose, VideoMAE fall model and VideoMAE-large fight / climb model (none distributed: trained here on non-commercial data) | stock x@960 48.6 fps batch 1 (PyTorch FP16, 490 MB). Final test: one 10 fps camera processed at 2.7x real time with every model on (4.75 h of video in 1.77 h, GPU otherwise idle) |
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

**Across three kinds of real CCTV, phone alerts are now quiet too** (whole accuracy pipeline, every alert checked by
eye; metrics.md "Follow-up 2026-12-19"). Clearly false phone alerts an hour:

| Cameras | 2026-12-14 (superseded) | Since 2026-12-19 |
|---|---|---|
| Street Scene: a street seen from a few floors up, 1.04 h | 38.5 (all 40 were falls) | **0** |
| UCF-Crime normal: shop, office, mall and street CCTV, 6.01 h | 6.7 (35 of 40 were falls) | **0.83** (4 "camera moved" with no visible change, 1 person at the lens) |
| MEVA: outdoor campus, mid-height cameras, 7.67 h (already seen) | 0 | **0** (the fall model never fired; the same 10 real alerts) |

**What changed is a severity policy, not a model.** The first fix tried was a retrain: the fall model with "nobody
fell" clips from such cameras (2026-12-09) stopped the false falls but then missed every real fall (74/76 -> 0/76): it
had learned the cameras, so it was not shipped. Falls now go to the review list unless the owner marks a camera
`view: eye_level`, where they reach the phone as before. **The cost:** 3 real people knocked down in UCF-Crime fight
videos were phone alerts and are now review items (both videos keep their fight review item), and the review list
on looking-down cameras still fills up with false falls (35 in 6 h on UCF normal, 40 in 1 h on Street Scene). False
fight review items fell from 19.3 to **2.2 an hour** with the batch's large video model.
Older figures, kept for the record: UCF normal 7.3 clearly false phone alerts an hour (2026-11-17) and 6.7
(2026-12-14); Street Scene 31.7 an hour (2026-11-17, stock detector) and 38.5 (2026-12-14, December detector).

### Is it sensitive? (recall on real video)

| Alert | Result | Data, split | Date |
|---|---|---|---|
| Fall, video model (accuracy profile) | **74/76** real falls; but **9/81** daily activities (lying down, sitting) also flagged | GMDCSA-24 (test, seen once before) | 2026-11-11 |
| Fall, rule (+ GRU) (light profiles) | 28/76 real falls, 0/81 daily activities | GMDCSA-24 (held-out test at the time) | 2026-11-08 |
| Fall, rule with the accuracy models' skeletons | 31/76 (test, seen), 13/50 (dev); 0/131 daily activities | GMDCSA-24, CAUCAFall | 2026-11-15 |
| Bike taken | 4 ride-offs found with the accuracy models, 1 with the light ones (all checked by eye; no recall figure: the ride-offs were never counted) | MEVA test (seen) | 2026-11-15 |
| Fight, video model | cross-validated F1 0.844 (GRU 0.687) on short YouTube clips; false review items on CCTV 14.2 → 0.75/h | Surveillance Camera Fight (5 folds); MEVA test (seen) | 2026-11-11 |
| **Climbing** | rule: **0 of 100 real climbing videos** (2026-11-17). Large video model (2026-12): 28/30 test climbs scored alone, **14/30 through the whole pipeline** (all 16 misses were filmed with a moving camera, which the pipeline ignores on purpose; sport climbing, not wall or fence intrusion, which is untested); 0 look-alikes, 0 climbing alerts in 7 h of normal video | HMDB-51 "climb", official split 1, pre-registered | 2026-11-17 / 12-14 |
| Vandalism, stealing, burglary | **0 of 23 real crimes** by the rules meant for them; the fight model fires during about half of them under the wrong name | UCF-Crime test, pre-registered, run once | 2026-11-17 |
| Fights and robberies (review list) | 5/5 real fights, 3/5 robberies with a struggle (2026-11-17); with the large video model 5/5 and 2/5 (2026-12-14) | UCF-Crime test | 2026-11-17 / 12-14 |
| Crouching at a lock | no real video exists; synthetic (19/20) and one re-timed real squat (10/10) only | recall suite | 2026-11-15 |
| Camera moved | 6 alerts, all real pan-tilt moves (checked by eye), 0 false; no recall figure (the moves were never counted) | MEVA test + fresh (seen) | 2026-11-16 |

### The parts

| Part | Result | Data | Date |
|---|---|---|---|
| Detector (light), YOLO26m@640 | COCO 4-class mAP50-95 0.527; MOT17 person 0.365 | COCO val2017, MOT17 | 2026-10-30 / 11-10 |
| Detector (accuracy), stock YOLO26x@960 | COCO 0.533; CrowdHuman 0.513; MOT17 0.410 | test sets | 2026-11-15 |
| Detector (accuracy), YOLO26x@960 fine-tuned 30 epochs (ships) | COCO 0.566; CrowdHuman 0.645; **MOT17 0.481** (not in training) | test sets, run once after the val decision | 2026-12-14 |
| Night detection (the same day model) | NightOwls night test 0.418 vs 0.533 on COCO by day | NightOwls half never seen before | 2026-11-15 |
| Night detector on LLVIP (ships, clock-routed, off by default) | LLVIP night test person 0.495 (day model) → **0.560**; on day images 0.481 → 0.429 (MOT17) if a camera is wrongly routed | LLVIP test scenes, run once | 2026-12-14 |
| Day / night clock router (picks the night model by the sun's position) | **97.88 %** right (8,987 / 9,182), pre-registered pass mark 97 %: day 99.30 %, night 95.98 %; 139 of 195 misses are twilight frames labelled night | BDD100K val, run once | 2026-12-19 |
| Tracking | MOT17 static HOTA 37.4 (m@640) → 42.5 (x@960) → **53.4** (fine-tuned x@960); moving cameras 46.1 → 46.6 | MOT17 train | 2026-11-10 / 12-14 |
| Line counting | daily total within 3-8 % (39 or 35 vs truth 40 or 38); 71-83 % of single crossings found | MOT17 | 2026-11-01 / 11-14 |
| Event replay | held-out sequence: recall 82-86 %, precision 60-61 % (2026-11-14); fine-tuned detector 77 % / 63 % vs stock x@960 82 % / 60 % (within noise; 9 of 10 false events are re-entries under a new track id) | MOT17-02 (zones drawn before tuning) | 2026-11-14 / 12-14 |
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
| Day detector fine-tune (YOLO26x@960 on COCO + CrowdHuman + MOT20, 4 epochs under a compute cap) | crowded people val +0.124 (test: CrowdHuman +0.096, MOT17 +0.063), COCO val -0.0061 | pre-registered limit was -0.005: missed by 0.0011. The owner declined to bend a written threshold for a 0.001 difference. **Superseded 2026-12-14:** the same recipe run for all 30 epochs passed a new pre-registered rule (COCO +0.015, person +0.172 on val) and ships |
| Fall video model with "hard negatives" (overhead street and shop footage) | false falls 96.6 → 0 / h (Street Scene), 27.8 → 3.0 (UCF normal) | real falls 74/76 → **0/76**: it learned the cameras, not the motion (2026-12-09). The false falls were then taken off the phone by a severity-policy change instead (falls to the review list unless a camera is eye-level, 2026-12-19; section 4) |
| One VideoMAE-large for fall / fight / climb: its FALL output | 31/35 test falls | rule needed 33/35; fight and climb from it ship, fall stays on the older model (2026-12-10) |
| Night detectors, four attempts (ExDark; ExDark + COCO; head-only / early stop / brightness-routed; YOLO26x on ExDark + NightOwls: night-only, mixed, routed) | best on the clean night test: 0.418 → 0.532 | every one lost more day accuracy than the limit (night-only -0.214, mixed -0.0146 vs -0.01, routed -0.033) |
| Body ReID fine-tuned on Market-1501 | Market mAP 43 → 77 (in-domain) | on other cameras (MEVID) strangers got a family name 0.6 → 4.4 % of the time |
| Largest face pack (antelopev2) | equal on clean LFW | worse on small and blurred faces (16 px: 0.78 vs 0.93) |
| First crouch rule (hips near knees) | 10/10 MEVA alerts were people sitting | replaced by head-down + feet-still + seat map |
| Fall rule v2 (lower head drop) | better on dev | fired on synthetic slow lie-downs; it would have scored best on the test set, and was still not switched to |
| Batched detection across cameras | 8.05 vs 8.54 fps per camera | slower: detection is a small share of the work |
| Camera-motion veto, first version (phase correlation alone) | would have suppressed 4 of 79 real falls | replaced by a version that checks the shift explains the change across the picture |
| Night model routed by image brightness (2026-11-17, after the owner overrode the per-photo day rule for routing) | night +0.062 | a new pre-registered rule failed on 3 of 4 points: dim indoor cameras are routed to "night" 33-100 % of the day |
| Climbing skeleton GRU trained on HMDB-51 | real climbs 0/30 -> 18/30 on test | alarms in 23 of 34 normal MEVA clips |
| Climbing-posture photo classifier, Roboflow web photos (2026-12-19) | held-out photos: recall 0.085 -> 0.444 vs the hands-up cue | on 14.7 h of normal CCTV, hands-up OR classifier 3.67 -> 10.53 firings/h (limit 4.59); 19/67 people standing at a fence flagged |
| Lock / break-in posture photo classifier, Kaggle thief frames (2026-12-19) | val recall 8/9 lock, 0.46 break-in (same clips) | held-out scenes 0/86 lock, 0/121 break-in; ~27 firings/h each on normal CCTV |

Training compute: 65.9 GPU-hours of training up to 2026-11-17, of which 13.0 (20 %) produced a model that ships (the
two video models); the rest bought the knowledge that those models should not ship. All jobs, evaluations included:
89.2 GPU job-hours on one RTX 2000 Ada (metrics.md, "Compute and data used"). The December batch: 157.9 wall-clock
hours of GPU jobs (day detector at most 121.1, fall candidate 13.5, night 6.2, large video model 5.1; the rest
evaluations); 132.3 of the 145.8 training hours went into models that ship (metrics.md, running tally).

## 6b. Where this works and where it does not (2026-12-14, rewritten 2026-12-20)

What the evidence supports, in one place. "Works" means measured on real video that was not used to tune it. The
main change since 2026-12-14: on every kind of camera tested, phone alerts are now quiet (0-0.83 clearly false an
hour), because falls became review items unless a camera is marked eye-level (2026-12-19). That is a severity-policy
change made after a retrain of the fall model failed; the fall model itself is unchanged and still misfires on
cameras that look down, now on the review list.

| Situation | Works? | Evidence |
|---|---|---|
| Outdoor camera at mid height (a driveway, a yard, a campus path), by day | **yes, quiet**: 0 phone alerts in 4.75 h of clean final test; 0 false in 7.67 h of seen MEVA with the December models | MEVA final test, 2026-11-16; MEVA budget, 2026-12-19 |
| Shop, office and mall CCTV, phone alerts | **mostly quiet**: 0.83 clearly false an hour (camera-health alerts and a person at the lens) | UCF-Crime normal, 6 h, 2026-12-19 |
| A camera that looks DOWN (a street from a few floors up, a shop counter, an office ceiling) | **quiet on the phone** (Street Scene 0 an hour), **noisy on the review list**: the video fall model fires 5.8 (UCF normal) to 38.5 (Street Scene) times an hour there, as review items | Street Scene, UCF-Crime, 2026-12-19 |
| Counting people across a line on a fixed camera | **yes**, daily totals within 3-8 %; single crossings 34 of 40 found with the accuracy detector | MOT17, 2026-11-14 / 12-14 |
| Following people on a fixed camera | **yes**, clearly better since December (HOTA 42.5 → 53.4) | MOT17 static, 2026-12-14 |
| A fight in view | **found** (5/5 real fights) as a review item, 2.2 false reviews / h on busy indoor CCTV | UCF-Crime test, 2026-12-14 |
| A person knocked down in a fight | **on the review list** since 2026-12-19 (3 real knock-downs were phone alerts before), next to the fight's own review item | UCF-Crime test, 2026-12-19 |
| A parked bike ridden away in plain view | **found**: 4 real ride-offs detected and checked by eye on MEVA test; no recall figure (ride-offs never counted); experimental, review list | MEVA, 2026-11-15 |
| A camera turned or covered | **found**: 6 alerts, all real moves; recall not measured (moves never counted) | MEVA, 2026-11-16 |
| Someone climbing, on a fixed camera | **unknown for intrusion**: 14/30 HMDB-51 sport climbs (3/3 fixed-camera, 11/27 moving-camera; the 16 misses are all moving-camera clips, ignored by design). No wall or fence intrusion footage tested; review list only | HMDB-51, 2026-12-14 |
| A fall in a room at eye level | **found** (74/76) but lying down / sitting also flags (9/81); a phone alert only from a camera marked `view: eye_level`, else the review list | GMDCSA-24, 2026-11-11; policy 2026-12-19 |
| Burglary, stealing, vandalism | **no**: 0/23 by their rules; the fight model sometimes fires during them under the wrong name | UCF-Crime, 2026-12-14 |
| Night (GPU profile) | **verified on public data, both halves**: the night model finds people better at night (LLVIP test 0.495 → 0.560, pre-registered rule, 2026-12-14) and the clock router picks day or night right for 97.88 % of BDD100K val against a pre-registered 97 % (day 99.30 %, night 95.98 %; 139 of the 195 misses are twilight frames labelled night; 2026-12-19). **Off by default on every camera** (needs a location or schedule; a camera wrongly set to night loses day accuracy). Not tested on a home camera at night or on infrared | LLVIP, BDD100K val |
| A camera on the move (pan-tilt, hand-held) | **by design silent** for skeleton and video rules while it moves (veto); camera-moved alerts instead | MEVA G339, HMDB "cm" clips |
| CPU-only machine | **detection, tracking, counting and zone rules only**; no pose-based alerts | lab PC benchmarks, 2026-11 |
| Recognising family by face | **at the door, close up** (29 % of tracks named, 0.9 % wrong); not across a yard | MEVID, 2026-11-08 |

Superseded rows, kept as they were written:
- 2026-12-14, "Any camera that looks DOWN (shop counter, office ceiling, a street from a few floors up, fisheye): **no:
  noisy**: the video fall model fires 6-38 times an hour" (UCF-Crime, Street Scene). Replaced 2026-12-19 by the two
  rows above after falls became review items; the misfiring itself is unchanged.
- 2026-12-14, "Night: **not proven at a home**: a better night model exists (LLVIP +0.065), used only for cameras given
  a location or schedule" (router night side untested until 2026-12-19). Still true that no home camera was tested.

## 7. Known gaps

1. **Burglary, theft and vandalism are not detected on real video** (0/23 crimes by their rules), and crouching at a
   lock has no real video at all. Climbing (review-only): 14/30 is HMDB-51 sport-climbing footage (walls, bouldering, poles, rock), not wall or fence intrusion; all 16 misses are moving-camera clips the pipeline ignores by design; 3/3 fixed-camera climbs were found. No intrusion-climbing footage has been tested.
1b. **The fall model still misfires on indoor and overhead cameras; since 2026-12-19 only the review list sees it.**
   It raises ~5.8 false falls an hour on UCF-Crime's normal videos and 38.5 on a street seen from above. Retraining it
   with such footage failed (0/76 real falls afterwards), so falls became review items unless the camera is marked
   eye-level: clearly false phone alerts Street Scene 38.5 → 0 an hour, UCF normal 6.7 → 0.83, MEVA 0 → 0. The review
   list still fills up on those cameras, and 3 real knock-downs in fight videos now wait in it instead of ringing the
   phone. (Before 2026-12-19 this gap read "noisy on indoor and overhead cameras", 7.3 and 6.7 false phone alerts an
   hour on UCF normal.)
2. **Night is verified on public data, not at a home.** Both halves passed their pre-registered rules: the LLVIP night
   model (0.495 → 0.560, 2026-12-14) and the clock router (97.88 % of BDD100K val against 97 %; night 95.98 %, mostly
   twilight that annotators called night; 2026-12-19). It stays off until a camera is given a location or a schedule,
   and no night home-CCTV or infrared video was tested. (Until 2026-12-19 this gap read "night is only half proven":
   the router's night side was untested.)
3. **Fight recall on real CCTV rests on 5-8 videos**; fights go to a review list, never to the phone.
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

21 public datasets (COCO and MEVA in several folders), 479 GB on disk on 2026-12-14 including derived training
copies (152 GB on 2026-11-16); the largest are UCF-Crime 192 GB (97 GB videos + 95 GB downloaded archives, which could
be deleted), Street Scene 92 GB, XD-Violence 33 GB (partial, unused), MEVID 28 GB, MEVA 25 GB, CrowdHuman 21 GB. Licences and what may be shown are in [`licenses.md`](licenses.md); several are non-commercial,
which is why the models trained on them stay on the lab PC. No home footage, family photos or face embeddings were
ever stored on the shared lab PC; face features were tested on public data only.

## 9. Where to look next

- Per-rule evidence and what is unproven: [`evidence_map.md`](evidence_map.md)
- Every measurement with its command and date: [`metrics.md`](metrics.md)
- Every design choice with its alternatives: [`decisions.md`](decisions.md)
- Interview questions and answers per phase: [`concepts/`](concepts/) and [`interview_pack.md`](interview_pack.md)
- Model files and their checksums: [`weights_manifest.md`](weights_manifest.md)
