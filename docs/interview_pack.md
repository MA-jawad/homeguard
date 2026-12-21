# Interview pack (2026-11-08, accuracy batch added 2026-11-11, headline rewritten 2026-12-20)

The one-table version, rule by rule: `docs/evidence_map.md`.

One page to read before an interview: the numbers I quote, how they were made honest, what failed, and what is
still weak. Every number links to the run in `docs/metrics.md` (machine, command, date). Lab PC: Ubuntu, RTX 2000
Ada 16 GB, 36 CPU threads, 64 GB RAM, shared with other users.

## 1. The 30-second version

HomeGuard is a self-hosted AI CCTV that runs on whatever hardware you have: it probes the machine and picks a
profile (TensorRT > CUDA > OpenVINO / ONNX Runtime on CPU). It detects people and vehicles, tracks them, reads body
pose for suspicious activity, counts line crossings, optionally recognises family by face (opt-in, encrypted), and
alerts on Telegram. The interesting part is not the models; it is making alerts trustworthy: on footage it was never
tuned on, on 5 hours of public footage from four days it had never seen, 0.60 alerts per hour reached the phone, and none of them was false (all three were a pan-tilt camera really moving). Since 2026-12-19 that holds on three kinds of real CCTV, not just the campus: clearly false phone alerts an hour 0 on a street seen from above, 0.83 on shop and office cameras, 0 on the campus. I got there by changing where fall alerts go after a retrain failed, and I can say what it cost.

## 2a. The December headline (2026-12-20): quiet on the phone across camera types, and night verified

This replaces the old line "quiet on MEVA-like cameras, noisy on shop, office and downward-looking cameras". Whole
accuracy pipeline, every phone alert checked by eye (metrics.md "Follow-up 2026-12-19"):

| Clearly false phone alerts an hour | 2026-12-14 (superseded) | Since 2026-12-19 |
|---|---|---|
| Street Scene, a street seen from a few floors up (1.04 h) | 38.5 (all falls) | **0** |
| UCF-Crime normal, shop / office / mall / street CCTV (6.01 h) | 6.7 (5.8 of them falls) | **0.83** (camera-moved with no visible change, a person at the lens) |
| MEVA, outdoor campus, mid-height (7.67 h, already seen) | 0 | **0** (the fall model never fired; the same 10 real alerts) |

Earlier still: UCF normal 7.3 an hour and Street Scene 31.7 an hour (2026-11-17, stock detector).

- **How:** a severity-policy change, not a model. Falls are review items unless the owner marks a camera
  `view: eye_level`. The model fix came first and failed: retraining the fall model with overhead "nobody fell" clips
  removed the false falls but also every real one (74/76 -> 0/76; it learned the cameras), so it was not shipped.
- **The cost, said first:** 3 real people knocked down in UCF-Crime fight videos were phone alerts and are now review
  items (the fights themselves are still listed), and the review list on cameras that look down still fills with
  false falls (35 in 6 h on UCF normal, 40 in 1 h on Street Scene).
- **Night, verified on public data, both halves, each against a rule written before the run:** the LLVIP night
  model, people 0.495 -> 0.560 at night (2026-12-14); the clock router, 97.88 % of 9,182 BDD100K val images against
  97 % (day 99.30 %, night 95.98 %; 139 of the 195 misses are twilight frames the annotators called night;
  2026-12-19). Off by default per camera: it needs a location or schedule, and a wrongly routed camera loses day
  accuracy (0.481 -> 0.429). Never tested on a home camera at night or on infrared.

## 2. Headline numbers (the ones to quote)

| What | Number | Data and split | Where |
|---|---|---|---|
| False alarm budget, fresh held-out days | 13.0 notifications/h if all sent -> **0.60 instant/h, 0 false** (3 real pan-tilt moves); digest 12.0/h; review 0.4/h | MEVA 2018-03-09/11/12/13, 60 clips, 5.0 h, pre-registered, run once | metrics.md "False alarm budget: fresh days" |
| False alarm budget, first held-out split | 55.9 notifications/h -> 1.87 instant alerts/h, 0.37 false/h | MEVA 2018-03-15, 2.67 h | metrics.md "False alarm budget (2026-11-06)" |
| Fall recall on real video | dev CAUCAFall 7/50 -> 32/50 (rule + skeleton GRU); held-out test GMDCSA-24 27/76 -> **28/76**, 0/81 false on daily clips. The dev gain did not transfer, and I report that | dev/test stated before any change, test run once | metrics.md "Fall recall: dev vs held-out test" |
| Rules not inert (synthetic / semi-synthetic) | fall 20/20 sideways, crouch 19/20, climb 15/20, bike theft 40/40; real skeletons edited: fall 30/30, climb 27/30, bike 12/12 | stick figures; real MEVA dev skeletons | metrics.md "Recall suite" |
| Detector | YOLO26m FP16: mAP50-95 0.527 on COCO val2017 (4 classes), 4.0 ms inference | COCO val2017 | metrics.md Phase 1 |
| Tracker | ByteTrack vs IoU baseline: HOTA +5.9, IDF1 +9.9, ID switches 189 -> 106 (static MOT17) | MOT17 train | metrics.md Phase 2 |
| Face recognition | LFW 99.65 % (10-fold), TAR 0.9987 at FAR 1e-5 | LFW | metrics.md Phase 4 |
| Body ReID | OSNet-AIN Market-1501 Rank-1 70.0 %, mAP 43.3 % | Market-1501 | metrics.md Phase 5 |
| Speed, 4 cameras | +32 % fps PyTorch (8.20 -> 10.84 per camera), +77 % TensorRT (8.47 -> ~15.0) from gating and batching ReID/pose | public fake cameras | metrics.md batch 2026-11-03 |
| CPU only | works end to end (OpenVINO yolo26s, ~9.9 fps detection) | | metrics.md Phase 8 |
| Line counting | daily total -8 % vs MOT17 truth (35 vs 38); 71 % of crossings found | MOT17 | metrics.md Phase 9 |
| Hard kill (5 x SIGKILL, real system) | database intact 6/6, 447/447 stored events keep a playable clip; 2 of 449 events lost in the memory queue | public fake cameras | metrics.md crash tests |
| Power cut (simulated, no root) | worst case: 0 -> 98-100 % of stored events keep a playable clip after the durability fix (fsync folders after renames, spool flushed each second); database intact, 0 stored events lost; cost ~-3 % fps, +10-20 ms p95 | strace replay | metrics.md "Power cut (simulated)" |

### Accuracy batch (2026-11-10/11, good GPU, `accuracy` profile; hardware: RTX 2000 Ada 16 GB)

| What | Number | Data and split | Hardware needed |
|---|---|---|---|
| Detector sweep (stock) | COCO 4-class mAP50-95: m@640 0.527 -> x@640 **0.563**; MOT17 person: m@640 0.365 -> x@1280 **0.423**; larger inputs hurt COCO, help MOT17 | COCO val2017, MOT17 (test sets) | x@960 runs 48.6 fps batch 1 (PyTorch FP16), 490 MB |
| Tracking with stock x@960 (both with position re-linking) | MOT17 static HOTA 37.4 -> **42.5**, IDF1 41.1 -> 48.6; ID switches 92 -> 180 (more, smaller people tracked) | MOT17 train | same |
| Counting and events with stock x@960 | line crossings found 31/40 -> 33/40; event replay recall 79 -> 87 % (tuned sequences) but 86 -> 82 % on the held-out one, precision 61 -> 60 %: a +5 HOTA detector moves events by 1-3 | MOT17 (zones fixed 2026-11-01; 02 held out) | same |
| Video fight model (VideoMAE fine-tuned + HMDB-51) | CV F1 0.687 (GRU) -> **0.844**; unseen CCTV false reviews **14.2 -> 0.75/h** | dev: Surveillance Camera Fight folds + MEVA dev; test: MEVA test (already seen), once | NVIDIA GPU; ~2 VideoMAE passes per camera per second |
| Video fall model | dev 32/50 -> 48/50; held-out GMDCSA-24 **28/76 -> 74/76**, but daily activities flagged **0/81 -> 9/81** | dev CAUCAFall; test GMDCSA-24 (already seen), once | same |
| Larger pose model (x vs s) | OKS mAP 0.627 -> 0.714; falls +1/50 on dev; fight GRU reviews +40 % | COCO val keypoints; dev rules | 11 ms vs 5 ms |
| Body ReID fine-tune | Market test 43.3 -> 77.4 mAP (now in-domain) but MEVID wrong names 0.1 -> 1.2 %: **not shipped** | Market (in-domain), MEVID (cross-domain) | - |
| Largest face pack (antelopev2) | ties on clean LFW (99.63 vs 99.65 %), worse at 16 px (TAR 0.78 vs 0.93): **not shipped** | LFW + degraded copies | - |
| Video models on the fresh days (5 h, already seen) | fight 0.4 reviews/h (2, both false: same as the GRU); fall 2 model firings, both while the pan-tilt camera moved with nobody in view. 4 of all 6 false firings are camera motion | MEVA fresh, once; alarms checked by eye | no camera-motion veto yet |
| Accuracy models on MEVA, rule replay (x@960 + x-pose) | real bike ride-offs found **1 -> 4** on 2.67 h of test (all checked by eye); new false instant alerts: 1 climbing (dev), 1 vandalism (test), 0 on 5 h of fresh | already-seen splits, frozen rules, comparison only | camera-health rules and video models not in this replay |
| Camera-motion veto (phase correlation + grid check) | pan-tilt camera, live code path: fall-model false firings **14 -> 0**, fight 2 -> 2 (those come 7 s after the camera stopped); never active on 9.9 h of fixed cameras or on 260 real fall / daily clips; first version would have vetoed 4/79 real falls, caught before shipping | thresholds on dev (MOT17, MEVA dev, CAUCAFall, simulated pans); other sets run once, already seen | ~4 ms per 1080p frame (busy CPU) |
| Day detector fine-tune (yolo26x@960, COCO + CrowdHuman + MOT20, 4 epochs under a compute cap) | val: people in crowds **0.465 -> 0.589**, COCO 4-class 0.5519 -> 0.5458 = -0.0061 against a pre-registered limit of -0.005: **not shipped, missed by 0.0011**. Test once: COCO -0.003, CrowdHuman +0.096, MOT17 +0.063 | pre-registered split and rule; test looked at after the decision | 16 GB GPU, ~24 GPU-hours |
| Night detector candidates (yolo26x@960 from the day model; night-only, mixed 1:1, routed by brightness) | val night score 0.372 -> **0.482 / 0.422 / 0.475**, but day 0.552 -> 0.338 / 0.537 / 0.519; limit -0.01: **nothing ships** (mixed missed by 0.0046). Clean NightOwls test once: 0.418 -> 0.532 / 0.517 / 0.507 | pre-registered splits and rule; NightOwls half never seen before = clean night test | 16 GB GPU, ~17 GPU-hours |
| **CLEAN FINAL TEST** (whole accuracy pipeline, code frozen at 4861033, run once) | **0 instant alerts, 0 review items in 4.75 h**; 33 digest items checked by eye: 25 true, 7 borderline, 1 false | MEVA 2018-03-05/14, 57 clips registered before download, never seen | 1.77 h processing, GPU idle |
| **Whole accuracy pipeline, end to end, one run** | 11 instant alerts in 7.67 h: 6 real camera moves, 4 real bike ride-offs, **1 false (0.13/h)**; 0 fall alerts; 1 false review item | MEVA test + fresh, **already seen, comparison only**; code before the two rule fixes | 6.2 h of processing on a shared GPU |
| Two false alerts fixed without touching the clips that showed them | look-alikes with the old rules 20/20, 28/28 (arms up, legs hidden), 20/20, 13/25, 30/30 (person inside a car) -> **0**; events unchanged (climb 17/20 and 27/30, hit a car 20/20 and 23/30) | new synthetic and semi-synthetic cases (real dev skeletons and car tracks) | none (rules only) |
| Recall suite with the accuracy models | fall rule on real falls 7 -> 13 of 50, 27 -> 31 of 76, 0/131 false; semi climb 25/30 | CAUCAFall (dev), GMDCSA-24 (seen test) | - |

Story for the interview: "bigger" was tested, not assumed. It won where the data matched the job (video fight/fall,
bigger detector input for small CCTV people) and lost where it did not (ReID on other cameras, a face model on blurry
faces); the rules for shipping were written before each result.

Two results I am asked about most, and the honest answers:
- **"Your fine-tuned detector was +0.12 better on people and you threw it away?"** It missed a limit I had written
  down before training by 0.0011. I reported both numbers and the owner decided not to bend a pre-registered threshold
  for a 0.001 difference. The night models went the same way (the mixed one missed by 0.0046). If limits move when
  the miss is small, none of my other numbers mean anything.
- **"What is your false alarm rate?"** On a clean test (4.75 hours of footage registered in git before I downloaded
  it, code frozen in a named commit, run once): zero phone alerts and zero review items. That is "below about 0.8 an
  hour" at 95 %, not "zero", and the footage contained no incident, so it says nothing about recall. On clips I had
  used before: one false phone alert in 7.67 hours. And for three alert types (climbing, crouching at a lock,
  vandalism) I have NO real-video recall evidence at all. (2026-12 addition: climbing now has 14/30 on sport
  footage with the video model.) On other cameras (2026-12-19): 0 an hour on a street seen from above, 0.83 on shop
  and office CCTV, after moving falls to the review list; before that 38.5 and 6.7.
- **"So you hid the false alarms in a list?"** Yes, deliberately, and I report both sides: the phone gets 0-0.83
  clearly false alerts an hour, the review list still gets the false falls, and 3 real knock-downs moved from the
  phone to that list. I tried to fix the model first; the retrain learned the cameras and missed every real fall,
  and a pre-registered rule kept it out. A camera at eye level, the case the model was trained for, still alerts.

## 3. Methodology: why the numbers can be trusted

- **Pre-registered splits.** The MEVA split was fixed by day and camera (training/make_meva_splits.py) before any
  rule changed; the fresh days were chosen from S3 file names only and committed (acf39bc) before any download.
- **Frozen rules.** Rules were tuned on dev (2018-03-07) only, committed, and only then run on test. The fresh run
  used the system frozen at 370e805.
- **Reported, not tuned.** When a held-out split showed a bug (a false "bike gone" on G638), the number was reported
  as it was; the fix was made and checked on dev, and the old split was declared spent. The fresh days measure it.
- **Three kinds of recall evidence, never mixed**: synthetic (logic and timing), semi-synthetic (real skeleton
  noise), real public video (detector + pose). Real video was never used to design a rule; an ablation on it is
  reported but did not change the rule.
- **Mutation checks.** Key tests were checked to fail when the fix is removed.
- **Real runs only**: every number in metrics.md has machine, command and date; "GPU shared" when it was.
- **The blind spot (found 2026-12-21).** Making a demo video, the first time the system was driven through the
  dashboard the way a user would, exposed four bugs that the 368 tests then in the suite and every evaluation run had
  missed: (1) saving zones from the dashboard dropped the camera's `view: eye_level` flag, which silently sends that
  camera's falls to the review list instead of the phone; (2) lines drawn in the dashboard never counted (no way to
  set `count:`); (3) the digest called every review item a possible fight; (4) the Review tab mentioned only fights.
  All four were on the UI path; the tests and evaluations all drove the system through config files.
  **Lesson: an evaluation harness that never exercises the path a user actually takes will not find user-path bugs.**
  Fixed in 49c5dfe and 41db314; regression test `test_zone_drawing_keeps_the_camera_view_and_sets_count` (fails
  with the fix removed, re-checked 2026-12-21). Concepts: `docs/concepts/demos_2026_12.md`.

## 4. Experiments that failed (and were kept out)

- **Night detector, try 1** (ExDark only): night +0.062 mAP but day -0.304. Rejected by the rule written before
  training (day may drop at most 0.01).
- **Night detector, try 2** (ExDark + COCO mix): night +0.120, day -0.048. Rejected by the same rule.
- **Night detector, try 4** (2026-11-15: yolo26x at 960, ExDark + 13,000 NightOwls frames; night-only, mixed and
  brightness-routed): night +0.110 / +0.050 / +0.103, day -0.214 / -0.0146 / -0.033. Rejected by the same kind of
  rule; on a night test never seen before the gain held (0.418 -> 0.532), which makes the rejection cost something.
- **Day detector fine-tune** (COCO + CrowdHuman + MOT20): crowded people +0.124, COCO -0.0061 against -0.005. Not
  shipped; training was also capped at 4 epochs as a compute decision, so "it cannot help" is not what this shows.
- **Camera-motion veto, first version** (phase correlation alone): would have vetoed 4 of 79 real falls (a person
  close to the camera in a plain room moves the whole "picture"). Caught by re-checking real clips before switching
  it on; a grid check was added.
- **Batched detection across cameras**: 8.05 vs 8.54 fps per camera and +240 MB VRAM. Off.
- **Batched pose crops**: slower than whole-frame pose once more than ~2 people need a skeleton. Off by default.
- **First crouch rule** (hips near knees): 10 of 10 alerts on MEVA were people sitting. Replaced.
- **"Pose only for people in a zone"**: changed which pair the fight model saw, created a new false review. Reverted.
- **Fall rule as first written**: could never fire (true ~1 s, waited 2 s). Found only by the recall suite.
- **Fall rule v2** (lower head-drop limit): better on dev, rejected because it fired on synthetic slow lie-downs. It
  would have scored best on the test set; I did not switch after seeing that.

## 5. Open weaknesses (say these before they are asked)

- **The video fall model misfires on cameras that look down** (5.8 false falls an hour on UCF normal, 38.5 on
  Street Scene). Since 2026-12-19 that reaches the review list, not the phone; the model is unchanged.
- **Night is verified on public data only** (LLVIP, BDD100K), off by default, never on a home or infrared camera.

- **No real footage of a climb, a crouch at a lock or a bike theft.** Recall for those is synthetic or
  semi-synthetic; real numbers need staged clips (docs/recording_guide.md) or NTU RGB+D (agreement needed).
- **Falls along the camera's view axis are missed** by the box rule (the fallen body still looks tall). A skeleton GRU
  fixed most of them on dev (7 -> 32 of 50) but added 1 fall on the held-out set (27 -> 28 of 76).
- **Crouch needs 5 s low**: CAUCAFall kneeling is seen (state 7/10) but never lasts 5 s.
- **Fight detection is weak** (GRU F1 ~0.69 on 300 public clips): review list only, never a phone alert.
  On the fresh days it produced 2 review items in 5 h, both false (two people walking side by side).
- **Tamper rules on pan-tilt cameras**: a camera that moves on purpose raises "camera moved" (3 of 5 instant alerts
  on the first held-out split).
- **Hard kill**: 2 of 449 events lost in the in-memory queue; restart 12-16 s.
- **Power cut**: simulated only (no root on the lab PC). My first simulator under-counted losses (split strace lines); corrected numbers in metrics.md.
- **One shared lab PC**: no home footage, no face of anyone but public datasets. Thresholds for faces at a real door
  are untested.
- **My own process failures**: a misleading commit (9e4d875 claims a budget it does not contain), and on
  2026-11-08 a test script that truncated and deleted real model weights through a link (restored and verified
  bit-identical), and power-cut numbers from a buggy simulator (20e040b, corrected in 5ef49c3). All three are in the
  "Reading the git log" table at the top of docs/progress.md.

## 6. Questions to expect

1. *Why not train an end-to-end action model?* Too few real labelled clips of the events that matter at a home;
   explainable rules on pose can be checked, tuned on dev and argued about. The fight GRU shows the limit.
2. *How do you know the alert rate will hold at my house?* I don't; MEVA is a campus. The held-out numbers show
   the method generalises across days and cameras it never saw, not across every home.
3. *Why report a worse number?* Because tuning after seeing a test number turns it into a dev number.
4. *What did your tests miss?* Four dashboard bugs, found only when I recorded a demo through the dashboard: a zone
   save dropped the camera's `view: eye_level` flag (its falls quietly stopped reaching the phone), drawn lines never
   counted, and two labels said "fight" for everything in the review list. Every test and evaluation fed config files
   straight in, so the page a user actually clicks was never exercised. Now there is a regression test on the save,
   and the lesson is: test the path the user takes, not only the path the harness takes.
