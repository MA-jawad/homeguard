# Evidence map (2026-11-08, accuracy profile added 2026-11-11, fresh-day video results 2026-11-14, detector decision and camera-motion veto 2026-11-15)

For each alert rule: what evidence exists, the numbers with the data and split they come from, and what is still
unproven. Details, commands and dates for every number: `docs/metrics.md`. Kinds of evidence:
**syn** = synthetic stick figures (logic and timing only) · **semi** = real MEVA dev skeletons edited into the event ·
**real** = real video through the full pipeline · **none**. "Fresh" = MEVA 2018-03-09/11/12/13, 5.0 h, 15 cameras,
pre-registered and run once with the frozen system (0.60 instant alerts/h overall, 0 false).

| Rule (route) | Recall evidence | False-alarm evidence | Still unproven |
|---|---|---|---|
| **fall** (instant) | syn: sideways 20/20, toward camera 0/20 · semi: 30/30 · real **dev** CAUCAFall 32/50 (rule + GRU, GRU by 5-fold CV) · real **test** GMDCSA-24 **28/76** (frozen rule alone 27/76) | real: 0/50 dev + **0/81 test** daily-activity clips · fresh: 0 in 5 h (rule; GRU not yet on fresh) · MEVA test caches: 0 GRU alarms in 2.67 h | falls along the camera axis; outdoor falls; night; the GRU fires on 17/40 synthetic slow lie-downs (two draws); bed/sofa exclusion: drawn zones work (unit test), auto-detected beds hid 11/28 real test falls so `furniture: auto` is off |
| **crouching_at_door** (instant) | syn: 19/20 (6-15 s squats) · semi: one real dev squat re-timed, 10/10 · real: CAUCAFall kneeling seen 7/10 but never 5 s long, alert 0/10 | first held-out split: 12 -> 0 alerts after the fix · fresh: 0 · syn look-alikes (tie shoe, bend, sit) 0 · MEVA dev sitting read as crouch 91 -> 0 frames (seat map) | **no real crouch at a lock exists in any public set**: needs staged clips |
| **climbing** (instant) | syn: 15/20 (slow climbs near 0.3 body heights/s missed) · semi: 27/30 · real: **none** | fresh: 0 · syn look-alikes (stairs, reach up, jump) 0 | everything real: no public climbing video found |
| **bike_moved** (instant) | syn: 40/40 · semi: 12/12 (one real parked bike) · real: 1/1 ride-off on the first held-out split (G638) | first held-out split: 1 false (bike hidden 5 s), fixed on dev -> syn 10/10 -> 0/20, semi 6/6 -> 0/6 · fresh: 0 | real theft with a lost detection; motorbikes; night |
| **fight** (review list only) | real: GRU F1 0.69 (5-fold CV, Surveillance Camera Fight, 300 clips); 0 public fight clips lost by the 2.0 body-height pair limit | first held-out split 14.2 review items/h · fresh: 0.4/h, hand-checked **2/2 false** | precision on real CCTV (RWF-2000 needs an agreement); never sent to the phone for this reason |
| **camera_moved** (instant) | real: 3/3 on fresh and 3/3 on the first held-out split were real pan-tilt moves (by eye) | fresh: 0 false | a fixed camera nudged slightly; thresholds on home cameras |
| **camera_covered**, **camera_offline** (instant) | unit tests only | fresh: 0 | real covering / power loss of a camera |
| **vandalism** (instant) | unit tests only (fast wrists ON a vehicle or zone) | fresh: 0 · first held-out split: 0 | **no real evidence**: UCF-Crime not downloaded |
| **running_at_night** (digest) | unit tests only | not active on daytime MEVA | everything at night |
| **person_in_driveway_day** / **loitering_at_porch** (digest) | zone logic unit-tested; the events are by definition what happens | fresh: 11.8/h and 0.2/h in the digest (busy campus views; a home drive is quieter) | the right zone size per home |
| **driveway / gate at night** (instant) | zone and line logic unit-tested | **none at night**: MEVA is daytime; the night detector fine-tunes were rejected | night false alarms (headlights, IR, cats) |
| **line counting** (daily totals) | real: MOT17, daily total -8 % (35 vs 38), 71 % of crossings found, 77 % of counted correct | same run | real gates at home |

## Accuracy profile (`accuracy` / `accuracy_cuda`, good NVIDIA GPU; 2026-11-11)

Same rules, different models: the stock yolo26x@960 (its fine-tune missed the ship rule, docs/decisions.md 2026-11-15),
yolo26x-pose, and whole-frame VideoMAE models for fight and fall that replace the GRU / rule-or-GRU when their
(never distributed) weights exist. Measured on the lab PC (RTX 2000 Ada 16 GB).

| Rule | Recall evidence | False-alarm evidence | Still unproven |
|---|---|---|---|
| **fall** (instant) | real **dev** CAUCAFall **48/50** (5-fold CV by actor) · real **test** (already seen) GMDCSA-24 **74/76** (light profiles 28/76) | **9/81** GMDCSA-24 and 4/50 CAUCAFall daily-activity clips flagged (light profiles 0) · MEVA dev 0/h (optimistic: same-day negatives in training) · MEVA test 0 in 2.67 h · fresh: 2 model firings in 5 h, both while the pan-tilt camera moved; **camera-motion veto (2026-11-15): on the pan-tilt camera's 7 clips, live code path, fall firings 14 -> 0**; the veto is never active on the 260 real fall / daily clips or on any fixed camera (9.9 h) | a real fall DURING a camera move (held back by design); lying down on a bed or sofa vs a fall (the 9/81); outdoor falls; night; which person fell (whole-frame model: the lowest box is named) |
| **fight** (review list only) | real: CV F1 **0.844** (precision 0.79, recall 0.90) on Surveillance Camera Fight, same folds as the GRU (0.687) | MEVA test (already seen): **0.75 review items/h** (light profiles 14.2/h), both on a pan-tilt camera · fresh: 0.4/h, 2/2 false by eye (people in a narrow stairwell), the same rate as the GRU there · the 2 firings on the pan-tilt camera come ~7 s after it stopped, so the camera-motion veto does not remove them | recall on real CCTV fights (RWF-2000 / UBI-Fights need an agreement) |
| pose-driven rules (crouch, climb, vandalism) | x-pose +0.087 OKS; dev falls 7 -> 8/50, kneel 0 -> 1/10 (rule only) | with x@960 + x-pose (2026-11-15, already-seen splits): MEVA dev 1 false climbing in 2.83 h (raised arms), test 1 false vandalism in 2.67 h (a driver seen through a windscreen), fresh 0 in 5 h | same as the light profiles: no real crouch / climb / vandalism video |
| **bike_moved** (instant) | real: **4 ride-offs found** on MEVA test (2.67 h, all four checked by eye; light profile: 1, a different one) | 0 false bike alerts on dev + test + fresh (10.5 h) | how many ride-offs there are in total (nobody counted them); real theft; night |
| detector, tracking, counting, MEVA budget | detector = **stock yolo26x@960** (the fine-tune was not shipped: val COCO -0.0061 vs limit -0.005, although people +0.124; test once: COCO -0.003, CrowdHuman +0.096, MOT17 +0.063). With it: MOT17 static HOTA 37.4 -> 42.5; line crossings found 31/40 -> 33/40; event replay recall 79 -> 87 % on the tuned sequences but 86 -> 82 % on the held-out one (differences of 1-3 events) | event replay precision 75 -> 79 % tuned, 61 -> 60 % held out; MEVA budget with the accuracy models: running | whether a better detector changes alerts at all: events are limited by identity switches, not detections |

How to read it in an interview: the instant-alert budget on unseen days is measured (0.60/h, 0 false), so the system
is quiet. Whether it is also **sensitive** is proven on real video only for falls (~0.37 on the held-out set) and for one
bike ride-off; crouch, climb and vandalism are proven not inert (`homeguard selftest --recall`) but not proven on real
footage. The fix for that is staged clips (docs/recording_guide.md) or NTU RGB+D (agreement needed, docs/data_requests.md).
