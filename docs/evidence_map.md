# Evidence map (last full update 2026-11-17, real-video evidence added the same day; false-alarm headline and night rewritten 2026-12-20)

## What ships, and what was decided not to ship (as of 2026-11-16)

| Part | Ships | Decided against, and why |
|---|---|---|
| Detector, light profiles | yolo26m@640 (public weights) | - |
| Detector, accuracy profile, **day** | **from 2026-12-14: the 30-epoch fine-tune** (`accuracy_day.pt`; val COCO 4-class 0.5519 -> 0.5670, person 0.4652 -> 0.6371; test once: MOT17 0.410 -> 0.481). Before: the **stock yolo26x@960** | the fine-tune (COCO + CrowdHuman + MOT20): crowded people +0.124 on val, but COCO -0.0061 against a pre-registered limit of -0.005. Missed by 0.0011. **Owner's decision 2026-11-15: not shipped, the threshold is not bent; no second attempt for now.** Test, seen once after the decision: COCO -0.003, CrowdHuman +0.096, MOT17 +0.063 |
| Detector, **night** | **from 2026-12-14: LLVIP night model, clock-routed per camera, off by default. Verified on public data, both halves (2026-12-19):** the model (LLVIP test person 0.4948 -> 0.5602, pre-registered rule passed) and the router (97.88 % on BDD100K val against a pre-registered 97 %; day 99.30 %, night 95.98 %; 139 of 195 misses twilight frames labelled night). Off by default because it needs each camera's location or schedule, and a camera wrongly routed loses day accuracy (0.481 -> 0.429 on MOT17). Before: the same day model | night-only: night +0.110, day -0.214 · routed by brightness: +0.103, -0.033 · mixed: +0.050, -0.0146 (limit -0.01, missed by 0.0046). Rule applied as written; fourth night attempt stopped by the day guard. Clean NightOwls test, seen once: day model 0.418, night-only 0.532, mixed 0.517 |
| Pose | s-pose (light), x-pose (accuracy) | - |
| Fall, accuracy profile | VideoMAE fall model when its weights exist, else the rule (+ GRU). **Since 2026-12-19 a review item unless the camera is marked `view: eye_level`** (owner's decision) | - (it won on dev by the pre-registered rule; its cost, 9/81 daily activities flagged, is listed below). A retrain with overhead "nobody fell" clips (2026-12-09) missed every real fall (0/76): not shipped, which is why the false falls were moved off the phone by policy instead |
| Fight | review list only, never the phone; GRU (light) or VideoMAE (accuracy) | sending fights to the phone: precision on real CCTV unproven |
| Climbing, bike taken, vandalism | **experimental since 2026-12-09: review list only** (`experimental: true` in rules.yaml) | instant alerts: 0/100 real climbs, 0/18 real burglaries / thefts, 0/5 real vandalism videos |
| Body ReID | public MSMT17 OSNet-AIN | Market-1501 fine-tune: strangers given a family name 0.6 -> 4.4 % on MEVID. A RandPerson variant trained to val mAP 0.841 (Market val; the Market-only fine-tune had 0.946) and was not tested on MEVID: not shipped |
| Face | buffalo_l | antelopev2: worse on small and blurred faces |
| Camera-motion veto | on by default; holds back fall, fight, climb, crouch, **run and fast-limb (vandalism)** while the camera moves and 3 s after (**owner confirmed the scope 2026-11-15**) | - . Its ONLY measured effect: the video fall model on the pan-tilt camera, 14 -> 0 false firings. For the skeleton rules and the fight models nothing is measured: a precaution with an argument, not a measured gain |
| Rule fixes of 2026-11-15 | climbing also needs the hips to rise; people inside a car / truck / bus box are left out of skeleton rules | validated on new synthetic and semi-synthetic cases only, NOT re-run on the test clip that showed the error |

**The headline false-alarm number: the clean final test** (2026-11-16, whole accuracy pipeline with the step-C fixes,
code frozen at `4861033`, run ONCE on 57 MEVA clips / 4.75 h never seen before): **0 instant alerts, 0 review items**;
33 digest items, all checked by eye (25 true, 7 borderline, 1 false). It says nothing about recall: no known incident
is in those clips, and the pan-tilt camera did not move that day. That split is now used.
For comparison, on already-seen clips: accuracy pipeline 1 false instant alert in 7.67 h before the step-C fixes, 0 after them (re-run 2026-11-17, same clips; the 10 real alerts unchanged);
light profile 0.60 instant/h with 0 false on the fresh days (unseen at the time, 2026-11-08).

**Real video, 2026-11-17 (pre-registered, run once, every alert checked by eye):**
- **Climbing: real-video recall is now measured, and it is ZERO**: 0/70 (dev) and 0/30 (test) real climbs in
  HMDB-51; a skeleton model trained on dev finds 18/30 on test but would alarm in 23 of 34 normal MEVA clips, so it
  is not shipped.
- **Vandalism, stealing, burglary (UCF-Crime): 0 by the rules meant for them** (vandalism 0/5, stealing 0/5,
  burglary 0/13); the fight model fires during about half of them under the wrong name.
- **Fight: 5/5 real fights and 3/5 robberies with a struggle reach the review list** (UCF-Crime).
- **False alarms on real, varied CCTV: superseded twice.** As written on 2026-11-17: "high: on UCF-Crime's 6 h of
  normal shop / office / mall / street video, 7.3 clearly false phone alerts an hour (6.3 of them falls from the video
  fall model) and 19 false review items an hour. The MEVA numbers (0-0.13/h) hold for MEVA-like cameras only."
  2026-12-14 (December models): 6.7 clearly false phone alerts an hour, 2.2 false fight review items an hour.
  **Since 2026-12-19, clearly false phone alerts an hour: Street Scene 38.5 -> 0, UCF-Crime normal 6.7 -> 0.83, MEVA
  (7.67 h) 0 -> 0.** That came from a severity-policy change (falls are review items unless a camera is marked
  eye-level), made after the retrain meant to fix the fall model failed (real falls 74/76 -> 0/76). The cost: 3 real
  knock-downs in UCF fight videos became review items, and false falls still fill the review list on cameras that
  look down (35 in 6 h on UCF normal, 40 in 1.04 h on Street Scene).
- **Crouching at a lock: still no real video** in any public set.



For each alert rule: what evidence exists, the numbers with the data and split they come from, and what is still
unproven. Details, commands and dates for every number: `docs/metrics.md`. Kinds of evidence:
**syn** = synthetic stick figures (logic and timing only) · **semi** = real MEVA dev skeletons edited into the event ·
**real** = real video through the full pipeline · **none**. "Fresh" = MEVA 2018-03-09/11/12/13, 5.0 h, 15 cameras,
pre-registered and run once with the frozen system (0.60 instant alerts/h overall, 0 false).

| Rule (route) | Recall evidence | False-alarm evidence | Still unproven |
|---|---|---|---|
| **fall** (review since 2026-12-19; instant only on cameras marked `view: eye_level`; was instant) | syn: sideways 20/20, toward camera 0/20 · semi: 30/30 · real **dev** CAUCAFall 32/50 (rule + GRU, GRU by 5-fold CV) · real **test** GMDCSA-24 **28/76** (frozen rule alone 27/76) | real: 0/50 dev + **0/81 test** daily-activity clips · fresh: 0 in 5 h (rule; GRU not yet on fresh) · MEVA test caches: 0 GRU alarms in 2.67 h | falls along the camera axis; outdoor falls; night; the GRU fires on 17/40 synthetic slow lie-downs (two draws); bed/sofa exclusion: drawn zones work (unit test), auto-detected beds hid 11/28 real test falls so `furniture: auto` is off |
| **crouching_at_door** (review: experimental since 2026-12-21; was instant) | syn: 19/20 (6-15 s squats) · semi: one real dev squat re-timed, 10/10 · real: CAUCAFall kneeling seen 7/10 but never 5 s long, alert 0/10 | first held-out split: 12 -> 0 alerts after the fix · fresh: 0 · syn look-alikes (tie shoe, bend, sit) 0 · MEVA dev sitting read as crouch 91 -> 0 frames (seat map) | **no real crouch at a lock exists in any public set**: needs staged clips |
| **climbing** (review: experimental since 2026-12-09; was instant) | syn: 15/20 · semi: 27/30 · **rule, real: 0/70 (dev) and 0/30 (test) HMDB-51 climbing videos** (same with the veto off) · **accuracy profile's VideoMAE-large (2026-12-14), whole pipeline: 14/30 test** (3/3 fixed-camera clips, 11/27 moving-camera) | fresh: 0 · syn look-alikes 0 · HMDB-51 look-alikes 1/350 (dev), 0/150 (test) · large model: 0 climbing alerts in UCF normal (6 h) + Street Scene (1 h) · **67 people standing near a fence (web photos, frozen 3 s clips, 2026-12-19): 0/67** | the rule does not detect real climbing. **Evidence caveat (video model):** 14/30 is HMDB-51 sport-climbing footage (walls, bouldering, poles, rock), not wall or fence intrusion; all 16 misses are moving-camera clips the pipeline ignores by design; 3/3 fixed-camera climbs were found. No intrusion-climbing footage has been tested. Review-only |
| **bike_moved** (review: experimental since 2026-12-09; was instant) | syn 40/40 · semi 12/12 · real: **4 real ride-offs detected and checked by eye on MEVA test footage** (accuracy models; light: 1), **no recall figure: the ride-offs in that footage were never counted** · **UCF-Crime stealing 0/5** (incl. a motorbike lifted over a gate) | fresh 0 · UCF-Crime normal 4 ambiguous (people moving two-wheelers) | theft when the bike is hidden or carried behind something |
| **fight** (review list only) | real: GRU F1 0.69 (5-fold CV, Surveillance Camera Fight) · accuracy profile on **UCF-Crime: 5/5 real fights, 3/5 robberies** (2026-12-14 with VideoMAE-large: 5/5, 2/5) | first held-out split 14.2/h · fresh 0.4/h (2/2 false) · accuracy profile on UCF-Crime normal shop / mall CCTV: **19.3 false items/h, 2.2/h with VideoMAE-large (2026-12-14)** | recall rests on 5-8 real CCTV fights; never sent to the phone |
| **camera_moved** (instant) | real: 6 alerts (3 on fresh, 3 on the first held-out split), **all real pan-tilt moves checked by eye; no recall figure: the camera's moves in that footage were never counted** (the pan-tilt camera moves far more often; one alert per clip) | fresh: 0 false | a fixed camera nudged slightly; thresholds on home cameras |
| **camera_covered**, **camera_offline** (instant) | unit tests only | fresh: 0 | real covering / power loss of a camera |
| **vandalism** (review: experimental since 2026-12-09; was instant) | syn 20/20 · semi 23/30 · **real: 0/5 UCF-Crime vandalism videos** (smashing shop goods and windows is not "fast hands on a vehicle") | fresh 0 · syn and semi in-car look-alikes 0 · UCF-Crime normal 0 vandalism alerts in 6 h | everything except hitting a vehicle |
| **running_at_night** (digest) | unit tests only | not active on daytime MEVA | everything at night |
| **person_in_driveway_day** / **loitering_at_porch** (digest) | zone logic unit-tested; the events are by definition what happens · loitering recall on real video: not measurable (Street Scene's ground truth has no anomaly types) | fresh 11.8/h and 0.2/h · final test 5.9/h and 1.1/h (25/33 true, 7 borderline, 1 false) · **Street Scene 0 loitering in 1.04 h** | the right zone size per home |
| **driveway / gate at night** (instant) | zone and line logic unit-tested | **none at night**: MEVA is daytime; the November night fine-tunes were rejected, and the LLVIP night model that ships (2026-12-14, verified with its router 2026-12-19) was never run with these rules on night CCTV video | night false alarms (headlights, IR, cats) |
| **line counting** (daily totals) | real: MOT17, daily total -8 % (35 vs 38), 71 % of crossings found, 77 % of counted correct | same run | real gates at home |

## Accuracy profile (`accuracy` / `accuracy_cuda`, good NVIDIA GPU; 2026-11-11)

Same rules, different models: the stock yolo26x@960 (its fine-tune missed the ship rule, docs/decisions.md 2026-11-15),
yolo26x-pose, and whole-frame VideoMAE models for fight and fall that replace the GRU / rule-or-GRU when their
(never distributed) weights exist. Measured on the lab PC (RTX 2000 Ada 16 GB).

| Rule | Recall evidence | False-alarm evidence | Still unproven |
|---|---|---|---|
| **fall** (**review list by default since 2026-12-19; phone alert only on cameras marked `view: eye_level`**) | real **dev** CAUCAFall **48/50** (5-fold CV by actor) · real **test** (already seen) GMDCSA-24 **74/76** (light profiles 28/76) | **9/81** GMDCSA-24 and 4/50 CAUCAFall daily-activity clips flagged (light profiles 0) · MEVA dev 0/h (optimistic: same-day negatives in training) · MEVA test 0 in 2.67 h · fresh: 2 model firings in 5 h, both while the pan-tilt camera moved; **camera-motion veto (2026-11-15): on the pan-tilt camera's 7 clips, live code path, fall firings 14 -> 0**; the veto is never active on the 260 real fall / daily clips or on any fixed camera (9.9 h) · **cameras looking down: UCF-Crime normal 38 false in 6 h (6.3/h), Street Scene 33 false in 1.04 h (31.7/h)** · **as review (2026-12-19), clearly false phone alerts: Street Scene 38.5 -> 0 / h, UCF-Crime normal 6.7 -> 0.83 / h, MEVA 7.67 h 0 -> 0; the cost: 3 real knock-downs in UCF fight videos became review items** | cameras looking down (counters, overhead, from upper floors); a real fall DURING a camera move (held back by design); lying down on a bed or sofa vs a fall (the 9/81); outdoor falls; night; which person fell (whole-frame model: the lowest box is named) |
| **fight** (review list only) | real: CV F1 **0.844** (precision 0.79, recall 0.90) on Surveillance Camera Fight, same folds as the GRU (0.687) | MEVA test (already seen): **0.75 review items/h** (light profiles 14.2/h), both on a pan-tilt camera · fresh: 0.4/h, 2/2 false by eye (people in a narrow stairwell), the same rate as the GRU there · the 2 firings on the pan-tilt camera come ~7 s after it stopped, so the camera-motion veto does not remove them | recall on real CCTV fights (RWF-2000 / UBI-Fights need an agreement) |
| pose-driven rules (crouch, climb, vandalism) and the fall RULE (the fallback) | recall suite with x@960 + x-pose (2026-11-15): fall rule on real falls 13/50 dev and 31/76 seen test (light 7/50, 27/76); semi climb 25/30, vandalism event 25/30; kneel alert 1/10 | fall rule 0/131 daily-activity clips; every look-alike 0; MEVA with the OLD rules: 1 false climbing in 2.83 h of dev (raised arms), 1 false vandalism in 2.67 h of test (a driver), 0 in 5 h of fresh; after the fixes: dev replay 1 -> 0, the test clip deliberately not re-run | no real crouch / climb / vandalism video; whether the two fixes hold on unseen footage (the clean final set) |
| **bike_moved** (instant in this 2026-11 table; review since 2026-12-09) | real: **4 ride-offs found** on MEVA test (2.67 h, all four checked by eye; light profile: 1, a different one); no recall figure (never counted) | 0 false bike alerts on dev + test + fresh (10.5 h) | how many ride-offs there are in total (nobody counted them); real theft; night |
| detector, tracking, counting | detector = **stock yolo26x@960**, day and night (see "What ships"). With it: MOT17 static HOTA 37.4 -> 42.5; line crossings found 31/40 -> 33/40; event replay recall 79 -> 87 % on the tuned sequences but 86 -> 82 % on the held-out one (differences of 1-3 events) | event replay precision 75 -> 79 % tuned, 61 -> 60 % held out | whether a better detector changes alerts at all: events are limited by identity switches, not detections; night CCTV video |
| **whole pipeline, CLEAN FINAL TEST** (once, unseen, frozen code) | none measurable: no known incident in the 4.75 h | **0 instant, 0 review items in 4.75 h**; digest 6.95/h, 1 of 33 false by eye | recall on unseen footage; night; a moving camera |
| **whole pipeline, end to end** | 10 real instant alerts found in 7.67 h (6 camera moves, 4 bike ride-offs) | **1 false instant alert in 7.67 h (0.13/h)**, 1 false review item; 0 fall alerts with the video fall model on (one run, already-seen clips, before the two rule fixes) · re-run twice 2026-12-19 with the December models and rule fixes: **10 instant, all real, 0 false, 0 review** (the driver and stairwell false alarms gone; already-seen clips, so a consistency check) | the same on footage nobody has seen: the clean final set; night; continuous running |

How to read it in an interview: the system is quiet, and that is measured: 0.60 instant alerts an hour with 0 false
on days unseen at the time (light profile), and 1 false in 7.67 h in one end-to-end run of the accuracy profile on
clips already used. Whether it is also **sensitive** is proven on real video for falls (28/76 with the rule, 74/76
with the video model that also flags 9/81 daily activities) and for bikes being taken (4 ride-offs found). Crouch,
climb and vandalism are proven not inert (`homeguard selftest --recall`) and quiet on look-alikes, but NOT proven on
real footage; the fixes for that are staged clips (docs/recording_guide.md) and NTU RGB+D (agreement needed,
docs/data_requests.md). Night is verified on public data (night model LLVIP 0.495 -> 0.560; clock router 97.88 % on
BDD100K against a pre-registered 97 %), not at a home, and off until each camera is set up. On cameras unlike MEVA
the phone is quiet too since falls became review items (2026-12-19: Street Scene 0, UCF normal 0.83 clearly false
alerts an hour, MEVA 0), by a policy change after a failed retrain, not a better model; the cost is 3 real
knock-downs moved to the review list.

## Still web photos: what they add and what they cannot show (2026-12-19)

**Domain, said plainly: these are web photos, not home CCTV.** Four CC BY 4.0 Roboflow Universe sets
(climbing-detection, Climbing Fence, 攀登识别, Trespasser Detection; licences and authors in `docs/licenses.md`;
PIDS_intrusion was not found), mostly watermarked stock photos taken at eye level in daylight. **A still photograph
cannot measure recall for the climb rule or the video climb model**: both need movement over time (the rule needs
the hips and feet to rise over a second). What the photos can test is a single-frame posture cue, and they give
look-alike negatives. Rule and splits pre-registered before training: `configs/eval/still_image_climb.yaml`.

| What | Evidence | Result |
|---|---|---|
| Climbing posture classifier (crop, yolo26s-cls) as a supplementary cue to the rule's hands-up check | held out whole dataset (Climbing Fence, 354 climbers): recall **0.444 vs hands-up 0.085** (difference 0.36, 95 % CI 0.27-0.45) · 2 CCTV-angle videos: 11/25 vs 0/25 · look-alikes (standing near a fence): **19/67 flagged vs 0/67** · **real CCTV, no climbs (14.7 h: MEVA, Street Scene, UCF normal): 7.41 firing episodes/h alone, hands-up OR classifier 10.53/h vs 3.67/h for hands-up (limit 4.59/h)** · 60 of the 109 CCTV firings checked by eye: 0 climbs | **NOT shipped**: passes the recall rule, fails the CCTV rule. CCTV decided, as pre-registered |
| Recall suite look-alikes: 67 people standing or walking at a fence (Climbing Fence, held out, labelled by eye before scoring), frozen into 3 s clips and run through the whole pipeline | `scripts/recall_suite.py stills` | climbing alerts **0/67**, fall alerts 0/67 |

What these numbers do NOT say: whether the shipped rule or video model catches someone climbing a wall at a home.
No real intrusion-climbing video was tested, none of the photos is at night, and none comes from a home camera over a door
or gate (the 2 CCTV-angle videos show a road railing and a low wall). The 0/67 look-alike result is on photos frozen into clips, so it shows the rule does not fire on a person
standing still at a fence, not that it holds up when that person moves.

### Kaggle thief photos: crouching at a lock and breaking a door (2026-12-19)

Domain: still frames from about a dozen YouTube doorbell / home CCTV clips plus 111 staged phone photos (Kaggle "thief
detection dataset", CC BY-SA 4.0). Pre-registered: `configs/eval/still_image_thief.yaml`; 5 whole scenes held out.

| What | Evidence | Result |
|---|---|---|
| lock / break-in posture classifier (crop, yolo26s-cls) as a supplementary cue (lock: to the crouch rule's leg test; break-in: to fast limbs near a door) | held-out scenes: **lock 0/86, break-in 0/121** (leg test 0/86) · real CCTV with no incidents (14.7 h): **lock 27.2 firing episodes/h (leg test 8.0/h), break-in 27.2/h** · 60 + 60 firings checked by eye: 0 real | **NOT shipped**: fails both the recall and the CCTV rule for both cues. Crouching at a lock still has no real-video evidence |

### Trespasser Detection: why only its empty fences were used

Trespasser Detection v7 has 653 images from 248 source photos. Only its person-free fence / wall photos are used (82,
as recall-suite look-alikes, 0/82). The rest was rejected: the 211 photos with a person (223 boxes) are watermarked
stock photos (iStock and similar) of people posed at fences, not intrusion footage; the person-free part is empty
fences, walls and foliage, and all 442 of those files are Roboflow `aug_` copies (rotated, flipped, recoloured) of
124 source photos, so only one upright copy per photo was kept and sideways or upside-down copies were left out.

**Shared limitation of every still-image source above (Roboflow climbing sets, Kaggle thief photos, Trespasser):
single web photographs and isolated video frames cannot measure recall for any temporal rule (climb, crouch, fall,
fight, vandalism all need movement over time), and nothing in them is home CCTV at night.**

