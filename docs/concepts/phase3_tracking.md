# Phase 3: Multi-object tracking

Code: `src/homeguard/vision/track.py` (ByteTrack wrapper), `src/homeguard/vision/iou_tracker.py` (baseline), `configs/tracker.yaml`, `scripts/eval_tracking.py`, `scripts/run_track_live.py`, `training/download_mot17.py`, `tests/test_track.py`.
Numbers: `docs/metrics.md` (Tracking). Choices: `docs/decisions.md`.

## What it does

The detector looks at each frame on its own: "there are 3 people". The tracker connects frames: "person #7 has been at the gate for 40 s and is now walking to the door". Every later feature needs this. Loitering needs time per person, "bike moved" needs the same bike across frames, and face and ReID results (phases 4–5) are attached to a track ID, so a person is recognised once and not in every frame.

For each new frame, the tracker:
1. **Predicts** where every existing track should be now (Kalman filter).
2. **Matches** this frame's detections to those predictions by box overlap (IoU), using an optimal assignment.
3. **Updates** matched tracks with the new boxes.
4. **Starts** new tracks from confident unmatched detections. A new track gets an ID only after 2 matches in a row.
5. **Keeps** unmatched tracks for a while ("lost"), then deletes them.

## Key ideas in plain words

### Kalman filter
A small model of each box's position and speed (centre, size and their velocities). Every frame it **predicts** ("moving right at 8 px per frame, so next it should be here") and then **corrects** the prediction with the measured box. Prediction and measurement are mixed according to how much each one is trusted. This gives two things:
- matching uses where the person *will be*, not where they *were*, so fast movers still overlap their prediction;
- during a short occlusion, the track keeps coasting along its predicted path, and the person can be matched again when they reappear.

Our unit test shows it: a box that speeds up to 40 px per frame keeps one ID with ByteTrack, but gets a new ID every frame with the greedy IoU baseline.

### Hungarian matching
With N tracks and M detections, we need the best one-to-one pairing. The Hungarian algorithm (here `scipy.optimize.linear_sum_assignment`, a faster method that solves the same problem) finds the pairing with the **highest total IoU**. Greedy matching takes the single best pair first and can block a better overall solution. Pairs below a minimum IoU (0.2) are rejected even if the assignment picked them.

### Why ByteTrack keeps low-confidence boxes
Most trackers throw away detections below a threshold. But when a person walks behind a car or another person, the detector's score drops (for example from 0.8 to 0.3), even though the box is still right. ByteTrack's idea ("BYTE"):
- **Stage 1:** match **high-score** boxes (≥ 0.5) to all tracks.
- **Stage 2:** match **low-score** boxes (0.1–0.5) only to tracks still unmatched after stage 1. A low box near an existing track is probably that person, half hidden. A low box far from any track is probably background, so it **never starts a new track**.

Measured on static MOT17: turning stage 2 off lost 4.5 HOTA and 6.4 MOTA, mostly through 5547 extra missed boxes.

### ID switches
An ID switch happens when a ground-truth person's track ID changes, either because the track was lost and restarted, or because two people swapped IDs. For HomeGuard, a switch means a loitering timer restarts, or an "unknown person" alert fires again for someone already recognised.

### MOTA vs IDF1 vs HOTA
- **MOTA** = 1 − (misses + false positives + ID switches) / number of true boxes. It is dominated by detection: misses and false positives are counted in tens of thousands, ID switches in hundreds. A tracker that gets every box right but swaps IDs constantly still scores well.
- **IDF1** = how often each true person is covered by *the same* predicted ID, over the whole video. It rewards keeping identities, so it fits "who is this person over time".
- **HOTA** = the geometric mean of **DetA** (detection accuracy) and **AssA** (association accuracy), averaged over many IoU thresholds. It balances "found them" and "kept them". Reading DetA and AssA separately tells you whether to improve the detector or the tracker. In our table, imgsz 1280 mostly raised DetA (27.5 → 47.4), and ByteTrack over IoU raised both.

## Why these choices

- **ByteTrack:** best results in our tests, no extra neural network (no VRAM), 0.4 ms per frame on CPU, and it uses `supervision.Detections` like the rest of the code.
- **IoU baseline first:** to show with numbers what the motion model and the second stage add. Without a baseline, "ByteTrack is good" is just a claim.
- **Our detector, not MOT17's public detections:** we evaluate the real system. The scores aren't leaderboard-comparable, but they predict what happens at home.
- **Static and moving cameras reported apart:** home cameras don't move, so the static numbers matter most.
- **Detection cache:** YOLO runs once per model and size. After that, each tracker experiment takes seconds.

## Alternatives

| Option | What it adds | Why not now |
|---|---|---|
| SORT | Kalman + Hungarian | ByteTrack is SORT plus the low-score stage, which measured +4.5 HOTA. |
| DeepSORT / StrongSORT | appearance embedding per box | Extra network on every box, more VRAM. Appearance comes in phase 5 (OSNet) only where needed. |
| BoT-SORT | appearance + camera-motion compensation | Motion compensation isn't needed for fixed cameras. First candidate if ID swaps are a problem. |
| OC-SORT | handles non-linear motion and long occlusions | Worth trying if long occlusions at home break tracks. Same package, so easy to compare. |
| Greedy IoU | nothing (baseline) | 189 vs 106 ID switches (static), 622 vs 250 (moving). |

## Failure cases

- **Crossing people:** two similar boxes cross, the motion model can't tell them apart, and the IDs swap. Appearance (phase 5) fixes it.
- **Long occlusion:** hidden for longer than the lost buffer (30 frames, 1 s), the person comes back with a new ID. A longer buffer didn't help on MOT17, so re-check on home video. Phase 5 ReID can reconnect identities.
- **Missed detections:** the tracker can't follow what the detector never sees. Most of our MOTA loss is misses of small, distant people (48k FN at imgsz 640). imgsz 1280 cut that to 29.5k.
- **Low frame rate / skipped frames:** objects move further between updates and predictions are worse. Stride 2 was fine on static cameras but added ID switches on moving ones. The IoU baseline breaks badly at stride 2 (906 ID switches).
- **Ghost tracks:** a false detection that lasts 2+ frames (a poster, a reflection) gets an ID. Higher activation thresholds and zones reduce it.
- **Scene cuts / camera bumped:** after a sudden jump, every track is lost and re-created with new IDs. Tamper detection (phase 6) should catch this.
- **Frame-rate mismatch:** the buffer is counted in frames at 30 fps. Our wrapper sets `frame_rate = camera fps / stride` so 1 s stays 1 s.

## Interview Q&A

1. **Q: Why do you need a tracker if you already detect people in every frame?**
   A: Detection has no memory. Rules like loitering (time in a zone), "bike moved" and recognising someone once rather than in every frame need the same ID over time. The tracker gives each object an ID and keeps it while the object moves and is briefly hidden.

2. **Q: How does ByteTrack work?**
   A: Each track has a Kalman filter that predicts its next box. Detections are split by score. High-score boxes are matched to predictions by IoU with optimal (Hungarian-style) assignment. Then low-score boxes are matched only to tracks left over. Unmatched high boxes start new tracks, and unmatched tracks are kept for a buffer before being deleted.

3. **Q: Why does ByteTrack use low-confidence detections, and doesn't that add false positives?**
   A: Occluded people get low scores, but their boxes are still correct. Low boxes can only extend an existing track, never start one, so background clutter with low scores is ignored. On static MOT17 it gave +4.5 HOTA and +6.4 MOTA. False positives went up from 1076 to 2079, but misses went down by 5547.

4. **Q: What does the Kalman filter do here?**
   A: It estimates position and velocity for each box. It predicts the next box, then blends in the measured box, weighted by how noisy each one is. Matching against the prediction keeps fast movers on their ID, and it bridges short gaps. My unit test shows it: an accelerating walker keeps one ID with ByteTrack and gets a new ID every frame with plain IoU matching.

5. **Q: Hungarian vs greedy matching?**
   A: Greedy takes the best pair first and can block a better overall pairing. Hungarian finds the assignment with the highest total similarity. With 1–5 people at home the difference is small, but it's correct and costs microseconds.

6. **Q: Explain MOTA, IDF1 and HOTA. Which do you trust?**
   A: MOTA counts misses, false positives and ID switches against the number of true boxes, so it is mostly a detection score. IDF1 measures how long each person keeps the right ID. HOTA is the geometric mean of detection accuracy and association accuracy over many IoU thresholds. I look at HOTA overall, then DetA vs AssA to see whether to fix the detector or the tracker, and at IDF1/ID switches because identity continuity is what my alerts depend on.

7. **Q: What were your main results?**
   A: On static MOT17 cameras with yolo26m at 640, ByteTrack got HOTA 36.9 and IDF1 40.4 with 106 ID switches, against 31.0 / 30.5 / 189 for the IoU baseline. The biggest gain came from the detector, not the tracker: imgsz 1280 raised HOTA to 49.3, because small distant people were found, at 15.4 ms instead of 5.6 ms per frame.

8. **Q: Can you skip frames to support more cameras?**
   A: Yes, for fixed cameras. Processing every 2nd frame cost only 0.2 HOTA on static sequences, but 1.5 HOTA and more ID switches on moving ones. The tracker's frame rate is set to camera fps divided by the stride, so time-based settings stay correct.

9. **Q: Why are your MOT17 scores lower than the leaderboard?**
   A: Different setup: my own general COCO detector at 640 px rather than a detector trained on MOT17 at high resolution, the train split, and no tuning per sequence. The scores are for comparing settings inside my system, not for competing. Most of the gap is missed small people (DetA 27.5).

10. **Q: What will break tracking at home, and what's the plan?**
    A: People crossing (ID swaps), long occlusions behind cars (new IDs), IR night footage with weaker detections, and a camera being bumped. Plans: OSNet appearance features in phase 5 to reconnect identities, re-tuning the lost buffer on home footage, night fine-tuning of the detector in phase 8, and tamper detection in phase 6 to tell a bumped camera apart from new people.
