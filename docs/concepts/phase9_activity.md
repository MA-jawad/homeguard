# Phase 9: Suspicious activity and line counting

Code: `src/homeguard/vision/actions.py` (features, GRU, rules, ActionMonitor), `src/homeguard/events/counting.py`, `src/homeguard/events/rules.py` (`action`, `vandalism`, bike interaction), `src/homeguard/pipeline.py` (pose), `scripts/extract_pose_sequences.py`, `training/train_fight_gru.py`, `scripts/eval_counting_mot17.py`, `tests/test_actions.py`, `tests/test_counting.py`.
Numbers: `docs/metrics.md` (Suspicious activity). Data: `docs/data_requests.md`. Choices: `docs/decisions.md`.

## What it does

- **Line counting:** every crossing of a counting line, per class and direction, goes into daily totals in the database and a daily Telegram summary.
- **Body pose:** a small YOLO26-pose model gives 17 keypoints per person, matched to the person tracks.
- **Actions from the keypoints:**
  - **fight:** the closest pair of people over 1.6 s → a GRU (or an explainable rule);
  - **crouch:** hips near the knees, short and wide box; e.g. at the door lock;
  - **climb:** feet rising with hands above the head for 1 s;
  - **fall:** the box goes from tall to wide and stays wide;
  - **run:** feet moving faster than about 1.5 body heights per second;
  - **vandalism:** fast hand movement on a parked vehicle or a protected zone;
  - **bike/vehicle theft:** a stranger handles a parked bike for ≥ 2 s (boxes overlap), then it moves or disappears, with no trusted person around.
- Everything except running is **high severity**: only a fresh face match can silence it, and tamper-like alerts can't be silenced at all. Alerts reach Telegram through the hub.

## Key ideas in plain words

### Why skeletons
A skeleton ignores clothes, colours, lighting and background. A small model trained on a few hundred public clips has a chance to generalise, and the pose model is cheap: about 5.8 ms per frame on the GPU here. It also makes rules explainable ("the wrist moved 4 body heights per second while 0.6 heights from another person").

### Features: the closest pair
A fight involves two people, so each frame is described by the **closest pair**:
- both skeletons, expressed around the pair's centre and divided by their average height (so near and far people look alike);
- their distance and offset.

The left-most person always comes first, so the features don't depend on random track ids. Low-confidence keypoints are zeroed instead of guessed.

### The GRU
A recurrent network reads the 16 frames (1.6 s) in order and keeps a memory. Its input also includes the **frame-to-frame differences** (speed), the strongest fight cue. It is bidirectional with 64 units, about 50k parameters, and trains in seconds on a CPU.

### Hard negatives
The first model was confidently wrong on normal crowds: it had learned "two people close = fight", because the no-fight training clips rarely had people close together. Adding windows of normal MOT17 crowds as "not fight" (**hard negatives**, examples that look like the positive class but aren't) cut false alarms on unseen sequences from 10 to 4 in 82 s.

### Evaluating honestly
- **Cross-validation by clip:** windows from one clip never sit in both train and test.
- The rule baseline's thresholds are chosen on the training folds only.
- False alarms are measured on footage the model never saw (held-out MOT17 sequences).
- The **threshold sweep** shows the trade-off: a higher threshold means fewer alarms and fewer fights found.

### Line counting = a line crossing without alert logic
It uses the same hysteresis as the alert rules (a track's side counts only when it is clearly off the line), but counts every crossing: no cooldown, no dedupe, no severity. On MOT17 the totals were 35 vs 38 true crossings.

## Results (short)

- **Counting:** 35 counted vs 38 true (−8 %), 27 of 38 crossings matched individually.
- **Fight:** about 0.68 F1 for both GRU and rule on 2-second public clips. With hard negatives the GRU reaches 0.687 F1 with fewer false alarms, but still about 100+ per hour on busy streets. **Not alert quality on its own**, so the rule needs 2 s of persistence.
- **Climb, fall, crouch, vandalism:** implemented and unit-tested on synthetic skeletons, **not evaluated on real footage**. No public data was available without a request; see `docs/data_requests.md`.

## Alternatives

| Option | Why not (now) |
|---|---|
| RGB video models (X3D, VideoMAE, SlowFast) | Much heavier per camera; stronger on appearance cues (weapons, objects). Candidate for a second stage on alerts only. |
| ST-GCN (graph convolution over the skeleton) | Better at body structure; the dataset (300 clips) is too small to benefit yet. Try with RWF-2000. |
| Anomaly detection (train on normal footage only) | No labels needed, but "unusual" isn't "dangerous". Hard to explain alerts. |
| More rules only | Rules are explainable but brittle; the fight rule matched the GRU's F1 but had more false alarms (12 vs 4 held out). |
| Counting with a zone in/out instead of a line | Lines have clear direction semantics, and doors and gates are lines. |

## Failure cases

- **Crowds:** people walking close together look like the start of a fight. Hard negatives helped, but home footage needs its own.
- **Short clips, weak labels:** a "fight" clip also contains bystanders, so the pair features may describe the wrong two people.
- **Pose failures:** small, distant, occluded or night-time people give poor keypoints, and every action rule depends on them.
- **Climbing vs ladders:** a family member cleaning the gutter climbs too. High severity, but the owner can tune or zone the rule.
- **Falls vs sitting or lying down on purpose** (a garden bench).
- **Vandalism vs washing the car:** fast hands on a car. The rule needs a stranger (`ignore_known`) and persistence, but will still misfire.
- **Counting at the frame edge:** people entering right at the bottom edge are missed or double-counted (worst line: MOT17-09).

## Interview Q&A

1. **Q: How do you detect a fight?**
   A: YOLO26-pose gives 17 keypoints per person. For each frame I take the closest pair of people, express both skeletons around their shared centre scaled by body height, and add their distance. A bidirectional GRU reads 1.6 s of these frames plus their frame-to-frame changes and outputs a probability. An alert needs that probability above 0.7 for 2 seconds.

2. **Q: How good is it?**
   A: Honestly, weak. 5-fold cross-validation on 300 public surveillance clips gave about 0.68 F1, the same as a simple rule (close pair plus fast wrists). The biggest improvement was hard negatives from normal crowd footage, which cut false alarms on unseen footage from 10 to 4 in 82 s. To make it reliable I need RWF-2000, which needs a signed request.

3. **Q: What are hard negatives and why did they matter?**
   A: Examples that look like the positive class but aren't, here normal crowds where people walk close together. Without them the model learned "close together = fight" and alarmed constantly. With them it learned that closeness alone isn't enough.

4. **Q: How did you avoid fooling yourself in the evaluation?**
   A: Splits by clip, not by window. The rule baseline's thresholds were chosen only on training folds. False alarms were measured on MOT17 sequences the model never saw. And I report a threshold sweep instead of one convenient number.

5. **Q: How do you detect climbing, crouching and falls?**
   A: Explainable rules on the keypoints. Climbing: the feet rise for a second while both wrists are above the head, with little sideways movement. Crouching: hips near knee height in a short, wide box, alerting only inside a zone like the door after 5 s. Falling: the box turns from tall to wide within a second and stays wide. They are unit-tested on synthetic skeletons; real evaluation needs data I've requested.

6. **Q: How does bike-theft detection avoid alerting when you take your own bike?**
   A: The bike must first be parked (still for 30 s). Then a person who is NOT trusted must handle it, meaning their box overlaps it for at least 2 seconds. Then it must move or vanish, with no trusted person on that camera in the last minute. "Trusted" for this high-severity rule means a fresh face match, not body ReID.

7. **Q: How does the vandalism rule work?**
   A: Per person, I measure their own wrist speed between frames in body heights per second. If a wrist moving faster than 3 heights per second is on a parked car, motorbike or bicycle (or a protected zone) for half a second, it fires. It is explainable, and it isn't evaluated on real vandalism footage yet, because UCF-Crime's site was down.

8. **Q: How accurate is line counting?**
   A: On three MOT17 sequences the system counted 35 crossings against 38 in the ground truth (−8 %). Individually 27 of 38 crossings were matched; misses and extras partly cancel in daily totals. The worst line was at the frame edge, where boxes are cut off.

9. **Q: Why are these high severity, and what does that mean?**
   A: A fight, a climb over the gate or a stolen bike shouldn't be silenced because the system thinks it recognises someone by their clothes. Body ReID mislabelled 0.8–2 % of strangers. High severity means only a fresh face match on that same person can silence the alert, and only when the rule allows it at all.

10. **Q: What would you do next?**
    A: Get RWF-2000 and UCF-Crime to train and evaluate properly, try ST-GCN once there is enough data, record consented home footage for climbing and crouching, add an RGB second stage that double-checks high alerts before sending, and measure false alarms per hour on a full day of real home footage, not minutes of street video.
