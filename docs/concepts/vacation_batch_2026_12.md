# Vacation batch (December 2026): long trainings, honest decisions, a night model that finally ships

Status: written 2026-12-14, after the last pipeline run. Every number here is in `docs/metrics.md` with its machine, command and date. The rules that
decided each result were written down before the training they judge, in `configs/eval/batch_2026_12.yaml`.

## What it does, in plain words

The lab PC was free for three weeks, so this batch used it for the trainings that are too long for a normal week, then
put each result through a ship rule written in advance. Four model questions, four answers:

1. **Fall model with "hard negatives"** (overhead street and shop footage that the fall model wrongly called falls):
   NOT shipped. It stopped the false alarms (Street Scene 96.6 -> 0 per hour) but also stopped finding real falls
   (GMDCSA-24 74/76 -> 0/76). It learned "this camera is never a fall", not "this is not a fall".
2. **One large video model for fall, fight and climb** (VideoMAE-large, 4 classes): ships for fight (false fight alarms
   15.1 -> 2.7 per hour, 7/8 test fights) and climb (28/30 test climbs, 0/150 look-alikes); not for fall (31/35, rule
   needed 33). Through the whole pipeline on real CCTV: fight reviews on normal footage 19.3 -> 2.2
   per hour, climbs found 0/30 -> 14/30 (the rest were filmed with a moving camera, which the pipeline ignores on
   purpose).
3. **Day detector trained for all 30 epochs**: ships. Person accuracy on unseen street frames (MOT17) 0.410 -> 0.481;
   tracking on fixed cameras improves a lot (HOTA 42.5 -> 53.4); line counting and events barely change.
4. **Night detector on LLVIP, switched on by the clock**: ships. On LLVIP's night test 0.495 -> 0.560 person accuracy.
   It is used only for cameras the owner gives a location or a night schedule; by default nothing changes.

Two pieces of plumbing made this possible: trainings that survive a closed terminal and the memory killer, and
restart after a reboot with one command (systemd user services), and a watcher that checks every downloaded archive file by file before anything uses it.

## Key ideas

- **Pre-registration.** Before training, write down the split (which data chooses, which data reports) and the exact
  "ships if ..." rule. Then a result cannot be argued into passing afterwards. Example: the day detector needed
  "COCO 4-class no worse than stock - 0.005 AND person at least stock + 0.02" on VALIDATION; the test sets were run once,
  after the decision, only to report.
- **Choose on validation, report on test.** The night model's best epoch (2 of 7) was chosen on three LLVIP scenes held
  out of training; the LLVIP test scenes were opened once, by the decision script, which refuses to run twice.
- **Hard negatives can teach the wrong shortcut.** If every negative comes from cameras that never show a positive,
  the cheapest rule for the model is "these cameras are negative". The fall candidate did exactly that: perfect on the
  false-alarm cameras, blind to real falls. Negatives need to share the cameras (or at least the look) of positives.
- **Class weights.** With few positives, the loss weights each positive by negatives / positives. Adding 9,054 hard
  negatives multiplied that weight with no cap; task 2's recipe caps it at 10.
- **Model level vs pipeline level.** The video model scores clips directly ("model level": every window, no person,
  no gates). The pipeline only asks the model about tracked people, and vetoes skeleton and video rules while the
  camera itself moves. The climb model finds 28/30 HMDB test climbs at model level but 14/30 through the pipeline:
  all 16 misses are clips HMDB marks as filmed with a moving camera, where the veto is designed to stay silent (a home
  camera does not move). Both numbers are true; they answer different questions.
- **Routing by the clock, not by brightness.** Night is where the sun is, which is arithmetic from the place and time
  (NOAA solar-position formula). The November brightness router failed because dim indoor rooms look like night all
  day. Here each camera is `sun` (needs latitude / longitude), `schedule` (e.g. 18:30-06:00), `always_day` or
  `always_night`; brightness may only confirm during twilight.
- **Safe defaults.** Every camera starts as `always_day`, so the night model is not even loaded until the owner sets a
  camera up. Offline evaluations replay old footage with today's clock and must not change at 18:30.
- **Checking downloads member by member.** A zip stores a CRC-32 checksum per file. Unpacking each file while
  computing its CRC, and keeping it only if the CRC and size match, is the same test as `unzip -t` without reading the
  archive twice. A cut-short zip has no table of contents at its end, but each member still has a local header in
  front of its data, so the members that arrived whole can be walked and kept.

## Alternatives considered

- **Fall false alarms: hard negatives vs a per-camera fix.** Retraining was tried and failed its rule; the remaining
  options are a camera-angle gate (ask the fall model only on eye-level cameras) or negatives from cameras that also
  have falls. Not done this batch.
- **One multi-class video model vs one model per action.** One model runs once per window for all actions (cheaper
  with four cameras), but its classes share one stopping epoch: here epoch 1 was best on average and fall lost.
  The pipeline therefore mixes models: fight and climb from the large model, fall from the old one.
- **Night: brightness router, mixed day + night model, clock router.** Brightness misrouted indoor cameras (rejected
  2026-11-17); a mixed model lost too much by day (rejected 2026-11-16); the clock router keeps each model on its own
  kind of frame and passes its rule.
- **Ship the day detector only after tracking / counting / events improve?** No: the rule decides on detection, and
  the follow-ups were registered as reports, not as a second gate. They showed tracking clearly better, counting and
  events within noise.
- **Throttled unpacking vs waiting.** The archives were unpacked during the day detector's training at idle disk
  priority and a 60 MB/s cap; the detector's speed did not change (4.4 it/s before and during).

## Failure cases and limits

- **The clock router's weak spot is twilight.** At the decision only its day side could be checked (MEVA 182/183).
  When BDD100K's labels and GPS / time files arrived (2026-12-19) it scored 97.88 % on 9,182 val images: 99.30 % of
  daytime and 95.98 % of night images. Most misses are the half hour after sunset, which annotators call night and
  the -6 degree line still calls day; a few are wrong labels. The remaining risk is a wrong camera setting (time
  zone, location), not the arithmetic.
- **LLVIP is one campus**, filmed from a few high cameras in visible light. No indoor rooms, no infrared
  black-and-white home cameras.
- **The video fall model still fires on cameras looking down**: Street Scene 40 false falls in 1.04 h through the
  pipeline (33 on 2026-11-17; likely, not tested: the new day detector finds more people to ask about). This is the biggest open
  false-alarm source.
- **Events are limited by tracking, not detection**: on MOT17-02, 9 of 10 false "entered zone" events are people who
  were hidden for a moment and came back under a new track id.
- **Climbing evidence is sport footage** (HMDB-51), not CCTV of someone climbing a gate.
- **UCF-Crime through the pipeline** (6 h of normal shop / office / street CCTV): fight reviews dropped from 19.3 to
  2.2 an hour with all 5 test fights still flagged, but one of three robberies is no longer flagged (3/5 -> 2/5), and
  burglary, stealing and vandalism still have no rule of their own (0 by their rules; the fight model fires during
  some of them, which says "something physical", not what).
- **A wrongly routed camera loses real day accuracy** with the night model: MOT17 person 0.481 -> 0.429, COCO
  4-class 0.567 -> 0.454. Hence the always_day default.

## Interview questions

1. **What does "pre-registered" mean here, and why bother on a solo project?**
   The split and the ship rule are committed before training. It stops me (or a reviewer) from moving the goalposts
   after seeing numbers, and it makes "this model ships" a checkable claim: anyone can rerun the decision script.
2. **The hard-negative fall model removed almost all false alarms. Why not ship it?**
   Because it also stopped finding falls (74/76 -> 0/76 on GMDCSA-24). All its negatives came from cameras with no
   falls, so it learned the camera, not the motion. The rule required recall to stay, and it did not.
3. **Your climb model finds 28/30 climbs, but the pipeline finds 14/30. Which is right?**
   Both. 28/30 is the model scoring whole clips; 14/30 is the product, which mutes video and skeleton rules while the
   camera moves. All 16 misses are moving-camera clips; on the 3 fixed-camera test clips it found 3/3. A home camera
   is fixed, so the veto is the right trade, but the HMDB footage cannot prove CCTV recall.
4. **Why route day/night by the clock instead of image brightness?**
   Brightness confuses dim rooms with night: in November it sent 21.6 % of daytime MEVA camera time to the night model.
   The sun's elevation at the camera's place and time cannot be fooled by a dark corridor; brightness may only confirm
   during the twilight band.
5. **What happens on a fresh install with the night model present?**
   Nothing changes: every camera defaults to `always_day`, the night model is not loaded, and `homeguard doctor` shows
   each camera's night routing. The owner opts a camera in with its location or a schedule.
6. **How did you decide which epoch of the night model to use?**
   Ultralytics keeps the best validation epoch; validation was three LLVIP scenes never used in training. It peaked at
   epoch 2 and early stopping ended the run 5 epochs later. Training loss kept falling: with 16 training scenes the
   model memorises scenes.
7. **The day detector improved person mAP by 0.07 on MOT17, but counting barely changed. Why?**
   Counting needs a person to be tracked across the line; most misses were already caused by occlusion and ID switches,
   not missing boxes. Better detection fixed tracking on fixed cameras (HOTA +11), but the counting errors that remain
   are re-entries under a new ID.
8. **How do you make a multi-day training survive a shared machine?**
   Each job runs in a systemd user service (not the terminal), checkpoints every epoch and resumes from the last good
   checkpoint, retries on failure, waits for its predecessors via marker files, and asks the memory killer to pick
   other processes first (`ManagedOOMPreference=avoid`); lingering keeps user services running when nobody is logged
   in. A reboot still stops them: one command (`training/start_background.py`) restarts every queue where it stopped.
9. **A browser said four downloads finished, but they were truncated. How did you still use part of them?**
   Each zip member has a local header with its size and CRC-32. Walking those headers from the start, each member is
   unpacked to a temporary name and kept only if its CRC and size match; the dataset is never marked complete, so no
   job starts on half of it.
10. **What would you do next for false alarms?**
    The fall model on downward-looking cameras: either gate it by camera angle (estimated from people's apparent
    size and the horizon) or train with negatives from cameras that also contain falls, so the camera cannot be the
    shortcut. Then measure recall on staged CCTV falls, which no public set provides.
