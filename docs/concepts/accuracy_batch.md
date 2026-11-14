# Accuracy batch (November 2026): bigger models, more data, honest selection

Status: in progress. Detector and night trainings run for days; this page is updated as results land. Every number
here is in `docs/metrics.md` with its machine, command and date.

## What it does, in plain words

Until now HomeGuard picked models that run on modest hardware. This batch asks the opposite question: on a good GPU,
how accurate can each part get, and which gains are real? It does four things.

1. **Measures before training.** A sweep over model sizes (yolo26 m/l/x) and input sizes (640/960/1280) on two test
   sets: COCO (everyday photos) and MOT17 (street cameras). Pose models s/m/l/x on COCO keypoints. Face packs on LFW,
   including degraded (small, blurred) faces.
2. **Fine-tunes** where public data allows it: the detector (COCO + CrowdHuman + MOT20), a night detector (ExDark +
   NightOwls), the body ReID model (Market-1501), and video action models (fight, fall).
3. **Decides with rules written down first.** Every split and every "ship if ..." rule is committed in
   `configs/eval/accuracy_splits.yaml` before the training it judges. Changes after a look are dated amendments.
4. **Keeps the light profiles.** The `accuracy` profile is for a good GPU; CPU and small-GPU profiles are unchanged.

## Key ideas

- **Validation vs test.** Validation data chooses (which epoch, which model, which threshold). Test data only reports.
  If you look at the test set and then change something, the test number is no longer an honest estimate. Splits that
  were already used are labelled "already seen".
- **Input size vs model size.** On street cameras, people are small. A larger input helps more than a larger model
  (MOT17: yolo26m 0.365 -> 0.418 from 640 to 1280; m -> x at 1280 only 0.418 -> 0.423). On COCO photos, larger inputs
  HURT stock models, because they were trained at 640 and the photos are at most 640 px. Fine-tuning at 960 lets the
  model learn the new scale.
- **Pseudo-labels.** CrowdHuman, MOT20 and NightOwls only box people. Their cars and bikes would be learned as
  "background" (the model is punished for finding them). So a strong model labels those other classes first, at high
  confidence, and the human labels keep the people.
- **Domain shift.** A model trained on one kind of footage can fail on another. The fine-tuned ReID model was excellent
  on Market-1501 (the cameras it trained on) and worse on MEVID (other cameras): it named strangers 7x more often.
  Video fall models trained on indoor rooms fired 50-90 times an hour on outdoor CCTV.
- **"Strongest" depends on the conditions.** The largest face model (antelopev2) ties the current one on clean photos
  but is worse on 16 px and blurred faces, which is what a door camera sees.
- **Resumable long jobs.** Each training job resumes from its last checkpoint, logs to MLflow and writes its own row in
  `docs/training_log.md` after every epoch, so a shutdown loses at most one epoch.

## Alternatives considered

- Train the detector on 4 classes only: simpler, but the seat map (chairs, beds) used by the fall and crouch rules would
  silently stop working. Rejected: all 80 classes are kept.
- Use CrowdHuman full-body boxes (including hidden parts): better feet position when legs are hidden, but COCO (~88 % of
  the data) draws visible boxes, so the model would learn two conventions. Visible boxes chosen.
- X3D video model: would need running code from GitHub through torch.hub, blocked by this machine's policy; torchvision's
  MViT-v2-S stands in.
- Re-tune the ReID thresholds after seeing MEVID: that would use the test split to choose, so not done.

## Failure cases and limits

- Wrong names: the fine-tuned ReID model raised wrong-name rates on unseen cameras; not shipped.
- Whole-frame video models see the whole scene, not a person: on wide outdoor views people are tiny, and an indoor-only
  training set has never seen normal outdoor activity.
- Fight clips from the same YouTube video can land in different folds, which flatters every fight number (GRU too).
- Licences: CrowdHuman, NightOwls, ExDark, VideoMAE, TimeSformer and InsightFace are non-commercial; models trained
  on them are not distributed.

## Long trainings that survive a shutdown (added 2026-11-14)

What happened: the lab PC was switched off for three days in the middle of the detector training. What the tools do now:

- **Own session.** A program started from a terminal belongs to that terminal's *session*; when the terminal (or tmux)
  closes, the system sends everything in the session a hang-up signal and it dies. `training/start_background.py`
  starts each queue with `start_new_session=True` (the same thing the `setsid` command does) and with its output going
  to a file, so nothing connects it to the terminal any more. A **pid file** remembers the process number; before
  trusting it, the script checks that this number really is a queue runner (after a reboot the number can belong to
  any program).
- **A reboot kills everything anyway.** No trick in the program can change that; only something that starts programs
  at boot can (cron `@reboot`, a systemd service). On a shared PC that was left as the owner's choice. The defence is
  that every job can **resume**: run the one start command again and each job continues from its last checkpoint.
- **Checkpoint every epoch, and a copy that cannot be half-written.** A checkpoint is one big file. If the power goes
  while it is being written, the file is cut and useless. So after each epoch the job copies `last.pt` to a temporary
  file, flushes it to disk (`fsync`) and only then renames it to `last_ok.pt`. A rename is all-or-nothing, so
  `last_ok.pt` is always a complete file. At start the job checks `last.pt` (a `.pt` is a zip with a checksum per
  member) and falls back to `last_ok.pt` if it is damaged.
- **Batch size from the free memory.** The GPU is shared. Batch 4 needs 10.4 GB; another project loads a 6.9 GB model
  when it likes; 16 GB cannot hold both. The job reads the free VRAM at start and keeps 7 GB in reserve, which gives
  batch 2. The **nominal batch stays 64**: gradients of 32 small batches are added up before one optimizer step
  (gradient accumulation), so the learning rate behaves the same. What does change is batch normalisation, which
  averages over the 2 images actually in memory: noisier statistics. That cost is written down, not hidden.
- **A file to tail.** The raw log is full of progress-bar characters. A callback writes one plain line every 5 minutes
  (epoch, batch, speed, time left, losses) to `~/hg-data/logs/progress_<name>.log`.
- **Re-runnable steps.** A step that *appends* to files is dangerous to repeat after a crash. The pseudo-label step
  now *replaces* earlier pseudo-labels, so running it twice gives the same files as running it once (idempotent).

## Interview questions

1. **Why does a larger input help on MOT17 but hurt on COCO for the stock model?**
   MOT17 people are small in 1920x1080 frames; at 640 they shrink to a few pixels and are missed. COCO photos are at most
   640 px, so a 1280 input enlarges objects past the sizes the model learned at 640. Fine-tuning at 960 teaches the
   model the new scale.
2. **What is pseudo-labelling and why was it needed here?**
   Labelling with a model's confident predictions. The people-only datasets contain unlabelled cars; without labels,
   every correct car detection is punished. A strong model (confidence >= 0.5) labels the other classes.
3. **How do you avoid fooling yourself when choosing between many models?**
   Pre-register splits and ship rules, choose on validation only, run the test once, label reused splits as "already
   seen", and record changes after a look as dated amendments.
4. **The fine-tuned ReID model doubled mAP on Market-1501. Why not ship it?**
   That test is in-domain. On MEVID (unseen cameras) it named strangers as family 4.4 % of the time vs 0.6 %, and a wrong
   name can silence an alert. The pre-registered rule said wrong names must not rise.
5. **Why did the bigger face model lose?**
   At the same false-accept rate it accepted fewer genuine pairs on small and blurred faces (16 px: 0.78 vs 0.93). Bigger
   models trained on clean, large faces can be more brittle to degradation; benchmarks on clean photos hide this.
6. **What is a linear probe and why start with it?**
   Freeze the pretrained network, train only a linear layer on its features. It is cheap and shows how much useful
   information the features already contain, so you can compare backbones before expensive fine-tuning.
7. **Why did the video fall models fire so often on MEVA?**
   They were trained only on indoor rooms (CAUCAFall), so anything unlike those rooms is "unusual" to them. Stage B
   adds normal outdoor windows as negatives.
8. **Why keep explainable rules when a learned model scores higher?**
   Rules can be checked line by line, have known failure modes and need no training data; a learned model can fail
   silently on new footage. A rule stays as the fallback and the learned model must beat it at the same false-alarm rate.
9. **How do you keep a multi-day training run safe on a shared PC?**
   Resume from last.pt, one MLflow run kept across resumes, progress written and committed after every epoch, a job
   queue that retries (= resumes), and a GPU rule (one big job + at most one small job) so jobs do not run out of memory.
10. **What did batch size have to do with the first detector start failing?**
   Four other jobs held GPU memory, batch 4 ran out of memory, and Ultralytics silently fell back to batch 2 (11 h per
   epoch). The fix was scheduling, not the model: the detector waits for the big side job, and small jobs run one at a time.
11. **Your training died when the PC was shut down. What did you change?**
   Three things: each job queue runs in its own session, so a closed terminal cannot kill it; every job resumes from a
   checkpoint written each epoch, with a second copy that is written fully and then renamed, so a power cut cannot
   leave only a broken file; and one command restarts everything after a reboot. I did not install an auto-start at
   boot on a shared PC without the owner asking.
12. **What is the difference between nohup, setsid and tmux?**
   tmux keeps a terminal alive on the machine so you can detach from it; if tmux itself dies, its programs get a
   hang-up signal. `nohup` makes a program ignore that signal. `setsid` goes further and puts the program in a new
   session with no terminal at all, so there is no signal to ignore. None of them survives a reboot.
13. **You halved the batch size in the middle of a run. Is the result still valid?**
   The optimizer still sees a nominal batch of 64 through gradient accumulation, so the learning-rate schedule is
   unchanged. Batch-norm statistics are computed on 2 images instead of 4, which adds noise. The split, the ship rule
   and the validation set did not change, and the report states that epochs 1-2 ran at batch 4 and the rest at batch 2.
14. **Why write a file to a temporary name and rename it?**
   Writing takes time; a crash in the middle leaves half a file under the real name. A rename only swaps a directory
   entry and either happens or does not, so readers see the old complete file or the new complete file, never half.

