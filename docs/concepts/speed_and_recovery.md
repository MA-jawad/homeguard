# Speed, long-footage evaluation and crash recovery (batches of 2026-11-03 and 2026-11-06)

## Gating and batching

**What it does.** A profile showed that detection was a small part of each camera's time; pose and body ReID took most of it. Gating means running an expensive stage only when its result can change a decision. ReID runs often on tracks whose identity is still open and rarely once it is decided. Pose runs only when the action monitor takes a sample (10 per second), and only for people an active rule can use. Batching means one model call for all cameras in a round.

**Alternatives.** Smaller models, lower frame rates, one process per camera, or pose on cropped people.

**Why this choice.** It keeps the same models and accuracy. Crops were measured and lost: each one costs about 1 ms of per-image work, and a whole frame costs about 5 ms for everybody in it.

**Failure cases.** Gating pose by zone alone changed which pair the fight model saw and created a false alarm, so the gate now follows the rules. All cameras finish together, so the first camera's latency went up. With the shipped camera-wide rules, place-based gating saves little.

## The pre-set keep rule (night detector)

**What it does.** The rule for accepting a new model is written and committed before training. Try 2 raised night mAP by 0.120 but lowered day mAP by 0.048, so it was rejected.

**Alternatives.** Choose after seeing the results, or run a separate night model.

**Why this choice.** Deciding afterwards invites fooling yourself, and every extra look at a test set slowly fits it.

**Failure cases.** ExDark test shares its style with ExDark train, so a night gain there may not carry over to real IR cameras.

## False alarms per hour on long footage

**What it does.** 1.33 h of MEVA ran through the full pipeline, and the alerts were counted per rule and then checked by eye.

**Alternatives.** VIRAT needs a signed agreement. MOT17 is only minutes long.

**Why this choice.** Short clips made fights look like "0 per hour". An hour showed 1.5 HIGH + 5.2 review per hour, and showed that the crouch rule fires on sitting people.

**Failure cases.** Daytime only, one facility, scripted actors. Zero alerts from a rule says nothing about whether it would catch the real thing.

## Crash recovery

**What it does.** Files are written under a temporary name and renamed when complete. SQLite's write-ahead log keeps committed rows. The outbox keeps unsent alerts in the database. A clean-up step runs at start-up.

**Alternatives.** Checking every file at start-up, or a job journal.

**Why this choice.** A rename is atomic, so a file is either whole or absent. It takes a few lines and needs no new dependency.

**Failure cases.** Events still in the memory queue and clips being recorded are lost. A message can be delivered twice. Power cuts were not tested.

## Interview questions

1. **Why did batching pose crops lose to whole frames?** The model was not the bottleneck. Each crop pays for cutting, resizing and building a result object, about 1 ms, while one whole frame covers everybody for about 5 ms. Crops only win with one or two people.
2. **What does "launch-bound" mean?** With tiny inputs, the GPU waits for the CPU to send many small kernels. PyTorch took about 6 ms per call whatever the input size. TensorRT fuses kernels, which is why it helped so much here.
3. **Why did you have to force instance norm to FP32 in TensorRT?** In plain FP16 the fused kernel failed with CUDA error 720 and NaN output. Keeping 5 layers in FP32 fixed it, and Market-1501 accuracy stayed the same.
4. **Throughput rose but one camera's latency got worse. Is that acceptable?** Yes here: all cameras finish together, so the first waits for the round (46 → 111 ms). Alert rules debounce for 0.5–5 s, so 65 ms does not matter, and the slowest camera improved.
5. **How did you check that speed work did not hurt accuracy?** I compared event replay, line counting, the fight policy and fight clips before and after. That caught a real regression. ReID gating was not covered, because those runs have recognition off, and I report that as a gap.
6. **Why was the first benchmark result replaced?** Its baseline started with the GPU at 18 % and came before the last code change. The clean re-run gave +32 % instead of +39 %. Report the less flattering, cleaner number.
7. **Why not retrain until the night model passes?** Each attempt chosen from test results leaks the test set into the design. The rule's purpose is to stop that.
8. **Why is "0 alerts per hour" weak evidence?** It depends on footage length and on whether the situation occurred. 274 s showed 0 fights; 1.33 h showed 9. It also says nothing about recall.
9. **Why write to a temporary file and rename?** Rename within a folder is atomic, so readers see the old file or the new one. fsync comes first, or a power cut could leave the new name pointing at unwritten data.
10. **What is at-least-once delivery, and why accept it?** A crash can happen after Telegram accepts a message but before we record that. Resending risks a duplicate; not resending risks a lost alert. For security, a duplicate is the cheaper mistake.

# False alerts (batch of 2026-11-06)

## Held-out evaluation of rules

**What it does.** Footage is split by day and camera before any change. Rules are tuned on dev, frozen by a commit, and run on test once.

**Alternatives.** Tune on everything (numbers look great and mean nothing), or cross-validation (fine for models, hard to honour when you also look at frames by hand).

**Why this choice.** Hand-written thresholds overfit just as models do. Problems found on test are reported, not fixed there.

**Failure cases.** Rule work needs fresh footage after each look at test. Same-facility footage is not the same as a real home.

## Crouch vs sit

**What it does.** The rule compares a person with their own last upright box, so it looks for the head coming down while the feet stay. It also checks a seat map built from the detector's chair and bench classes.

**Alternatives.** Leg angles alone, or a trained classifier.

**Why this choice.** From a high camera, sitting and squatting give the same leg geometry. A seat is outside evidence. There were too few real crouches to train anything.

**Failure cases.** Seats the detector misses, and low recall: held-out 0 of 2.

## Notification policy

**What it does.** HIGH alerts instantly, LOW goes to a daily digest, REVIEW stays on the dashboard.

**Alternatives.** Tune every rule until it is quiet, or a user-set threshold per rule.

**Why this choice.** Most of the noise was correct but unimportant, such as a stranger in a driveway by day. That is a routing problem, not a detection problem.

**Failure cases.** A real daytime intruder only appears in the digest unless a HIGH rule fires.

## More interview questions

1. **Why split by camera as well as day?** The same chairs on another day still share a scene. A number from unseen cameras is the fairer test of a rule.
2. **Your crouch false alarms went to zero. Does it work?** Not proven. Recall on held-out crouch-like moments was 0 of 2, and we found no 5-second crouch in MEVA. A rule that never fires has zero false alarms too.
3. **Why did you run the full pipeline when the replay matched?** The replay cannot run tamper rules. The real run found 3 camera_moved alerts, which moved the headline from 0.75 to 1.87 per hour.
4. **Why not use more persistence for fights?** It cut much more on dev, but the public clips last 2–3 s, so nothing could show what it costs on real fights.
5. **What did the kill test teach you?** Saying "0 lost" from one run was luck: the rerun lost 2 of 449. A zero from a small test is weak evidence, not a guarantee.
