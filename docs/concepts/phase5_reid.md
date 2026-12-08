# Phase 5: Body ReID + identity fusion

Code: `src/homeguard/vision/reid.py` (OSNet wrapper), `src/homeguard/vision/identity.py` (fusion), `configs/reid.yaml`, `configs/identity.yaml`, `scripts/eval_reid_market.py`, `scripts/demo_reid_identity.py`, `training/download_market1501.py`, `training/download_reid_models.py`, `tests/test_reid.py`, `tests/test_identity.py`.
Numbers: `docs/metrics.md` (Body ReID). Choices: `docs/decisions.md`. Figures: `docs/images/synthetic_reid_ranked.png`, `docs/images/synthetic_identity_demo.png` (drawn people; the Market-1501 ones were removed 2026-12-09).

**Privacy:** only public data (Market-1501). DukeMTMC was not used: its authors withdrew it over privacy. No home footage or family images are involved.

## What it does

Faces are visible only at the door. A minute later the same person walks into the garden with their back to the camera. Body ReID answers: "is this the person we recognised at the door?"
- **OSNet** turns a person crop (from YOLO's box) into a 512-number appearance vector. It encodes clothes, colours, bag, build and hair.
- **Identity fusion** combines evidence over a day:
  1. At the door, 2 agreeing face matches name the track (KNOWN).
  2. That track's body crops go into a **same-day gallery** under that name.
  3. On another camera, a track's averaged body vector is compared with today's templates. Best score ≥ 0.80 and ≥ 0.05 ahead of the next person → PROBABLE (that name).
  4. Otherwise UNKNOWN or AMBIGUOUS, CONFLICT if the evidence disagrees, PENDING while there are too few crops.
  5. At 04:00 the gallery is cleared.

## Key ideas in plain words

### Metric learning and triplet loss
The goal is a space where "same person" means "close". **Triplet loss** trains with three crops at a time: an anchor, a positive (same person, other camera) and a negative (another person). It pushes the anchor–positive distance below the anchor–negative distance by at least a margin `m`:

`loss = max(0, d(a, p) − d(a, n) + m)`

When the negative is already far enough away, the loss is 0 and nothing changes. Training therefore focuses on **hard** cases: the most similar-looking other person, the least similar view of the same person ("batch-hard mining").

OSNet in torchreid is usually trained with **softmax cross-entropy over identities** (each training person is a class), often plus triplet loss. Our weights used softmax with label smoothing. Like ArcFace in Phase 4, the classifier layer is thrown away after training and only the feature is kept.

### Why OSNet
"Omni-Scale Network": each block looks at the image at several receptive-field sizes at once and learns how to mix them. A person is recognised by small details (a logo, shoe colour) *and* by big ones (the overall outfit). It is small: 2.2M parameters for x1.0, about 1.2 ms per crop at batch 8.

**OSNet-AIN** adds instance normalisation, chosen by architecture search, to remove image "style" (camera colour, lighting). That makes it better on new cameras: 70.0 vs 66.3 Rank-1 in our cross-domain test.

### Rank-1 vs mAP
For each query, the gallery is sorted by similarity.
- **Rank-1:** is the first result the right person? **Rank-k:** is a right person in the top k? This is the "does it find them" view.
- **mAP (mean average precision):** for each query, average the precision at the position of *every* correct match, then average over queries. It rewards putting **all** correct matches at the top, not just one. Our 70.0 % Rank-1 next to 43.3 % mAP means: the best match is usually right, but many other views of the same person rank below other people.
- For HomeGuard, Rank-1 is closer to the question we ask: "which of today's people is this?" But we never use rank alone. We need a **threshold** too, because the person may be someone not in the gallery at all (a stranger). Rank metrics don't measure that; our simulation does.

### Why ReID is same-day only
OSNet mostly sees **clothes**. Tomorrow the same person wears different clothes and becomes a stranger to it. Two different people in similar clothes (school uniforms, the same team T-shirt) look the same to it. The figure `synthetic_reid_ranked.png` shows exactly this: most wrong matches are people in similar clothes. So:
- body templates are built only from today's face-confirmed sightings and cleared at 04:00;
- body evidence never overrides a face;
- a match needs a margin over the second-best person, so family members dressed alike become AMBIGUOUS instead of a guess.

### Averaging a track and a small gallery
A single crop against a single crop is a weak test: TAR 0.38 at FAR 1e-3, against 0.9987 at 1e-5 for faces. Two things make it usable:
1. **Average the track:** the mean of up to 8 crops cancels pose, blur and occlusion in single frames.
2. **Compare with very few people:** today's gallery holds the 2–8 people who came through the door, not 750 strangers.

In the Market simulation this gives 73 % of family tracks named correctly, 0.2 % wrongly, and 0.8 % of strangers given a family name.

## Why these choices

- **MSMT17-trained weights, tested on Market-1501:** a cross-domain test, like a home camera. Same-dataset scores (torchreid's model zoo lists about 94 % Rank-1, not measured by us) would mislead.
- **OSNet-AIN x1.0, FP16:** best cross-domain accuracy at the same cost. FP16 = FP32 accuracy at half the time.
- **Thresholds from a simulation with the real resolver**, chosen on even person ids and reported on odd ids, under a rule written down before running.
- **States beyond yes/no:** an alert rule must be able to tell "a known person", "a stranger" and "we don't know" apart.

## Alternatives

| Option | Why not (now) |
|---|---|
| Body ReID across days | Clothes change; it would match strangers in similar clothes and miss family in new clothes. |
| Bigger ReID models (TransReID, CLIP-ReID) | More accurate but 10× heavier. OSNet already shows the main limit (clothes), which a bigger model doesn't remove. |
| Gait recognition | Needs long, clean side views of walking; rare at home. |
| Face everywhere | Faces are too small or turned away on most cameras (Phase 4: TAR drops below 16 px faces). |
| Fine-tuning on home footage | The right next step for accuracy, but not on the shared lab PC (privacy). Possible later on the home machine. |
| Matching single crops | Measured as weak (TAR 0.38 at FAR 1e-3); track averaging is far better. |

## Failure cases

- **Similar clothes:** siblings in school uniform, a stranger in the same team shirt. The margin rule turns these into AMBIGUOUS, but a stranger in the *same* clothes as the only family member seen today can still be named (about 1 % in the simulation).
- **Front vs back views:** seen from behind at the door and from the front later, the track stays "unknown". That happened in our demo figure (score 0.68). It is a safe failure, a possible false alarm.
- **Change of clothes during the day:** a jacket put on or taken off, a bag left inside. The person becomes unknown until seen at the door again.
- **Night / IR:** colour disappears, so the main cue is gone. Expect far fewer confident matches at night. Untested.
- **Partial views:** a person half hidden by a car or a gate gives a crop of mostly background. The track average helps, but a short track (fewer than 3 crops) stays PENDING.
- **Crowded gallery:** more people confirmed today means more chances for a stranger to resemble one (2.0 % with 8 people vs 0.5 % with 2).
- **Two places at once:** if overlapping cameras are not configured, one person seen by two cameras at once is flagged CONFLICT. That configuration must be set per home.

## Interview Q&A

1. **Q: What problem does body ReID solve in your system?**
   A: Faces are only usable at the door. ReID lets the name given at the door follow the person to other cameras for the rest of the day, using appearance: clothes, colours, build. Then a family member in the garden doesn't trigger an "unknown person" alert.

2. **Q: How does triplet loss work?**
   A: Take an anchor, a positive (same identity) and a negative (different identity). The loss is max(0, d(a,p) − d(a,n) + margin). It is zero once the negative is farther than the positive by the margin, so training focuses on hard examples. In practice you mine the hardest positive and negative in each batch. The softmax identity loss is often added; our OSNet weights used softmax with label smoothing.

3. **Q: Rank-1 vs mAP: what's the difference, and what were your numbers?**
   A: Rank-1 asks whether the top match is correct. mAP checks whether *all* correct matches rank above the wrong ones. OSNet-AIN trained on MSMT17 gave Rank-1 70.0 % and mAP 43.3 % on Market-1501. That matches the paper's 70.1 / 43.3 for the same cross-domain setting, which also confirmed my evaluation code.

4. **Q: Why cross-domain instead of the usual Market-trained number?**
   A: A home camera is a new domain for any public model. Training and testing on Market gives about 94 % Rank-1 (torchreid's model zoo), which would promise far more than I'd get at home. Testing a model that never saw Market's cameras is the honest predictor.

5. **Q: Why is ReID only trusted for one day?**
   A: The network mostly encodes clothes. Tomorrow's clothes make a family member look like a stranger, and a stranger in similar clothes look like family. So body templates come only from today's face-confirmed sightings and are cleared at 04:00, and body evidence never overrides a face.

6. **Q: How did you choose the 0.80 threshold?**
   A: I simulated days on Market-1501 with the real resolver: one camera plays the door, 4 family members are named there (face simulated), then they and 4 strangers appear on other cameras. I swept threshold and margin on even person ids, using a rule fixed in advance (most correct names with ≤ 2 % strangers named and ≤ 2 % wrong names). On held-out odd ids I measured 73 % correct, 0.2 % wrong, 0.8 % strangers named.

7. **Q: A single crop pair only gives TAR 0.38 at FAR 1e-3. How can this work at all?**
   A: Two things. I average all crops of a track before matching, which cancels per-frame noise. And I compare against only today's few people instead of a large gallery: identification among 4 people is much easier than verifying one pair at a very low FAR. Plus the margin rule: if two people are close, I say AMBIGUOUS instead of guessing.

8. **Q: What does your fusion do when evidence conflicts?**
   A: Face beats body. Two different face names on one track → CONFLICT, no name. The same name on two cameras that cannot see the same spot at the same time → the weaker match becomes CONFLICT. A presence source (Wi-Fi later) saying someone is away downgrades their body match to AMBIGUOUS. Only KNOWN and PROBABLE count as "a known person" for the alert rules.

9. **Q: What does it cost on the GPU?**
   A: OSNet-AIN takes about 1.2 ms per crop at batch 8 and 364 MB alone. YOLO26m, SCRFD + ArcFace and OSNet together in one process use 762 MB by nvidia-smi, far under my 5 GB budget. OSNet adds only 8 MB there because it shares PyTorch's CUDA context with YOLO.

10. **Q: What are the main weaknesses, and what would you do next?**
    A: Similar clothes, front/back view changes (a quarter of family tracks stay unnamed), clothes changed during the day, and night IR without colour. Next: test on my own footage at home; fine-tune on home data on the home machine, never the lab PC; add Wi-Fi presence as an extra signal; and make sure every uncertain case leads to a reviewable alert rather than silence.
