# Phase 4: Face recognition

Code: `src/homeguard/vision/face.py` (SCRFD + ArcFace + quality gate), `src/homeguard/vision/face_gallery.py` (enrolment + matching), `configs/face.yaml`, `scripts/eval_face_lfw.py`, `scripts/benchmark_face.py`, `scripts/enrol_face.py`, `training/download_lfw.py`, `training/download_face_models.py`, `tests/test_face.py`.
Numbers: `docs/metrics.md` (Face recognition). Choices: `docs/decisions.md`. ROC plot: `docs/images/phase4_lfw_roc.png`.

**Privacy:** everything in this phase was measured on LFW, a public dataset of public figures. Nobody is enrolled, and no private face image or embedding exists on the lab PC. Enrolment refuses to run unless `HG_PRIVATE_MACHINE=1`, and the gallery refuses to save inside the repo.

## What it does

At the door camera, HomeGuard needs to answer "who is this?": a family member, a registered guest, or unknown. That takes four steps:

1. **Detect the face (SCRFD).** It gives a box, a score and 5 landmarks: both eyes, the nose tip and both mouth corners.
2. **Align it.** A similarity transform (rotation + uniform scale + shift) moves those 5 points onto a fixed template and cuts out a 112×112 crop. Every face then has its eyes in the same place, which is what the recogniser was trained on.
3. **Check the quality.** Too small, too blurry, turned too far, or a low detector score: such a face is not used. A bad crop gives a bad embedding, which leads to wrong answers.
4. **Embed it (ArcFace).** A ResNet-50 turns the crop into 512 numbers. We scale that vector to length 1, so comparing two faces is a dot product (cosine similarity). Same person gives about 0.6–0.8 on LFW, different people about 0.

**Enrolment** turns 3+ good photos of one person into a **template**: the mean of their embeddings, normalised. **Matching** compares a new face with every template. The best score wins if it is ≥ 0.33; otherwise the face is "unknown".

## Key ideas in plain words

### Verification vs identification
- **Verification (1:1):** "Are these two faces the same person?" This is what LFW measures.
- **Identification (1:N):** "Which of my N enrolled people is this, or nobody?"

Home use is identification with a small N (about 5–15 people). Every comparison is a chance for a false accept, so the per-comparison false accept rate (FAR) must be well below 1/N per face.

### Why ArcFace embeddings work with cosine similarity
ArcFace is trained as a classifier over about 600k identities (WebFace600K), with a twist. It adds an **angular margin** to the correct class during training, so a face must be closer to its own class centre *by a margin* than to any other. After training, the classifier is thrown away and only the 512-d feature is kept. Faces of one person then cluster in a narrow cone, and the angle (cosine) between vectors becomes a usable "same person" score, even for people the network never saw.

### TAR, FAR and the ROC curve
- **FAR (false accept rate):** the fraction of *different-person* pairs whose score is above the threshold.
- **TAR (true accept rate):** the fraction of *same-person* pairs above the threshold.

Moving the threshold trades one against the other; the ROC curve plots every possible trade-off. We report TAR at a fixed FAR (1e-3, 1e-4, 1e-5) because at home a false accept is the dangerous error: an intruder treated as family produces **no alert**. A false reject produces only an "unknown person" alert for a family member, which is annoying but safe.

### Why "all pairs" instead of only the official 6000 pairs
The official LFW protocol has 3000 different-person pairs. At FAR 1e-4 that allows 0.3 false accepts, so it cannot measure FAR 1e-4 at all. Comparing every image with every other image gives about **87 million** impostor pairs and 242 thousand genuine pairs. That is enough to read FAR down to 1e-5 (870 false accepts) with confidence. We still report the official 10-fold accuracy (99.65%), because that is the number papers use.

### Choosing the threshold
On LFW all pairs, buffalo_l gives:

| Target FAR | Threshold | TAR |
|---|---|---|
| 1e-3 | 0.208 | 0.99914 |
| 1e-4 | 0.270 | 0.99900 |
| 1e-5 | 0.333 | 0.99868 |

Going from FAR 1e-4 to 1e-5 costs only 0.03% TAR, so we take the stricter **0.33**. Then FAR is 10× lower for almost no loss. LFW photos are good press photos, while CCTV faces will score lower for the same person (see the degradation results). That is why the threshold must be re-checked at home with my own face, and why a track is matched on its *best* frames, not on a single one.

### Quality gate, and how its thresholds were set
Each check comes from a measurement:
- **Size (≥ 32 px):** we shrank the probe photo so the face was N pixels wide (then scaled it back up). At the 0.33 threshold, TAR was 0.991 at 64 px, 0.989 at 32 px, 0.982 at 24 px, 0.932 at 16 px and 0.70 at 12 px. 32 px keeps a margin above the point where it starts to fall.
- **Sharpness (variance of the Laplacian ≥ 15):** the Laplacian is a second-derivative filter that responds to edges, and blur removes edges, so its variance drops. With Gaussian blur σ = 1, 2, 3, 4, the median sharpness was 59, 18, 8.8, 5.9 and TAR was 0.991, 0.985, 0.962, 0.876. The cut-off of 15 sits between σ = 2 and σ = 3.
- **Pose (yaw ≤ 0.7, pitch ≤ 0.6):** estimated from the 5 landmarks. When the head turns, the nose moves towards one eye: yaw = (d_left − d_right) / (d_left + d_right). On LFW, genuine-pair scores did not drop up to yaw 0.6+ (mean 0.67 at 0–0.15 vs 0.65 above 0.6). So the limits sit at the edge of what LFW covers (about its 99th percentile). Beyond that we have no evidence.
- **Detector score ≥ 0.6:** LFW's 1st percentile is 0.73. Lower scores are usually partial faces or false detections.

Rejecting a face is cheap: a track gives many frames, so we simply wait for a better one.

## Why these choices

- **InsightFace buffalo_l (SCRFD-10G + ArcFace R50):** 99.65% LFW accuracy and TAR 0.9987 at FAR 1e-5. buffalo_s (SCRFD-500M + MobileFaceNet) reaches 99.33% and 0.9953, which is 3.5× more misses at the strict threshold. Faces run only on the door camera and only for person tracks, so the extra 8 ms is affordable.
- **ONNX Runtime with our own sessions:** the GPU/CPU choice is explicit and logged, and the same ONNX files will be used for TensorRT in phase 9.
- **One face per embedding call:** measured faster than batching under ORT's CUDA provider, where any change of batch size cost ~45 ms.
- **Cost:** 566 MB VRAM alone, 754 MB together with YOLO26m (nvidia-smi), so the 5 GB budget is not a concern.
- **Mean template per person:** averaging cancels lighting and pose noise, and one comparison per person keeps matching cheap.
- **Consistency check at enrolment:** each photo must match the mean of the others. This catches a photo of the wrong person, which would otherwise poison the template for months.

## Alternatives

| Option | Why not (now) |
|---|---|
| dlib / face_recognition (ResNet-34, 128-d) | ~99.38% LFW, older, CPU-oriented; weaker at strict FAR. |
| FaceNet (triplet loss) | Superseded by margin-based losses (ArcFace, CosFace) at the same size. |
| AdaFace / MagFace | Better on low-quality faces (MagFace even gives a quality score for free). Strong candidates if CCTV faces prove hard; needs other weights. |
| RetinaFace / YuNet / MediaPipe detectors | SCRFD is faster at similar accuracy and ships in the same pack. |
| buffalo_s (small) | Measured above: faster but 3.5× more misses at FAR 1e-5. Kept as the fallback if VRAM or time is short. |
| A learned quality score (e.g. SER-FIQ, CR-FIQA) | More accurate than hand rules, but another model. The hand rules are measured and explainable. |

## Failure cases

- **Small or distant faces:** below about 16 px recognition falls apart (TAR 0.70 at 12 px). Run SCRFD on the person crop from YOLO (upper body), not on the full 1080p frame scaled down to 640, which would shrink faces further.
- **Night / IR footage:** grey, noisy, often blurred by motion. Not covered by LFW. To be tested with my own face at home.
- **Turned heads, masks, helmets, caps with brims:** the quality gate rejects them, so no identity, so "unknown". That is the safe failure.
- **Twins and close relatives:** a known ArcFace weakness. Expect higher cosine between siblings.
- **Spoofing:** a printed photo of a family member held up to the camera is accepted. There is no liveness check; this is a CCTV assistant, not an access-control system.
- **Wrong face in a group photo:** on LFW, some of the highest impostor scores came from group photos where the face nearest the centre belonged to someone else (Gul / Erdogan). Enrolment requires exactly one face per photo for this reason.
- **Dataset errors:** two LFW "different people" pairs score 1.000 because they are the same photo filed under two names. 124 of 87M impostor pairs score above 0.5, mostly such label errors. They put a floor of about 1e-6 on the measurable FAR.
- **Bias:** LFW is mostly lighter-skinned adult men in press photos. Accuracy on other groups, children and older people must not be assumed from it.

## Interview Q&A

1. **Q: Walk me through your face recognition pipeline.**
   A: SCRFD finds faces and 5 landmarks. I align each face to ArcFace's 112×112 template with a similarity transform, run a quality gate (size, sharpness, pose, detector score), and only then compute a 512-d ArcFace embedding, normalised to length 1. Matching is cosine similarity against each enrolled person's mean template, with a threshold of 0.33.

2. **Q: Why align faces before embedding?**
   A: The network was trained on aligned crops, with eyes, nose and mouth at fixed positions. Without alignment, rotation and scale changes become "differences" the network must ignore, so genuine scores fall. Alignment uses a similarity transform, so it never distorts the face shape.

3. **Q: What does ArcFace do differently from a normal classifier?**
   A: It normalises features and class weights, so the logit is the cosine of an angle, and it adds an angular margin to the true class during training. Each identity has to be separated by a margin in angle, so embeddings of one person form a tight cone. That is why plain cosine similarity works on new people.

4. **Q: What are TAR and FAR, and which matters more for you?**
   A: FAR is the fraction of different-person pairs accepted; TAR is the fraction of same-person pairs accepted. For a home camera, a false accept means an intruder is treated as family and there is no alert, so I fix FAR low and maximise TAR. A false reject only means an "unknown person" alert for a family member.

5. **Q: Why didn't you use only the official LFW pairs?**
   A: There are only 3000 impostor pairs, so FAR 1e-4 would be 0.3 errors, which cannot be measured. I compared all 13,215 detected images with each other: 87 million impostor pairs. I also kept the official 10-fold accuracy (99.65%) for comparison with papers.

6. **Q: How did you choose 0.33?**
   A: It is the FAR 1e-5 point on LFW all pairs (TAR 0.9987). The FAR 1e-4 point (0.27) has TAR 0.9990, so making FAR ten times lower costs 0.03% TAR. That is a cheap trade when false accepts are the dangerous error. It still has to be re-checked on CCTV images of my own face, because degraded faces score lower.

7. **Q: How did you set the quality gate?**
   A: From experiments, not guesses. I degraded one image of each LFW pair and measured TAR at my threshold. 32 px faces keep TAR at 0.989 while 12 px drops to 0.70; blur σ = 3 drops TAR to 0.962, and its median sharpness is 8.8, below my threshold of 15. Pose limits sit at the edge of what LFW covers, because scores didn't drop inside that range.

8. **Q: How much GPU does this cost?**
   A: Measured with nvidia-smi per process: SCRFD-10G + ArcFace R50 use 566 MB; together with YOLO26m in one process, 754 MB, far under my 5 GB budget. Face detection takes 9.1 ms per image and embedding 4.0 ms per face on the RTX 2000 Ada. One surprise: batching faces in one ArcFace call was slower, because every change of batch size cost ~45 ms in ONNX Runtime's CUDA provider. So I embed one face per call (p95 dropped from 64 to 7.9 ms).

9. **Q: How do you protect the biometric data?**
   A: Embeddings are biometric data. Nothing private is ever on the shared lab PC: the enrolment script refuses to run without `HG_PRIVATE_MACHINE=1`, and the gallery refuses to save inside the repo. The file is chmod 600 under ~/hg-data/private on the home laptop. I developed and evaluated on LFW only, and the tests use random vectors.

10. **Q: What are the weaknesses?**
    A: No liveness check, so a photo can spoof it. Low-resolution and IR faces score lower. LFW is biased and has label errors (124 impostor pairs above 0.5, mostly duplicates or wrong names). The threshold comes from press photos, not CCTV. Next steps: test with my own face on the real door camera, consider AdaFace or MagFace for low-quality faces, and fuse face with body ReID in phase 5 so a person recognised at the door keeps their identity on other cameras.
