# Data requests: a ready-to-send list (for you to do)

Gated datasets that would close a measured gap in HomeGuard. Claude never works around an access process (no
unofficial mirrors of gated data). Send each request from your **college address**; most labs only approve
academic emails. Links checked 2026-11-08 and again 2026-11-17. Fill in the `[brackets]`.

Who you are in every email: `[Your name]`, final-year student, `[Department, College, University]`; supervisor
`[Supervisor name, email]` (copy them: it speeds up approval). Project: HomeGuard, an open-source self-hosted home
CCTV system (non-commercial, research and teaching use). Data stays on a university machine, is never redistributed,
and only aggregate results are published.

## Drop-in checklist (2026-12-09): download the file, put it in `~/hg-data/datasets/incoming/`, nothing else

A watcher (`training/watch_incoming.py`, started by `training/start_background.py`) checks that folder every 5 minutes,
records the SHA-256, unpacks the file and starts what waits for it. Keep the file name's start as shown.

- [x] **LLVIP** (arrived 2026-12-13 19:09, sha256 b3b55475c093..., unpacked to `~/hg-data/datasets/llvip/`): after the form, the authors' link gives `LLVIP.zip` (visible + infrared + Annotations) -> `~/hg-data/datasets/incoming/LLVIP.zip` (starts the night retrain and the clock-router rule).
- [ ] **Wall Security**: on IEEE DataPort (DOI 10.21227/5w0z-7y48) download the dataset archive and save it as `~/hg-data/datasets/incoming/wall_security.zip`.
- [x] **BDD100K** (2026-12-19: `bdd100k_info.zip` + `bdd100k_labels.zip` arrived (the labels zip holds per-image label files, `100k/<split>/<name>.json`), both whole; the router check ran: metrics.md. Before that, 2026-12-14: what arrived is images only: `BDD100K_images.zip` = the 100k images, `BDD100K_labels.zip` = 2,000 more JPEG frames, no label files. Both unpacked into `datasets/bdd100k/`, every CRC good. **Still needed for the router check:** the two files below; the images are not needed for it): from https://bdd-data.berkeley.edu/ download `bdd100k_info.zip` (GPS + time per video) and `bdd100k_labels_release.zip` (time-of-day labels) -> both into `~/hg-data/datasets/incoming/` as named. Until they arrive the clock-router rule uses its pre-registered fallback (MEVA, day side only).
- [~] **XD-Violence** (2026-12-14, partial; lowest-value source, nothing planned on it): the test annotations are complete (499 lines); train 0001-1004 (1,004 videos) and 2005-2804 (800) passed every CRC; four archives were cut short in the download and only their whole videos were kept: train 1005-2004 4 of 1,000, 2805-3319 15 of 515, 3320-3954 30 of 635, test 49 of 800. Have: 1,853 of 3,954 train videos, 49 of 800 test. **Re-download only if an XD-Violence evaluation is ever wanted, and then only** `XD-Violence_test_videos.zip` (the only part with frame-level labels), into `incoming/` under the same name: the watcher takes a same-named file in again when its size differs. The missing train parts are not needed.
- [x] **CamNuvem** (2026-12-14: the Drive "videos" folder as 4 zips, every CRC good, merged into `datasets/camnuvem/videos/`: 437 + 437 training anomaly / normal, 49 + 49 test anomaly / normal, and the test labels `videos/labels/test.txt` = anomaly start / end as fractions of the video, for all 49 anomaly test videos). Note: 48 of the 49 normal test videos are UCF-Crime's own normal TEST videos re-encoded (same name, duration and 320x240 size), already used for the UCF false-alarm numbers; only the 49 robbery videos (0.97 h) are new evidence.
- [ ] **PIDS_intrusion** (Roboflow, 110 images, named in the owner's climbing batch 2026-12-19): not found. The Universe search pages refuse automated fetches (HTTP 403) and the API has no search; the public "PIDS" projects the API returns are other things (aigutech/pids-buofk: 48 images, public domain, class `intruded`; two about diodes and piping symbols). **Needed:** the project's URL (`universe.roboflow.com/<workspace>/<project>`), then `training/download_roboflow.py` takes it. The climbing batch runs without it.

Only LLVIP has an evaluation pre-registered so far (configs/eval/batch_2026_12.yaml); for the others the watcher only
unpacks and records them, and a rule is written before anything is measured on them.

## Priority order (updated 2026-11-17)

Tried unattended on 2026-11-17 and found to need YOU (an account, a form with your details, an institutional
subscription, or the authors' agreement). Claude does not create accounts, fill forms with your personal details, or
use unofficial mirrors of gated data.

| # | Dataset | Gap it closes (docs/evidence_map.md) | What is needed from you | Typical wait |
|---|---|---|---|---|
| 1 | **LLVIP** (15k visible + infrared pairs, night pedestrians from SURVEILLANCE cameras) | Night: no night CCTV video at all today; the closest public match, incl. IR night mode | Fill the form on https://bupt-ai-cz.github.io/LLVIP/ (name, email, institution; non-commercial). The link arrives by email in seconds. Put the archive in `~/hg-data/datasets/llvip/` | minutes |
| 2 | **Wall Security Dataset** (456 videos, normal vs wall-crossing, day and night, 348 MB, CC BY 4.0) | Climbing: the only public set of people crossing a wall, incl. night | IEEE DataPort subscription. Check whether your college library gives institutional access (log in through it at https://ieee-dataport.org/documents/wall-security-datasetvideos); otherwise an IEEE membership includes it | minutes if the college subscribes |
| 3 | **NTU RGB+D 60 / 120** | Real crouch, fall and fight skeletons | Register at https://rose1.ntu.edu.sg/dataset/actionRecognition/ and submit the request (draft 1 below) | days to weeks |
| 4 | **RWF-2000** | Fight precision on real CCTV | Agreement with the authors ONLY (draft 2). **Do not use any mirror**: the authors ask that it not be redistributed, and copies such as the Roboflow one carry that warning | weeks, uncertain |
| 5 | **UBI-Fights** (80 h, frame-level labels) | Fight recall on real CCTV | The Google form linked from http://socia-lab.di.ubi.pt/EventDetection/ (the site refused connections on 2026-11-16; try again) (draft 3) | days |
| 6 | **TJU-DHD / TJU-Ped** (day and night traffic and campus, high resolution) | Night and day pedestrians from fixed cameras | The OneDrive links in https://github.com/tjubiit/TJU-DHD need a sign-in (403 for anonymous downloads). Open them in your browser and download, or email the maintainer for a direct link (draft 6) | days |
| 7 | **BDD100K** (night subset ~27k images) | Night road-side scenes | Register on the BDD100K site (it did not resolve on 2026-11-17; https://bdd-data.berkeley.edu/) | instant once the site works |
| 8 | **XD-Violence** (test set) | Fight and violence in varied footage | OneDrive answers 403 without a sign-in; Baidu needs a Baidu account. Download in your browser from https://roc-ng.github.io/XD-Violence/ | minutes |
| 9 | **Roboflow Universe** climbing / CCTV sets | Images only (the climbing rule needs video); low value | A free Roboflow account and its API key in `.env` as `ROBOFLOW_API_KEY=...` | minutes |
| 10 | **VIRAT ground 2.0** | More long normal outdoor footage | Click-through agreement on https://data.kitware.com (yours to accept) | instant |
| 11 | **MSMT17** | Multi-camera ReID | Signed agreement by email (draft 5) | weeks |
| 12 | **CamNuvem** (robbery CCTV, 486 + 486 videos) | Robbery / theft recall on real CCTV | The authors' public Google Drive folder (https://drive.google.com/drive/folders/1LA5OYMXG8rmymJaZ-Moji6Ke6YNGuAyF, from the paper's data statement; no licence stated: evaluation only). Not gated, but fetching a Drive folder needs the `gdown` tool, which this machine's permission settings did not allow on 2026-11-17. Download it in your browser into `~/hg-data/datasets/camnuvem/`, or allow `uvx gdown` | minutes |

Reached unattended on 2026-11-17, no request needed: **UCF-Crime** (the Hugging Face copy; no licence stated by the
authors, so evaluation only), **Street Scene** (MERL, Zenodo, CC BY-SA 4.0), **HMDB-51** (already on disk, CC BY 4.0).
CamNuvem is public but could not be fetched here (row 12).

Still no public data at all: **crouching at a lock**, **bike theft at a home**: record your own
(docs/recording_guide.md), at home and with consent, never on the lab PC.

## Draft emails

### 1. NTU RGB+D (register at rose1.ntu.edu.sg first, then paste into the form's "purpose" box)
> I am a final-year student at [College, University], building HomeGuard, an open-source, non-commercial home
> security research project supervised by [Supervisor]. I would like to use NTU RGB+D 60/120 skeleton data to evaluate
> and train small temporal models for falls, crouching, fighting and climbing-like movements from 2D/3D pose. So far
> these alerts are only tested on synthetic figures and public sport videos, never on recorded indoor actions. The data will be stored only on a
> university machine, not redistributed, and no derived dataset will be released; publications will cite both NTU
> RGB+D papers and include the required acknowledgement. Thank you.

### 2. RWF-2000 (GitHub issue on mchengny/RWF2000-Video-Database-for-Violence-Detection, or email to the corresponding author). Agreement only: never a mirror
> Subject: Request for access to RWF-2000 for academic research
>
> Dear Dr. [name],
> I am a final-year student at [College, University] working on HomeGuard, an open-source, non-commercial home CCTV
> research project (supervisor: [name, email]). I would like to evaluate a pose-based fight detector on RWF-2000;
> today it is only tested on small public sets and produces false alarms on real CCTV. I understand the videos were
> withdrawn for privacy reasons, and I have deliberately not used any of the copies that circulate online. If access
> is possible under an agreement, I will sign it, keep the data on a university machine, not redistribute or modify
> it, use it for research only, and cite your ICPR paper. Today the detector is tested on short public clips and on
> unseen campus footage (0 false alerts in 4.75 h), but its precision on real CCTV fights is unknown.
> Kind regards, [Your name], [college email]

### 3. UBI-Fights (form; if it asks for a message)
> Academic, non-commercial use for HomeGuard, an open-source home CCTV research project at [College, University]
> (supervisor [name]). Purpose: measure fight-detection precision and recall on real surveillance video. No
> redistribution or modification; data kept on a university machine; the UBI-Fights paper will be cited.

### 4. VIRAT (no email: accept the agreement on data.kitware.com yourself; only you may use the data unless others also agree)

### 5. MSMT17
> Subject: MSMT17 release agreement, [Your name], [University]
>
> Dear Prof. Zhang,
> Please find attached the signed MSMT17 release agreement. I am a final-year student at [College, University]
> (supervisor: [name, email]) working on HomeGuard, an open-source, non-commercial home CCTV research project. I would
> like to test how reliably body re-identification carries a person's identity between cameras. The data will stay on
> a university machine and will not be redistributed. Thank you for making the dataset available.
> Kind regards, [Your name], [college email]

### 6. TJU-DHD (email to the maintainer listed in the GitHub README)
> Subject: Download link for TJU-DHD / TJU-Ped for academic research
>
> Dear Dr. [name],
> I am a final-year student at [College, University] (supervisor: [name, email]) working on HomeGuard, an open-source,
> non-commercial home CCTV research project. I would like to evaluate night-time pedestrian detection on TJU-Ped-traffic.
> The OneDrive links in the repository ask for a sign-in from outside Tianjin University; would a direct download be
> possible? The data will stay on a university machine, will not be redistributed, and your TIP 2021 paper will be cited.
> Kind regards, [Your name], [college email]

### 7. LLVIP, UBI-Fights (forms): purpose text to paste
> Academic, non-commercial use for HomeGuard, an open-source home CCTV research project at [College, University]
> (supervisor [name]). Purpose: measure [night-time person detection | fight detection] on real surveillance video.
> No redistribution; data kept on a university machine; the dataset paper will be cited.

## When something arrives

Put it under `~/hg-data/datasets/<name>/` (never in the repo), add its licence to `docs/licenses.md`, and tell Claude
which split is dev and which is test before any number is computed.
