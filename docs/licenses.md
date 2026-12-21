# Licences audit (2026-11-01)

Libraries: from the installed packages' metadata (`importlib.metadata`, versions from `uv.lock`). Models and datasets: from their official pages or repos as I know them. Items marked **verify** should be re-checked against the current official text before any release. This is an engineering audit, not legal advice.

## Libraries

| Package (version) | Licence | Notes |
|---|---|---|
| ultralytics (8.4.192) | **AGPL-3.0** | Detection and pose. Strong copyleft, including network use. Ultralytics sells an Enterprise licence. **The key constraint for this repo.** |
| torch (2.15.0), torchvision (0.29.2) | BSD-3 style (+ bundled permissive) | — |
| nvidia-curand (10.4.4.72), and the CUDA/cuDNN wheels torch pulls in | NVIDIA proprietary (CUDA EULA) | Installed from PyPI as runtime libraries; we don't redistribute them ourselves. |
| tensorrt-cu13 (10.16.1.11) | NVIDIA proprietary (TensorRT SLA) | **Optional extra** (`--extra tensorrt`); the user installs it. |
| openvino (2026.4.1) | Apache-2.0 | Optional extra. Ships optional telemetry (`openvino-telemetry`, opt-in). |
| onnxruntime-gpu (1.31.1) | MIT | — |
| onnx, onnxslim (0.1.98) | Apache-2.0, MIT | — |
| insightface (2.1) | MIT (code) | **The pretrained models are a separate licence (below).** |
| torchreid (1.4.0, git f8cd150) | MIT | Pulls in dev tools (flake8, yapf, isort, tb-nightly): permissive. |
| supervision (0.31.3) | MIT | — |
| trackers (2.6.1) | Apache-2.0 | ByteTrack. |
| trackeval (1.3.0) | MIT | Evaluation only. |
| opencv-python | Apache-2.0 | — |
| imageio-ffmpeg (0.7.0) | BSD-2 (wrapper) | **The bundled ffmpeg binary is GPL** (static build with x264). We run it as a separate process: aggregation, not linking. **verify** for a binary distribution. |
| python-telegram-bot (22.8) | LGPL-3.0 | Used as a library, unmodified: fine for any licence of ours. |
| SQLAlchemy (2.1.6) | MIT | — |
| cryptography (50.0.2) | Apache-2.0 OR BSD-3 | — |
| numpy, scipy, scikit-image, h5py, psutil, python-dotenv | BSD | — |
| pyyaml, gdown | MIT | — |
| yacs, tb-nightly | Apache-2.0 | (torchreid dependencies) |
| MediaMTX (v1.21.2, tool, not a Python dependency) | MIT | Used only for fake test cameras. |
| fastapi (0.150.0), pydantic (2.14.2) | MIT | Dashboard (added 2026-11-03). |
| starlette (1.10.0), uvicorn (0.54.0) | BSD-3-Clause | Dashboard server. |
| nncf (3.4.0) | Apache-2.0 | OpenVINO INT8 quantisation (optional `openvino` extra). |
| huggingface_hub CLI (1.0.1, run with `uvx`, not a project dependency) | Apache-2.0 | Only to download the ExDark copy. |
| mlflow-skinny (3.18.0), pyarrow (26.0.1) | Apache-2.0 | `train` dependency group only (experiment tracking, reading the COCO parquet copy). |

## Models

| Model | Licence / terms | Used for | Release impact |
|---|---|---|---|
| YOLO26 n/s/m (+ pose) weights, Ultralytics | AGPL-3.0 (or Enterprise) | detection, pose | Same as the library. |
| InsightFace buffalo_l / buffalo_s (SCRFD + ArcFace) | **Non-commercial research use only** (InsightFace README) | optional face recognition | **Blocks commercial use.** Optional feature, off by default. |
| OSNet weights (huggingface.co/kaiyangzhou/osnet) | Repo licence MIT, but trained on **MSMT17**, whose terms are research-only via a signed agreement | optional body ReID | **verify** whether the weights inherit MSMT17's terms. Treat as non-commercial. |
| YOLO26 l / x and m / l / x-pose (accuracy batch, 2026-11-10) | AGPL-3.0 (or Enterprise), same as n/s/m | accuracy profile candidates | From Ultralytics' Hugging Face copy; SHA-256 = the LFS ids, in `src/homeguard/models.py`. |
| InsightFace antelopev2 (SCRFD-10G + ArcFace R100 Glint360K) | **Non-commercial research use only** (same terms as buffalo_l) | accuracy-profile face candidate | Optional feature, off by default. |
| Detector / OSNet fine-tuned by us in the accuracy batch | Ours, but trained on CrowdHuman, MOT20, NightOwls, ExDark (non-commercial terms) | accuracy profile | **Non-commercial**; not distributed (weights stay out of Git and the download). |
| Fight GRU (ours, `~/hg-data/weights/actions/fight_gru.pt`) | Ours, but trained on Surveillance Camera Fight (YouTube footage; see below) | fight detection | Don't ship the trained weights in a commercial product without clearing the training data. |

## Datasets (used on the lab PC; none are in the repo)

| Dataset | Terms | Used for | In the repo? |
|---|---|---|---|
| COCO val2017 | Annotations CC BY 4.0; images under Flickr licences (COCO terms of use) | detector benchmark | No (only numbers). |
| MOT17 (MOTChallenge) | **CC BY-NC-SA 3.0** | tracking, events, counting, false alarms | Removed from the tree 2026-12-09 (`docs/images/phase6_mot17_zones.png`, frames with drawn zones); still in the git history. |
| LFW | No formal licence; press photos of public figures, research use | face verification | No images; only an ROC plot (our own numbers). |
| Market-1501 | Research use (authors' terms; no formal open licence) **verify** | body ReID evaluation | Removed from the tree 2026-12-09 (`phase5_market_ranked.png`, `phase5_identity_demo.png`, thumbnails); still in the git history. |
| Surveillance Camera Fight (Akti et al., IPTA 2019) | Repo: MIT. The clips are from YouTube, so the uploaders' copyright applies | fight model training and evaluation | No. |
| ExDark (Loh & Chan, CVIU 2019) | **Annotations: non-commercial academic research only** (ExDark Dataset Research Use Terms v1.0, 2026-10-01). The images keep their third-party rights. Company-sponsored projects need the author's written confirmation. | night detection fine-tune and evaluation (2026-11-03) | No. **Weights fine-tuned on it are non-commercial.** The official Google Drive files were quota-blocked; we used the Hugging Face copy `fuhao7i/ExDark` (original images and file names; its "apache-2.0" tag is not the dataset's licence) with the official split from the GitHub repo. |
| MEVA (Kitware / IARPA DIVA, arXiv 2012.00914) | **CC BY 4.0** (mevadata.org: "All MEVA data is available for use under a CC BY-4.0 license"; the annotation repo's LICENSE says the same); recorded with consent under IRB approval | false alarms per hour, posture labels and rule tuning (dev and test splits, `configs/eval/meva_splits.yaml`); 66 five-minute clips from the public AWS bucket `mevadata-public-01` and annotations from gitlab.kitware.com/meva/meva-data-repo, no account or agreement | No video in the repo. If frames are ever shown: credit "MEVA dataset, Kitware Inc., CC BY 4.0". **README demo (2026-12-19):** frames of G638 and G436 (clips 2018-03-15 14:55 / 15:45) are in the demo video, GIF and stills (`scripts/demo_capture.py`, made in `~/hg-data/demo/`); the credit is burnt into every frame. **In the repo since 2026-12-20** for the README: `docs/images/demo/` (the GIF and two stills; the MP4, committed in ba285a3, left the tree 2026-12-21 for a GitHub release asset, `demo-2026-12-19`, and is still in the git history), with the credit, the licence link and the changes made (resized, overlays added) next to them, as CC BY 4.0 asks. These are the only MEVA frames in the repo. Zones drawn on it: `configs/eval/meva_zones.yaml` (coordinates only). |
| MEVID (Kitware, WACV 2023; annotation layer on MEVA) | **Not stated** on its GitHub page (no LICENSE file). Published by MEVA's owners on MEVA's public bucket `mevadata-public-01/mevid-annotations/`, no account or agreement; mevadata.org says "All MEVA data is available for use under a CC BY-4.0 license" and lists MEVID as an annotation layer on MEVA video. Treated as CC BY 4.0 for EVALUATION ONLY. | multi-camera identity handover test (test split: person crops + actor check-in photos); face embeddings of the actors computed in memory only, never stored | No crops or faces in the repo or in reports. Credit "MEVID, Kitware Inc.". Ask mevadata@kitware.com before any use beyond evaluation. |
| GMDCSA-24 (Alam et al., Data in Brief 2024) | **CC BY 4.0** on Zenodo (record 13354453, checked 2026-11-08); the GitHub repo's LICENSE file says MIT. Both permissive | fall recall on real video (`scripts/recall_suite.py real`): 79 falls + 81 daily activities, 4 actors who consented in the authors' study | Not in the repo. Credit "GMDCSA-24, E. Alam et al., CC BY 4.0" if frames are shown. |
| CAUCAFall (Eraso et al., Data in Brief 2022) | **CC BY 4.0** (Mendeley Data 10.17632/7w7fccy7ky.4, licence field checked 2026-11-08) | fall recall and a crouch proxy (kneel, pick up) on real video: 100 clips, 10 actors, home-like room, day and IR night | Not in the repo. Credit "CAUCAFall, Universidad del Cauca, CC BY 4.0" if frames are shown. **Night demo (2026-12-21):** the 0-lux (infrared) clips of subjects 6 and 8, "Walk" and "Fall forward", are in `~/hg-data/demo/homeguard_night.mp4` (not in the repo, credit burnt in); **not published** (owner's decision 2026-12-21: bright infrared is not the night model's domain, decisions.md); dataset sheet: subjects 6 and 8 "acquired without light, 0 lux". |
| COCO train2017 (3,500-image subset) | Annotations CC BY 4.0; images under Flickr licences (COCO terms of use) | day images in the night fine-tune mix and its validation (2026-11-03) | No. Downloaded one by one from images.cocodataset.org. |
| Surveillance Camera Fight (Aktı et al., 2019) | See the repo's LICENSE (already used in Phase 9) | consistency check of the pose stage (2026-11-03) | No. |
| Surveillance Camera Fight, MOT17 (hard negatives) | see above | fight GRU training | No. |
| COCO train2017 (full, 118,287 images) (2026-11-10) | Annotations CC BY 4.0; images under Flickr licences (COCO terms) | accuracy detector training (all 80 classes) | No. Images taken from the Hugging Face copy `detection-datasets/coco` (parquet holding the original JPEG bytes: its val shard was checked byte-identical to our official val2017, 2,476/2,476) because images.cocodataset.org throttled us to ~20 KB/s. Labels from the official `instances_train2017.json`. |
| CrowdHuman (Megvii, 2018) | **Non-commercial research and education only; do not distribute the images** (crowdhuman.org download page, read 2026-11-10; HF card: CC BY-NC 4.0). No form or account | person detector training (official train) + val/test (official val split in two) | No. From the first author's Hugging Face repo `sshao0516/CrowdHuman` (same file names; the official Google Drive links were quota-blocked), SHA-256 checked. Weights trained on it are non-commercial. |
| MOT20 (MOTChallenge) | **CC BY-NC-SA 3.0** | person detector training (MOT20-01/03/05) and val (MOT20-02) | No. Direct download from motchallenge.net. |
| NightOwls (University of Oxford) | **Non-commercial use only, no redistribution, cite the dataset**; derivative works allowed only as abstract representations (nightowls-dataset.org/download, read 2026-11-10). No registration | night detector training (official training) + val/test (official validation split in two by video) | No. Direct links on thor.robots.ox.ac.uk. Trained weights are non-commercial. |
| RandPerson (Wang et al., ACM MM 2020) | Repo licence Apache-2.0; the dataset's own terms are not stated separately. **Synthetic people** (no real person) | extra ReID training source | No. Google Drive subset (132,145 images) linked from github.com/VideoObjectSearch/RandPerson. |
| HMDB-51 (Kuehne et al., ICCV 2011) | **CC BY 4.0** (official page serre.lab.brown.edu/hmdb51.html, read 2026-11-10) | action-model fine-tune (fall_floor, punch, kick, hit, push, normal actions) | No. Official Google Drive file; the official page also lists the ZIP repack `MichiganNLP/hmdb`. Credit "HMDB51, H. Kuehne et al., CC BY 4.0". |
| UCF-Crime (Sultani et al., CVPR 2018) | **No licence stated by the authors** (crcv.ucf.edu/projects/real-world: only "© CRCV"; checked 2026-11-17). The copy used (Hugging Face `jinmang2/ucf_crime`, not gated) is tagged CC0-1.0 by its uploader, which is not the authors' grant. Real surveillance footage of crimes from YouTube / LiveLeak. | **Evaluation only** (vandalism, stealing, burglary, robbery, fighting, normal; 2026-11-17) | **No.** Not redistributed; no frames in the repo or docs; numbers only. |
| Street Scene (MERL, 2019) | **CC BY-SA 4.0** (Zenodo record 10870472, checked 2026-11-17) | loitering false alarms and recall (2026-11-17) | No frames in the repo; if one is ever shown, CC BY-SA attribution and share-alike apply to that figure. |
| CamNuvem (de Paula et al., Sensors 2022) | **Public-source videos, no licence stated for the data** (the article is CC BY 4.0; the data are "openly available" in the authors' Google Drive folder, checked 2026-11-17). Robbery videos collected from social media; the normal videos carry UCF-Crime's normal-video names (`Normal_Videos_NNN_x264`) but none has the same byte size as our UCF-Crime copy of that number (checked 2026-12-14). | **Evaluation only** (owner, 2026-12-14). Arrived 2026-12-14 as the Drive "videos" folder in 4 zips, merged into `datasets/camnuvem/videos/`; test labels `videos/labels/test.txt` (anomaly start / end as fractions of each of the 49 anomaly test videos). Nothing measured yet: a rule is pre-registered first | **No.** |
| HMDB-51 "climb" and look-alike classes | **CC BY 4.0** (see above) | climbing rule recall on real video (2026-11-17) | No frames shown. |
| LLVIP (Jia et al., ICCV 2021 workshop) | **Academic / non-commercial use only, citation required** (cite Jia et al., "LLVIP: A Visible-infrared Paired Dataset for Low-light Vision", arXiv 2108.10831, as the dataset README asks); access through a form that asks for name, email and institution (bupt-ai-cz.github.io/LLVIP, checked 2026-11-17; terms as recorded by the owner 2026-12-14) | **Used from 2026-12-13** (visible half only, night detector training + its one test, task 4 of batch 2026-12): the owner filled the form and dropped `LLVIP.zip` into `incoming/`. Non-commercial: research / evaluation use in this project. Weights trained on it are not uploaded to the model mirror; whether they may be is the owner's call. From 2026-12-14 the accuracy profiles' night detector (`accuracy_night.pt`) is trained on it | — **Not for publication (checked 2026-12-21):** the dataset's own README (in `datasets/llvip/LLVIP/`) grants no licence, only asks for a citation; the recorded terms are academic / non-commercial use behind an access form. Nothing grants redistribution, so LLVIP frames are not put in public videos or the repo; a side-by-side made for the owner's own viewing is named `*_NOT_FOR_PUBLICATION`. |
| TJU-DHD / TJU-Ped (Pang et al., IEEE TIP 2021) | Repository: MIT (code); **dataset terms not stated**. Files on a OneDrive that answers 403 without a sign-in (checked 2026-11-17) | **Not used** (data_requests.md) | — |
| BDD100K | **BAIR terms: educational, research and not-for-profit use**; download with a registered account, no signed agreement (owner, 2026-12-14). BSD-3-Clause toolkit | Arrived 2026-12-14: the 100k images and a 2,000-frame image zip; 2026-12-19: `bdd100k_info.zip` (GPS + time per video) and `bdd100k_labels.zip` (per-image labels). Used only to test the clock router's day / night decision on val (metrics.md, 2026-12-19); nothing trained on it | No. |
| XD-Violence (Wu et al., ECCV 2020) | **Licence unstated**; partly film and video-game footage, the rest YouTube (checked 2026-11-17; owner 2026-12-14) | Arrived 2026-12-14, partly: only archives / members that pass their CRC check are kept (data_requests.md). Lowest-value source (fights already 5/5 on UCF-Crime): nothing trained or measured on it | No. |
| UBI-Fights | Request form; the project site refused connections on 2026-11-16 | **Not used** (data_requests.md) | — |
| Wall Security Dataset (IEEE DataPort, DOI 10.21227/5w0z-7y48) | **CC BY 4.0**, but downloading needs an IEEE DataPort subscription and login (checked 2026-11-17) | **Not used** (data_requests.md) | — |
| Roboflow Universe climbing sets (e.g. "climb01") | Listed as CC BY 4.0; download needs a Roboflow account / API key; images, not video | Superseded 2026-12-19 by the four rows below (the owner supplied a key) | — |
| Roboflow Universe **climbing-detection** by min tang (`min-tang-ugcdi/climbing-detection`, version 1, 2023-08-10) | **CC BY 4.0** (Roboflow API record and the export's README, 2026-12-19). Attribution: "climbing-detection" by min tang, Roboflow Universe, https://universe.roboflow.com/min-tang-ugcdi/climbing-detection, CC BY 4.0. Many images are stock photos with alamy / getty / shutterstock watermarks: the uploader's CC BY grant may not cover those photographers' rights (**verify** before any redistribution of images or weights) | 512 still images (172 source photos + copies), class climbing. Downloaded 2026-12-19 with the API key from `.env` (training/download_roboflow.py). Training + validation of the still-image climbing-posture classifier (configs/eval/still_image_climb.yaml) | No. |
| Roboflow Universe **Climbing Fence** by Osborne Rowland (`osborne-rowland-r4w5m/climbing-fence`, version 1, 2025-12-23) | **CC BY 4.0** (API record and README, 2026-12-19). Attribution: "Climbing Fence" by Osborne Rowland, Roboflow Universe, https://universe.roboflow.com/osborne-rowland-r4w5m/climbing-fence, CC BY 4.0. Getty-watermarked press photos: same **verify** note | 247 still images (107 source photos x up to 3 copies); classes fence, people-jump-fence, person-climbing-fence (no person-standing in version 1). **Held-out test only**, never trained on | No. |
| Roboflow Universe **攀登识别** ("climbing recognition", `project-gheje/-jprtu`, version 2, 2023-10-27; workspace has no display name) | **CC BY 4.0** (API record and README, 2026-12-19). Attribution: "攀登识别" by Roboflow user project-gheje, Roboflow Universe, https://universe.roboflow.com/project-gheje/-jprtu, CC BY 4.0. Largely the same stock photos as climbing-detection | 86 still images, class 攀登 (climb). Training + validation of the posture classifier (duplicates of test photos removed) | No. |
| Roboflow Universe **Trespasser Detection** by Trespasser Detection (`trespasser-detection/trespasser-detection`, version 7, 2025-01-12) | **CC BY 4.0** (API record and README, 2026-12-19). Attribution: "Trespasser Detection", Roboflow Universe, https://universe.roboflow.com/trespasser-detection/trespasser-detection, CC BY 4.0. Watermarked stock photos (istock etc.) | 657 files (370 source photos, mostly `aug_` copies). **Not trained on** (owner, 2026-12-19): only person-free fence / wall images, as background look-alikes for the recall suite | No. |
| Kaggle **thief detection dataset** by janstylewis7 (`janstylewis7/thief-detection-dataset`, Kaggle id 7001184; an export of Roboflow `jansty-lewis-xtvyi/thief-detection-36pqh` v6, 2025-03-30) | **CC BY-SA 4.0** on Kaggle (dataset metadata, 2026-12-19); the Roboflow README inside the zip says CC BY 4.0. We follow the stricter one, **CC BY-SA 4.0**. Attribution: "thief detection dataset" by janstylewis7, Kaggle, https://www.kaggle.com/datasets/janstylewis7/thief-detection-dataset, CC BY-SA 4.0. **Share-alike:** anything adapted from it that we distribute must carry CC BY-SA 4.0 (or a compatible licence) with attribution; if trained weights count as an adaptation (unsettled), weights trained on it could only be shared under CC BY-SA 4.0, not under the project's AGPL alone or a closed licence. It allows commercial use but the share-alike duty stays. **Provenance warning:** the uploader lists the source as "fragmented YouTube surveillance videos" (Ring doorbell clips, TV news and Inside Edition overlays are visible); the uploader cannot license footage they do not own, so for any **commercial release** treat these frames and any model trained on them as unlicensed unless the original owners agree | 2,364 still images, 640 x 640 (stretched): 2,253 YouTube CCTV / doorbell frames + 111 staged phone photos. Only human_lockunlocking, human_brakingdoor (positives) and human / human in hurry (negatives) are used; gun, weapon, face hiding, car ignored (owner). Downloaded 2026-12-19 with the owner's Kaggle token (kaggle CLI in an isolated env), zip sha256 ec7cb14f... Experiment only (configs/eval/still_image_thief.yaml) | No. Weights trained on it are never distributed (CLAUDE.md), and not without this licence review |
| Roboflow Universe "PIDS_intrusion" (110 images, as named by the owner) | — | **Not found** 2026-12-19: no public project of that name (data_requests.md) | — |
| RWF-2000 | The authors ask that it NOT be redistributed; copies on other sites (incl. Roboflow) are not authorised | **Never use a mirror.** Agreement with the authors only (data_requests.md) | — |
| NTU RGB+D 60 / 120 | Registration and approval at rose1.ntu.edu.sg | **Not used**, agreement only (data_requests.md) | — |
| DukeMTMC-reID | Withdrawn by its authors over privacy | **Not used** | — |
| Hockey Fight (Nievas et al., CAIP 2011) | **No licence stated** (UCLM VisiLab page; the Academic Torrents mirror's terms field is empty; NHL broadcast footage), checked 2026-12-09 | **Not used** (not licence-clear) | — |
| Movies Fight (Nievas et al., 2011) | **No licence stated**; clips from feature films (studio copyright), checked 2026-12-09 | **Not used** | — |
| UCF-Crime TRAINING split (2026-12-09) | as UCF-Crime above: no licence from the authors | **Training of the video models, owner's decision 2026-12-09** (decisions.md): the weights trained on it are not distributed | No. |

## Recommended licence for this repository: **AGPL-3.0-or-later**

- HomeGuard imports Ultralytics (AGPL-3.0) in its core pipeline. Distributing HomeGuard, or offering it over a network, then has to follow AGPL terms anyway, so a permissive licence (MIT/Apache) on our code would be misleading about what users can actually do.
- AGPL also fits the goal: anyone may self-host and modify it, and improvements to a hosted version stay open.
- Our own code is original, so we can re-license it later.

**Alternative, if a permissive licence (Apache-2.0 / MIT) is wanted:**
- replace Ultralytics with Apache-2.0 detectors and pose models (e.g. RT-DETR, RTMDet/RTMPose from OpenMMLab, YOLOX), keeping the same backend layer;
- keep recognition models optional and downloaded by the user under their own terms.

## What blocks a release

**Public, non-commercial open-source release (AGPL repo):**
1. Add a `LICENSE` file (AGPL-3.0) and licence headers or notes. *Not done: your decision.*
2. ~~`docs/images/phase6_mot17_zones.png`~~ **Done 2026-12-09:** replaced by `synthetic_zones.png` (drawn scene). The old file is still in the git history (history not rewritten yet).
3. ~~Market-1501 thumbnails in `docs/images/`~~ **Done 2026-12-09:** replaced by `synthetic_reid_ranked.png` and `synthetic_identity_demo.png` (drawn people). The old files are still in the git history.
3b. **Rewrite the git history before the repo goes public** (not done; owner's call): it still holds `docs/images/phase5_market_ranked.png` and `phase5_identity_demo.png` (Market-1501 people, b200407 / 2d0aff8), `phase6_mot17_zones.png` (MOT17 frames, 3bc02c5; CC BY-NC-SA) and `docs/images/demo/homeguard_demo.mp4` (7.9 MB, ba285a3; redistributable but meant to be a release asset). What it involves: progress.md 2026-12-21.
4. `configs/cameras.yaml` contains the lab phone's private LAN address (`172.16.89.91`). Not a secret, but replace it with an example address.
5. README: state that the InsightFace models are non-commercial and that recognition is optional.

**Commercial use or sale:**
1. Ultralytics: buy an Enterprise licence or replace the detector and pose model.
2. InsightFace models: non-commercial. Replace them (train ArcFace on a commercially licensed dataset) or licence them from InsightFace.
3. OSNet weights trained on MSMT17: treat as non-commercial; retrain on licensed data.
4. Fight model: retrain on data with clear commercial rights.
5. Evaluation datasets (MOT17, Market-1501, LFW, COCO images) may be used for research numbers, not shipped.
6. TensorRT / CUDA: allowed as user-installed runtimes under NVIDIA's terms; check the redistribution clauses before bundling them in a Docker image (**verify**).
7. Privacy law: a commercial or hosted service falls outside India's DPDP domestic exemption. See `docs/decisions.md`.

## Secret scan of the git history (2026-11-01)

- **Method:** `git log --all -p` searched for Telegram bot tokens (`\d{8,10}:[A-Za-z0-9_-]{35}`), private keys, AWS keys, GitHub tokens, Slack tokens, `api_key=...`, filled-in `HG_EMBEDDING_KEY=` / `TELEGRAM_BOT_TOKEN=` / `PASSWORD=` lines, RTSP URLs with credentials, and 44-character Fernet-key-like strings. Plus `git log --all -- .env`, and a list of every committed file with a data, weights or media suffix (`.sqlite .db .npz .pt .pth .engine .onnx .jpg .mp4`).
- **Result: clean.**
  - `.env` was never committed.
  - No databases, weights, exports or photos were ever committed. One clip was: the README demo MP4 (MEVA, CC BY 4.0, ba285a3, 2026-12-20), out of the tree since 2026-12-21, still in the history. Committed images are only the documentation figures in `docs/images/` (see above). Since 2026-12-09 the tree holds only plots and synthetic pictures; three older figures with Market-1501 and MOT17 frames remain in the HISTORY (commits b200407, 2d0aff8, 3bc02c5) until it is rewritten.
  - The only credential-shaped strings are the fake `admin:s3cret` / `pw` URLs in `tests/test_config.py` (URL redaction) and `tests/test_cli.py`.
- **Prevention:** `.env` is git-ignored, Claude is denied reading it (`.claude/settings.json`), `homeguard init` writes camera passwords to `.env` (mode 600) and only `${...}` placeholders to `configs/`, and `homeguard doctor` reports keys as set/missing without printing values.
