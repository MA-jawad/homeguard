# Data requests: a ready-to-send list (for you to do)

Gated datasets that would close a measured gap in HomeGuard. Claude never works around an access process (no
unofficial mirrors of gated data). Send each request from your **college address**; most labs only approve
academic emails. Links checked 2026-11-08. Fill in the `[brackets]`.

Who you are in every email: `[Your name]`, final-year student, `[Department, College, University]`; supervisor
`[Supervisor name, email]` (copy them: it speeds up approval). Project: HomeGuard, an open-source self-hosted home
CCTV system (non-commercial, research and teaching use). Data stays on a university machine, is never redistributed,
and only aggregate results are published.

## Priority order

| # | Dataset | Gap it closes (docs/evidence_map.md) | How to apply | Typical wait |
|---|---|---|---|---|
| 1 | **NTU RGB+D 60 / 120** | No real crouch, fall-variety or kick/push skeletons: crouch recall is unproven on real people, fall recall is ~0.37 | Account + online form: https://rose1.ntu.edu.sg/dataset/actionRecognition/ (Login/Signup, then "Request (Account Required)", accept the Release Agreement) | days-weeks |
| 2 | **RWF-2000** | Fight precision on real CCTV: today 2/2 review items false on unseen footage | No public process now: the repo says the videos are "currently not available" for privacy reasons. Ask the authors (GitHub issue, or the corresponding author's address on the paper, arXiv 1911.05913) | unknown |
| 3 | **UBI-Fights** | Same as RWF-2000: 80 h of real fight / normal CCTV, frame-level labels | Google form: https://docs.google.com/forms/d/e/1FAIpQLSfAkOfiPS3tGy2MFgQAPRMIjRu8L6eBmGiqS-lHqPWSHbJmjA/viewform (from the lab page https://socia-lab.di.ubi.pt/EventDetection; academic, non-commercial; instructions arrive by email, not automatic) | days |
| 4 | **VIRAT Video Dataset (ground, release 2.0)** | Long normal outdoor footage for false alarms per hour beyond MEVA | Click-through "VIRAT Video Dataset Usage Agreement" on https://data.kitware.com/#collection/56f56db28d777f753209ba9f/folder/56f57e748d777f753209bed6 (terms: https://viratdata.org/resources/VIRAT-Video-Data-Set-Protection-Agreement-1-4-11.pdf). Every person with access must agree. Questions: viratdata@public.kitware.com | immediate |
| 5 | **MSMT17** | Multi-camera body re-identification (15 cameras, indoor + outdoor), to check the handover thresholds beyond Market-1501 / MEVID | Sign `RELEASE_AGREEMENT-MSMT17.pdf` (from https://www.pkuvmc.com/dataset/dataset.html) and email it to slzhang.jdl@pku.edu.cn; the link comes back by email | days |
| 6 | **BDD100K** (night subset: ~27k night images with person / car / bike / motorcycle boxes) | Night detection: the largest licence-clear-for-research low-light set; would add road-side night scenes to ExDark + NightOwls | Free account on https://bdd-data.berkeley.edu/ (register, accept the BDD100K licence, then download "100K Images" + "Detection 2020 Labels") | immediate after sign-up |
| 7 | **LLVIP** (15k visible + infrared pairs, night pedestrians from SURVEILLANCE cameras) | The closest public match to a night CCTV camera; also IR night mode | Form on https://bupt-ai-cz.github.io/LLVIP/ (name, email, institution, agree to the terms); the link arrives by email. Non-commercial | days |
| 8 | **Roboflow Universe** CCTV / motorcycle sets | CCTV-angle vehicles and two-wheelers (the user asked for them) | Needs a free Roboflow account: create one, copy the API key into `.env` as `ROBOFLOW_API_KEY=...` (Claude never reads .env; the training script will). Then tell Claude which datasets (each has its own licence, check each is CC BY 4.0 or similar) | immediate |

Not gated, so no email needed (Claude can fetch them when a task needs them): **UCF-Crime** (vandalism, stealing;
https://www.crcv.ucf.edu/projects/real-world/, the site refused connections on 2026-11-01 and 2026-11-08);
**NightOwls** (night pedestrians, direct links on https://www.nightowls-dataset.org/download/, non-commercial, no
redistribution; a better night test than ExDark); **MEVA / MEVID** (in use, CC BY 4.0); **ExDark**, **GMDCSA-24**,
**CAUCAFall** (in use).

Still no public data at all: **climbing a wall or gate**, **crouching at a lock**, **bike theft**: record your own
(docs/recording_guide.md), at home and with consent, never on the lab PC.

## Draft emails

### 1. NTU RGB+D (paste into the form's "purpose" box)
> I am a final-year student at [College, University], building HomeGuard, an open-source, non-commercial home
> security research project supervised by [Supervisor]. I would like to use NTU RGB+D 60/120 skeleton data to evaluate
> and train small temporal models for falls, crouching and fighting from 2D/3D pose. The data will be stored only on a
> university machine, not redistributed, and no derived dataset will be released; publications will cite both NTU
> RGB+D papers and include the required acknowledgement. Thank you.

### 2. RWF-2000 (GitHub issue on mchengny/RWF2000-Video-Database-for-Violence-Detection, or email to the corresponding author)
> Subject: Request for access to RWF-2000 for academic research
>
> Dear Dr. [name],
> I am a final-year student at [College, University] working on HomeGuard, an open-source, non-commercial home CCTV
> research project (supervisor: [name, email]). I would like to evaluate a pose-based fight detector on RWF-2000;
> today it is only tested on small public sets and produces false alarms on real CCTV. I understand the videos were
> withdrawn for privacy reasons. If access is possible under an agreement, I will sign it, keep the data on a
> university machine, not redistribute or modify it, use it for research only, and cite your ICPR paper.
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

## When something arrives

Put it under `~/hg-data/datasets/<name>/` (never in the repo), add its licence to `docs/licenses.md`, and tell Claude
which split is dev and which is test before any number is computed.
