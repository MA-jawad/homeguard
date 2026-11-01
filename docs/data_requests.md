# Data requests (for you to do)

Datasets that would help but need an access request, a signed agreement, an account, or are not reachable at the official source. Claude does not work around these (no unofficial mirrors of gated data). Checked 2026-11-01.

| Dataset | What it adds | Access | Status / what to do |
|---|---|---|---|
| **RWF-2000** (Cheng et al., ICPR 2020) | 2000 real surveillance clips, fight / non-fight; the best public fight benchmark for CCTV | The authors require a **signed agreement** emailed to them (see their GitHub repo, "RWF2000-Video-Database-for-Violence-Detection") | Please request it. Unofficial copies exist on Hugging Face; we deliberately do not use them. |
| **UCF-Crime** (Sultani et al., CVPR 2018) | 1900 long CCTV videos, 13 anomaly classes incl. Fighting, Assault, Vandalism, Stealing, Burglary + normal videos | Official download from UCF CRCV (no agreement as far as we know, research use) | The official site (crcv.ucf.edu) did not respond on 2026-11-01. Retry later, or download it yourself (~100 GB) to `~/hg-data/datasets/ucf_crime/`. Needed for the vandalism and stealing evaluation. |
| **Hockey Fight** and **Movies Fight** (Nievas et al., 2011) | 1000 + 200 short fight / non-fight clips (classic benchmarks) | The original host (visilab.etsii.uclm.es) returns 404 | A Hugging Face re-host exists (34data/hockey-fight-videos). It was openly downloadable before, so using it is not bypassing an access process, but its licence is unclear. Confirm you are OK with that for evaluation only. |
| **UR Fall Detection Dataset** (Kwolek & Kepski, 2014) | 70 sequences (30 falls, 40 daily activities) for evaluating the fall rule | Direct download from the University of Rzeszów site, research use | Not tried yet (time). Can be done without a request if the site is up. |
| **Le2i Fall Detection** | Fall videos in home-like rooms | Hosted by the Université de Bourgogne; availability changes | Not tried. |
| **NTU RGB+D 60/120** | Large skeleton action dataset (incl. falling, punching, kicking, pushing) | **Request form + agreement** (ROSE Lab, NTU Singapore) | Please request if you want a stronger pretrained skeleton model. |
| **Kinetics-700** | General actions (incl. "climbing a rope", "punching person") | YouTube links, many dead; downloading YouTube video is against YouTube's terms | Not planned. |
| **Climbing a wall or gate** | — | No public CCTV dataset found | Record your own at home (with consent) for the climbing rule; never on the lab PC. |
| **ExDark** (low-light images) | Night-time detection evaluation | GitHub (cs-chan/Exclusively-Dark-Image-Dataset), BSD-3-Clause code; the images are for research | Can be downloaded without a request; not needed yet. |
