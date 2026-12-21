# Progress log

Short status for reading on a phone. Detailed numbers: `docs/metrics.md`; choices: `docs/decisions.md`.

_Last update: 2026-12-21 03:00 (dashboard fixes found while preparing the demos: zones save keeps `view`, drawn lines can count, digest wording)_






## Long jobs: how they run, how to restart them (read this first)

**Restart after a reboot or a crash:** `cd ~/homeguard && uv run --no-sync python training/start_background.py`
(`--status` shows what runs; `--stop queue_actions` stops one queue and its job; `systemctl --user list-units 'homeguard-*'`).
Every job resumes from its last checkpoint and finished jobs are skipped. Never start a long job from a shell: add it to a
queue (`configs/train/queue_*.yaml`).

**What runs them:** each queue is its own `systemd --user` service, `homeguard-<queue>` (`systemd-run`), with its own
control group, no terminal, output appended to `~/hg-data/logs/run_queue_<name>.log`, and restarted by systemd 60 s after a
crash. Linger is on for this user (`loginctl show-user jawad -p Linger` = yes), so the services keep running after a
log-out. Closing Claude Code, the terminal, tmux or VNC, or logging out, does not touch them. A reboot stops them: run the
command above.

**The check (2026-12-09 08:17, lab PC):** `uv run --no-sync python training/check_detached.py`. A stand-in terminal in
its own control group starts a test queue through start_background, then that whole control group gets SIGHUP and then
SIGKILL (what closing a terminal / logging out / systemd-oomd do). Result: parent killed, runner alive with the same pid
(405319), its job still writing (heartbeats 2 before the kill, 7 ten seconds after): **pass**
(`~/hg-data/logs/check_detached_20261209_081755.json`). Control: the old launch (setsid, no unit) under the same kill
stopped writing at once.

**What really killed the queues on 2026-12-09 at 05:47:** not a hang-up (the runners already ran in their own sessions,
`setsid`). The journal says `systemd-oomd killed some process(es) in this unit` for the terminal's
`vte-spawn-....scope` (41.9 GB memory peak); it killed Firefox too. Every queue had been started from that terminal, so it
was inside that control group, and a new session does not leave it. The memory pressure came from three jobs started at
05:36-05:37 next to the detector: the fall trainer reading ~32 GB of cached windows in random order through memory maps,
the frame-store decoder holding whole videos in RAM (20 workers), and an .npz store numpy cannot memory-map. All three
fixed (reads go through `os.pread` and drop their pages again; the decoder streams to disk; 8 decoder workers), and each
queue now sits in its own unit, so a memory kill can take down at most one queue, which systemd then restarts.

**Second memory kill, 2026-12-09 22:12: the detector's own unit.** The journal: `homeguard-queue_detector.service:
systemd-oomd killed 39 process(es) in this unit`. The units did their job (only that queue died; systemd restarted it at
22:13 and it resumed from the epoch-5 checkpoint, so 37 % of epoch 6, ~3.5 h, was lost), but the wrong unit paid. The
pressure started each time the fall scorer (queue_actions) began a new video set with 12 decoders: that unit held 37 GB
of page cache. oomd kills the unit whose memory is being reclaimed fastest, and that was the detector's cached
images. Fixes (commit after b40be86, "Detector protected from systemd-oomd"): (1) the detector's unit is started with `ManagedOOMPreference=avoid`, so oomd
picks another unit first; only the detector, so the next pick is still a memory hog of ours rather than your other
programs. Also applied to the running unit that evening (before the next scoring step started). (2) Video decoding drops its own page cache as it reads
(`video_actions.drop_cache`: same frames, checked on a UCF video, 0 MB left cached instead of the whole file). The
scorer that was running keeps the old code until it ends; the next ones use the new code. Also found: the 08:18 run had
saved the VALIDATION labels under the train cache's name (the val list still started in the train folder then), so this
restart re-scanned the train labels once more (~1 h). Then the val scan overwrote it AGAIN: Ultralytics sorts a list
before naming its cache, so reordering val.txt (commit 5a5f46b) did nothing. Real fix: every day list except train.txt
is now seen through its own folder of links (`make_accuracy_splits.py views`, `<data>/datasets/accuracy_det/views/`):
same image and label files (checked for all 7 lists: same real files, same labels, 7 distinct cache names), own cache.
The good train cache (128,842 labels, hash checked against the current list) was put back right after the val scan overwrote it (22:39:38), so the next
restart (the hand-over to task 2) starts training without a scan.

**Faster disk (asked 2026-12-09): not used.** The home folder and all data are on the spinning HDD (`sda`, HGST, 6.2 MB/s
read warning from Ultralytics). The PC has an NVMe SSD (`nvme0n1`, 954 GB), but it holds Windows (NTFS) and a 440 GB
ext4 partition `nvme0n1p5` that is **not mounted**, not in /etc/fstab and has no label: it may be another user's system.
Mounting it needs root (or a desktop "mount" click) and a decision about whose disk it is, so Claude left it alone. If it
is free to use: mount it (e.g. Files -> Other Locations -> 472 GB volume), tell Claude the mount point, and the detector's
135,949 training + val images (COCO 117k, CrowdHuman 17k, MOT20 1.5k; at most the 52 GB of those three folders) can be
copied there and the detector's data lists pointed at the copy; the
epoch time would then be measured again. Today an epoch of `day_x960_full` takes ~4.1 h of training (64,421 batches at
~4.4 it/s, batch 2, measured 05:27-05:37) plus validation.

## Reading the git log: commits whose message is not the whole story

Pushed history is never rewritten (other clones would break), so the corrections live here and in the later commits.

| Commit | What the log says | What really happened | Where it is put right |
|---|---|---|---|
| `9e4d875` (2026-11-06 13:52) | "Add the false alarm budget: held-out 54 notifications/h down to 1.87 instant/h" | **Mislabelled.** It only holds README and `docs/licenses.md` edits. A script that wrote the budget files failed before `git add`, and the commit went ahead with what was staged. | `9cbc755`, 1.5 min later: the budget itself (metrics, decisions, progress, concepts). |
| `c835684` (2026-11-08 03:24) | "Power-cut simulator (strace replay), guarded after it damaged real model weights" | **Incident, my fault.** At ~03:10 the first, never-committed version of the simulator followed the test folder's link to `~/hg-data/weights` and truncated or deleted the files the system had open: `yolo26s-pose.pt`, `actions/fight_gru_hardneg.pt` and the TensorRT engines. It also broke the fresh-days run going on at that moment (stopped at clip 11; that partial output was thrown away). | Same commit: the simulator only touches files really inside its folder (`inside()` + symlink checks, `tests/test_power_cut_sim.py`). Restored: pose model re-downloaded and bit-identical on a dev clip (6,120 skeletons, 0.0 px difference); fight GRU retrained with its seeded script, identical training results and dev counts; engines rebuilt on first use. Since then the weights' checksums are compared after every simulation. The fresh run was restarted unchanged: results in `60496ad`. No data outside the weights folder was touched; nothing private exists on this PC. |
| `20e040b` (2026-11-08) | "Power cut (simulated): database survives, clips mostly do not" | **Its clip numbers were wrong** ("31-49 % of events keep a clip"). The simulator dropped every file call that strace splits over two lines (common with several threads), so it under-counted losses; with the parser fixed, the same code keeps 0 % in the worst case (67-81 of ~160 events in the typical ext4 case). | `5ef49c3`: parser fixed and tested, before/after re-run with the same simulator (0/157 -> 146/146), correction noted in `docs/metrics.md`. |
| `6a7cd8d` (2026-11-08) | "Fall recall on the held-out set ... 27/76 -> shipped 28/76" | Correct, but the shipped fall model is NOT in the repository or the download (weights stay out of git), so a fresh install uses the rule alone (27/76). | `docs/limitations.md`, start-up log line (`182106f`). |

## More demos 2026-12-21

| # | Clip | Status |
|---|---|---|
| 2 | `homeguard selftest --recall` terminal GIF (`scripts/demo_selftest_gif.py`) | done 02:56: `docs/images/demo/selftest_recall.gif`, 52 KB, 951x623; the real run (12.7 s, exit 0) re-drawn line by line at its own timing; 27 scenarios (26 PASS + 1 known limit), not 19 |
| 0 | Fixes found on the way (decisions.md): zones save kept only zones / lines (dropped `view: eye_level`); drawn lines could not count; digest wording | done 03:00, tests added |
| 1 | Severity routing (MEVA) `scripts/demo_routing.py` | done 03:12: `~/hg-data/demo/homeguard_routing.mp4`, 70 s, 9.5 MB, 1920x1080. Two MEVA cameras (G339 + G638, 2018-03-15 14:55): camera_moved HIGH -> phone at 39 s, bike_moved (shipped as experimental) -> review list at 199 s, 18 LOW -> digest, which the clip ends on. Same three routes in two runs (1 / 1 / 23). Not a measurement |
| 3 | Zone and line drawing (MEVA) `scripts/demo_zones.py` | done 03:18: `~/hg-data/demo/homeguard_zones.mp4`, 53 s, 4.5 MB. Camera starts with nothing drawn; the headless browser draws a zone + a counting line, saves; the first zone event 3 s after the save, no restart. Found on the way: the click plan ran before the first frame (models load ~18 s), now counted from page load |
| 4 | Night model `scripts/demo_night.py` | done 03:12: LLVIP NOT published (its README grants no licence; academic / non-commercial terms; licenses.md). Public clip on CAUCAFall 0-lux infrared (CC BY 4.0): `~/hg-data/demo/homeguard_night.mp4`, 40 s, 4.4 MB. **It shows no gain:** day model finds a person in 390 of 403 frames, night model 388 (the IR frames are bright); the caption says so. Private LLVIP version `homeguard_night_llvip_NOT_FOR_PUBLICATION.mp4` (160 frames: 154 vs 158) |
| 6 | Night clip out of the README (owner: bright infrared is not the model's domain); finding in limitations.md; user-path bug lesson in interview_pack.md + `docs/concepts/demos_2026_12.md` (regression test already there, re-checked: fails without the fix); stale runs `routing_20261221_030204`, `zones_20261221_031311` deleted: 830,418,952 bytes (du), free space +835.5 MB (df) | done 06:22 |
| 5 | README "More demos" section | done 03:21: at the end of the README (142 lines): the selftest GIF inline, three clips with `[YouTube link - to add]` placeholders and their dataset credit, "replayed public footage, not a live camera" |

## README follow-ups 2026-12-21 (done 02:37)

| # | Step | Status |
|---|---|---|
| 1 | Tagline replaced (README, GitHub description); headline names the clean test's run (2026-11-16, `4861033`) and the routing-only bound | done (decisions.md: the bound is stated for that run's models, not for today's build) |
| 2 | Bike theft and camera moved: true positives checked by eye, no recall figure (never counted) | done: README, evidence_map, final_report |
| 3 | About: contact placeholder, the owner's line | done |
| 4 | Mechanical README check | Mermaid parses and renders (mermaid.js 11.17.2 and 13.0.0 in headless Chrome; a deliberately broken block is rejected). 13 relative targets all exist and are tracked. Inlined images: GIF 2,033,206 bytes (2.03 MB, at the ~2 MB limit), PNGs 0.77 and 0.45 MB. **Broken while private:** the release URL returns 404 to unauthenticated AND token requests (github.com web URLs take a browser session, not a token); the same asset via the API with the token: 302 -> 200, 7,904,856 bytes, sha256 equal. The two Actions badges return 404 (private repo). shields.io badges, mevadata.org and creativecommons.org: 200 |

## README rewrite from an external review 2026-12-21

| # | Step | Status |
|---|---|---|
| 1 | GitHub: release `demo-2026-12-19` with the MP4, repo description = tagline, 8 topics | done 02:13: asset uploaded and downloaded back, sha256 equal (54b35882...); the README link works for people with access; repo still private |
| 1b | `crouching_at_door` to the review list (`experimental: true`), as the owner wrote twice | done 02:18 (decisions.md); selftest PASS, tests updated |
| 2-11 | README rewritten (tagline, headline numbers, evidence groups, diagram, highlights, quick start, About); internal parts moved to docs/install.md, development.md, operations.md | done 02:20: 130 lines; reviewer's 4.6 ms (light TensorRT profile) and 3-8 % (older detectors) corrected to the shipped accuracy profile's numbers (decisions.md); About has a contact placeholder for the owner |

## Demo MP4 to a release asset 2026-12-21 (done 01:39)

| Step | Status |
|---|---|
| Remove `docs/images/demo/homeguard_demo.mp4` from the tree, `*.mp4` ignore without exception, README links the release asset | done; GIF and stills unchanged; the file stays in `~/hg-data/demo/` |
| Upload it | done 2026-12-21 02:13 by Claude at the owner's request (section above); was: `gh release create demo-2026-12-19 ~/hg-data/demo/homeguard_demo.mp4 --repo MA-jawad/homeguard --target main --title "README demo video (2026-12-19)" --notes "..."`; the README link is dead until then |
| Rewrite the history (owner's call, not done) | the MP4 (ba285a3) and three figures with Market-1501 / MOT17 frames (`phase5_market_ranked.png`, `phase5_identity_demo.png`, `phase6_mot17_zones.png`) are still in it |

What a rewrite involves (written down, not done):
1. On a fresh mirror clone: `git filter-repo --invert-paths --path docs/images/demo/homeguard_demo.mp4 --path
   docs/images/phase5_market_ranked.png --path docs/images/phase5_identity_demo.png --path
   docs/images/phase6_mot17_zones.png` (git-filter-repo is not installed here; `uvx git-filter-repo` runs it).
2. Every commit from b200407 (2026-11-01) onwards gets a new hash, which is nearly the whole history. The docs cite
   commit hashes as evidence of pre-registration and frozen code (4bb1a7c, 4861033, acf39bc, 370e805 and many more), so
   keep filter-repo's `commit-map` (old -> new) and commit it as a table in the docs, and keep a private archive of
   the old repo. Otherwise "registered before the run" cannot be checked any more.
3. Force-push every branch and tag. The release tag `demo-2026-12-19` points into the old history and would keep the
   old objects reachable, so it has to be moved to the rewritten commit too (filter-repo rewrites local tags; push them
   with `--force`). Every other clone (lab PC, laptop) must be re-cloned, not pulled.
4. GitHub keeps unreachable objects for a while and in cached views. For a repo that was always private, a rewrite
   before going public is usually enough. If certainty is needed, ask GitHub Support to purge them, or publish a
   fresh repo created from the rewritten history.

## README update and headline numbers 2026-12-20

| # | Step | Status |
|---|---|---|
| 1 | README media: alert GIF at the top, still 1 (live) and still 4 (digest + counts), MP4 linked, MEVA CC BY 4.0 credit beside them | done 00:18: files in `docs/images/demo/` (11 MB; the MP4 left the tree 2026-12-21, see above); still 4 re-taken at the digest moment (220.9 s), every total now equals the message; the GIF caption says the shipped bike rule is experimental (the demo used the evaluation rules) |
| 2 | Headline false-alarm numbers rewritten after the fall demotion (final report 4 and 6b, evidence map, limitations, interview pack, README) | done 00:22: clearly false phone alerts Street Scene 38.5 -> 0 / h, UCF normal 6.7 -> 0.83 / h, MEVA 0 -> 0; cost 3 real knock-downs to review; old figures kept as superseded with dates; said plainly that it is a severity-policy change after the retrain failed (decisions.md) |
| 3 | Night recorded as verified (model + router), off by default per camera and why | done 00:22: LLVIP 0.495 -> 0.560 + router 97.88 % vs 97 % (day 99.30 %, night 95.98 %, 139 / 195 misses twilight) in README, final report (6b, parts, gap 2), evidence map, limitations (why off by default), interview pack. No setting changed |

## README demo 2026-12-19 (done 23:20)

The owner cannot stage incidents, so the demo is the real pipeline on public footage, recorded from the dashboard.

| Step | Status |
|---|---|
| Report the fall before/after and the BDD100K router again (owner had not received them) | done: both runs had finished (router 97.88 % >= 97 %, passes; clearly false phone alerts Street Scene 38.5 -> 0 / h, UCF normal 6.7 -> 0.83 / h, MEVA 0 -> 0). Nothing restarted |
| Footage that may be shown | MEVA (CC BY 4.0, consenting actors). Not used: MOT17, Market-1501, UCF-Crime, CamNuvem, HMDB-51, Kaggle thief (decisions.md) |
| Live view with the pipeline's boxes, ids, zones, lines and IN / OUT (`api/live.py`, Live tab) | done, tested (`tests/test_live_view.py`) |
| Dry-run bot log (`logs/bot_dry_run.jsonl`, no chat id) | done, tested |
| `scripts/demo_capture.py`: replay 2 cameras, run the pipeline, record, compose | done: run 23:12-23:16, bike_moved alert at 198.7 s + snapshot + clip, digest at 220.8 s; MP4 7.9 MB / 58.8 s, GIF 2.0 MB, 4 stills in `~/hg-data/demo/` (metrics.md) |
| Add to the README | owner's choice: GIF + stills 1 and 4 + MP4 link, added 2026-12-20 (section above) |

## Follow-ups 2026-12-19: the owner's decisions on the four open items (done 13:02)

Pre-registered first (`configs/eval/batch_2026_12.yaml`: `bdd100k_router_test`, `fall_review_default`; commit 4bb1a7c).

| # | Item | Status |
|---|---|---|
| 1 | BDD100K info + labels: the router's night side, rule (c) >= 97 % on BDD100K val | **done 01:03: PASSES, 97.88 %** (8,987 / 9,182; daytime 99.30 %, night 95.98 %; 818 left out as pre-registered). Most misses are twilight labelled night; the 4 most extreme misses are wrong labels (checked by eye). No setting changed (decisions.md) |
| 2 | Fall: REVIEW on every camera, instant only on cameras marked `view: eye_level` (zones.yaml) | code done; clearly false phone alerts: **Street Scene 38.5 -> 0 / h, UCF-Crime normal 6.7 -> 0.83 / h** (same alerts, falls now review; metrics.md). MEVA 7.67 h: **0 -> 0** (the fall model never fired; the same 10 real instant alerts in both runs; done 13:02). Cost: 3 real knock-downs in fight videos now review. |
| 3 | CamNuvem robbery rule: skipped | done: decisions.md 2026-12-19 (49 robbery videos the only new evidence, its normals are UCF's, the fight model already lists struggles, a rule fitted to one set needs its own split) |
| 4 | UCF-Crime archives deleted | done 2026-12-19 00:36: the 7 zips (95 GB) removed after file counts and bytes matched the extracted folders exactly; the split lists, annotations and `.sha256` records stay (the code reads them). Free on / : 343 GiB -> 438 GiB (BDD100K info still unpacking); after BDD100K (64 GB) unpacked: 380 GiB free (13:07) |
| 5 | Climbing caveat in evidence_map / limitations / final_report | done: 14/30 is HMDB-51 sport climbing, not intrusion; 16 misses all moving-camera (ignored by design); 3/3 fixed-camera found; no intrusion footage tested; review-only |
| 6 | Fight / robbery trade in metrics.md | done: false fight reviews 19.3 -> 2.2 / h cost Robbery137 (3/5 -> 2/5); not tuned back (decisions.md) |

## Kaggle thief photos + Trespasser negatives 2026-12-19 (still images; done 16:30: not shipped)

Pre-registered first: `configs/eval/still_image_thief.yaml` (14:57, before any split or training). Still frames from
YouTube doorbell / CCTV clips (plus 111 staged phone photos), not home CCTV of our own: they cannot measure recall for
the temporal crouch rule, only a single-frame posture cue.

| Step | Status |
|---|---|
| Download Kaggle thief-detection (CC BY-SA 4.0; share-alike + YouTube-provenance warning in licenses.md) | done 14:53: 2,364 images, 123 MB, every CRC good |
| 1 Pre-register split + keep rule (held out: 5 whole scenes, CCTV only) | done (this commit) |
| 2 Train lock / break-in / other crop classifier | done 14:59: split as registered (train 112 lock / 79 break-in crops, val 9 / 65, test 86 / 121 boxes in 5 unseen scenes); yolo26s-cls 0.5 min; thresholds at 2 % val FPR: lock p >= 0.003 (val 8/9), break-in p >= 0.117 (val 0.46) |
| 3 Held-out recall + CCTV false positives per hour | done 16:26: held-out **0/86 lock, 0/121 break-in**; CCTV (14.7 h) lock 27.2 episodes/h (leg test 8.0, limit 10.0), break-in 27.2/h (limit 0.5); 0 real in 60 + 60 firings by eye |
| 4 Ship or not (supplementary cue only, review) | **neither ships** (rules a and b fail for both; c not run). Flag: `crouching_at_door` is still severity high (instant), although the owner wrote "crouch stays review-only": not changed, owner's call |
| 5 Trespasser person-free fence / wall images into the recall suite | done 15:05: 82 upright fence / gate / wall photos (one per source photo, none with a person), climbing 0/82, fall 0/82 |
| 6 evidence_map.md (rejections, shared limitation) | done: thief section, why the rest of Trespasser was rejected, the shared still-image limitation |

## Roboflow climbing batch 2026-12-19 (still images; done 14:55: not shipped)

Pre-registered first: `configs/eval/still_image_climb.yaml` (13:14, before any split or training). These are STILL web
photos (mostly watermarked stock photos at eye level), not home CCTV: they cannot measure recall for the temporal climb
rule or the video model, only a single-frame posture cue.

| Step | Status |
|---|---|
| Download (4 of 5 sets; PIDS_intrusion not found) | done 13:12: climbing-detection 512, Climbing Fence 247, 攀登识别 86, Trespasser 657 files, all CC BY 4.0 (licenses.md). `roboflow` runs in an isolated env (it would replace the project's OpenCV) |
| 1 Pre-register rule + splits (held out: all of Climbing Fence + CCTV-angle frames) | done (this commit) |
| 2 Train the crop classifier | done 13:22: yolo26s-cls, val recall 0.922 at 1.9 % val FPR, 0.9 min |
| 3 Held-out recall + CCTV false positives per hour | done 14:50: held-out recall C 0.444 vs hands-up 0.085 (passes); CCTV hands-up OR C 10.53/h vs 3.67/h, limit 4.59/h (fails); 0 climbs in 60 C firings checked by eye |
| 4 Ship or not (supplementary cue only) | **not shipped** (fails rule b; c not run). Climbing unchanged, review-only |
| 5 Standing-near-fence look-alikes into the recall suite | done 13:30: 67 people, climbing 0/67, fall 0/67 |
| 6 evidence_map.md | done: "Still web photos" section, domain stated (web photos, not home CCTV) |

## Batch 2026-12: long trainings over the vacation (done 2026-12-14, started 2026-12-09)

Pre-registered before any training: `configs/eval/batch_2026_12.yaml` (commit d08ddc6). Live state:
`uv run --no-sync python training/start_background.py --status`; GPU hours / sizes: `docs/metrics.md` (running tally).

**0) What happened to the 2026-11-20 batch: it never started.** No commit, file or log after 2026-11-17 belongs to it.
1. Disable the climbing / theft / vandalism rules: never started -> done now (task 5: experimental, review list only).
2. Fall model with overhead hard negatives: never started -> task 1 of this batch (training queued).
3. Clock-based night router: never started -> done (task 4): code + tests, wired into the accuracy profiles 2026-12-14 with the night model that passed its rule (off until a camera gets a location or schedule).
4. Dataset loaders (LLVIP etc.): never started -> LLVIP loader + split + incoming watcher written (task 4), no data yet.
5. "Where this works and where it does not" section: never started -> done (2026-12-14): `docs/final_report.md` section 6b.
Why: the session that was given that batch ended before it started; nothing was lost, nothing was half-done.

| Task | State (2026-12-14 23:24; rows 2-4 updated, row 1 as at 2026-12-10 11:33) |
|---|---|
| 1 fall + hard negatives | **done, NOT shipped** (22:35, pre-registered rule): fall alarms/h 27.84 -> 3.00 (UCF normal), 96.59 -> 0.00 (Street Scene), 2.22 -> 0.00 (MEVA), but GMDCSA-24 falls 74/76 -> 0/76 and CAUCAFall cross-validation 48/50 -> 43/50 with 44/50 daily activities flagged: it learned the camera, not the fall (metrics.md). Shipped fall model unchanged |
| 2 VideoMAE-large, 4 classes | **done** (2026-12-10 11:23): ships for FIGHT (7/8 test videos, false fight alarms 15.11 -> 2.65/h pooled) and CLIMB (28/30 HMDB test climbs, 0/150 look-alikes, 0 false alarms in 14.7 h); NOT for fall (31/35 vs 34/35). Wired into the accuracy profiles; fight and climb still go to the review list. Pipeline-level re-run queued (pre-registered in batch_2026_12.yaml `pipeline_level`): HMDB climb test, Street Scene, UCF-Crime test with `--tag b202612`, after the detector and its follow-ups (they do not fit on the GPU together next to Ollama) **Pipeline runs (2026-12-14, `--tag b202612`):** HMDB-51 climb TEST through the whole accuracy pipeline 0/30 (2026-11-17) -> **14/30**, look-alikes still 1 false alert in 150 (the same handstand clip, a FALL alert, fall model unchanged); all 16 alerts checked by eye (15 real climbs, 1 handstand). All 16 misses are moving-camera clips (camera-motion veto); Street Scene dev (1.04 h, camera looking down): 40 false fall alerts (33 on 2026-11-17), all checked by eye (people walking, cyclists; nobody fell), no other rule fired. UCF-Crime TEST (19:20-23:18): fight reviews on 6 h of normal CCTV 116 -> **13** (19.3 -> 2.2 / h), fights still 5/5, robbery 3/5 -> 2/5, climbing alerts on normal video 4 -> 0, false falls 38 -> 35, clearly false instant alerts 7.3 -> 6.7 / h; all 148 alerts checked by eye. Details: metrics.md "task 2 follow-up" |
| 3 day detector to 30 epochs | **done, SHIPS** (2026-12-14 12:25, pre-registered rule, on VAL): COCO 4-class 0.5519 -> 0.5670, person (CrowdHuman + MOT20) 0.4652 -> 0.6371 (best epoch 25 of 30). TEST once: COCO val2017 0.5325 -> **0.5663**, CrowdHuman test 0.5132 -> **0.6452**, MOT17 (not in training) 0.4103 -> **0.4807** mAP50-95. `weights/accuracy_day.pt` is now the fine-tune (accuracy profiles). Follow-ups done 12:50 (metrics.md): MOT17 tracking static HOTA 42.5 -> **53.4**, moving 46.1 -> 46.6; line counting 33 -> 34 of 40 crossings, extra 6 -> 4; event replay on held-out MOT17-02 18 -> 17 of 22 found, false 12 -> 10 (within noise: the false ones are mostly re-entries under a new track id, not detection) |
| 4 night | **done, SHIPS** (2026-12-14 18:48, pre-registered rule, run once): LLVIP TEST person mAP50-95 day model 0.4948 -> night model **0.5602** (needed +0.05: +0.065); MOT17 day 0.4807, unchanged by construction (always_day cameras); router MEVA day side 182/183 = 99.89 % (needed 99.5). Night side of the router untested (BDD100K came without its time-of-day / GPS files). Training 12:35-18:43: best val at epoch 2, early stop at 7 of 20. Wired in: `detector_night` in the accuracy profiles, per camera by `configs/night.yaml`; default always_day = no change until a camera gets a location or schedule. Night model by day (information only, 23:23): MOT17 person 0.481 -> 0.429, COCO 4-class 0.567 -> 0.454: a wrongly routed camera loses real accuracy, hence the always_day default |
| 5 housekeeping | done |
| incoming data (2026-12-14) | **Checked and unpacked** (every zip member's CRC-32 checked, only passing files kept; 00:47-01:22 at idle disk priority, detector speed unchanged at 4.4 it/s). BDD100K: 100,000 images + 2,000 frames, **no labels / info files**, so the router check cannot use it (fallback as pre-registered). CamNuvem: 4 parts merged, 973 files, test labels present for all 49 robbery test videos; its 49 normal test videos are UCF-Crime's normal test videos re-encoded. XD-Violence: 2 of 6 archives whole; 4 cut short (the watcher kept their 98 whole videos): 1,853 of 3,954 train and 49 of 800 test videos. The watcher had stopped 00:41-00:47 so it would not unpack unchecked archives; it now verifies, salvages, and re-takes a same-named file of a new size. Nothing is trained or measured on these three until a rule is pre-registered |
| 6 tally + checklist | done (re-run `training/compute_tally.py` as results land) |

**End-of-batch report (2026-12-14 23:29).** All four model questions answered by rules written before training:

| Task | Result | Ships? |
|---|---|---|
| 1 fall + hard negatives | false falls down sharply, but real falls 74/76 -> 0/76 | **no** |
| 2 VideoMAE-large fall / fight / climb | fight and climb pass, fall 31/35 (needed 33); through the pipeline: fight reviews on normal CCTV 19.3 -> 2.2 / h (fights 5/5, robbery 3/5 -> 2/5), climbs 0/30 -> 14/30, falls on cameras looking down unchanged (Street Scene 33 -> 40, UCF normal 38 -> 35) | **fight, climb** |
| 3 day detector, 30 epochs | MOT17 person 0.410 -> 0.481, static tracking HOTA 42.5 -> 53.4; counting 33 -> 34 / 40, events within noise | **yes** |
| 4 night (LLVIP + clock router) | LLVIP test person 0.495 -> 0.560 (+0.065, needed +0.05); router day side 182 / 183; night side untested; off by default | **yes** |
| 5 housekeeping | climbing / bike / vandalism experimental, weights manifest, figures | done |
| 6 tally + checklist | 157.9 GPU job-hours this batch (training 145.8, of which 132.3 in shipped models) | done |
| incoming data | LLVIP used; BDD100K without labels / info; CamNuvem merged, test labels present; XD-Violence partial (1,853 / 3,954 train, 49 / 800 test) | recorded |

Written up: `docs/metrics.md` (every number), `docs/decisions.md`, `docs/concepts/vacation_batch_2026_12.md`
(10 interview Q&As), `docs/final_report.md` (updated, new section 6b), `docs/limitations.md`, `docs/evidence_map.md`,
README status table. Tests: 357 passed. Queues idle (only the incoming watcher runs).

Open, for you to decide: BDD100K's `bdd100k_info.zip` + `bdd100k_labels_release.zip` would test the router's night
side (data_requests.md); the video fall model on cameras looking down is the largest false-alarm source and has no
candidate fix yet; CamNuvem robbery recall needs a rule written first; `ucf_crime/downloads` (95 GB of archives) can
be deleted once you no longer want to re-extract.

Commits of this batch (45 automatic "Training log" commits not listed):
d01f8d8 weights ignored + manifest re-check · d08ddc6 pre-registration · 816b0a8 task 1 / 3 machinery ·
0dbc4ca housekeeping · 0d049c2 task 2 trainer + GPU hand-over · 923b295 night preparation · 543af4f tally + task 2
decision script · c53b21e queues as systemd --user services · 5a5f46b label cache fix · b40be86 task 1 trained ·
e52cd2e detector protected from systemd-oomd · eb2bd94 task 1 done (not shipped) · d1bc719 label caches separate ·
3aa3d1a fight baseline · 5e89c39 / 56c28f1 status · 51826f5 task 2 done · c081ae5 follow-ups queued · 1ec8b3c tally
fix · 1e98c5b LLVIP checked · 0665940 CRC-checking watcher · 1052322 incoming data unpacked · 5aef97d task 3 ships ·
846fe43 tracking · f00120a progress · 28dc6d3 counting + events · d326aa0 night ships · dd15882 / 2b933f9 progress ·
1aab764 Street Scene + concepts draft · b72d52f pipeline runs done + misroute cost · then this report.

## Check 2026-12-09: weights and large files in the repo (done 2026-12-09)
  - [x] `weights/yolo26n.pt` in the repo folder: never tracked, never in any commit (`*.pt` was already ignored); same
    SHA-256 as `~/hg-data/weights/yolo26n.pt`. Ultralytics put it there: its user settings point `weights_dir` and
    `runs_dir` at the repo folder. No removal commit or history rewrite needed.
  - [x] `.gitignore`: `weights/` plus the model files it did not cover (`.pth`, `.pth.tar*`, `.safetensors`, `.ckpt`,
    `.tflite`, OpenVINO folders).
  - [x] Whole history: no model, export, clip or database was ever committed; largest blobs are the 5 figures in
    `docs/images/` (2.2 MB max) and `uv.lock`; only fake test credentials. Still open before a public release (already
    in licenses.md): the Market-1501 thumbnails and the MOT17 figure (CC BY-NC-SA, no attribution yet); they are in the history.
  - [x] `docs/weights_manifest.md` re-checked: 115/115 files unchanged; added the climbing GRU made after the audit;
    size column relabelled MiB.

## Batch 2026-11-17: night routing reopened, real-video evidence for climbing / vandalism / theft / fight (done 2026-11-17)
  - [x] Access and licences checked for every set named (licenses.md, data_requests.md with updated draft emails).
    Reachable unattended: UCF-Crime (Hugging Face copy, no licence from the authors: evaluation only), Street Scene
    (CC BY-SA 4.0), CamNuvem (authors' Drive, no licence: evaluation only), HMDB-51 (on disk). NOT reachable without
    you: LLVIP (form with your details), TJU-DHD and XD-Violence (OneDrive 403 without sign-in), BDD100K (account; site
    down), Wall Security (IEEE DataPort subscription), Roboflow (account), UBI-Fights (form; site down). RWF-2000 and
    NTU RGB+D stay agreement-only; no mirror is used.
  - [x] PRE-REGISTERED before any download or run: `configs/eval/real_video_splits.yaml` (climbing on HMDB-51 with an
    official dev/test split, UCF-Crime, Street Scene, CamNuvem, and the NEW night-routing rule). decisions.md: your
    deliberate override of the 2026-11-15 night rule for a routed setup; HMDB-51 as the climbing source.

  - [x] Night, routed, against the NEW rule: **does not ship.** Night better (NightOwls routed 0.480 vs 0.418, +0.062),
    but the brightness router sends 21.6 % of daytime MEVA camera time to the night model (indoor cameras 33-100 %),
    MOT17 day mAP 0.407 -> 0.378, night frames routed to night 86.9 % (needed 90). Router kept in code, unused.
  - [x] Climbing on REAL video (HMDB-51, pre-registered dev/test): the shipped rule found **0/70 (dev) and 0/30
    (test)** real climbs (same with the veto off), 0-1 climbing false alarms on look-alikes. Skeleton GRU trained on
    dev (pre-registered fallback): CV 38/70, TEST once 18/30 with 5/150 look-alikes flagged, but it alarms in 23 of 34
    normal MEVA dev clips: **not shipped**. A rounding bug in my threshold choice was found and fixed before the test
    (decision unchanged).
  - [x] UCF-Crime TEST, run once (pre-registered; 33 incident + 150 normal videos, 7.19 h; all 246 alerts checked by
    eye): fights 5/5 and robberies 3/5 reach the review list; burglary 0/13, stealing 0/5, vandalism 0/5 by their
    rules (the fight model fires during half of them under the wrong name). On 6 h of normal shop / office / mall
    CCTV: **7.3 clearly false phone alerts an hour** (38 falls from the video fall model, 4 climbs from a camera mounted
    sideways) and 19 false fight reviews an hour. The MEVA false-alarm numbers do not transfer to such cameras;
    README-level claims, limitations and evidence map changed accordingly. Nothing tuned on it.
  - [x] Item 7, budget re-run on the already-seen 92 MEVA clips with what ships (comparison only): 10 instant alerts,
    all real (6 camera moves, 4 bike ride-offs), **0 false** (was 1: the driver, removed by the inside-a-vehicle fix);
    review and digest unchanged.
  - [x] Street Scene downloaded (MD5 equals Zenodo's). Its ground truth has no anomaly types, so the loitering RECALL part
    cannot be measured (dated amendment); only false alarms on the 46 normal training sequences. Zone drawn on Train001
    frame 1 and committed before any run.
  - [x] Street Scene, 46 normal sequences (1.04 h), every event checked by eye: **0 loitering events**; **33 false fall
    alerts** (31.7/h) from the video fall model on a camera looking steeply down at a street. Loitering recall: not
    measurable (no anomaly types in the ground truth).
  - [x] Item 7: evidence_map rows now show real-video recall where it exists (climbing 0/100, vandalism 0/5, stealing
    0/5, fights 5/5, robberies 3/5, ride-offs) and the false alarms on cameras unlike MEVA's; budget re-run on the
    already-seen MEVA split: 0 false instant alerts (was 1).
  - Not done, and why: LLVIP, TJU-DHD, BDD100K, XD-Violence, UBI-Fights, Wall Security, Roboflow sets need an account,
    a form with your details or a subscription; CamNuvem needs `gdown` (blocked here); RWF-2000 / NTU RGB+D are
    agreement-only. So no night retraining on new data was possible; all listed in data_requests.md.
 CamNuvem: public, but fetching a Drive folder needs `gdown`,
    which the permission settings did not allow (data_requests.md).

## Batch 2026-11-16: the clean final test, final report, README (done 2026-11-17)
  - [x] Code FROZEN for the final test in the commit that adds this line (its hash is in the result file and in
    metrics.md). Nothing in src/, configs/ or scripts/ changes until the run has finished. Before the freeze only
    plumbing was added: `eval_long_footage.py --splits-file` (the final list must be named on purpose) and a record of
    the git commit in every result; `download_meva.py --file`. 319 tests pass, `homeguard selftest --recall` PASS.
  - [x] 57 of 57 clips downloaded AFTER the freeze commit `4861033` (sizes equal the registered ones, 8.0 GB); the one
    run started 10:38 with the GPU idle (queue job `final_test_meva`, restartable).
  - [x] Compute and data accounting in metrics.md: 89.2 GPU job hours in the queues (65.9 training, of which 13.0
    produced something that ships; 23.2 evaluation), 152 GB of datasets in 18 sets. `docs/weights_manifest.md`:
    every weight file with its role and SHA-256; 10 of 10 public models match their known hashes; 12 of 12 remaining
    download checksums verify (41 archives were deleted after unpacking); 0 mismatches.
  - [x] THE CLEAN FINAL TEST, run once (2026-11-16 10:38-12:28, code `4861033`, 57 clips, 4.75 h): **0 instant
    alerts, 0 review items**, 33 digest items (6.95/h: 28 driveway, 5 loitering). All 33 checked by eye: 25 true,
    7 borderline (tiny people on a zone's far edge), 1 false (no person visible, part of the zone behind a tree).
    Says nothing about recall (no known event in the clips); the pan-tilt camera did not move that day, so the veto
    and camera-health rules were not exercised. The split is now marked USED (metrics.md, accuracy_splits.yaml).
  - [x] docs/final_report.md (for a reader who has not seen the project: what it does, architecture, hardware per
    number, every headline number with split and date, methodology, rejected experiments, gaps, compute and data).
  - [x] README for a public repo: what it is, "what is proven and what is not" (real-video evidence per alert, stated
    plainly), demo (figure with its MOT17 attribution, a camera-free try-out), hardware table with measured speeds,
    quick start, links to the final report, evidence map and limitations.
  - [x] Evidence map, limitations and interview pack carry the final-test result.
  - [x] Final check (2026-11-17): no queue or HomeGuard process running, no GPU process; leftover queue pid files point
    to finished runners (the launcher checks the command line, so they are harmless); no partial downloads; every
    weight file is in `docs/weights_manifest.md` and none appeared or disappeared since the checksum audit.

## Batch 2026-11-15 (2): your two decisions, then A-E (done 2026-11-16)
  - [x] Decision 1 recorded (decisions.md): the day fine-tune stays unshipped, deliberately; no second attempt now.
  - [x] Decision 2 recorded: run + fast-limb stay in the camera-motion veto; its only measured effect so far is the
    video fall model on the pan-tilt camera.
  - [x] Night chain finished 19:49 (decisions.md, metrics.md): **nothing new ships**, the stock yolo26x@960 stays day
    and night. On val the night-only model gains +0.110 at night but loses 0.214 by day; routed +0.103 / -0.033;
    mixed +0.050 / -0.0146 (limit -0.01: missed by 0.0046). Clean NightOwls test, seen once after the decision:
    day model 0.418, night-only 0.532, mixed 0.517, routed 0.507. Fourth night attempt stopped by the day guard.
  - [x] A: ONE end-to-end run of the complete accuracy pipeline over MEVA test + fresh (92 clips, 7.67 h; 2026-11-15
    18:41 to 2026-11-16 01:02; already seen, comparison only; code before the step-C fixes): 11 instant alerts
    (1.43/h) = 6 real camera moves + 4 real bike ride-offs + **1 false** (the driver seen through a windscreen):
    **0.13 false instant alerts per hour**; 0 fall alerts; 1 false fight review item; digest 27.5/h. The earlier
    summed figure had the same counts and is marked SUPERSEDED in metrics.md, still visible.
  - [x] B: clean final MEVA test set registered BEFORE download: `configs/eval/meva_final_split.yaml`, 57 clips,
    4.75 h, 2018-03-05 (56) + 2018-03-14 (1: that day has a single file), 14 zoned cameras, four clips per camera,
    from bucket file names and sizes only. Not downloaded (0 files on disk), not run. Its own file so no script can
    reach it by a split name; `tests/test_meva_final_split.py`. Dated amendment in accuracy_splits.yaml.
  - [x] C: both false alerts fixed on new evidence, not on the clips that showed them (metrics.md, decisions.md).
    New cases in the recall suite: synthetic `arms_up_legs_hidden`, `stand_up_and_stretch`, `hit_parked_car`
    (vandalism event), `driver_in_moving_car`, `passenger_waving_in_parked_car`; semi-synthetic from real dev
    skeletons and real dev car tracks: arms up with legs hidden, hitting a parked car, a person in a moving / parked
    car. With the OLD rules the look-alikes fired 20/20, 20/20, 20/20, 28/28, 13/25, 30/30; with the new rules 0
    everywhere. Events unchanged: synthetic climb 17/20, semi climb 27/30, vandalism 20/20 and 23/30. Rules:
    climbing also needs the hips to rise (> 0.2 of the tallest box; 0.3 lost one of 30 climbs); a person surrounded
    by a car / truck / bus box is left out of every skeleton rule. Dev replay: accuracy models' instant alerts 1 -> 0.
    Dev has no real driver example (0.01 % of person boxes are "surrounded", and those are people behind cars).
    Selftest plays the new cases and the vandalism rule: PASS. 3 new unit tests.
  - [x] D: `homeguard selftest --recall` PASS (27 rows, incl. the 5 new scenarios and the vandalism rule) and the whole
    recall suite for the light models and for the accuracy profile's models (x@960 + x-pose), new rules (metrics.md).
    Accuracy models: fall RULE on real falls 7 -> 13 of 50 (dev) and 27 -> 31 of 76 (seen test), 0/131 false; semi
    climb 25/30 (27/30 light; the old feet-only rule also gives 25/30 there), vandalism event 25/30, every look-alike
    0. One fault in my new semi-synthetic look-alike found and fixed (it fired 1/28 with the accuracy skeletons
    because one source track already had hidden legs; now only frames with visible ankles are used: 0/28).
  - [x] E: evidence_map.md (new "What ships" table with every decision and why, the measured headline number, updated
    rule rows), limitations.md and the interview pack updated: day-detector decision, night decision, the end-to-end
    number, the veto scope and its one measured effect, and that climbing, crouching at a lock and vandalism have NO
    real-video recall evidence. CLAUDE.md status updated.
  - Also: the RandPerson ReID run finished (val mAP 0.841 on the Market val ids; the Market-only fine-tune had 0.946,
    the public weights 0.711). Not tested on MEVID (that test was already used once) and not shipped.
  - Left open, on purpose: the clean final MEVA set is not downloaded and not run; the two rule fixes are not
    re-measured on the used-up test clips; no night CCTV video exists in any of the data.

## Batch 2026-11-15: day detector budget, night models, camera-motion veto (in progress)
New instructions (2026-11-14 evening): cap the day fine-tune, move on to the night models, add a camera-motion veto.
  - [x] Day fine-tune capped (your compute-budget decision, decisions.md + dated amendment in accuracy_splits.yaml):
    8 epochs in total / 24 h / patience 3, enforced by `budget:` in the training yaml (`budget_reached`, tested; the
    job was restarted during its label scan, so nothing was lost). Epoch 4: val mAP50-95 **0.5706** < epoch 1 (0.5750)
    -> stopped by patience at 01:36 after 4 epochs. best.pt = epoch 1.
  - [x] Slip in my new code, corrected: Ultralytics calls the epoch callback once more after its final re-validation
    of best.pt; the job logged that as "epoch 5" (training log row "running 5/30", one MLflow point at step 5 with the
    epoch-1 weights' numbers, and "4 epochs" instead of 3 in the stop reason). The callback now ignores that call; the
    reason text in the DONE file and training_log.md was corrected by hand. results.csv was never affected.

  - [x] Ship decision on val (pre-registered rule, `decide_day.py`, 01:47): **stock yolo26x@960 stays.** Fine-tune:
    people on CrowdHuman + MOT20 val 0.4652 -> 0.5891 (+0.124, needed +0.02) but COCO part 0.5519 -> 0.5458 (-0.0061,
    limit -0.005): fails by 0.0011. Test sets scored once afterwards, not acted on (`training/test_day.py`): COCO
    -0.003, CrowdHuman +0.096, MOT17 +0.063. Your call whether to ship it as a written exception or pre-register a
    second attempt (decisions.md). yolo26m@640 reference rows in metrics.md.
  - [x] Tracking / counting / events with the shipped detector (side queue): identical to the stock x@960 rows
    (HOTA 42.5 / 46.1, crossings 33/40, held-out events 18/22 with 12 false), as they must be: the shipped weights
    are byte-identical to stock. MEVA budget with the accuracy models: cache running.
  - [ ] Night: data step done 02:16 (pseudo-labels on NightOwls); `night_x960` training since 02:16, ~50 min per
    epoch next to the MEVA cache job, val 0.5025 at epoch 5 and still rising; then `mixed_x960`, the val choice and
    the one test, all chained.

  - [x] Camera-motion veto, code (`vision/camera_motion.py`, `pipeline.guarded_actions`, on by default,
    `motion_veto*` in pipeline.yaml): per camera, phase correlation on a 160x90 copy gives the picture's global shift;
    "moving" = speed >= 0.15 diagonals/s for 2 samples in a row AND the shift explains the change in at least half of
    a 4x3 grid of cells; while moving the skeleton and video-model histories are cleared, and fall / fight / climb /
    crouch / run / fast-limb observations are held back until 3 s after. 13 tests. Two things found on the way:
    (1) OpenCV's phaseCorrelate multiplies its inputs by the window IN PLACE, which corrupted the stored previous
    picture in my first version (fixed, regression test); (2) the first version would have vetoed 4 of 79 real
    GMDCSA-24 falls: a person falling close to the camera in a plain room reads as a global shift. The grid check
    was added for that and its threshold chosen on dev only; GMDCSA-24 then shows 0 of 160 clips with camera motion.
  - [x] Cached evaluations now apply the same veto: caches stay veto-free, `scripts/meva_motion.py` writes each
    clip's moving times, `homeguard.replay.replay(moving=...)` gates like the live pipeline (test). The accuracy
    cache job had an early veto version switched on while I was still writing it (my working tree is what the
    queue runs): it only ever fired on the pan-tilt camera, and those 7 clips are rebuilt by a queue job.
  - [x] Veto numbers (metrics.md): dev: 0 moving moments on MOT17 static, 2.83 h of fixed MEVA dev cameras and 100
    CAUCAFall clips; simulated pans measured exactly from 0.07 to 2.2 diagonals/s. One run on the already-seen sets:
    never active on 160 GMDCSA-24 clips or 85 fixed-camera MEVA clips (7.08 h); active 16 % of the time on the
    patrolling pan-tilt camera G339. Live code path with the real video models on G339: fall firings 14 -> 0, fight
    2 -> 2 (those come ~7 s after the camera stopped: my earlier "4 of 6 were camera movement" was 2 of 6).
  - [x] Night evaluator dry run: its own mAP equals Ultralytics' val on 4,654 images (0.5519 vs 0.5519), so its
    built-in consistency check will not stop the unattended chain.
  - [x] MEVA with the accuracy models (x@960 + x-pose) and the veto, rule replay (side queue finished 11:09; the 7
    pan-tilt clips were rebuilt veto-free first). Instant alerts, every one checked by eye: test 5 in 2.67 h = 4 REAL
    bike ride-offs (the light profile found 1) + 1 false vandalism (a driver seen through a windscreen); dev 1 false
    climbing (raised arms); fresh 0 in 5 h. The veto changes nothing at rule level on these splits; its effect is on
    the video fall model. Baseline rows re-run the same day. metrics.md, evidence_map, limitations, interview pack.
  - [ ] Still to come, chained: `night_x960` (epoch 11 of 20, best val 0.5367 at epoch 7; it stops when the best is 5
    epochs back), `mixed_x960`, the night val choice and the one test; then the night rows of the ship table.
    Not done and not queued: one end-to-end run of the whole accuracy pipeline (video models + veto + camera health)
    over the MEVA clips; the budget above is a sum of parts measured separately.

## Batch 2026-11-14: audit after the shutdown, trainings resumed (in progress)
  - [x] Audit: the PC was shut down 2026-11-11 09:04 (orderly, system log) and was off most of Nov 11-14; not a tmux
    death. Repo clean and pushed, 284 tests pass, no corrupt checkpoint (zip CRC), no partial download, 813 GB free.
    Lost: ~1 h of detector epoch 3; `osnet_ain_market_rp` at epoch 3/30 with no checkpoint (it saved every 5th epoch).
  - [x] Tooling: `training/start_background.py` starts every queue in its own session (like `setsid`), pid file against
    double starts, `--status`; run it again after a reboot. `train_detector.py`: batch chosen from the free VRAM at
    each (re)start, `last_ok.pt` safe copy after every epoch (used if `last.pt` is cut), one plain line every 5 min in
    `~/hg-data/logs/progress_<name>.log`. OSNet now checkpoints every epoch. `tests/test_train_tools.py` (6).
  - [ ] `day_x960` resumed 16:45 from epoch 2 at **batch 2** (5.9 GB; batch 4 needs 10.4 GB and another project's
    Ollama loads a 6.9 GB model on the same GPU, so 7 GB stay reserved: decisions.md). Measured 4.4 it/s = about
    4.1 h per epoch plus val, so 27 more epochs are ~5 days, or ~17 h if early stopping ends it at epoch 7 (best so
    far is epoch 1). Then, chained automatically: decide_day, night prep, night_x960, mixed_x960, night val choice +
    one test (queue_detector); tracking, counting, event replay and the MEVA budget with the shipped detector
    (queue_side); the RandPerson ReID run last (queue_actions).
  - [x] Bug in my own new code: the 5-minute progress line read Ultralytics' running losses as a list (they are a
    dict), so `progress_day_x960.log` stayed empty for the first 3 h (the warning was in the job log; training was
    not affected). Fixed + test; takes effect when the job restarts at the next epoch boundary.
  - [x] One test failed in the full run made right after the restart, and commit `273fd4c` was pushed anyway (my
    command checked the wrong exit status). The test (`test_spool_frames_are_fsynced_within_about_a_second`) had a
    race: it stopped waiting once the frame FILE was synced, then asserted the FOLDER sync that follows a moment
    later. Now it waits for both (10 s limit). 292 pass, also while the training is reading the disk.
  - [x] Video models per split, incl. the fresh days (run 2026-11-11, never written up): fight 2 alarms / 5 h (0.4/h,
    the same as the GRU there), fall 2 / 5 h. All 4 checked by eye: fight = people in a narrow stairwell; fall = the
    pan-tilt camera swinging, nobody in view (light detector: a person in 0 of 55 frames around each, so the pipeline,
    which needs a person in view, would probably not alert; not measured end to end). 4 of the 6 false firings on
    MEVA test + fresh are camera motion: new limitation, no veto built. metrics.md, evidence_map, limitations,
    interview pack updated. No video test is left to run.
  - [x] Checked the steps that will run unattended later: night data complete (ExDark 12-class 3,000 / 1,800 / 2,563,
    NightOwls 13,356 / 1,602 / 2,106, people labels only so far). Found and fixed: the pseudo-label step appended
    boxes, so a run cut by a shutdown and repeated would have doubled them; it now replaces them (test). Known cost,
    not fixed: every restart of `day_x960` rescans all labels for ~21 min (its train and val lists share one
    Ultralytics cache file); the val list is not reordered in the middle of a run.
  - [x] Counting and event replay with the STOCK yolo26x@960 (model set `accuracy_stock`; baseline re-run the same
    day): crossings found 31/40 -> 33/40; events recall 79 -> 87 % / precision 75 -> 79 % on the tuned sequences, but
    86 -> 82 % / 61 -> 60 % on held-out MOT17-02. This is the baseline the fine-tuned detector must beat, and what
    ships if it is rejected. It also proved both scripts run with a non-default model set before the unattended jobs.
  - [x] `docs/concepts/accuracy_batch.md`: section "Long trainings that survive a shutdown" + 4 interview Q&As
    (sessions and setsid, atomic checkpoint copy, batch size vs free VRAM, idempotent steps). CLAUDE.md status updated.
  - [x] Hazard closed: a job that failed on all 4 attempts was skipped and the next step ran anyway, so the ship
    decision could have been made on a half-trained detector. Every step of the detector chain now waits for the
    done marker of the step before it, and `decide_day.py` refuses to run without the training's DONE file (test).
  - [x] Epoch 3 done 21:14 (4.1 h at batch 2): val mAP50-95 **0.5605** (epoch 1: 0.5750, epoch 2: 0.5691): three
    epochs, each lower; early stopping ends the run after epoch 7 if nothing beats epoch 1. Job restarted once at
    that boundary (planned) to load the fixed progress code; the queue runner too, for the new retry count. Found
    then: the training log's "Best so far" only counted epochs since the last restart (it said 0.5605 @ ep 3); it
    now reads the whole results.csv (test). The row is right again from epoch 4 on.
  - [ ] Waiting for the trainings: ship decision for the day detector (rule on val, `training/decide_day.py`), the
    night candidates, tracking / counting / event replay / MEVA budget with the new detector, then the final
    evidence_map, limitations and interview pack rows for them.

## Batch 2026-11-10: accuracy first (in progress)
New priority from you: accuracy over speed, an `accuracy` profile on a good GPU, long trainings allowed. Long jobs write
their own rows to `docs/training_log.md` (committed by the job after every epoch), so a shutdown never loses a result.
  - [x] Splits and ship rules PRE-REGISTERED before any training: `configs/eval/accuracy_splits.yaml` (detector day,
    night, router, pose, ReID, actions, MEVA). The ExDark test split and the MEVA test/fresh days are marked "already seen";
    the clean night test is a NightOwls half nobody has looked at; MEVA days from 2018-03-14 not yet used stay untouched.
  - [x] Downloads started (resumable, SHA-256 recorded, `training/fetch.py`): COCO train2017 (18 GB), CrowdHuman (from the
    first author's Hugging Face copy; the official Google Drive links were quota-blocked), MOT20, NightOwls (185 GB),
    InsightFace antelopev2, RandPerson (synthetic ReID). Gated, so NOT used: BDD100K, LLVIP, Roboflow Universe (account key):
    added to data_requests.md.
  - [x] Tooling: `training/train_detector.py` (resume from last.pt, one MLflow run per job across resumes, per-epoch log),
    `training/run_queue.py` (one GPU job after another, retries = resumes), MOT17 detection test set
    (`training/prepare_mot17_det.py`, 533 frames), detector sweep over sizes x input sizes (`scripts/benchmark_detect.py --imgsz ... --mot17`).
    MLflow (`mlflow-skinny`, group `train`); uv needed torchreid's static metadata declared to re-lock.
  - [x] Stock detector sweep (m/l/x x 640/960/1280, FP16, metrics.md): COCO 4-class best x@640 0.563 (today's m@640 0.527);
    MOT17 person best x@1280 0.423 (m@640 0.365). Larger input hurts COCO, helps MOT17. Chosen to fine-tune: yolo26x@960.
  - [x] Pose sweep (COCO val keypoints, OKS mAP50-95): s 0.627, m 0.685, l 0.700, x 0.714 (11.0 ms, 464 MB).
  - [x] Data routes that worked: COCO train from the HF parquet copy (original JPEG bytes, val shard byte-identical
    2,476/2,476) because images.cocodataset.org gave ~20 KB/s; NightOwls read frame by frame out of the remote zips
    (server ~0.3 MB/s total) with a dated pre-registered frame rule; CrowdHuman/HMDB-51 from HF copies (Drive quota).
  - [x] OSNet-AIN fine-tuned on Market-1501 train (minus 10 % of ids held out as val): val Rank-1 0.864 -> 0.980, mAP
    0.711 -> 0.946 (best epoch 75 of 80, 2.3 h, GPU shared). In-domain now; the test (Market query/gallery, MEVID) is queued.
  - [x] Face: antelopev2 (R100) ties buffalo_l on clean LFW but is worse on small/blurred faces at equal FAR; buffalo_l stays.
  - [x] Video actions Stage A (dev): frozen VideoMAE fight F1 0.835 vs GRU 0.687 at 0 alarms/h on MEVA dev; every frozen
    fall head fires 50-90/h on outdoor CCTV. Stage B (fine-tune with MEVA negatives, +/- HMDB-51) queued.
  - [x] OSNet test once: Market (in-domain now) 43.3 -> 77.4 mAP, but MEVID wrong names 0.1 -> 1.2 % and strangers named
    0.6 -> 4.4 %: NOT shipped (pre-registered rule), public MSMT17 weights stay.
  - [x] Pose: x-pose +0.087 OKS; dev falls 7 -> 8/50, kneel alert 0 -> 1/10, fight GRU reviews +40 % (trained on s-pose).
  - [x] Video actions Stage B (dev, pre-registered rule): VideoMAE fine-tuned + HMDB-51 wins fight (F1 0.844, 0 alarms/h
    MEVA dev) and fall (48/50, 0 alarms/h MEVA dev; 4/50 daily activities flagged). ONE test: fight false reviews
    14.2 -> 0.75/h on MEVA test; falls GMDCSA-24 28/76 -> 74/76 but 9/81 daily activities flagged (was 0). Shipped in the
    new `accuracy` / `accuracy_cuda` profiles with the rule/GRU as fallback (`vision/video_actions.py`, tests).
  - [x] Bug found and fixed: the window cache cut dotted clip names (CAUCAFall clips overwrote each other); rebuilt
    before any Stage B result. Detector epoch logging crashed after epoch 1 (val 0.575); last.pt kept, resumed.
  - [ ] Day detector training (yolo26x@960, batch 4, ~10 GB) since 16:20: ~6.4 h/epoch while one small job shares the GPU,
    up to 30 epochs with early stop. A first start at 15:15 fell back to batch 2 (out of memory next to four jobs) and
    was stopped before its first epoch. GPU rule now: detector + at most one small job. Live rows: `docs/training_log.md`.

## Batch 2026-11-08 (4): night attempt 3, platforms, multi-camera identity, robustness, data requests
  - [x] 2a Install check per platform with uv's resolver (`uv pip compile --python-platform`, the locked requirements): Windows x86_64 resolves; **macOS could not install at all** (nvidia-curand and onnxruntime-gpu have no macOS wheels; torch 2.15 needs macOS 14+); Linux aarch64 needs glibc >= 2.34 (onnxruntime-gpu). Fixed: both GPU-only packages are skipped on macOS, CPU onnxruntime used there; macOS 14 arm64 now resolves (107 packages). Linux environment unchanged. Not run on a Mac.
  - [x] 2b `cpu` extra (CPU-only PyTorch from PyTorch's index; conflicts with tensorrt, so the dev command is now `uv sync --extra tensorrt --extra openvino`). Found in the CPU fresh clone: a plain `uv run` after `uv sync --extra cpu` re-syncs and swaps the CUDA build back in ("Uninstalled 2, Installed 21"); README now says `uv run --no-sync` or activate .venv. Dockerfile (CPU / NVIDIA via build arg) + docker/compose.yaml (host network, configs bind-mounted, hg-data volume, .env read-only) + .dockerignore; NOT built here: no root, and AppArmor blocks unprivileged user namespaces (rootless Docker/Podman impossible; downloading proot/crane was refused by the permission system). .github/workflows/docker.yml builds the CPU image and runs doctor/selftest/models in it on GitHub (result visible to you only). docs/windows.md: Windows steps, UNTESTED, with the expected failure points (C++ build tools for torchreid; PyPI's Windows torch is CPU-only, 127 MB wheel).
  - [x] 2c CPU fresh clone (empty HOME, GPU hidden, `uv sync --extra cpu --extra openvino`, then the activated venv): torch 2.15.0+cpu, doctor 3 s (cpu_openvino), selftest 11 s PASS, models 5 s. But the uv cache was 7.7 GB: torchreid's build step pulled CUDA torch from PyPI. Fixed with `match-runtime` for torch/torchvision in its build dependencies: same install 441 s / 7.7 GB -> 101 s / 2.6 GB (bandwidth shared with a dataset download, so times are rough). MEVID added to licenses.md (no licence stated; evaluation only).
  - [x] 2d First run per profile in fresh clones (one 30 fps camera, 90 s, twice): TensorRT first start 458 s (engine builds 208 + 217 s), then 5 s, 30 fps, p95 15 ms; CUDA 6 s, 30 fps, p95 22 ms; CPU/OpenVINO (GPU hidden) 12 s first, 5 s later, 10 fps (its frame-skip maximum), p95 17-20 ms, ~280 % CPU. Table in metrics.md.
  - [x] 1 Night attempt 3, all REJECTED by the pre-set rule: (a) head only: day val -0.034 after epoch 1, stopped, no test run; (b) 5 epochs + early stop: day val -0.100 after epoch 1, stopped; (c) try-2 model routed by brightness (grey < 89, chosen on val): night 0.431 -> 0.536, day 0.526 -> 0.515 (-0.011, limit 0.01). Costs of (c): +54 MiB VRAM, same 5.1 ms/frame, router 1.3 ms. Default detector unchanged; not re-tuned on test.
  - [x] 3 Identity handover on MEVID (pre-registered, nothing tuned, recognition on): face at the door names 29 % of door tracks (0.9 % wrong; 52/54 enrolled from check-in photos, in memory only). Body handover given a named door track, household of 4: 16 % correct, 0.1 % wrong, 84 % no name, median 4.9 s to the name; strangers given a family name 0.6 %. Crowded (~50 enrolled): 14 % / 4.2 % wrong. End to end ~5 % of appearances carry the name: identity handover is conservative, rarely wrong, mostly silent. A harness bug (check-in names -F/-f) made the first face run enrol nobody; fixed and re-run.
  - [x] 4 Robustness sweep (scripts/robustness_sweep.py, MOT17 static, nothing tuned): an object over a counting line is the worst case (totals 38 -> 22 of 40, crossings found 0.78 -> 0.40); camera rotated 5 deg: crossings 0.63, events correct 49 -> 41; rain/noise: ID switches 94 -> 162; low light: recall 0.62 -> 0.56; 640 px stream: nearly free. Table in metrics.md.
  - [x] 5 docs/data_requests.md rewritten as a ready-to-send list: NTU RGB+D (form), RWF-2000 (videos withdrawn for privacy: ask the authors), UBI-Fights (form), VIRAT (click-through on data.kitware.com), MSMT17 (signed agreement by email), each with its URL, the gap it closes and a draft email; not-gated sets listed separately (UCF-Crime, NightOwls).

## Batch 2026-11-08 (3): ready for a stranger
  - [x] 1a Fresh clone (new HOME, no ~/hg-data, empty uv cache), README only: `uv sync` 341 s (6.9 GB download), doctor 4 s, selftest 11 s PASS. Found: (i) after `init` every zone rule still watched the example camera `replay`, so driveway/gate/porch/bike/crouch could never fire while doctor said "All good"; (ii) a GitHub 504 on yolo26s-pose.pt ended `run` in a 60-line traceback; (iii) init crashed on end of input. Fixed: init points the example rules at the new cameras and copies the example shapes as marked placeholders; doctor lists every rule that cannot fire; `homeguard models` pre-fetches with resume + 5 retries, and `run` stops with one line on failure. tests/test_setup_check.py (9).
  - [x] 1b Second pass on the fresh clone: `selftest --recall` crashed right after init (fixed: its copy keeps only the tested rules); GitHub kept answering 504 for > 30 min, so models now also come from Ultralytics' Hugging Face copy, SHA-256-checked (byte-identical to GitHub v8.4.0). Full path then works: models 6 s, `run` watching the camera 8 s after start, 30 fps, /health ok, clean stop. README quick start rewritten (models step, zones after init, first-run times, git stash before pull); docs/metrics.md "Fresh clone". Start log now says whether fall uses the GRU (it is not distributed: a new user has the rule only).
  - [x] 2 `claude doctor`: "Last update attempt: failed (install_failed) 2026-11-07". Not this repo: the repo's .claude/settings.json only denies .env reads; the updater state is in ~/.claude and ~/.local/share/claude (native install, 2.1.319, disk 944 GB free). Two older `claude --resume` sessions (one still on 2.1.317, since Nov 6) hold version locks. Left alone; your part: close old sessions, then `claude update`.
  - [x] 3 Fall rule `furniture: off | auto` + `exclude_zones: [...]` (settings fixed in decisions.md before any run). Beds and couches come from the existing seat scan (seat map unchanged, 52/52 clips). Synthetic: a known bed under a slow lie-down 6/20 -> 0/20, falls beside a bed still 20/20, a fall ONTO a bed 20/20 -> 0/20 (by design). Real: CAUCAFall dev unchanged; GMDCSA-24 one run: auto hid 11 of 28 real falls (the scan reads floor mats as beds), 0 false alarms removed. So it ships OFF; drawn exclude_zones are the safe route. Selftest has the 3 bed scenarios (fall onto a bed is a known limit only with auto).
  - [x] 5 "Reading the git log" table at the top of this file: 9e4d875 (mislabelled, real content in 9cbc755), the weights incident (c835684, restored + guarded, fresh run restarted -> 60496ad), the wrong power-cut numbers of 20e040b (fixed in 5ef49c3), and that the fall GRU is not distributed.
  - [x] 4 docs/limitations.md: per feature, in plain words, what it cannot do today (incl. CPU profiles have no pose alerts, trained fall/fight models not distributed, Telegram only, no heartbeat, Linux only); linked from the README top and the profiles table.


## Batch 2026-11-08 (2): durable writes, backup, fall recall, selftest, evidence map
  - [x] 1 Power cut fix: fsync the folder after every atomic rename (and its parent), spool frames fsynced once a second in a batch, database folder fsynced at creation, SQLite synchronous=FULL explicit. Simulated cut (strace replay, 3 rounds each, same simulator): worst case events with a playable clip 0/157, 0/164, 0/157 before -> 146/146, 145/145, 154/155 after; database ok and 0 stored events lost both. Cost: fps per camera 8.53/8.71 -> 8.29/8.48, mean p95 215/207 -> 237/217 ms. Simulator bug found and fixed: it dropped strace calls split across lines, so last batch's power-cut numbers were wrong (corrected in metrics.md).
  - [x] 3a Fall recall, split stated before any change: CAUCAFall = dev (its misses were already looked at frame by frame last batch), GMDCSA-24 = held-out test. Dev misses (43/50): head came down slower than the limit 18, falls along the view axis that stay TALL 15, track breaks 8, person lost 2. Candidates chosen on dev: rule v2 (head drop 0.30 + 1 s grace: dev 15/50, 0/50 false) REJECTED, it fires on 11/20 synthetic slow lie-downs; fall GRU over 2 s of skeleton (CV by actor 29/50, 0/50 false at threshold 0.9), gated to people seen whole (a dev false alarm at the frame edge), OR-ed with the frozen rule: dev 32/50, 0/50 false; MEVA dev 0 instant/h; MEVA test caches 0 GRU alarms in 2.67 h. Known risk: 7/20 synthetic slow lie-downs. Frozen at this commit before the one GMDCSA-24 run.
  - [x] 3b ONE run on GMDCSA-24 (test): frozen rule 27/76, shipped rule OR GRU 28/76, both 0/81 false; GRU alone 24/76; rule v2 (rejected on dev) 38/76, 1/81 false. The dev gain did not transfer; not tuned afterwards.
  - [x] 4 `homeguard selftest --recall`: 19 synthetic scenarios (events + look-alikes) through the user's own rules (a copy with the tested rules on the test camera), PASS/FAIL per scenario, exit 1 if a rule looks inert or noisy; ~12 s, no GPU, no models. Shipped rules: PASS. A test makes an inert fall rule FAIL it.
  - [x] 5 docs/evidence_map.md: per rule, the evidence (synthetic / semi / real / none), recall and false alarms with their split, and what is unproven.
  - [x] 2 `homeguard backup` / `homeguard restore`: one local .tar (database snapshot via SQLite backup, configs, private gallery, trained weights) with MANIFEST.json (path, kind, size, SHA-256). Restore checks every checksum before writing, refuses unsafe paths and overwrites without --force. .env deliberately not included (README "What to back up"). tests/test_backup.py restores into an empty data + config folder and decrypts the same vectors with the same key.

## Batch 2026-11-08: recall proof, two bug fixes, fresh held-out days
  - Next: make clip names durable (fsync the folder after atomic renames, spool frames in batches) and re-run the power-cut simulation; staged clips for crouch/climb/bike recall; NTU RGB+D request.
  - [x] 1a Recall suite, synthetic part (`scripts/recall_suite.py synthetic`, `homeguard/synth.py`, `recall_scenarios.py`): 19 scenarios through the shipped rules. It found the FALL RULE COULD NEVER FIRE (fell() true ~1 s, rule waits 2 s): 0 of 10 sideways falls. Fixed: a fall now latches until the person gets up, needs the head to drop 45 % of standing height within 1 s (lying down slowly is not a fall), and not onto a known seat. MEVA dev after the fix: 0 fall alerts (one false one on a bench, seen by eye, removed by the seat veto). Also reproduced the known bike bug: 10 of 10 false alerts when a person hides a parked bike for 6 s.
  - [x] 1b Recall suite, semi-synthetic (real MEVA dev skeletons edited into the event) and real (GMDCSA-24 + CAUCAFall, CC BY 4.0, full pipeline, held out). Real falls: alert 28/76 (27/76 with the new seat map) and 7/50, false alarms 0/81 and 0/50 daily clips. Crouch: real dev squat re-timed 10/10; CAUCAFall kneel state 7/10 but alert 0/10 (nobody stays low 5 s). Climb and bike theft: no public real video, synthetic/semi only. Two more bugs found and fixed: zones drawn to the frame edge missed people cut by it; climbing needed a visible nose (semi 17/30 -> 27/30). MEVA dev still 0 instant/h.
  - [x] 2a Bike bug: "gone" now counts only time with the parked spot in plain view (a person in front hides it). Synthetic hidden-bike false alerts 10/10 -> 0/20, semi 6/6 -> 0/6; thefts still 20/20 and 6/6. A renumbered bike is handed over as soon as the new id exists. MEVA dev unchanged (0 instant/h). Not re-run on the old test clip that showed it (that split is spent); the fresh days measure it.
  - [x] 2b Seat map: the seat scan now looks at the whole frame plus 4 overlapping tiles at confidence 0.10 (works with fixed-size TensorRT/ONNX exports). MEVA dev sitting frames with a seat under the hips 74 % -> 95 %; sitting frames the crouch rule would still call crouching 91 -> 0. Cost checks on dev: the real squat is not put on a seat; real bend-downs vetoed by a seat 3 of 8 before and after; instant alerts 0/h before and after.
  - [x] 3 Fresh set pre-registered (`training/make_meva_fresh_split.py`, split "fresh" in meva_splits.yaml) from S3 file names only, before any download: 2018-03-09/11/12/13, the 15 cameras that already had zones, the middle >= 20 MB clip per day and camera: 60 clips, 5.0 h.
  - [x] 3 Fresh days, run once with the frozen system (5.0 h): 13.0 notifications/h if all were sent -> 0.60 instant/h, 12.0 digest/h, 0.4 review/h. All 3 instant alerts are real camera moves on the G339 pan-tilt camera (checked by eye): 0 false instant alerts. Previous held-out split: 1.87 instant/h, 0.37 false/h. Not tuned afterwards.
  - [x] 4 Fight review items of the fresh run: 2, both false (two people walking side by side, G328).
  - [x] 5 Power cut, SIMULATED (no root, so no real cut; strace replay of writes/fsyncs, worst case and typical ext4): database ok 9/9, at most 1 stored event lost; events with a playable clip worst case 31-49 % (process kill: 100 %). Cause: folder never fsynced after renames, spool never fsynced. Fix designed, not done.
  - [x] 6 docs/interview_pack.md.
  - [!] INCIDENT 2026-11-08 ~03:10 (my fault): the first version of the power-cut simulator followed the test folder's link to ~/hg-data/weights and truncated + deleted the files the system had opened: yolo26s-pose.pt, actions/fight_gru_hardneg.pt and the TensorRT detector/pose engines. It also broke the fresh run that was running at the time (it failed at clip 11; its partial output was not used). Restored: pose model re-downloaded (Ultralytics v8.4.0) and checked bit-identical on a dev clip (6,120 skeletons, 0.0 px difference); fight GRU retrained with its seeded script, training results identical to 2026-11-01 and dev fight counts identical (6 and 29); engines rebuild on first use. The simulator now only touches files really inside its folder (tests/test_power_cut_sim.py). The fresh run was restarted unchanged.
  - [x] FROZEN for the fresh days at this commit: recall suite re-run on the frozen code (docs/metrics.md, section "Recall suite").

## Batch 2026-11-06 (2): false alerts
  - [x] MEVA split fixed before any rule change (892ed56): dev = 2018-03-07; test_unseen = 2018-03-15 on cameras not in dev; test_seen_cameras = 2018-03-15 on dev cameras. Rules frozen at 0cb41b8 before test. Rule replay from a cache matches the real pipeline.
  - [x] Budget on held-out footage (2.67 h): 55.9 notifications/h -> 1.87 instant/h (5: 3 real pan-tilt camera moves, 1 real bike ride-off, 1 false), 0.37 false/h. Goal under 1/h NOT met; 0.75/h without the pan-tilt camera.
  - [x] 1 Crouch: head down + feet still + no seat (detector seat map). Held out: 12 alerts -> 0; sitting frames called crouching 37.9 % -> 0.4 %. Recall NOT established: no 5 s crouch found in MEVA, held-out crouch-like moments 0 of 2. Needs your staged clips.
  - [x] 2 Policy in code (`events/policy.py`): HIGH instant, LOW daily digest, REVIEW dashboard. Loitering and driveway keep their counts but only appear in the digest.
  - [x] 3 Fight review-only. Raw bursts -> 2 s persistence: 81-95 % removed; pair within 2.0 body heights: 0-16 % more, 0 fight clips lost (1.0 lost 8). Held-out review list 14.2/h.
  - [x] 4 Clips after a kill: 345 of 441 -> 447 of 447 events with a playable clip; last safe frame 0.16-0.38 s before the kill. Costs: restart 8 -> 12-16 s; 2 of 449 events lost in the memory queue.
  - [x] 5 False alarm budget section in docs/metrics.md, per rule and split.
  - [x] Fixed on dev: parked bike renumbered by the tracker no longer reads as stolen.
  - [x] Note: commit 9e4d875 only holds README + licence edits, despite its message (a script failed before the commit); the budget is in the commit after it.

## Batch 2026-11-06: audit after the shutdown + hard-kill recovery
  - [x] Audit: the Nov 3 shutdowns were orderly in the system log, and all jobs had ended by 15:53. Only commits and write-ups were missing; no corrupt data, no partial downloads, no orphans.
  - [x] Hard kill: real system, 4 cameras, 5 x SIGKILL: database ok 6 of 6, 441 of 441 events stored, 0 of 345 clips unplayable, back up in 7.4-8.6 s. Each kill loses the clips being recorded (11-23 events). Power cut NOT tested.
  - [x] Atomic writes (clips, snapshots, zones.yaml, ONNX, TensorRT), start-up clean-up, torn event-log repair, old alerts not sent after a long shutdown; tests/test_crash_recovery.py (mutation-checked); README section on shutdowns and restartable jobs.

## Batch 2026-11-03 (2): speed, night detector v2, long footage, eval kit
  - [x] 1 Speed (4 public fake cameras, same rules, clean re-run 2026-11-06 on the committed code): PyTorch 8.20 -> 10.84 fps per camera (+32 %), TensorRT 8.47 -> ~15.0 (+77 %); slowest-camera p95 164 -> 149 ms / 160 -> 116 ms, but the first camera's p50 rose 46 -> 111 / 45 -> 85 ms (all cameras now finish together). CPU profile unchanged (9.9 fps, detection only). ReID gated (pending every 2nd frame, decided every 15th) + batched across cameras: ~9 -> 2.7 ms per camera frame; OSNet TensorRT 0.87 ms/crop with the same Market-1501 accuracy (needed FP32 instance norms: FP16 crashed). Pose: at 10 fps samples, only for people a rule can use; batched crops measured SLOWER than whole frames (kept as option). Event replay, counting, fight policy unchanged; one regression (zone-only pose gating -> new false fight review) caught and fixed. ReID gating's effect on naming people: not measured.
  - [x] 2 Night v2 (rule committed before training, 34ed19b): ExDark (12 classes) + 3,000 COCO train images, lr 0.0002, 10 epochs. Night 0.432 -> 0.553 (+0.120), day 0.527 -> 0.479 (-0.048, limit -0.01): REJECTED, default detector unchanged. Forgetting much smaller than try 1 (-0.304).
  - [x] 3 Long normal footage: 1.33 h of MEVA (CC BY 4.0; VIRAT needs a signed agreement -> data_requests.md), full pipeline at 10 fps, shipped rules. Per hour: crouching 7.5 HIGH, fight 1.5 HIGH + 5.2 review, loitering 12.0 low, driveway 32.2 low; climb / fall / vandalism / bike_moved 0. Hand check: all 19 suspicious alerts false; the crouch rule fires on people SITTING in the zone. Too noisy for phone alerts until fixed.
  - [x] 4 One-command eval kit: `uv run python scripts/eval_events.py <folder>` checks the labels, prints per-rule precision/recall and look-alike false alarms per hour, writes docs/metrics.md (section "Your clips"). Checked end to end on public demo clips (scratch metrics file); no real clips yet.

## Batch 2026-11-03
  - [x] 1 Security: httpx/httpcore/telegram loggers at WARNING; RedactSecrets filter on every handler (bot tokens incl. inside /bot<token>/ URLs, RTSP passwords, key=value secrets, tracebacks); test proves a token never reaches the log file (it caught a regex bug: \b fails inside "/bot123..."); scripts/scrub_logs.py scanned 65 files in ~/hg-data/logs + events: 0 contained secrets (the real bot never ran on this PC).

  - [x] 2a Background writer (bounded queue 512, one thread, FIFO): busy camera p95 253.7 -> 116.4 ms, fps 8.0 -> 10.6 (same run, GPU idle); 0 jobs dropped. 4 tests.
  - [x] 2b Telegram outbox (SQLite table, backoff 5 s..15 min with jitter, in-order, survives restarts, gives up after 24 h): simulated 5-min outage + restart: before 30 of 60 alerts lost, after 0 lost, all in order, max delay 300 s. 5 tests.
  - [x] 2c Track re-linking (position+size, optional OSNet): MOT17 ID switches static 106 -> 92, moving 250 -> 215; OSNet adds nothing and is 24x slower, so default = position. Events held-out precision 60 -> 61 % (recall 82 -> 86 %), tuned 62 -> 68 %; line counting 27 -> 29 of 38 matched, total 38 vs 38. 5 tests.
  - [x] 2d Batched detection across cameras: FAILED to help (4 cams: 8.54 -> 8.05 fps each, +240 MB VRAM): detection is ~6 of ~115 ms per camera round; pose/ReID dominate. Kept as option, off by default.
  - [x] 3 Fight review policy: fight -> review list (DB status review, daily summary), HIGH only after 5 s with a person in a home zone. Normal footage: 0 reviews / 0 HIGH in 274 s (MOT17 all + COCO loop). Raw model still scores >= 0.7 on ~48 % of MOT17-10 windows; the 2 s same-pair persistence removes them (debounce 0 s: 17 reviews in 21.8 s). Recall under the policy NOT measurable with 2-s public clips. Fixed: pipeline fed detector boxes instead of pose boxes to the fight model; ActionMonitor now uses frame time.
  - [x] 6 Evaluation kit: scripts/label_events.py (window keys or --add, CSV clip/type/start/end/light), scripts/eval_events.py (real pipeline offline, precision/recall per type and day/night, false alarms per hour on look-alike clips), docs/recording_guide.md (7 event shots + 7 look-alikes, day+night, safety, consent). 4 tests. Not run on real clips yet (none recorded).
  - [x] 5 Dashboard (FastAPI in `homeguard run`, 127.0.0.1:8090): live MJPEG, events with snapshot+clip, review list (mark reviewed/real), IN/OUT counts per line, people/guests (no embeddings), zone+line drawing that writes zones.yaml (backup) and reloads rules live, /health. Checked live against 2 fake cameras. SQLite now WAL + shared in-memory pool for threads. 7 API tests. CI workflow had an invalid `runner` context in job env: fixed.
  - [x] CI: GitHub status not visible from here (private repo, no token). Reproduced the CI job in a fresh clone (uv sync --frozen, no extras, GPU hidden, empty data dir): 190 passed, 4 skipped. Daily summary now lists the review count separately.
  - [x] 4 Night detection (ExDark, official split via the original-image HF copy; official Drive quota-blocked): fine-tuned YOLO26m night mAP50-95 0.432 -> 0.494 but day COCO 0.527 -> 0.223. REJECTED by the pre-set rule; default detector unchanged. Next: mix day (COCO train) + night data.
  - [x] 7 LICENSE (AGPL-3.0-or-later, official gnu.org text) + pyproject licence field; lab phone IP in cameras.yaml replaced with a placeholder.

## Batch 2026-11-01 (new direction: general open-source product)
  - [x] Item 0: nothing left from the previous batch (it was Phase 6 + 7, both done); no "A fixes / Phase 8 / Phase 9" batch was ever received. Known gaps moved to docs/ROADMAP.md.
  - [x] CLAUDE.md rewritten for the new direction (unknown hardware, profiles, priorities, opt-in recognition); docs/ROADMAP.md with the new phases 8-12.
  - [x] .claude/settings.json denies Claude reading .env.
  - [x] Hardware probe (`runtime/hardware.py`), profiles (`configs/profiles.yaml`, chosen top-down with logged reasons), backends by export (TensorRT / ONNX / OpenVINO, cached per machine). This PC: nvidia_tensorrt; with HG_FORCE_CPU=1: cpu_openvino. TensorRT 11 needs NVIDIA ModelOpt in Ultralytics' export, so pinned TensorRT 10.16 instead.
  - [x] Profile benchmarks on this PC (16 configs; CPU ones with all threads and 4 cores): GPU yolo26m TensorRT FP16 4.6 ms / mAP 0.553, PyTorch 5.4 ms / 0.550; TensorRT INT8 -0.053 mAP (not used); CPU OpenVINO yolo26s 14.6 ms on 4 cores / 0.498, about 2x ONNX Runtime. This CPU has AMX, so OpenVINO "FP32" is bf16 and INT8 did not help here.
  - [x] CPU-only end-to-end (GPU hidden): 2 fake 1080p cameras, all features but recognition: 8.5 fps/camera on 36 threads, 5.7 on 4 cores. Probe now respects CPU affinity.
  - [x] Line counting: `events/counting.py` (shared hysteresis via geometry.LineSideTracker), daily totals in DB table line_counts, daily Telegram summary at 21:00. 5 tests. MOT17 accuracy: pending (GPU busy with the profile benchmark).
  - [x] Recognition is now opt-in (`pipeline.yaml recognition: false`); profiles applied in `homeguard run` (detector settings, frame skip, max cameras warning).
  - [x] Line counting accuracy on MOT17: 35 counted vs 38 true (-8 %), 27 of 38 crossings matched.
  - [x] Fight detection from skeletons (YOLO26s-pose -> closest pair -> GRU) vs rule baseline, 5-fold CV on Surveillance Camera Fight (300 public clips): both ~0.68 F1. Hard negatives (normal MOT17 crowds) -> GRU F1 0.687 and false alarms on held-out MOT17 10 -> 4 in 82 s. FAILED to reach alert quality: still ~100+ false alarms/hour on busy streets. Needs RWF-2000 (your request).
  - [x] Actions wired: pose (YOLO26s-pose) in the pipeline when the profile allows (`actions: auto`), ActionMonitor (fight via GRU, crouch/climb/fall/run/fast-limb rules), new rule types `action` and `vandalism` (fast hands on a parked vehicle or protected zone), bike theft now needs >= 2 s of stranger contact. All HIGH except running (low); Telegram via the hub. Smoke test on MOT17-09: pose 5.8 ms/frame (GPU shared), no action events on normal footage. 13 new tests (synthetic skeletons). NOT evaluated on real climbing/fall/vandalism footage (no public data without a request; UCF-Crime site down).
  - [x] docs/concepts/phase8_runtime.md and phase9_activity.md (10 Q&As each); CLAUDE.md and ROADMAP status updated.
  - [x] `homeguard` CLI: doctor (hardware, profile + reasons, backends, ffmpeg, disk, .env keys set/missing without values, cameras), init (wizard; camera passwords moved to .env), run. README quick start + hardware table. GitHub Actions CPU tests (not yet seen running on GitHub). 16 new tests.
  - [x] Secret scan of the git history: clean (only fake test credentials).
  - [x] docs/licenses.md: every library/model/dataset; recommended licence AGPL-3.0-or-later (Ultralytics); release blockers listed (MOT17/Market images in docs, InsightFace + MSMT17-trained weights non-commercial, LICENSE file not yet added: your call). docs/data_requests.md: RWF-2000 (signed agreement), UCF-Crime (site down), NTU RGB+D, fall datasets, own climbing footage.

## Done
- **Phase 0:** uv + Python 3.12, torch on the RTX 2000 Ada (lab PC).
- **Phase 1 ingestion:** threaded CameraReader, lag demo (naive p50 20 s vs reader 22 ms), 30-min phone soak (0 reconnects), MediaMTX fake camera.
- **Phase 2 detection:** YOLO26m FP16 (mAP50-95 0.527, 5.4 ms, 266 MB VRAM by nvidia-smi). Provisional until laptop benchmark.
- **Phase 3 tracking:** ByteTrack (`trackers` package). MOT17 static: HOTA 36.9 vs IoU baseline 31.0; ID switches 106 vs 189. imgsz 1280 → HOTA 49.3 (candidate).

## Phase 7 storage + Telegram bot: done
  - [x] Storage: SQLite + SQLAlchemy (cameras, persons, guests with expiry, embeddings, events, visits) at ~/hg-data/db; embeddings encrypted with Fernet (key HG_EMBEDDING_KEY in .env; no key = refuse). Clip saver (5 s before + 5 s after, H.264), retention (14 days / 20 GB). Consent + DPDP Act note in decisions.md. 13 tests (synthetic data only).
  - [x] Telegram bot (python-telegram-bot 22.8) behind a Transport interface: FakeTransport for tests/--dry-run, TelegramTransport for real use. Alert = snapshot + caption (+ clip); unknown person -> [Intruder] / [Allow as guest] -> name -> relationship -> expiry buttons -> guest + embeddings linked + galleries refreshed. Only TELEGRAM_CHAT_ID obeyed. `uv run python -m homeguard.bot --dry-run` runs the whole flow with synthetic data. 8 tests.
  - [x] `homeguard/hub.py` connects pipeline -> database + clips + pending samples + bot + hourly housekeeping; `python -m homeguard.main --bot-dry-run` runs the whole system without a token. 40 s live test on 2 public fake cameras (GPU shared): 60 events, each with DB row + snapshot + 10 s clip + alert. Found and fixed a clip-speed bug (clips played 1.5x fast). 133 tests pass.
  - [x] docs/concepts/phase7_bot_storage.md (10 Q&As).

## Phase 6 event engine + full pipeline: done
  - [x] `events/geometry.py` (point in polygon, segment crossing with on-screen direction, box anchor = feet), `events/trigger.py` (debounce / grace / cooldown state machine), `events/tamper.py` (covered = dark or featureless; moved = chance-corrected edge overlap vs reference), `events/rules.py` (RuleEngine, 7 rule types).
  - [x] `configs/zones.yaml` (example zones/line on the replay camera) and `configs/rules.yaml` (night 22:00-06:00, debounce, cooldown).
  - [x] 25 unit tests (every rule, lighting change vs moved view, brief occlusion, config errors). All tests: 93 pass.
  - [x] Severity policy: `severity: low|high` per rule; body ReID silences only LOW alerts; HIGH ones only by a face match on the same track < 120 s old (reason: body ReID names 0.8-2.0 % of strangers). 5 new tests; 98 pass.
  - [x] Full pipeline: `src/homeguard/pipeline.py` (detect -> track -> face on door cams -> ReID -> identity -> rules -> event records with snapshot under ~/hg-data/events) and `python -m homeguard.main` (reader threads, clean Ctrl-C/SIGTERM, summary JSON).
  - [x] Multi-camera test, 4 public fake cameras (MOT17-02/04/09 + COCO loop), GPU idle: one shared process = 870 MB VRAM, 230 % CPU, ~14 fps per camera, latency p50 26-48 ms; one process per camera = 1686 MB, 485 % CPU, 105 fps total. Chosen: one shared process (identity must be shared across cameras).
  - [x] MOT17 replay test (expected events from ground-truth tracks through the same rules): final recall 76 % / precision 62 % on the tuned sequences (04, 09), **82 % / 60 % on held-out MOT17-02** (zones committed before the fixes). Fixes: line hysteresis + zone dedupe; found a whole-pixel "exactly on the line" bug. Remaining false events are mostly tracker ID switches after occlusion. 106 tests pass.
  - [x] docs/concepts/phase6_events.md (10 Q&As).
  - [ ] Not measured on real cameras: tamper thresholds come from synthetic scenes; a 10 % camera nudge is not detected. Next: wire the engine into a live pipeline script, then concept doc.

## Phase 5 body ReID + identity fusion: done
Public data only (Market-1501). No DukeMTMC (withdrawn over privacy).
  - [x] torchreid 1.4.0 from the official GitHub repo (pinned commit f8cd150). The PyPI `torchreid` is a third-party 2022 repackaging that fails to import (missing gdown).
  - [x] Market-1501 v15.09.15 from a Hugging Face mirror (original host offline). SHA-256 checked; image counts match the paper: 12,936 train / 19,732 gallery / 3,368 query.
  - [x] OSNet weights from the author's HF repo (kaiyangzhou/osnet), trained on MSMT17, so Market-1501 is a cross-domain test: osnet_x1_0, osnet_x0_25, osnet_ain_x1_0.
  - [x] `vision/reid.py` (OSNet, batched, FP16 GPU) + `configs/reid.yaml`.
  - [x] Market-1501 cross-domain eval (MSMT17-trained weights): osnet_ain_x1_0 Rank-1 70.0 / mAP 43.3 (matches the OSNet-AIN paper's 70.1 / 43.3); osnet_x1_0 66.3 / 40.0; osnet_x0_25 60.1 / 33.7. VRAM 364 / 366 / 194 MB. ~1.2 ms per crop at batch 8. FP16 = FP32 accuracy. Flip averaging +0.5 Rank-1 at 2x latency (off). Example ranks: docs/images/phase5_market_ranked.png.
  - [x] Lesson: body ReID is a weak 1:1 verifier (TAR 0.38 at FAR 1e-3), so fusion must use small same-day galleries, track averages and a margin.
  - [x] `vision/identity.py`: face votes name a door track; its body crops fill a same-day gallery; other cameras matched by track-mean vs template (threshold + margin); PENDING / KNOWN / PROBABLE / UNKNOWN / AMBIGUOUS / CONFLICT; galleries cleared at 04:00; presence hook (Wi-Fi later). 16 unit tests with synthetic embeddings.
  - [x] Market-1501 cross-camera demo (simulated door camera, 300 days x 4 family + 4 strangers): threshold 0.80 / margin 0.05 chosen on even ids. Held-out (odd ids): family named correctly 73.3 %, wrongly 0.2 %, not named 26.5 %; strangers given a family name 0.8 % (2.0 % with 8 family members). Figure: docs/images/phase5_identity_demo.png.
  - [x] Full pipeline in one process (YOLO26m + buffalo_l + OSNet-AIN): 762 MB VRAM (budget 5 GB). Metrics in docs/metrics.md.
  - [x] decisions.md: torchreid source, data/weights, OSNet-AIN FP16, fusion design.
  - [x] docs/concepts/phase5_reid.md (triplet loss, Rank-1 vs mAP, same-day only, failure cases, 10 Q&As). Tests: 68 pass.

## Phase 4 face recognition: done
Public data only (LFW). Nothing enrolled, no private faces or embeddings stored.
  - [x] insightface 2.1 + onnxruntime-gpu 1.31.1. GPU provider works after preloading the CUDA 13 libs that torch ships (+ `nvidia-curand`). Rough check: ArcFace R50 4.2 ms GPU vs 23 ms CPU.
  - [x] LFW downloaded: 5749 people, 13,233 images, official pairs.txt (6000 pairs).
  - [x] `vision/face.py`: SCRFD + ArcFace wrapper (GPU, CPU fallback with a warning), alignment, quality gate (size, score, blur, yaw, pitch).
  - [x] `vision/face_gallery.py` + `scripts/enrol_face.py`: enrolment and matching. Refuses to run unless HG_PRIVATE_MACHINE=1, and refuses to save inside the repo. **Nobody enrolled.**
  - [x] Tests: 49 pass (12 new face tests: random vectors, plus one LFW smoke test).
  - [x] LFW evaluation (buffalo_l): official 10-fold accuracy 99.65% ± 0.26; all pairs (87M impostor): TAR 0.99914 @ FAR 1e-3, 0.99900 @ 1e-4, 0.99868 @ 1e-5. buffalo_s: 99.33%, TAR 0.9953 @ 1e-5. ROC: docs/images/phase4_lfw_roc.png.
  - [x] Threshold 0.33 (FAR 1e-5 point). Gate from degradation tests: TAR 0.989 at 32 px faces, 0.70 at 12 px; blur sigma 3 -> 0.962.
  - [x] Final gate on clean LFW: 95.4 % pass. Metrics written to docs/metrics.md.
  - [x] VRAM (nvidia-smi): buffalo_l 566 MB, buffalo_s 206 MB, buffalo_l + YOLO26m in one process 754 MB (budget 5 GB). Face detect 9.1 ms + embed 4.0 ms per face.
  - [x] decisions.md: model, ORT packaging, no batching, threshold 0.33, gate, enrolment/privacy.
  - [x] docs/concepts/phase4_face.md (10 interview Q&As), CLAUDE.md status.
  - [x] Face models: buffalo_l (SCRFD-10G + ArcFace R50) and buffalo_s (SCRFD-500M + MobileFaceNet) in ~/hg-data/weights/insightface.

## Failed / skipped
- torchreid from PyPI (broken third-party build). torchreid from git needed its build deps declared in pyproject.toml (`extra-build-dependencies`).
- Market-1501's original download link (torchreid's) is dead; used a verified mirror.
- Batched ArcFace calls: each change of batch size took ~45 ms (ORT CUDA). Fixed by embedding one face per call (p95 64 -> 7.9 ms).
- insightface pulls in CPU `onnxruntime`, which overwrote the GPU build. Fixed with a uv override in pyproject.toml.
- ORT CUDA provider first failed: `libcublasLt.so.13` not found. Fixed by preloading from the venv's nvidia/cu13 folder.
- Glass-to-glass latency test and home clips: skipped (shared lab), TODO later.

## Next
- Your part: request RWF-2000 (signed agreement), try UCF-Crime later (site was down), decide the LICENSE (recommended AGPL-3.0-or-later), check that GitHub Actions passes on GitHub.
- Not done this batch: dashboard with zone/line drawing (Phase 10), real-footage evaluation of climb/crouch/fall/vandalism, Docker images, Windows test.
- Your part: create a bot with @BotFather, put TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID / HG_EMBEDDING_KEY in .env, run `uv run python -m homeguard.bot` (sends one test message).
- Known gaps: event I/O in the main loop (p95 231 ms on a busy camera), no alert retry queue, tamper thresholds untested on real cameras, ID switches cause repeat zone events.
- Next phase: 8 (own data + fine-tuning + pose behaviour) when you say go.
- Later at home: check threshold 0.33 and the gate with my own face on the door camera (CCTV faces score lower than LFW).
