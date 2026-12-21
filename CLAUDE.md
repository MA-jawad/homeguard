# HomeGuard: open-source AI home CCTV

A general, self-hosted, open-source home CCTV system that anyone can install on the hardware they already have. In priority order:
1. **Person and vehicle detection on any hardware**: any NVIDIA GPU (TensorRT optional), CPU-only machines (ONNX Runtime / OpenVINO), Linux, Windows and Docker; Apple Silicon if cheap to support.
2. **Suspicious activity:** climbing a wall/gate, bike/vehicle theft, fighting, attacking or damaging things (vandalism), crouching at a lock, loitering, night intrusion.
3. **Line counting:** people entering and exiting per line, with daily totals.
4. **Optional known-person recognition** (family, workers) with names: opt-in, off by default.

It started as my final-semester resume project, and I must still be able to explain every line in interviews. Roadmap: `docs/ROADMAP.md`.

## How to work with me (most important)

- **You write ALL the code**, including core CV/ML logic. I study it after each phase, so keep it readable: short comments on the WHY, clear names, no clever tricks.
- **No teaching stops before each component.** At the end of each phase, write `docs/concepts/<phase>.md` in plain words (what it does, alternatives, why this choice, failure cases) plus 10 interview Q&As with answers.
- **Small verified steps.** Run each thing and check it works before moving on.
- **Real numbers only.** Every number in `docs/metrics.md` must come from a real run: state the machine, command and date. Never invent numbers. If another process loads the GPU during a timing run, wait or mark the numbers "GPU shared".
- **Record choices** in `docs/decisions.md` (choice, alternatives, why).
- Never install packages with `sudo pip` or apt's `python3-torch`; use `uv add`.
- Commit and `git push` after each logical step with a clear message, and update `docs/progress.md` after every commit. No need to wait for approval; list the commit messages in the end-of-batch report.

## Hardware: unknown, so detected

- The target hardware is unknown. `homeguard/runtime/hardware.py` probes the GPU vendor, VRAM, CPU and RAM, then picks a **profile** (`configs/profiles.yaml`): model size, input size, FP16/INT8, backend (TensorRT > CUDA > OpenVINO / ONNX Runtime CPU), frame skip and max cameras. It logs why it chose that profile. A CPU-only machine must work end to end.
- Development machine: college lab PC (Ubuntu, RTX 2000 Ada 16 GB, 36 CPU threads, 64 GB RAM), shared with other users. Use it for training, experiments and benchmarking every profile.
- Code must run everywhere: `pathlib`, configs in `configs/*.yaml`, no hard-coded paths, Python scripts instead of shell scripts.
- Models are downloaded on first run into the data folder, never committed. TensorRT engines and ONNX/OpenVINO exports are built per machine; never commit `.engine`, `.onnx` or `.xml/.bin` exports.

## Privacy rules

- The lab PC is shared. Never store family photos, face embeddings or home footage here. Test face features with my own face and public datasets only.
- Known-person recognition is **opt-in and off by default**. Embeddings are encrypted at rest (`HG_EMBEDDING_KEY`), and guests expire.
- No secrets in the repo: tokens, keys and camera passwords go in `.env` (git-ignored). Claude must never read `.env` (enforced in `.claude/settings.json`).
- Datasets, weights, recordings, databases and `.env` stay out of Git.
- Public datasets only for training and evaluation. Datasets that need a signed agreement or an access request go in `docs/data_requests.md` for me; never work around an access process.
- Check licences before using any model or dataset, and record them in `docs/licenses.md`.

## Stack

- Python 3.12, managed with **uv** (`uv add`, `uv run`, `uv sync`).
- Video: OpenCV + ffmpeg, RTSP. Fake cameras: MediaMTX + public clips (`scripts/fake_camera.py`).
- Detection: YOLO26 (person, bicycle, motorcycle, car) through a backend layer: PyTorch/CUDA, TensorRT, ONNX Runtime, OpenVINO.
- Tracking: ByteTrack (Roboflow `trackers`).
- Suspicious activity: YOLO26-pose keypoints per track → rules + a small temporal model (fight, climb, fall, run, crouch); interaction rules for theft and vandalism.
- Events: rule engine (`configs/zones.yaml`, `configs/rules.yaml`), low/high severity, debounce/cooldown; line counters.
- Optional recognition: InsightFace (SCRFD + ArcFace) at the door, OSNet body ReID for the same day.
- Alerts: python-telegram-bot (Transport interface, `--dry-run`), with the guest flow.
- Storage: SQLite via SQLAlchemy, Fernet-encrypted embeddings, clips + retention. Dashboard/API: FastAPI.
- Experiments: MLflow. Packaging: Docker Compose (CPU and NVIDIA images), GitHub Actions CI on CPU.

## Repo layout

```
configs/                cameras, detector, tracker, face, reid, identity, zones, rules, pipeline, storage, profiles
src/homeguard/          main.py (run), pipeline.py, hub.py, cli.py, config.py, logging_setup.py
src/homeguard/runtime/  hardware probe, profiles, inference backends
src/homeguard/ingest/   threaded RTSP readers, reconnect
src/homeguard/vision/   detect, track, face, reid, identity, pose/actions
src/homeguard/events/   geometry, triggers, rules, tamper, line counting, sink
src/homeguard/storage/  DB models, encryption, clips, retention
src/homeguard/bot/      Telegram alerts + guest flow
src/homeguard/api/      FastAPI dashboard (zones and lines drawing, counts)
scripts/                demos, benchmarks, evaluations, fake cameras
training/               dataset downloads/prep, training, evaluation
tests/                  unit + replay tests (CPU-only in CI)
docs/                   ROADMAP, decisions, metrics, progress, licenses, data_requests, concepts/
```

## Commands

```bash
uv sync                              # install locked deps
uv run homeguard doctor              # check GPU, ffmpeg, cameras, chosen profile
uv run homeguard init                # wizard that writes the configs
uv run homeguard run                 # run the pipeline (same as python -m homeguard.main)
uv run pytest                        # tests
nvidia-smi                           # GPU and VRAM check
```

## Current status

- Phases 0–7 done (first plan, single-home target): ingestion, YOLO26 detection, ByteTrack, faces (LFW), body ReID (Market-1501), event engine with severity, full pipeline (one process, shared models), SQLite + encrypted embeddings + clips + Telegram bot with a mock transport. Details in `docs/progress.md` and `docs/metrics.md`.
- From 2026-11-01: new direction, a general open-source product on unknown hardware (`docs/ROADMAP.md`).
- Phase 8 done: hardware probe + profiles (TensorRT 10.16 / PyTorch CUDA / OpenVINO / ONNX Runtime), benchmarked on the lab PC; CPU-only end to end works (OpenVINO yolo26s).
- Phase 9 mostly done: line counting (-8 % vs MOT17 truth), pose-based fight GRU (~0.69 F1, still too many false alarms; needs RWF-2000), explainable climb/crouch/fall/run/vandalism rules (unit-tested, not yet evaluated on real footage), bike-theft interaction; all HIGH severity.
- Phase 10 mostly done: `homeguard` CLI (doctor/init/run), README, CPU CI (reproduced locally; GitHub result not visible: private repo), `.claude/settings.json`, local dashboard (FastAPI, 127.0.0.1:8090: live, events, review list, counts, people, zone drawing, /health).
- 2026-11-03 fixes: log redaction of tokens, background writer (busy p95 254 -> 116 ms), Telegram outbox (0 of 60 lost in a simulated outage), track re-linking (ID switches -13 %), fight -> review list unless long and near a home zone, AGPL-3.0-or-later LICENSE.
- Phase 11 done: `docs/licenses.md` (recommend AGPL-3.0-or-later; LICENSE file is the owner's call), secret scan clean.
- 2026-11-03/06 batch: ReID and pose gated and batched (+32 % PyTorch, +77 % TensorRT fps on 4 cameras; first camera's latency up), OSNet and pose exports per profile. Day + night fine-tune rejected by the keep rule (night +0.120, day -0.048); default detector unchanged. One-command eval kit `scripts/eval_events.py`. Hard-kill recovery: atomic writes, start-up clean-up, `tests/test_crash_recovery.py`, `scripts/crash_test_live.py`; power cut not tested.
- 2026-11-06 false alerts: MEVA split by day and camera (`configs/eval/meva_splits.yaml`), never tune on test_*. Policy: HIGH instant, LOW digest, REVIEW dashboard (`events/policy.py`); fight is review-only. Held out: 56 notifications/h -> 1.87 instant/h, 0.37 false/h (budget in `docs/metrics.md`). Crouch rule rebuilt (head down, feet still, seat map); recall unproven (held-out 0 of 2): needs staged clips. Clip spool: every stored event keeps a clip after a kill; 2 of 449 events lost in the memory queue.
- 2026-11-08: recall suite (synthetic, semi-synthetic, real falls GMDCSA-24/CAUCAFall) found the fall rule inert + 3 more bugs, fixed; bike "hidden" and seat-map fixes on dev; fresh MEVA days (5 h, run once): 0.60 instant/h, 0 false. Power cut simulated only: DB ok, clips weak. `docs/interview_pack.md`.
- 2026-11-08 (2): durable writes (simulated power cut, worst case: 0 -> ~100 % of events keep a clip; -3 % fps); `homeguard backup/restore` (local, SHA-256 manifest); fall GRU OR rule: dev 7 -> 32/50, held-out GMDCSA-24 27 -> 28/76 (gain did not transfer); `homeguard selftest --recall`; `docs/evidence_map.md`.
- 2026-11-08 (3): fresh-clone test from the README (init now points rules at your cameras, doctor lists inert rules, `homeguard models` with a SHA-256-checked Hugging Face mirror); fall rule `exclude_zones` + `furniture: off|auto` (auto off: hid 11/28 held-out falls); `docs/limitations.md`; "Reading the git log" table in progress.md.
- 2026-11-08 (4): night attempt 3 rejected (head-only and early stop fail on val; brightness-routed night model +0.105 night, -0.011 day); macOS install fixed, `cpu` extra (2.6 GB), Docker files + CI (not built here), Windows steps (untested), first start per profile; MEVID identity handover (door face 29 %, body handover 16 %, wrong 0.1 %); robustness sweep; data_requests.md ready to send.
- 2026-11-10/11 accuracy batch (`accuracy` / `accuracy_cuda` profiles, splits pre-registered in `configs/eval/accuracy_splits.yaml`): VideoMAE fight/fall models ship there (fight false reviews 14.2 -> 0.75/h; falls 28/76 -> 74/76 but 9/81 daily activities flagged; both fire on a moving pan-tilt camera); x-pose; OSNet fine-tune and antelopev2 NOT shipped; stock yolo26x@960: MOT17 static HOTA 37.4 -> 42.5, crossings found 31/40 -> 33/40, events not better on held-out MOT17-02.
- 2026-11-14: the PC was shut down mid-training (Nov 11). Long jobs now start with `uv run --no-sync python training/start_background.py` (detached queues; **re-run it after every reboot**; `--status`; `tail -f ~/hg-data/logs/progress_*.log`). Each queue step waits for the one before it; trainings can carry a `budget:` (epochs / patience / deadline).
- 2026-11-15/16 decisions and results: day detector fine-tune NOT shipped (owner's decision: missed the pre-registered rule by 0.0011; no second attempt for now); night candidates NOT shipped (night-only +0.110 night / -0.214 day, mixed +0.050 / -0.0146 vs limit -0.01): the accuracy profile's detector is the stock yolo26x@960, day and night. Camera-motion veto on by default (fall, fight, climb, crouch, run, fast-limb; only measured effect: video fall model on a pan-tilt camera, 14 -> 0). Climbing now needs the hips to rise; people inside a vehicle box are left out of skeleton rules (validated on new synthetic / semi-synthetic recall cases only). ONE end-to-end run of the accuracy pipeline on already-seen MEVA test + fresh: 11 instant alerts in 7.67 h, 1 false (0.13/h). Clean final test registered and NOT downloaded or run: `configs/eval/meva_final_split.yaml` (57 clips, 4.75 h). Climb / crouch / vandalism still have no real-video recall evidence. Queues are idle (`training/start_background.py --status`).
- 2026-11-16/17: clean final test (MEVA 03-05, 4.75 h, frozen 4861033): 0 instant, 0 review. Real video, pre-registered (`configs/eval/real_video_splits.yaml`): climbing rule 0/100 (HMDB-51), vandalism/stealing/burglary 0/23 and fights 5/5 (UCF-Crime), ~7 false phone alerts/h on UCF normal shop/office CCTV and 32/h (falls) on Street Scene's down-looking camera: the video fall model is the main false-alarm source on cameras looking down. Night routing by brightness rejected (indoor cameras misrouted). `docs/final_report.md` is the overview.
- 2026-12 vacation batch (pre-registered in `configs/eval/batch_2026_12.yaml`): queues are systemd --user services (survive a closed terminal and the memory killer; re-run `training/start_background.py` after a reboot). Fall model with hard negatives NOT shipped (learned the cameras: real falls 74/76 -> 0/76). VideoMAE-large ships for fight (false reviews on UCF normal CCTV 19.3 -> 2.2/h through the pipeline, fights 5/5) and climb (HMDB test 14/30 through the pipeline; still experimental), not fall. Day detector fine-tune (30 epochs) ships: `accuracy_day.pt`, MOT17 person 0.410 -> 0.481, static HOTA 42.5 -> 53.4, counting / events within noise. LLVIP night model ships behind a per-camera clock router (`configs/night.yaml`, every camera always_day by default): LLVIP test 0.495 -> 0.560; router night side untested (BDD100K came without its info files). Incoming archives are CRC-checked member by member (`training/watch_incoming.py`). Where it works / does not: `docs/final_report.md` 6b.
- 2026-12-19 follow-ups: clock router night side tested on BDD100K val, 97.88 % (passes; mostly twilight misses). Fall is a REVIEW item unless the camera is marked `view: eye_level` in zones.yaml: clearly false phone alerts Street Scene 38.5 -> 0/h, UCF normal 6.7 -> 0.83/h, MEVA 0 -> 0 (cost: 3 real knock-downs now review). CamNuvem robbery rule skipped; UCF-Crime archives deleted (small split / annotation files kept). Roboflow climbing photos (still web photos, not CCTV): a posture classifier beat hands-up on held-out photos (0.444 vs 0.085) but NOT shipped: on normal CCTV hands-up OR classifier 10.53 vs 3.67 firings/h (limit 4.59); 67 standing-at-fence look-alikes in the recall suite (0/67). Kaggle thief frames (CC BY-SA 4.0, YouTube-sourced): lock / break-in posture classifier NOT shipped (held-out scenes 0/86, 0/121; ~27 firings/h each on normal CCTV); 82 empty Trespasser fences / walls in the recall suite (0/82). `crouching_at_door` was still instant until 2026-12-21, now experimental (review list), as the owner wrote. README demo (`scripts/demo_capture.py`): the real pipeline on two replayed MEVA cameras, recorded from the dashboard (Live tab now draws the tracks, zones and line counts; dry-run bot log in `logs/bot_dry_run.jsonl`); real bike alert + clip + digest; made in `~/hg-data/demo/`.
- 2026-12-20: README shows the demo (alert GIF at the top, live and digest stills in `docs/images/demo/`; the MP4 is linked as a GitHub release asset, tag `demo-2026-12-19`, to be uploaded by the owner, and is still in the history from ba285a3; MEVA CC BY 4.0 credit beside them; the only MEVA frames in the repo). Headline rewritten everywhere (README, final_report 6b, evidence_map, limitations, interview_pack): clearly false phone alerts Street Scene 38.5 -> 0/h, UCF normal 6.7 -> 0.83/h, MEVA 0 -> 0, by a severity-policy change after the fall retrain failed; cost 3 real knock-downs to review; old numbers kept as superseded. Night recorded as verified on public data (LLVIP 0.495 -> 0.560 + router 97.88 % vs 97 %), still off by default per camera.
- 2026-12-21: demo MP4 is a GitHub release asset (`demo-2026-12-19`), repo description = tagline + 8 topics (repo still private). `crouching_at_door` experimental (review list). README rewritten from an external review (130 lines); install / development / operations guides in docs/.
- 2026-12-21 (2): "More demos" at the README's end: selftest GIF inline (52 KB); three 1080p clips in `~/hg-data/demo/` for the owner to put on YouTube (routing, zone drawing, night), made by `scripts/demo_routing.py`, `demo_zones.py`, `demo_night.py`. LLVIP frames are not published (no redistribution grant); the CAUCAFall 0-lux infrared night clip (no gain: night 388 vs day 390 of 403 frames) is NOT published either (owner: wrong domain), kept local, finding in limitations.md; README shows the two MEVA clips + the GIF. The demos found 4 UI-path bugs that 368 tests and every evaluation missed (they all drove config files): lesson in interview_pack.md and `docs/concepts/demos_2026_12.md`. Dashboard: zone saves keep `view:`, drawn lines can count, review tab text, `/api/events` returns `edge`.

Data, weights and recordings live outside the repo in `~/hg-data/` (override with `HG_DATA_DIR`).
