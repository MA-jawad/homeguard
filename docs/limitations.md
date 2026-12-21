# What HomeGuard cannot do today

Read this before you install. It is written for a home owner, not a developer. Every number comes from a measured run
(`docs/metrics.md`, with the machine, command and date); "not tested" means nobody has tried it yet, so it is unknown,
not broken. Last checked: 2026-12-20 (false alarms after falls became review items; night verified). Before: 2026-12-14 (new day,
night, fight and climb models in the GPU profile; real-video re-runs).

## The short version

- It is good at **noticing people and vehicles** in places you mark, and it is **quiet**: on 5 hours of unseen public
  CCTV footage it sent 0.60 instant alerts per hour, none of them false.
- **Since 2026-12-19 it is quiet on your phone on other kinds of camera too**: clearly false phone alerts an hour on
  a street seen from above 0 (was 38.5), on ordinary shop and office CCTV 0.83 (was 6.7), on campus cameras 0 (was 0).
  That is because falls now wait on the review list unless you mark a camera as eye-level, not because the fall model
  got better: on cameras that look down it still raises false falls, which you will see on the dashboard.
- It is **not yet good at recognising what people do**. On real video, falls are found (28 of 76 unseen with the
  light profiles, 74 of 76 with the GPU profile) and fights reach the review list (5 of 5); climbing is half found on
  sport footage only, and burglary, theft, vandalism and crouching at a lock are not found or never tested.
- **It is not a certified alarm, a medical alert device, or a replacement for a monitored security service.** Do not
  rely on it for anyone's safety.

## Hardware and installation

- **Tested on Linux only** (Ubuntu with an NVIDIA GPU, plus a CPU-only run on the same PC). macOS and Windows are
  only checked to install (dependency resolver), never run; Windows steps are in docs/windows.md. The Docker image
  was never built on the development PC (CI builds it).
- **TensorRT's first start takes about 8 minutes** (it builds engines for your GPU once); later starts take 5 s.
- **The first install downloads about 7 GB** (PyTorch with CUDA) and takes about 6 minutes on a fast connection;
  12 GB with the TensorRT extra; 2.6 GB for the CPU-only install (`--extra cpu`).
- **Without an NVIDIA GPU, the activity alerts are off.** The CPU profiles run detection only: no falls, climbing,
  crouching, fighting or vandalism. People, vehicles, zones, lines and camera tampering still work. On CPU it handles
  about 2 cameras at 6-9 frames per second (measured on a 4-core slice of the lab PC: 5.7 fps per camera).
- **Fewer cameras than you may expect:** the profiles allow 6-8 cameras on a mid-range NVIDIA GPU, 1-2 on a CPU.
  More cameras still run, but each one is checked less often.
- **Models download from GitHub or Hugging Face** on first use. Without internet at install time it cannot start.

## The accuracy profile (good NVIDIA GPU)

- Needs an NVIDIA GPU with 12 GB or more, chosen automatically. Measured on one GPU only (RTX 2000 Ada 16 GB); about 4
  cameras. Everything below the line "light profiles" still applies to the other profiles.
- Its best parts are **models trained on this PC that are not in the download** (non-commercial training data and
  backbones): the fine-tuned detector, the night detector and the video fight / fall / climb models. A new install
  gets the public yolo26x and
  yolo26x-pose and falls back to the rules and GRUs, and says so at start-up and in `homeguard doctor`.
- The video models also need the optional `train` dependency group (`uv sync --group train`).
- **Fall (video model):** found 74 of 76 real falls on unseen videos, but also raised an alarm on **9 of 81 normal
  activities** (lying down, sitting), where the light profile raised none. It looks at the whole picture, so the alert
  names the lowest person in view, not necessarily the one who fell.
- **A moving camera silences the pose-driven alerts.** While the camera itself moves (a pan-tilt camera on patrol,
  a knock) and for 3 seconds after, fall, fight, climb, crouch, running and vandalism alerts are held back, because a
  moving picture looks like moving people to the models. A real event in those seconds is NOT reported. On a camera
  that patrols every 16 seconds that was 16 % of the time. Zone, line, bike and "camera moved" alerts still work.
  It does not notice slow drifting, and with almost no detail in view (a blank wall) it never calls the camera moving.
- **It sees more, so it also mis-reads more.** With the big detector, 4 real bike ride-offs were found where the
  light profile found 1, but two new false instant alerts appeared in 5.5 hours of normal footage: a person raising
  both arms was called "climbing" (somebody walked in front and hid their legs), and a driver seen through the
  windscreen of a moving car was called "vandalism". Both rules were changed on 2026-11-15 (climbing now needs the
  hips to rise; people inside a vehicle are ignored). That was checked on made-up and edited cases only, not on new
  real footage, so treat it as likely fixed, not proven fixed.
- **The one whole-system number so far:** in a single run of the complete accuracy profile over 7.7 hours of daytime
  campus footage that had been used before, 11 alerts went to the phone: 6 real camera moves, 4 real bikes taken,
  1 false (the driver above). That is about one false phone alert every 8 hours, on footage the system had already
  been tuned around. Then the clean test on footage nobody had seen (4.75 hours, run once on 2026-11-16, with the two
  rule fixes): 0 phone alerts and 0 review items. Nothing alarming happened in that footage either, so it shows the
  system stays quiet on a normal day; it does not show that it would catch an intruder.
- **The detector (from 2026-12-14) is a yolo26x trained here** for 30 epochs: on unseen street frames it finds people
  clearly better (MOT17 0.410 -> 0.481) and tracking on fixed cameras improved a lot, but line counting and zone
  events barely changed (the errors left are people lost behind others and picked up again under a new number).
- **Night: verified on public data, and OFF until you switch it on per camera.** Both parts passed tests whose pass
  marks were written down beforehand: the night detector finds people clearly better at night (0.495 -> 0.560 on
  LLVIP, a public campus at night, 2026-12-14), and the clock that decides when a camera is "at night" was right for
  97.88 % of 9,182 dash-cam pictures (BDD100K; needed 97 %; day 99.30 %, night 95.98 %; 2026-12-19). Its misses are
  mostly the half hour after sunset, which it still calls day (139 of its 195 misses were twilight pictures labelled
  night). **Why it is off by default:** it is chosen by the clock, never by how dark the picture is, so it needs to
  know where the camera is (`configs/night.yaml`: give the camera its location, or a night schedule such as
  18:30-06:00), and HomeGuard cannot guess that. A camera set up wrongly would see daytime through the night model and
  lose day accuracy (0.481 -> 0.429 on street frames); a lit indoor camera should stay on the day model all the time
  (choosing by brightness was tried and rejected in November because dim indoor cameras were switched to "night"
  for a third of the day or more). It was never tested on a real home camera at night or on black-and-white infrared
  images. **One look at infrared (2026-12-21, a demonstration, not a measurement):** on CAUCAFall's 0-lux infrared
  clips (subjects 6 and 8, walk and fall forward; CC BY 4.0) the night model found a person in 388 of 403 frames and
  the day model in 390: no gain. Those infrared frames are bright and clear; the night model's measured improvement is
  on low-light colour pictures (LLVIP), and it remains untested on a home camera or on an infrared camera at a home.
- **Fight (video model, from 2026-12-10 the large one):** 2.2 false review items per hour on 6 hours of busy shop and
  office CCTV (19.3 with the previous model) while all 5 real test fights were still listed. Review-only, never on
  your phone.
- **Larger models did not help everywhere:** the largest face model was worse on small and blurred faces, and body
  recognition fine-tuned on public data gave strangers family names 7 times more often, so both stay as before.

## Cameras

- **RTSP cameras only.** No ONVIF discovery, no cloud cameras (Ring, Nest, Arlo), no USB webcams.
- **Fixed cameras.** A pan-tilt camera that moves on a schedule causes "camera moved" alerts (all 3 instant alerts on
  the unseen footage were real pan-tilt moves).
- **Each camera needs its zones drawn by you.** After `homeguard init` the example zones are placeholders from a test
  video; until you redraw them, driveway/porch/gate alerts fire in the wrong places.

## Real video, measured on 2026-11-17 and re-measured since (the most important limits)

- **False phone alerts on cameras unlike the campus: now low, by a change of route.** Clearly false alerts an hour
  on your phone with the GPU profile, measured 2026-12-19 (every alert checked by eye): a street seen from a few floors
  up (Street Scene) **0**; 6 hours of ordinary shop, office, mall and street CCTV (UCF-Crime's normal videos)
  **0.83** (a camera-moved alert with no visible change, a person close to the lens); the campus footage (MEVA)
  **0**. Superseded: on 2026-11-17 the shop and office CCTV gave about 7 false phone alerts an hour (6.7 on
  2026-12-14), mostly "falls" of people seen from above at a counter, and the street from above 38.5 an hour on
  2026-12-14. The dashboard's review list still gets false "fights" (19 an hour on 2026-11-17, 2.2 since the December
  fight model) and, on cameras that look down, the false falls (next point).
- **A camera that looks down makes the GPU profile's fall model cry wolf, so falls go to the review list by default
  (2026-12-19). This is a change of severity policy, made after the attempt to fix the model failed.** The video fall model was trained on eye-level falls (people filmed from about head height) and
  misfires on cameras that look steeply down: from a few floors up over a street it raised a false fall alert every
  two minutes (Street Scene: 33 in 1.04 h; 40 with the December detector), and on overhead shop / office cameras
  5.8 an hour (UCF-Crime). The obvious fix, retraining it with "nobody fell" clips from such cameras, was tried in
  December and failed: the new model learned the cameras and then missed every real fall (0 of 76). So a fall now
  reaches your phone only from a camera you marked `view: eye_level` in zones.yaml; from every other camera it waits
  on the dashboard's review list. Mark only cameras that really are at head height and look across the room
  (`homeguard doctor` lists where fall alerts go). Measured on 2026-12-19, clearly false phone alerts before -> after:
  Street Scene 38.5 -> 0 an hour, UCF-Crime normal 6.7 -> 0.83, MEVA 0 -> 0; the price is that 3 real knock-downs in
  UCF fight videos now wait on the review list. The light profiles' fall rule raised no such alerts.
- **Climbing: half, and only on sport footage.** The skeleton rule caught 0 of 100 real climbing clips (HMDB-51). The
  GPU profile's video model (from 2026-12-10) caught 14 of 30 unseen climbing clips through the whole system, and
  raised no climbing alert on look-alikes or in 7 hours of normal CCTV. **What the 14/30 means:** those clips are
  HMDB-51 sport climbing (walls, bouldering, poles, rock), not someone climbing a wall or fence to get in. All 16 it
  missed were filmed with a moving camera, which the system ignores on purpose; it found 3 of 3 filmed with a fixed
  camera, too few to call a rate. **No intrusion-climbing footage has been tested.** It stays **experimental**:
  review list only, never your phone. A climbing-photo classifier trained on web photos (2026-12-19) found more
  climbers in held-out photos but fired about 7 times an hour on ordinary people in real CCTV, so it was not added.
  The same was tried for crouching at a lock and breaking a door with frames from YouTube doorbell clips (2026-12-19):
  it found none of them in unseen clips and fired about 27 times an hour on ordinary CCTV, so it was not added either.
- **Burglary, theft and vandalism are not recognised.** 0 of 23 such real crimes were reported by the rules meant
  for them. The bike-taken and vandalism rules are marked **experimental** (review list only) since 2026-12-09. A fight alert sometimes appears during them, under the wrong name.
- **Real fights do reach the review list** (5 of 5), and so do robberies with a struggle (3 of 5; 2 of 5 with the
  December fight model).

## Alerts, feature by feature

| Feature | What it cannot do today |
|---|---|
| **Person / vehicle in a zone, line crossing** | Works on real footage. It cannot tell a delivery driver from a burglar: every person counts. At night, detection was measured on still photos (ExDark: clearly weaker than by day), never on night CCTV video. |
| **Loitering** | Counts time in a zone. Cannot judge intent: a neighbour chatting at your gate for a minute is "loitering". Sent in the daily digest, not instantly. |
| **Fall** | Goes to the review list unless you mark the camera `view: eye_level` (since 2026-12-19). Caught 28 of 76 real falls on unseen videos (0 false alarms on 81 daily-life clips). Misses falls **toward or away from the camera**, slow collapses, and falls where the person is soon hidden. Not tested outdoors or at night. A slow lie-down on a sofa can trigger it if a learned fall model is present (17 of 40 synthetic lie-downs); draw an `exclude_zones` zone around beds and sofas. The learned fall model is **not included** in the download: a new install uses the simpler rule only. |
| **Crouching at a door** | **Never tested on a real crouch at a lock** (no public video exists). **Experimental since 2026-12-21: review list only.** Proven only to fire on synthetic figures and one re-timed real squat, and to stay quiet on people sitting. |
| **Climbing a wall or gate** | Skeleton rule (all profiles): **caught 0 of 100 real climbing videos** (HMDB-51, 2026-11-17); treat it as not working. GPU profile's video model: 14 of 30 unseen HMDB-51 sport-climbing clips through the whole system (all 16 misses filmed with a moving camera, ignored by design; 3/3 fixed-camera clips found). **No wall or fence intrusion footage tested. Experimental: review list only.** |
| **Bike or motorbike taken** | Real ride-offs caught on footage (1 with the light models, 4 with the accuracy models, nobody knows how many there were in total); it cannot tell the owner from a thief. A real theft where the bike is carried off was never filmed. Motorbikes and night not tested. **Experimental: review list only** (0 of 18 real burglaries / thefts on UCF-Crime). |
| **Fighting** | Goes to a review list on the dashboard, never to your phone. Light profiles: **not reliable** (on unseen footage both items listed were false). GPU profile: 5 of 5 real CCTV fights listed, 2.2 false items an hour on busy indoor cameras. |
| **Vandalism** | **Caught 0 of 5 real vandalism videos** (UCF-Crime). It only looks for fast arm movement ON a vehicle or a marked zone; smashing a shop window or a fridge is not that. People inside a vehicle are ignored. **Experimental: review list only.** |
| **Running at night** | Not tested at night. |
| **Camera covered / moved / offline** | Covering and power loss were tested in code only, not with a real camera. A camera nudged slightly may not be noticed. |
| **Line counting (in/out totals)** | Daily totals were within 8 % on a public street video, but individual crossings are missed (71 % found), so per-person counts are rough. |

## Known people (optional, off by default)

- **Names rarely follow a person from the door to other cameras.** On public multi-camera footage (MEVID) a face at
  the door named 29 % of visits, and a named person's clothes carried that name to another camera only 16 % of the
  time (about 5 % end to end). It is cautious rather than wrong: 0.1 % of family sightings and 0.6 % of strangers got
  a wrong name. A real doorbell camera sees faces closer, so the door step should do better at home (not measured).

- Tested on public face photos (LFW), **not on real doorbell or CCTV footage**, where faces are smaller and blurrier.
  Expect more "unknown" than you would like.
- Clothing-based recognition (same day only) wrongly gives a stranger a family member's name in about 1-2 % of tracks.
  That is why it may silence low-importance alerts only, never break-in alerts.
- Needs everyone's consent; keep the encryption key (`HG_EMBEDDING_KEY`) safe, or enrolled faces cannot be read back.

## Phone alerts

- **Telegram only.** No SMS, email, push app or phone call.
- If the internet is down, alerts wait and are sent later (up to 24 h); after a crash one alert may arrive twice.
- If the machine itself is off or crashed, nothing tells you, except that the daily summary (21:00) does not arrive.
  There is no outside "heartbeat" check.

## What makes results worse (measured on public street video)

- Something standing in front of a counting line (a pillar, a bush, a parked car): counts fell from 38 to 22 of 40.
- The camera knocked a few degrees after you drew zones: about a third of line crossings and alerts lost; redraw.
- Rain and sensor noise: people's tracks break more often (ID switches nearly doubled); counts barely change.
- A dark scene without IR: about 10 % more people missed. Four night-tuned detectors were rejected in November
  because they made daytime detection worse. Since 2026-12-14 a fifth one (LLVIP) is used only at night, by the clock,
  for cameras you set up in `configs/night.yaml`; out of the box you do not get it.
- A low-resolution stream (640 px wide) costs little.

## Storage and reliability

- Clips and snapshots are kept 14 days or 20 GB, then deleted. No cloud copy; backups (`homeguard backup`) are local
  files you must copy somewhere yourself.
- After a power cut, recent events and clips survive in a **simulation** (strace replay); a real power cut was not
  tested. A hard kill loses up to a few seconds of events.
- No continuous recording: only clips around events are kept.

## Updating

- `homeguard init` and the dashboard edit files tracked by git (`configs/*.yaml`). Before `git pull`, run `git stash`
  (and `git stash pop` after), or keep a `homeguard backup`.
- There is no automatic update and no release versioning yet.

## What would close the biggest gaps

Staged clips of real crouching, climbing and bike theft (`docs/recording_guide.md`); NTU RGB+D and RWF-2000 (both need a
signed agreement, `docs/data_requests.md`); night footage from a real home camera; a test on Windows and in Docker.
Per-rule evidence: `docs/evidence_map.md`.
