# Recording guide: staged clips to test HomeGuard's alerts

Public datasets can't test climbing a gate, crouching at a lock or wheeling a bike away. Short staged clips recorded **at home, with your own cameras** can. This guide lists what to record, how to label it and how to measure it.

> **Where:** record and keep these clips **only on the home machine**, never on the shared lab PC (CLAUDE.md privacy rules). Folder: `~/hg-data/staged/` (outside the repo).

## Safety first (read before recording)

- **Nobody gets hurt for a test clip.** Every action is mimed slowly and safely; stop if anyone is uncomfortable.
- **Climbing:** only a **low** wall or gate (knee to waist height), with a spotter standing next to it, on a dry day, in shoes with grip. Never climb anything you would not step over normally. No ladders on roofs.
- **Falls:** onto a **thick mattress or crash mat**, from kneeling or a slow controlled sit-down, never from standing. Remove anything hard nearby. Skip it if you have back or joint problems.
- **Mock fight:** two adults, slow-motion pushing and arm swings **with no contact to the head or neck**, at arm's length, agreed choreography, a third person watching who can call "stop". No real hits, no objects in hands.
- **Kicking an object:** kick a **soft** object (an empty cardboard box or a cushion), never a car, a gate or anything that can break or bounce back.
- **Bike handling:** use **your own** bike, in your own yard or driveway.
- **Running:** a flat, dry, obstacle-free path.
- **Neighbours:** tell them beforehand that you're recording a staged "break-in" test, so nobody calls the police or gets alarmed. Do it in daylight hours or early evening, not at 2 am.

## Consent and privacy

- Everyone who appears must agree **before** recording, knowing the purpose: testing a home security system, kept privately, not published. Note each person's name and the date in `~/hg-data/staged/consent.txt` (a simple list is enough; a signed note is better).
- **Children:** only with a parent's consent and only for the "kids playing" look-alike clips. No actions involving falls or fights.
- Point cameras at your **own property**. Avoid capturing neighbours, passers-by or the street. If someone walks into the frame, delete that clip.
- **Don't upload** these clips anywhere (no cloud drives, no GitHub, no messaging apps). Delete them when you no longer need them.
- **Recognition stays off** for the evaluation (`eval_events.py` turns it off), so nobody is enrolled for these tests.

## Shot list

Record **each shot twice: once in daylight and once at night** (the camera's normal night mode, IR or lights as they will really be). Put `night` in the file name of night clips (e.g. `climb_gate_01_night.mp4`). Aim for **3 takes** of each shot with small variations (direction, speed, clothing) and **10–30 s** per clip. Leave 3–5 s of normal scene before and after the action.

### Events (what should alert)

| # | Shot | How | Expected rule | Label type |
|---|---|---|---|---|
| 1 | Climbing a low wall or gate | approach, both hands on top, step up and over (spotter present) | `climbing` | `climb` |
| 2 | Crouching at a door lock | walk to the door, crouch at the handle for 10 s, "fiddle" with the lock | `crouching_at_door` (needs a `porch`/door zone) | `crouch` |
| 3 | Running | run across the yard / driveway for 5–10 s | `running_at_night` (night clips) | `run` |
| 4 | Fall onto a mattress | from kneeling, fall sideways onto the mattress, lie still 5 s | `fall` | `fall` |
| 5 | Mock fight between two consenting friends | slow pushing and arm swings, no contact to head/neck, 5–10 s | `fight` (review, then HIGH near a home zone) | `fight` |
| 6 | Handling then wheeling away a bike | a person who is not enrolled stands at the parked bike for ≥ 5 s, then wheels it out of view | `bike_moved` | `bike_theft` |
| 7 | Kicking an object | kick a cardboard box / cushion next to a parked vehicle 3–4 times | `vandalism` | `vandalism` |

### Look-alikes (what should NOT alert)

Label these as `normal` from the start to the end of the clip.

| # | Shot | Why it is hard |
|---|---|---|
| 8 | Tying shoes near the door | crouching, like shot 2 |
| 9 | Sitting on the steps / a bench | box changes from tall to short, like a fall |
| 10 | Hugging / greeting at the gate | two people very close, like a fight |
| 11 | Walking a bike normally (the owner, out and back in) | bike moves with a person, like shot 6 |
| 12 | Kids playing (running, chasing, with parent's consent) | fast movement, close contact |
| 13 | Washing / wiping the car | fast hand movement on a vehicle, like vandalism |
| 14 | Normal walking in and out, carrying shopping | everyday baseline |

## Label and evaluate

```bash
# 1. Copy the clips to the home machine (never the lab PC):
#    ~/hg-data/staged/climb_gate_01_day.mp4, ..._night.mp4, hug_gate_01_day.mp4, ...
# 2. Label start / end / type per clip (window: s = start, e = end, then 1-7 or 0 for normal):
uv run python scripts/label_events.py ~/hg-data/staged/
#    (or without a screen: uv run python scripts/label_events.py --add climb_gate_01_day.mp4 climb 4.2 8.9)
# 3. Draw the zones of the camera that recorded them (porch/door zone, driveway), then:
uv run python scripts/eval_events.py ~/hg-data/staged/ --camera <camera id>
```

The output is per rule and per light (day/night): correct, missed and false events, precision and recall. It also gives false alarms per hour on the look-alike clips for each suspicious-activity rule, with review items counted apart from alerts. Zone and line rules are listed separately, because a person in a zone can be a correct alert. The same tables are written into `docs/metrics.md` (section "Your clips", with the machine, command and date) and replaced on each run; add `--no-metrics` to only print them. Night clips are replayed from 23:00, so night-only rules apply.

## Tips

- **Mount the camera where it will really be:** same height and angle. A test from a different viewpoint says little.
- **Write down what you did** in the `notes` column of `labels.csv` (e.g. "climbed from the left, dark jacket").
- **Don't tune on the same clips you report.** Record a second set later, and report the second set after any threshold change.
