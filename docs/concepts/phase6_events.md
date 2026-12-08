# Phase 6: Event engine and the full pipeline

Code: `src/homeguard/events/` (`geometry.py`, `trigger.py`, `tamper.py`, `rules.py`, `sink.py`), `src/homeguard/pipeline.py`, `src/homeguard/main.py`, `configs/zones.yaml`, `configs/rules.yaml`, `configs/pipeline.yaml`, `configs/eval/mot17_*.yaml`, `scripts/eval_events_mot17.py`, `scripts/bench_multicam.py`, `tests/test_events.py`, `tests/test_pipeline.py`.
Numbers: `docs/metrics.md` (Events and full pipeline). Choices: `docs/decisions.md`. Picture: `docs/images/synthetic_zones.png` (drawn scene; the MOT17 one was removed 2026-12-09).

## What it does

Phases 1–5 produce *facts*: "track #12 is a person at (x, y), identity unknown". Phase 6 turns facts into **alerts** a person should see:
- "someone entered the driveway at night";
- "someone came in through the gate";
- "someone has stood at the porch for a minute";
- "the parked bike moved and nobody we know is around";
- "camera 2 went offline / was covered / was turned".

`python -m homeguard.main` runs everything for every camera in one process:

reader thread (newest frame) → YOLO → ByteTrack → faces (door camera) → body ReID → identity → rules → event record (JSON line + annotated snapshot in `~/hg-data/events`).

## Key ideas in plain words

### Where is a person? The anchor point
Zones are drawn on the ground, so we use the point of the box that touches the ground: **bottom centre** (feet or wheels). The centre of the box would put a tall person's "position" at waist height, which often lies inside a zone they are only standing next to. All coordinates are **normalised** (0..1), so a zone still fits after a resolution change.

### Point in polygon (ray casting)
Shoot an imaginary ray from the point to the right and count how many polygon edges it crosses. **Odd = inside, even = outside.** It works for any simple polygon, including U-shapes (tested). Each edge check is one comparison and one division.

### Line crossing with direction
For a line from a to b, the **cross product** `(b − a) × (p − a)` says which side p is on. Image y grows downward, so the sign is flipped to mean "left as seen on screen".

A crossing needs:
1. the anchor's side to change between two positions;
2. the path to pass **between a and b**, not around the end of the segment;
3. both positions to be clearly off the line (**hysteresis**: more than 0.02 of the frame away).

Without the third condition, a box jittering on the line fires in/out/in/out. The direction ("in" = moving to the configured side) separates "came in" from "went out".

### State machines: debounce, grace, cooldown
Raw conditions flicker. One small `Trigger` per (rule, camera, object) turns them into clean alerts:
- **debounce:** true for N seconds before firing. For loitering, N is the dwell time.
- **grace:** short false gaps (missed detection, occlusion) don't reset anything.
- **cooldown:** after firing, stay quiet for M seconds, even if the condition clears and comes back.

States: IDLE → PENDING → FIRED → (CLEARED). CLEARED is reported for camera health ("back online"). One tested class covers every rule, so behaviour is consistent and easy to explain.

### Dedupe across track ids
When the tracker loses a person and starts a new id at the same spot, a per-track trigger would fire again. So zone and loitering rules also remember where they fired. The same rule within 10 s and 0.05 of that spot is a duplicate. Line crossings are not deduplicated, because two people at one doorway are two events.

### Tamper checks
- **Covered:** a tiny grey copy of the frame is very dark (mean < 15) or has no detail (Laplacian variance < 20: a hand or cloth over the lens).
- **Moved:** compare the **edges** of the normal view (Canny) with the edges now, allowing 2 px of slack. Edges survive lighting changes better than raw pixels.

  The raw overlap must be **corrected for chance**: on a busy scene, a completely different view still matched 58 % of the edges by luck. The score is (raw − chance) / (1 − chance), where chance is the share of the frame covered by today's edges. Same view at half brightness: 0.84. Different view: 0.19. 25 % shift: 0.15.

  The reference refreshes every 10 min while the view still matches, so slow changes (seasons, a parked car) are absorbed.
- **Offline:** the reader's newest frame is older than 10 s.

### Severity policy
Every rule is **low** or **high**:
- **Low** (daytime zone entry, daytime gate entry, loitering): any known identity silences it, including same-day body ReID.
- **High** (night intrusion, night gate entry, bike moved/gone, all tamper): only a **fresh face match on that same track** (< 120 s) silences it.

Reason: body ReID gave a stranger a family name in 0.8–2.0 % of tracks in our simulation. That is acceptable for "someone in the driveway at 2 pm", not for "someone in the driveway at 2 am". Tamper and offline alerts can never be silenced.

## Why these choices

- **Rules as data** (YAML) with a few rule types, not code per alert: a new zone or time window is a config change, and every rule type is tested once.
- **A pure engine** (no camera, model or network inside): it takes observations and a clock, so tests drive it with made-up tracks and timestamps (33 event tests), and the same engine scores the ground truth in the replay test.
- **One process, shared models:** measured 870 MB VRAM vs 1686 MB for one process per camera. The identity state must be shared (the door camera's face feeds every other camera), and 14 fps per static camera is enough (Phase 3: half the frame rate cost 0.2 HOTA).
- **Expected events from ground-truth tracks through the same rules:** only the input differs, so the test measures the pipeline (detection + tracking), not the wording of the rules. A held-out sequence, with zones committed before any fix, keeps the numbers honest.

## Alternatives

| Option | Why not (now) |
|---|---|
| Hard-coded `if` per alert | Grows messy, untestable timing logic, duplicated debounce code. |
| Complex event processing / rules libraries | Heavy for ~10 rules, and harder to explain line by line. |
| Box centre as position | Wrong for zones on the ground (waist height). |
| Pixel-difference tamper check | Day/night lighting changes look like tampering. |
| One process per camera | 1.9× throughput but 1.9× VRAM, and identity would need IPC. |
| Learned anomaly detection | No labelled home data yet; rules are explainable and auditable. |

## Failure cases

- **Tracker ID switches** (the main one): a person hidden briefly gets a new id. Inside a zone that fires "entry" again, which accounts for most false events in the replay test (precision 60 % on held-out MOT17-02). Fix planned: re-link a new track to a recently lost one with its body embedding before it may fire.
- **Reflections and posters:** a person in a shop window or on a poster is detected and fires. Zones should avoid glass, and the low severity of daytime rules limits the damage.
- **Box cut off at the frame edge:** the "feet" point is wrong for people entering at the bottom edge.
- **Night without IR:** a dark frame may read as "covered". Check per camera.
- **Small camera nudges:** a 10 % shift scores 0.44 (not "moved").
- **Family in the garden at night:** high alerts fire unless they passed the door camera within 2 minutes. That is the price of the severity policy.
- **Night hours by the clock, not by light:** in winter it is dark before 22:00.

## Interview Q&A

1. **Q: How do you decide whether a person is inside a zone?**
   A: I take the bottom centre of their box (where the feet touch the ground) in normalised coordinates and run a ray-casting point-in-polygon test: count edge crossings of a ray to the right; odd means inside. It works for concave zones too.

2. **Q: How do you detect a line crossing and its direction?**
   A: The sign of the 2-D cross product says which side of the line a point is on, flipped because image y points down. A crossing is a side change between two positions that are both clearly off the line (hysteresis band 0.02), and the path must pass between the line's end points. Moving to the configured "in" side is an entry, the other way an exit.

3. **Q: What are debounce, grace and cooldown, and why do you need all three?**
   A: Debounce: the condition must hold N seconds before alerting (also the loitering time). Grace: gaps shorter than G seconds, like a missed detection, don't reset it. Cooldown: after an alert, the same rule and object stay quiet for M seconds. Without them one person would flicker into dozens of alerts. It is one small tested state machine: IDLE, PENDING, FIRED, CLEARED.

4. **Q: How do you detect a covered or moved camera?**
   A: Covered: a tiny grey frame that is very dark or has almost no detail (low Laplacian variance). Moved: compare the Canny edges of the reference view with the current edges, with 2 px slack, corrected for chance, because a busy scene matches many edges by luck (raw 0.58 for a totally different view). Corrected, the same view at half brightness scores 0.84 and a different view 0.19.

5. **Q: Explain your severity policy.**
   A: Low-risk alerts (daytime zone entry, loitering) can be silenced by any known identity, including same-day body ReID. High-risk ones (night intrusion, night gate entry, bike moved, tamper) can only be silenced by a fresh face match on that same track. Body ReID mislabelled 0.8–2 % of strangers as family in my simulation. That is fine for a nuisance alert and not acceptable for a break-in.

6. **Q: How did you test the event engine?**
   A: Unit tests with synthetic tracks and clocks for every rule, including jitter, occlusion within grace, two rules sharing a line, and lighting vs moved views. Then an end-to-end replay on MOT17: I fed ground-truth tracks through the same rules to get expected events and compared them with the pipeline's events by rule, time and position. On a held-out sequence whose zones I committed before any fix: recall 82 %, precision 60 %.

7. **Q: What did the replay test teach you?**
   A: Three things. Box jitter on a line created in/out/in events, so I added hysteresis. A reflection re-detected under new ids fired many entries, so I added spatial dedupe. And whole-pixel ground-truth positions landing exactly on a line were never counted, a real bug that the hysteresis also fixed. The remaining false events are mostly tracker ID switches after occlusion.

8. **Q: One process for all cameras or one per camera?**
   A: I measured both with 4 fake cameras. One process: 870 MB VRAM, 230 % CPU, about 14 fps per camera, 26–48 ms latency. One per camera: 105 fps total, but 1686 MB and 485 % CPU. I chose one process, because the identity state must be shared across cameras, and 14 fps on a static camera is enough. The next speed-up is batching all cameras into one detector call.

9. **Q: What is the end-to-end latency and how did you measure it?**
   A: The reader thread timestamps each frame when it is grabbed. I measure from that timestamp to the end of processing, when events are written: p50 26–48 ms per camera in the shared process. It doesn't include the camera's own encoding and network delay; that needs the glass-to-glass stopwatch test, which is still to do.

10. **Q: What would you improve next?**
    A: Re-link tracks with body embeddings so an ID switch can't fire a second entry. Redraw zones and tune tamper thresholds on the real home cameras, including night IR. Use sunset times instead of fixed night hours. Batch the detector across cameras. Then send the events through the Telegram bot and database in Phase 7.
