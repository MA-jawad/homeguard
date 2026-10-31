# Phase 7: Storage, clips and the Telegram bot

Code: `src/homeguard/storage/` (`db.py`, `crypto.py`, `clips.py`, `retention.py`, `config.py`), `src/homeguard/bot/` (`transport.py`, `alerts.py`, `__main__.py`), `src/homeguard/hub.py`, `src/homeguard/main.py`, `configs/storage.yaml`, `tests/test_storage.py`, `tests/test_bot.py`, `tests/test_hub.py`.
Numbers: `docs/metrics.md` (Storage, clips and alerts). Choices: `docs/decisions.md` (storage, consent and DPDP).

**Privacy on the lab PC:** only synthetic data (random vectors, generated images) and public MOT17 frames. No real token was used, and nobody is enrolled.

## What it does

When the rules fire (Phase 6), the **EventHub**:
1. writes the event to the **database** (time, camera, rule, severity, identity, snapshot and clip paths, the owner's decision);
2. saves a **clip**: the last 5 s from the camera's in-memory ring buffer plus 5 s after, as H.264 MP4;
3. if the person is **unknown**, stores their face/body embeddings from this track **encrypted** as "pending";
4. sends a **Telegram alert**: snapshot + caption at once, the clip a few seconds later. Unknown people get two buttons:
   - **Intruder**: the event is marked, and the pending samples are deleted;
   - **Allow as guest**: the bot asks name, then relationship, then expiry (buttons). It creates a guest with that expiry, links the pending samples, and refreshes the live face gallery and today's body gallery, so the person stops triggering low-risk alerts at once.
5. **every hour:** deletes media older than 14 days (or the oldest above 20 GB), expired guests with their embeddings, and pending samples older than 2 days.

## Key ideas in plain words

### Database design
SQLite (one file, no server) through the SQLAlchemy ORM, so moving to Postgres later is a URL change.
- `persons`: anyone with a name, family or guest, with a consent note.
- `guests`: a *pass* (relationship, valid from, expires at). A returning guest gets a new pass, not a new person.
- `embeddings`: encrypted vectors, linked to a person, or "pending" (linked only to an event).
- `events`: every alert and what the owner decided.
- `visits`: when a known person was on which camera ("who came today").
- `cameras`: id, name, role.

Expiry is a **query condition** (`expires_at > now`), so an expired guest drops out of the gallery immediately, and housekeeping deletes them later.

### Encryption at rest (Fernet)
A face embedding is biometric data that can't be changed like a password. Each vector is encrypted with **Fernet**: AES-128 in CBC mode with a random IV, plus an HMAC-SHA256 tag.
- The key lives only in `.env` on the home machine.
- A copied database file or backup is useless without it.
- The tag makes a wrong key or a tampered value **fail loudly** instead of decrypting to random numbers (tested).
- Without a key, HomeGuard still stores events, but refuses to store vectors. There is no plaintext fallback.

### Ring buffer clips
A clip that starts when the alert fires misses the most useful part: how the person got there. So every camera keeps the last 5 s of frames in memory (a deque that drops the oldest), at 10 fps and ≤ 1280 px wide. When an event fires, a job takes those frames, keeps collecting 5 s more, and a background thread pipes them to ffmpeg. The pipeline never waits for the disk.

Two details mattered:
- frames are kept on a **schedule** ("next one due at t"), not "at least 0.1 s since the last", which kept only 6.5 fps from a 13 fps pipeline;
- the clip is encoded at the **measured** rate, so it plays at real speed.

### Retention
Delete what is older than N days, then the oldest files until the folder is under the size limit. It only touches media files and removes empty day folders. Footage is kept only as long as it is useful, which is a privacy principle and also keeps the laptop's disk from filling.

### The bot as a state machine with a fake transport
The guest flow is a tiny conversation state machine per chat: ASK_NAME → ASK_RELATIONSHIP → ASK_EXPIRY. It is plain synchronous code over a `Transport` interface (send / remove buttons):
- `FakeTransport` records messages, for tests and `--dry-run`;
- `TelegramTransport` wraps python-telegram-bot, which is async. It runs in its own thread and event loop, and button presses reach our code through `asyncio.to_thread`.

So the whole flow is tested end to end without a token or network.

Safety rules:
- only the configured chat ID is obeyed;
- one decision per alert (its buttons are removed);
- `/cancel` stops a conversation;
- a family member's name can't be reused for a guest;
- stale expiry buttons are refused.

### Consent and the DPDP Act
India's DPDP Act 2023 exempts personal/domestic processing (as I read Section 3(c)(i)), but HomeGuard follows its principles anyway:
- notice and consent (a consent note per person; guests are approved by the owner);
- purpose limitation;
- minimisation (body samples for one day, guest data deleted at expiry, unknown people's samples after 2 days);
- storage limits (14 days / 20 GB);
- security (encryption, secrets in `.env`);
- erasure (deleting a person deletes their vectors).

## Why these choices

- **SQLite + SQLAlchemy:** zero-administration for a single home box, and portable to Postgres.
- **Field-level encryption of embeddings only:** protects the sensitive part with no native dependency. Event metadata stays queryable.
- **Pending samples instead of always enrolling:** the owner decides, and silence means deletion after 2 days.
- **Transport interface:** testable without Telegram, swappable for another messenger, and a `--dry-run` for demos.
- **Snapshot first, clip later:** the alert arrives in tens of milliseconds after the frame; the clip needs the 5 s after the event to exist.

## Alternatives

| Option | Why not (now) |
|---|---|
| Postgres now | A server to run and back up for one home; planned in Docker in phase 9. |
| SQLCipher (encrypt the whole DB) | Native build dependency; only the vectors are biometric. |
| Plain `.npz` gallery (Phase 4) | No expiry, no history, no link to events. |
| Recording 24/7 | Huge storage and privacy cost; event clips answer "what happened". |
| A webhook bot | Needs a public HTTPS endpoint into the home network; long polling needs nothing open. |
| Auto-enrolling unknown faces | Silently builds a database of strangers; against minimisation. |

## Failure cases

- **Lost key:** stored embeddings can't be read; people must be re-enrolled. Back up `.env` separately from the database.
- **Telegram down or no internet:** the alert send fails and is logged. The event is still in the database with its snapshot and clip, but there is no retry queue yet.
- **Busy scenes:** an event every second, plus writing snapshots and database rows in the main loop, pushed mot09's p95 latency to 231 ms. Move the writes to a worker thread next.
- **Wrong guest approval:** approving a stranger as a guest silences low-risk alerts about them until the pass expires. High-risk alerts still need a fresh face match, and the passes expire.
- **Shared chat:** anyone in the configured chat can approve guests. Use a private chat or a dedicated group.
- **Clips at very low frame rates** (the pipeline overloaded) still play at real speed but look choppy.

## Interview Q&A

1. **Q: What happens between "rule fired" and "phone buzzes"?**
   A: The EventHub writes the event to SQLite, starts a clip from the camera's 5-second ring buffer, stores an unknown person's samples encrypted as pending, and sends the snapshot with Intruder / Allow-as-guest buttons. When the clip finishes encoding in a background thread, 5 s later, it is sent too. The snapshot goes out within the same frame's processing; the live test measured event latency p50 35–56 ms on a shared GPU, before the network.

2. **Q: How do you protect face embeddings?**
   A: They are encrypted per row with Fernet: AES-128-CBC with a random IV and an HMAC-SHA256 tag. The key lives only in `.env`. The tag means a wrong key raises an error instead of producing garbage vectors. Without a key the system refuses to store vectors at all, and nothing biometric exists on the shared lab PC.

3. **Q: How do guests and expiry work?**
   A: A guest is a person row plus a pass with `expires_at`. The gallery query only includes family and guests whose pass is valid now, so expiry takes effect immediately. Hourly housekeeping then deletes expired guests with their embeddings (cascade). A returning guest just gets a new pass.

4. **Q: How did you build and test a Telegram bot without a token?**
   A: The conversation logic is plain synchronous code over a Transport interface. Tests and `--dry-run` use a fake transport that records messages; the real transport wraps python-telegram-bot in its own thread and event loop. The tests cover the full guest flow, intruder, unauthorised chats, double decisions, /cancel and name validation.

5. **Q: How do you record what happened before the event?**
   A: Each camera keeps a ring buffer, a deque of the last 5 s of frames at 10 fps, downscaled. On an event, those frames plus the next 5 s are piped to ffmpeg in a background thread. I found a bug where clips played 1.5× fast: the frame-keeping rule dropped every second frame at 13 fps input. Now I keep frames on a schedule and encode at the measured rate.

6. **Q: What is your retention policy and why?**
   A: Snapshots and clips are deleted after 14 days, or oldest-first above 20 GB. An unknown person's samples go after 2 days unless approved, and a guest's data when their pass expires. It keeps the disk bounded on a 24/7 laptop, and it is storage limitation: keep personal data only as long as needed.

7. **Q: What does India's DPDP Act mean for this project?**
   A: As I read it, the Act exempts processing by an individual for personal or domestic purposes, which is a home camera. I still follow its principles: consent notes, purpose limitation, minimisation, retention limits, security and erasure. I avoid recording neighbours or the street, and I note that a commercial version would fall under the Act. I'm not a lawyer; this is my reading, recorded in decisions.md.

8. **Q: Why store an unknown person's embeddings at all?**
   A: So the owner can say "that's my cousin, allow as guest" and the system recognises them straight away, without asking them to pose for enrolment photos. The samples are encrypted, linked only to that event, deleted at once if the owner says "intruder", and deleted after 2 days if the owner does nothing.

9. **Q: SQLite for a security system? What about concurrency?**
   A: One process writes (the pipeline's main loop), and the bot's handlers write rarely. SQLite handles that easily, needs no server and is one file to back up. SQLAlchemy keeps the move to Postgres in Docker (phase 9) a configuration change if the dashboard API adds concurrent writers.

10. **Q: What would you improve?**
    A: Move snapshot, database and alert I/O off the main loop: at one event per second the p95 latency reached 231 ms. Add a retry queue for alerts when the internet is down. Require a second confirmation for guest approvals at night. Add a daily summary message ("who came today" from the visits table). Then test with a real token and real cameras at home.
