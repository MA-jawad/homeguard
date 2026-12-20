# Running HomeGuard day to day

## Backup and restore

```bash
uv run homeguard backup                       # -> ~/hg-data/backups/homeguard_<stamp>.tar (local only, never uploaded)
uv run homeguard restore <file>.tar --verify-only
uv run homeguard restore <file>.tar           # on a new machine; --force replaces existing files
```

| Back up | Why | In `homeguard backup` |
|---|---|---|
| database (`~/hg-data/db/homeguard.sqlite`) | events, people, guests, encrypted face/body vectors | yes (consistent snapshot, safe while running) |
| `configs/*.yaml` | your cameras, drawn zones and lines, rules | yes |
| `~/hg-data/private/` | the enrolled face gallery | yes |
| `~/hg-data/weights/actions/` | models trained on this machine | yes |
| **`.env`** | bot token and **HG_EMBEDDING_KEY** | **no, on purpose**: keep the key in a password manager. Without it the backed-up vectors cannot be read; with it, anyone holding the archive could read them |
| public models, TensorRT/ONNX/OpenVINO exports, clips | downloaded again / rebuilt per machine / large | no |

Every archive starts with `MANIFEST.json`: each file's path, size and SHA-256. Restore checks all of them before
writing anything, refuses paths outside its folders, and keeps any replaced file as `<name>.before-restore`.

## The dashboard

http://127.0.0.1:8090 (this machine only): live view with the tracked boxes, events with snapshot and clip, the review
list, IN/OUT counts per line, known people and guests, zone/line drawing (saved to `configs/zones.yaml`), and
`/health`. `--dashboard-port 0` turns it off.

## Storage

Snapshots and clips are deleted after 14 days (or above 20 GB), configurable in `configs/storage.yaml`. What survives
a crash or a power cut: [`development.md`](development.md#shutdowns-and-long-jobs).
