# HomeGuard on Windows: UNTESTED steps

Nobody has run HomeGuard on Windows yet. These are the steps we expect to work, written from what was checked on
Linux on 2026-11-08: uv's resolver confirms that every locked package has a Windows x86_64 wheel or source
(`uv pip compile --python-platform x86_64-pc-windows-msvc`), and the code uses `pathlib` and Python scripts only.
If you try it, please report what breaks.

## Steps

1. Install **Python 3.12** (python.org, tick "Add to PATH") and **Git for Windows**.
2. Install **uv** (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
3. Install **Visual Studio Build Tools** with the "Desktop development with C++" workload. One dependency
   (torchreid, the body re-identification library) is compiled from source with Cython; without a C++ compiler
   `uv sync` stops there. (Expected failure point no. 1.)
4. NVIDIA GPU: install the current NVIDIA driver. Nothing else (CUDA comes inside the Python packages).
5. In PowerShell:
   ```powershell
   git clone https://github.com/MA-jawad/homeguard.git
   cd homeguard
   uv sync --extra cpu --extra openvino     # see the note on PyTorch below
   .venv\Scripts\activate
   homeguard doctor --no-cameras
   homeguard selftest --recall
   homeguard models
   homeguard init
   homeguard run --bot-dry-run
   ```
6. Dashboard: http://127.0.0.1:8090. Allow Python through Windows Firewall only if a camera needs to reach this PC
   (RTSP pulls from the camera, so usually not).

## Known or expected problems

- **PyTorch on Windows from PyPI is CPU-only** (the locked Windows wheel is 127 MB; the Linux CUDA wheel is 539 MB
  plus NVIDIA libraries). The default `uv sync` therefore gives no GPU on Windows; the probe
  then sees no CUDA and picks a CPU profile (no pose alerts). A CUDA build on Windows would need PyTorch's own
  CUDA index; not set up, because it cannot be tested here. The `cpu` extra is the honest choice today.
- **TensorRT extra:** not checked for Windows, and it needs CUDA PyTorch (above). Not expected to work.
- **Long paths:** the data folder defaults to `%USERPROFILE%\hg-data`; set `HG_DATA_DIR` to a short path such as
  `C:\hg-data` if a model export fails with a path error.
- **Ctrl-C** in PowerShell should stop `homeguard run` cleanly (SIGINT); SIGTERM handling is POSIX-only.
- **Docker Desktop:** `docker/compose.yaml` uses host networking, which Docker Desktop on Windows does not provide
  the same way; use the steps above instead.
- **Power-cut safety:** folders are not fsynced on Windows (`storage/atomic.py fsync_dir` is POSIX-only), so the
  durability measured on Linux does not carry over.
