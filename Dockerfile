# HomeGuard container image. Two flavours from one file (docker/compose.yaml builds both):
#   CPU    (default): EXTRAS="--extra cpu --extra openvino"  -> CPU-only PyTorch, OpenVINO; detection, zones, lines,
#                     tamper. No pose alerts (fall, climb, crouch, fight) on the CPU profiles.
#   NVIDIA:           EXTRAS="--extra tensorrt"               -> PyTorch with CUDA (wheels bring their own CUDA libs);
#                     needs only the NVIDIA driver + NVIDIA Container Toolkit on the host.
# Models, database and clips live in the /data volume, never in the image. Configs are a volume too, so the
# dashboard's zone drawing survives a rebuild. .env (bot token, keys) is mounted read-only at run time.
FROM python:3.12-slim-bookworm

ARG EXTRAS="--extra cpu --extra openvino"
ENV HG_DATA_DIR=/data \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1

# git: torchreid comes from git; build-essential: its Cython extension; libgl1/libglib2.0-0: OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git build-essential libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /usr/local/bin/uv

WORKDIR /app
# Dependencies first (a separate layer: code changes do not reinstall PyTorch).
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project ${EXTRAS}
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev ${EXTRAS}

VOLUME ["/data"]
EXPOSE 8090
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "homeguard"]
CMD ["run"]
