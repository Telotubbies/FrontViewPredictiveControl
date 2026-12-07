# Reproducible CARLA Client & Evaluation Runtime Container
# Base: Ubuntu 24.04 + CUDA 12.4 runtime + Python 3.12 + native C++ shared library support

FROM nvidia/cuda:12.4.1-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    CARLA_HOST=127.0.0.1 \
    CARLA_PORT=2000 \
    PYTHONPATH=/workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    libstdc++6 \
    python3.12 \
    python3.12-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m pip install --no-cache-dir --break-system-packages \
    numpy==1.26.4 \
    scipy==1.13.1 \
    pyyaml==6.0.2 \
    opencv-python-headless==4.10.0.84 \
    pytest==8.3.4

WORKDIR /workspace

# Default entrypoint runs leaderboard evaluation against a running CARLA 1.0 server
ENTRYPOINT ["python3.12", "-m", "adas.eval.leaderboard"]
CMD ["--help"]
