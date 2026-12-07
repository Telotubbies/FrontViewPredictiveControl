# Reproducible Multi-Language Development Container for FrontViewPredictiveControl
# Base: Ubuntu 24.04 + CUDA 12.4 + TensorRT + C++20 (CMake/Ninja/Clang) + Rust stable + Python 3.12

FROM nvidia/cuda:12.4.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"

# System build tools, C++20 toolchain, FlatBuffers, Python 3.12, and TensorRT headers
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    clang \
    clang-format \
    clang-tidy \
    cmake \
    curl \
    flatbuffers-compiler \
    git \
    libeigen3-dev \
    ninja-build \
    pkg-config \
    python3.12 \
    python3.12-dev \
    python3.12-venv \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Install TensorRT Python/C++ runtime & dev packages (pinned CUDA 12.x series)
RUN python3.12 -m pip install --no-cache-dir --break-system-packages \
    numpy==1.26.4 \
    scipy==1.13.1 \
    pyyaml==6.0.2 \
    pytest==8.3.4 \
    ruff==0.6.9 \
    mypy==1.11.2 \
    types-PyYAML \
    tensorrt==10.4.0

# Install Rust stable toolchain (edition 2021) + clippy + rustfmt
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y \
    --default-toolchain stable \
    --profile minimal \
    && rustup component add clippy rustfmt

WORKDIR /workspace
CMD ["/bin/bash"]
