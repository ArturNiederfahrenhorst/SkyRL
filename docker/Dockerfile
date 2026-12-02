FROM anyscale/ray:2.57.0-py312-cu130

RUN sudo apt-get update -y && sudo apt-get install -y wget kmod libxml2 build-essential libnuma-dev

RUN curl -LsSf https://astral.sh/uv/0.9.4/install.sh | sh
# The uv installer writes to ~/.local/bin, which this base (unlike the slim images)
# leaves off PATH. Without this, `uv` is not found either by the build steps below or
# by the CI entrypoints at runtime.
ENV PATH=/home/ray/.local/bin:${PATH}
RUN echo "export RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook" >> /home/ray/.bashrc

RUN sudo apt-get update \
    && sudo apt-get install -y openssh-server iputils-ping net-tools iproute2 traceroute netcat \
    libopenexr-dev libxi-dev libglfw3-dev libglew-dev libomp-dev libxinerama-dev libxcursor-dev tzdata \
    && sudo apt-get clean && sudo rm -rf /var/lib/apt/lists/*

RUN sudo apt update && sudo apt install --fix-broken && sudo apt install -y default-jre-headless openjdk-8-jdk \
    && sudo apt-get clean \
    && sudo rm -rf /var/lib/apt/lists/*

# Restore NVIDIA's CUDA apt repo: the cu130 base has cuda-keyring installed but an empty
# /etc/apt/sources.list.d/ (see Dockerfile.megatron).
RUN wget -q https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb \
    && sudo dpkg -i --force-confmiss cuda-keyring_1.1-1_all.deb && rm cuda-keyring_1.1-1_all.deb

# A CUDA compile toolkit (nvcc, its headers, cccl, cudart) newer than the base image's 13.0, under
# /usr/local/cuda-13.5. SkyRL points CUDA_HOME at the newest /usr/local/cuda-<major>.<minor>
# (skyrl/backends/skyrl_train/patches/cuda/toolkit.py), so TileLang, flashinfer's JIT and torch's
# extension builder compile with it. Installing it repoints the /usr/local/cuda alternative, which
# PATH and LD_LIBRARY_PATH go through; setting that back keeps the base image's 13.0 runtime
# libraries on LD_LIBRARY_PATH.
RUN sudo apt-get update && sudo apt-get install -y cuda-minimal-build-13-5 \
    && sudo update-alternatives --set cuda /usr/local/cuda-13.0 \
    && sudo apt-get clean && sudo rm -rf /var/lib/apt/lists/*
