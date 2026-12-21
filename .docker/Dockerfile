# Forrest dev container: Python 3.11 + the root requirements.txt (tendons and mujoco as editable installs).
# The repository is bind-mounted at /forrest at runtime, so the editable installs point at the live checkout.
FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    sudo git g++ libgl1 libegl1 libglfw3 libosmesa6 libxrender1 libxext6 libsm6 libx11-6 libxcursor1 libxinerama1 \
    libxi6 libxrandr2 libglu1-mesa x11-apps \
    && rm -rf /var/lib/apt/lists/*

# Only the two packages are copied (.dockerignore keeps the meshes, docs and outputs out of the build context).
WORKDIR /forrest
COPY requirements.txt ./
COPY tendons ./tendons
COPY core ./core
COPY mujoco ./mujoco
# torch: CUDA wheels on hosts with an NVIDIA GPU, CPU wheels otherwise (container.bash / container.ps1 pick one).
# It is pinned in the same call: on its own, an unpinned dependency (torchvision via rsl-rl-lib) upgrades it to the newest
# PyPI build, which ignores TORCH_INDEX_URL.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
RUN pip install --no-cache-dir -r requirements.txt "torch==2.8.0" \
    --index-url ${TORCH_INDEX_URL} --extra-index-url https://pypi.org/simple

ENV MUJOCO_GL=egl

FROM base AS dev
ARG USERNAME=devuser
ARG UID=1000
ARG GID=1000
RUN groupadd --gid ${GID} ${USERNAME} \
    && useradd --uid ${UID} --gid ${GID} --create-home --shell /bin/bash ${USERNAME} \
    && echo "${USERNAME} ALL=(root) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 440 /etc/sudoers.d/${USERNAME}
USER ${USERNAME}
WORKDIR /forrest
CMD ["sleep", "infinity"]
