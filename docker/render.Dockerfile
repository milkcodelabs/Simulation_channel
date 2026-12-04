# Portable render image: the same entry point on Michael's PC (Docker + NVIDIA
# Container Toolkit) and on a rented GPU box.
#
#   docker build -f docker/render.Dockerfile -t simchan-render .
#   docker run --gpus all -v $PWD/runs:/work/runs simchan-render \
#       render specs/examples/speed-vs-energy.yaml
#
# Untested so far; the bpy-wheel and local-Blender paths are what has been run.
FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

ARG BLENDER_VERSION=4.5.5
ARG BLENDER_SERIES=4.5
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils python3 python3-pip python3-venv ffmpeg \
        libx11-6 libxi6 libxxf86vm1 libxfixes3 libxrender1 libxkbcommon0 libgl1 libegl1 libsm6 \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://download.blender.org/release/Blender${BLENDER_SERIES}/blender-${BLENDER_VERSION}-linux-x64.tar.xz \
        | tar -xJ -C /opt && ln -s /opt/blender-${BLENDER_VERSION}-linux-x64/blender /usr/local/bin/blender

WORKDIR /work
COPY pyproject.toml README.md ./
COPY src ./src
COPY specs ./specs
RUN python3 -m venv /venv && /venv/bin/pip install --no-cache-dir -e .
ENV PATH=/venv/bin:$PATH
ENTRYPOINT ["simchan"]
