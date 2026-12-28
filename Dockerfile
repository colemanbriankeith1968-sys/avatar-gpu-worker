# syntax=docker/dockerfile:1
# Commercial Avatar Platform — Milestone 2 GPU worker
# Primary: Ditto (Apache-2.0, antgroup/ditto-talkinghead)
# Fallback: MuseTalk 1.5, selected at runtime with MODEL_BACKEND=musetalk
#
# Build must be linux/amd64. Docker is not installed on the dev box, so this
# image is built remotely (RunPod GitHub integration, or a registry build).
# Weights are NOT baked in. They load from /runpod-volume/models when a
# network volume is attached, otherwise they download on cold start.
#
# RunPod GitHub builder notes:
# - Public nvidia/cuda base image (linux/amd64).
# - docker build must finish within 30 minutes; weights stay out of the image.
# - Python 3.10 pins: latest librosa, scikit-image, and cuda-python dropped 3.10.

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_EXTRA_INDEX_URL=https://pypi.nvidia.com \
    MODEL_BACKEND=ditto \
    MODEL_ROOT=/runpod-volume/models \
    MODEL_CACHE=/models \
    ALLOW_MODEL_DOWNLOAD=1 \
    DITTO_REPO=/opt/ditto-talkinghead \
    MUSETALK_REPO=/opt/MuseTalk

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.10 python3.10-venv python3.10-dev python3-pip \
        build-essential \
        git git-lfs ffmpeg libgl1 libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && python -m pip install --upgrade pip setuptools wheel uv \
    && git lfs install

WORKDIR /app

# PyTorch CUDA 12.1 wheels. TensorRT 8.6.1 matches the published Ditto engines.
# tensorrt 8.6.1 is an sdist metapackage; the real libs live on pypi.nvidia.com.
RUN uv pip install --system --no-cache \
        torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 \
        --index-url https://download.pytorch.org/whl/cu121 \
    && uv pip install --system --no-cache \
        --extra-index-url https://pypi.nvidia.com \
        --index-strategy unsafe-best-match \
        runpod==1.7.7 \
        numpy==1.26.4 \
        scipy==1.13.1 \
        librosa==0.10.2.post1 \
        soundfile==0.12.1 \
        tqdm==4.66.5 \
        filetype==1.2.0 \
        imageio==2.35.1 \
        imageio-ffmpeg==0.5.1 \
        opencv-python-headless==4.10.0.84 \
        opencv-contrib-python-headless==4.10.0.84 \
        scikit-image==0.24.0 \
        huggingface-hub==0.26.5 \
        requests==2.32.3 \
        cuda-python==12.6.2.post1 \
        colored==2.2.4 \
        polygraphy==0.49.9 \
        cython==3.0.11 \
        onnxruntime-gpu==1.18.0 \
        mediapipe==0.10.21 \
        tensorrt==8.6.1.post1 \
        diffusers==0.30.2 \
        transformers==4.39.2 \
        accelerate==0.28.0 \
        einops==0.8.1 \
        omegaconf==2.3.0

RUN git clone --depth 1 https://github.com/antgroup/ditto-talkinghead.git ${DITTO_REPO} \
    && cd ${DITTO_REPO} \
    && python -c "from core.utils.blend import blend_images_cy; print('ditto cython blend compiled')"

# MuseTalk 1.5 fallback. Code is MIT; commercial use of the released weights
# still needs the HDTF confirmation noted in the MuseTalk README.
# Do not pip-install MuseTalk requirements.txt here: it pins numpy==1.23.5 and
# tensorflow==2.12.0, which conflict with the Ditto stack and can exceed
# RunPod's 30-minute Docker build timeout.
RUN git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git ${MUSETALK_REPO}

COPY src /app/src
COPY scripts /app/scripts
RUN chmod +x /app/scripts/*.sh

ENV PYTHONPATH=/app/src:/app:/opt/ditto-talkinghead:/opt/MuseTalk

# NVIDIA CUDA images set ENTRYPOINT to nvidia_entrypoint.sh, which can abort
# the container on driver checks before the handler starts. Clear it so CMD runs.
ENTRYPOINT []
CMD ["python", "-u", "/app/src/handler.py"]
