# The deployable image: the online NeRF viewer on CPU, built from this repository's own (patched) nerfstudio.
# No GPU and no private registry. The trained model is not in git: start.sh downloads it when the container starts,
# from the address in MODEL_ARCHIVE_SECRET_URL (see .env.example).
#
# The GPU research toolkit (COLMAP, GLOMAP, CUDA) is Dockerfile.dev; deploy-acr.ps1 builds that one.

FROM python:3.10-slim-bookworm AS build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=300 PIP_RETRIES=10 BUILD_NO_CUDA=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*
RUN python -m venv /venv
ENV PATH=/venv/bin:$PATH
# CPU-only PyTorch first; the constraints keep the nerfstudio install from replacing it with the much larger CUDA
# build, and hold Pillow on 10.x (nerfstudio's image loader calls an encoder API that Pillow 11+ changed).
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu torchvision==0.20.1+cpu \
    && printf 'torch==2.5.1\ntorchvision==0.20.1\nPillow<11\n' > /tmp/constraints.txt
WORKDIR /src
COPY pyproject.toml README.md ./
COPY nerfstudio/ ./nerfstudio/
RUN pip install --constraint /tmp/constraints.txt .

FROM python:3.10-slim-bookworm
ENV PATH=/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONUTF8=1
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 viewer
COPY --from=build /venv /venv
# nerfacto's image-quality metric (LPIPS) needs AlexNet weights (233 MB). Baked in, so a container start doesn't
# download them from pytorch.org every time.
ENV TORCH_HOME=/opt/torch
RUN python -c "import torchvision; torchvision.models.alexnet(weights=torchvision.models.AlexNet_Weights.DEFAULT)" \
    && chmod -R a+rX /opt/torch
WORKDIR /app
COPY run_online_sample_viewer.py start.py ./
RUN chown viewer /app
USER viewer
EXPOSE 7007
HEALTHCHECK --start-period=180s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://localhost:' + os.environ.get('PORT', '7007') + '/', timeout=5)"
CMD ["python", "start.py"]
