# GPU image: TensorRT for both models, FFmpeg (SRT + recorder), the web pages.
# Engines are not baked in: they depend on the GPU, so the entrypoint builds them on first start.
FROM nvidia/cuda:12.4.1-base-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Build the venv in its own stage so the files removed below never reach the final image.
FROM base AS build
RUN python3.11 -m venv /opt/venv && pip install --no-cache-dir -U pip

# torch first from the CUDA 12.4 index, so Ultralytics does not pull a CUDA 13 build that
# needs a newer driver (and cuda-bindings 13, which breaks the TensorRT shuttle path).
RUN pip install --no-cache-dir "torch==2.6.*" "torchvision==0.21.*" \
        --index-url https://download.pytorch.org/whl/cu124

WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable: operator_api serves /app/web relative to the source tree.
RUN pip install --no-cache-dir -e ".[models,trt,perf]" "cuda-bindings>=12.6,<12.9" "onnx>=1.14"

# Drop what this image never uses:
# - triton (only torch.compile needs it)
# - Ultralytics' GUI opencv-python, which shares cv2/ with the headless build we depend on,
#   so both are removed and headless reinstalled at the same version
# - TensorRT builder resources for Windows-target engines (~2.8 GB)
RUN SITE=/opt/venv/lib/python3.11/site-packages \
    && CV=$(pip show opencv-python-headless | awk '/^Version:/{print $2}') \
    && pip uninstall -y triton opencv-python opencv-python-headless \
    && pip install --no-cache-dir --no-deps "opencv-python-headless==$CV" \
    && rm -f $SITE/tensorrt_libs/libnvinfer_builder_resource_win_* \
    && find /opt/venv -name __pycache__ -prune -exec rm -rf {} +

FROM base
COPY --from=build /opt/venv /opt/venv
WORKDIR /app
COPY --from=build /app /app
COPY config ./config
COPY web ./web
COPY tools ./tools
COPY docker/entrypoint.sh /usr/local/bin/hud-entrypoint
RUN chmod +x /usr/local/bin/hud-entrypoint

ENTRYPOINT ["hud-entrypoint"]
CMD ["python", "-m", "hud.supervisor"]
