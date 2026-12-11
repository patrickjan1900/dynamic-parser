#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

echo "Creating Python 3.12 environment..."
python3.12 -m venv .venv
source .venv/bin/activate

echo "Upgrading pip..."
python -m pip install --upgrade pip setuptools wheel

echo "Installing PaddlePaddle GPU..."
python -m pip install \
    paddlepaddle-gpu==3.2.2 \
    -i https://www.paddlepaddle.org.cn/packages/stable/cu129/

echo "Installing project dependencies..."
python -m pip install -r requirements.txt

echo "Verifying installation..."
python - <<'PY'
import paddle
import docling
import paddleocr
import pymongo

print("Paddle:", paddle.__version__)
print("CUDA enabled:", paddle.is_compiled_with_cuda())
print("GPU count:", paddle.device.cuda.device_count())
print("Docling:", docling.__version__)
print("PaddleOCR:", paddleocr.__version__)

if not paddle.is_compiled_with_cuda():
    raise RuntimeError("Paddle GPU support unavailable")

if paddle.device.cuda.device_count() < 1:
    raise RuntimeError("No CUDA GPU detected")

print("Setup successful.")
PY

echo "Activate using: source .venv/bin/activate"
