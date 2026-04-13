#!/bin/bash
# Setup environment for VLA drone dual-system training
# Run: bash scripts/setup_env.sh

set -e

echo "=== Installing core dependencies ==="
pip install transformers>=4.45.0 \
    peft>=0.13.0 \
    accelerate>=0.34.0 \
    bitsandbytes>=0.44.0 \
    datasets>=3.0.0 \
    trl>=0.11.0 \
    qwen-vl-utils \
    h5py \
    scipy \
    scikit-learn \
    tqdm \
    pillow \
    einops

echo "=== Environment setup complete ==="
pip list | grep -iE "transformers|peft|accelerate|bitsandbytes|torch|trl"
