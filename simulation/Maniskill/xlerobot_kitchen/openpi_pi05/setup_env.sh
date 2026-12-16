#!/usr/bin/env bash
# openpi (215abfb) PyTorch training env for Radeon AI PRO R9700 (gfx1201), native venv.
# Follows pi05_bench/Dockerfile.pi05 (explicit pins from openpi's uv.lock) with the ROCm 7.2.1
# torch wheel already validated on this machine; JAX is CPU-only (checkpoint conversion).
set -euo pipefail
W=${W:-/home/xunwang2/project/xle_pi05}
V=$W/venv
uv venv --python 3.12 $V
uv pip install --python $V/bin/python \
  'torch @ https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torch-2.9.1%2Brocm7.2.1.lw.gitff65f5bc-cp312-cp312-linux_x86_64.whl' \
  'triton @ https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/triton-3.5.1%2Brocm7.2.1.gita272dfa8-cp312-cp312-linux_x86_64.whl' \
  'torchvision @ https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.1/torchvision-0.24.0%2Brocm7.2.1.gitb919bd0c-cp312-cp312-linux_x86_64.whl'
uv pip install --python $V/bin/python \
  "numpy>=1.26,<2" "jax[cpu]==0.5.3" "jaxlib==0.5.3" "augmax>=0.3.4" "dm-tree>=0.1.8" "einops>=0.8.0" \
  "equinox>=0.11.8" "flatbuffers>=24.3.25" "flax==0.10.2" "fsspec[gcs]>=2024.6.0" "imageio>=2.36.1" \
  "jaxtyping==0.2.36" "ml-collections==1.0.0" "numpydantic>=1.6.6" "opencv-python-headless>=4.10.0.84" \
  "orbax-checkpoint==0.11.13" "pillow>=11.0.0" "sentencepiece>=0.2.0" "tqdm-loggable>=0.2" \
  "typing-extensions>=4.12.2" "tyro>=0.9.5" "wandb>=0.19.1" "filelock>=3.16.1" "beartype==0.19.0" \
  "chex==0.1.90" "treescope>=0.1.7" "transformers==4.53.2" "rich>=14.0.0" "polars>=1.30.0" \
  "safetensors>=0.4.5" "etils[epath]>=1.9.0" "websockets>=11" "msgpack>=1.0" "psutil>=6.0"
uv pip install --python $V/bin/python --no-deps "lerobot @ git+https://github.com/huggingface/lerobot@0cf864870cf29f4738d3ade893e6fd13fbd7cdb5"
uv pip install --python $V/bin/python \
  "numpy==1.26.4" "huggingface-hub==0.32.3" "datasets==3.6.0" "av==17.0.0" "pyarrow==20.0.0" \
  "diffusers==0.33.1" "draccus==0.10.0" "jsonlines" "termcolor" "deepdiff" "pynput" "zarr==3.0.8" "imageio-ffmpeg" \
  "gymnasium==0.29.1" "torchcodec==0.4.0" "rerun-sdk==0.23.1" "pandas==2.2.3"
uv pip install --python $V/bin/python --no-deps $W/openpi/packages/openpi-client -e $W/openpi
cp -r $W/openpi/src/openpi/models_pytorch/transformers_replace/* $V/lib/python3.12/site-packages/transformers/
$V/bin/python -c "import torch, openpi, lerobot; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())"
