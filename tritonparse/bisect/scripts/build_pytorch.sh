#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# build_pytorch.sh - Build and install PyTorch from source
#
# This script builds PyTorch via editable pip install. It assumes
# dependencies have already been installed by prepare_build_pytorch.sh.
#
# Environment Variables (set by the caller):
#   PYTORCH_SRC_DIR  Path to the PyTorch source checkout (required)
#   VISION_SRC_DIR   Path to the torchvision source checkout (required)
#   USE_UV           Use uv package manager instead of pip (default: 0)
#   CUDA_HOME        CUDA toolkit directory (required)

set -e

if [ -z "$PYTORCH_SRC_DIR" ]; then
  echo "ERROR: PYTORCH_SRC_DIR is not set"
  exit 1
fi

if [ -z "$VISION_SRC_DIR" ]; then
  echo "ERROR: VISION_SRC_DIR is not set"
  exit 1
fi

if [ -z "$CUDA_HOME" ]; then
  echo "ERROR: CUDA_HOME is not set"
  exit 1
fi
export CUDA_HOME
targetarch=${TARGETARCH:-$(uname -m)}
if [[ ( $targetarch == amd64 || $targetarch == x86_64 ) && -d $CUDA_HOME/magma ]]; then
  export MAGMA_HOME=${MAGMA_HOME:-$CUDA_HOME/magma}
fi

USE_UV=${USE_UV:-0}

if [[ "$USE_UV" == "1" ]]; then
  PIP="uv pip"
else
  PIP="pip"
fi


# Disable some builds to save build time
export BUILD_TEST=0
export USE_FLASH_ATTENTION=0
export USE_MEM_EFF_ATTENTION=0
export USE_NCCL=0
export USE_MKLDNN=0

echo "Setting CUDA HOME and path..."

export PATH=$CUDA_HOME/bin:$PATH
nvcc --version

echo "Building PyTorch..."
cd "$PYTORCH_SRC_DIR"
if [[ "$USE_UV" == "1" ]]; then
  CMAKE_PREFIX_PATH="${VIRTUAL_ENV}:${CMAKE_PREFIX_PATH}" \
    $PIP install --no-build-isolation -e .
else
  CMAKE_PREFIX_PATH="${CONDA_PREFIX:-"$(dirname "$(which conda)")/../"}:${CMAKE_PREFIX_PATH}" \
    $PIP install --no-build-isolation -e .
fi

# Build torchvision
if [ ! -d "$VISION_SRC_DIR" ]; then
  echo "ERROR: torchvision not found at $VISION_SRC_DIR"
  echo "Set VISION_SRC_DIR to an existing torchvision checkout."
  exit 1
fi
echo "Building torchvision..."
cd "$VISION_SRC_DIR"
$PIP install --no-build-isolation -e "$VISION_SRC_DIR"

echo "PyTorch build completed successfully."
