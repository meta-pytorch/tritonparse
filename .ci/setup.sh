#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Local development only. GitHub Actions uses test.sh and needs no toolkit.
set -eo pipefail

CONDA_ENV=${CONDA_ENV:-tritonparse}
PYTHON_VERSION=${PYTHON_VERSION:-3.14}
CUDA_VERSION=${CUDA_VERSION:-13.4}
CUDA_HOME=${CUDA_HOME:-"$HOME/opt/cuda-$CUDA_VERSION"}
if [[ -z ${CONDA_HOME:-} ]]; then
    if command -v conda >/dev/null; then
        CONDA_HOME=$(conda info --base)
    else
        CONDA_HOME=/opt/miniconda3
    fi
fi
if [[ ! -f $CONDA_HOME/etc/profile.d/conda.sh ]]; then
    echo 'Install Conda or set CONDA_HOME to an existing installation.' >&2
    exit 1
fi
# shellcheck disable=SC1091
source "$CONDA_HOME/etc/profile.d/conda.sh"
if ! conda env list | awk '{print $1}' | grep -Fxq "$CONDA_ENV"; then
    conda create -n "$CONDA_ENV" "python=$PYTHON_VERSION" pip -y -c conda-forge
fi
conda activate "$CONDA_ENV"
if [[ $(python -c 'import sys; print(sys.prefix)') != "$CONDA_PREFIX" ]]; then
    echo "python is not from $CONDA_PREFIX" >&2
    exit 1
fi

if [[ ${INSTALL_CUDA:-true} == true ]]; then
    root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
    CUDA_HOME="$CUDA_HOME" bash "$root/tritonparse/bisect/scripts/install_cuda.sh" "$CUDA_VERSION"
    echo "CUDA installed at $CUDA_HOME. For source builds set CUDA_HOME and add its bin directory to PATH."
fi

# Wheel channels are keyed by major/minor, not the toolkit patch release.
IFS=. read -r major minor _ <<< "$CUDA_VERSION"
python -m pip install --pre torch --index-url "https://download.pytorch.org/whl/nightly/cu${major}${minor}"
python -m pip install packaging numpy
python -c 'import torch; print(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")'
