#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Run in an ephemeral CI environment. No shared GPU or package caches.
set -euo pipefail

# Container checkout uses a temporary HOME. Keep setuptools-scm working after
# checkout without changing the runner's persistent Git configuration.
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=safe.directory GIT_CONFIG_VALUE_0="$GITHUB_WORKSPACE"
uv venv --python "$PYTHON_VERSION" "$RUNNER_TEMP/venv"
# shellcheck disable=SC1091
source "$RUNNER_TEMP/venv/bin/activate"
unset UV_PYTHON

# The R580 driver is sufficient to start the container. On older hosts use
# NVIDIA's matching user-mode driver for PTX JIT; no nvcc/toolkit install.
if [[ "$TORCH_TAG" == cu* ]]; then
    nvidia-smi
    if [[ "$TORCH_TAG" == cu134 ]] && ! python .ci/verify_runtime.py --check-driver; then
        package=cuda-compat-13-4_615.71.10-1_amd64.deb
        curl -fsSL --retry 3 "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/$package" -o "$RUNNER_TEMP/$package"
        echo "f0719fee53df1cfb196bc8bfdcbb84e9d652c8322828baa2c69de343d3aff21c  $RUNNER_TEMP/$package" | sha256sum --check
        dpkg-deb -x "$RUNNER_TEMP/$package" "$RUNNER_TEMP/cuda"
        export LD_LIBRARY_PATH="$RUNNER_TEMP/cuda/usr/local/cuda-13.4/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
fi

args=(--prerelease allow --index-url "https://download.pytorch.org/whl/nightly/$TORCH_TAG")
if [[ "$TORCH_TAG" == cu130 ]]; then
    # This independent job has no nightly-wheel dependency or SHA output.
    export TRITON_SHA=""
else
    # Never install two distributions that both own the triton/ package.
    : "${TRITON_SHA:?missing upstream wheel commit}"
    printf '%s\n' triton pytorch-triton triton-rocm > "$RUNNER_TEMP/exclude.txt"
    args+=(--exclude "$RUNNER_TEMP/exclude.txt")
fi
if [[ "$TORCH_TAG" == rocm10.2 ]]; then
    # PyTorch requests device-all; this runner only needs MI350 libraries.
    echo 'rocm[device-gfx950,libraries]==10.2.*' > "$RUNNER_TEMP/overrides.txt"
    args+=(--override "$RUNNER_TEMP/overrides.txt")
fi
uv pip install "${args[@]}" torch
if [[ -n "$TRITON_SHA" ]]; then
    # Both actions/download-artifact and this step run in the job workspace.
    uv pip install --no-deps wheelhouse/*.whl
fi
uv pip install packaging numpy -e '.[test]'
python .ci/verify_runtime.py

if [[ "$TORCH_TAG" == cpu ]]; then
    TEST_TYPE=cpu bash .ci/run-tests.sh
else
    TEST_TYPE=gpu bash .ci/run-tests.sh
fi
