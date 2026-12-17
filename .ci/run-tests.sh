#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
set -eo pipefail

# CI activates a fresh uv venv. Local callers can still select a Conda env.
if [[ -n ${CONDA_ENV:-} ]]; then
    if [[ -z ${CONDA_HOME:-} ]]; then
        if command -v conda >/dev/null; then
            CONDA_HOME=$(conda info --base)
        else
            CONDA_HOME=/opt/miniconda3
        fi
    fi
    # shellcheck disable=SC1091
    source "$CONDA_HOME/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
elif [[ -z ${VIRTUAL_ENV:-} ]]; then
    echo 'Activate a virtual environment or set CONDA_ENV' >&2
    exit 1
fi

case "${TEST_TYPE:-all}" in
    cpu) suites=(tests/cpu tests/ai tests/compat_builder) ;;
    cuda|gpu) suites=(tests/gpu) ;;
    all) suites=(tests) ;;
    *) echo 'Expected TEST_TYPE=cpu, cuda, gpu or all' >&2; exit 1 ;;
esac
if [[ ${TEST_TYPE:-all} != cpu ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi
flags=()
if [[ ${VERBOSE:-true} == true ]]; then
    flags+=(-v)
fi
runner=(python)
if [[ ${COVERAGE:-false} == true ]]; then
    python -m coverage erase
    runner+=( -m coverage run --append )
fi
for suite in "${suites[@]}"; do
    echo "Running $suite"
    "${runner[@]}" -m unittest discover -s "$suite" -t . "${flags[@]}"
done
if [[ ${COVERAGE:-false} == true ]]; then
    python -m coverage report
    python -m coverage xml
fi
