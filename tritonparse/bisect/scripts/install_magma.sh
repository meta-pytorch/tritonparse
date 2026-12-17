#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# install_magma.sh - Install MAGMA into CUDA_HOME
#
# Based on pytorch/.ci/docker/common/install_magma.sh but installs into
# CUDA_HOME instead of /usr/local/cuda-*.
#
# Environment Variables:
#   CUDA_HOME   Installation directory (required)

set -eou pipefail

if [ -z "$CUDA_HOME" ]; then
  echo "ERROR: CUDA_HOME is not set"
  exit 1
fi

# The prebuilt archive only contains x86-64 objects. On another architecture
# (for example aarch64) it would leave libraries in CUDA_HOME that cannot be
# linked, so skip; PyTorch builds without MAGMA when it does not find it.
targetarch=${TARGETARCH:-$(uname -m)}
if [ "${targetarch}" != 'amd64' ] && [ "${targetarch}" != 'x86_64' ]; then
  echo "No prebuilt MAGMA archive for ${targetarch}, skipping"
  exit 0
fi

if [[ -f $CUDA_HOME/magma/include/magma.h &&
      ( -f $CUDA_HOME/magma/lib/libmagma.a || -f $CUDA_HOME/magma/lib/libmagma.so ) ]]; then
  echo "MAGMA already installed at $CUDA_HOME/magma, skipping"
  exit 0
fi
if [[ -e $CUDA_HOME/magma || -L $CUDA_HOME/magma ]]; then
  echo "Refusing to overwrite incomplete MAGMA installation at $CUDA_HOME/magma" >&2
  exit 1
fi

# MAGMA archives are keyed by the CUDA release, not the toolkit patch.
IFS=. read -r major minor _ <<< "$1"
cuda_version_nodot=${major}${minor}

MAGMA_VERSION="2.6.1"
magma_archive="magma-cuda${cuda_version_nodot}-${MAGMA_VERSION}-1.tar.bz2"

tmp_dir=''
rc=''
trap 'rc=$?; set +e; rm -rf -- "$tmp_dir"; exit "$rc"' EXIT
tmp_dir=$(mktemp -d "$CUDA_HOME/.bisect-magma.XXXXXXXX")
(
  cd "$tmp_dir"
  curl --retry 3 -fOLsS "https://ossci-linux.s3.us-east-1.amazonaws.com/${magma_archive}"
  tar -xf "$magma_archive"
  mkdir magma
  mv include lib magma/
)
mv -T -- "$tmp_dir/magma" "$CUDA_HOME/magma"

echo "MAGMA ${MAGMA_VERSION} installed to ${CUDA_HOME}/magma"
