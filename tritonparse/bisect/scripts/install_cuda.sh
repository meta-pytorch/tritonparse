#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Install the PyTorch bisect toolkit at CUDA_HOME, without replacing an existing install.
# CUTRACER_INSTALL_CUDA can point to a local copy of the pinned CUTracer script.

set -euo pipefail

: "${CUDA_HOME:?Set CUDA_HOME to a dedicated toolkit directory}"
if [[ $# != 1 || ! $1 =~ ^([0-9]+\.[0-9]+)(\.[0-9]+)?$ ]]; then
  echo "Usage: install_cuda.sh MAJOR.MINOR[.PATCH]" >&2
  exit 1
fi
version=${BASH_REMATCH[1]}
case "${TARGETARCH:-$(uname -m)}" in
  amd64|x86_64) arch=x86_64 ;;
  arm64|aarch64|sbsa) arch=aarch64 ;;
  *) echo "Unsupported CUDA architecture: ${TARGETARCH:-$(uname -m)}" >&2; exit 1 ;;
esac

# Check both pre-existing installations and CUTracer's output before using them.
check_toolkit() {
  local home=$1 output file
  local files=(include/cuda.h include/cuda_runtime.h lib64/libcudart.so
               include/cudnn.h lib64/libcudnn.so include/cusparseLt.h lib64/libcusparseLt.so)
  if [[ $version != 12.4 ]]; then
    files+=(include/nvshmem.h lib64/libnvshmem_host.so lib64/libnvshmem_device.a)
  fi
  for file in "${files[@]}"; do
    if [[ ! -f $home/$file ]]; then
      echo "Missing $home/$file" >&2
      return 1
    fi
  done
  if ! output=$("$home/bin/nvcc" --version) ||
     [[ ! $output =~ release[[:space:]]+([0-9]+\.[0-9]+)(,|[[:space:]]|$) || ${BASH_REMATCH[1]:-} != "$version" ]]; then
    echo "Expected nvcc release $version at $home/bin/nvcc" >&2
    return 1
  fi
}

if [[ -e $CUDA_HOME || -L $CUDA_HOME ]]; then
  shopt -s nullglob dotglob
  entries=("$CUDA_HOME"/*)
  if [[ ! -d $CUDA_HOME || -L $CUDA_HOME || ${#entries[@]} != 0 ]]; then
    if ! check_toolkit "$CUDA_HOME"; then
      echo "Refusing to overwrite CUDA_HOME=$CUDA_HOME. Choose an empty directory for CUDA $version." >&2
      exit 1
    fi
    echo "CUDA $version already installed at $CUDA_HOME, skipping"
    exit 0
  fi
fi

# CUTracer starts at 12.6. Keep the original 12.4-only recipe for older bisects.
install_124() {
  local base=https://developer.download.nvidia.com/compute platform=x86_64 suffix='' path archive
  if [[ $arch == aarch64 ]]; then
    platform=sbsa
    suffix=_sbsa
  fi
  curl -fsSL --retry 3 -o cuda.run "$base/cuda/12.4.1/local_installers/cuda_12.4.1_550.54.15_linux$suffix.run"
  bash cuda.run --toolkit --silent --toolkitpath="$toolkit"
  for path in "cudnn/redist/cudnn/linux-$platform/cudnn-linux-${platform}-9.1.0.70_cuda12-archive" \
              "cusparselt/redist/libcusparse_lt/linux-$platform/libcusparse_lt-linux-${platform}-0.6.2.3-archive"; do
    archive=${path##*/}
    curl -fsSL --retry 3 -O "$base/$path.tar.xz"
    tar xf "$archive.tar.xz"
    cp -a "$archive/include/." "$toolkit/include/"
    cp -a "$archive/lib/." "$toolkit/lib64/"
  done
}

# Verify the private copy we will execute, whether from a checkout or GitHub.
revision=fd7fa110a9ba7496a20218a2fc6024a3f2246127
sha256=3bbc44b85e0a8eda51ae12d5ec321e6883cc1dc7ecb054b2bfdf253256550405
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
get_installer() {
  local candidate
  for candidate in "${CUTRACER_INSTALL_CUDA:-}" \
                   "$script_dir/../../../../../triton/tools/CUTracer/scripts/install_cuda.sh" \
                   "$script_dir/../../../../CUTracer/scripts/install_cuda.sh"; do
    if [[ -f $candidate ]]; then
      cat "$candidate" > "$stage/install_cuda.sh"
      if sha256sum --check --status <<< "$sha256  $stage/install_cuda.sh"; then
        return
      fi
    fi
  done
  curl -fsSL --retry 3 -o "$stage/install_cuda.sh" \
    "https://raw.githubusercontent.com/facebookexperimental/CUTracer/$revision/scripts/install_cuda.sh"
  sha256sum --check <<< "$sha256  $stage/install_cuda.sh"
}

# CUTracer removes cuda and cuda-X.Y under its prefix, and cleans its working
# directory and /tmp/$USER/cuda_install. Give it private paths for all three.
stage=''
scratch=''
rc=''
trap 'rc=$?; set +e; rm -rf -- "$stage" "$scratch"; exit "$rc"' EXIT
parent=$(dirname -- "$CUDA_HOME")
mkdir -p -- "$parent"
parent=$(cd -- "$parent" && pwd)
stage=$(mktemp -d "$parent/.bisect-cuda.XXXXXXXX")
toolkit=$stage/cuda-$version
if [[ $version == 12.4 ]]; then
  (cd "$stage" && install_124)
else
  get_installer
  scratch=$(mktemp -d /tmp/bisect-cuda.XXXXXXXX)
  (
    cd "$stage"
    USER=${scratch##*/} CUDA_INSTALL_PREFIX=$stage TARGETARCH=$arch INSTALL_NCCL=0 \
      bash install_cuda.sh "$version"
  )
fi
check_toolkit "$toolkit"
mv -T -- "$toolkit" "$CUDA_HOME"
