# Local development and CI

## Local CUDA setup

On Linux, start with Conda, a C/C++ build toolchain, Git, curl, wget and tar with xz support. `setup.sh` creates the named Conda environment if it is missing. It does not install system packages, modify shell profiles or run scripts as root.

```bash
export CONDA_ENV=tritonparse
export CUDA_VERSION=13.4
export CUDA_HOME="$HOME/opt/cuda-$CUDA_VERSION"
bash .ci/setup.sh
export PATH="$CUDA_HOME/bin:$PATH"
bash .ci/install-project.sh
TEST_TYPE=all bash .ci/run-tests.sh
```

- Set `CONDA_HOME` if Conda is not on `PATH` or in `/opt/miniconda3`. `PYTHON_VERSION` defaults to 3.14 for new environments.
- `INSTALL_CUDA=false` skips toolkit installation. The PyTorch nightly wheel channel still follows `CUDA_VERSION`. The wheel can run without a system toolkit if the host provides a compatible driver.
- Local setup and PyTorch bisects use the same [CUDA wrapper](../tritonparse/bisect/scripts/install_cuda.sh). It runs [CUTracer's installer](https://github.com/facebookexperimental/CUTracer/blob/fd7fa110a9ba7496a20218a2fc6024a3f2246127/scripts/install_cuda.sh) in a private staging directory, with NCCL disabled. CUTracer selects the toolkit and libraries for x86-64 or Arm SBSA. CUDA 12.4 predates the shared installer and has a separate legacy recipe.
- `CUDA_HOME` must be a dedicated, empty directory or an existing complete installation of the requested major/minor version. Pick another directory to switch versions. CUDA patch numbers follow the pinned installer. Set `CUTRACER_INSTALL_CUDA` to use a matching local script. Both checkout and downloaded copies must match the pinned SHA-256. Update the commit and digest together when upgrading.
- To build a particular Triton revision locally instead of using PyTorch's bundled version, run `TRITON_COMMIT=<sha> bash .ci/install-triton.sh` after setup. This is a local source build, not a GitHub Actions step.

## Running tests

`run-tests.sh` accepts a named `CONDA_ENV` or an activated virtual environment. `TEST_TYPE=cpu` includes `tests/cpu`, `tests/ai` and `tests/compat_builder`. Use `TEST_TYPE=cuda` (or `gpu`) for `tests/gpu`, or `TEST_TYPE=all` (the default) for full discovery. `COVERAGE=true` enables coverage reporting and `VERBOSE=false` disables verbose discovery.

## GitHub Actions

[Tests](../.github/workflows/test.yml) resolves one wheel on a CPU runner before the nightly jobs start. The [resolver](triton_nightly_pin.py) uses the latest scheduled `triton-lang/triton` main build with an x86-64 artifact, even if the subsequent Azure publish failed. It checks the public archive against GitHub's SHA-256 before opening it, then selects a wheel matching both the build commit and the interpreter's supported tags, including `cp312-abi3` on CPython 3.14. It never falls back to an unpinned install. It logs builds with missing artifacts and fails CI if no usable build exists within seven days.

| Check | Runner | PyTorch | Triton |
| --- | --- | --- | --- |
| `test-cpu` | Ubuntu | CPU nightly | Upstream wheel |
| `test-a10g-nightly` | A10G | cu134 nightly | Upstream wheel |
| `test-h100-nightly` | H100 | cu134 nightly | Upstream wheel |
| `test-mi350-nightly` | MI350 | rocm10.2 nightly, gfx950 | Upstream wheel |
| `test-a10g-pip` | A10G | cu130 compatibility | PyTorch's pinned dependency |

The [shared setup](test.sh) uses fresh uv environments without uploading dependency caches. NVIDIA jobs use a Python image with a C compiler and the host GPU driver. On older hosts the cu134 jobs extract the checksum-pinned CUDA compatibility libraries without installing a system toolkit. The MI350 job runs directly on the host. Nightly jobs check the installed Triton distribution's commit and reject PyTorch builds older than seven days; the independent cu130 compatibility job has no freshness requirement.

Every GPU job checks its device and runs a small computation before test discovery. NVIDIA jobs also require a real `nvdisasm`, SASS instructions mapped to Python source and identical SASS after parsing in all three compression modes. Virtual-target capture tests code generation, not execution on the virtual device.
