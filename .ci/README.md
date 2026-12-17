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

`run-tests.sh` accepts `CONDA_ENV`. Set `TEST_TYPE=cpu`, `TEST_TYPE=cuda` (or `gpu`), or `TEST_TYPE=all` (the default). `COVERAGE=true` enables coverage reporting and `VERBOSE=false` disables verbose discovery.

## GPU CI coverage

The GitHub Actions workflow tests the upstream Triton nightly on A10G, H100 and MI350, and PyTorch's bundled Triton on A10G. See [test.yml](../.github/workflows/test.yml) for the runner labels and Python environments.
