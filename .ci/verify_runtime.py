# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Fail before test discovery if the CI job would exercise the wrong runtime."""

import ctypes
import os
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version


def driver_version() -> int:
    cuda = ctypes.CDLL("libcuda.so.1")
    result = ctypes.c_int()
    if cuda.cuInit(0) or cuda.cuDriverGetVersion(ctypes.byref(result)):
        raise RuntimeError("Cannot initialize the CUDA driver")
    print(f"CUDA driver API: {result.value}")
    return result.value


def triton_distribution_version(tag: str) -> str:
    try:
        return version("triton")
    except PackageNotFoundError:
        # Only the compatibility job uses the distribution selected by PyTorch.
        if tag != "cu130":
            raise
        return version("pytorch-triton")


def verify_versions(
    tag: str, sha: str, torch_version: str, triton_version: str
) -> None:
    from packaging.version import Version

    print(f"PyTorch: {torch_version}, Triton: {triton_version}")
    build = Version(torch_version)
    if build.local != tag:
        raise ValueError(f"Expected a {tag} build of PyTorch, got {build}")
    if tag == "cu130":
        # This job deliberately exercises the last cu130 PyTorch/Triton pair.
        return
    if not sha or Version(triton_version).local != f"git{sha[:8]}":
        raise ValueError(f"Expected Triton from {sha}, got {triton_version}")
    if build.dev is None:
        raise ValueError(f"Expected a PyTorch nightly, got {build}")
    date = datetime.strptime(str(build.dev), "%Y%m%d").date()
    age = (datetime.now(timezone.utc).date() - date).days
    if not 0 <= age <= 7:
        raise ValueError(f"Stale or invalid PyTorch nightly: {build}")


def verify_runtime() -> None:
    import torch
    import triton

    tag = os.environ["TORCH_TAG"]
    verify_versions(
        tag,
        os.environ["TRITON_SHA"],
        version("torch"),
        triton_distribution_version(tag),
    )
    print(f"Triton loaded from {triton.__file__}")
    if tag == "cpu":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("No GPU visible to PyTorch")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    if tag.startswith("rocm"):
        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        print(f"HIP: {torch.version.hip}, arch: {arch}")
        if not torch.version.hip or arch != "gfx950":
            raise RuntimeError("Expected an MI350 runner")
    else:
        expected = tuple(map(int, os.environ["TORCH_CUDA_ARCH_LIST"].split(".")))
        actual = torch.cuda.get_device_capability(0)
        print(f"PyTorch CUDA: {torch.version.cuda}, capability: {actual}")
        required_api = 13040 if tag == "cu134" else 13000
        if actual != expected or driver_version() < required_api:
            raise RuntimeError(f"Expected SM {expected} and driver support for {tag}")
    values = torch.arange(8, device="cuda")
    torch.testing.assert_close((values + 1).cpu(), torch.arange(1, 9))


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-driver"]:
        sys.exit(0 if driver_version() >= 13040 else 1)
    verify_runtime()
