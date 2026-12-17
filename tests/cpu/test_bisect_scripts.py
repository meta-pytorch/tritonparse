# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Offline tests of PyTorch bisect preparation, including the CUTracer adapter.

The installer, package manager and downloads are stubbed. No toolkit, network
access or PyTorch checkout is required.
"""

import hashlib
import os
import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional

from tritonparse.bisect.scripts import get_script_path


def _write_executable(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class _ScriptTestCase(unittest.TestCase):
    """Runs a bisect script with stubs for the commands that touch the system."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir()
        self.calls = self.root / "calls.log"
        self.calls.touch()
        # `uname -m` answers with $STUB_MACHINE; anything else is the real uname.
        _write_executable(
            self.bin_dir / "uname",
            'if [ "$1" = "-m" ]; then echo "$STUB_MACHINE"; '
            'else command -p uname "$@"; fi\n',
        )
        _write_executable(self.bin_dir / "pip", 'echo "pip $*" >> "$CALLS"\n')
        _write_executable(
            self.bin_dir / "curl",
            'echo "curl $*" >> "$CALLS"\n'
            'for arg in "$@"; do case "$arg" in http*) touch "${arg##*/}";; esac; '
            "done\n",
        )
        _write_executable(
            self.bin_dir / "tar",
            'echo "tar $*" >> "$CALLS"\nmkdir -p include lib\n'
            "touch include/magma.h lib/libmagma.a\n",
        )

    def run_script(
        self,
        script: Path,
        *args: str,
        machine: str,
        targetarch: Optional[str] = None,
        **env_vars: str,
    ) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        for name in ("TARGETARCH", "USE_UV", "CUDA_VERSION"):
            env.pop(name, None)
        env.update(
            PATH=f"{self.bin_dir}{os.pathsep}{env['PATH']}",
            CALLS=str(self.calls),
            STUB_MACHINE=machine,
        )
        if targetarch is not None:
            env["TARGETARCH"] = targetarch
        env.update(env_vars)
        self.calls.write_text("")
        return subprocess.run(
            ["bash", str(script), *args],
            env=env,
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=60,
        )

    def recorded_calls(self) -> List[str]:
        return self.calls.read_text().splitlines()


class InstallCudaTest(_ScriptTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.home = self.root / "custom cuda"
        self.fixture = self.root / "toolkit"
        for folder in ("bin", "include", "lib64"):
            (self.fixture / folder).mkdir(parents=True)
        _write_executable(
            self.fixture / "bin/nvcc",
            'echo "Cuda compilation tools, release $RELEASE, V$RELEASE.1"\n',
        )
        for name in ("cuda", "cuda_runtime", "cudnn", "cusparseLt", "nvshmem"):
            (self.fixture / "include" / f"{name}.h").touch()
        for name in ("cudart", "cudnn", "cusparseLt", "nvshmem_host"):
            (self.fixture / "lib64" / f"lib{name}.so").touch()
        (self.fixture / "lib64/libnvshmem_device.a").touch()
        self.installer = self.root / "cutracer.sh"
        _write_executable(
            self.installer,
            "set -eu\n"
            '[[ $PWD == "$CUDA_INSTALL_PREFIX" && $PWD != "$CUDA_HOME" ]]\n'
            "[[ -d /tmp/$USER && $USER == bisect-cuda.* ]]\n"
            'echo "CUTracer $1 $TARGETARCH $INSTALL_NCCL" >> "$CALLS"\n'
            'cp -a "$FIXTURE" "$CUDA_INSTALL_PREFIX/cuda-$1"\n',
        )
        # Pin the test copy to the stub, exercising the real checksum check.
        digest = hashlib.sha256(self.installer.read_bytes()).hexdigest()
        self.script = self.root / "wrapper.sh"
        self.script.write_text(
            re.sub(
                r"(?m)^sha256=[0-9a-f]{64}$",
                f"sha256={digest}",
                get_script_path("install_cuda.sh").read_text(),
            )
        )
        _write_executable(
            self.bin_dir / "curl",
            "set -eu\n"
            'echo "curl $*" >> "$CALLS"\n'
            "while [[ $1 != -o ]]; do shift; done\n"
            'cp "${DOWNLOAD:-$CUTRACER_INSTALL_CUDA}" "$2"\n',
        )

    def install(
        self, version: str = "13.4", release: str = "13.4", **env: str
    ) -> subprocess.CompletedProcess:
        return self.run_script(
            self.script,
            version,
            machine="x86_64",
            CUDA_HOME=str(self.home),
            CUTRACER_INSTALL_CUDA=str(self.installer),
            FIXTURE=str(self.fixture),
            RELEASE=release,
            **env,
        )

    def test_install_and_reuse(self) -> None:
        for target, arch in (("amd64", "x86_64"), ("arm64", "aarch64")):
            with self.subTest(target=target):
                self.home = self.root / target / "custom cuda"
                if target == "amd64":
                    self.home.mkdir(parents=True)
                proc = self.install("13.4.3", TARGETARCH=target)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(self.recorded_calls(), [f"CUTracer 13.4 {arch} 0"])
                proc = self.install(TARGETARCH=target)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(self.recorded_calls(), [])

    def test_preserves_wrong_version_and_incomplete_homes(self) -> None:
        shutil.copytree(self.fixture, self.home)
        sentinel = self.home / ".keep"
        sentinel.touch()
        for release in ("13.0", "13.40", "13.4"):
            with self.subTest(release=release):
                if release == "13.4":
                    (self.home / "lib64/libnvshmem_host.so").unlink()
                proc = self.install(release=release)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("Refusing to overwrite", proc.stderr)
                self.assertTrue(sentinel.is_file())
                self.assertEqual(self.recorded_calls(), [])

    def test_bad_installer_output_is_not_published(self) -> None:
        proc = self.install(release="13.2")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("Expected nvcc release 13.4", proc.stderr)
        self.assertFalse(self.home.exists())

    def test_downloads_pinned_installer_for_older_release(self) -> None:
        download = self.installer.rename(self.root / "download.sh")
        proc = self.install("12.8.1", release="12.8", DOWNLOAD=str(download))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        fetch, install = self.recorded_calls()
        self.assertRegex(
            fetch, r"^curl .*CUTracer/[0-9a-f]{40}/scripts/install_cuda\.sh$"
        )
        self.assertEqual(install, "CUTracer 12.8 x86_64 0")

    def test_mismatched_local_and_downloaded_scripts_are_not_run(self) -> None:
        self.installer.write_text('echo "unexpected" >> "$CALLS"\n')
        proc = self.install()
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(self.home.exists())
        (call,) = self.recorded_calls()
        self.assertTrue(call.startswith("curl "), call)

    def test_legacy_124_does_not_require_nvshmem(self) -> None:
        shutil.copytree(self.fixture, self.home)
        (self.home / "include/nvshmem.h").unlink()
        proc = self.install("12.4", release="12.4")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.recorded_calls(), [])


class InstallMagmaArchitectureTest(_ScriptTestCase):
    """The prebuilt MAGMA archive only contains x86-64 objects."""

    def install_magma(
        self, machine: str, targetarch: Optional[str] = None, version: str = "13.4"
    ) -> "tuple[subprocess.CompletedProcess, Path]":
        cuda_home = self.root / "cuda"
        shutil.rmtree(cuda_home, ignore_errors=True)
        cuda_home.mkdir()
        proc = self.run_script(
            get_script_path("install_magma.sh"),
            version,
            machine=machine,
            targetarch=targetarch,
            CUDA_HOME=str(cuda_home),
        )
        return proc, cuda_home

    def test_x86_64_installs_the_prebuilt_archive(self) -> None:
        # `uname -m` says x86_64, or Docker's TARGETARCH says amd64.
        for machine, targetarch in (("x86_64", None), ("aarch64", "amd64")):
            with self.subTest(machine=machine, targetarch=targetarch):
                proc, cuda_home = self.install_magma(machine, targetarch)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertTrue((cuda_home / "magma" / "include").is_dir())
                self.assertTrue((cuda_home / "magma" / "lib").is_dir())
                curl_calls = [c for c in self.recorded_calls() if c.startswith("curl")]
                self.assertEqual(len(curl_calls), 1)
                self.assertTrue(
                    curl_calls[0].endswith("/magma-cuda134-2.6.1-1.tar.bz2")
                )

    def test_partial_magma_is_not_reused_or_overwritten(self) -> None:
        proc, home = self.install_magma("x86_64")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        (home / "magma/include/magma.h").unlink()
        proc = self.run_script(
            get_script_path("install_magma.sh"),
            "13.4",
            machine="x86_64",
            CUDA_HOME=str(home),
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertTrue((home / "magma/lib/libmagma.a").is_file())
        self.assertEqual(self.recorded_calls(), [])

    def test_patch_versions_select_the_release_archive(self) -> None:
        proc, _ = self.install_magma("x86_64", version="13.0.3")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("/magma-cuda130-2.6.1-1.tar.bz2", self.recorded_calls()[0])

    def test_other_architectures_skip_the_archive(self) -> None:
        # `uname -m` says aarch64, or Docker's TARGETARCH says arm64.
        for machine, targetarch in (("aarch64", None), ("x86_64", "arm64")):
            with self.subTest(machine=machine, targetarch=targetarch):
                proc, cuda_home = self.install_magma(machine, targetarch)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("skipping", proc.stdout)
                self.assertFalse((cuda_home / "magma").exists())
                self.assertEqual(self.recorded_calls(), [])


class PrepareBuildPytorchArchitectureTest(_ScriptTestCase):
    """mkl-static and mkl-include have no wheels for aarch64."""

    def setUp(self) -> None:
        super().setUp()
        # A copy of the script next to stub install_cuda.sh and install_magma.sh.
        scripts = self.root / "scripts"
        scripts.mkdir()
        self.script = scripts / "prepare_build_pytorch.sh"
        shutil.copy(get_script_path("prepare_build_pytorch.sh"), self.script)
        for name in ("install_cuda.sh", "install_magma.sh"):
            _write_executable(scripts / name, f'echo "{name} $*" >> "$CALLS"\n')
        # The files the script reads from a PyTorch checkout.
        self.pytorch = self.root / "pytorch"
        docker_dir = self.pytorch / ".ci" / "docker"
        pins = docker_dir / "ci_commit_pins"
        pins.mkdir(parents=True)
        (docker_dir / "triton_version.txt").write_text("3.5.0\n")
        (docker_dir / "requirements-ci.txt").write_text("numpy\n")
        (pins / "triton.txt").write_text("0123456789abcdef\n")
        (pins / "timm.txt").write_text("0123abcd\n")
        (pins / "huggingface-requirements.txt").write_text("transformers\n")

    def prepare(
        self, machine: str, targetarch: Optional[str] = None
    ) -> subprocess.CompletedProcess:
        return self.run_script(
            self.script,
            machine=machine,
            targetarch=targetarch,
            PYTORCH_SRC_DIR=str(self.pytorch),
            VISION_SRC_DIR=str(self.root / "vision"),
            CUDA_HOME=str(self.root / "cuda"),
        )

    def test_x86_64_installs_mkl(self) -> None:
        for machine, targetarch in (("x86_64", None), ("aarch64", "amd64")):
            with self.subTest(machine=machine, targetarch=targetarch):
                proc = self.prepare(machine, targetarch)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn(
                    "pip install mkl-static mkl-include", self.recorded_calls()
                )

    def test_other_architectures_skip_mkl_and_finish(self) -> None:
        for machine, targetarch in (("aarch64", None), ("x86_64", "arm64")):
            with self.subTest(machine=machine, targetarch=targetarch):
                proc = self.prepare(machine, targetarch)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("Skipping mkl-static and mkl-include", proc.stdout)
                calls = self.recorded_calls()
                self.assertFalse([c for c in calls if "mkl" in c], calls)
                # The remaining steps still run.
                self.assertIn("install_cuda.sh 13.4", calls)
                self.assertIn("pip install --group dev", calls)
                self.assertIn("install_magma.sh 13.4", calls)
                self.assertTrue([c for c in calls if "--index-url" in c], calls)
                self.assertTrue([c for c in calls if c.startswith("pip install -r")])
                self.assertIn("preparation completed successfully", proc.stdout)


if __name__ == "__main__":
    unittest.main()
