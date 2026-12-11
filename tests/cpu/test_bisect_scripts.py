# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Tests for the architecture handling in the bisect shell scripts.

``prepare_build_pytorch.sh`` and ``install_magma.sh`` are run with stub
``uname``, ``pip``, ``curl`` and ``tar`` executables first on PATH, so the tests
need no network access, CUDA toolkit or PyTorch checkout.

Tests cover:
- mkl-static and mkl-include are only installed on x86_64
- the prebuilt (x86-64 only) MAGMA archive is only installed on x86_64
- the rest of prepare_build_pytorch.sh still runs on other architectures
"""

import os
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
            'echo "tar $*" >> "$CALLS"\nmkdir -p include lib\n',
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


class InstallMagmaArchitectureTest(_ScriptTestCase):
    """The prebuilt MAGMA archive only contains x86-64 objects."""

    def install_magma(
        self, machine: str, targetarch: Optional[str] = None
    ) -> "tuple[subprocess.CompletedProcess, Path]":
        cuda_home = self.root / "cuda"
        shutil.rmtree(cuda_home, ignore_errors=True)
        cuda_home.mkdir()
        proc = self.run_script(
            get_script_path("install_magma.sh"),
            "13.0",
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
                    curl_calls[0].endswith("/magma-cuda130-2.6.1-1.tar.bz2")
                )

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
                self.assertIn("install_cuda.sh 13.0", calls)
                self.assertIn("pip install --group dev", calls)
                self.assertIn("install_magma.sh 13.0", calls)
                self.assertTrue([c for c in calls if "--index-url" in c], calls)
                self.assertTrue([c for c in calls if c.startswith("pip install -r")])
                self.assertIn("preparation completed successfully", proc.stdout)


if __name__ == "__main__":
    unittest.main()
