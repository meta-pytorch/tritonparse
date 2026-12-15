# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Tests for bisect_llvm.sh's LLVM_CACHE_DIR lookup, using stub tools.

Each test runs the real script from a throwaway LLVM git repo, with stub
`scripts/build-llvm-project.sh`, `make`, `python`, and conda activation, and
checks whether Phase 1 built LLVM or used the cached install.
"""

import os
import shutil
import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path

from tritonparse.bisect.scripts import get_script_path


def _write_exe(path: Path, body: str) -> None:
    path.write_text("#!/bin/bash\n" + body)
    path.chmod(0o755)


def _git_repo(path: Path) -> str:
    path.mkdir(parents=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    for args in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "init"]):
        subprocess.run(["git", *args], cwd=path, env=env, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _fake_install(path: Path) -> None:
    (path / "lib" / "cmake" / "mlir").mkdir(parents=True)
    (path / "bin").mkdir()


class BisectLlvmCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.llvm_dir = self.tmp / "llvm-project"
        self.commit = _git_repo(self.llvm_dir)
        self.triton_dir = self.tmp / "triton"
        _git_repo(self.triton_dir)
        self.record = self.tmp / "record"
        self.record.mkdir()
        (self.triton_dir / "scripts").mkdir()
        _write_exe(
            self.triton_dir / "scripts" / "build-llvm-project.sh",
            f"touch {self.record}/llvm_built\nexit 0\n",
        )
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        _write_exe(
            stubs / "make", f'echo "$LLVM_SYSPATH" > {self.record}/llvm_syspath\n'
        )
        _write_exe(stubs / "python", "exit 0\n")
        conda = self.tmp / "conda"
        (conda / "bin").mkdir(parents=True)
        (conda / "bin" / "activate").write_text("conda() { return 0; }\n")
        self.test_script = self.tmp / "test.py"
        self.test_script.write_text("")
        self.env = {
            **os.environ,
            "PATH": f"{stubs}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "TRITON_DIR": str(self.triton_dir),
            "TEST_SCRIPT": str(self.test_script),
            "CONDA_DIR": str(conda),
            "LOG_DIR": str(self.tmp / "logs"),
            "PER_COMMIT_LOG": "0",
        }

    def _run(self, cache_dir: Path | None) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if cache_dir is not None:
            env["LLVM_CACHE_DIR"] = str(cache_dir)
        return subprocess.run(
            ["bash", str(get_script_path("bisect_llvm.sh"))],
            cwd=self.llvm_dir,
            env=env,
            capture_output=True,
            text=True,
        )

    def _syspath(self) -> str:
        return (self.record / "llvm_syspath").read_text().strip()

    def test_without_cache_builds_llvm(self) -> None:
        result = self._run(None)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.record / "llvm_built").exists())
        self.assertEqual(self._syspath(), f"{self.triton_dir}/.llvm-project/build")

    def test_cached_directory_skips_llvm_build(self) -> None:
        cache = self.tmp / "cache"
        install = cache / f"llvm-{self.commit[:12]}-test"
        _fake_install(install)
        result = self._run(cache)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.record / "llvm_built").exists())
        self.assertEqual(self._syspath(), str(install))
        self.assertIn("Using cached LLVM", result.stdout)

    @unittest.skipUnless(shutil.which("zstd"), "zstd not installed")
    def test_cached_archive_is_extracted_and_used(self) -> None:
        cache = self.tmp / "cache"
        cache.mkdir()
        staging = self.tmp / "staging" / "install-top"
        _fake_install(staging)
        tar_path = self.tmp / "install.tar"
        with tarfile.open(tar_path, "w") as tar:
            tar.add(staging, arcname="install-top")
        archive = cache / f"llvm-{self.commit[:12]}-test.tar.zst"
        subprocess.run(["zstd", "-q", str(tar_path), "-o", str(archive)], check=True)
        result = self._run(cache)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.record / "llvm_built").exists())
        extracted = self.triton_dir / ".llvm-project" / "cache" / self.commit[:12]
        self.assertEqual(self._syspath(), str(extracted))
        self.assertTrue((extracted / "lib" / "cmake" / "mlir").is_dir())

    def test_cache_miss_falls_back_to_build(self) -> None:
        cache = self.tmp / "cache"
        _fake_install(cache / "llvm-000000000000-other")
        result = self._run(cache)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.record / "llvm_built").exists())
        self.assertIn("No usable cached LLVM", result.stdout)
