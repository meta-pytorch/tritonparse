# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Tests for uv mode (USE_UV=1) in bisect_llvm.sh and test_commit_pairs.sh.

Each test runs the real script with stub `make`, `python`, `pip`, `uv` and
`conda`, a stub `scripts/build-llvm-project.sh` and stub activation scripts,
and checks which environment was activated and which tools were called.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tritonparse.bisect.scripts import get_script_path

SCRIPTS = ("bisect_llvm.sh", "test_commit_pairs.sh")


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


@unittest.skipUnless(shutil.which("bash"), "bash is required")
class BisectUvModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.record = self.tmp / "record"
        self.llvm_dir = self.tmp / "llvm-project"
        llvm_commit = _git_repo(self.llvm_dir)
        self.triton_dir = self.tmp / "triton"
        triton_commit = _git_repo(self.triton_dir)
        (self.triton_dir / "scripts").mkdir()
        _write_exe(
            self.triton_dir / "scripts" / "build-llvm-project.sh",
            f'echo "build-llvm" >> "{self.record}"\n',
        )
        stubs = self.tmp / "stubs"
        stubs.mkdir()
        for tool in ("make", "python", "pip", "uv", "conda"):
            _write_exe(stubs / tool, f'echo "{tool} $*" >> "{self.record}"\n')
        self.venv = self.tmp / "venv"
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin" / "activate").write_text(
            f'echo "activate venv" >> "{self.record}"\n'
        )
        self.conda_dir = self.tmp / "conda"
        (self.conda_dir / "bin").mkdir(parents=True)
        (self.conda_dir / "bin" / "activate").write_text(
            f'conda() {{ echo "conda $*" >> "{self.record}"; }}\n'
        )
        test_script = self.tmp / "test.py"
        test_script.write_text("")
        commits_csv = self.tmp / "commits.csv"
        commits_csv.write_text(f"{triton_commit},{llvm_commit}\n")
        home = self.tmp / "home"  # no miniconda3 in here
        home.mkdir()
        inherited = {
            k: v
            for k, v in os.environ.items()
            if k not in ("USE_UV", "VIRTUAL_ENV", "CONDA_DIR", "CONDA_ENV")
        }
        self.env = {
            **inherited,
            "PATH": f"{stubs}:{os.environ.get('PATH', '/usr/bin:/bin')}",
            "HOME": str(home),
            "TRITON_DIR": str(self.triton_dir),
            "TEST_SCRIPT": str(test_script),
            "COMMITS_CSV": str(commits_csv),
            "LOG_DIR": str(self.tmp / "logs"),
            "PER_COMMIT_LOG": "0",
        }

    def _run(
        self, script: str, **env: str
    ) -> "tuple[subprocess.CompletedProcess[str], list[str]]":
        self.record.write_text("")
        result = subprocess.run(
            ["bash", str(get_script_path(script))],
            cwd=self.llvm_dir if script == "bisect_llvm.sh" else self.triton_dir,
            env={**self.env, **env},
            capture_output=True,
            text=True,
        )
        return result, self.record.read_text().splitlines()

    def test_uv_mode_activates_virtual_env_without_conda(self) -> None:
        for script in SCRIPTS:
            with self.subTest(script=script):
                # CONDA_DIR is not resolved or used in uv mode, even if missing.
                result, calls = self._run(
                    script,
                    USE_UV="1",
                    VIRTUAL_ENV=str(self.venv),
                    CONDA_DIR=str(self.tmp / "missing" / "miniconda3"),
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(calls[0], "activate venv")
                self.assertEqual([c for c in calls if c.startswith("conda")], [])

    def test_uv_mode_uninstalls_triton_with_uv(self) -> None:
        result, calls = self._run(
            "test_commit_pairs.sh", USE_UV="1", VIRTUAL_ENV=str(self.venv)
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("uv pip uninstall triton", calls)
        self.assertNotIn("pip uninstall -y triton", calls)

    def test_uv_mode_requires_virtual_env(self) -> None:
        for script, exit_code in (("bisect_llvm.sh", 128), ("test_commit_pairs.sh", 1)):
            with self.subTest(script=script):
                result, calls = self._run(script, USE_UV="1")
                self.assertEqual(result.returncode, exit_code)
                self.assertIn("VIRTUAL_ENV is not set", result.stdout)
                self.assertEqual(calls, [])

    def test_conda_mode_by_default_and_with_use_uv_0(self) -> None:
        for script in SCRIPTS:
            for use_uv in (None, "0"):
                with self.subTest(script=script, USE_UV=use_uv):
                    env = {"CONDA_DIR": str(self.conda_dir)}
                    if use_uv is not None:
                        env["USE_UV"] = use_uv
                    result, calls = self._run(script, **env)
                    self.assertEqual(
                        result.returncode, 0, result.stdout + result.stderr
                    )
                    self.assertEqual(calls[0], "conda activate triton_bisect")
                    self.assertNotIn("activate venv", calls)


if __name__ == "__main__":
    unittest.main()
