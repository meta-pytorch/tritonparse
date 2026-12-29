# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Tests for EnvironmentManager (CPU-only, no GPU required)."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch


class EnvironmentManagerTest(unittest.TestCase):
    """Tests for EnvironmentManager class."""

    def setUp(self):
        # These tests cover conda mode, the default: ignore USE_UV from the shell.
        environ = patch.dict(os.environ)
        environ.start()
        self.addCleanup(environ.stop)
        os.environ.pop("USE_UV", None)

    def test_init(self):
        """Test EnvironmentManager initialization."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        triton_dir = Path("/tmp/oss-triton")
        mock_logger = MagicMock()
        manager = EnvironmentManager(triton_dir, mock_logger)
        self.assertEqual(manager.triton_dir, triton_dir)
        self.assertEqual(manager.llvm_dir, triton_dir / "llvm-project")

    def test_repo_urls(self):
        """Test that repository URLs are correctly set."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        mock_logger = MagicMock()
        manager = EnvironmentManager(Path("/tmp/oss-triton"), mock_logger)
        self.assertEqual(manager.TRITON_REPO, "https://github.com/triton-lang/triton")
        self.assertEqual(manager.LLVM_REPO, "https://github.com/llvm/llvm-project")

    def test_check_environment_status_nothing_exists(self):
        """Test status check when nothing exists."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            # Use a non-existent subdirectory
            triton_dir = Path(tmpdir) / "nonexistent"

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Mock executor.run_command to return failure for git and success for conda
            def mock_run_command(cmd, cwd=None):
                result = MagicMock()
                if cmd[0] == "conda":
                    result.success = True
                else:
                    result.success = False
                result.stdout = ""
                return result

            manager.executor.run_command = mock_run_command
            status = manager.check_environment_status()

            self.assertFalse(status["triton_exists"])
            self.assertFalse(status["triton_is_valid_repo"])
            self.assertFalse(status["llvm_exists"])
            self.assertFalse(status["llvm_is_valid_repo"])
            # conda_available depends on mock, should be True
            self.assertTrue(status["conda_available"])

    def test_check_environment_status_dirs_exist_but_not_valid_repos(self):
        """Test status check when directories exist but aren't valid git repos."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            triton_dir = Path(tmpdir)
            llvm_dir = triton_dir / "llvm-project"
            llvm_dir.mkdir()

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Mock executor.run_command - git rev-parse fails (not valid repos)
            def mock_run_command(cmd, cwd=None):
                result = MagicMock()
                if cmd[0] == "conda":
                    result.success = True
                elif cmd == ["git", "rev-parse", "HEAD"]:
                    # Not a valid git repo
                    result.success = False
                else:
                    result.success = False
                result.stdout = ""
                return result

            manager.executor.run_command = mock_run_command
            status = manager.check_environment_status()

            self.assertTrue(status["triton_exists"])
            self.assertFalse(status["triton_is_valid_repo"])
            self.assertTrue(status["llvm_exists"])
            self.assertFalse(status["llvm_is_valid_repo"])

    def test_check_environment_status_valid_git_repos(self):
        """Test status check when directories are valid git repos."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            triton_dir = Path(tmpdir)
            llvm_dir = triton_dir / "llvm-project"
            llvm_dir.mkdir()

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Mock executor.run_command - git rev-parse succeeds (valid repos)
            def mock_run_command(cmd, cwd=None):
                result = MagicMock()
                if cmd[0] == "conda":
                    result.success = True
                elif cmd == ["git", "rev-parse", "HEAD"]:
                    # Valid git repo
                    result.success = True
                    result.stdout = "abc123def456\n"
                else:
                    result.success = True
                result.stdout = getattr(result, "stdout", "")
                return result

            manager.executor.run_command = mock_run_command
            status = manager.check_environment_status()

            self.assertTrue(status["triton_exists"])
            self.assertTrue(status["triton_is_valid_repo"])
            self.assertTrue(status["llvm_exists"])
            self.assertTrue(status["llvm_is_valid_repo"])

    def test_ensure_triton_repo_clone(self):
        """Test cloning Triton when directory doesn't exist."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            triton_dir = Path(tmpdir) / "nonexistent"

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Track calls to run_command
            calls = []

            def mock_run_command(cmd, cwd=None):
                calls.append((cmd, cwd))
                result = MagicMock()
                result.success = True
                result.stdout = "abc123\n"
                result.stderr = ""
                return result

            manager.executor.run_command = mock_run_command
            manager._ensure_triton_repo()

            # ensure_git_repo calls: git clone, then git rev-parse HEAD (verify)
            self.assertGreaterEqual(len(calls), 2)
            # First call: git clone
            cmd, _ = calls[0]
            self.assertEqual(cmd[0], "git")
            self.assertEqual(cmd[1], "clone")
            self.assertIn("triton-lang/triton", cmd[2])
            # Second call: git rev-parse HEAD (verification)
            self.assertEqual(calls[1][0], ["git", "rev-parse", "HEAD"])

    def test_ensure_triton_repo_fetch(self):
        """Test fetching updates when Triton directory exists."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            triton_dir = Path(tmpdir)

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Track calls to run_command
            calls = []

            def mock_run_command(cmd, cwd=None):
                calls.append((cmd, cwd))
                result = MagicMock()
                result.success = True
                result.stdout = "abc123\n"
                result.stderr = ""
                return result

            manager.executor.run_command = mock_run_command
            manager._ensure_triton_repo()

            # Should have called git rev-parse HEAD (validation) then git fetch
            self.assertEqual(len(calls), 2)
            # First call: git rev-parse HEAD
            self.assertEqual(calls[0][0], ["git", "rev-parse", "HEAD"])
            # Second call: git fetch origin
            self.assertEqual(calls[1][0], ["git", "fetch", "origin"])

    def test_ensure_llvm_repo_clone(self):
        """Test cloning LLVM when directory doesn't exist."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        with tempfile.TemporaryDirectory() as tmpdir:
            triton_dir = Path(tmpdir)
            # triton_dir exists but llvm_dir doesn't

            mock_logger = MagicMock()
            manager = EnvironmentManager(triton_dir, mock_logger)

            # Track calls to run_command
            calls = []

            def mock_run_command(cmd, cwd=None):
                calls.append((cmd, cwd))
                result = MagicMock()
                result.success = True
                result.stdout = "abc123\n"
                result.stderr = ""
                return result

            manager.executor.run_command = mock_run_command
            manager._ensure_llvm_repo()

            # ensure_git_repo calls: git clone, then git rev-parse HEAD (verify)
            self.assertGreaterEqual(len(calls), 2)
            # First call: git clone
            cmd, _ = calls[0]
            self.assertEqual(cmd[0], "git")
            self.assertEqual(cmd[1], "clone")
            self.assertIn("llvm/llvm-project", cmd[2])
            # Second call: git rev-parse HEAD (verification)
            self.assertEqual(calls[1][0], ["git", "rev-parse", "HEAD"])

    def test_ensure_conda_env_not_available(self):
        """Test error when conda is not available."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        mock_logger = MagicMock()
        manager = EnvironmentManager(Path("/tmp/oss-triton"), mock_logger)

        def mock_run_command(cmd, cwd=None):
            result = MagicMock()
            result.success = False
            result.stdout = ""
            result.stderr = "conda: command not found"
            return result

        manager.executor.run_command = mock_run_command

        with self.assertRaises(RuntimeError) as ctx:
            manager._ensure_conda_env("test_env")
        self.assertIn("conda not found", str(ctx.exception))

    def test_ensure_conda_env_not_available_suggests_matching_installer(self):
        """The suggested miniconda installer must match the machine."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        manager = EnvironmentManager(Path("/tmp/oss-triton"), MagicMock())
        failed = MagicMock(success=False, stdout="", stderr="conda: not found")
        manager.executor.run_command = lambda cmd, cwd=None: failed

        for machine, expected, other in (
            ("x86_64", "Linux-x86_64.sh", "aarch64"),
            ("aarch64", "Linux-aarch64.sh", "x86_64"),
            ("arm64", "Linux-aarch64.sh", "x86_64"),
        ):
            with self.subTest(machine=machine):
                with patch(
                    "tritonparse.bisect.env_manager.platform.machine",
                    return_value=machine,
                ):
                    with self.assertRaises(RuntimeError) as ctx:
                        manager._ensure_conda_env("test_env")
                self.assertIn(expected, str(ctx.exception))
                self.assertNotIn(other, str(ctx.exception))

    def test_ensure_conda_env_exists(self):
        """Test when conda env already exists."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        mock_logger = MagicMock()
        manager = EnvironmentManager(Path("/tmp/oss-triton"), mock_logger)

        calls = []

        def mock_run_command(cmd, cwd=None):
            calls.append(cmd)
            result = MagicMock()
            if cmd == ["conda", "--version"]:
                result.success = True
                result.stdout = "conda 23.1.0"
            elif cmd == ["conda", "env", "list"]:
                result.success = True
                result.stdout = "base\ntriton_bisect    /path/to/env\n"
            else:
                result.success = True
                result.stdout = ""
            result.stderr = ""
            return result

        manager.executor.run_command = mock_run_command
        manager._ensure_conda_env("triton_bisect")

        # Should only call conda --version and conda env list, not create
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ["conda", "--version"])
        self.assertEqual(calls[1], ["conda", "env", "list"])

    def test_ensure_conda_env_create(self):
        """Test creating conda env when it doesn't exist."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        mock_logger = MagicMock()
        manager = EnvironmentManager(Path("/tmp/oss-triton"), mock_logger)

        calls = []

        def mock_run_command(cmd, cwd=None):
            calls.append(cmd)
            result = MagicMock()
            if cmd == ["conda", "--version"]:
                result.success = True
                result.stdout = "conda 23.1.0"
            elif cmd == ["conda", "env", "list"]:
                result.success = True
                result.stdout = "base\nother_env    /path/to/env\n"
            else:
                result.success = True
                result.stdout = ""
            result.stderr = ""
            return result

        manager.executor.run_command = mock_run_command
        manager._ensure_conda_env("triton_bisect")

        # Should call all three commands
        self.assertEqual(len(calls), 3)
        self.assertEqual(calls[0], ["conda", "--version"])
        self.assertEqual(calls[1], ["conda", "env", "list"])
        # Third call should be conda create with python=3.12
        self.assertEqual(calls[2][0], "conda")
        self.assertEqual(calls[2][1], "create")
        self.assertIn("python=3.12", calls[2])


class EnvironmentManagerPackageManagerTest(unittest.TestCase):
    """USE_UV=1 uses the uv virtual environment in VIRTUAL_ENV instead of conda."""

    def setUp(self):
        tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(tmpdir.cleanup)
        self.tmp = Path(tmpdir.name)
        self.venv = self.tmp / "venv"
        (self.venv / "bin").mkdir(parents=True)
        (self.venv / "bin" / "activate").write_text("")

        environ = patch.dict(os.environ, {"USE_UV": "1", "VIRTUAL_ENV": str(self.venv)})
        environ.start()
        self.addCleanup(environ.stop)

        # No repository is cloned or fetched.
        git = patch("tritonparse.bisect.env_manager.ensure_git_repo")
        self.ensure_git_repo = git.start()
        self.addCleanup(git.stop)
        self.commands = []

    def _manager(self, uv_installed=True, conda_installed=False):
        """EnvironmentManager whose commands are recorded, not run."""
        from tritonparse.bisect.env_manager import EnvironmentManager

        manager = EnvironmentManager(self.tmp / "triton", MagicMock())

        def mock_run_command(cmd, cwd=None):
            self.commands.append(cmd)
            result = MagicMock()
            result.success = (cmd[0] == "uv" and uv_installed) or (
                cmd[0] == "conda" and conda_installed
            )
            result.stdout = "triton_bisect  /envs/triton_bisect\n"
            result.stderr = ""
            return result

        manager.executor.run_command = mock_run_command
        return manager

    def test_uv_mode_uses_virtual_env_without_conda(self):
        self._manager().ensure_environment("triton_bisect")
        self.assertEqual(self.ensure_git_repo.call_count, 2)
        self.assertEqual(self.commands, [["uv", "--version"]])

    def test_uv_mode_requires_virtual_env(self):
        del os.environ["VIRTUAL_ENV"]
        with self.assertRaisesRegex(RuntimeError, "VIRTUAL_ENV is not set"):
            self._manager().ensure_environment("triton_bisect")
        self.assertEqual(self.commands, [["uv", "--version"]])

    def test_uv_mode_requires_activate_script(self):
        (self.venv / "bin" / "activate").unlink()
        with self.assertRaisesRegex(RuntimeError, "has no bin/activate"):
            self._manager().ensure_environment("triton_bisect")

    def test_uv_mode_requires_uv(self):
        with self.assertRaisesRegex(RuntimeError, "uv not found"):
            self._manager(uv_installed=False).ensure_environment("triton_bisect")
        self.assertEqual(self.commands, [["uv", "--version"]])

    def test_conda_mode_by_default_and_with_use_uv_0(self):
        for use_uv in (None, "0"):
            with self.subTest(USE_UV=use_uv):
                os.environ.pop("USE_UV", None)
                if use_uv is not None:
                    os.environ["USE_UV"] = use_uv
                self.commands.clear()
                manager = self._manager(conda_installed=True)
                manager.ensure_environment("triton_bisect")
                self.assertEqual(
                    self.commands, [["conda", "--version"], ["conda", "env", "list"]]
                )

    def test_uv_mode_status_checks_uv_not_conda(self):
        status = self._manager().check_environment_status()
        self.assertTrue(status["uv_available"])
        self.assertTrue(status["venv_available"])
        self.assertNotIn("conda_available", status)
        self.assertEqual(self.commands, [["uv", "--version"]])

        del os.environ["VIRTUAL_ENV"]
        self.assertFalse(self._manager().check_environment_status()["venv_available"])

    def test_uv_mode_print_status_reports_virtual_env(self):
        manager = self._manager()
        manager.print_status()
        lines = [call.args[0] for call in manager.logger.info.call_args_list]
        self.assertIn(f"🐍 uv virtual environment: {self.venv}", lines)
        self.assertNotIn("🐍 Conda", lines)


if __name__ == "__main__":
    unittest.main()
