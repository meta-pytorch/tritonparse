# Copyright (c) Meta Platforms, Inc. and affiliates.

"""
Environment Manager for LLVM bisect.

Manages the setup and maintenance of environment required for LLVM bisect:
- Triton repository (from GitHub)
- LLVM repository (from GitHub)
- Conda environment, or the uv virtual environment in VIRTUAL_ENV when USE_UV=1

This is useful for auto-setup when running bisect from environments that
don't already have the required repositories cloned.

Usage:
    With --auto-env-setup flag:
    tritonparseoss bisect --llvm-only --auto-env-setup \
        --triton-dir ~/oss-triton \
        --good-llvm abc123 --bad-llvm def456 \
        --test-script ~/test.py
"""

import os
import platform
from pathlib import Path
from typing import Dict, Optional

from tritonparse.bisect.config import get_config
from tritonparse.bisect.executor import ShellExecutor
from tritonparse.bisect.git_utils import ensure_git_repo, verify_git_repo
from tritonparse.bisect.logger import BisectLogger


class EnvironmentManager:
    """
    Manages environment for LLVM bisect.

    Responsibilities:
    - Clone/update Triton repository from GitHub
    - Clone/update LLVM repository from GitHub
    - Create/verify conda environment with required dependencies, or verify
      the uv virtual environment when USE_UV=1

    Example:
        >>> logger = BisectLogger("./logs")
        >>> manager = EnvironmentManager(Path("~/oss-triton"), logger)
        >>> manager.ensure_environment("triton_bisect")
    """

    TRITON_REPO = "https://github.com/triton-lang/triton"
    LLVM_REPO = "https://github.com/llvm/llvm-project"

    def __init__(
        self,
        triton_dir: Path,
        logger: BisectLogger,
        triton_repo_url: Optional[str] = None,
    ) -> None:
        """
        Initialize EnvironmentManager.

        Args:
            triton_dir: Directory where Triton will be cloned.
            logger: BisectLogger instance for logging.
            triton_repo_url: Override URL for the Triton repo (default: upstream).
        """
        self.triton_dir = triton_dir
        self.llvm_dir = triton_dir / "llvm-project"
        self.logger = logger
        self.triton_repo_url = triton_repo_url or self.TRITON_REPO

        # Create executor for running commands
        self.executor = ShellExecutor(self.logger)

    def ensure_environment(self, conda_env: str) -> None:
        """
        Ensure environment is properly set up.

        This method:
        1. Clones or updates Triton repository
        2. Clones or updates LLVM repository
        3. Creates or verifies conda environment, or with USE_UV=1 verifies
           the uv virtual environment in VIRTUAL_ENV (conda is not used)

        Args:
            conda_env: Name of conda environment to use (not used with USE_UV=1).

        Raises:
            subprocess.CalledProcessError: If git or conda commands fail.
            RuntimeError: If conda is not available, or with USE_UV=1, if uv
                or the virtual environment is not available.
        """
        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("Setting up environment...")
        self.logger.info("=" * 60)

        use_uv = get_config().use_uv
        self._ensure_triton_repo()
        self._ensure_llvm_repo()
        if use_uv:
            venv_dir = self._ensure_uv_env()
        else:
            self._ensure_conda_env(conda_env)

        self.logger.info("")
        self.logger.info("✅ Environment setup complete!")
        self.logger.info(f"   Triton: {self.triton_dir}")
        self.logger.info(f"   LLVM:   {self.llvm_dir}")
        if use_uv:
            self.logger.info(f"   uv venv: {venv_dir}")
        else:
            self.logger.info(f"   Conda:  {conda_env}")
        self.logger.info("=" * 60)
        self.logger.info("")

    def _ensure_triton_repo(self) -> None:
        """
        Clone or update Triton repository.

        Behavior:
        - If directory doesn't exist: git clone
        - If directory exists but not valid git repo: raise error
        - If directory exists and is valid: git fetch origin (update remote refs)

        Raises:
            RuntimeError: If git command fails or repo is invalid.
        """
        self.logger.info("")
        ensure_git_repo(
            repo_dir=self.triton_dir,
            repo_url=self.triton_repo_url,
            repo_name="Triton",
            executor=self.executor,
            logger=self.logger,
            use_streaming=False,
            fetch_updates=True,
        )

    def _ensure_llvm_repo(self) -> None:
        """
        Clone or update LLVM repository.

        Note: LLVM repo is large (~2GB), first clone may take a while.

        Behavior:
        - If directory doesn't exist: git clone
        - If directory exists but not valid git repo: raise error
        - If directory exists and is valid: git fetch origin (update remote refs)

        Raises:
            RuntimeError: If git command fails or repo is invalid.
        """
        self.logger.info("")
        self.logger.info(
            "(This may take a while, LLVM repo is ~2GB)"
            if not self.llvm_dir.exists()
            else ""
        )
        ensure_git_repo(
            repo_dir=self.llvm_dir,
            repo_url=self.LLVM_REPO,
            repo_name="LLVM",
            executor=self.executor,
            logger=self.logger,
            use_streaming=False,
            fetch_updates=True,
        )

    def _ensure_conda_env(self, env_name: str) -> None:
        """
        Ensure conda environment exists.

        Behavior:
        - Check if conda is available
        - Check if environment exists
        - If not, create new environment with Python 3.12

        Note: You may need to accept the conda license on first run.
        Dependencies are installed later when running `make dev-install` in Triton.

        Args:
            env_name: Name of conda environment.

        Raises:
            RuntimeError: If conda is not installed.
        """
        self.logger.info("")
        self.logger.info(f"🐍 Checking conda environment: {env_name}")

        # Check if conda is available
        result = self.executor.run_command(
            ["conda", "--version"],
        )
        if not result.success:
            # The installer has to match the machine: the x86_64 one does not
            # work on an aarch64 server.
            machine = platform.machine().lower()
            arch = "aarch64" if machine in ("aarch64", "arm64") else "x86_64"
            installer = f"Miniconda3-latest-Linux-{arch}.sh"
            raise RuntimeError(
                "conda not found. Please install miniconda:\n"
                f"  wget https://repo.anaconda.com/miniconda/{installer}\n"
                f"  bash {installer}"
            )

        # Check if environment exists
        result = self.executor.run_command(
            ["conda", "env", "list"],
        )

        # Parse conda env list output to check for exact environment name
        env_exists = False
        for line in result.stdout.splitlines():
            # Each line is like: "env_name    /path/to/env" or "env_name *  /path/to/env"
            parts = line.split()
            if parts and parts[0] == env_name:
                env_exists = True
                break

        if not env_exists:
            self.logger.info(f"   Creating conda environment: {env_name}")
            # Note: You may need to accept the conda license on first run
            result = self.executor.run_command(
                ["conda", "create", "-n", env_name, "python=3.12", "-y"],
            )
            if not result.success:
                raise RuntimeError(
                    f"Failed to create conda environment: {result.stderr}"
                )
            self.logger.info(f"   ✅ Conda environment '{env_name}' created")
        else:
            self.logger.info(f"   ✅ Conda environment '{env_name}' already exists")

    def _ensure_uv_env(self) -> Path:
        """
        Verify the uv virtual environment used when USE_UV=1.

        As in bisect_torch.sh, uv mode uses the virtual environment in
        VIRTUAL_ENV, which the bisect scripts activate, and does not need
        conda.

        Returns:
            Path of the virtual environment.

        Raises:
            RuntimeError: If uv is not installed, VIRTUAL_ENV is not set, or
                VIRTUAL_ENV has no bin/activate script.
        """
        self.logger.info("")
        self.logger.info("🐍 Checking uv virtual environment (USE_UV=1)")

        result = self.executor.run_command(["uv", "--version"])
        if not result.success:
            raise RuntimeError(
                "uv not found, but USE_UV=1. Install uv "
                "(https://docs.astral.sh/uv/getting-started/installation/) "
                "or unset USE_UV to use conda."
            )

        venv = os.environ.get("VIRTUAL_ENV", "")
        if not venv:
            raise RuntimeError(
                "VIRTUAL_ENV is not set (required when USE_UV=1). Create and "
                "activate a virtual environment, for example:\n"
                "  uv venv --seed --python 3.12 ~/triton_bisect_venv\n"
                "  source ~/triton_bisect_venv/bin/activate"
            )
        venv_dir = Path(venv)
        if not (venv_dir / "bin" / "activate").is_file():
            raise RuntimeError(
                f"VIRTUAL_ENV is not a virtual environment: {venv_dir} "
                "has no bin/activate"
            )
        self.logger.info(f"   ✅ uv virtual environment: {venv_dir}")
        return venv_dir

    def check_environment_status(self) -> Dict[str, bool]:
        """
        Check environment status (for diagnostics).

        Returns:
            Dictionary containing status of each component:
            - triton_exists: Whether Triton directory exists
            - triton_is_valid_repo: Whether it's a valid git repo (verified via git rev-parse)
            - llvm_exists: Whether LLVM directory exists
            - llvm_is_valid_repo: Whether it's a valid git repo (verified via git rev-parse)
            - conda_available: Whether conda is available (not checked with USE_UV=1)
            - uv_available: Whether uv is available (only with USE_UV=1)
            - venv_available: Whether VIRTUAL_ENV is set and has bin/activate
              (only with USE_UV=1)
        """
        status: Dict[str, bool] = {}

        # Triton
        status["triton_exists"] = self.triton_dir.exists()
        if status["triton_exists"]:
            is_valid, _ = verify_git_repo(self.triton_dir, self.executor)
            status["triton_is_valid_repo"] = is_valid
        else:
            status["triton_is_valid_repo"] = False

        # LLVM
        status["llvm_exists"] = self.llvm_dir.exists()
        if status["llvm_exists"]:
            is_valid, _ = verify_git_repo(self.llvm_dir, self.executor)
            status["llvm_is_valid_repo"] = is_valid
        else:
            status["llvm_is_valid_repo"] = False

        if get_config().use_uv:
            result = self.executor.run_command(["uv", "--version"])
            status["uv_available"] = result.success
            venv = os.environ.get("VIRTUAL_ENV", "")
            status["venv_available"] = (
                bool(venv) and (Path(venv) / "bin" / "activate").is_file()
            )
            return status

        # Conda
        result = self.executor.run_command(
            ["conda", "--version"],
        )
        status["conda_available"] = result.success

        return status

    def print_status(self) -> None:
        """Print formatted environment status (for CLI --status option)."""
        status = self.check_environment_status()

        self.logger.info("")
        self.logger.info("=" * 60)
        self.logger.info("Environment Status")
        self.logger.info("=" * 60)
        self.logger.info(f"📁 Triton Directory: {self.triton_dir}")
        self.logger.info(
            f"   Exists:         {'✅' if status['triton_exists'] else '❌'}"
        )
        self.logger.info(
            f"   Valid Git Repo: {'✅' if status['triton_is_valid_repo'] else '❌'}"
        )

        self.logger.info(f"📁 LLVM Directory: {self.llvm_dir}")
        self.logger.info(
            f"   Exists:         {'✅' if status['llvm_exists'] else '❌'}"
        )
        self.logger.info(
            f"   Valid Git Repo: {'✅' if status['llvm_is_valid_repo'] else '❌'}"
        )

        if "conda_available" in status:
            self.logger.info("🐍 Conda")
            self.logger.info(
                f"   Available:      {'✅' if status['conda_available'] else '❌'}"
            )
        else:
            venv = os.environ.get("VIRTUAL_ENV") or "(VIRTUAL_ENV not set)"
            self.logger.info(f"🐍 uv virtual environment: {venv}")
            self.logger.info(
                f"   uv Available:   {'✅' if status['uv_available'] else '❌'}"
            )
            self.logger.info(
                f"   Venv Available: {'✅' if status['venv_available'] else '❌'}"
            )
        self.logger.info("=" * 60)
        self.logger.info("")
