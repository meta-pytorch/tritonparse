# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Select a fresh, verified Triton wheel once for all nightly test jobs.

The scheduled upstream build uploads its wheels before publishing them to
Azure. A failed publish does not invalidate the build. Never substitute an
unpinned wheel: pip orders the +git suffix lexicographically, not by date.
"""

import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from packaging.tags import sys_tags
from packaging.utils import parse_wheel_filename

REPO = "triton-lang/triton"
ARTIFACT = "cibw-wheels-manylinux_2_28_x86_64-wheels-upload"
MAX_AGE = timedelta(days=7)


def github(path: str) -> dict:
    request = urllib.request.Request(f"https://api.github.com/repos/{REPO}/{path}")
    if token := os.environ.get("GITHUB_TOKEN"):
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def latest_build() -> tuple[str, dict]:
    runs = github(
        "actions/workflows/wheels.yml/runs?branch=main&event=schedule"
        "&status=completed&per_page=10"
    )["workflow_runs"]
    cutoff = datetime.now(timezone.utc) - MAX_AGE
    for run in runs:
        if (
            run["event"] != "schedule"
            or run["head_branch"] != "main"
            or run["head_repository"]["full_name"] != REPO
            or run["path"] != ".github/workflows/wheels.yml"
            or datetime.fromisoformat(run["created_at"]) < cutoff
        ):
            continue
        run_id = run["id"]
        artifacts = github(f"actions/runs/{run_id}/artifacts")["artifacts"]
        for artifact in artifacts:
            if artifact["name"] == ARTIFACT and not artifact["expired"]:
                sha = run["head_sha"]
                if artifact["workflow_run"]["head_sha"] != sha:
                    raise ValueError(f"Mismatched artifact for run {run_id}")
                print(
                    f"Triton {sha} from https://github.com/{REPO}/actions/runs/{run_id}"
                )
                return sha, artifact
        print(f"No usable {ARTIFACT} in run {run_id}; checking earlier builds")
    raise RuntimeError(f"No upstream Triton build in the last {MAX_AGE.days} days")


def select_wheel(names: list[str], sha: str) -> str:
    supported = list(sys_tags())
    candidates = []
    for name in names:
        if not name.endswith(".whl") or Path(name).name != name:
            continue
        package, version, _, tags = parse_wheel_filename(name)
        if package != "triton" or version.local != f"git{sha[:8]}":
            continue
        # CPython 3.14 accepts cp312-abi3, but not cp314-cp314t.
        for rank, tag in enumerate(supported):
            if tag in tags:
                candidates.append((rank, name))
                break
    if not candidates:
        raise RuntimeError(f"No compatible Triton wheel for {sha}: {names}")
    return min(candidates)[1]


def download(sha: str, artifact: dict, out: Path) -> None:
    # The job token cannot download another repository's Actions artifacts.
    # Use the public link only for transport; GitHub supplies the trusted
    # digest. Never forward credentials or open an unverified archive.
    url = f"https://nightly.link/{REPO}/actions/artifacts/{artifact['id']}.zip"
    with tempfile.TemporaryFile() as archive:
        digest = hashlib.sha256()
        with urllib.request.urlopen(url, timeout=120) as response:
            while chunk := response.read(1024 * 1024):
                digest.update(chunk)
                archive.write(chunk)
                if archive.tell() > artifact["size_in_bytes"]:
                    raise ValueError("Oversized Triton artifact")
        if f"sha256:{digest.hexdigest()}" != artifact["digest"]:
            raise ValueError("Triton artifact digest mismatch")
        with zipfile.ZipFile(archive) as wheels:
            name = select_wheel(wheels.namelist(), sha)
            print(f"Selected {name}")
            out.mkdir(parents=True, exist_ok=True)
            with wheels.open(name) as src, (out / name).open("xb") as dest:
                shutil.copyfileobj(src, dest)


if __name__ == "__main__":
    commit, build = latest_build()
    download(commit, build, Path("wheelhouse"))
    with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
        print(f"sha={commit}", file=outputs)
