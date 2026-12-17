# Copyright (c) Meta Platforms, Inc. and affiliates.

import hashlib
import io
import tempfile
import unittest
import zipfile
from datetime import datetime, timedelta, timezone
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import call, patch

import triton_nightly_pin as pin
from packaging.tags import Tag
from verify_runtime import triton_distribution_version, verify_versions

SHA = "cd2dc32a" + "0" * 32
PLATFORM = "manylinux_2_28_x86_64"
PREFIX = f"triton-3.9.0+git{SHA[:8]}"
ABI3 = f"{PREFIX}-cp312-abi3-{PLATFORM}.whl"
NATIVE = f"{PREFIX}-cp314-cp314-{PLATFORM}.whl"
TAGS = [Tag("cp314", "cp314", PLATFORM), Tag("cp312", "abi3", PLATFORM)]


def build(age=0):
    return {
        "id": 42,
        "head_sha": SHA,
        "event": "schedule",
        "path": ".github/workflows/wheels.yml",
        "head_branch": "main",
        "head_repository": {"full_name": pin.REPO},
        "created_at": (datetime.now(timezone.utc) - timedelta(days=age)).isoformat(),
        "conclusion": "failure",  # Publishing can fail after the build succeeds.
    }


class NightlyWheelTest(unittest.TestCase):
    def test_prefers_native_and_accepts_stable_abi(self):
        invalid = [
            ABI3.replace(SHA[:8], "deadbeef"),
            ABI3.replace("x86_64", "aarch64"),
            ABI3.replace("cp312-abi3", "cp314-cp314t"),
            ABI3.replace("triton-", "other-"),
            f"../{ABI3}",
        ]
        with patch.object(pin, "sys_tags", return_value=TAGS):
            self.assertEqual(pin.select_wheel([ABI3, NATIVE], SHA), NATIVE)
            self.assertEqual(pin.select_wheel([*invalid, ABI3], SHA), ABI3)
            with self.assertRaisesRegex(RuntimeError, "No compatible"):
                pin.select_wheel(invalid, SHA)

    def test_selects_scheduled_build_despite_publish_failure(self):
        runs = [{**build(), "event": "pull_request"}, build(1)]
        artifact = {
            "name": pin.ARTIFACT,
            "expired": False,
            "workflow_run": {"head_sha": SHA},
        }
        with patch.object(
            pin,
            "github",
            side_effect=[{"workflow_runs": runs}, {"artifacts": [artifact]}],
        ):
            self.assertEqual(pin.latest_build(), (SHA, artifact))

    def test_rejects_stale_or_expired_build(self):
        expired = {"name": pin.ARTIFACT, "expired": True}
        with patch.object(
            pin,
            "github",
            side_effect=[
                {"workflow_runs": [build(), build(8)]},
                {"artifacts": [expired]},
            ],
        ):
            with self.assertRaisesRegex(RuntimeError, "No upstream"):
                pin.latest_build()

    def test_verifies_digest_before_writing_only_selected_wheel(self):
        data = io.BytesIO()
        with zipfile.ZipFile(data, "w") as archive:
            archive.writestr(ABI3, b"wheel")
            archive.writestr("../bad", b"unrelated")
        payload = data.getvalue()
        artifact = {"id": 1, "size_in_bytes": len(payload), "digest": "sha256:invalid"}
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                pin.urllib.request,
                "urlopen",
                side_effect=lambda *a, **kw: io.BytesIO(payload),
            ),
            patch.object(pin, "sys_tags", return_value=TAGS),
        ):
            out = Path(directory) / "wheels"
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                pin.download(SHA, artifact, out)
            self.assertFalse(out.exists())
            artifact["digest"] = "sha256:" + hashlib.sha256(payload).hexdigest()
            pin.download(SHA, artifact, out)
            self.assertEqual((out / ABI3).read_bytes(), b"wheel")
            self.assertFalse((out.parent / "bad").exists())

    def test_cu130_prefers_triton(self):
        with patch(
            "verify_runtime.version", return_value="3.9.0+gitb7ddcf86"
        ) as lookup:
            self.assertEqual(triton_distribution_version("cu130"), "3.9.0+gitb7ddcf86")
            lookup.assert_called_once_with("triton")

    def test_cu130_accepts_pytorch_triton_only(self):
        with patch(
            "verify_runtime.version",
            side_effect=[PackageNotFoundError("triton"), "3.5.0+git12345678"],
        ) as lookup:
            self.assertEqual(triton_distribution_version("cu130"), "3.5.0+git12345678")
            self.assertEqual(
                lookup.call_args_list, [call("triton"), call("pytorch-triton")]
            )

    def test_cu130_rejects_missing_distributions(self):
        with patch(
            "verify_runtime.version", side_effect=PackageNotFoundError("missing")
        ):
            with self.assertRaises(PackageNotFoundError):
                triton_distribution_version("cu130")

    def test_nightly_requires_upstream_distribution(self):
        for tag in ("cpu", "cu134", "rocm10.2"):
            with (
                self.subTest(tag=tag),
                patch(
                    "verify_runtime.version", side_effect=PackageNotFoundError("triton")
                ) as lookup,
            ):
                with self.assertRaises(PackageNotFoundError):
                    triton_distribution_version(tag)
                lookup.assert_called_once_with("triton")

    def test_checks_installed_distribution_not_just_module_version(self):
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        torch = f"2.17.0.dev{today}+cu134"
        triton = f"3.9.0+git{SHA[:8]}"
        verify_versions("cu134", SHA, torch, triton)
        verify_versions("cu130", "", "2.16.0.dev20261102+cu130", "3.9.0+gitb7ddcf86")
        with self.assertRaisesRegex(ValueError, "Stale"):
            verify_versions("cu134", SHA, "2.16.0.dev20200101+cu134", triton)
        with self.assertRaisesRegex(ValueError, "Expected Triton"):
            verify_versions("cu134", SHA, torch, "3.9.0+gitebdd5b6b")
        with self.assertRaisesRegex(ValueError, "Expected a rocm"):
            verify_versions("rocm10.2", SHA, torch, triton)
