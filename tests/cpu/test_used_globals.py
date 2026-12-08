# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Tests for kernel-referenced globals capture and reproducer injection.

A `@triton.jit` kernel reads module globals as compile-time constants. The
trace records them from `JITFunction.used_global_vals`, and a COPY-mode
reproducer re-emits them wrapped in `tl.constexpr`, matching how the kernel
originally read them.
"""

import unittest
from enum import IntEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
import triton.language as tl
from tritonparse._json_compat import dumps, loads
from tritonparse.reproducer.ingestion.ndjson import (
    ContextBundle,
    get_kernel_info,
    KernelInfo,
)
from tritonparse.reproducer.placeholder_replacer import (
    _used_global_assignment,
    DefaultPlaceholderReplacer,
    DependentSourceResult,
)
from tritonparse.structured_logging import convert, extract_metadata_from_src
from tritonparse.validation.json_validator import _validate_record
from tritonparse.validation.schema_loader import get_schema


class _MaskMode(IntEnum):
    CAUSAL = 0
    LOCAL = 4


class _FloatSub(float):
    pass


class _StrSub(str):
    pass


def _capture_used_globals(used_global_vals, fn_globals=None, name="test_kernel"):
    """Run trace-time capture over a stub compilation source and round-trip JSON."""
    fn_attrs = {
        "cache_key": "key",
        "used_global_vals": used_global_vals,
        "__name__": name,
    }
    if fn_globals is not None:
        fn_attrs["__globals__"] = fn_globals
    fn = SimpleNamespace(**fn_attrs)
    src = SimpleNamespace(fn=fn, attrs={}, constants={})
    trace_data = {"metadata": {}}
    extract_metadata_from_src(trace_data, src)
    return loads(dumps(convert(trace_data["metadata"].get("used_globals", {}))))


class UsedGlobalsCaptureTest(unittest.TestCase):
    def test_constexpr_instance_is_unwrapped_and_tagged(self) -> None:
        captured = _capture_used_globals({("MASK_CAUSAL", 1): (tl.constexpr(True), {})})
        self.assertEqual(
            captured, {"MASK_CAUSAL": {"value": True, "is_constexpr": True}}
        )

    def test_plain_scalar_is_recorded_as_non_constexpr(self) -> None:
        captured = _capture_used_globals({("BLOCK_SIZE", 1): (128, {})})
        self.assertEqual(
            captured, {"BLOCK_SIZE": {"value": 128, "is_constexpr": False}}
        )

    def test_non_finite_float_is_tagged_by_type(self) -> None:
        captured = _capture_used_globals(
            {("NEG_INF", 1): (tl.constexpr(float("-inf")), {})}
        )
        self.assertEqual(
            captured,
            {
                "NEG_INF": {
                    "value": "-inf",
                    "type": "float",
                    "is_constexpr": True,
                }
            },
        )

    def test_scalar_subclasses_are_normalized_to_builtins(self) -> None:
        fn = SimpleNamespace(
            cache_key="key",
            used_global_vals={
                ("MASK", 1): (_MaskMode.LOCAL, {}),
                ("SCALE", 1): (_FloatSub(0.25), {}),
                ("MODE", 1): (_StrSub("ieee"), {}),
            },
        )
        src = SimpleNamespace(fn=fn, attrs={}, constants={})
        trace_data = {"metadata": {}}
        extract_metadata_from_src(trace_data, src)
        raw = trace_data["metadata"]["used_globals"]
        self.assertIs(type(raw["MASK"]["value"]), int)
        self.assertEqual(raw["MASK"]["value"], 4)
        self.assertIs(type(raw["SCALE"]["value"]), float)
        self.assertEqual(raw["SCALE"]["value"], 0.25)
        self.assertIs(type(raw["MODE"]["value"]), str)
        self.assertEqual(raw["MODE"]["value"], "ieee")
        round_tripped = loads(dumps(convert(raw)))
        self.assertEqual(round_tripped["MASK"]["value"], 4)

    def test_none_and_empty_used_global_vals_skip_without_error(self) -> None:
        with patch.object(
            torch._utils_internal, "justknobs_check", side_effect=AssertionError("boom")
        ):
            self.assertEqual(_capture_used_globals(None), {})
            self.assertEqual(_capture_used_globals({}), {})

    def test_justknob_false_disables_capture(self) -> None:
        with patch.object(
            torch._utils_internal, "justknobs_check", return_value=False
        ) as mock_jk:
            captured = _capture_used_globals({("BLOCK_SIZE", 1): (128, {})})
        self.assertEqual(captured, {})
        mock_jk.assert_called_once_with(
            "pytorch/tritonparse/used_globals:enable_used_globals_capture"
        )

    def test_cross_module_same_value_does_not_warn(self) -> None:
        kernel_globals = {"MASK_CAUSAL": 0}
        helper_globals = {"MASK_CAUSAL": 0}
        with self.assertNoLogs("tritonparse.structured_logging", level="WARNING"):
            captured = _capture_used_globals(
                {
                    ("MASK_CAUSAL", 1): (0, helper_globals),
                    ("MASK_CAUSAL", 2): (0, kernel_globals),
                },
                fn_globals=kernel_globals,
            )
        self.assertEqual(captured, {"MASK_CAUSAL": {"value": 0, "is_constexpr": False}})

    def test_cross_module_conflict_warns_and_prefers_kernel_globals(self) -> None:
        kernel_globals = {"SCALE": 1.0, "FLAG": True}
        helper_globals = {"SCALE": 2.0, "FLAG": 1}
        for order in (
            {
                ("SCALE", 1): (2.0, helper_globals),
                ("SCALE", 2): (1.0, kernel_globals),
                ("FLAG", 1): (1, helper_globals),
                ("FLAG", 2): (True, kernel_globals),
            },
            {
                ("SCALE", 1): (1.0, kernel_globals),
                ("SCALE", 2): (2.0, helper_globals),
                ("FLAG", 1): (True, kernel_globals),
                ("FLAG", 2): (1, helper_globals),
            },
        ):
            with self.subTest(order=list(order.items())):
                with self.assertLogs(
                    "tritonparse.structured_logging", level="WARNING"
                ) as logs:
                    captured = _capture_used_globals(order, fn_globals=kernel_globals)
                self.assertEqual(captured["SCALE"]["value"], 1.0)
                self.assertIs(captured["FLAG"]["value"], True)
                self.assertTrue(any("SCALE" in msg for msg in logs.output))
                self.assertTrue(any("FLAG" in msg for msg in logs.output))

    def test_unsupported_values_are_skipped(self) -> None:
        captured = _capture_used_globals(
            {
                ("POINTS", 1): ([1, 2], {}),
                ("DTYPE", 1): (tl.float32, {}),
            }
        )
        self.assertEqual(captured, {})

    def test_captured_used_globals_pass_compilation_schema(self) -> None:
        captured = _capture_used_globals(
            {
                ("MASK_CAUSAL", 1): (tl.constexpr(True), {}),
                ("BLOCK_SIZE", 1): (128, {}),
                ("NEG_INF", 1): (tl.constexpr(float("-inf")), {}),
                ("NONE_VAL", 1): (tl.constexpr(None), {}),
            }
        )
        comp_event = {
            "event_type": "compilation",
            "pid": 1,
            "timestamp": "2026-12-08T00:00:00.000000Z",
            "payload": {
                "metadata": {
                    "hash": "abc",
                    "name": "test_kernel",
                    "used_globals": captured,
                }
            },
        }
        errors = _validate_record(comp_event, get_schema("compilation"))
        self.assertEqual(errors, [])


class UsedGlobalsIngestionTest(unittest.TestCase):
    def test_kernel_info_carries_encoded_globals(self) -> None:
        encoded = {"BLOCK_SIZE": {"value": 128, "is_constexpr": False}}
        comp_event = {
            "payload": {
                "python_source": {
                    "code": "@triton.jit\ndef kernel():\n    pass\n",
                    "file_path": "/tmp/kernel.py",
                },
                "metadata": {"name": "kernel", "used_globals": encoded},
            },
            "stack": [],
        }
        kernel_info = get_kernel_info(comp_event)
        self.assertEqual(kernel_info.used_globals, encoded)

    def test_null_used_globals_defaults_to_empty_dict(self) -> None:
        comp_event = {
            "payload": {
                "python_source": {
                    "code": "@triton.jit\ndef kernel():\n    pass\n",
                    "file_path": "/tmp/kernel.py",
                },
                "metadata": {"name": "kernel", "used_globals": None},
            },
            "stack": [],
        }
        kernel_info = get_kernel_info(comp_event)
        self.assertEqual(kernel_info.used_globals, {})


class UsedGlobalAssignmentTest(unittest.TestCase):
    def test_constexpr_and_plain_values_are_wrapped(self) -> None:
        self.assertEqual(
            _used_global_assignment(
                "MASK_CAUSAL", {"value": True, "is_constexpr": True}
            ),
            "MASK_CAUSAL = tl.constexpr(True)",
        )
        self.assertEqual(
            _used_global_assignment(
                "BLOCK_SIZE", {"value": 128, "is_constexpr": False}
            ),
            "BLOCK_SIZE = tl.constexpr(128)",
        )

    def test_non_finite_float_uses_float_call(self) -> None:
        self.assertEqual(
            _used_global_assignment(
                "NEG_INF",
                {"value": "-inf", "type": "float", "is_constexpr": True},
            ),
            "NEG_INF = tl.constexpr(float('-inf'))",
        )
        self.assertEqual(
            _used_global_assignment("POS_INF", float("inf")),
            "POS_INF = tl.constexpr(float('inf'))",
        )

    def test_legacy_bare_values_and_subclasses_are_wrapped(self) -> None:
        self.assertEqual(
            _used_global_assignment("SCALE", 0.5), "SCALE = tl.constexpr(0.5)"
        )
        self.assertEqual(
            _used_global_assignment("MODE", "ieee"), "MODE = tl.constexpr('ieee')"
        )
        self.assertEqual(
            _used_global_assignment("MASK", _MaskMode.LOCAL),
            "MASK = tl.constexpr(4)",
        )

    def test_unrepresentable_values_and_invalid_names_are_skipped(self) -> None:
        self.assertIsNone(_used_global_assignment("POINTS", {"value": [1, 2]}))
        self.assertIsNone(_used_global_assignment("THING", object()))
        for bad_name in ("1bad", "for", "None", "x = 1; evil", ""):
            with self.subTest(bad_name=bad_name):
                self.assertIsNone(_used_global_assignment(bad_name, 1))

    def test_assignments_execute_as_valid_python(self) -> None:
        lines = [
            _used_global_assignment(
                "MASK_CAUSAL", {"value": True, "is_constexpr": True}
            ),
            _used_global_assignment(
                "NEG_INF",
                {"value": "-inf", "type": "float", "is_constexpr": True},
            ),
        ]
        namespace = {"tl": tl}
        exec("\n".join(line for line in lines if line is not None), namespace)
        self.assertIs(namespace["MASK_CAUSAL"].value, True)
        self.assertEqual(namespace["NEG_INF"].value, float("-inf"))


class CopyModeUsedGlobalsInjectionTest(unittest.TestCase):
    def _make_bundle(self, used_globals):
        kernel_info = KernelInfo(
            file_path="/tmp/nonexistent_kernel.py",
            function_name="my_kernel",
            source_code="@triton.jit\ndef my_kernel(x):\n    y = MASK_CAUSAL\n",
            call_stack=[],
            used_globals=used_globals,
        )
        return ContextBundle(
            kernel_info=kernel_info,
            compile={"num_warps": 4, "num_stages": 2},
            launch={"grid": [1, 1, 1], "kwargs": {}},
            args={},
            tensor_args={},
            raw_launch_event={},
            raw_comp_event={},
        )

    def test_copy_mode_places_globals_after_dep_imports_and_before_kernel(self) -> None:
        dep_result = DependentSourceResult(
            functions={"mod.helper": "def helper(mode=MASK_CAUSAL):\n    return mode"},
            import_statements=["import math"],
        )
        bundle = self._make_bundle({"MASK_CAUSAL": {"value": 0, "is_constexpr": False}})
        replacer = DefaultPlaceholderReplacer(preserve_autotune=False)
        with patch.object(replacer, "_get_dependent_sources", return_value=dep_result):
            rendered = replacer._render_copy_kernel_import(bundle)

        imp_idx = rendered.index("import math")
        const_idx = rendered.index("MASK_CAUSAL = tl.constexpr(0)")
        kernel_idx = rendered.index("def my_kernel")
        helper_idx = rendered.index("def helper(mode=MASK_CAUSAL)")
        self.assertLess(imp_idx, const_idx)
        self.assertLess(const_idx, kernel_idx)
        self.assertLess(const_idx, helper_idx)

    def test_preserve_autotune_places_globals_before_dependent_functions(self) -> None:
        dep_result = DependentSourceResult(
            functions={
                "mod.make_configs": (
                    "def make_configs(mode=MASK_CAUSAL):\n    return mode"
                )
            },
            import_statements=["import math"],
        )
        bundle = self._make_bundle({"MASK_CAUSAL": {"value": 0, "is_constexpr": False}})
        replacer = DefaultPlaceholderReplacer(preserve_autotune=True)
        with (
            patch.object(replacer, "_get_dependent_sources", return_value=dep_result),
            patch(
                "tritonparse.reproducer.placeholder_replacer.extract_function_with_decorators",
                return_value=None,
            ),
        ):
            rendered = replacer._render_copy_kernel_import(bundle)

        imp_idx = rendered.index("import math")
        const_idx = rendered.index("MASK_CAUSAL = tl.constexpr(0)")
        helper_idx = rendered.index("def make_configs(mode=MASK_CAUSAL)")
        kernel_idx = rendered.index("def my_kernel")
        self.assertLess(imp_idx, const_idx)
        self.assertLess(const_idx, helper_idx)
        self.assertLess(helper_idx, kernel_idx)

        with TemporaryDirectory() as tmpdir:
            script_path = Path(tmpdir) / "repro.py"
            script_path.write_text(rendered, encoding="utf-8")
            namespace = {}
            exec(compile(rendered, str(script_path), "exec"), namespace)
        self.assertEqual(namespace["make_configs"]().value, 0)
        kernel_fn = namespace["imported_kernel_function"]
        _ = kernel_fn.cache_key
        captured_names = {name for name, _ in kernel_fn.used_global_vals}
        self.assertIn("MASK_CAUSAL", captured_names)
