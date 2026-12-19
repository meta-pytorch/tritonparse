# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Exercise the benchmark's parent process without importing torch or Triton."""

import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.gpu import test_trace_overhead as benchmark

_COMPILATION = {"event_type": "compilation", "payload": {"metadata": {"hash": "a"}}}
_BARE = {"event_type": "launch"}
_LAUNCH = {
    **_BARE,
    "compilation_metadata": {"hash": "a"},
    "extracted_args": {"x": {"type": "tensor"}},
}
_CALLS = benchmark._REPEATS * benchmark._CALLS


class TraceOverheadValidationTest(unittest.TestCase):
    def _sample(self, cached, *, workload="mlp", hook=True, mode="launch"):
        def child(cmd, *, env, **kwargs):
            self.assertEqual(env["TORCHINDUCTOR_CUDAGRAPHS"], "0")
            root = Path(cmd[-1])
            logs = root / "logs"
            logs.mkdir()
            first = logs / "first.ndjson"
            if mode != "off":
                first.write_text(json.dumps(_COMPILATION) + "\n")
            if mode == "launch":
                with first.open("a") as stream:
                    stream.write(json.dumps(_BARE) + "\n")  # warmup
            before = benchmark._offsets(root)
            for path, events in (
                (first, cached[::2]),
                (logs / "second.ndjson", cached[1::2]),
            ):
                with path.open("a") as stream:
                    for event in events:
                        stream.write(json.dumps(event) + "\n")
            metrics = {
                "before": before,
                "after": benchmark._offsets(root),
                "has_inductor_hook": hook,
                "first_ms": 1,
                "cached_us": 2,
                "init_ms": 0 if mode == "off" else 3,
            }
            with first.open("a") as stream:
                stream.write(json.dumps(_BARE) + "\n")  # teardown
            (root / "result.json").write_text(json.dumps(metrics))

        with (
            patch.dict(os.environ, TORCHINDUCTOR_CUDAGRAPHS="1"),
            patch.object(benchmark.subprocess, "run", child),
        ):
            return benchmark.TraceOverheadTest()._sample(workload, mode)

    def test_window_per_file(self):
        result = self._sample([_LAUNCH] * _CALLS)
        self.assertEqual(result["cached_launches"], _CALLS)
        self.assertEqual(result["events"], {"compilation": 1, "launch": _CALLS + 1})
        self.assertEqual(result["init_ms"], 3)

    def test_only_unsupported_inductor_skips(self):
        with self.assertRaisesRegex(unittest.SkipTest, "run_jit_post_compile_hook"):
            self._sample([_BARE] * _CALLS, hook=False)
        with self.assertRaises(AssertionError):
            self._sample([_BARE] * _CALLS)
        with self.assertRaises(AssertionError):
            self._sample([_BARE] * _CALLS, workload="add", hook=False)

    def test_one_bad_record_fails_even_without_hook(self):
        for event in (
            _BARE,
            {**_LAUNCH, "compilation_metadata": {"hash": "unknown"}},
            {**_LAUNCH, "compilation_metadata": {}},
            {**_BARE, "compilation_metadata": {"hash": "a"}},
            {**_LAUNCH, "extracted_args": {}},
            {**_LAUNCH, "extracted_args": {"_note": "capture"}},
            {**_LAUNCH, "extracted_args": {"x": {}}},
            {**_LAUNCH, "extracted_args": {"n": {"type": "int"}}},
        ):
            with self.subTest(event=event), self.assertRaises(AssertionError):
                self._sample([_LAUNCH] * (_CALLS - 1) + [event], hook=False)

    def test_recompilation_and_lost_launches_fail(self):
        for events in (
            [],
            [_LAUNCH] * (_CALLS - 1),
            [_LAUNCH] * _CALLS + [_COMPILATION],
        ):
            with self.subTest(count=len(events)), self.assertRaises(AssertionError):
                self._sample(events, hook=False)

    def test_modes_without_launches(self):
        for mode in ("off", "compile"):
            with self.subTest(mode=mode):
                self.assertEqual(self._sample([], mode=mode)["cached_launches"], 0)
                with self.assertRaises(AssertionError):
                    self._sample([_LAUNCH], mode=mode)
