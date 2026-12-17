# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Measure cold first calls and cached launches in isolated processes.

Run with TRITONPARSE_RUN_BENCHMARKS=1 python -m unittest tests.gpu.test_trace_overhead -v
The cold sample includes compilation and execution. Cached wall time includes
host-side tracing and device completion. No machine-specific timing thresholds.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from pathlib import Path


def _events(root: Path) -> Counter:
    counts = Counter()
    for path in (root / "logs").rglob("*.ndjson"):
        with path.open() as stream:
            for line in stream:
                counts[json.loads(line)["event_type"]] += 1
    return counts


_REPEATS = 7
_CALLS = 50


def _measure(workload: str, mode: str, root: Path) -> None:
    import torch
    from tests.gpu.test_launch_tracing import add_kernel
    from tritonparse.structured_logging import init

    torch.manual_seed(42)
    x = torch.randn(128, 256, device="cuda")
    with torch.no_grad():
        if workload == "add":
            y = torch.randn_like(x)
            output = torch.empty_like(x)
            expected = x + y

            def run():
                add_kernel[(128,)](x, y, output, x.numel(), BLOCK_SIZE=256)
                return output

        else:
            model = (
                torch.nn.Sequential(
                    torch.nn.Linear(256, 512), torch.nn.SiLU(), torch.nn.Linear(512, 64)
                )
                .cuda()
                .eval()
            )
            expected = model(x)
            compiled = torch.compile(model, fullgraph=True)

            def run():
                return compiled(x)

        if mode != "off":
            init(
                str(root / "logs"),
                enable_trace_launch=mode == "launch",
                compression="none",
            )
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = run()
        torch.cuda.synchronize()
        first_ms = (time.perf_counter_ns() - start) / 1e6
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

        for _ in range(10):
            run()
        torch.cuda.synchronize()
        before = _events(root)
        samples = []
        for _ in range(_REPEATS):
            start = time.perf_counter_ns()
            for _ in range(_CALLS):
                run()
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / (_CALLS * 1000))
    metrics = {
        "first_ms": first_ms,
        "cached_us": statistics.median(samples),
        "before": dict(before),
    }
    (root / "result.json").write_text(json.dumps(metrics))


@unittest.skipUnless(
    os.environ.get("TRITONPARSE_RUN_BENCHMARKS") == "1", "opt-in GPU benchmark"
)
class TraceOverheadTest(unittest.TestCase):
    def _sample(self, workload, mode):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith(("TRITON_TRACE", "TRITONPARSE_"))
            }
            env.update(
                TRITON_CACHE_DIR=str(root / "triton"),
                TORCHINDUCTOR_CACHE_DIR=str(root / "inductor"),
                TORCHINDUCTOR_COMPILE_THREADS="1",
                TORCHINDUCTOR_FX_GRAPH_CACHE="0",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tests.gpu.test_trace_overhead",
                    workload,
                    mode,
                    tmp,
                ],
                env=env,
                check=True,
                timeout=300,
            )
            counts = _events(root)
            metrics = json.loads((root / "result.json").read_text())
            before = Counter(metrics.pop("before"))
            self.assertEqual(counts["compilation"] > 0, mode != "off")
            self.assertEqual(counts["compilation"], before["compilation"])
            launches = counts["launch"] - before["launch"]
            if mode == "launch":
                self.assertGreaterEqual(launches, _REPEATS * _CALLS)
                self.assertEqual(launches % (_REPEATS * _CALLS), 0)
            else:
                self.assertEqual(counts["launch"], 0)
            metrics["cached_launches"] = launches
            self.assertGreater(metrics["first_ms"], 0)
            self.assertGreater(metrics["cached_us"], 0)
            return {**metrics, "events": dict(counts)}

    def test_overhead(self):
        import torch

        if not torch.cuda.is_available():
            self.skipTest("GPU required")
        for workload in ("add", "mlp"):
            with self.subTest(workload=workload):
                results = {
                    mode: self._sample(workload, mode)
                    for mode in ("off", "compile", "launch")
                }
                print(
                    json.dumps(
                        {"workload": workload, "results": results}, sort_keys=True
                    )
                )


if __name__ == "__main__":
    _measure(sys.argv[1], sys.argv[2], Path(sys.argv[3]))
