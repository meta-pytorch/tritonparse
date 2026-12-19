# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Measure cold first calls and cached launches in isolated processes.

Run with TRITONPARSE_RUN_BENCHMARKS=1 python -m unittest tests.gpu.test_trace_overhead -v
init_ms times tracing setup alone. The cold sample includes compilation and execution.
MLP launch tracing without Inductor JIT hook support (e.g. stock PyTorch 2.8)
is skipped if the launches lack metadata. No partial baseline is printed.
Cached wall time includes host-side tracing and device completion.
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


def _offsets(root: Path) -> dict[str, int]:
    # Uncompressed NDJSON is flushed per event. Bound each file independently
    # so neither warmups nor process teardown can count as cached launches.
    return {
        str(path.relative_to(root)): path.stat().st_size
        for path in (root / "logs").rglob("*.ndjson")
    }


def _events(root: Path, start: dict[str, int], stop: dict[str, int]):
    for name, end in stop.items():
        with (root / name).open("rb") as stream:
            stream.seek(start.get(name, 0))
            while stream.tell() < end:
                yield json.loads(stream.readline())


_REPEATS = 7
_CALLS = 50


def _measure(workload: str, mode: str, root: Path) -> None:
    import torch

    # Otherwise init() and first-call stack capture pay different import costs.
    import torch._inductor.config as inductor_config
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

        init_ms = 0.0
        if mode != "off":
            start = time.perf_counter_ns()
            init(
                str(root / "logs"),
                enable_trace_launch=mode == "launch",
                compression="none",
            )
            init_ms = (time.perf_counter_ns() - start) / 1e6
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        result = run()
        torch.cuda.synchronize()
        first_ms = (time.perf_counter_ns() - start) / 1e6
        torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-4)

        for _ in range(10):
            run()
        torch.cuda.synchronize()
        before = _offsets(root)
        samples = []
        for _ in range(_REPEATS):
            start = time.perf_counter_ns()
            for _ in range(_CALLS):
                run()
            torch.cuda.synchronize()
            samples.append((time.perf_counter_ns() - start) / (_CALLS * 1000))
        after = _offsets(root)
    metrics = {
        "init_ms": init_ms,
        "has_inductor_hook": hasattr(inductor_config, "run_jit_post_compile_hook"),
        "after": after,
        "first_ms": first_ms,
        "cached_us": statistics.median(samples),
        "before": before,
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
                TORCHINDUCTOR_CUDAGRAPHS="0",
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
            metrics = json.loads((root / "result.json").read_text())
            return self._validate(root, workload, mode, metrics)

    def _validate(self, root, workload, mode, metrics):
        before = metrics.pop("before")
        after = metrics.pop("after")
        has_hook = metrics.pop("has_inductor_hook")
        self.assertGreater(metrics["first_ms"], 0)
        self.assertGreater(metrics["cached_us"], 0)
        if mode == "off":
            self.assertEqual(metrics["init_ms"], 0)
        else:
            self.assertGreater(metrics["init_ms"], 0)

        counts = Counter()
        hashes = set()
        for event in _events(root, {}, before):
            counts[event["event_type"]] += 1
            if event["event_type"] == "compilation":
                kernel_hash = event["payload"]["metadata"]["hash"]
                self.assertIsInstance(kernel_hash, str)
                self.assertTrue(kernel_hash.strip())
                hashes.add(kernel_hash)
        self.assertEqual(bool(hashes), mode != "off")

        launches = missing = 0
        for event in _events(root, before, after):
            kind = event["event_type"]
            counts[kind] += 1
            self.assertNotEqual(kind, "compilation", "recompiled during timing")
            if kind != "launch":
                continue
            launches += 1
            if "compilation_metadata" not in event and "extracted_args" not in event:
                missing += 1
                continue
            metadata = event.get("compilation_metadata")
            self.assertIsInstance(metadata, dict)
            kernel_hash = metadata.get("hash")
            self.assertIsInstance(kernel_hash, str)
            self.assertIn(
                kernel_hash, hashes, f"cached launch {launches}: unrecorded hash"
            )
            args = event.get("extracted_args")
            self.assertIsInstance(args, dict)
            types = set()
            for arg in args.values():
                self.assertIsInstance(arg, dict)
                self.assertIsInstance(arg.get("type"), str)
                self.assertTrue(arg["type"].strip())
                types.add(arg["type"])
            # Both workloads pass tensors. Empty and capture-only records
            # must not qualify as full argument extraction.
            self.assertIn(
                "tensor", types, f"cached launch {launches}: missing tensor args"
            )

        if mode == "launch":
            self.assertGreaterEqual(launches, _REPEATS * _CALLS)
            self.assertEqual(launches % (_REPEATS * _CALLS), 0)
            if workload == "mlp" and not has_hook and missing == launches:
                self.skipTest(
                    "Unsupported MLP launch tracing: Inductor lacks "
                    "run_jit_post_compile_hook and no cached launch has metadata"
                )
            self.assertEqual(
                missing, 0, f"{missing}/{launches} cached launches lack metadata"
            )
        else:
            self.assertEqual(counts["launch"], 0)
        return {**metrics, "cached_launches": launches, "events": dict(counts)}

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
