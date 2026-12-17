#  Copyright (c) Meta Platforms, Inc. and affiliates.

import gzip
import json
import logging
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import zstandard as zstd
from torch.utils._traceback import CapturedTraceback
from tritonparse import structured_logging as sl


class StackTraceTest(unittest.TestCase):
    def test_stack_matches_summary(self):
        for skip in (0, 1, 2, 10000):
            captured = CapturedTraceback.extract(skip=skip)
            expected = [
                dict(line=f.lineno, name=f.name, filename=f.filename, loc=f.line)
                for f in captured.summary()
            ]
            with patch.object(CapturedTraceback, "extract", return_value=captured):
                self.assertEqual(sl.get_stack_trace(skip=skip), expected)

    def test_symbolized_frames_skip_and_reverse(self):
        captured = Mock(tb=object(), skip=1)
        raw = [dict(filename="<generated>", line=i, name=str(i)) for i in range(3)]
        with (
            patch.object(CapturedTraceback, "extract", return_value=captured),
            patch.object(
                torch._C,
                "_profiler",
                SimpleNamespace(symbolize_tracebacks=lambda _: [raw]),
                create=True,
            ),
        ):
            self.assertEqual(
                sl.get_stack_trace(), [dict(f, loc="") for f in raw[:0:-1]]
            )
        captured.summary.assert_not_called()

    def test_private_api_fallback(self):
        captured = Mock(tb=object(), skip=0)
        captured.summary.return_value = [
            SimpleNamespace(lineno=42, name="f", filename="src", line="f()")
        ]
        for result in (
            None,
            Mock(side_effect=TypeError("signature")),
            Mock(side_effect=RuntimeError("unsupported")),
            Mock(return_value=[]),
            Mock(return_value=None),
            Mock(return_value=[[{}]]),
        ):
            with (
                self.subTest(result=result),
                patch.object(CapturedTraceback, "extract", return_value=captured),
                patch.object(
                    torch._C,
                    "_profiler",
                    SimpleNamespace(symbolize_tracebacks=result),
                    create=True,
                ),
            ):
                captured.reset_mock()
                self.assertEqual(
                    sl.get_stack_trace(),
                    [dict(line=42, name="f", filename="src", loc="f()")],
                )
                captured.summary.assert_called_once_with()

    def test_live_call_sites(self):
        first = sl.get_stack_trace()
        second = sl.get_stack_trace()
        self.assertNotEqual(first[-1]["line"], second[-1]["line"])
        self.assertEqual(first[-1]["loc"], "first = sl.get_stack_trace()")
        self.assertEqual(second[-1]["loc"], "second = sl.get_stack_trace()")


class LaunchFormatTest(unittest.TestCase):
    def setUp(self):
        self.logger = logging.Logger("test_trace")
        self.logger.propagate = False
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.handler = sl.TritonTraceHandler(self.tmp.name)
        self.handler.setFormatter(sl.TritonJsonFormatter())
        self.addCleanup(self.handler.close)
        self.logger.addHandler(self.handler)
        config = patch.multiple(
            sl,
            triton_trace_log=self.logger,
            TRITON_TRACE_HANDLER=self.handler,
            _virtual_target=None,
            TRITON_TRACE_COMPRESSION="none",
            _KERNEL_ALLOWLIST_PATTERNS=None,
        )
        config.start()
        self.addCleanup(config.stop)

    def test_fast_path_and_fallbacks(self):
        data = {"nested": [math.inf, torch.float32, Path("source.py"), {2: (3,)}]}
        for ready, virtual, payload in (
            (True, None, None),
            (True, {"target": "test"}, None),
            (True, None, '{"k": 42}'),
            (False, None, None),
        ):
            metadata = sl._LaunchMetadata(sl.convert(data)) if ready else data
            with (
                patch.object(self.logger, "handle") as handle,
                patch.object(sl, "_virtual_target", virtual),
            ):
                sl.trace_structured_triton(
                    "launch", metadata_fn=lambda: metadata, payload_fn=lambda: payload
                )
            record = handle.call_args.args[0]
            record.created = 1700000000.0
            formatter = sl.TritonJsonFormatter()
            with patch.object(sl, "convert", wraps=sl.convert) as convert:
                event = json.loads(formatter.format(record))
                self.assertEqual(convert.called, not ready or bool(virtual or payload))
            record._json_ready = False
            self.assertEqual(event, json.loads(formatter.format(record)))
            self.assertEqual(
                event["nested"], ["inf", "torch.float32", "source.py", {"2": [3]}]
            )
            if payload:
                self.assertEqual(event["payload"], {"k": 42})
            if virtual:
                self.assertFalse(event["executed"])

    def _launch(self):
        metadata = Mock()
        metadata.get.return_value = {"name": "example", "stream": 0, "function": None}
        sl.LaunchHookImpl()(metadata)

    def test_propagation_disables_fast_path(self):
        self.logger.propagate = True
        with patch.object(self.handler, "emit") as emit:
            self._launch()
        emit.assert_called_once()
        self.assertFalse(emit.call_args.args[0]._json_ready)

    def test_record_enrichment(self):
        def enrich(record):
            record.metadata["extra"] = [math.inf, torch.float32]
            return True

        for owner in (self.logger, self.handler):
            owner.addFilter(enrich)
            self._launch()
            owner.removeFilter(enrich)

        class EnrichingFormatter(sl.TritonJsonFormatter):
            def format(self, record):
                enrich(record)
                return super().format(record)

        self.handler.setFormatter(EnrichingFormatter())
        self._launch()
        self.handler.setFormatter(sl.TritonJsonFormatter())
        other = logging.NullHandler()
        other.handle = enrich
        self.logger.handlers.insert(0, other)
        self._launch()
        events = Path(self.handler.log_file_name).read_text().splitlines()
        self.assertEqual(len(events), 4)
        for line in events:
            self.assertEqual(json.loads(line)["extra"], ["inf", "torch.float32"])

    def test_compressed_launch(self):
        for compression, decode in (
            ("gzip", gzip.decompress),
            ("zstd", zstd.ZstdDecompressor().decompress),
        ):
            with patch.object(sl, "TRITON_TRACE_COMPRESSION", compression):
                self.handler.prefix = compression
                self._launch()
                self.handler._ensure_stream_closed()
                self.handler.stream = None
                event = json.loads(
                    decode(Path(self.handler.log_file_name).read_bytes())
                )
                self.assertEqual(event["name"], "example")
                self.assertTrue(event["stack"])
