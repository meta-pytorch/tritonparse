# Copyright (c) Meta Platforms, Inc. and affiliates.

import math
import unittest
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from tritonparse.structured_logging import convert


class ConvertImportsTest(unittest.TestCase):
    def test_recursive_conversion_without_framework_imports(self):
        @dataclass
        class Source:
            path: Path

        Pair = namedtuple("Pair", ["x", "y"])
        data = {
            1: (None, True, 3, 1.5, "text"),
            "nested": [Pair(math.inf, -math.inf), {2, 1}, Source(Path("kernel.py"))],
        }
        # Intercept imports even when the frameworks are already in sys.modules.
        with patch("builtins.__import__", wraps=__import__) as imports:
            result = convert(data)

        self.assertEqual(
            result,
            {
                "1": [None, True, 3, 1.5, "text"],
                "nested": [
                    {"x": "inf", "y": "-inf"},
                    [1, 2],
                    {"path": "kernel.py"},
                ],
            },
        )
        for call in imports.call_args_list:
            self.assertNotIn(call.args[0].split(".")[0], ("torch", "triton"))
