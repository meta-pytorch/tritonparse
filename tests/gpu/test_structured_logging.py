# Copyright (c) Meta Platforms, Inc. and affiliates.
"""
Tests for tritonparse structured logging functionality.

Test Plan:
```
TORCHINDUCTOR_FX_GRAPH_CACHE=0 python -m unittest tests.gpu.test_structured_logging -v
```
"""

import json
import os
import re
import shutil
import tempfile
import unittest
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Union

import torch
import triton  # @manual=//triton:triton
import triton.language as tl  # @manual=//triton:triton
import tritonparse.parse.utils
import tritonparse.structured_logging
from parameterized import parameterized  # @manual
from tests.test_utils import GPUTestBase, is_amd_gpu
from triton.compiler import ASTSource, IRSource  # @manual=//triton:triton
from triton.knobs import CompileTimes  # @manual=//triton:triton
from tritonparse.parse.ir_parser import extract_sass_pc_mappings
from tritonparse.shared_vars import TEST_KEEP_OUTPUT
from tritonparse.structured_logging import convert, extract_python_source_info
from tritonparse.tools.compression import detect_compression, open_compressed_file
from tritonparse.tools.disasm import is_nvdisasm_available


class TestStructuredLogging(GPUTestBase):
    """Tests for structured logging functionality."""

    def test_extract_python_source_info(self):
        """Test extract_python_source_info function"""

        # Define kernel inside the test function
        @triton.jit
        def extract_test_kernel(
            x_ptr,
            y_ptr,
            n_elements,
            BLOCK_SIZE: tl.constexpr,
        ):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            x = tl.load(x_ptr + offsets, mask=mask)
            y = x * 3.0  # Simple operation: multiply by 3
            tl.store(y_ptr + offsets, y, mask=mask)

        trace_data = defaultdict(dict)

        def compile_listener(
            src: Union[ASTSource, IRSource],
            metadata: dict[str, str],
            metadata_group: dict[str, Any],
            times: CompileTimes,
            cache_hit: bool,
        ) -> None:
            extract_python_source_info(trace_data, src)

        # Set up compilation listener
        triton.knobs.compilation.listener = compile_listener

        torch.manual_seed(0)
        size = (512, 512)
        a = torch.randn(size, device=self.cuda_device, dtype=torch.float32)

        # Use the kernel defined inside this test function
        n_elements = a.numel()
        c = torch.empty_like(a)
        BLOCK_SIZE = 256
        grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
        extract_test_kernel[grid](a, c, n_elements, BLOCK_SIZE)

        torch.cuda.synchronize()
        self.assertIn("python_source", trace_data)
        self.assertIn("file_path", trace_data["python_source"])
        triton.knobs.compilation.listener = None

    def test_convert(self):
        """Test convert function with various data types"""
        # Test with primitive types
        self.assertEqual(convert(42), 42)
        self.assertEqual(convert("hello"), "hello")
        self.assertEqual(convert(3.14), 3.14)
        self.assertIsNone(convert(None))
        self.assertTrue(convert(True))

        # Test with a dictionary
        test_dict = {"a": 1, "b": "string", "c": 3.14}
        self.assertEqual(convert(test_dict), test_dict)

        # Test with a list
        test_list = [1, "string", 3.14]
        self.assertEqual(convert(test_list), test_list)

        # Test with a dataclass
        @dataclass
        class TestDataClass:
            x: int
            y: str
            z: float

        test_dataclass = TestDataClass(x=42, y="hello", z=3.14)
        expected_dict = {"x": 42, "y": "hello", "z": 3.14}
        self.assertEqual(convert(test_dataclass), expected_dict)

        # Test with nested structures
        @dataclass
        class NestedDataClass:
            name: str
            value: int

        nested_structure = {
            "simple_key": "simple_value",
            "list_key": [1, 2, NestedDataClass(name="test", value=42)],
            "dict_key": {"nested_key": NestedDataClass(name="nested", value=100)},
        }

        expected_nested = {
            "simple_key": "simple_value",
            "list_key": [1, 2, {"name": "test", "value": 42}],
            "dict_key": {"nested_key": {"name": "nested", "value": 100}},
        }

        self.assertEqual(convert(nested_structure), expected_nested)
        # JSON scalars and nested containers share a fast path, but Triton
        # and torch values inside the same record still need conversion.
        self.assertEqual(
            convert(
                {"nested": [tl.constexpr(4), tl.float32, torch.float32, float("inf")]}
            ),
            {
                "nested": [
                    4,
                    "triton.language.core.dtype('fp32')",
                    "torch.float32",
                    "inf",
                ]
            },
        )
        print("✓ Convert function tests passed")

    def _enable_sass(self) -> bool:
        # The Triton wheel can ship nvdisasm even on ROCm hosts.
        if is_amd_gpu():
            print("Skipping SASS verification on AMD")
            return False
        if not is_nvdisasm_available():
            if os.getenv("TRITONPARSE_REQUIRE_SASS") == "1":
                self.fail("TRITONPARSE_REQUIRE_SASS=1 requires an executable nvdisasm")
            print("Skipping SASS verification: nvdisasm unavailable")
            return False

        # Triton probes --version on the same tool used by disasm.extract.
        tool = triton.knobs.nvidia.nvdisasm
        path = shutil.which(tool.path) or tool.path
        print(f"nvdisasm: {path} (version {tool.version})")
        return True

    def _read_trace(
        self, directory: str, suffix: str, compression: str
    ) -> tuple[int, list[dict[str, Any]]]:
        files = [name for name in os.listdir(directory) if name.endswith(suffix)]
        self.assertTrue(files, f"No {suffix} files found in {directory}")
        launches = 0
        compilations = []
        for name in files:
            path = os.path.join(directory, name)
            self.assertEqual(detect_compression(path), compression, path)
            with open_compressed_file(path) as f:
                for line in f:
                    if not line.strip():
                        continue
                    event = json.loads(line)
                    event_type = event.get("event_type")
                    if event_type == "launch":
                        launches += 1
                    elif event_type == "compilation":
                        compilations.append(event["payload"])
        return launches, compilations

    def _sass_files(
        self, compilations: list[dict[str, Any]]
    ) -> dict[tuple[str, str], str]:
        artifacts = {}
        for payload in compilations:
            kernel_hash = payload["metadata"]["hash"]
            files = payload["file_content"]
            names = [name for name in files if name.endswith(".sass")]
            self.assertTrue(names, f"No SASS for compilation {kernel_hash}")
            for name in names:
                content = files[name]
                self.assertIsInstance(content, str, name)
                key = (kernel_hash, name)
                if key in artifacts:
                    self.assertEqual(content, artifacts[key], f"Conflicting {name}")
                artifacts[key] = content
        return artifacts

    def _assert_mapped_sass(self, name: str, content: str) -> None:
        self.assertRegex(content, r"^Function:[ \t]*\S+", name)
        # A PC comment alone is enough for the mapper, but not an instruction.
        instruction = re.compile(
            r"\s*/\*([0-9a-fA-F]+)\*/\s*(?:@!?U?P\w+\s+)?"
            r"[A-Z][A-Z0-9_.]*(?:\s+[^;]*)?;"
        )
        instruction_pcs = {
            int(match[1], 16)
            for line in content.splitlines()
            if (match := instruction.match(line))
        }
        self.assertTrue(instruction_pcs, f"No SASS instructions in {name}")
        mappings = extract_sass_pc_mappings(content)
        python_pcs = {
            pc
            for pc, loc in mappings.items()
            if loc["file"].endswith(".py") and loc["line"] > 0
        }
        mapped = instruction_pcs & python_pcs
        self.assertTrue(mapped, f"No instruction PC maps to Python source in {name}")
        print(f"{name}: {len(mapped)} of {len(instruction_pcs)} PCs map to Python")

    @parameterized.expand(
        [
            ("none",),
            ("gzip",),
            ("zstd",),
        ]
    )
    def test_whole_workflow(self, compression):
        """Test unified_parse functionality including SASS extraction with different compression modes"""

        # Define a simple kernel directly in the test function
        @triton.jit
        def test_kernel(x_ptr, y_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
            pid = tl.program_id(axis=0)
            block_start = pid * BLOCK_SIZE
            offsets = block_start + tl.arange(0, BLOCK_SIZE)
            mask = offsets < n_elements

            x = tl.load(x_ptr + offsets, mask=mask)
            y = x + 1.0  # Simple operation: add 1
            tl.store(y_ptr + offsets, y, mask=mask)

        # Simple function to run the kernel
        def run_test_kernel(x):
            n_elements = x.numel()
            y = torch.empty_like(x)
            BLOCK_SIZE = 256
            grid = (triton.cdiv(n_elements, BLOCK_SIZE),)
            test_kernel[grid](x, y, n_elements, BLOCK_SIZE)
            return y

        enable_sass = self._enable_sass()
        temp_dir = tempfile.mkdtemp()
        if TEST_KEEP_OUTPUT:
            print(f"Preserving temporary directory (TEST_KEEP_OUTPUT=1): {temp_dir}")
        else:
            self.addCleanup(shutil.rmtree, temp_dir)
        temp_dir_logs = os.path.join(temp_dir, "logs")
        temp_dir_parsed = os.path.join(temp_dir, "parsed_output")
        os.makedirs(temp_dir_logs, exist_ok=True)
        os.makedirs(temp_dir_parsed, exist_ok=True)
        print(f"Temporary directory: {temp_dir}")
        print(f"Compression mode: {compression}")

        # An environment override would make all three cases use the same codec.
        key = "TRITON_TRACE_COMPRESSION"
        if key in os.environ:
            self.addCleanup(os.environ.update, {key: os.environ.pop(key)})
        self.addCleanup(
            setattr,
            tritonparse.structured_logging,
            key,
            tritonparse.structured_logging.TRITON_TRACE_COMPRESSION,
        )
        tritonparse.structured_logging.init(
            temp_dir_logs,
            enable_trace_launch=True,
            enable_sass_dump=enable_sass,
            compression=compression,
        )

        # Generate test data and run kernels
        torch.manual_seed(0)
        size = (512, 512)  # Smaller size for faster testing
        x = torch.randn(size, device=self.cuda_device, dtype=torch.float32)

        # Run kernel twice to generate compilation and launch events
        run_test_kernel(x)
        run_test_kernel(x)
        torch.cuda.synchronize()

        launches, compilations = self._read_trace(temp_dir_logs, ".ndjson", compression)
        hashes = {payload["metadata"]["hash"] for payload in compilations}
        self.assertEqual(len(hashes), 1, "Expected one unique compilation hash")
        self.assertTrue(all(hashes), "Empty compilation hash")
        self.assertEqual(launches, 2, "Expected two launch events")
        raw_sass = self._sass_files(compilations) if enable_sass else {}
        for (_, name), content in raw_sass.items():
            self._assert_mapped_sass(name, content)

        tritonparse.parse.utils.unified_parse(
            source=temp_dir_logs, out=temp_dir_parsed, overwrite=True
        )
        _, parsed = self._read_trace(temp_dir_parsed, ".ndjson.gz", "gzip")
        if enable_sass:
            self.assertEqual(
                self._sass_files(parsed),
                raw_sass,
                f"SASS changed during parsing (compression={compression})",
            )


if __name__ == "__main__":
    unittest.main()
