#  Copyright (c) Meta Platforms, Inc. and affiliates.

import atexit
import gzip
import hashlib
import inspect
import io
import linecache
import logging
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from datetime import date, datetime
from enum import Enum
from functools import partial, wraps
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union

import zstandard as zstd  # @manual=fbsource//third-party/pypi/zstandard:zstandard

# torch is a required runtime dependency, but is imported lazily inside the
# functions that use it. This module is loaded during `import triton` (via
# triton/fb/config_backend), and torch in turn imports triton at startup;
# a top-level `import torch` here would create a circular import. See D100891381
# for the original incident and D105172002 for the torch-side workaround.
from tritonparse._json_compat import dumps, loads
from tritonparse.compiler_identity import get_compiler_identity
from tritonparse.hook_compat import install_runtime_hook
from tritonparse.kernel_filter import (
    first_matching_kernel_pattern,
    parse_kernel_patterns,
)

from .shared_vars import (
    DEFAULT_TRACE_FILE_PREFIX,
    is_fbcode,
    set_runtime_sass_dump_override,
)


log = logging.getLogger(__name__)

# Process-lifetime capture state; clearing logging must not erase its provenance.
_virtual_target: dict[str, Any] | None = None

TEXT_FILE_EXTENSIONS = [
    ".source",
    ".ttir",
    ".ttgir",
    ".llir",
    ".ptx",
    ".amdgcn",
    ".json",
]
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB limit for file content extraction
# Size cap for a launch event's "function" handle. Triton documents this as an
# opaque backend value (CUDA/HIP report an int address or None), but some
# backends hand back the whole compiled binary instead — megabytes per launch
# event, which dwarfs everything else in the trace. Nothing downstream reads
# the handle, so anything above the cap is replaced by a size summary.
MAX_LAUNCH_FUNCTION_CHARS = 256

triton_trace_log = logging.getLogger("tritonparse_trace")
# The folder to store the triton trace log.
triton_trace_folder = os.environ.get("TRITON_TRACE", None)
# Enable debug logging for tritonparse itself
TRITONPARSE_DEBUG = os.getenv("TRITONPARSE_DEBUG", None) in ["1", "true", "True"]
# Kernel allowlist for filtering traced kernels. Use comma separated list of fnmatch patterns.
TRITONPARSE_KERNEL_ALLOWLIST = os.environ.get("TRITONPARSE_KERNEL_ALLOWLIST", None)
# Capture the module produced by ASTSource.make_ir before the first backend
# optimization stage. Triton stores this artifact with a ``.source`` suffix.
TRITONPARSE_DUMP_SOURCE_IR = os.getenv("TRITONPARSE_DUMP_SOURCE_IR", "1").lower() in (
    "1",
    "true",
    "yes",
)
# Parsed kernel allowlist patterns (set during init)
_KERNEL_ALLOWLIST_PATTERNS: Optional[List[str]] = None
# Enable launch trace. WARNNING: it will overwrite launch_metadata function for each triton kernel.
TRITON_TRACE_LAUNCH = os.getenv("TRITON_TRACE_LAUNCH", None) in ["1", "true", "True"]
# Enable launch tracing only during torch.profiler's RECORD phase.
# When set, torch.profiler.schedule is monkey patched to toggle launch tracing.
TRITON_TRACE_LAUNCH_WITHIN_PROFILING = os.getenv(
    "TRITON_TRACE_LAUNCH_WITHIN_PROFILING", None
) in ["1", "true", "True"]
# Enable more tensor information collection in trace logs.
TRITONPARSE_MORE_TENSOR_INFORMATION = os.getenv(
    "TRITONPARSE_MORE_TENSOR_INFORMATION", None
) in ["1", "true", "True"]
# Enable CuTeDSL (@cute.jit) compilation/launch tracing alongside Triton.
# Also settable per-call via init(enable_cutedsl_tracing=True).
TRITONPARSE_CUTEDSL_TRACING = os.getenv("TRITONPARSE_CUTEDSL_TRACING", None) in [
    "1",
    "true",
    "True",
]
# Enable full Python source file extraction instead of just the function definition
TRITON_FULL_PYTHON_SOURCE = os.getenv("TRITON_FULL_PYTHON_SOURCE", "0") in [
    "1",
    "true",
    "True",
]
# Runtime override for full-Python-source extraction, set by
# init(enable_full_python_source=...). None means "no override, honor
# TRITON_FULL_PYTHON_SOURCE".
#
# Note the asymmetry with the SASS switch below: TRITONPARSE_DUMP_SASS has to be
# turned into an override at module import time (set_runtime_sass_dump_override)
# because shared_vars.get_enabled_derived_artifacts() is also consulted by the
# reader/parse side, which can run without init() ever being called. This flag is
# only ever read from extract_python_source_info() during compilation, i.e.
# strictly after init() installed the compilation listener, so a plain runtime
# override is sufficient and no import-time hook is needed.
_RUNTIME_FULL_PYTHON_SOURCE_OVERRIDE: Optional[bool] = None
# Compression algorithm for raw trace files
# When enabled, each JSON record is compressed as a separate frame/member
# and concatenated in sequence within a .bin.ndjson file.
# Supported values: "none", "gzip", "clp", "zstd"
# - "gzip": Outputs .bin.ndjson (gzip member concatenation format)
# - "zstd": Outputs .bin.ndjson (zstd frame concatenation format)
# - "clp": Outputs .clp (Compressed Log Processor format)
# - "none": Outputs .ndjson (plain text)
# If TRITON_TRACE_COMPRESSION is explicitly set, respect that value;
# otherwise, default to "none" (no compression).
_compression_env = os.getenv("TRITON_TRACE_COMPRESSION")
TRITON_TRACE_COMPRESSION = _compression_env if _compression_env is not None else "none"
if TRITON_TRACE_COMPRESSION == "clp":
    from .clp import clp_open
# Maximum file size for full source extraction (default 10MB)
TRITON_MAX_SOURCE_SIZE = int(os.getenv("TRITON_MAX_SOURCE_SIZE", str(10 * 1024 * 1024)))
# Inductor compiled kernel's launch tracing needs this flag to be set.
# If TRITON_TRACE_LAUNCH is enabled, also enable TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK
TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK = (
    os.getenv("TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK", None) in ["1", "true", "True"]
    or TRITON_TRACE_LAUNCH
)
# Enable NVIDIA SASS dump. It requires the CUBIN file to be localable.
# WARNNING: it will slow down the compilation significantly.
set_runtime_sass_dump_override(
    True if os.getenv("TRITONPARSE_DUMP_SASS", None) in ["1", "true", "True"] else None
)

# The flag to mark if launch is traced. It is used to avoid initilizing the launch hook twice.
_trace_launch_enabled = False
_restore_jit_call_hook: Optional[Callable[[], None]] = None
# Restore callables for the runtime hooks installed by enable_launch_tracing()
# and the listeners installed by init(). Each undoes exactly one registration
# (see tritonparse.hook_compat.install_runtime_hook): on a Triton hook chain
# it removes our hook, on a legacy single-slot hook it restores the value the
# slot held before us, so hooks owned by other tools survive init/clear cycles.
_restore_launch_enter_hook: Optional[Callable[[], None]] = None
_restore_jit_post_compile_hook: Optional[Callable[[], None]] = None
_restore_compilation_listener: Optional[Callable[[], None]] = None
_restore_autotuning_listener: Optional[Callable[[], None]] = None
# Set once the first oversized launch "function" handle is summarized, so the
# message is emitted once per process instead of once per kernel launch.
_logged_oversized_launch_function = False
# Derived-artifact failures already reported, keyed by
# (adapter name, target stage name, exception type name). Derivation runs once
# per compilation, so an environment-level problem such as a missing external
# tool would otherwise warn once per kernel; this keeps it to once per process
# per artifact/error kind while still making the failure visible.
_logged_derived_artifact_failures: set[tuple[str, str, str]] = set()
# Per-hash run counter and per-launch blob save flag for skip/max runs gating
_kernel_run_counts_per_hash: dict[str, int] = {}
_save_blobs_for_current_launch = True
# Enable tensor blob storage
TRITONPARSE_SAVE_TENSOR_BLOBS = os.getenv("TRITONPARSE_SAVE_TENSOR_BLOBS", "0") in [
    "1",
    "true",
    "True",
]
# Tensor size limit in bytes (default 10GB)
TRITONPARSE_TENSOR_SIZE_LIMIT = int(
    os.getenv("TRITONPARSE_TENSOR_SIZE_LIMIT", str(10 * 1024 * 1024 * 1024))
)
# Tensor storage quota in bytes (default 100GB) - tracks compressed size for current run
TRITONPARSE_TENSOR_STORAGE_QUOTA = int(
    os.getenv("TRITONPARSE_TENSOR_STORAGE_QUOTA", str(100 * 1024 * 1024 * 1024))
)
# Compression threshold in bytes (default 1MB) - only compress blobs >= this size
TRITONPARSE_COMPRESSION_THRESHOLD = 1 * 1024 * 1024
# Compression level for gzip (0-9, higher = better compression but slower)
TRITONPARSE_COMPRESSION_LEVEL = 4
# Log statistics every N saved blobs
TRITONPARSE_STATS_LOG_FREQUENCY = 100
# Skip tensor blob saving for the first N kernel runs (0 = no skip)
TRITONPARSE_TENSOR_SAVE_SKIP_RUNS = int(
    os.getenv("TRITONPARSE_TENSOR_SAVE_SKIP_RUNS", "0")
)
# Save tensor blobs for at most N kernel runs after skipping (0 = unlimited)
TRITONPARSE_TENSOR_SAVE_MAX_RUNS = int(
    os.getenv("TRITONPARSE_TENSOR_SAVE_MAX_RUNS", "0")
)
# Whether upload raw logs to Manifold (ON only in fbcode MAST environment by default)
_trace_manifold_default = (
    "1" if is_fbcode() and os.getenv("MAST_HPC_JOB_NAME") is not None else "0"
)
TRITONPARSE_TRACE_MANIFOLD = os.getenv(
    "TRITONPARSE_TRACE_MANIFOLD", _trace_manifold_default
).lower() in (
    "1",
    "true",
    "yes",
)

TRITON_TRACE_HANDLER = None
# Global tensor blob manager instance
TENSOR_BLOB_MANAGER = None

# Cached on first call; gethostname() is constant for the process lifetime.
_CACHED_HOSTNAME: Optional[str] = None


def _get_sanitized_hostname() -> str:
    """Return short hostname, sanitized to filename-safe characters.

    Replaces any character not in [a-zA-Z0-9-] with '-' so the result is
    unambiguous when extracted by the parser via the host_(...)_ regex.
    Falls back to 'unknown' for the empty-hostname edge case.
    """
    global _CACHED_HOSTNAME
    if _CACHED_HOSTNAME is None:
        import socket

        raw = socket.gethostname()
        short = raw.split(".")[0]
        _CACHED_HOSTNAME = re.sub(r"[^a-zA-Z0-9-]", "-", short) or "unknown"
    return _CACHED_HOSTNAME


class TensorBlobManager:
    """
    Manager for storing tensor data as content-addressed blobs.

    Uses BLAKE2b hashing for content addressing and stores blobs in a two-level
    directory structure to avoid filesystem limitations with large numbers of files.
    """

    def __init__(
        self,
        root_dir: Optional[str] = None,
        storage_quota: Optional[int] = None,
    ):
        self.root_dir = None
        self.hash_to_path_cache = {}  # In-memory cache for hash -> path mapping
        self.compression_threshold = TRITONPARSE_COMPRESSION_THRESHOLD
        self.storage_quota = (
            storage_quota
            if storage_quota is not None
            else TRITONPARSE_TENSOR_STORAGE_QUOTA
        )

        # Resource statistics (tracks current run only)
        self.total_compressed_bytes = 0  # Total compressed size written in this run
        self.total_uncompressed_bytes = (
            0  # Total uncompressed size (for compression ratio)
        )
        self.blob_count = 0  # Total blob references (including dedup hits)
        self.blob_saved_count = 0  # Actual blobs saved (excluding dedup hits)
        self.storage_disabled = False  # Whether storage has been disabled due to quota
        self.storage_disabled_reason = None  # Reason for disabling storage

        if root_dir:
            self.set_root_dir(root_dir)

    def set_root_dir(self, root_dir: str):
        """Set the root directory for blob storage."""
        self.root_dir = Path(root_dir) / "saved_tensors"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        log.debug(f"TensorBlobManager: using root directory {self.root_dir}")

    def _compute_hash(self, data: bytes) -> str:
        """Compute BLAKE2b hash of the data."""
        return hashlib.blake2b(data).hexdigest()

    def _get_blob_path(self, hash_hex: str, extension: str = ".bin.gz") -> Path:
        """Get the file path for a given hash using two-level directory structure."""
        if not self.root_dir:
            raise ValueError("Root directory not set")

        # Two-level directory: first 2 chars / full_hash{extension}
        subdir = hash_hex[:2]
        filename = f"{hash_hex}{extension}"
        return (self.root_dir / subdir / filename).resolve()

    def _get_tensor_size_bytes(self, tensor) -> int:
        """Get tensor size in bytes before serialization."""
        if hasattr(tensor, "numel") and hasattr(tensor, "element_size"):
            return tensor.numel() * tensor.element_size()
        return 0

    def _log_statistics(self, final: bool = False):
        """Print statistics about tensor blob storage.

        Args:
            final: If True, this is the final statistics message (e.g., when storage is disabled)
        """
        prefix = "📊 Final" if final else "📊"
        compression_ratio = (
            self.total_uncompressed_bytes / max(1, self.total_compressed_bytes)
            if self.total_compressed_bytes > 0
            else 0.0
        )
        dedup_count = self.blob_count - self.blob_saved_count

        log.info(
            f"{prefix} Tensor blob stats: "
            f"{self.blob_saved_count} saved ({self.blob_count} total, {dedup_count} dedup), "
            f"{self.total_compressed_bytes / 1024**3:.2f}GB compressed "
            f"({self.total_uncompressed_bytes / 1024**3:.2f}GB uncompressed), "
            f"compression ratio: {compression_ratio:.2f}x"
        )

    def _disable_storage(self, reason: str):
        """Disable blob storage and log warning with statistics.

        Args:
            reason: The reason why storage is being disabled
        """
        if not self.storage_disabled:  # Only disable once
            self.storage_disabled = True
            self.storage_disabled_reason = reason
            log.warning(f"⚠️  TENSOR BLOB STORAGE DISABLED: {reason}")
            self._log_statistics(final=True)

    def save_tensor_blob(self, tensor) -> Dict[str, Any]:
        """
        Save tensor as a blob and return metadata.

        Args:
            tensor: PyTorch tensor to save

        Returns:
            Dictionary with blob metadata or error information:
            - Success: {'tensor_hash': str, 'blob_path': str, 'blob_size': int,
                       'blob_size_uncompressed': int, 'compression': str,
                       'compression_ratio': float, 'serialization_method': str}
            - Dedup hit: Same as success but from cache (not counted in quota)
            - Error: {'error': str, 'tensor_hash': None}
        """
        # Early exit: Check if storage is disabled
        if self.storage_disabled:
            return {"error": self.storage_disabled_reason, "tensor_hash": None}

        # Early exit: Check if root directory is set
        if not self.root_dir:
            return {"error": "Blob storage not initialized", "tensor_hash": None}

        try:
            # Check tensor size before serialization
            tensor_size = self._get_tensor_size_bytes(tensor)
            if tensor_size > TRITONPARSE_TENSOR_SIZE_LIMIT:
                log.warning(
                    f"Tensor size {tensor_size} bytes exceeds limit {TRITONPARSE_TENSOR_SIZE_LIMIT} bytes, skipping blob storage"
                )
                return {
                    "error": f"Tensor size {tensor_size} bytes exceeds limit {TRITONPARSE_TENSOR_SIZE_LIMIT} bytes",
                    "tensor_hash": None,
                }

            # Serialize tensor using torch.save
            import io

            import torch

            buffer = io.BytesIO()
            torch.save(tensor.cpu(), buffer)

            blob_data = buffer.getvalue()
            uncompressed_size = len(blob_data)

            # Compute hash on uncompressed data for content addressing
            hash_hex = self._compute_hash(blob_data)

            # Check for deduplication (before compression to save work)
            if hash_hex in self.hash_to_path_cache:
                blob_path = self.hash_to_path_cache[hash_hex]
                try:
                    # Try to access the file - handles race condition where file might be deleted
                    disk_size = blob_path.stat().st_size
                    compression = (
                        "gzip" if str(blob_path).endswith(".bin.gz") else "none"
                    )
                    compression_ratio = uncompressed_size / max(1, disk_size)

                    # Deduplication hit - increment count but don't add to quota
                    self.blob_count += 1

                    return {
                        "tensor_hash": hash_hex,
                        "blob_path": str(blob_path),
                        "blob_size": disk_size,
                        "blob_size_uncompressed": uncompressed_size,
                        "compression": compression,
                        "compression_ratio": compression_ratio,
                        "serialization_method": "torch_save",
                        "deduplicated": True,
                    }
                except (FileNotFoundError, OSError):
                    # File was deleted or inaccessible - remove from cache and continue to save
                    log.debug(
                        f"Cached blob file no longer exists: {blob_path}, will re-save"
                    )
                    self.hash_to_path_cache.pop(hash_hex, None)

            # Decide whether to compress based on size threshold
            if uncompressed_size >= self.compression_threshold:
                # Compress the data
                data_to_write = gzip.compress(
                    blob_data, compresslevel=TRITONPARSE_COMPRESSION_LEVEL
                )
                file_extension = ".bin.gz"
                compression = "gzip"
            else:
                # Don't compress small files (overhead not worth it)
                data_to_write = blob_data
                file_extension = ".bin"
                compression = "none"

            disk_size = len(data_to_write)

            # Check quota BEFORE writing
            if self.total_compressed_bytes + disk_size > self.storage_quota:
                self._disable_storage(
                    f"Storage quota would be exceeded: "
                    f"{(self.total_compressed_bytes + disk_size) / 1024**3:.2f}GB > "
                    f"{self.storage_quota / 1024**3:.2f}GB limit"
                )
                return {"error": self.storage_disabled_reason, "tensor_hash": None}

            # Create blob file path with appropriate extension
            blob_path = self._get_blob_path(hash_hex, extension=file_extension)
            blob_path.parent.mkdir(parents=True, exist_ok=True)

            # Atomic write using temporary file + rename
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=blob_path.parent,
                prefix=f".tmp_{hash_hex}_",
                delete=False,
            ) as tmp_file:
                tmp_file.write(data_to_write)
                tmp_path = Path(tmp_file.name)

            # Atomic rename
            tmp_path.rename(blob_path)

            # Update cache and statistics
            self.hash_to_path_cache[hash_hex] = blob_path
            self.total_compressed_bytes += disk_size
            self.total_uncompressed_bytes += uncompressed_size
            self.blob_count += 1
            self.blob_saved_count += 1

            # Log progress periodically
            if self.blob_saved_count % TRITONPARSE_STATS_LOG_FREQUENCY == 0:
                self._log_statistics()

            log.debug(
                f"Saved tensor blob: {hash_hex} -> {blob_path} ({disk_size} bytes, compression={compression})"
            )

            compression_ratio = uncompressed_size / max(1, disk_size)

            return {
                "tensor_hash": hash_hex,
                "blob_path": str(blob_path),
                "blob_size": disk_size,
                "blob_size_uncompressed": uncompressed_size,
                "compression": compression,
                "compression_ratio": compression_ratio,
                "serialization_method": "torch_save",
            }

        except OSError as e:
            # Disk full, permission errors, etc. - disable storage to avoid repeated failures
            error_msg = f"Failed to save tensor blob (I/O error): {str(e)}"
            log.error(error_msg)
            self._disable_storage(error_msg)
            return {"error": error_msg, "tensor_hash": None}
        except Exception as e:
            # Other unexpected errors - log but don't disable storage
            error_msg = f"Failed to save tensor blob: {str(e)}"
            log.error(error_msg)
            return {"error": error_msg, "tensor_hash": None}


class TritonLogRecord(logging.LogRecord):
    """
    Custom LogRecord class for structured logging of Triton operations.

    Extends the standard LogRecord with additional attributes for storing
    structured metadata and payload information.
    """

    def __init__(
        self,
        name,
        level,
        pathname,
        lineno,
        msg,
        args,
        exc_info,
        metadata=None,
        payload=None,
        **kwargs,
    ):
        super().__init__(name, level, pathname, lineno, msg, args, exc_info, **kwargs)
        self.metadata: Dict[str, Any] = metadata or {}
        self.payload: Optional[Union[str, Dict[str, Any], list]] = payload


def create_triton_log_record(
    name=None,
    level=logging.DEBUG,
    pathname=None,
    lineno=None,
    msg="",
    args=(),
    exc_info=None,
    metadata=None,
    payload=None,
    **kwargs,
):
    """
    Factory method to create TritonLogRecord instances with sensible defaults.

    Args:
        name (str, optional): Logger name. Defaults to triton_trace_log.name.
        level (int, optional): Log level. Defaults to DEBUG.
        pathname (str, optional): Path to the file where the log call was made. Defaults to current file.
        lineno (int, optional): Line number where the log call was made. Defaults to current line.
        msg (str, optional): Log message. Defaults to empty string.
        args (tuple, optional): Arguments to interpolate into the message. Defaults to empty tuple.
        exc_info (optional): Exception information. Defaults to None.
        metadata (Dict[str, Any], optional): Structured metadata for the log record. Defaults to empty dict.
        payload (optional): Payload data. Defaults to None.
        **kwargs: Additional keyword arguments for LogRecord

    Returns:
        TritonLogRecord: A custom log record with structured data
    """
    if pathname is None:
        pathname = __file__
    if lineno is None:
        lineno = inspect.currentframe().f_back.f_lineno
    if name is None:
        name = triton_trace_log.name

    record = TritonLogRecord(
        name,
        level,
        pathname,
        lineno,
        msg,
        args,
        exc_info,
        metadata=metadata,
        payload=payload,
        **kwargs,
    )
    return record


def convert(obj):
    """
    Recursively converts dataclasses, dictionaries, and lists to their serializable forms.

    Args:
        obj: The object to convert, which can be a dataclass instance, dictionary, list, or any other type

    Returns:
        A serializable version of the input object where dataclasses are converted to dictionaries
    """
    # 1. primitives that JSON already supports  -------------------------------
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj

    if isinstance(obj, float):
        # JSON spec forbids NaN/Infinity – keep precision but stay valid
        if math.isfinite(obj):
            return obj
        return str(obj)  # "NaN", "inf", "-inf"

    # 2. simple containers ----------------------------------------------------
    if isinstance(obj, (list, tuple)):
        # Handle namedtuple specially to preserve field names
        if hasattr(obj, "_asdict"):
            return convert(obj._asdict())
        return [convert(x) for x in obj]

    if isinstance(obj, (set, frozenset)):
        return [convert(x) for x in sorted(obj, key=str)]

    if isinstance(obj, Mapping):
        return {str(k): convert(v) for k, v in obj.items()}

    # 3. time, enum, path, bytes ---------------------------------------------
    if isinstance(obj, (datetime, date)):
        return obj.isoformat()

    if isinstance(obj, Enum):
        return convert(obj.value)

    if isinstance(obj, Path):
        return str(obj)

    if is_dataclass(obj):
        return convert(
            asdict(obj)
        )  # Convert dataclass to dict and then process that dict

    if _is_triton_kernels_layout(obj):
        layout_info = {"type": type(obj).__name__}
        if hasattr(obj, "initial_shape"):
            layout_info["initial_shape"] = convert(obj.initial_shape)
        if hasattr(obj, "name"):
            layout_info["name"] = convert(obj.name)
        return layout_info

    # Keep imports off the recursive path for JSON scalars and containers.
    import torch
    from triton.language.core import constexpr, dtype

    # 4. Common Triton constexpr objects
    if isinstance(obj, constexpr):
        return convert(obj.value)

    if isinstance(obj, dtype):
        return f"triton.language.core.dtype('{str(obj)}')"

    if isinstance(obj, torch.dtype):
        return str(obj)

    log.warning(f"Unknown type: {type(obj)}")
    return str(obj)  # Return primitive types as-is


def _is_triton_kernels_layout(obj):
    """
    Check if an object is an instance of a Layout class from a
    triton_kernels module by checking its MRO.
    """
    t = type(obj)
    for base_class in t.__mro__:
        module_name = getattr(base_class, "__module__", "")
        type_name = getattr(base_class, "__name__", "")
        if type_name == "Layout" and module_name.startswith("triton_kernels"):
            return True
    return False


def _is_from_triton_kernels_module(obj):
    """
    Check if an object is an instance of Tensor or Storage from a
    triton_kernels module.
    """
    t = type(obj)
    module_name = getattr(t, "__module__", "")
    type_name = getattr(t, "__name__", "")
    return type_name in ("Tensor", "Storage") and module_name.startswith(
        "triton_kernels"
    )


def _is_cute_tensor(obj):
    """
    Check if an object is a CuTeDSL runtime Tensor (``cutlass.cute``
    ``_Tensor``, e.g. from ``from_dlpack``).
    """
    t = type(obj)
    return getattr(t, "__name__", "") == "_Tensor" and getattr(
        t, "__module__", ""
    ).startswith("cutlass.")


def _is_tensor_descriptor(obj):
    """
    Check if an object is a TensorDescriptor from triton.tools.tensor_descriptor.
    Used for TMA (Tensor Memory Accelerator) operations.
    """
    t = type(obj)
    module_name = getattr(t, "__module__", "")
    type_name = getattr(t, "__name__", "")
    return type_name == "TensorDescriptor" and "triton" in module_name


def _log_torch_tensor_info(tensor_value):
    """
    Extracts metadata from a torch.Tensor object.

    Args:
        tensor_value (torch.Tensor): The tensor to extract information from.

    Returns:
        dict: A dictionary containing tensor metadata.
    """
    arg_info = {}
    arg_info["type"] = "tensor"
    arg_info["shape"] = list(tensor_value.shape)
    arg_info["dtype"] = str(tensor_value.dtype)
    arg_info["device"] = str(tensor_value.device)
    arg_info["stride"] = list(tensor_value.stride())
    arg_info["numel"] = tensor_value.numel()
    arg_info["is_contiguous"] = tensor_value.is_contiguous()
    arg_info["element_size"] = tensor_value.element_size()
    arg_info["storage_offset"] = tensor_value.storage_offset()
    # Memory usage in bytes
    arg_info["memory_usage"] = tensor_value.numel() * tensor_value.element_size()
    # Add data_ptr for memory tracking (optional)
    if hasattr(tensor_value, "data_ptr"):
        arg_info["data_ptr"] = hex(tensor_value.data_ptr())
    if TRITONPARSE_MORE_TENSOR_INFORMATION:
        try:
            # Convert to float for reliable statistics computation across all dtypes
            # This creates a new tensor without modifying the original
            float_tensor = tensor_value.float()
            arg_info["min"] = float_tensor.min().item()
            arg_info["max"] = float_tensor.max().item()
            arg_info["mean"] = float_tensor.mean().item()
            arg_info["std"] = float_tensor.std().item()
        except (RuntimeError, ValueError, TypeError) as e:
            log.error(f"Unable to compute tensor statistics: {e}")
            arg_info["tensor_capture_error"] = str(e)

    # Add tensor blob storage if enabled
    if (
        TRITONPARSE_SAVE_TENSOR_BLOBS
        and TENSOR_BLOB_MANAGER is not None
        and _save_blobs_for_current_launch
    ):
        blob_info = TENSOR_BLOB_MANAGER.save_tensor_blob(tensor_value)
        arg_info.update(blob_info)
    return arg_info


def maybe_enable_debug_logging():
    """
    This logging is for logging module itself, not for logging the triton compilation.
    """
    if TRITONPARSE_DEBUG:
        # Always set debug level if TRITONPARSE_DEBUG is set
        log.setLevel(logging.DEBUG)

        # Prevent propagation to root logger to avoid duplicate messages
        log.propagate = False

        # Check if we already have a debug handler
        has_debug_handler = any(
            isinstance(handler, logging.StreamHandler)
            and handler.level <= logging.DEBUG
            for handler in log.handlers
        )

        if not has_debug_handler:
            log_handler = logging.StreamHandler()
            log_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter("%(asctime)s[%(levelname)s] %(message)s")
            formatter.default_time_format = "%Y%m%d %H:%M:%S"
            formatter.default_msec_format = None
            log_handler.setFormatter(formatter)
            log.addHandler(log_handler)


def get_stack_trace(skip=1):
    """
    Get call stack trace for the current execution context.

    Extracts stack trace information using torch's CapturedTraceback utility,
    providing detailed information about each frame in the call stack.

    Args:
        skip (int): Number of frames to skip from the start of the stack

    Returns:
        List[Dict]: List of frame information dictionaries containing line numbers,
                   function names, filenames, and code snippets
    """
    import torch
    from torch.utils._traceback import CapturedTraceback

    captured = CapturedTraceback.extract(skip=skip)
    # Use the same symbolized frames as summary(), without allocating a
    # traceback.FrameSummary and then unpacking it for every frame.
    profiler = getattr(torch._C, "_profiler", None)
    symbolize = getattr(profiler, "symbolize_tracebacks", None)
    tb = getattr(captured, "tb", None)
    offset = getattr(captured, "skip", None)
    if callable(symbolize) and tb is not None and isinstance(offset, int):
        try:
            (raw,) = symbolize([tb])
            if raw:
                return [
                    {
                        "line": item["line"],
                        "name": item["name"],
                        "filename": item["filename"],
                        "loc": linecache.getline(
                            item["filename"], item["line"]
                        ).strip(),
                    }
                    for item in reversed(raw[offset:])
                ]
        except (
            AttributeError,
            IndexError,
            KeyError,
            TypeError,
            ValueError,
            RuntimeError,
        ):
            # Private profiler signatures and frame schemas can differ by build.
            # Let PyTorch's own adapter handle this traceback below.
            pass

    frames = []
    for frame in captured.summary():
        frames.append(
            {
                "line": frame.lineno,
                "name": frame.name,
                "filename": frame.filename,
                "loc": frame.line,
            }
        )
    return frames


def parse_kernel_allowlist() -> Optional[List[str]]:
    """
    Parse the kernel allowlist from environment variable.

    Returns:
        List[str] or None: List of kernel name patterns to trace, or None if all kernels should be traced
    """
    patterns = parse_kernel_patterns(TRITONPARSE_KERNEL_ALLOWLIST)
    if patterns is None:
        return None

    parsed_patterns = list(patterns)
    log.debug(f"Kernel allowlist patterns: {parsed_patterns}")
    return parsed_patterns


def extract_kernel_name(src) -> Optional[str]:
    """
    Extract kernel name from the source object.

    Args:
        src (Union[ASTSource, IRSource]): Source object containing kernel information

    Returns:
        str or None: Kernel name if extractable, None otherwise
    """
    from triton.compiler import IRSource

    try:
        if isinstance(src, IRSource):
            return src.getattr("name", None)
        else:
            # For ASTSource, get the function name
            if (
                hasattr(src, "fn")
                and hasattr(src.fn, "fn")
                and hasattr(src.fn.fn, "__name__")
            ):
                return src.fn.fn.__name__
            return None
    except Exception as e:
        log.warn(f"Error extracting kernel name: {e}")
        return None


def should_trace_kernel(
    kernel_name: Optional[str], allowlist_patterns: Optional[List[str]]
) -> bool:
    """
    Check if a kernel should be traced based on the allowlist.

    Args:
        kernel_name (str or None): Name of the kernel
        allowlist_patterns (List[str] or None): List of patterns to match against

    Returns:
        bool: True if the kernel should be traced, False otherwise
    """
    # If no allowlist is set, trace all kernels
    if allowlist_patterns is None:
        return True

    # If we can't extract kernel name, don't trace (conservative approach)
    if kernel_name is None:
        log.debug("Cannot extract kernel name, skipping trace")
        return False

    matching_pattern = first_matching_kernel_pattern(kernel_name, allowlist_patterns)
    if matching_pattern is not None:
        log.debug(
            f"Kernel '{kernel_name}' matches pattern '{matching_pattern}', will trace"
        )
        return True

    log.debug(
        f"Kernel '{kernel_name}' does not match any allowlist pattern, skipping trace"
    )
    return False


def set_runtime_full_python_source_override(enabled: Optional[bool]) -> None:
    """Set a runtime override for full-Python-source extraction.

    Args:
        enabled (Optional[bool]): True forces full-file capture, False forces
            function-only capture, None clears the override so that the
            TRITON_FULL_PYTHON_SOURCE environment variable decides.
    """
    global _RUNTIME_FULL_PYTHON_SOURCE_OVERRIDE
    _RUNTIME_FULL_PYTHON_SOURCE_OVERRIDE = enabled


def is_full_python_source_enabled() -> bool:
    """Return whether full Python source extraction is enabled.

    Precedence: the runtime override set by ``init(enable_full_python_source=...)``
    wins over the ``TRITON_FULL_PYTHON_SOURCE`` environment variable. When no
    override is set (the default), the environment variable alone decides, so
    existing callers keep today's behavior.
    """
    if _RUNTIME_FULL_PYTHON_SOURCE_OVERRIDE is not None:
        return _RUNTIME_FULL_PYTHON_SOURCE_OVERRIDE

    return TRITON_FULL_PYTHON_SOURCE


def extract_python_source_info(trace_data: Dict[str, Any], source):
    """
    Extract Python source code information from the source object and add it to trace_data.

    This function uses Python's inspect module to extract source code information
    from the provided source object (typically an ASTSource or IRSource instance).
    It adds file path, line numbers, and the actual source code to the trace_data.

    By default, only the function definition is extracted. Pass
    init(enable_full_python_source=True) or set TRITON_FULL_PYTHON_SOURCE=1 to
    extract the entire Python source file. Function-only mode is lossy for nested
    kernels: when the traced @triton.jit entry point is a thin wrapper that just
    calls the real kernel, the captured source contains none of the real kernel
    body, which breaks source mapping in `tritonparse diff` and in the viewer.
    @TODO: we should enable it by default in next diff and track the compilation time regression

    Environment Variables:
        TRITON_FULL_PYTHON_SOURCE: If set to "1", extract the full Python file
                                   instead of just the function definition. The
                                   init(enable_full_python_source=...) keyword
                                   takes precedence over this variable.
        TRITON_MAX_SOURCE_SIZE: Maximum file size in bytes for full source extraction
                               (default: 10MB). Files larger than this will fall back
                               to function-only mode.

    Args:
        trace_data (Dict[str, Any]): Dictionary to store extracted information
        source (Union[ASTSource, IRSource]): Source object containing kernel function information
    """
    # @TODO: add support for IRSource
    from triton.compiler import IRSource
    from triton.runtime.jit import JITFunction

    if isinstance(source, IRSource):
        return

    # Get the function reference
    if isinstance(fn := source.fn, JITFunction):
        fn_ref = fn.fn
    else:
        fn_ref = source.fn

    python_source_file = inspect.getfile(fn_ref)

    # Get function range information
    if (
        isinstance(fn := source.fn, JITFunction)
        and hasattr(fn, "starting_line_number")
        and hasattr(fn, "raw_src")
    ):
        function_start_line = fn.starting_line_number
        source_lines = fn.raw_src
    else:
        source_lines, function_start_line = inspect.getsourcelines(fn_ref)

    function_end_line = function_start_line + len(source_lines) - 1

    if is_full_python_source_enabled():
        # Full file mode: read the entire Python file
        try:
            # Check file size before reading
            file_size = os.path.getsize(python_source_file)
        except OSError as e:
            log.warning(
                f"Failed to check file size for {python_source_file}: {e}. "
                f"Falling back to function-only mode."
            )
            use_full_source = False
        else:
            if file_size > TRITON_MAX_SOURCE_SIZE:
                log.warning(
                    f"Source file {python_source_file} is too large ({file_size} bytes, "
                    f"limit: {TRITON_MAX_SOURCE_SIZE} bytes). Falling back to function-only mode."
                )
                use_full_source = False
            else:
                use_full_source = True

        if use_full_source:
            try:
                with open(python_source_file, "r", encoding="utf-8") as f:
                    file_content = f.read()

                # Calculate total lines
                total_lines = len(file_content.split("\n"))

                trace_data["python_source"] = {
                    "file_path": python_source_file,
                    "start_line": 1,
                    "end_line": total_lines,
                    "code": file_content,
                    # Add function range for frontend highlighting and scrolling
                    "function_start_line": function_start_line,
                    "function_end_line": function_end_line,
                }
                return
            except (OSError, UnicodeDecodeError) as e:
                log.warning(
                    f"Failed to read full source file {python_source_file}: {e}. "
                    f"Falling back to function-only mode."
                )

    # Default behavior: only extract function definition
    trace_data["python_source"] = {
        "file_path": python_source_file,
        "start_line": function_start_line,
        "end_line": function_end_line,
        "code": "".join(source_lines),
    }


def extract_file_content(
    trace_data: Dict[str, Any],
    metadata_group: Dict[str, str],
    backend_name: str,
):
    """
    Extract file content from metadata_group and add it to trace_data.

    Two-level dispatch:
    1. Priority: Adapter-driven — uses the adapter's IR stage descriptors
       and derived artifact registry. No backend-specific knowledge hardcoded.
    2. Fallback: Legacy hardcoded logic when adapter resolution fails.

    Args:
        trace_data (Dict): Dictionary to store extracted information
        metadata_group (Dict): Dictionary mapping filenames to file paths
        backend_name: Backend name from trace metadata (e.g., "cuda").
    """
    try:
        return _extract_file_content_adapter_driven(
            trace_data, metadata_group, backend_name
        )
    except ValueError as e:
        log.warning(
            f"Adapter-driven file extraction failed: {e}. Falling back to legacy."
        )

    _extract_file_content_legacy(trace_data, metadata_group)


def _record_derived_artifact_failure(
    trace_data: Dict[str, Any],
    derived_filename: str,
    adapter_name: str,
    target_stage_name: str,
    tool_name: str,
    exc: Exception,
):
    """Record a failed optional derived artifact instead of aborting the trace.

    A placeholder is stored under the artifact's filename in ``file_content`` so
    the failure is visible in the trace itself, and a warning is logged once per
    (adapter, artifact, exception type) per process so that a systemic problem
    such as a missing external tool does not produce one line per kernel.

    Args:
        trace_data (Dict[str, Any]): Trace event being populated.
        derived_filename (str): Filename the artifact would have been stored under.
        adapter_name (str): Backend adapter that owns the artifact, or "legacy".
        target_stage_name (str): Name of the derived stage (e.g. "sass").
        tool_name (str): External tool that produces it (e.g. "nvdisasm").
        exc (Exception): The exception raised by the derivation function. Both
            callers catch `Exception`, not `BaseException`, so KeyboardInterrupt
            and SystemExit still propagate.
    """
    if isinstance(exc, subprocess.CalledProcessError):
        message = f"<{tool_name} failed: {str(exc)}>"
    elif isinstance(exc, (OSError, UnicodeDecodeError)):
        message = f"<error dumping derived artifact: {str(exc)}>"
    else:
        message = f"<error dumping derived artifact with {tool_name}: {str(exc)}>"
    trace_data["file_content"][derived_filename] = message

    dedup_key = (adapter_name, target_stage_name, type(exc).__name__)
    if dedup_key in _logged_derived_artifact_failures:
        return
    _logged_derived_artifact_failures.add(dedup_key)
    log.warning(
        "Derived artifact '%s' could not be produced by %s (adapter: %s): %s: %s. "
        "This artifact is optional; the rest of the trace was written normally. "
        "Further failures of this kind are not logged.",
        target_stage_name,
        tool_name,
        adapter_name,
        type(exc).__name__,
        exc,
    )


def _extract_file_content_adapter_driven(
    trace_data: Dict[str, Any],
    metadata_group: Dict[str, str],
    backend_name: str,
):
    """Adapter-driven file content extraction.

    Uses IR stage descriptors for text-file detection and the derived
    artifact registry for external tool derivation.
    """
    from tritonparse.backend import get_backend_registry
    from tritonparse.shared_vars import get_enabled_derived_artifacts

    adapter = get_backend_registry().resolve_from_backend_name(backend_name)
    adapter_name = adapter.adapter_name

    # Text-file detection via adapter stages
    text_extensions = {
        stage.extension for stage in adapter.list_ir_stages() if stage.is_text
    }

    for ir_filename, file_path in metadata_group.items():
        trace_data["file_path"][ir_filename] = file_path

        if ir_filename.endswith(".source") and not TRITONPARSE_DUMP_SOURCE_IR:
            continue

        if any(ir_filename.endswith(ext) for ext in text_extensions):
            try:
                file_size = os.path.getsize(file_path)
                if file_size > MAX_FILE_SIZE:
                    message = f"<file too large: {file_size} bytes>"
                    trace_data["file_content"][ir_filename] = message
                    continue

                with open(file_path, "r") as f:
                    trace_data["file_content"][ir_filename] = f.read()
            except (UnicodeDecodeError, OSError) as e:
                message = f"<error reading file: {str(e)}>"
                trace_data["file_content"][ir_filename] = message
                log.debug(f"Error reading file {file_path}: {e}")

    # Derived artifacts
    enabled = get_enabled_derived_artifacts()
    for info in adapter.list_applicable_derived_artifacts(enabled):
        source_stage = adapter.get_stage_by_name(info.source_stage_name)
        if not source_stage:
            log.warning(
                "Skipping derived artifact '%s': source stage is missing from adapter '%s'.",
                info.target_stage_name,
                adapter_name,
            )
            continue
        matching_key = next(
            (k for k in metadata_group if k.endswith(source_stage.extension)),
            None,
        )
        if not matching_key:
            continue
        source_path = metadata_group[matching_key]
        filename_no_ext = os.path.splitext(os.path.basename(source_path))[0]
        target_stage = adapter.get_stage_by_name(info.target_stage_name)
        if not target_stage:
            log.warning(
                "Skipping derived artifact '%s': target stage is missing from adapter '%s'.",
                info.target_stage_name,
                adapter_name,
            )
            continue
        derived_filename = f"{filename_no_ext}{target_stage.extension}"
        # Derived artifacts are optional by construction: they are produced by
        # running an external tool over an artifact that has already been
        # captured. If that tool is missing or fails, everything else in this
        # trace event is still valid, so contain *any* exception from
        # derive_func here. Letting one escape would propagate out of
        # maybe_trace_triton and abort the whole trace write, losing every other
        # stage as well -- e.g. nvdisasm not being on the path raised an
        # uncaught RuntimeError and produced no raw_logs at all.
        # This is deliberately narrow in scope: only the optional derive_func
        # call is wrapped, so failures in required extraction stages still
        # surface normally.
        try:
            content = info.derive_func(source_path)
            if content is not None:
                trace_data["file_content"][derived_filename] = content
        except Exception as e:
            _record_derived_artifact_failure(
                trace_data,
                derived_filename,
                adapter_name,
                info.target_stage_name,
                info.tool_name,
                e,
            )


def _extract_file_content_legacy(
    trace_data: Dict[str, Any],
    metadata_group: Dict[str, str],
):
    """Legacy fallback: hardcoded text-file and cubin-to-sass derivation."""
    from tritonparse.shared_vars import get_enabled_derived_artifacts

    for ir_filename, file_path in metadata_group.items():
        trace_data["file_path"][ir_filename] = file_path

        if ir_filename.endswith(".source") and not TRITONPARSE_DUMP_SOURCE_IR:
            continue

        if any(ir_filename.endswith(ext) for ext in TEXT_FILE_EXTENSIONS):
            try:
                # Check file size before reading to avoid memory issues
                file_size = os.path.getsize(file_path)
                if file_size > MAX_FILE_SIZE:
                    message = f"<file too large: {file_size} bytes>"
                    trace_data["file_content"][ir_filename] = message
                    continue

                with open(file_path, "r") as f:
                    trace_data["file_content"][ir_filename] = f.read()
            except (UnicodeDecodeError, OSError) as e:
                # add more specific error type
                message = f"<error reading file: {str(e)}>"
                trace_data["file_content"][ir_filename] = message
                log.debug(f"Error reading file {file_path}: {e}")

    enabled = get_enabled_derived_artifacts()
    cubin_keys = [key for key in metadata_group.keys() if key.endswith(".cubin")]
    cubin_path = metadata_group[cubin_keys[0]] if cubin_keys else None

    if cubin_path and (enabled is None or "sass" in enabled):
        filename_no_ext = os.path.splitext(os.path.basename(cubin_path))[0]
        sass_filename = f"{filename_no_ext}.sass"
        try:
            import tritonparse.tools.disasm

            sass_content = tritonparse.tools.disasm.extract(cubin_path)
            trace_data["file_content"][sass_filename] = sass_content
        except Exception as e:
            # Containment here is not new: this path always ended in a catch-all,
            # so the abort described above was only ever reachable through the
            # adapter-driven path. Routing it through the shared helper is what
            # unifies the placeholder text between the two paths and adds the
            # deduplicated warning.
            _record_derived_artifact_failure(
                trace_data, sass_filename, "legacy", "sass", "nvdisasm", e
            )


def _encode_used_global(val: Any, constexpr_cls: type) -> Optional[Dict[str, Any]]:
    """Encode a captured global value into a JSON-safe scalar record."""
    is_constexpr = isinstance(val, constexpr_cls)
    while isinstance(val, constexpr_cls):
        val = val.value

    if val is None:
        return {"value": None, "is_constexpr": is_constexpr}
    if isinstance(val, bool):
        return {"value": bool(val), "is_constexpr": is_constexpr}
    if isinstance(val, int):
        return {"value": int(val), "is_constexpr": is_constexpr}
    if isinstance(val, float):
        fval = float(val)
        if not math.isfinite(fval):
            return {
                "value": "inf" if fval > 0 else "-inf" if fval < 0 else "nan",
                "type": "float",
                "is_constexpr": is_constexpr,
            }
        return {"value": fval, "is_constexpr": is_constexpr}
    if isinstance(val, str):
        return {"value": str(val), "is_constexpr": is_constexpr}
    return None


def _extract_used_globals(src_fn: Any) -> Dict[str, Any]:
    """Capture module-level scalar globals from ``JITFunction.used_global_vals``.

    Returns an empty dict when ``used_global_vals`` is absent, ``None`` (e.g.
    cleared by Inductor's ``prepare_for_pickle``), empty, or disabled via
    JustKnob. When helper functions from different modules reference the same
    global name with conflicting values, logs a warning and prefers the entry
    kernel's own ``__globals__`` dict.
    """
    used_global_vals = getattr(src_fn, "used_global_vals", None)
    if not isinstance(used_global_vals, Mapping) or not used_global_vals:
        return {}

    import torch

    if (
        hasattr(torch, "_utils_internal")
        and hasattr(torch._utils_internal, "justknobs_check")
        and not torch._utils_internal.justknobs_check(
            "pytorch/tritonparse/used_globals:enable_used_globals_capture"
        )
    ):
        return {}

    from triton.language.core import constexpr

    fn_globals = getattr(src_fn, "__globals__", None)
    used_globals: Dict[str, Dict[str, Any]] = {}
    from_kernel_globals: set[str] = set()
    for key, entry in used_global_vals.items():
        if not (
            isinstance(key, tuple)
            and len(key) == 2
            and isinstance(entry, tuple)
            and len(entry) == 2
        ):
            continue
        name, _ = key
        val, var_dict = entry
        if not isinstance(name, str):
            continue
        encoded = _encode_used_global(val, constexpr)
        if encoded is None:
            continue
        is_kernel_global = fn_globals is not None and var_dict is fn_globals
        if name in used_globals:
            prev = used_globals[name]
            same_value = (
                type(prev["value"]) is type(encoded["value"])
                and prev["value"] == encoded["value"]
                and prev.get("type") == encoded.get("type")
            )
            if not same_value:
                keep_new = is_kernel_global
                log.warning(
                    "Kernel %s references global '%s' with conflicting values across "
                    "modules (%r vs %r); keeping %r",
                    getattr(src_fn, "__name__", "<unknown>"),
                    name,
                    prev["value"],
                    encoded["value"],
                    encoded["value"] if keep_new else prev["value"],
                )
                if keep_new:
                    used_globals[name] = encoded
                    from_kernel_globals.add(name)
            elif is_kernel_global and name not in from_kernel_globals:
                used_globals[name] = encoded
                from_kernel_globals.add(name)
            continue
        used_globals[name] = encoded
        if is_kernel_global:
            from_kernel_globals.add(name)
    return used_globals


def extract_metadata_from_src(trace_data, src):
    from triton._C.libtriton import get_cache_invalidating_env_vars

    env_vars = get_cache_invalidating_env_vars()

    trace_data["metadata"].update(
        {
            "env": env_vars,
            "src_attrs": src.attrs if hasattr(src, "attrs") else {},
            "src_cache_key": src.fn.cache_key if hasattr(src, "fn") else "",
            "src_constants": src.constants if hasattr(src, "constants") else {},
        }
    )

    used_globals = _extract_used_globals(getattr(src, "fn", None))
    if used_globals:
        trace_data["metadata"]["used_globals"] = used_globals


def _extract_compilation_input_metadata(
    trace_data: Dict[str, Any], src: Any, metadata_group: Dict[str, str]
) -> None:
    """Describe the compiler input artifact without relying on its suffix.

    Triton calls the AST-lowered module ``<kernel>.source`` even though it is
    IR rather than Python source.  The logical stage name records the actual
    IR kind, while ``file`` continues to point at Triton's cache filename.
    Compilations that start from an IRSource have no ``.source`` artifact and
    are identified separately as ``input_ir``.
    """
    language = getattr(src, "language", None)
    language_name = getattr(language, "name", str(language or "triton")).lower()
    ir_kind = str(getattr(src, "ext", "ttir")).lower().lstrip(".")

    source_file = next(
        (name for name in metadata_group if name.endswith(".source")), None
    )
    if source_file is not None:
        if not TRITONPARSE_DUMP_SOURCE_IR:
            return
        trace_data["pre_opt_ir"] = {
            "file": source_file,
            "stage": f"{ir_kind}_pre_opt",
            "ir_kind": ir_kind,
            "producer": f"{type(src).__name__}.make_ir",
            "language": language_name,
            "before_stage": ir_kind,
            "optimized": False,
        }
        return

    if not hasattr(src, "path"):
        return
    extension = f".{ir_kind}"
    input_file = next(
        (name for name in metadata_group if name.endswith(extension)), None
    )
    if input_file is not None:
        trace_data["input_ir"] = {
            "file": input_file,
            "stage": ir_kind,
            "ir_kind": ir_kind,
            "producer": f"{type(src).__name__}.make_ir",
            "language": language_name,
        }


class _LaunchMetadata(dict):
    """Launch metadata already normalized by convert."""


class TritonJsonFormatter(logging.Formatter):
    """
    Format log records as JSON for Triton compilation tracing.

    This formatter converts log records with metadata and payload into NDJSON format,
    suitable for structured logging and later analysis. It handles special attributes
    added by the tritonparse, such as metadata dictionaries and payload data.
    """

    def format(self, record: logging.LogRecord):
        log_entry = record.metadata
        payload = record.payload

        # time.strftime (used by formatTime) does not support %f, so append
        # microseconds manually.
        base = self.formatTime(record, "%Y-%m-%dT%H:%M:%S")
        micros = int(record.created * 1_000_000) % 1_000_000
        log_entry["timestamp"] = f"{base}.{micros:06d}Z"
        if payload is not None:
            log_entry["payload"] = loads(payload)
        clean_log_entry = (
            log_entry
            if getattr(record, "_json_ready", False) and payload is None
            else convert(log_entry)
        )
        # NDJSON format requires a newline at the end of each line
        json_str = dumps(clean_log_entry)
        return json_str + "\n"


class TritonTraceHandler(logging.StreamHandler):
    """
    A handler for Triton compilation tracing that outputs NDJSON files.

    This handler creates and manages log files for Triton kernel compilation traces.
    It supports creating new files for different compilation events and handles
    proper cleanup of file resources. When running in a distributed environment,
    it automatically adds rank information to filenames.

    The handler automatically detects when torch.distributed becomes initialized
    and switches to a rank-specific log file to avoid multiple ranks writing to
    the same file.
    """

    # Sentinel value to distinguish "uninitialized" from "no rank available (None)"
    _UNINITIALIZED = object()

    def __init__(
        self, root_dir: Optional[str] = None, prefix=DEFAULT_TRACE_FILE_PREFIX
    ):
        logging.Handler.__init__(self)
        self.root_dir = root_dir
        self.prefix = prefix
        self.stream = None
        self.first_record = True
        # Track the rank used when creating the current log file
        # _UNINITIALIZED means we haven't created a file yet
        self._last_rank = self._UNINITIALIZED
        self._zstd_compressor = None
        # If the program is unexpected terminated, atexit can ensure  file resources are properly closed and released.
        # it is because we use `self.stream` to keep the opened file stream, if the program is interrupted by some errors, the stream may not be closed.
        atexit.register(self._cleanup)

    def _get_current_rank(self) -> Optional[int]:
        """
        Get the current distributed rank if available.

        Returns:
            The rank number if torch.distributed is initialized, None otherwise.
        """
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank()
        return None

    def get_root_dir(self):
        # For meta internal runs, we use the /logs directory by default
        # reference implementation
        # https://github.com/pytorch/pytorch/blob/5fe58ab5bd9e14cce3107150a9956a2ed40d2f79/torch/_logging/_internal.py#L1071
        if self.root_dir:
            return self.root_dir
        TRACE_LOG_DIR = "/logs"
        should_set_root_dir = True
        import torch
        import torch.version as torch_version

        if (
            hasattr(torch_version, "git_version")
            and os.getenv("MAST_HPC_JOB_NAME") is None
        ):
            log.info("TritonTraceHandler: disabled because not fbcode or conda on mast")
            should_set_root_dir = False
        elif (
            hasattr(torch, "_utils_internal")
            and hasattr(torch._utils_internal, "justknobs_check")
            and not torch._utils_internal.justknobs_check("pytorch/trace:enable")
        ):
            log.info(
                "TritonTraceHandler: disabled because justknobs_check('pytorch/trace:enable') returned False"
            )
            should_set_root_dir = False
        if should_set_root_dir:
            if not os.path.exists(TRACE_LOG_DIR):
                log.info(
                    "TritonTraceHandler: disabled because %s does not exist",
                    TRACE_LOG_DIR,
                )
            elif not os.access(TRACE_LOG_DIR, os.W_OK):
                log.info(
                    "TritonTraceHandler: disabled because %s is not writable",
                    TRACE_LOG_DIR,
                )
            else:
                self.root_dir = TRACE_LOG_DIR
        return self.root_dir

    def emit(self, record):
        # reference implementation
        # https://github.com/pytorch/pytorch/blob/5fe58ab5bd9e14cce3107150a9956a2ed40d2f79/torch/_logging/_internal.py#L1071
        try:
            # Check if rank status has changed since we created the current log file
            # This handles the case where torch.distributed is initialized after
            # some kernel compilations have already been logged
            current_rank = self._get_current_rank()
            if (
                self.stream is not None
                and self._last_rank is not self._UNINITIALIZED
                and current_rank != self._last_rank
            ):
                log.debug(
                    "TritonTraceHandler: rank changed from %s to %s, switching log file",
                    self._last_rank,
                    current_rank,
                )
                self._ensure_stream_closed()
                self.stream = None

            if self.stream is None:
                root_dir = self.get_root_dir()
                if root_dir is not None:
                    os.makedirs(root_dir, exist_ok=True)
                    # Always emit a rank token so the downloader can
                    # express "rank N or no-rank" as a single regex
                    # `_rank_(N|none)_`. Without an explicit "none" sentinel,
                    # no-rank files lack a discoverable token in their
                    # filename and require either a fragile regex or an
                    # over-broad prefix-match download.
                    rank_token = current_rank if current_rank is not None else "none"
                    ranksuffix = f"rank_{rank_token}_"
                    # PID suffix gives every process its own file, eliminating
                    # cross-process write corruption (NFS / FUSE do not
                    # guarantee O_APPEND atomicity across processes).
                    pidsuffix = f"pid_{os.getpid()}_"
                    # Host suffix isolates files across hosts in multi-host
                    # distributed jobs where PIDs are not globally unique. Without
                    # it, two hosts that happen to share a PID would have their
                    # pre-init no-rank files attributed to the same rank during
                    # parsing.
                    hostsuffix = f"host_{_get_sanitized_hostname()}_"
                    filename = f"{self.prefix}{ranksuffix}{pidsuffix}{hostsuffix}"
                    self._ensure_stream_closed()
                    # Choose file extension and mode based on compression setting
                    if TRITON_TRACE_COMPRESSION == "gzip":
                        file_extension = ".bin.ndjson"
                        file_mode = "ab+"  # Binary mode for gzip member concatenation
                    elif TRITON_TRACE_COMPRESSION == "zstd":
                        file_extension = ".bin.ndjson"
                        file_mode = "ab+"  # Binary mode for zstd frame concatenation
                    elif TRITON_TRACE_COMPRESSION == "clp":
                        file_extension = ".clp"
                        file_mode = "w"  # CLP write mode
                    else:
                        file_extension = ".ndjson"
                        file_mode = "a+"
                    self.log_file_name = os.path.abspath(
                        os.path.join(root_dir, f"{filename}{file_extension}")
                    )
                    if TRITON_TRACE_COMPRESSION == "clp":
                        self.stream = clp_open(self.log_file_name, file_mode)
                    else:
                        self.stream = open(
                            self.log_file_name,
                            mode=file_mode,
                        )
                    # Update _last_rank after successfully creating the file
                    self._last_rank = current_rank
                    log.debug("TritonTraceHandler: logging to %s", self.log_file_name)
                else:
                    triton_trace_log.removeHandler(self)
                    return

            if self.stream:
                formatted = self.format(record)
                if TRITON_TRACE_COMPRESSION == "gzip":
                    # Create a separate gzip member for each record
                    # This allows standard gzip readers to handle member concatenation automatically
                    buffer = io.BytesIO()
                    with gzip.GzipFile(fileobj=buffer, mode="wb") as gz:
                        gz.write(formatted.encode("utf-8"))
                    # Write the complete gzip member to the file
                    compressed_data = buffer.getvalue()
                    self.stream.write(compressed_data)
                elif TRITON_TRACE_COMPRESSION == "zstd":
                    # Create a separate zstd frame for each record
                    # open_compressed_file reads the frames one by one and
                    # warns if the last one is incomplete
                    if self._zstd_compressor is None:
                        self._zstd_compressor = zstd.ZstdCompressor()
                    compressed_data = self._zstd_compressor.compress(
                        formatted.encode("utf-8")
                    )
                    self.stream.write(compressed_data)
                elif TRITON_TRACE_COMPRESSION == "clp":
                    self.stream.add(io.StringIO(formatted))
                else:
                    self.stream.write(formatted)
                self.flush()
        except Exception as e:
            # record exception and ensure resources are released
            log.error(f"Error in TritonTraceHandler.emit: {e}")
            self._ensure_stream_closed()
            self.handleError(record)  # call Handler's standard error handling

    def close(self):
        """Close the current file."""
        self.acquire()
        try:
            try:
                if self.stream:
                    try:
                        self.flush()
                    finally:
                        if TRITON_TRACE_COMPRESSION == "clp":
                            self.stream._compress()
                        self.stream.close()
                        self.stream = None
            finally:
                # Solution adopted from PyTorch PR #120289
                logging.StreamHandler.close(self)
        finally:
            self.release()

    def _cleanup(self):
        """Ensure proper cleanup on program exit"""
        if self.stream is not None:
            self.close()
        if (
            TRITONPARSE_TRACE_MANIFOLD
            and is_fbcode()
            and hasattr(self, "log_file_name")
            and self.log_file_name
            and os.path.exists(self.log_file_name)
        ):
            from tritonparse.fb.uploader import ManifoldTraceUploader

            manifold_uploader = ManifoldTraceUploader()
            manifold_uploader.upload(self.log_file_name)

    def _ensure_stream_closed(self):
        """ensure stream is closed"""
        if self.stream is not None:
            try:
                self.flush()
            finally:
                self.stream.close()
                self.stream = None


def init_logs():
    """
    Initialise tritonparse's logging system.

    Requirements handled:
    1. First call may or may not pass `trace_folder`.
    2. A later call *can* pass `trace_folder` and must activate an
       existing handler whose `root_dir` was None.
    3. When tracing is disabled (no writable directory), prevent the
       empty                                     →
           DEBUG:tritonparse_trace:
       lines by blocking propagation to the root logger.
    """
    global TRITON_TRACE_HANDLER, triton_trace_folder, TENSOR_BLOB_MANAGER

    # Basic logger settings (safe to run on every call)
    triton_trace_log.setLevel(logging.DEBUG)
    triton_trace_log.propagate = False  # stops bubbling to root logger. see 3)
    # 1) Create the handler on first use (root_dir may be None)
    if TRITON_TRACE_HANDLER is None:
        TRITON_TRACE_HANDLER = TritonTraceHandler(triton_trace_folder)
    if triton_trace_folder is not None:
        if TRITON_TRACE_HANDLER.root_dir != triton_trace_folder:
            TRITON_TRACE_HANDLER._ensure_stream_closed()
        TRITON_TRACE_HANDLER.root_dir = triton_trace_folder
    # 2) Re-evaluate whether we have a writable directory
    #    (`get_root_dir()` also checks /logs logic, permissions, etc.)
    root_dir = TRITON_TRACE_HANDLER.get_root_dir()
    if root_dir is None:
        # Tracing still disabled: ensure the handler is NOT attached
        if TRITON_TRACE_HANDLER in triton_trace_log.handlers:
            triton_trace_log.removeHandler(TRITON_TRACE_HANDLER)
        return  # quiet exit, no blank lines
    # 3) Tracing is enabled: attach the handler (if not already
    #    attached) and set the JSON formatter.
    if TRITON_TRACE_HANDLER not in triton_trace_log.handlers:
        TRITON_TRACE_HANDLER.setFormatter(TritonJsonFormatter())
        triton_trace_log.addHandler(TRITON_TRACE_HANDLER)

    # Initialize tensor blob manager if enabled
    if TRITONPARSE_SAVE_TENSOR_BLOBS and root_dir:
        if TENSOR_BLOB_MANAGER is None:
            TENSOR_BLOB_MANAGER = TensorBlobManager(
                root_dir=root_dir, storage_quota=TRITONPARSE_TENSOR_STORAGE_QUOTA
            )
        elif TENSOR_BLOB_MANAGER.root_dir is None:
            # Update root_dir if it wasn't set during initialization
            TENSOR_BLOB_MANAGER.set_root_dir(root_dir)


def trace_structured_triton(
    name: str,
    metadata_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    *,
    payload_fn: Optional[Callable[[], Optional[Union[str, object]]]] = None,
):
    """
    Record structured trace information for Triton kernel compilation.

    This function is the main entry point for logging structured trace events
    in the Triton system. It handles initialization of the logging system if needed,
    creates new log files, and formats the trace data with metadata
    and payload information.

    Args:
        name (str): Name of the trace event (e.g., "compilation", "execution")
        metadata_fn (Callable): Function that returns a dictionary of metadata to include
                               in the trace record
        payload_fn (Callable): Function that returns the payload data (can be a string,
                              dictionary, or other serializable object)
    """

    if metadata_fn is None:

        def metadata_fn():
            return {}

    if payload_fn is None:

        def payload_fn():
            return None

    metadata_dict: Dict[str, Any] = {"event_type": name}
    metadata_dict["pid"] = os.getpid()
    custom_metadata = metadata_fn()
    if custom_metadata:
        metadata_dict.update(custom_metadata)

    if _virtual_target is not None:
        metadata_dict["virtual_target"] = _virtual_target
        metadata_dict["runtime_validated"] = False
        if name == "launch":
            metadata_dict["executed"] = False

    metadata_dict["stack"] = get_stack_trace()

    # Log the record using our custom LogRecord
    payload = payload_fn()
    # Use a custom factory to create the record with simplified parameters
    record = create_triton_log_record(metadata=metadata_dict, payload=payload)
    # Filters and other handlers can enrich a record after metadata_fn runs.
    # Only skip the second conversion for the unmodified built-in pipeline.
    handler = TRITON_TRACE_HANDLER
    record._json_ready = (
        isinstance(custom_metadata, _LaunchMetadata)
        and _virtual_target is None
        and type(triton_trace_log) is logging.Logger
        and not triton_trace_log.filters
        and not triton_trace_log.propagate
        and type(handler) is TritonTraceHandler
        and type(handler.formatter) is TritonJsonFormatter
        and not handler.filters
        and triton_trace_log.handlers == [handler]
    )
    triton_trace_log.handle(record)


def maybe_trace_triton(
    src,
    metadata: Dict[str, Any],
    metadata_group: Dict[str, str],
    times: Any,
    event_type: str = "compilation",
    cache_hit: bool = False,
):
    """
    Collect and trace Triton kernel compilation information for debugging and profiling.

    This function gathers metadata, IR files, and source code information about a Triton
    kernel compilation, then logs it through the tracing system if tracing is enabled.
    It collects information from multiple sources:
    1. JSON metadata file (if provided)
    2. PyTorch compilation context (if available)
    3. IR and other compilation artifact files
    4. Python source code of the kernel function

    This function is designed to be used as a CompilationListener in triton.knobs.compilation.listener,
    which now accepts a list of listeners.

    Args:
        src (Union[ASTSource, IRSource]): Source object containing kernel information
        metadata (Dict[str, Any]): Dictionary containing metadata for the compilation
        metadata_group (Dict[str, Any]): Dictionary mapping filenames to file paths for all compilation artifacts
        times (CompileTimes): Object containing timing information for the compilation
        event_type (str): Type of event being traced (default: "compilation")
        cache_hit (bool): Whether the compilation was a cache hit (default: False)

    Returns:
        Dict[str, Any]: Dictionary containing all collected trace data, even if tracing is disabled
    """
    import torch

    # Check kernel allowlist early to avoid unnecessary work
    if _KERNEL_ALLOWLIST_PATTERNS is not None:
        kernel_name = extract_kernel_name(src)
        if not should_trace_kernel(kernel_name, _KERNEL_ALLOWLIST_PATTERNS):
            # Return empty dict to indicate no tracing was done
            return {}

    # Initialize a dictionary with defaultdict to avoid key errors
    trace_data = defaultdict(dict)
    trace_data["compiler_identity"] = get_compiler_identity()
    # Add cache_hit to metadata
    trace_data["metadata"]["cache_hit"] = cache_hit
    if not metadata:
        metadata_path = next(
            (Path(p) for c, p in metadata_group.items() if c.endswith(".json"))
        )
        with open(metadata_path, "r") as f:
            metadata = loads(f.read())
            trace_data["metadata"].update(metadata)
    else:
        trace_data["metadata"].update(metadata)
    if _virtual_target is not None:
        if convert(trace_data["metadata"].get("target")) != _virtual_target["target"]:
            raise ValueError(
                "Compilation target does not match the virtual-target capture profile"
            )
        trace_data["metadata"]["virtual_target"] = _virtual_target
        trace_data["metadata"]["runtime_validated"] = False
    # Handle torch._guards which might not be recognized by type checker
    trace_id = torch._guards.CompileContext.current_trace_id()  # type: ignore
    cid = trace_id.compile_id if trace_id else None
    if cid is not None:
        for attr_name in ["compiled_autograd_id", "frame_id", "frame_compile_id"]:
            attr_value = getattr(cid, attr_name, None)
            if attr_value is not None:
                trace_data["pt_info"][attr_name] = attr_value
    if trace_id:
        trace_data["pt_info"]["attempt"] = trace_id.attempt
    # Pass backend_name for adapter-driven file extraction
    backend_name = trace_data["metadata"].get("backend_name", "")
    extract_file_content(trace_data, metadata_group, backend_name)
    _extract_compilation_input_metadata(trace_data, src, metadata_group)
    # Extract Python source code information if available
    extract_python_source_info(trace_data, src)
    extract_metadata_from_src(trace_data, src)

    # Add timing information if available
    if times:
        trace_data["metadata"]["times"] = times
    # Log the collected information through the tracing system
    trace_structured_triton(
        event_type,
        payload_fn=lambda: dumps(convert(trace_data)),
    )

    return trace_data


def extract_arg_info(arg_dict):
    """
    Extract detailed information from kernel arguments, especially for PyTorch
    tensors.

    Args:
        arg_dict: Dictionary of kernel arguments

    Returns:
        Dictionary with extracted argument information including tensor properties
    """
    import torch
    from triton.language.core import constexpr

    extracted_args = {}

    for arg_name, arg_value in arg_dict.items():
        arg_info = {}

        # Record a tl.constexpr object's wrapped value like a plain argument,
        # flagged so the reproducer wraps it again.
        if isinstance(arg_value, constexpr):
            arg_info = extract_arg_info({arg_name: arg_value.value})[arg_name]
            arg_info["constexpr"] = True
        # Check if it's a PyTorch tensor
        elif isinstance(arg_value, torch.Tensor):
            arg_info["type"] = "tensor"
            arg_info.update(_log_torch_tensor_info(arg_value))
        # Handle custom Tensor/Storage types from triton_kernels
        elif _is_from_triton_kernels_module(arg_value):
            type_name = type(arg_value).__name__
            arg_info["type"] = f"triton_kernels.tensor.{type_name}"

            if type_name == "Tensor":
                # Dump all attributes needed to reconstruct the Tensor wrapper
                if hasattr(arg_value, "shape"):
                    arg_info["shape"] = convert(arg_value.shape)
                if hasattr(arg_value, "shape_max"):
                    arg_info["shape_max"] = convert(arg_value.shape_max)
                if hasattr(arg_value, "dtype"):
                    arg_info["dtype"] = convert(arg_value.dtype)
                if hasattr(arg_value, "storage"):
                    # Recursively process the storage, which can be another
                    # custom type or a torch.Tensor
                    storage_arg = {"storage": arg_value.storage}
                    arg_info["storage"] = extract_arg_info(storage_arg)["storage"]

            elif type_name == "Storage":
                # Dump all attributes needed to reconstruct the Storage object
                if hasattr(arg_value, "data") and isinstance(
                    arg_value.data, torch.Tensor
                ):
                    # The 'data' is a torch.Tensor, log its metadata fully
                    arg_info["data"] = _log_torch_tensor_info(arg_value.data)
                if hasattr(arg_value, "layout"):
                    arg_info["layout"] = convert(arg_value.layout)
            else:
                log.warning(f"Unknown type: {type(arg_value)}")
        # Handle TensorDescriptor from triton.tools.tensor_descriptor (used for TMA)
        elif _is_tensor_descriptor(arg_value):
            arg_info["type"] = "TensorDescriptor"
            # Capture all attributes needed for reconstruction
            if hasattr(arg_value, "base"):
                base_tensor = arg_value.base
                if isinstance(base_tensor, torch.Tensor):
                    arg_info["base"] = _log_torch_tensor_info(base_tensor)
            if hasattr(arg_value, "shape"):
                arg_info["shape"] = convert(arg_value.shape)
            if hasattr(arg_value, "strides"):
                arg_info["strides"] = convert(arg_value.strides)
            if hasattr(arg_value, "block_shape"):
                arg_info["block_shape"] = convert(arg_value.block_shape)
            # Handle padding - defaults to "zero" if not present
            padding = getattr(arg_value, "padding", "zero")
            arg_info["padding"] = convert(padding) if padding else "zero"

        # Handle CuTeDSL runtime tensors (cute.Tensor from from_dlpack).
        # Only the proven-safe attributes are read; dtype/layout-style
        # properties raise on some versions, so each read is guarded and
        # a hostile attribute degrades to a missing field, not a failed
        # extraction.
        elif _is_cute_tensor(arg_value):
            arg_info["type"] = "cute.Tensor"
            for attr in ("shape", "stride", "memspace", "data_ptr"):
                try:
                    arg_info[attr] = convert(getattr(arg_value, attr))
                except Exception as e:
                    log.debug("CuTeDSL tensor has no readable %s: %s", attr, e)
            # data_ptr reads as an int on the upstream type. Log it as a hex
            # string like the torch tensor path does, which is what the
            # launch schema expects; anything else is dropped, not recorded.
            if type(arg_info.get("data_ptr")) is int:
                arg_info["data_ptr"] = hex(arg_info["data_ptr"])
            else:
                arg_info.pop("data_ptr", None)

        elif isinstance(arg_value, tuple):
            arg_info["type"] = "tuple"
            arg_info["items"] = [
                extract_arg_info({arg_name: item})[arg_name] for item in arg_value
            ]
            if hasattr(arg_value, "_fields"):
                arg_info["fields"] = list(arg_value._fields)
                arg_info["tuple_type"] = type(arg_value).__name__
        # Handle scalar values
        elif isinstance(arg_value, (int, float, bool)):
            arg_info["type"] = type(arg_value).__name__
            arg_info["value"] = arg_value
        # Handle strings
        elif isinstance(arg_value, str):
            arg_info["type"] = "str"
            arg_info["value"] = arg_value
            arg_info["length"] = len(arg_value)
        # Handle other types
        else:
            arg_info["type"] = type(arg_value).__name__
            # Try to convert to string for logging
            arg_info["repr"] = str(arg_value)
            if len(arg_info["repr"]) > 200:  # Truncate very long representations
                arg_info["repr"] = arg_info["repr"][:200] + "..."

        extracted_args[arg_name] = arg_info

    return extracted_args


def add_launch_metadata(grid, metadata, arg_dict, inductor_args=None):
    global _save_blobs_for_current_launch

    import torch

    # Check if we're in CUDA graph capture mode - if so, skip detailed argument extraction
    # to avoid CUDA errors (cudaErrorStreamCaptureUnsupported)
    is_capturing = False
    try:
        is_capturing = torch.cuda.is_current_stream_capturing()
    except (AttributeError, RuntimeError):
        pass

    if is_capturing:
        # During CUDA graph capture, return minimal metadata without argument extraction
        return {
            "launch_metadata_tritonparse": (
                grid,
                metadata._asdict(),
                {"_note": "argument extraction skipped during CUDA graph capture"},
                {},
            )
        }

    # Gate tensor blob saving: always skip benchmark launches, then apply
    # per-compilation-hash skip/max_runs so each autotuned config gets its
    # own budget (e.g. max_runs=1 saves one set of blobs per config).
    if TRITONPARSE_SAVE_TENSOR_BLOBS:
        skip = TRITONPARSE_TENSOR_SAVE_SKIP_RUNS
        max_runs = TRITONPARSE_TENSOR_SAVE_MAX_RUNS
        from .parse.sourcemap_utils import _is_autotune_benchmark_launch

        if _is_autotune_benchmark_launch(get_stack_trace()):
            _save_blobs_for_current_launch = False
        elif skip > 0 or max_runs > 0:
            kernel_hash = metadata._asdict().get("hash", "")
            count = _kernel_run_counts_per_hash.get(kernel_hash, 0) + 1
            _kernel_run_counts_per_hash[kernel_hash] = count
            _save_blobs_for_current_launch = not (
                count <= skip or (max_runs > 0 and count > skip + max_runs)
            )
        else:
            _save_blobs_for_current_launch = True
    else:
        _save_blobs_for_current_launch = False

    # Extract detailed argument information (only when NOT capturing)
    extracted_args = extract_arg_info(arg_dict)
    extracted_inductor_args = extract_arg_info(inductor_args) if inductor_args else {}
    return {
        "launch_metadata_tritonparse": (
            grid,
            metadata._asdict(),
            extracted_args,
            extracted_inductor_args,
        )
    }


class JITHookImpl:
    """
    JIT Hook implementation that overrides or sets the launch_metadata function for Triton kernels.

    This hook is essential for capturing detailed kernel launch information beyond the basic
    metadata (like kernel name) that Triton provides by default. Without setting a custom
    launch_metadata function, only minimal launch information is available as shown in:
    https://github.com/triton-lang/triton/blob/7ce287dc24b43476cdeb30529089ac361564505d/python/triton/compiler/compiler.py#L504

    By intercepting the JIT compilation process and setting a custom launch_metadata function,
    we can capture comprehensive runtime information including grid parameters, kernel metadata,
    and argument dictionaries for detailed analysis and logging.
    """

    def __call__(
        self,
        *,
        key: str,
        repr: str,
        fn,
        compile,
        is_manual_warmup: bool,
        already_compiled: bool,
        inductor_args: Optional[Dict[str, Any]] = None,
    ) -> Optional[bool]:
        """
        Override or set the launch_metadata function for the JIT-compiled kernel.

        This method is called during the JIT compilation process and allows us to
        inject our custom launch_metadata function that will be used to collect
        detailed kernel launch information.

        Args:
            key: Unique identifier for the kernel
            repr: String representation of the kernel
            fn: The JIT function object
            compile: Compilation function
            is_manual_warmup: Whether this is a manual warmup call
            already_compiled: Whether the kernel is already compiled

        Returns:
            True to continue with compilation, None/False to skip
        """
        return self._set_launch_metadata(
            getattr(fn, "jit_function", fn),
            fn.name if _KERNEL_ALLOWLIST_PATTERNS is not None else None,
            inductor_args,
        )

    def _set_launch_metadata(self, function, kernel_name, inductor_args=None):
        # Check kernel allowlist early to avoid unnecessary work
        if _KERNEL_ALLOWLIST_PATTERNS is not None:
            if not should_trace_kernel(kernel_name, _KERNEL_ALLOWLIST_PATTERNS):
                # Skip overriding launch_metadata if kernel is not in allowlist
                return True

        current_launch_metadata = getattr(function, "launch_metadata", None)
        if current_launch_metadata is not None:
            log.warning(
                f"fn {function} launch_metadata is not None: {current_launch_metadata}. It will be overridden by tritonparse."
            )
        metadata_fn = partial(add_launch_metadata, inductor_args=inductor_args)
        function.launch_metadata = metadata_fn

        return True


def summarize_launch_function(function: Any) -> Union[int, str, None]:
    """
    Reduce a launch event's ``function`` handle to something small enough to log.

    ``None`` and ``int`` — the shape Triton documents and what CUDA/HIP report —
    pass through untouched (``bool`` excepted; see below). Every other type is
    stringified, and replaced by a size summary once it exceeds
    ``MAX_LAUNCH_FUNCTION_CHARS``.

    The cap is always measured against the string this returns, never against
    the input: a binary handle renders as up to four characters per byte, so
    sizing the input in bytes and returning its repr would let the field run
    several times over the limit.

    Args:
        function: The raw ``function`` value from Triton's launch metadata.

    Returns:
        The original handle, or a string of at most
        ``MAX_LAUNCH_FUNCTION_CHARS`` characters.
    """
    # `bool` subclasses `int`, but a JSON boolean is not an integer — the
    # validator rejects one for the schema's "integer", and it matches neither
    # "string" nor "null" either. Letting it through would emit a record that
    # fails validation, which is the exact failure this function exists to
    # prevent, so a bool falls through to be stringified below.
    if function is None or (
        isinstance(function, int) and not isinstance(function, bool)
    ):
        return function

    # Bytes-like handles are sized before rendering, because rendering a
    # multi-MB one is exactly what this function exists to avoid. The byte
    # count is only a cheap-to-render guard, though — the cap is applied to the
    # rendered string below, since that is what actually lands in the trace.
    # A byte renders as up to four characters (``\xNN``), so a handle that
    # clears the guard costs at most ~4x the limit to render and discard.
    if isinstance(function, (bytes, bytearray, memoryview)):
        # nbytes, not len(): len() of a memoryview counts elements, which
        # equals the byte count only when itemsize == 1.
        size = function.nbytes if isinstance(function, memoryview) else len(function)
        if size <= MAX_LAUNCH_FUNCTION_CHARS:
            # ``str()`` of a memoryview renders its address, not its content, so
            # it would differ between two runs holding identical bytes — enough
            # to make the field look like it varies across launches.
            rendered = (
                str(bytes(function))
                if isinstance(function, memoryview)
                else str(function)
            )
            if len(rendered) <= MAX_LAUNCH_FUNCTION_CHARS:
                return rendered
            # The byte count cleared the guard, so it is not what tripped the
            # cap — saying "N bytes, above the N limit" here would contradict
            # itself. Name the rendered length, which is what actually did.
            _log_oversized_launch_function(
                type(function).__name__, len(rendered), "chars"
            )
        else:
            _log_oversized_launch_function(type(function).__name__, size, "bytes")
        # The summary reports the handle's own size either way: for a binary
        # handle that is the number worth knowing, not its repr length.
        return f"<{type(function).__name__}: {size} bytes omitted>"

    text = str(function)
    if len(text) <= MAX_LAUNCH_FUNCTION_CHARS:
        return text
    _log_oversized_launch_function(type(function).__name__, len(text), "chars")
    return f"<{type(function).__name__}: {len(text)} chars omitted>"


def _log_oversized_launch_function(type_name: str, size: int, unit: str) -> None:
    """
    Record that a launch ``function`` handle was summarized, at most once.

    Debug level on purpose. For a backend whose handle is not a scalar this
    fires on every run of every process, yet nothing is wrong and there is
    nothing to act on — and the trace already states the same fact in the field
    itself, as ``<bytes: N bytes omitted>``. Logging it louder would put a
    permanent, unactionable warning in front of every user of that backend.

    The dedup is best-effort, not a guarantee: the flag is read and set without
    a lock, so two threads summarizing their first oversized handle at the same
    moment can both log. That is deliberate. The goal is "do not repeat this on
    every launch", not "exactly once", and the whole cost of losing the race is
    a duplicate debug line that is off by default — not worth synchronizing a
    function on the launch path for.
    """
    global _logged_oversized_launch_function
    if _logged_oversized_launch_function:
        return
    _logged_oversized_launch_function = True
    log.debug(
        "[tritonparse] Launch metadata 'function' is a %s of %d %s, above the "
        "%d limit; logging a size summary instead. The handle is an opaque "
        "backend value that no tritonparse analysis reads.",
        type_name,
        size,
        unit,
        MAX_LAUNCH_FUNCTION_CHARS,
    )


class LaunchHookImpl:
    """
    Launch Hook implementation for capturing and logging kernel launch metadata.

    This hook is responsible for intercepting kernel launches and extracting the detailed
    metadata that was set up by the JITHookImpl. It provides entry point for
    kernel execution, allowing comprehensive logging and analysis of kernel launches
    including timing, parameters, and execution context.

    The metadata captured includes:
    - Kernel name and function details
    - Grid dimensions and launch parameters
    - Kernel arguments and their values
    - Stream information
    - Custom metadata added by the launch_metadata function
    """

    def __call__(self, metadata):
        """
        Handle kernel launch entry point.

        This method is called when a kernel is about to be launched, providing
        access to all the launch metadata for logging, profiling, or analysis.
        metadata format:

                Args:
            metadata: LazyDict containing comprehensive launch information including
                     kernel name, function, stream, grid parameters, and custom data
                     format: {'name': 'add_kernel', 'function': None, 'stream': 0,
                              'launch_metadata_tritonparse': (grid, self.metadata, extracted_args)}
                     where extracted_args contains detailed info for each argument:
                     - For tensors: shape, dtype, device, stride, memory_usage, etc.
                     - For scalars: type and value
                     - For other types: type and string representation
                 defined here:
                 https://github.com/triton-lang/triton/blob/7ce287dc24b43476cdeb30529089ac361564505d/
                 python/triton/compiler/compiler.py#L512.
        """
        metadata_dict = metadata.get()
        # Check kernel allowlist early to avoid unnecessary work
        if _KERNEL_ALLOWLIST_PATTERNS is not None:
            kernel_name = metadata_dict.get("name")

            if not should_trace_kernel(kernel_name, _KERNEL_ALLOWLIST_PATTERNS):
                # Skip tracing if kernel is not in allowlist
                return

        trace_data = defaultdict(dict)
        trace_data["name"] = metadata_dict["name"]
        trace_data["function"] = summarize_launch_function(metadata_dict["function"])
        trace_data["stream"] = metadata_dict["stream"]
        launch_metadata_tritonparse = metadata_dict.get(
            "launch_metadata_tritonparse", None
        )
        if launch_metadata_tritonparse is not None:
            trace_data["grid"] = launch_metadata_tritonparse[0]
            trace_data["compilation_metadata"] = launch_metadata_tritonparse[1]
            trace_data["extracted_args"] = launch_metadata_tritonparse[
                2
            ]  # Now contains detailed arg info
            trace_data["extracted_inductor_args"] = launch_metadata_tritonparse[3]
        trace_structured_triton(
            "launch", metadata_fn=lambda: _LaunchMetadata(convert(trace_data))
        )


def maybe_enable_trace_launch():
    """
    Enable launch tracing based on configured flags.

    - TRITON_TRACE_LAUNCH: Enable tracing for ALL kernel launches (high priority)
    - TRITON_TRACE_LAUNCH_WITHIN_PROFILING: Enable tracing only during
      torch.profiler's RECORD phase (patches torch.profiler.schedule)

    These flags are mutually exclusive. TRITON_TRACE_LAUNCH takes priority
    and will override TRITON_TRACE_LAUNCH_WITHIN_PROFILING if both are set.
    """
    if TRITON_TRACE_LAUNCH:
        if TRITON_TRACE_LAUNCH_WITHIN_PROFILING:
            log.warning(
                "[tritonparse] Both TRITON_TRACE_LAUNCH and TRITON_TRACE_LAUNCH_WITHIN_PROFILING are set. "
                "TRITON_TRACE_LAUNCH takes priority - tracing ALL launches."
            )
        enable_launch_tracing()
    elif TRITON_TRACE_LAUNCH_WITHIN_PROFILING:
        patch_profiler_schedule()


def _patch_jit_call_hook(jit_hook: JITHookImpl) -> Callable[[], None]:
    """Work around Triton's pre-callback JSON serialization for launch tracing.

    JITFunction._call_hook calls serialize_specialization_data before invoking
    the registered hook. Serialization failures therefore happen before
    JITHookImpl or convert can handle the arguments; a fix there is too late.
    The fbsource channel versions checked when adding this adapter differ:

    * legacy (3.5.0+fb) cannot serialize even tl.constexpr(4).
    * 3.8 (3.8.0+fb) and beta (3.9.0+fb) support scalar constexpr values, but
      tl.constexpr(tl.float32) still fails. Their serializer emits
      {"constexpr": value.value} without recursively converting the nested
      dtype, so json.dumps raises TypeError. The scalar fix in 3.8 is not
      sufficient to retire this adapter.

    TritonParse's hook only installs launch_metadata; it does not consume the
    specialization JSON. Bypass serialization only for this exact hook object
    and forward every other hook to Triton's original implementation. This
    leaves the compiler's arguments and constexpr wrappers intact, preserving
    specialization semantics without changing Triton's source or the global
    JSON encoder.

    This still replaces a process-wide private Triton method whenever launch
    tracing is enabled, on every supported channel; it is not scoped to a
    thread, kernel, or problematic argument. Recheck the private hook contract
    when upgrading Triton. Cleanup restores the original method only if our
    wrapper is still installed, to avoid overwriting a later wrapper.

    TODO: Remove this adapter once the minimum supported Triton version handles
    both scalar constexpr and constexpr-wrapped dtype values before calling the
    hook. No fixed version cutoff is established by the channels above. Before
    removal, run tests/gpu/test_constexpr_tracing.py on every supported channel
    with this adapter removed, verifying fresh compilation, capture, and
    generated replay preserve argument types, values, and compile hashes.
    """
    from triton.runtime.jit import JITFunction

    original_call_hook = JITFunction._call_hook

    @wraps(original_call_hook)
    def call_hook(function, hook, *args, **kwargs):
        if hook is jit_hook:
            # Triton's JitFunctionInfo.name is also taken from fn.__qualname__,
            # so keep the same kernel name for launch-tracing allowlists.
            return jit_hook._set_launch_metadata(function, function.fn.__qualname__)
        return original_call_hook(function, hook, *args, **kwargs)

    def restore():
        if JITFunction._call_hook is call_hook:
            JITFunction._call_hook = original_call_hook

    JITFunction._call_hook = call_hook
    return restore


def enable_launch_tracing() -> None:
    """
    Enable launch event tracing.
    """

    global _trace_launch_enabled, _restore_jit_call_hook
    global _restore_launch_enter_hook, _restore_jit_post_compile_hook
    if _trace_launch_enabled:
        return

    from triton import knobs

    launch_hook = LaunchHookImpl()
    jit_hook = JITHookImpl()
    _restore_jit_call_hook = _patch_jit_call_hook(jit_hook)
    _restore_jit_post_compile_hook = install_runtime_hook(
        knobs.runtime, "jit_post_compile_hook", jit_hook
    )
    _restore_launch_enter_hook = install_runtime_hook(
        knobs.runtime, "launch_enter_hook", launch_hook
    )

    _trace_launch_enabled = True

    log.debug("[tritonparse] Launch tracing enabled")


def _enable_inductor_jit_post_compile_hook() -> None:
    """Propagate launch tracing to torch inductor's JIT post-compile gate.

    Inductor checks ``torch._inductor.config.run_jit_post_compile_hook`` at
    compile time before simulating the JIT hook that installs tritonparse's
    launch_metadata (torch/_inductor/runtime/triton_heuristics.py). That config
    is initialized once from the environment at torch import time, so setting
    only tritonparse's own module global never reaches it. Set both channels:
    os.environ for future subprocess/spawn workers (fresh interpreters re-read
    the env var at import), and the live module attribute for this process
    (inline compilation and fork pools created after init()).

    Best effort and one-way: missing torch, or an older torch without the
    attribute, is a no-op; clear_logging_config() deliberately does not revert
    it since already-captured launchers cannot be un-built.
    """
    os.environ["TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK"] = "1"
    try:
        from torch._inductor import config as inductor_config
    except ImportError:
        return
    if hasattr(inductor_config, "run_jit_post_compile_hook"):
        inductor_config.run_jit_post_compile_hook = True


def _autotune_listener(*, fn, key, best_config, configs_timings, duration, cache_hit):
    """AutotuneListener callback — writes an 'autotune' event to NDJSON."""
    if _virtual_target is not None:
        return
    kernel_name = fn.fn.__name__
    if _KERNEL_ALLOWLIST_PATTERNS is not None:
        if not should_trace_kernel(kernel_name, _KERNEL_ALLOWLIST_PATTERNS):
            return

    trace_data = {
        "kernel_name": kernel_name,
        "cache_key": fn.cache_key,
        "best_config": str(best_config),
        "configs_timings": {str(c): t for c, t in configs_timings.items()},
        "duration": duration,
        "cache_hit": cache_hit,
        "autotune_key": str(key),
    }
    trace_structured_triton("autotune", metadata_fn=lambda: convert(trace_data))


def disable_launch_tracing() -> None:
    """
    Disable launch event tracing.
    """
    global _trace_launch_enabled, _restore_jit_call_hook
    global _restore_launch_enter_hook, _restore_jit_post_compile_hook
    if not _trace_launch_enabled:
        return

    if _restore_launch_enter_hook is not None:
        _restore_launch_enter_hook()
        _restore_launch_enter_hook = None
    if _restore_jit_post_compile_hook is not None:
        _restore_jit_post_compile_hook()
        _restore_jit_post_compile_hook = None
    if _restore_jit_call_hook is not None:
        _restore_jit_call_hook()
        _restore_jit_call_hook = None

    _trace_launch_enabled = False
    log.debug("[tritonparse] Launch tracing disabled")


def init_basic(trace_folder: Optional[str] = None):
    """
    Initialize the basic logging system for Triton compilation.

    This function sets up the basic logging system for Triton kernel compilation.

    Args:
        trace_folder (Optional[str]): The folder to store the trace files.
    """
    global triton_trace_folder, _KERNEL_ALLOWLIST_PATTERNS
    maybe_enable_debug_logging()
    if triton_trace_folder is not None and trace_folder is not None:
        log.info(
            "Conflict settings: triton_trace_folder is already set to %s, we will use provided trace_folder(%s) instead.",
            triton_trace_folder,
            trace_folder,
        )
    if trace_folder is not None:
        triton_trace_folder = trace_folder

    # Parse and store kernel allowlist configuration
    _KERNEL_ALLOWLIST_PATTERNS = parse_kernel_allowlist()
    if _KERNEL_ALLOWLIST_PATTERNS:
        log.debug(
            f"Kernel allowlist enabled with patterns: {_KERNEL_ALLOWLIST_PATTERNS}"
        )
    else:
        log.debug("Kernel allowlist not set, tracing all kernels")

    init_logs()
    maybe_enable_trace_launch()


def init(
    trace_folder: Optional[str] = None,
    enable_trace_launch: bool = False,
    enable_trace_launch_within_profiling: bool = False,
    enable_more_tensor_information: bool = False,
    enable_sass_dump: Optional[bool] = False,
    enable_full_python_source: Optional[bool] = None,
    enable_tensor_blob_storage: bool = False,
    tensor_storage_quota: Optional[int] = None,
    compression: Optional[str] = None,
    tensor_save_skip_runs: Optional[int] = None,
    tensor_save_max_runs: Optional[int] = None,
    enable_cutedsl_tracing: bool = False,
):
    """
    This function is a wrapper around init_basic() that also sets up the compilation listener. Its arguments have higher priority than the environment variables for same settings.

    Args:
        trace_folder (Optional[str]): The folder to store the trace files.
        enable_trace_launch (bool): Whether to enable the trace launch hook for ALL launches.
        enable_trace_launch_within_profiling (bool): Whether to enable launch tracing only
            during torch.profiler's RECORD phase. This patches torch.profiler.schedule.

        Note: enable_trace_launch and enable_trace_launch_within_profiling are mutually
        exclusive. If both are set, enable_trace_launch takes priority and ALL launches
        will be traced.

        enable_more_tensor_information (bool): Whether to enable more tensor information logging.
            It only works when enable_trace_launch/TRITON_TRACE_LAUNCH is True.
        enable_sass_dump (Optional[bool]): Whether to enable SASS dumping.
        enable_full_python_source (Optional[bool]): Whether to capture the whole Python
            source file of a kernel instead of only its function definition. Three-state:
            True forces full-file capture, False forces function-only capture, and None
            (the default) leaves TRITON_FULL_PYTHON_SOURCE in charge, so callers that do
            not pass this keyword keep today's behavior. An explicitly passed bool wins
            over the environment variable. Enabling this matters for nested kernels,
            where the traced @triton.jit entry point is only a thin wrapper around the
            real kernel and function-only capture records none of the real kernel body.
        enable_tensor_blob_storage (bool): Whether to enable tensor blob storage.
        tensor_storage_quota (Optional[int]): Storage quota in bytes for tensor blobs (default: 100GB).
        compression (Optional[str]): Compression format for trace files ("none", "gzip", "zstd", or "clp").
            If not specified, respects TRITON_TRACE_COMPRESSION env var, or defaults to "none".
        tensor_save_skip_runs (Optional[int]): Skip tensor blob saving for the first N kernel runs.
        tensor_save_max_runs (Optional[int]): Save tensor blobs for at most N kernel runs after skipping.
        enable_cutedsl_tracing (bool): Whether to also trace CuTeDSL (@cute.jit)
            compilations (and launches when launch tracing is on). Requires a
            cutlass build with `cutlass.hooks` `POST_COMPILE`
            (NVIDIA/cutlass#3697); launches additionally require
            `PRE_EXECUTE` (NVIDIA/cutlass#3703). Without `POST_COMPILE` it
            is a no-op with a warning. Also enabled via TRITONPARSE_CUTEDSL_TRACING=1. Enabling
            makes CuTeDSL keep its MLIR/PTX/CUBIN with line info until
            clear_logging_config(), in a temporary directory unless the user
            already keeps artifacts or set CUTE_DSL_DUMP_DIR. It works even
            when cutlass was imported first. SASS follows enable_sass_dump.
    """
    global TRITON_TRACE_LAUNCH, TRITON_TRACE_LAUNCH_WITHIN_PROFILING
    global TRITONPARSE_MORE_TENSOR_INFORMATION
    global TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK
    global TRITONPARSE_SAVE_TENSOR_BLOBS, TRITONPARSE_TENSOR_STORAGE_QUOTA
    global TRITON_TRACE_COMPRESSION
    global TRITONPARSE_TENSOR_SAVE_SKIP_RUNS, TRITONPARSE_TENSOR_SAVE_MAX_RUNS
    global _restore_compilation_listener, _restore_autotuning_listener

    # Set global flags BEFORE calling init_basic, so init_logs() can see them
    # TRITON_TRACE_LAUNCH and TRITON_TRACE_LAUNCH_WITHIN_PROFILING are mutually exclusive.
    # TRITON_TRACE_LAUNCH has higher priority.
    if enable_trace_launch:
        TRITON_TRACE_LAUNCH = True
        TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK = True
        if enable_trace_launch_within_profiling:
            log.warning(
                "[tritonparse] Both enable_trace_launch and enable_trace_launch_within_profiling are set. "
                "enable_trace_launch takes priority - tracing ALL launches."
            )
    elif enable_trace_launch_within_profiling:
        TRITON_TRACE_LAUNCH_WITHIN_PROFILING = True
        TORCHINDUCTOR_RUN_JIT_POST_COMPILE_HOOK = True
    if TRITON_TRACE_LAUNCH or TRITON_TRACE_LAUNCH_WITHIN_PROFILING:
        # Reach torch inductor too: tritonparse's own global above is not read
        # by inductor, which gates on its own config value / env var.
        _enable_inductor_jit_post_compile_hook()
    if enable_more_tensor_information:
        TRITONPARSE_MORE_TENSOR_INFORMATION = True
    set_runtime_sass_dump_override(True if enable_sass_dump else None)
    # Passing the caller's value straight through is what makes None mean "no
    # override, TRITON_FULL_PYTHON_SOURCE decides", so callers that omit the
    # keyword keep today's behavior. As with enable_sass_dump above, the last
    # init() call wins. Unlike enable_sass_dump, an explicit False here does force
    # function-only capture instead of quietly deferring to the environment
    # variable, which is why the default is None rather than False.
    set_runtime_full_python_source_override(enable_full_python_source)
    if enable_tensor_blob_storage:
        TRITONPARSE_SAVE_TENSOR_BLOBS = True

    # Set the quota in global var for TensorBlobManager creation in init_logs()
    if tensor_storage_quota is not None:
        TRITONPARSE_TENSOR_STORAGE_QUOTA = tensor_storage_quota

    # Handle compression setting (follows enable_trace_launch pattern)
    # Priority: env var > Python API > module default ("none")
    if compression is not None:
        if os.getenv("TRITON_TRACE_COMPRESSION") is None:
            TRITON_TRACE_COMPRESSION = compression

    # Set tensor save skip/max runs (Python API overrides env var)
    if tensor_save_skip_runs is not None:
        TRITONPARSE_TENSOR_SAVE_SKIP_RUNS = tensor_save_skip_runs
    if tensor_save_max_runs is not None:
        TRITONPARSE_TENSOR_SAVE_MAX_RUNS = tensor_save_max_runs

    init_basic(trace_folder)
    from triton import knobs

    if _restore_compilation_listener is None:
        _restore_compilation_listener = install_runtime_hook(
            knobs.compilation, "listener", maybe_trace_triton
        )
    if hasattr(knobs.autotuning, "listener"):
        if _restore_autotuning_listener is None:
            _restore_autotuning_listener = install_runtime_hook(
                knobs.autotuning, "listener", _autotune_listener
            )
    else:
        # Triton 3.7 removed knobs.autotuning.listener; without it the writer
        # cannot emit raw 'autotune' events. Not an error -- the derived
        # autotune_analysis/autotune_summary events come from compilations
        # and launches -- but worth one line so a missing event type in a
        # regenerated trace does not send anyone spelunking.
        log.debug(
            "[tritonparse] knobs.autotuning.listener not present "
            "(triton >= 3.7); raw 'autotune' events will not be recorded"
        )

    if enable_cutedsl_tracing or TRITONPARSE_CUTEDSL_TRACING:
        # Local import: cutedsl_logging imports this module, so a top-level
        # import would be circular.
        from tritonparse.cutedsl_logging import setup_cutedsl_tracing

        # CuTeDSL launches follow the same ALL-launches switch as Triton.
        # (The within-profiling phased mode only drives Triton hooks.)
        setup_cutedsl_tracing(enable_launch=bool(TRITON_TRACE_LAUNCH))


def init_with_env():
    """
    This function is used to initialize TritonParse with the environment variable TRITON_TRACE_FOLDER and TRITON_TRACE_LAUNCH specifically.
    It is only supposed to be used in OSS triton's source code.
    """
    if triton_trace_folder:
        init(triton_trace_folder, enable_trace_launch=TRITON_TRACE_LAUNCH)


def clear_logging_config():
    """
    Clear all configurations made by init() and init_basic().

    This function resets the logging handlers, global state variables,
    and Triton knobs to their default states, effectively disabling
    the custom tracing.

    WARNING: This function is not supposed to be called unless you are sure
    you want to clear the logging config.
    """
    global TRITON_TRACE_HANDLER, triton_trace_folder, _KERNEL_ALLOWLIST_PATTERNS
    global _trace_launch_enabled
    global TENSOR_BLOB_MANAGER
    global _kernel_run_counts_per_hash, _save_blobs_for_current_launch
    global _restore_compilation_listener, _restore_autotuning_listener
    disable_launch_tracing()
    # 1. Clean up the log handler
    if TRITON_TRACE_HANDLER is not None:
        if TRITON_TRACE_HANDLER in triton_trace_log.handlers:
            triton_trace_log.removeHandler(TRITON_TRACE_HANDLER)
        TRITON_TRACE_HANDLER.close()
        TRITON_TRACE_HANDLER = None

    # 2. Reset global state variables
    triton_trace_folder = None
    _KERNEL_ALLOWLIST_PATTERNS = None
    _trace_launch_enabled = False
    # The derived-artifact warning is deduplicated for the lifetime of a tracing
    # session, not of the process: a second session in the same process has its
    # own trace files, so a still-missing external tool has to warn again there.
    _logged_derived_artifact_failures.clear()
    # init() installs this override, so clearing the config has to take it back
    # out; TritonParseManager.__exit__ calls us, and leaving it set would keep
    # forcing full-file capture on everything the process compiles afterwards.
    # The SASS override in shared_vars is deliberately NOT reset here: it is
    # where the import-time value of TRITONPARSE_DUMP_SASS is stored, so
    # clearing it would silently disable that environment variable instead of
    # restoring it.
    set_runtime_full_python_source_override(None)

    # 3. Reset tensor blob manager and related flags
    TENSOR_BLOB_MANAGER = None
    _kernel_run_counts_per_hash = {}
    _save_blobs_for_current_launch = True

    # 4. Undo the Triton hook/listener registrations made by init() and
    # enable_launch_tracing(). disable_launch_tracing() above already
    # restored the runtime hooks; here we restore the compilation and
    # autotuning listeners to the values they held before init(), which
    # may be another tool's listener or a hook chain. Values installed by
    # someone else after init() are left alone.
    if _restore_compilation_listener is not None:
        _restore_compilation_listener()
        _restore_compilation_listener = None
    if _restore_autotuning_listener is not None:
        _restore_autotuning_listener()
        _restore_autotuning_listener = None

    # 4b. Remove CuTeDSL hooks (no-op when never set up; teardown is
    # guarded so a missing/broken cutlass install cannot fail clearing).
    try:
        from tritonparse.cutedsl_logging import teardown_cutedsl_tracing

        teardown_cutedsl_tracing()
    except Exception as e:
        log.warning("[tritonparse] CuTeDSL teardown during clear failed: %s", e)

    # 5. Unpatch torch.profiler.schedule if patched
    unpatch_profiler_schedule()


def _wrap_schedule_with_launch_tracing(schedule_fn):
    """
    Wrap a torch.profiler schedule to enable launch tracing during RECORD phase.

    This is an internal helper used by patch_profiler_schedule().
    """
    from torch.profiler import ProfilerAction

    prev_action = [None]  # Use list to allow mutation in closure

    def wrapped_schedule(step: int) -> ProfilerAction:
        action = schedule_fn(step)

        # Check for phase transitions
        is_record = action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE)
        was_record = prev_action[0] in (
            ProfilerAction.RECORD,
            ProfilerAction.RECORD_AND_SAVE,
        )

        if is_record and not was_record:
            # Entering RECORD phase
            log.debug(
                f"[tritonparse] Step {step}: entering RECORD phase, enabling launch tracing"
            )
            enable_launch_tracing()
        elif was_record and not is_record:
            # Leaving RECORD phase
            log.debug(
                f"[tritonparse] Step {step}: leaving RECORD phase, disabling launch tracing"
            )
            disable_launch_tracing()

        prev_action[0] = action
        return action

    return wrapped_schedule


# Store original torch.profiler.schedule for restoration
_original_profiler_schedule = None
_profiler_schedule_patched = False


def patch_profiler_schedule() -> None:
    """
    Monkey patch torch.profiler.schedule to automatically enable launch tracing.

    After calling this, any torch.profiler.profile() using a schedule will
    automatically enable launch tracing during RECORD phase.

    This is called automatically by init_basic() when TRITON_TRACE_LAUNCH_WITHIN_PROFILING
    is set, making launch tracing transparent to users.
    """
    global _original_profiler_schedule, _profiler_schedule_patched

    if _profiler_schedule_patched:
        return

    import torch.profiler

    _original_profiler_schedule = torch.profiler.schedule

    def patched_schedule(*args, **kwargs):
        original_schedule_fn = _original_profiler_schedule(*args, **kwargs)
        return _wrap_schedule_with_launch_tracing(original_schedule_fn)

    torch.profiler.schedule = patched_schedule
    _profiler_schedule_patched = True
    log.debug("[tritonparse] Patched torch.profiler.schedule for launch tracing")


def unpatch_profiler_schedule() -> None:
    """Restore original torch.profiler.schedule."""
    global _original_profiler_schedule, _profiler_schedule_patched

    if not _profiler_schedule_patched:
        return

    import torch.profiler

    if _original_profiler_schedule is not None:
        torch.profiler.schedule = _original_profiler_schedule
        _original_profiler_schedule = None

    _profiler_schedule_patched = False
    log.debug("[tritonparse] Restored original torch.profiler.schedule")
