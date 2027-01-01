#  Copyright (c) Meta Platforms, Inc. and affiliates.

import os
import re
from collections import defaultdict
from importlib.resources import files as pkg_files
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from tritonparse._json_compat import dumps, JSONDecodeError, loads
from tritonparse.backend import AnalyzerContext
from tritonparse.kernel_filter import KernelPatterns
from tritonparse.tools.compression import open_compressed_file
from tritonparse.tp_logger import get_logger

from .event_diff import (
    _generate_autotune_analysis_events,
    _generate_launch_diff,
    summarize_oversized_strings,
)
from .ir_analysis import _generate_ir_analysis, _generate_launch_analysis
from .ir_parser import _parse_generic_loc, extract_ptx_amdgcn_mappings
from .kernel_selection import (
    build_kernel_selection,
    format_kernel_filter_no_match,
    KernelFilterStats,
)
from .mapper import create_bidirectional_mapping, create_python_mapping
from .sourcemap_utils import (
    _is_autotune_benchmark_launch,
    compute_launch_event_hash,
    get_autotune_session_id,
    get_file_extension,
    load_ir_contents,
)

logger = get_logger("SourceMapping")


# =============================================================================
# PROCEDURE CHECKS - Loaded from JSON configuration file
# =============================================================================


_DEFAULT_PROCEDURE_CHECKS_RESOURCE = "default_procedure_checks.json"
_DEFAULT_PROCEDURE_CHECKS_PACKAGE = "tritonparse.parse"


def _parse_procedure_checks(data: Any, source: str) -> List[Dict[str, Any]]:
    """
    Parse and validate procedure check data.

    Args:
        data: Parsed JSON data.
        source: Description of the source (for error messages).

    Returns:
        List of procedure check configuration dictionaries.

    Raises:
        ValueError: If the data structure is invalid.
    """
    if not isinstance(data, dict):
        raise ValueError("Procedure checks file must contain a JSON object")

    procedures = data.get("procedures", [])
    if not isinstance(procedures, list):
        raise ValueError("'procedures' must be an array")

    result = []
    for i, proc in enumerate(procedures):
        if not isinstance(proc, dict):
            raise ValueError(f"Procedure at index {i} must be an object")

        name = proc.get("name")
        if not name:
            raise ValueError(f"Procedure at index {i} is missing 'name' field")

        pattern_checks = proc.get("pattern_checks")
        if not pattern_checks:
            raise ValueError(f"Procedure '{name}' is missing 'pattern_checks' field")

        config = {
            "name": name,
            "heading": proc.get("heading", name),
            "patterns": pattern_checks,
            "description": proc.get("description", ""),
            "message": proc.get("message", ""),
        }

        display_attrs = proc.get("display_attributes")
        if display_attrs and isinstance(display_attrs, list):
            config["display_attributes"] = display_attrs

        result.append(config)

    logger.info(f"Loaded {len(result)} procedure checks from {source}")
    return result


def load_procedure_checks_from_file(file_path: str) -> List[Dict[str, Any]]:
    """
    Load procedure check configurations from a JSON file.

    The JSON file should have the following structure:
    {
        "version": "1.0",
        "procedures": [
            {
                "name": "ProcedureName",
                "heading": "Display heading for the procedure",
                "description": "Brief description",
                "message": "Detailed message when detected",
                "pattern_checks": "CHECK: pattern\\nCHECK-NOT: another",
                "display_attributes": [
                    {"key": "num_warps", "label": "Warps", "type": "number", ...}
                ]
            }
        ]
    }

    Args:
        file_path: Path to the JSON configuration file.

    Returns:
        List of procedure check configuration dictionaries.

    Raises:
        FileNotFoundError: If the file does not exist.
        JSONDecodeError: If the file is not valid JSON.
        ValueError: If the file structure is invalid.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Procedure checks file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as f:
        data = loads(f.read())

    return _parse_procedure_checks(data, file_path)


def get_default_procedure_checks() -> List[Dict[str, Any]]:
    """
    Load the default procedure checks from the bundled JSON resource.

    Uses importlib.resources to load the JSON file, which works correctly
    in both filesystem and PAR (Python ARchive) environments.

    Returns:
        List of procedure check configuration dictionaries.
    """
    try:
        ref = pkg_files(_DEFAULT_PROCEDURE_CHECKS_PACKAGE).joinpath(
            _DEFAULT_PROCEDURE_CHECKS_RESOURCE
        )
        data = loads(ref.read_bytes())
        return _parse_procedure_checks(data, _DEFAULT_PROCEDURE_CHECKS_RESOURCE)
    except (FileNotFoundError, JSONDecodeError, ValueError) as e:
        logger.warning(
            f"Failed to load default procedure checks from "
            f"{_DEFAULT_PROCEDURE_CHECKS_RESOURCE}: {e}"
        )
        return []


# Lazy-loaded default procedure checks
_DEFAULT_PROCEDURE_CHECKS: List[Dict[str, Any]] | None = None


def get_procedure_checks() -> List[Dict[str, Any]]:
    """
    Get the default procedure checks, loading from JSON file on first call.

    Returns:
        List of procedure check configuration dictionaries.
    """
    global _DEFAULT_PROCEDURE_CHECKS
    if _DEFAULT_PROCEDURE_CHECKS is None:
        _DEFAULT_PROCEDURE_CHECKS = get_default_procedure_checks()
    return _DEFAULT_PROCEDURE_CHECKS


def generate_source_mappings(
    ir_content: str,
    ir_type: str,
    other_mappings: List[Any] | None = None,
    metadata: Dict[str, Any] | None = None,
    ir_extension: str | None = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Generate source mappings from intermediate representation (IR) content to the source file.

    Two parser resolution paths are supported:
    1. Adapter-driven (try resolving an adapter from metadata)
    2. Hardcoded parser selection (for backward compatibility)

    Note: Both failure modes in Path 1 intentionally fall through to
    Path 2 as a defensive safety net:

    - ``resolve_from_trace`` raises ``ValueError`` (no matching adapter
      registered for the given ``backend_name``).
    - Adapter resolves successfully but yields no usable parser (e.g.
      the stage descriptor is not found or its ``parser_id`` is ``"none"``).

    Once a parser is resolved, execution errors propagate immediately
    and are *not* silently caught as fallback triggers.

    Example:
    loc definition: Line 39 in ttir: #loc2 = loc("/tmp/torchinductor_yhao/yp/abcdef.py":20:28)
    loc reference: Line 9 in ttir: %0 = tt.get_program_id x : i32 loc(#loc2)
    Then, the output will be:
    {
        "9": {
            "file": "/tmp/torchinductor_yhao/yp/abcdef.py",
            "line": 20,
            "column": 28,
            "ttir_line": 9
        },
    }

    Args:
        ir_content (str): The content of the intermediate representation.
        ir_type (str): The type of the intermediate representation (e.g., 'ttir').
        other_mappings (List[Any]): A collection of additional mappings, primarily utilized for PTX mappings since PTX's location annotations reference the file name instead of the complete path.
        metadata (Dict[str, Any]): Optional metadata for resolving backend-specific parsers.
        ir_extension: Artifact filename extension when it differs from the
            logical stage name (for example ``.source`` for ``ttir_pre_opt``).

    Returns:
        Dict[str, Dict[str, Any]]: A dictionary mapping line numbers to their corresponding source file,
        line, column, and the line number in the IR.
    """
    if other_mappings is None:
        other_mappings = []

    # Try adapter-driven resolution first whenever metadata is available.
    if metadata is not None:
        parser = None
        try:
            from tritonparse.backend import get_backend_registry

            registry = get_backend_registry()
            adapter = registry.resolve_from_trace(metadata)

            # Prefer the logical stage name, then fall back to the physical
            # artifact extension. The two intentionally differ for Triton's
            # ``.source`` pre-optimization artifact.
            stage_descriptor = adapter.get_stage_by_name(ir_type)
            if stage_descriptor is None and ir_extension is not None:
                stage_descriptor = adapter.get_stage_by_extension(ir_extension)
            if stage_descriptor is not None and stage_descriptor.parser_id != "none":
                parser_id = stage_descriptor.parser_id
                parser = adapter.get_parser(parser_id)
        except ValueError as e:
            # Fallback to old hardcoded logic if adapter resolution fails
            logger.warning(
                f"Adapter-based parser resolution failed for "
                f"backend_name={metadata.get('backend_name')!r} ir_type={ir_type}: {e}. "
                f"Falling back to hardcoded parser selection."
            )

        if parser is not None:
            # Parser execution errors should surface rather than silently falling back.
            return parser(ir_content, other_mappings, ir_type)

    # Fallback: hardcoded parser selection (for backward compatibility)
    if ir_type == "ptx" or ir_type == "amdgcn":
        return extract_ptx_amdgcn_mappings(ir_content, other_mappings, ir_type)
    elif ir_type == "sass":
        from .ir_parser import extract_sass_mappings

        return extract_sass_mappings(ir_content)

    return _parse_generic_loc(ir_content, other_mappings, ir_type)


def _pre_opt_stage_name(payload: Dict[str, Any]) -> str:
    pre_opt = payload.get("pre_opt_ir", {})
    if isinstance(pre_opt, dict):
        stage = pre_opt.get("stage")
        if isinstance(stage, str) and stage:
            return stage
        ir_kind = pre_opt.get("ir_kind")
        if isinstance(ir_kind, str) and ir_kind:
            return f"{ir_kind}_pre_opt"
    return "pre_opt_ir"


def _resolve_source_mappable_stage_keys(
    entry: Dict[str, Any],
) -> Dict[str, str]:
    """
    Resolve stage keys in a trace that support source mapping.

    Two resolution paths are supported:
    1. Adapter-driven (try resolving stages from adapter metadata)
    2. Hardcoded extension fallback (when adapter resolution fails)

    Note: Both failure modes in Path 1 intentionally fall through to
    Path 2 as a defensive safety net; do not add an early return:

    - ``resolve_from_trace`` raises ``ValueError`` (no matching adapter
      registered for the given ``backend_name``).
    - Adapter resolves successfully but no artifacts in ``file_content``
      match the adapter's stage extensions, leaving ``stage_keys`` empty.

    Args:
        entry: Trace event dict containing event_type and payload.

    Returns:
        Dict mapping stage name to artifact filename
        Example: {"ttir": "kernel.ttir", "ttgir": "kernel.ttgir"}
    """
    payload = entry.get("payload", {})
    file_content = payload.get("file_content", {})
    metadata = payload.get("metadata", {})

    stage_keys: Dict[str, str] = {}

    # Path 1: adapter-driven (try resolving stages from adapter metadata).
    backend_name = metadata.get("backend_name")
    try:
        from tritonparse.backend import get_backend_registry

        adapter = get_backend_registry().resolve_from_trace(metadata)
        for stage in adapter.list_ir_stages():
            if not stage.supports_source_mapping:
                continue
            artifact_name = next(
                (name for name in file_content if name.endswith(stage.extension)),
                None,
            )
            if artifact_name is None:
                continue
            stage_name = (
                _pre_opt_stage_name(payload)
                if stage.name == "pre_opt_ir"
                else stage.name
            )
            if stage_name not in stage_keys:
                stage_keys[stage_name] = artifact_name

        if stage_keys:
            logger.debug(f"Resolved stage keys from adapter: {list(stage_keys.keys())}")
            return stage_keys
    except ValueError as e:
        logger.warning(
            f"Adapter resolution failed for backend_name={backend_name}: {e}; "
            f"falling back to hardcoded extensions"
        )

    # Path 2: hardcoded extension fallback (original upstream behavior).
    fallback_extensions = {
        _pre_opt_stage_name(payload): ".source",
        "ttir": ".ttir",
        "ttgir": ".ttgir",
        "ptx": ".ptx",
        "amdgcn": ".amdgcn",
        "sass": ".sass",
    }

    for stage_name, extension in fallback_extensions.items():
        artifact_name = next(
            (name for name in file_content if name.endswith(extension)), None
        )
        if artifact_name is not None:
            stage_keys[stage_name] = artifact_name

    if stage_keys:
        logger.debug(
            f"Resolved stage keys from hardcoded extensions: {list(stage_keys.keys())}"
        )

    return stage_keys


def process_ir(
    key: str,
    file_content: Dict[str, str],
    file_path: Dict[str, str],
    other_mappings: List[Any] | None = None,
    metadata: Dict[str, Any] | None = None,
    stage_name: str | None = None,
) -> Dict[str, Dict[str, Any]]:
    ir_content = load_ir_contents(key, file_content, file_path)
    if not ir_content:
        return {}
    extension = f".{key.rsplit('.', 1)[-1]}" if "." in key else ""
    ir_type = stage_name or extension.lstrip(".") or key.lower()
    mapping = generate_source_mappings(
        ir_content,
        ir_type,
        other_mappings,
        metadata,
        ir_extension=extension or None,
    )
    logger.debug(f"Generated source mapping for {key}")
    return mapping


def _prescan_for_fake_compilations(
    file_path: str,
) -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    """
    Pre-scan a trace file to identify kernels that need fake compilation events.

    This function scans the file once to collect all kernel hashes from compilation
    and launch events, then identifies which kernels only have launch events without
    corresponding compilation events.

    Args:
        file_path: Path to the trace file to scan.

    Returns:
        Tuple of:
        - compilation_hashes: Set of kernel hashes that have real compilation events
        - first_launch_by_hash: Dict mapping kernel_hash to its first launch event
    """
    compilation_hashes: Set[str] = set()
    first_launch_by_hash: Dict[str, Dict[str, Any]] = {}

    with open_compressed_file(file_path) as f:
        for line in f:
            json_str = line.strip()
            if not json_str:
                continue

            try:
                parsed = loads(json_str)
            except JSONDecodeError:
                continue

            event_type = parsed.get("event_type")

            if event_type == "compilation":
                kernel_hash = parsed.get("payload", {}).get("metadata", {}).get("hash")
                if kernel_hash:
                    compilation_hashes.add(kernel_hash)

            elif event_type == "launch":
                kernel_hash = parsed.get("compilation_metadata", {}).get("hash")
                if kernel_hash and kernel_hash not in first_launch_by_hash:
                    # Only store the first launch event for each kernel
                    first_launch_by_hash[kernel_hash] = parsed

    return compilation_hashes, first_launch_by_hash


def _prescan_for_fake_compilations_multi(
    file_paths: List[str],
) -> Tuple[Set[str], Dict[str, Dict[str, Any]]]:
    """
    Multi-file version of _prescan_for_fake_compilations.

    Aggregates compilation hashes and first-launch records across multiple
    trace files (typically all PID files for one rank). For first_launch_by_hash,
    the launch from the first file containing that hash wins (file iteration
    order is the caller's responsibility — see parse_single_rank).

    Args:
        file_paths: List of trace file paths to scan.

    Returns:
        Tuple of (compilation_hashes, first_launch_by_hash) merged across
        all input files.
    """
    compilation_hashes: Set[str] = set()
    first_launch_by_hash: Dict[str, Dict[str, Any]] = {}
    for file_path in file_paths:
        per_file_hashes, per_file_launches = _prescan_for_fake_compilations(file_path)
        compilation_hashes.update(per_file_hashes)
        for kernel_hash, launch_event in per_file_launches.items():
            if kernel_hash not in first_launch_by_hash:
                first_launch_by_hash[kernel_hash] = launch_event
    return compilation_hashes, first_launch_by_hash


def _create_fake_compilation(
    launch_event: Dict[str, Any],
    kernel_hash: str,
) -> Dict[str, Any]:
    """
    Create a fake compilation event from a launch event.

    This is used to handle cases where only launch events exist without corresponding
    compilation events (e.g., Triton cache hit scenarios).

    Args:
        launch_event: The launch event to infer compilation info from.
        kernel_hash: The unique identifier for the kernel.

    Returns:
        A synthetic compilation event dictionary.
    """
    compilation_metadata = launch_event.get("compilation_metadata", {})

    fake_compilation = {
        "event_type": "compilation",
        # Mark this as a fake compilation
        "is_fake": True,
        "fake_reason": "No compilation event found; inferred from launch event",
        # Copy basic info from launch event
        "pid": launch_event.get("pid"),
        "timestamp": launch_event.get("timestamp"),
        "stack": launch_event.get("stack", []),
        # payload structure must match real compilation events
        "payload": {
            "metadata": {
                "hash": kernel_hash,
                "name": (launch_event.get("name") or compilation_metadata.get("name")),
                # Copy available config parameters from compilation_metadata
                "num_warps": compilation_metadata.get("num_warps"),
                "num_stages": compilation_metadata.get("num_stages"),
                "num_ctas": compilation_metadata.get("num_ctas"),
                "maxnreg": compilation_metadata.get("maxnreg"),
                "cluster_dims": compilation_metadata.get("cluster_dims"),
            },
            # Empty IR content (cannot be recovered)
            "file_content": {},
            "file_path": {},
            # Note: pt_info and python_source are not available
        },
    }

    if "virtual_target" in launch_event:
        fake_compilation["virtual_target"] = launch_event["virtual_target"]
        fake_compilation["runtime_validated"] = False
        fake_compilation["payload"]["metadata"].update(
            virtual_target=launch_event["virtual_target"],
            runtime_validated=False,
            target=compilation_metadata.get("target"),
        )
    return fake_compilation


def parse_single_trace_content(trace_content: str) -> str:
    """
    Process a single trace content and extract source code mappings.

    This function takes a trace content as input, extracts the IR files, generates source mappings,
    creates bidirectional mappings between different IR types, and updates the payload with the mappings.

    Args:
        trace_content (str): The content of the trace file as a string.

    Returns:
        str: The updated trace content with source mappings as a JSON string.
    """

    entry = loads(trace_content)
    if entry.get("event_type") == "compilation":
        payload = entry.setdefault("payload", {})
        file_content = payload.get("file_content", {})
        file_path = payload.get("file_path", {})
        metadata = payload.setdefault("metadata", {})

        # Use the new stage resolution helper instead of hardcoded stage lookup.
        # Returns: {"ttir": "kernel.ttir", "ttgir": "kernel.ttgir", ...}
        stage_keys = _resolve_source_mappable_stage_keys(entry)

        # Add ir_stages descriptor to payload for frontend consumption.
        # Placed before the early return so compilations without IR files
        # still carry stage metadata.
        try:
            from tritonparse.backend import get_backend_registry

            adapter = get_backend_registry().resolve_from_trace(metadata)
            stage_descriptors = []
            for stage in adapter.list_ir_stages():
                if stage.name == "pre_opt_ir":
                    if not any(name.endswith(stage.extension) for name in file_content):
                        continue
                    name = _pre_opt_stage_name(payload)
                    pre_opt = payload.get("pre_opt_ir", {})
                    ir_kind = (
                        pre_opt.get("ir_kind") if isinstance(pre_opt, dict) else None
                    )
                    display_name = (
                        f"{ir_kind.upper()} (pre-optimization)"
                        if isinstance(ir_kind, str) and ir_kind
                        else stage.display_name
                    )
                else:
                    name = stage.name
                    display_name = stage.display_name
                stage_descriptors.append(
                    {
                        "name": name,
                        "extension": stage.extension,
                        "display_name": display_name,
                        "display_order": stage.display_order,
                        "is_text": stage.is_text,
                        "supports_source_mapping": stage.supports_source_mapping,
                        "syntax_id": stage.syntax_id,
                    }
                )
            payload["ir_stages"] = stage_descriptors
        except ValueError:
            logger.warning("Could not resolve adapter for ir_stages; skipping")

        # Extract original num_warps from TTGIR for warp-specialized kernels.
        # If upstream Triton already set num_warps_base, trust it; otherwise
        # recover the value from the TTGIR "ttg.num-warps" module attribute.
        if "num_warps_base" not in metadata:
            ttgir_key = stage_keys.get("ttgir")
            if ttgir_key and ttgir_key in file_content:
                ttgir_content = file_content[ttgir_key]
                if isinstance(ttgir_content, str):
                    match = re.search(r'"ttg\.num-warps"\s*=\s*(\d+)', ttgir_content)
                    if match:
                        original = int(match.group(1))
                        current = metadata.get("num_warps")
                        if current is not None and original != current:
                            metadata["num_warps_base"] = original

        # Skip if no IR files found
        if not stage_keys:
            logger.warning("No IR files found in the payload.")
            # Still return with proper NDJSON format (with newline)
            return dumps(entry) + "\n"

        # Generate source mappings for all resolved stages dynamically.
        # Process in order: earlier stages (for example ttir, ttgir) first,
        # then later stages (for example ptx, sass), so later stages can
        # reuse mappings produced by earlier ones.
        stage_maps: Dict[str, Dict[str, Dict[str, Any]]] = {}
        stage_names = list(stage_keys.keys())

        for i, stage_name in enumerate(stage_names):
            artifact_key = stage_keys[stage_name]

            # Collect mappings from previously processed stages for use by
            # later stages such as PTX or AMDGCN.
            other_mappings = [
                stage_maps[prev_stage]
                for prev_stage in stage_names[:i]
                if stage_maps.get(prev_stage)
            ]

            stage_map = process_ir(
                artifact_key,
                file_content,
                file_path,
                other_mappings if other_mappings else None,
                metadata,
                stage_name,
            )
            if stage_map:
                stage_maps[stage_name] = stage_map

        # Create bidirectional mappings between every pair of populated stages,
        # for example TTIR ↔ TTGIR, TTIR ↔ PTX, TTGIR ↔ PTX, ...
        stage_names = list(stage_maps.keys())
        for i, src_stage in enumerate(stage_names):
            for tgt_stage in stage_names[i + 1 :]:
                if stage_maps[src_stage] and stage_maps[tgt_stage]:
                    create_bidirectional_mapping(
                        stage_maps[src_stage],
                        stage_maps[tgt_stage],
                        src_stage,
                        tgt_stage,
                    )
                    logger.debug(
                        f"Created bidirectional mapping between {src_stage} and {tgt_stage}"
                    )

        py_map = {}

        if "python_source" in payload:
            logger.debug(
                f"Added Python source information (lines {payload['python_source']['start_line']}-{payload['python_source']['end_line']})"
            )

            # Create mappings from Python source to IR.
            # Collect all non-empty IR mappings.
            ir_mappings = []
            for stage_name, artifact_key in stage_keys.items():
                stage_map = stage_maps.get(stage_name)
                if stage_map and artifact_key:
                    ir_mappings.append((get_file_extension(artifact_key), stage_map))

            py_map = create_python_mapping(ir_mappings)

        # Build the final source_mappings payload.
        # Add all populated stage mappings plus the Python mapping.
        payload["source_mappings"] = {
            stage_name: stage_map
            for stage_name, stage_map in stage_maps.items()
            if stage_map
        }
        payload["source_mappings"]["python"] = py_map
    # NDJSON format requires a newline at the end of each line
    return dumps(entry) + "\n"


def _resolve_compile_info(
    event: Dict[str, Any],
    kernel_compile_mapping: Dict[str, Any],
) -> Optional[Any]:
    """
    Resolve CompileInfo for a compilation event using kernel_compile_mapping.

    Attempts to find the kernel's source path from the event and look it up
    in the mapping to recover frame_id/compile_id when pt_info is missing.

    Resolution order:
    1. python_source.file_path (most reliable, available even in multi-process)
    2. Stack trace scanning for torchinductor paths (fallback for fake compilations)

    Args:
        event: A compilation event dict.
        kernel_compile_mapping: Mapping from kernel_source_path to CompileInfo.

    Returns:
        CompileInfo if found, None otherwise.
    """
    # Try python_source.file_path first (direct and reliable)
    payload = event.get("payload", {})
    python_source = payload.get("python_source", {})
    kernel_path = python_source.get("file_path")
    if kernel_path and kernel_path in kernel_compile_mapping:
        return kernel_compile_mapping[kernel_path]

    # Fallback: scan stack trace for torchinductor-generated file paths
    stack = event.get("stack", [])
    for frame in stack:
        filename = frame.get("filename", "")
        if "torchinductor" in filename and filename.endswith(".py"):
            if filename in kernel_compile_mapping:
                return kernel_compile_mapping[filename]

    return None


def _determine_output_fname(
    pt_info: Dict[str, Any],
    file_name_without_extension: str,
    split_inductor_compilations: bool,
    event: Optional[Dict[str, Any]] = None,
    kernel_compile_mapping: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Determine the output filename for a compilation event.

    When pt_info contains frame_id/frame_compile_id, uses those directly.
    When pt_info is missing but kernel_compile_mapping is available,
    attempts to resolve via python_source or stack trace.

    Args:
        pt_info: The pt_info dict from the compilation payload.
        file_name_without_extension: Base name for the default mapped file.
        split_inductor_compilations: Whether splitting is enabled.
        event: The full compilation event (used for mapping resolution).
        kernel_compile_mapping: Optional mapping from kernel paths to CompileInfo.

    Returns:
        Output filename string (without directory).
    """
    if not split_inductor_compilations:
        return f"{file_name_without_extension}_mapped.ndjson"

    frame_id = pt_info.get("frame_id")
    frame_compile_id = pt_info.get("frame_compile_id")
    # The writer emits this as "attempt", not "attempt_id" (see
    # structured_logging: trace_data["pt_info"]["attempt"] = trace_id.attempt).
    attempt = pt_info.get("attempt", 0)
    cai = pt_info.get("compiled_autograd_id", "-")

    # Try to resolve via mapping when pt_info is missing
    if frame_id is None and frame_compile_id is None:
        if event is not None and kernel_compile_mapping:
            resolved = _resolve_compile_info(event, kernel_compile_mapping)
            if resolved is not None:
                frame_id = resolved.frame_id
                frame_compile_id = resolved.frame_compile_id
                attempt = resolved.attempt
                cai = (
                    resolved.compiled_autograd_id
                    if resolved.compiled_autograd_id is not None
                    else "-"
                )

    if frame_id is not None or frame_compile_id is not None:
        return f"f{frame_id}_fc{frame_compile_id}_a{attempt}_cai{cai}.ndjson"
    else:
        return f"{file_name_without_extension}_mapped.ndjson"


def parse_single_rank(
    file_paths: List[str],
    output_dir: str,
    split_inductor_compilations: bool = True,
    kernel_compile_mapping: Optional[Dict[str, Any]] = None,
    procedure_checks: List[Dict[str, Any]] = None,
    kernel_patterns: Optional[KernelPatterns] = None,
) -> Optional[KernelFilterStats]:
    """
    Process a list of trace files belonging to the same rank, merging events
    by kernel_hash across files (typically across PIDs for one rank).

    All per-kernel state (kernels_by_hash, autotune_sessions, occurrence_id)
    is shared across the whole input list. When the same kernel_hash appears
    in multiple files (e.g., the same Triton cache hit across PIDs), the first
    real compilation wins and subsequent ones are skipped; launches are
    accumulated across all files. occurrence_id is monotonic across files
    when files are processed in their input order — caller should pass files
    sorted by PID for deterministic output.

    Background: subprocess compile workers each write their own
    PID-tagged trace file but typically share the same inductor frame_id,
    so per-file output names would collide if processed independently.
    Cross-PID merge by kernel_hash produces one correct output per frame
    regardless of how many PIDs contributed.

    Args:
        file_paths: Trace file paths to process together. Sort by PID before
            calling for deterministic output.
        output_dir: Directory to save output files. Required.
        split_inductor_compilations: Whether to split output files by
            frame_id/compile_id/attempt/compiled_autograd_id (tlparse style).
        kernel_compile_mapping: Optional mapping from kernel source path to
            CompileInfo, used to recover frame_id/compile_id when pt_info is
            missing.
        procedure_checks: List of procedure check configurations. None uses
            the bundled default checks.
        kernel_patterns: Normalized fnmatch patterns. When set, process only
            the complete hash/autotune-session closure selected by those names.

    Returns:
        Filter statistics when kernel_patterns is set; otherwise None.
    """
    if not file_paths:
        if kernel_patterns is None:
            return None
        return build_kernel_selection([], kernel_patterns).stats(0)

    if procedure_checks is None:
        procedure_checks = get_procedure_checks()

    # =====================================================
    # Pass 1: Pre-scan all input files to identify kernels needing fake comps
    # =====================================================
    selection = None
    if kernel_patterns is None:
        compilation_hashes, first_launch_by_hash = _prescan_for_fake_compilations_multi(
            file_paths
        )
    else:
        selection = build_kernel_selection(file_paths, kernel_patterns)
        compilation_hashes = selection.index.real_compilation_hashes
        first_launch_by_hash = selection.index.fake_compilation_seed_by_hash

    # Identify kernel hashes that need fake compilations
    kernels_needing_fake = set(first_launch_by_hash.keys()) - compilation_hashes
    if selection is not None:
        kernels_needing_fake.intersection_update(selection.selected_hashes)

    # Create fake compilations
    fake_compilations: List[Dict[str, Any]] = []
    for kernel_hash in kernels_needing_fake:
        launch_event = first_launch_by_hash[kernel_hash]
        fake_comp = _create_fake_compilation(launch_event, kernel_hash)
        fake_compilations.append(fake_comp)
        logger.info(
            f"[Fake Compilation] Created for kernel_hash={kernel_hash}, "
            f"name={fake_comp['payload']['metadata'].get('name')}"
        )

    # =====================================================
    # Pass 2: Cross-file shared state
    # =====================================================
    kernels_by_hash = defaultdict(
        lambda: {"compilation": None, "launches": [], "output_file": None}
    )
    autotune_sessions = defaultdict(
        lambda: {
            "compilations": [],
            "launch_group_hashes": set(),
            "benchmark_occurrence_ids": [],
            "winner_occurrence_ids": [],
            # Per-launch records so analysis can split one call-site session
            # into per-autotune-key sub-sessions. Each entry maps an
            # occurrence back to its launch group.
            "launch_occurrences": [],
            # One entry per AutotuneListener callback. A list (not a single
            # dict) because repeated invocations at the same call site with
            # different keys each emit their own result.
            "autotune_results": [],
        }
    )
    session_stacks: Dict[str, Any] = {}
    launch_by_group_hash: Dict[str, Dict[str, Any]] = {}
    next_occurrence_id: int = 0
    # Global launch index counter — replaces single-file line-number `i` so
    # launch indices stay unique across multiple input files.
    global_launch_index: int = 0

    # Use the first file's basename as the canonical "input name" for the
    # fallback `{name}_mapped.ndjson` output (only used when split is False
    # or pt_info has no frame_id).
    canonical_basename = os.path.basename(file_paths[0])
    is_canonical_compressed = canonical_basename.endswith(".bin.ndjson")
    file_name_without_extension = (
        canonical_basename[:-11]
        if is_canonical_compressed
        else os.path.splitext(canonical_basename)[0]
    )

    # Stage fake compilations (occurrence_id assigned AFTER real events)
    for fake_comp in fake_compilations:
        kernel_hash = fake_comp["payload"]["metadata"]["hash"]
        fname = _determine_output_fname(
            pt_info={},
            file_name_without_extension=file_name_without_extension,
            split_inductor_compilations=split_inductor_compilations,
            event=fake_comp,
            kernel_compile_mapping=kernel_compile_mapping,
        )
        output_file = os.path.join(output_dir, fname)
        kernels_by_hash[kernel_hash]["compilation"] = fake_comp
        kernels_by_hash[kernel_hash]["output_file"] = output_file
        stack = fake_comp.get("stack", [])
        session_id, user_stack = get_autotune_session_id(stack)
        if session_id:
            autotune_sessions[session_id]["compilations"].append(fake_comp)
            if user_stack and session_id not in session_stacks:
                session_stacks[session_id] = user_stack

    # Iterate over all input files in order
    for file_path in file_paths:
        with open_compressed_file(file_path) as f:
            for i, line in enumerate(f):
                logger.debug(f"Processing line {i + 1} in {file_path}")
                json_str = line.strip()
                if not json_str:
                    continue
                try:
                    parsed_json = loads(json_str)
                except JSONDecodeError:
                    logger.warning(
                        f"Failed to parse JSON on line {i + 1} in {file_path}"
                    )
                    continue

                event_type = parsed_json.get("event_type", None)
                payload = parsed_json.get("payload", {})

                if event_type == "compilation":
                    kernel_hash = payload.get("metadata", {}).get("hash")
                    if not kernel_hash:
                        continue
                    if (
                        selection is not None
                        and kernel_hash not in selection.selected_hashes
                    ):
                        continue

                    # Group autotune compilations by session_id (always, even
                    # when this hash already has a real compilation recorded —
                    # the per-PID autotune session metadata may differ).
                    stack = parsed_json.get("stack", [])
                    session_id, user_stack = get_autotune_session_id(stack)
                    if parsed_json.get("virtual_target") is not None:
                        session_id = None
                    if session_id:
                        autotune_sessions[session_id]["compilations"].append(
                            parsed_json
                        )
                        if user_stack and session_id not in session_stacks:
                            session_stacks[session_id] = user_stack

                    # Cross-PID dedup: if a real compilation with this hash
                    # was already recorded (from an earlier file), skip.
                    # First-wins matches the §7.6 semantics.
                    existing = (
                        kernels_by_hash[kernel_hash]["compilation"]
                        if kernel_hash in kernels_by_hash
                        else None
                    )
                    if existing is not None and not existing.get("is_fake"):
                        continue

                    fname = _determine_output_fname(
                        pt_info=payload.get("pt_info", {}),
                        file_name_without_extension=file_name_without_extension,
                        split_inductor_compilations=split_inductor_compilations,
                        event=parsed_json,
                        kernel_compile_mapping=kernel_compile_mapping,
                    )
                    output_file = os.path.join(output_dir, fname)
                    parsed_json["occurrence_id"] = next_occurrence_id
                    next_occurrence_id += 1
                    kernels_by_hash[kernel_hash]["compilation"] = parsed_json
                    kernels_by_hash[kernel_hash]["output_file"] = output_file

                elif event_type == "launch":
                    kernel_hash = parsed_json.get("compilation_metadata", {}).get(
                        "hash"
                    )

                    stack = parsed_json.get("stack", [])
                    session_id, user_stack = get_autotune_session_id(stack)
                    if parsed_json.get("virtual_target") is not None:
                        session_id = None
                    if selection is not None:
                        if kernel_hash:
                            if kernel_hash not in selection.selected_hashes:
                                continue
                        elif (
                            session_id is None
                            or session_id not in selection.selected_sessions
                        ):
                            continue

                    launch_group_hash = compute_launch_event_hash(parsed_json)
                    # Shrink after hashing, so group hashes stay byte-identical
                    # to what the same trace produced before this guard.
                    parsed_json = summarize_oversized_strings(parsed_json)
                    parsed_json["launch_group_hash"] = launch_group_hash

                    parsed_json["occurrence_id"] = next_occurrence_id
                    occurrence_id = next_occurrence_id
                    next_occurrence_id += 1

                    is_benchmark = _is_autotune_benchmark_launch(stack)

                    if session_id:
                        if is_benchmark:
                            parsed_json["autotune_launch_type"] = "benchmark"
                        else:
                            if autotune_sessions[session_id][
                                "benchmark_occurrence_ids"
                            ]:
                                parsed_json["autotune_launch_type"] = "winner"
                            else:
                                parsed_json["autotune_launch_type"] = "cached_winner"

                    launch_by_group_hash[launch_group_hash] = parsed_json

                    if session_id:
                        autotune_sessions[session_id]["launch_group_hashes"].add(
                            launch_group_hash
                        )
                        if user_stack and session_id not in session_stacks:
                            session_stacks[session_id] = user_stack
                        if is_benchmark:
                            autotune_sessions[session_id][
                                "benchmark_occurrence_ids"
                            ].append(occurrence_id)
                        else:
                            autotune_sessions[session_id][
                                "winner_occurrence_ids"
                            ].append(occurrence_id)
                        autotune_sessions[session_id]["launch_occurrences"].append(
                            {
                                "occurrence_id": occurrence_id,
                                "launch_group_hash": launch_group_hash,
                                "is_benchmark": is_benchmark,
                            }
                        )

                    if kernel_hash:
                        kernels_by_hash[kernel_hash]["launches"].append(
                            (parsed_json, global_launch_index)
                        )
                    global_launch_index += 1

                elif event_type == "autotune":
                    stack = parsed_json.get("stack", [])
                    session_id, user_stack = get_autotune_session_id(stack)
                    if parsed_json.get("virtual_target") is not None:
                        session_id = None
                    if selection is not None and (
                        session_id is None
                        or session_id not in selection.selected_sessions
                    ):
                        continue
                    if session_id:
                        autotune_sessions[session_id]["autotune_results"].append(
                            {
                                "best_config": parsed_json.get("best_config"),
                                "configs_timings": parsed_json.get("configs_timings"),
                                "duration": parsed_json.get("duration"),
                                "cache_hit": parsed_json.get("cache_hit"),
                                "cache_key": parsed_json.get("cache_key"),
                                "kernel_name": parsed_json.get("kernel_name"),
                                "autotune_key": parsed_json.get("autotune_key"),
                            }
                        )
                        if user_stack and session_id not in session_stacks:
                            session_stacks[session_id] = user_stack

    # =====================================================
    # Pass 3: Organize and write output (unchanged from original)
    # =====================================================
    ctx = AnalyzerContext(procedure_checks=procedure_checks)
    all_output_lines = defaultdict(list)
    for _kernel_hash, data in kernels_by_hash.items():
        compilation_data = data["compilation"]
        launches_with_indices = data["launches"]
        output_file = data["output_file"]

        if not output_file:
            logger.warning(f"No output file for kernel hash {_kernel_hash}, skipping.")
            continue

        if compilation_data:
            if compilation_data.get("is_fake"):
                compilation_data["occurrence_id"] = next_occurrence_id
                next_occurrence_id += 1

            compilation_json_str = dumps(compilation_data)
            processed_compilation_line = parse_single_trace_content(
                compilation_json_str
            )
            all_output_lines[output_file].append(processed_compilation_line)
            compilation_event = loads(processed_compilation_line)
        else:
            compilation_event = None

        for launch_event, _ in launches_with_indices:
            all_output_lines[output_file].append(dumps(launch_event) + "\n")

        if compilation_event:
            ir_analysis = _generate_ir_analysis(compilation_event, ctx)
            if ir_analysis:
                ir_analysis_event = {
                    "event_type": "ir_analysis",
                    "hash": _kernel_hash,
                    "ir_analysis": ir_analysis,
                }
                all_output_lines[output_file].append(dumps(ir_analysis_event) + "\n")

        if compilation_event and launches_with_indices:
            launch_ctx = AnalyzerContext(
                launches_with_indices=launches_with_indices,
            )
            launch_analysis = _generate_launch_analysis(compilation_event, launch_ctx)
            kernel_name = (
                compilation_event.get("payload", {}).get("metadata", {}).get("name")
            )
            # Each launch-level analyzer is emitted as its own event keyed by the
            # analyzer's result key (e.g. "roofline").
            for analyzer_name, result in launch_analysis.items():
                launch_event = {
                    "event_type": analyzer_name,
                    "hash": _kernel_hash,
                    "name": kernel_name,
                    analyzer_name: result,
                }
                launch_event["occurrence_id"] = next_occurrence_id
                next_occurrence_id += 1
                all_output_lines[output_file].append(dumps(launch_event) + "\n")

        if compilation_event and launches_with_indices:
            sames, diffs, launch_index_map = _generate_launch_diff(
                launches_with_indices
            )
            launch_diff_event = {
                "event_type": "launch_diff",
                "hash": _kernel_hash,
                "name": compilation_event.get("payload", {})
                .get("metadata", {})
                .get("name"),
                "total_launches": len(launches_with_indices),
                "launch_index_map": launch_index_map,
                "diffs": diffs,
                "sames": sames,
            }
            launch_diff_event["occurrence_id"] = next_occurrence_id
            next_occurrence_id += 1
            all_output_lines[output_file].append(dumps(launch_diff_event) + "\n")

    autotune_events_by_file = _generate_autotune_analysis_events(
        autotune_sessions,
        kernels_by_hash,
        session_stacks,
        launch_by_group_hash,
    )
    for output_file, events in autotune_events_by_file.items():
        for ev_str in events:
            ev = loads(ev_str)
            ev["occurrence_id"] = next_occurrence_id
            next_occurrence_id += 1
            all_output_lines[output_file].append(dumps(ev) + "\n")

    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    for output_file, final_lines in all_output_lines.items():
        with open(output_file, "w") as out:
            out.writelines(final_lines)

    if selection is None:
        return None
    emitted_kernel_group_count = sum(
        1 for data in kernels_by_hash.values() if data["output_file"]
    )
    return selection.stats(emitted_kernel_group_count)


def parse_single_file(
    file_path: str,
    output_dir: str = None,
    split_inductor_compilations: bool = True,
    kernel_compile_mapping: Optional[Dict[str, Any]] = None,
    procedure_checks: List[Dict[str, Any]] = None,
    kernel_patterns: Optional[KernelPatterns] = None,
) -> Optional[KernelFilterStats]:
    """
    Process a single trace file. Thin wrapper around parse_single_rank for
    backward compatibility — equivalent to a one-element batch.

    Args:
        file_path: Path to the trace file.
        output_dir: Directory for output files; defaults to file_path's dirname.
        split_inductor_compilations, kernel_compile_mapping, procedure_checks:
            same as parse_single_rank.
        kernel_patterns: Normalized fnmatch patterns; same as parse_single_rank.

    Returns:
        Filter statistics when kernel_patterns is set; otherwise None.

    Raises:
        RuntimeError: If kernel_patterns selects no emitted kernel group.
    """
    if output_dir is None:
        output_dir = os.path.dirname(file_path)
    stats = parse_single_rank(
        [file_path],
        output_dir,
        split_inductor_compilations=split_inductor_compilations,
        kernel_compile_mapping=kernel_compile_mapping,
        procedure_checks=procedure_checks,
        kernel_patterns=kernel_patterns,
    )
    if stats is not None and stats.emitted_kernel_group_count == 0:
        raise RuntimeError(format_kernel_filter_no_match(kernel_patterns, stats))
    return stats
