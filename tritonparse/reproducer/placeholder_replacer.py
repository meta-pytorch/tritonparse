#  Copyright (c) Meta Platforms, Inc. and affiliates.

from __future__ import annotations

import keyword
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol

from tritonparse._json_compat import dumps
from tritonparse.reproducer.function_extractor import (
    extract_autotune_config_params,
    extract_function_with_decorators,
    extract_kernel_autotune_configs,
    extract_utility_functions,
    is_constexpr_param,
    match_autotune_config,
)
from tritonparse.reproducer.ingestion.ndjson import ContextBundle
from tritonparse.reproducer.stub_generator import (
    _find_ir_override_file,
    generate_stub_source,
    get_constexpr_values,
)
from tritonparse.reproducer.templates.utils import (
    _disable_triton_autotune,
    get_function_source,
)
from tritonparse.reproducer.types import KernelImportMode
from tritonparse.reproducer.utils import (
    _generate_import_statements,
    _generate_invocation_snippet,
    _get_compile_params_for_invocation,
    _parse_kernel_signature,
    dedent_kernel_source,
    TRITON_COMPILE_PARAMS,
)
from tritonparse.tp_logger import logger

# Size threshold for embedded JSON warning (50KB)
EMBEDDED_JSON_SIZE_THRESHOLD = 50 * 1024

# Imports already provided by the hardcoded import block in _replace_kernel_import.
# Used to deduplicate imports discovered by MultiFileCallGraphAnalyzer.
_SKIP_IMPORTS = {
    "import triton",
    "import torch",
    "import numpy",
    "import numpy as np",
}

# Bare module names that are submodule references (e.g. triton.language) and
# not valid standalone imports.  Discovered imports like "import language" are
# filtered out using this set.
_SKIP_BARE_MODULES = {
    "triton",
    "language",
    "tl",
    "tlx",
    "torch",
    "numpy",
    "np",
    "extra",
    "math",
    "typing",
    "functools",
    "types",
}

# Base import lines injected into every reproducer.  Shared between
# _replace_kernel_import (which emits them) and the skip-sets above
# (which prevent duplicates from the analyzer).
_BASE_IMPORT_LINES = [
    "import torch",
    "import numpy as np",
    "import triton",
    "import triton.language as tl",
    "from typing import List, Tuple",
]

# Known additional imports that may be needed by kernel source code.
# Maps module reference patterns found in kernel source to their import statement.
_EXTRA_IMPORT_PATTERNS = [
    # Triton Language Extensions (warp specialization, TMA, etc.)
    ("tlx.", "import triton.language.extra.tlx as tlx"),
    ("tlx ", "import triton.language.extra.tlx as tlx"),
]


def _detect_extra_imports(source_code: str) -> list[str]:
    """Scan kernel source code for usage of modules that need extra imports.

    Detects patterns like ``tlx.async_task(...)`` and returns the corresponding
    import statement (e.g. ``import triton.language.extra.tlx as tlx``).
    Deduplicates so each import appears at most once.

    Args:
        source_code: Combined kernel + dependent function source code.

    Returns:
        List of unique import statement strings.
    """
    seen: set[str] = set()
    imports: list[str] = []
    for pattern, import_stmt in _EXTRA_IMPORT_PATTERNS:
        if pattern in source_code and import_stmt not in seen:
            seen.add(import_stmt)
            imports.append(import_stmt)
    return imports


class HandlerProtocol(Protocol):
    def __call__(
        self, code: str, context_bundle: ContextBundle, **kwargs: Any
    ) -> str: ...


class PlaceholderReplacer:
    """
    Base dispatcher for template placeholder replacement.

    Subclasses should register replacement handlers in their __init__ method
    by calling self.register(placeholder, handler_function).

    Each handler function should have the signature:
        handler(code: str, context_bundle: ContextBundle, **kwargs) -> str
    """

    def __init__(self):
        # Dictionary mapping placeholder strings to handler functions
        self.handlers: Dict[str, HandlerProtocol] = {}

    def register(self, placeholder: str, handler: HandlerProtocol):
        """
        Register a handler function for a specific placeholder.

        Args:
            placeholder: The placeholder string to replace (e.g., "{{JSON_FILE_NAME_PLACEHOLDER}}")
            handler: A callable that takes (code, context_bundle, **kwargs) and returns modified code
        """
        self.handlers[placeholder] = handler

    def replace(
        self, template_code: str, context_bundle: ContextBundle, **kwargs: Any
    ) -> str:
        """
        Replace all registered placeholders in the template code.

        Args:
            template_code: The template code containing placeholders
            context_bundle: Context information about the kernel
            **kwargs: Additional keyword arguments passed to handler functions

        Returns:
            The code with all placeholders replaced
        """
        code = template_code
        for handler in self.handlers.values():
            code = handler(code, context_bundle, **kwargs)
        return code


class DefaultPlaceholderReplacer(PlaceholderReplacer):
    """
    Default implementation of PlaceholderReplacer.

    Handles the following placeholders:
    - {{JSON_FILE_NAME_PLACEHOLDER}}: Replaced with the JSON file name
    - # {{KERNEL_SYSPATH_PLACEHOLDER}}: Replaced with sys.path setup code
    - # {{KERNEL_IMPORT_PLACEHOLDER}}: Replaced with kernel import statement
    - # {{KERNEL_INVOCATION_PLACEHOLDER}}: Replaced with kernel invocation code

    Args:
        preserve_autotune: If True, preserves @triton.autotune decorator behavior
            instead of disabling it. When enabled:
            1. Does NOT inject _disable_triton_autotune() function
            2. Re-extracts kernel WITH its @triton.autotune decorator from source
            3. Filters autotune-provided params from kernel invocation
            4. Places dependent functions before kernel (for config generators)
            This allows reproducers to re-autotune fresh, potentially finding
            better configurations for the given inputs. Default: False.
    """

    KERNEL_NAME_PLACEHOLDER = "{{KERNEL_NAME_PLACEHOLDER}}"
    JSON_FILE_NAME_PLACEHOLDER = "{{JSON_FILE_NAME_PLACEHOLDER}}"
    IR_OVERRIDE_SETUP_PLACEHOLDER = "# {{IR_OVERRIDE_SETUP_PLACEHOLDER}}"
    KERNEL_SYSPATH_PLACEHOLDER = "# {{KERNEL_SYSPATH_PLACEHOLDER}}"
    KERNEL_IMPORT_PLACEHOLDER = "# {{KERNEL_IMPORT_PLACEHOLDER}}"
    UTILITY_FUNCTIONS_PLACEHOLDER = "# {{UTILITY_FUNCTIONS_PLACEHOLDER}}"
    KERNEL_INVOCATION_PLACEHOLDER = "# {{KERNEL_INVOCATION_PLACEHOLDER}}"
    # New placeholders for embed-context mode
    CONTEXT_JSON_PLACEHOLDER = "# {{CONTEXT_JSON_PLACEHOLDER}}"
    COMPILATION_JSON_PLACEHOLDER = "# {{COMPILATION_JSON_PLACEHOLDER}}"
    LAUNCH_KERNEL_BODY_PLACEHOLDER = "# {{LAUNCH_KERNEL_BODY_PLACEHOLDER}}"
    # Placeholder for verbose args printing controlled by env var
    VERBOSE_ARGS_PRINT_PLACEHOLDER = "# {{VERBOSE_ARGS_PRINT_PLACEHOLDER}}"
    # Placeholder for reproducer metadata in docstring
    REPRODUCER_METADATA_PLACEHOLDER = "{{REPRODUCER_METADATA_PLACEHOLDER}}"
    # Placeholder for backend-specific synchronize call
    SYNC_CALL_PLACEHOLDER = "# {{SYNC_CALL_PLACEHOLDER}}"

    def __init__(self, preserve_autotune: bool = False):
        super().__init__()
        self.preserve_autotune = preserve_autotune
        # Register all default handlers
        self.register(self.JSON_FILE_NAME_PLACEHOLDER, self._replace_json_filename)
        self.register(
            self.IR_OVERRIDE_SETUP_PLACEHOLDER, self._replace_ir_override_setup
        )
        self.register(self.KERNEL_SYSPATH_PLACEHOLDER, self._replace_kernel_syspath)
        self.register(self.KERNEL_IMPORT_PLACEHOLDER, self._replace_kernel_import)
        self.register(
            self.UTILITY_FUNCTIONS_PLACEHOLDER, self._replace_utility_functions
        )
        self.register(
            self.KERNEL_INVOCATION_PLACEHOLDER, self._replace_kernel_invocation
        )
        self.register(self.KERNEL_NAME_PLACEHOLDER, self._replace_kernel_name)
        # Register new handlers for embed-context mode
        self.register(self.CONTEXT_JSON_PLACEHOLDER, self._replace_context_json)
        self.register(self.COMPILATION_JSON_PLACEHOLDER, self._replace_compilation_json)
        self.register(
            self.LAUNCH_KERNEL_BODY_PLACEHOLDER, self._replace_launch_kernel_body
        )
        self.register(
            self.VERBOSE_ARGS_PRINT_PLACEHOLDER, self._replace_verbose_args_print
        )
        # Register handler for reproducer metadata in docstring
        self.register(
            self.REPRODUCER_METADATA_PLACEHOLDER, self._replace_reproducer_metadata
        )
        # Register handler for backend-specific synchronize call
        self.register(self.SYNC_CALL_PLACEHOLDER, self._replace_sync_call)

    def _replace_kernel_name(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the kernel name placeholder."""
        kernel_name = context_bundle.kernel_info.function_name
        if not kernel_name:
            raise ValueError("Kernel function name is not available")
        return code.replace(self.KERNEL_NAME_PLACEHOLDER, kernel_name)

    def _replace_json_filename(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the JSON file name placeholder."""
        temp_json_path = kwargs.get("temp_json_path")
        if temp_json_path is None:
            raise ValueError("temp_json_path is required for JSON filename replacement")
        return code.replace(self.JSON_FILE_NAME_PLACEHOLDER, temp_json_path.name)

    def _replace_ir_override_setup(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the IR override setup placeholder."""
        return code.replace(self.IR_OVERRIDE_SETUP_PLACEHOLDER, "")

    def _replace_kernel_syspath(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the kernel sys.path placeholder."""
        kernel_import = kwargs.get("kernel_import", KernelImportMode.DEFAULT)

        if kernel_import == KernelImportMode.DEFAULT:
            sys_stmt, _ = _generate_import_statements(context_bundle.kernel_info)
            return code.replace(self.KERNEL_SYSPATH_PLACEHOLDER, sys_stmt)
        elif kernel_import == KernelImportMode.COPY:
            comment = (
                "# Kernel sys.path setup skipped - kernel source code embedded below"
            )
            return code.replace(self.KERNEL_SYSPATH_PLACEHOLDER, comment)
        elif kernel_import == KernelImportMode.OVERRIDE_TTIR:
            comment = "# Kernel sys.path setup skipped - using stub with IR override"
            return code.replace(self.KERNEL_SYSPATH_PLACEHOLDER, comment)
        else:
            raise ValueError(f"Unknown kernel_import mode: {kernel_import}")

    def _replace_kernel_import(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the kernel import placeholder.

        When preserve_autotune is enabled for COPY mode:
        - Does NOT inject _disable_triton_autotune() function
        - Re-extracts kernel WITH its @triton.autotune decorator from source
        - Adds a note that autotuning is enabled
        """
        kernel_import = kwargs.get("kernel_import", KernelImportMode.DEFAULT)

        if kernel_import == KernelImportMode.DEFAULT:
            replacement = self._render_default_kernel_import(context_bundle)
        elif kernel_import == KernelImportMode.COPY:
            replacement = self._render_copy_kernel_import(context_bundle)
        elif kernel_import == KernelImportMode.OVERRIDE_TTIR:
            replacement = self._render_override_ttir_import(code, context_bundle)
        else:
            raise ValueError(f"Unknown kernel_import mode: {kernel_import}")
        return code.replace(self.KERNEL_IMPORT_PLACEHOLDER, replacement)

    def _render_default_kernel_import(self, context_bundle: ContextBundle) -> str:
        _, import_statement = _generate_import_statements(context_bundle.kernel_info)
        return "\n".join(
            [import_statement, ""] + get_function_source(_disable_triton_autotune)
        )

    def _require_kernel_source(
        self, context_bundle: ContextBundle, mode: str
    ) -> tuple[str, str]:
        source_code = context_bundle.kernel_info.source_code
        func_name = context_bundle.kernel_info.function_name
        if not source_code or not source_code.strip():
            raise ValueError(f"Kernel source code is empty, cannot use {mode!r} mode")
        if not func_name:
            raise ValueError(f"Cannot determine kernel function name for {mode!r} mode")
        return source_code, func_name

    def _get_dependent_sources(
        self, context_bundle: ContextBundle
    ) -> Optional[DependentSourceResult]:
        return get_dependent_source_map(
            context_bundle.kernel_info.function_name,
            context_bundle.kernel_info.file_path,
            context_bundle.source_repo_dir,
        )

    def _append_dependent_sources(
        self, source_code: str, dep_result: Optional[DependentSourceResult]
    ) -> str:
        if dep_result is None:
            return source_code
        dependent_parts = list(dep_result.functions.values())
        dependent_parts.extend(dep_result.alias_bindings)
        if dependent_parts:
            source_code += (
                "\n\n# Dependent functions extracted from source file\n\n"
                + "\n\n".join(dependent_parts)
            )
            logger.debug("Appended dependent functions to kernel source code")
        return source_code

    def _append_preserved_autotune_dependencies(
        self,
        import_lines: list[str],
        dep_result: Optional[DependentSourceResult],
    ) -> None:
        if dep_result is None:
            return
        dependent_parts = list(dep_result.functions.values())
        dependent_parts.extend(dep_result.alias_bindings)
        if dependent_parts:
            import_lines.extend(["# Dependent functions for autotuning", ""])
            import_lines.extend(dependent_parts)
            import_lines.append("")

    def _render_copy_kernel_import(self, context_bundle: ContextBundle) -> str:
        source_code, func_name = self._require_kernel_source(context_bundle, "copy")
        dep_result = self._get_dependent_sources(context_bundle)
        if self.preserve_autotune:
            source_with_decorators = extract_function_with_decorators(
                context_bundle.kernel_info.file_path,
                func_name,
                context_bundle.source_repo_dir,
            )
            if source_with_decorators:
                source_code = dedent_kernel_source(source_with_decorators)
                logger.debug("Using kernel source with decorators for autotuning")
        else:
            source_code = self._append_dependent_sources(source_code, dep_result)

        import_lines = list(_BASE_IMPORT_LINES) + [""]
        extra_imports = _detect_extra_imports(source_code)
        if extra_imports:
            import_lines.extend(extra_imports + [""])
        used_global_lines = _render_used_globals(
            context_bundle.kernel_info.used_globals
        )
        if self.preserve_autotune:
            import_lines.extend(
                [
                    "# NOTE: Autotuning is ENABLED - kernel will autotune on first run",
                    "",
                ]
            )
            if dep_result and dep_result.import_statements:
                import_lines.extend(dep_result.import_statements)
                import_lines.append("")
            if used_global_lines:
                if import_lines and import_lines[-1] != "":
                    import_lines.append("")
                import_lines.extend(used_global_lines)
            self._append_preserved_autotune_dependencies(import_lines, dep_result)
        else:
            import_lines.extend(get_function_source(_disable_triton_autotune))
            if dep_result and dep_result.import_statements:
                import_lines.extend(["", *dep_result.import_statements, ""])
            if used_global_lines:
                if import_lines and import_lines[-1] != "":
                    import_lines.append("")
                import_lines.extend(used_global_lines)

        embedded_code = "\n".join(import_lines) + "\n" + source_code
        return (
            f"{embedded_code}\n\n# Use kernel function directly\n"
            f"imported_kernel_function = {func_name}"
        )

    def _render_override_ttir_import(
        self, code: str, context_bundle: ContextBundle
    ) -> str:
        source_code, func_name = self._require_kernel_source(
            context_bundle, "override-ttir"
        )
        config_parts = [f"kwargs={get_constexpr_values(context_bundle)!r}"]
        for param in TRITON_COMPILE_PARAMS:
            value = context_bundle.compile.get(param)
            if value is not None:
                config_parts.append(f"{param}={value!r}")
        config_parts.append("ir_override=_IR_OVERRIDE_FILE")

        import_lines = list(_BASE_IMPORT_LINES) + [""]
        extra_imports = _detect_extra_imports(source_code)
        if extra_imports:
            import_lines.extend(extra_imports + [""])
        import_lines.extend(
            ["import os", ""]
            + get_function_source(_find_ir_override_file, with_invocation=False)
            + [
                "",
                "# Find the best captured IR file for ir_override",
                "_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))",
                "_IR_DIR = os.path.join(_SCRIPT_DIR, 'captured_irs')",
                "_IR_OVERRIDE_FILE = _find_ir_override_file(_IR_DIR) if os.path.isdir(_IR_DIR) else None",
                "",
            ]
        )
        indent = self._placeholder_indent(code, self.KERNEL_IMPORT_PLACEHOLDER, "")
        inner = indent + "    "
        config_str = ", ".join(config_parts)
        import_lines.extend(
            [
                "# Stub kernel — body is replaced by captured IR via ir_override",
                generate_stub_source(func_name, source_code),
                "",
                f"{indent}if _IR_OVERRIDE_FILE:",
                f"{inner}{func_name} = triton.autotune(",
                f"{inner}    configs=[triton.Config({config_str})],",
                f"{inner}    key=[],",
                f"{inner})({func_name})",
                "",
                f"{indent}imported_kernel_function = {func_name}",
            ]
        )
        return "\n".join(import_lines)

    @staticmethod
    def _placeholder_indent(code: str, placeholder: str, default: str) -> str:
        return next(
            (
                line[: len(line) - len(line.lstrip())]
                for line in code.splitlines()
                if line.lstrip().startswith(placeholder)
            ),
            default,
        )

    def _replace_utility_functions(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the utility functions placeholder with extracted functions."""
        embed_context = kwargs.get("embed_context", False)
        utility_code = extract_utility_functions(embed_context=embed_context)
        code = code.replace(self.UTILITY_FUNCTIONS_PLACEHOLDER, utility_code)

        return code

    def _replace_kernel_invocation(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the kernel invocation placeholder.

        When preserve_autotune is enabled:
        - Does NOT pass compile params (num_warps, num_stages, etc.) - autotuner handles these
        - Does NOT pass params that autotune configs provide (BLOCK_SIZE_*, etc.)
        - Passes remaining constexpr params as keyword args to avoid positional conflicts

        Otherwise, passes all args plus compile params as usual.
        """
        kernel_import = kwargs.get("kernel_import", KernelImportMode.DEFAULT)
        source_code = context_bundle.kernel_info.source_code
        pos_args, kw_args = _parse_kernel_signature(source_code)

        if kernel_import == KernelImportMode.OVERRIDE_TTIR:
            invocation_snippet = self._render_override_invocation(
                code, context_bundle, pos_args, kw_args
            )
        elif self.preserve_autotune:
            invocation_snippet = self._render_preserved_autotune_invocation(
                context_bundle, source_code, pos_args, kw_args
            )
        else:
            invocation_snippet = self._render_standard_invocation(
                context_bundle, pos_args, kw_args
            )

        return code.replace(self.KERNEL_INVOCATION_PLACEHOLDER, invocation_snippet)

    def _render_override_invocation(
        self,
        code: str,
        context_bundle: ContextBundle,
        pos_args: list[str],
        kw_args: list[str],
    ) -> str:
        constexpr_vals = get_constexpr_values(context_bundle)
        override_kw_args = [
            arg for arg in pos_args + kw_args if arg not in constexpr_vals
        ]
        override_snippet = _generate_invocation_snippet([], override_kw_args, None)
        compile_params = _get_compile_params_for_invocation(
            context_bundle.compile, kw_args
        )
        fallback_snippet = _generate_invocation_snippet(
            pos_args, kw_args, compile_params
        )
        indent = self._placeholder_indent(
            code, self.KERNEL_INVOCATION_PLACEHOLDER, "    "
        )
        inner = indent + "    "
        return (
            f"if _IR_OVERRIDE_FILE:\n"
            f"{inner}{override_snippet}\n"
            f"{indent}else:\n"
            f"{inner}{fallback_snippet}"
        )

    def _find_autotune_config_params(
        self, context_bundle: ContextBundle, source_code: str
    ) -> set[str]:
        func_name = context_bundle.kernel_info.function_name
        full_source_code = extract_function_with_decorators(
            context_bundle.kernel_info.file_path,
            func_name,
            context_bundle.source_repo_dir,
        )
        full_source_code = dedent_kernel_source(full_source_code or source_code)
        dep_result = self._get_dependent_sources(context_bundle)
        if dep_result:
            full_source_code += "\n\n" + "\n\n".join(dep_result.functions.values())
        return extract_autotune_config_params(full_source_code)

    def _render_preserved_autotune_invocation(
        self,
        context_bundle: ContextBundle,
        source_code: str,
        pos_args: list[str],
        kw_args: list[str],
    ) -> str:
        config_params = self._find_autotune_config_params(context_bundle, source_code)
        if not config_params:
            logger.debug("No autotune config params found; injecting compile params")
            compile_params = _get_compile_params_for_invocation(
                context_bundle.compile, kw_args
            )
            return _generate_invocation_snippet(pos_args, kw_args, compile_params)

        filtered_pos_args = [arg for arg in pos_args if arg not in config_params]
        extra_kw_args = [
            arg for arg in filtered_pos_args if is_constexpr_param(arg, source_code)
        ]
        filtered_pos_args = [
            arg for arg in filtered_pos_args if arg not in extra_kw_args
        ]
        filtered_kw_args = [arg for arg in kw_args if arg not in config_params]
        extended_kw_args = kw_args + list(config_params & set(TRITON_COMPILE_PARAMS))
        remaining_compile_params = _get_compile_params_for_invocation(
            context_bundle.compile, extended_kw_args
        )
        return self._generate_autotune_invocation_snippet(
            filtered_pos_args,
            extra_kw_args + filtered_kw_args,
            remaining_compile_params,
        )

    @staticmethod
    def _resolve_source_path(context_bundle: ContextBundle) -> Path:
        source_path = Path(context_bundle.kernel_info.file_path)
        source_repo_dir = context_bundle.source_repo_dir
        if source_path.exists() or not source_repo_dir:
            return source_path
        source_repo_path = Path(source_repo_dir)
        if not source_repo_path.exists():
            return source_path
        for index in range(1, len(source_path.parts)):
            candidate = source_repo_path / Path("/".join(source_path.parts[index:]))
            if candidate.exists():
                return candidate
        return source_path

    def _render_standard_invocation(
        self,
        context_bundle: ContextBundle,
        pos_args: list[str],
        kw_args: list[str],
    ) -> str:
        effective_compile = dict(context_bundle.compile)
        source_path = self._resolve_source_path(context_bundle)
        if source_path.exists():
            try:
                configs = extract_kernel_autotune_configs(
                    source_path.read_text(), context_bundle.kernel_info.function_name
                )
                override = (
                    match_autotune_config(configs, context_bundle.args)
                    if configs
                    else None
                )
                if override:
                    effective_compile.update(
                        {
                            param: override[param]
                            for param in TRITON_COMPILE_PARAMS
                            if param in override
                        }
                    )
                    logger.debug(
                        "Overrode compile params from triton.Config: %s", override
                    )
            except Exception:
                logger.debug(
                    "Failed to extract autotune configs from source", exc_info=True
                )
        compile_params = _get_compile_params_for_invocation(effective_compile, kw_args)
        return _generate_invocation_snippet(pos_args, kw_args, compile_params)

    def _generate_autotune_invocation_snippet(
        self,
        positional_args: List[str],
        keyword_args: List[str],
        compile_params: Optional[List[str]] = None,
    ) -> str:
        """Generate kernel invocation snippet for autotuned kernels.

        Unlike the default generator, this only includes compile params that are
        NOT handled by the autotuner, and passes non-autotune constexpr params
        as keyword arguments to avoid positional conflicts.
        """
        pos_args_str = ", ".join([f'args_dict["{arg}"]' for arg in positional_args])
        kw_args_str = ", ".join([f'{arg}=args_dict["{arg}"]' for arg in keyword_args])

        all_args = []
        if pos_args_str:
            all_args.append(pos_args_str)
        if kw_args_str:
            all_args.append(kw_args_str)

        # Add compile params that are not handled by autotuner
        if compile_params:
            all_args.append(", ".join(compile_params))

        return f"imported_kernel_function[tuple(grid)]({', '.join(all_args)})"

    def _replace_context_json(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the context JSON placeholder with embedded JSON or empty string."""
        embed_context = kwargs.get("embed_context", False)

        if not embed_context:
            return code.replace(self.CONTEXT_JSON_PLACEHOLDER, "")

        # Serialize launch event to JSON
        json_str = dumps(
            context_bundle.raw_launch_event,
            indent=True,
        )

        # Warn if blob_path detected (external tensor dependencies)
        self._warn_if_blob_path_present(context_bundle.raw_launch_event)

        # Warn if size exceeds threshold
        if len(json_str) > EMBEDDED_JSON_SIZE_THRESHOLD:
            logger.warning(
                f"Embedded JSON is large ({len(json_str) // 1024}KB). "
                "Consider using file mode for better readability."
            )

        # Use raw triple-quoted string to minimize escaping issues
        embedded = f'CONTEXT_JSON = r"""\n{json_str}\n"""'
        return code.replace(self.CONTEXT_JSON_PLACEHOLDER, embedded)

    def _replace_compilation_json(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace compilation JSON placeholder (only for OVERRIDE_TTIR mode)."""
        embed_context = kwargs.get("embed_context", False)
        kernel_import = kwargs.get("kernel_import", KernelImportMode.DEFAULT)

        # Only embed compilation JSON for OVERRIDE_TTIR mode with embedding enabled
        if not embed_context or kernel_import != KernelImportMode.OVERRIDE_TTIR:
            return code.replace(self.COMPILATION_JSON_PLACEHOLDER, "")

        json_str = dumps(
            context_bundle.raw_comp_event,
            indent=True,
        )
        embedded = f'COMPILATION_JSON = r"""\n{json_str}\n"""'
        return code.replace(self.COMPILATION_JSON_PLACEHOLDER, embedded)

    def _replace_launch_kernel_body(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace launch kernel body with file-based or embedded loading logic."""
        embed_context = kwargs.get("embed_context", False)
        temp_json_path = kwargs.get("temp_json_path")

        body_lines: list[str] = []

        # Inject triton.set_allocator when the kernel requires scratch memory.
        # Kernels compiled with global_scratch_size > 0 need a custom allocator;
        # without one the kernel launch will fail or hang.
        global_scratch_size = context_bundle.compile.get("global_scratch_size")
        if global_scratch_size and int(global_scratch_size) > 0:
            device_prefix = kwargs.get("pytorch_module")
            body_lines.extend(
                [
                    f"# This kernel requires scratch memory (global_scratch_size={global_scratch_size}).",
                    "# A default allocator is provided below. If the kernel hangs or produces",
                    "# incorrect results, replace this with the allocator from the original application.",
                    "def _alloc_fn(size: int, align: int, stream):",
                    f"    return torch.empty(size, dtype=torch.int8, device='{device_prefix}')",
                    "triton.set_allocator(_alloc_fn)",
                    "",
                ]
            )

        if embed_context:
            # Embedded mode: parse JSON string directly
            body_lines.extend(
                [
                    "data = json.loads(CONTEXT_JSON)",
                    "grid, args_dict = create_args_from_json(data)",
                ]
            )
        else:
            # File mode: load from external JSON file
            json_filename = (
                temp_json_path.name if temp_json_path else "repro_context.json"
            )
            body_lines.extend(
                [
                    "script_dir = Path(__file__).resolve().parent",
                    f'json_file = script_dir / "{json_filename}"',
                    "grid, args_dict = create_args_from_json_file(str(json_file))",
                ]
            )

        body = "\n    ".join(body_lines)
        return code.replace(self.LAUNCH_KERNEL_BODY_PLACEHOLDER, body)

    def _replace_verbose_args_print(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the verbose args print placeholder with env-var-controlled printing.

        The generated code only prints kernel arguments and grid info when the
        environment variable TRITONPARSE_REPRODUCE_VERBOSE=1 is set.
        """
        verbose_lines = [
            'if os.environ.get("TRITONPARSE_REPRODUCE_VERBOSE", "0") == "1":',
            '    print("Generated kernel arguments dictionary:")',
            "    for name, arg in args_dict.items():",
            "        if isinstance(arg, torch.Tensor):",
            '            print(f"  {name}: Tensor: {arg.shape} {arg.dtype} stride: {arg.stride()}, is_contiguous: {arg.is_contiguous()}")',
            "        else:",
            '            print(f"  {name}: {arg}")',
            '    print(f"Grid: {grid}")',
        ]
        verbose_code = "\n    ".join(verbose_lines)
        return code.replace(self.VERBOSE_ARGS_PRINT_PLACEHOLDER, verbose_code)

    def _warn_if_blob_path_present(self, raw_launch_event: dict) -> None:
        """Warn if any tensor argument has blob_path (external dependency)."""
        extracted_args = raw_launch_event.get("extracted_args", {})
        blob_args = [
            name
            for name, info in extracted_args.items()
            if isinstance(info, dict) and info.get("blob_path")
        ]
        if blob_args:
            logger.warning(
                f"The following tensor arguments have external blob_path dependencies: "
                f"{blob_args}. The embedded reproducer will NOT be fully standalone."
            )

    def _replace_reproducer_metadata(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the reproducer metadata placeholder with generation info."""
        from datetime import datetime

        input_path = kwargs.get("input_path", "unknown")
        line_index = kwargs.get("line_index", "unknown")
        template = kwargs.get("template", "example")
        kernel_name = context_bundle.kernel_info.function_name
        generated_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        metadata = f"""Kernel: {kernel_name}
Source NDJSON: {input_path}
Line Index: {line_index}  (use --line {line_index} to regenerate)
Template: {template}
Generated: {generated_time}

To regenerate this reproducer:
    python -m tritonparse reproduce <ndjson_file> --line {line_index} --out-dir <output_dir>"""

        return code.replace(self.REPRODUCER_METADATA_PLACEHOLDER, metadata)

    def _replace_sync_call(
        self, code: str, context_bundle: ContextBundle, **kwargs
    ) -> str:
        """Replace the sync call placeholder with backend-appropriate synchronize."""
        pytorch_module = kwargs.get("pytorch_module")
        sync_call = f"torch.{pytorch_module}.synchronize()"
        return code.replace(self.SYNC_CALL_PLACEHOLDER, sync_call)


def _format_global_value_literal(
    value: Any, type_hint: Optional[str] = None
) -> Optional[str]:
    """Format a captured kernel-global value as a Python literal.

    Returns None for values that cannot be represented. Non-finite floats
    become `float(...)` calls: their `repr` (`inf`, `nan`) names nothing in
    the generated reproducer. Scalar subclasses (e.g. IntEnum, StrEnum,
    np.float64) are normalized to plain Python builtins before formatting.
    """
    if type_hint == "float" and isinstance(value, str):
        return f"float({value!r})" if value in ("inf", "-inf", "nan") else None
    if value is None:
        return "None"
    if isinstance(value, bool):
        return repr(bool(value))
    if isinstance(value, int):
        return repr(int(value))
    if isinstance(value, float):
        fval = float(value)
        if math.isnan(fval):
            return "float('nan')"
        if math.isinf(fval):
            return "float('inf')" if fval > 0 else "float('-inf')"
        return repr(fval)
    if isinstance(value, str):
        return repr(str(value))
    return None


def _used_global_assignment(name: str, raw: Any) -> Optional[str]:
    """Render one captured kernel global as a `tl.constexpr` assignment.

    Returns None when the name is not a valid Python identifier or the
    captured value cannot be represented. All captured globals (both
    originally `tl.constexpr` and plain scalars, as well as legacy bare
    values) are wrapped in `tl.constexpr(...)` so the standalone reproducer
    compiles even when `TRITON_ALLOW_NON_CONSTEXPR_GLOBALS` is disabled
    (e.g. OSS Triton).
    """
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        return None
    if isinstance(raw, dict) and "value" in raw:
        literal = _format_global_value_literal(raw["value"], raw.get("type"))
    else:
        literal = _format_global_value_literal(raw)
    if literal is None:
        return None
    return f"{name} = tl.constexpr({literal})"


def _render_used_globals(used_globals: Optional[Dict[str, Any]]) -> list[str]:
    """Render module-level constant assignments for captured kernel globals."""
    if not used_globals:
        return []
    assignments: list[str] = []
    for var_name in sorted(used_globals):
        assignment = _used_global_assignment(var_name, used_globals[var_name])
        if assignment is not None:
            assignments.append(assignment)
    if not assignments:
        return []
    return ["# Module-level constants used by the kernel", *assignments, ""]


@dataclass
class DependentSourceResult:
    """Result of dependent function extraction, including functions and their imports."""

    functions: Dict[str, str]  # qualified_name -> source_code
    import_statements: List[str]  # formatted import statements needed by dependencies
    # "local = original" bindings for names imported under an alias that are now
    # embedded as function definitions; rendered AFTER the embedded defs.
    alias_bindings: List[str] = field(default_factory=list)


def _render_dependent_imports(
    imports: List[Any],
    embedded_names: set[str],
) -> tuple[List[str], List[str]]:
    """Render import statements for extracted dependencies.

    Names that are now embedded as function definitions are excluded from the
    imports (the embedded ``def`` replaces them). For a name imported under an
    alias (``from x import foo as bar``) that is embedded, we emit a
    ``bar = foo`` binding instead of keeping the import, so the local name the
    extracted code calls is still defined without importing the (often
    unavailable) internal module.

    Returns a tuple of (import_statements, alias_bindings); alias_bindings must
    be rendered AFTER the embedded function definitions.
    """
    import_stmts: List[str] = []
    alias_bindings: List[str] = []
    for imp in imports:
        if imp.import_type == "from_import":
            # aliases maps {local_name: original_name}; invert for lookup.
            orig_to_local = {orig: local for local, orig in imp.aliases.items()}
            kept_names: List[str] = []
            for name in imp.names:  # names hold the original imported names
                if name in embedded_names:
                    local = orig_to_local.get(name)
                    if local and local != name:
                        alias_bindings.append(f"{local} = {name}")
                    # Non-aliased embedded names are covered by the embedded def.
                    continue
                kept_names.append(name)
            if not kept_names:
                continue
            stmt = f"from {imp.module} import {', '.join(kept_names)}"
        else:
            stmt = f"import {imp.names[0]}" if imp.names else f"import {imp.module}"
        # Skip duplicate or already-covered imports.
        if stmt in import_stmts or stmt in _SKIP_IMPORTS:
            continue
        # Skip bare module names that are submodule references.
        if imp.import_type == "import":
            module = imp.names[0] if imp.names else imp.module
            if module in _SKIP_BARE_MODULES:
                continue
        import_stmts.append(stmt)
    return import_stmts, alias_bindings


def get_dependent_source_map(
    function_name: str,
    file_path: str,
    source_repo_dir: Optional[str] = None,
) -> Optional[DependentSourceResult]:
    """
    Extract dependent functions and their required imports.

    Returns:
        DependentSourceResult with functions and their import statements,
        or None if extraction fails.
    """
    from pathlib import Path

    source_path = Path(file_path).resolve()
    if not source_path.exists() and source_repo_dir:
        source_path = _map_file_path_to_source_repo(file_path, source_repo_dir)
    if not source_path or not source_path.exists():
        return None

    try:
        # Use MultiFileCallGraphAnalyzer for multi-file analysis
        from tritonparse.reproducer.multi_file_analyzer import (
            MultiFileCallGraphAnalyzer,
        )

        analyzer = MultiFileCallGraphAnalyzer(
            entry_file=str(source_path),
            entry_function=function_name,
        )
        result = analyzer.analyze()

        logger.info(
            f"Extracted {result.stats.total_functions_found} dependent functions "
            f"from {result.stats.total_files_analyzed} files with "
            f"{result.stats.total_imports} imports"
        )

        # Print dependent functions' short names
        logger.info("\nDependent functions (short names):")
        for func_name in sorted(result.function_short_names.keys()):
            short_name = result.function_short_names[func_name]
            logger.info(
                "  - %s. %s", short_name, result.functions[func_name].splitlines()[0]
            )

        entry_source_path = source_path.resolve()
        dependent_functions = {
            qualified_name: dedent_kernel_source(source)
            for qualified_name, source in result.functions.items()
            if not (
                result.function_short_names[qualified_name] == function_name
                and Path(result.function_locations[qualified_name]).resolve()
                == entry_source_path
            )
        }

        # Names that were extracted and embedded as function definitions must
        # not also be imported: the original import often targets an internal
        # module that is unavailable in the standalone reproducer, so keeping it
        # would break execution (and duplicate/shadow the embedded definition).
        embedded_names = {
            result.function_short_names[qualified_name]
            for qualified_name in dependent_functions
        }
        embedded_names.add(function_name)
        import_stmts, alias_bindings = _render_dependent_imports(
            result.imports, embedded_names
        )

        return DependentSourceResult(
            functions=dependent_functions,
            import_statements=import_stmts,
            alias_bindings=alias_bindings,
        )

    except Exception as e:
        # If AST analysis fails, continue without dependent functions
        logger.warning(f"Failed to extract dependent functions: {e}", exc_info=True)
        return None


def _map_file_path_to_source_repo(
    file_path: str, source_repo_dir: str
) -> Optional[Path]:
    """
    Try to map the given file path to a path in fbsource.

    Returns:
        The mapped file path in fbsource, or None if mapping fails.
    """

    source_repo_path = Path(source_repo_dir)
    if not source_repo_path.exists():
        logger.warning(f"Source repo dir {source_repo_dir} does not exist")
        return None

    prod_file_path = Path(file_path)
    for i in range(1, len(prod_file_path.parts)):
        new_path = source_repo_path / Path("/".join(prod_file_path.parts[i:]))
        if new_path.exists():
            logger.info(f"Map file_path: {file_path} to {new_path}")
            return new_path
    return None
