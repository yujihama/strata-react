"""Constant-Prefix 3-Tool Kernel ABI for STRATA-ReAct (Pillar II).

Solves the Tool-Schema Bloat vs. KV-Cache Invalidation Paradox by exposing a
strictly byte-invariant 3-tool surface (`execute_eag`, `inspect_handle`,
`delegate_wave`) regardless of how many domain or MCP tools are registered.
Underlying tool signatures are compiled into a compact, deterministic index
suitable for immutable Tier 0, while full JSON schemas are serialized into a
catalog payload intended for out-of-context storage under `$h_tool_catalog`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
import hashlib
import inspect
import json
import re
from typing import Any, Literal, get_args, get_origin, get_type_hints

from langchain_core.tools import BaseTool, StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, ConfigDict, Field

_UNSET: Any = object()
_WHITESPACE_RE = re.compile(r"\s+")
_PAREN_OPTIONS_RE = re.compile(r"\(([^()\n]{2,64})\)")
_COLON_OPTIONS_RE = re.compile(r":\s*([^.;\n()]{3,64})(?:[.;\n()]|$)")
_OPTION_SPLIT_RE = re.compile(r"\s*,\s*(?:or\s+)?|\s+or\s+|\s*\|\s*")
_OPTION_TOKEN_RE = re.compile(r"^[A-Za-z0-9_./:-]{1,16}$")

EXECUTE_EAG_NAME = "execute_eag"
EXECUTE_EAG_DESCRIPTION = (
    "Execute a parallel DAG of domain tools and zero-token data-plane ops; "
    "returns compact symbolic handle digests."
)

INSPECT_HANDLE_NAME = "inspect_handle"
INSPECT_HANDLE_DESCRIPTION = (
    "Surgically inspect a symbolic handle (including '$h_tool_catalog') "
    "using an optional query and bounded slice."
)

DELEGATE_WAVE_NAME = "delegate_wave"
DELEGATE_WAVE_DESCRIPTION = (
    "Spawn parallel prefix-sharing subagents and return structured contract "
    "envelopes with symbolic handle digests."
)

_JSON_TYPE_ABBREV: dict[str, str] = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
    "null": "null",
}

_PY_TYPE_ABBREV: dict[str, str] = {
    "str": "str",
    "int": "int",
    "float": "float",
    "bool": "bool",
    "list": "list",
    "dict": "dict",
    "tuple": "list",
    "set": "list",
    "NoneType": "null",
    "Any": "any",
}


class ExecuteEAGInput(BaseModel):
    """Static Pydantic schema for `execute_eag`."""

    model_config = ConfigDict()

    nodes: list[dict[str, Any]] = Field(
        ...,
        description=(
            "DAG nodes with node_id, op, args, depends_on, guards, and "
            "optional speculative flag."
        ),
    )
    goal_note: str = Field(
        default="",
        description="Active plan or next objective recorded with zero extra LLM turns.",
    )
    fold_epoch_on_success: bool = Field(
        default=False,
        description="Request an append-only Epoch Fold into Tier 1 if the wave succeeds.",
    )
    completed_subgoal: str = Field(
        default="",
        description="Subgoal completed by this wave, recorded with zero extra LLM turns.",
    )


class InspectHandleInput(BaseModel):
    """Static Pydantic schema for `inspect_handle`."""

    model_config = ConfigDict()

    handle_id: str = Field(
        ...,
        description="Symbolic handle ID (e.g. '$h1' or '$h_tool_catalog').",
    )
    query: str = Field(
        default="",
        description="Optional substring, regex, or dotted JSON path filter.",
    )
    start: int = Field(
        default=0,
        ge=0,
        description="Zero-based start offset for line or item slicing.",
    )
    limit: int = Field(
        default=30,
        ge=1,
        le=500,
        description="Maximum number of lines or items to return.",
    )


class DelegateWaveInput(BaseModel):
    """Static Pydantic schema for `delegate_wave`."""

    model_config = ConfigDict()

    tasks: list[dict[str, Any]] = Field(
        ...,
        description=(
            "Subagent task specs with task_id, role, objective, input_handles, "
            "max_turns, and optional hedge_group."
        ),
    )
    synthesis_mode: Literal["handles", "digest", "hybrid"] = Field(
        default="handles",
        description="Return format for child outputs: 'handles', 'digest', or 'hybrid'.",
    )


@dataclass(frozen=True)
class TurnProgressEntry:
    """Single zero-turn progress record extracted from tool-call metadata."""

    step: int
    goal_note: str
    completed_subgoal: str


class TodoTracker:
    """Zero-turn progress tracker replacing dedicated todo-management LLM turns.

    Captures `goal_note` and `completed_subgoal` directly from `execute_eag`
    arguments instead of invoking separate `write_todos` / `read_todos` turns.
    """

    def __init__(self) -> None:
        self.current_goal: str = ""
        self.completed_subgoals: list[str] = []
        self.history: list[TurnProgressEntry] = []
        self._step: int = 0

    @property
    def step_count(self) -> int:
        return self._step

    def record(
        self,
        goal_note: str = "",
        completed_subgoal: str = "",
    ) -> TurnProgressEntry | None:
        """Record non-empty progress metadata from a tool invocation."""
        clean_goal = _normalize_single_line(goal_note)
        clean_done = _normalize_single_line(completed_subgoal)
        if not clean_goal and not clean_done:
            return None

        self._step += 1
        if clean_goal:
            self.current_goal = clean_goal
        if clean_done and clean_done not in self.completed_subgoals:
            self.completed_subgoals.append(clean_done)

        entry = TurnProgressEntry(
            step=self._step,
            goal_note=clean_goal,
            completed_subgoal=clean_done,
        )
        self.history.append(entry)
        return entry

    def summary(self) -> str:
        """Render a compact one-line progress summary."""
        parts: list[str] = []
        if self.current_goal:
            parts.append(f"goal={self.current_goal}")
        if self.completed_subgoals:
            done_text = ", ".join(self.completed_subgoals)
            parts.append(f"done=[{done_text}]")
        return "; ".join(parts) if parts else "idle"

    def reset(self) -> None:
        """Clear all tracked progress state."""
        self.current_goal = ""
        self.completed_subgoals.clear()
        self.history.clear()
        self._step = 0


def _normalize_single_line(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _truncate_text(text: str, max_chars: int) -> str:
    normalized = _normalize_single_line(text)
    if max_chars <= 0:
        return ""
    if len(normalized) <= max_chars:
        return normalized
    if max_chars <= 3:
        return normalized[:max_chars]
    return normalized[: max_chars - 3].rstrip() + "..."


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _format_json_schema_type(prop_schema: Mapping[str, Any]) -> str:
    if "anyOf" in prop_schema and isinstance(prop_schema["anyOf"], list):
        non_null = [
            item
            for item in prop_schema["anyOf"]
            if isinstance(item, Mapping) and item.get("type") != "null"
        ]
        if len(non_null) == 1:
            return _format_json_schema_type(non_null[0])
        if non_null:
            parts = [_format_json_schema_type(item) for item in non_null[:2]]
            return "|".join(parts)
    if "enum" in prop_schema:
        return "str" if all(isinstance(v, str) for v in prop_schema["enum"]) else "enum"
    raw_type = prop_schema.get("type")
    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if t != "null"]
        if non_null_types:
            return _JSON_TYPE_ABBREV.get(str(non_null_types[0]), str(non_null_types[0]))
    if isinstance(raw_type, str):
        return _JSON_TYPE_ABBREV.get(raw_type, raw_type)
    if "properties" in prop_schema:
        return "dict"
    if "items" in prop_schema:
        return "list"
    return "any"


def _format_py_annotation(annotation: Any) -> str:
    if annotation is inspect.Signature.empty or annotation is Any:
        return "any"
    origin = get_origin(annotation)
    if origin is not None:
        args = get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        if origin in (list, tuple, set):
            return "list"
        if origin is dict:
            return "dict"
        if origin is Literal:
            return "str" if all(isinstance(v, str) for v in args) else "enum"
        if len(non_none) == 1:
            return _format_py_annotation(non_none[0])
        if non_none:
            return _format_py_annotation(non_none[0])
    if isinstance(annotation, type):
        return _PY_TYPE_ABBREV.get(annotation.__name__, annotation.__name__.lower())
    text = str(annotation).replace("typing.", "")
    return _PY_TYPE_ABBREV.get(text, text.lower() if len(text) <= 10 else "any")


def _extract_schema_from_basetool(tool: BaseTool) -> dict[str, Any]:
    args_schema = getattr(tool, "args_schema", None)
    if args_schema is not None:
        if isinstance(args_schema, Mapping):
            return dict(args_schema)
        if hasattr(args_schema, "model_json_schema"):
            return dict(args_schema.model_json_schema())
        if hasattr(args_schema, "schema"):
            return dict(args_schema.schema())

    # Fallback to LangChain's derived `tool.args` mapping.
    properties: dict[str, Any] = {}
    required: list[str] = []
    tool_args = getattr(tool, "args", {}) or {}
    for arg_name, arg_meta in tool_args.items():
        if isinstance(arg_meta, Mapping):
            properties[arg_name] = dict(arg_meta)
            if "default" not in arg_meta:
                required.append(arg_name)
        else:
            properties[arg_name] = {"type": "string"}
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = sorted(required)
    return schema


def _py_type_to_json_schema(annotation: Any) -> dict[str, Any]:
    if annotation is inspect.Signature.empty or annotation is Any:
        return {}
    origin = get_origin(annotation)
    if origin is not None:
        args = get_args(annotation)
        non_none = [a for a in args if a is not type(None)]
        if origin in (list, tuple, set):
            item_schema = _py_type_to_json_schema(non_none[0]) if non_none else {}
            return {"type": "array", "items": item_schema} if item_schema else {"type": "array"}
        if origin is dict:
            return {"type": "object"}
        if origin is Literal:
            return {"enum": list(args)}
        if len(non_none) == 1:
            return _py_type_to_json_schema(non_none[0])
    mapping = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
    }
    json_type = mapping.get(annotation)
    if json_type is not None:
        return {"type": json_type}
    return {}


def _extract_schema_from_callable(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    properties: dict[str, Any] = {}
    required: list[str] = []
    for param_name, param in sig.parameters.items():
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        annotation = hints.get(param_name, param.annotation)
        prop_schema = _py_type_to_json_schema(annotation)
        if not prop_schema:
            prop_schema = {"type": "string"} if param.annotation is str else {}
        if param.default is not inspect.Parameter.empty:
            try:
                json.dumps(param.default)
                prop_schema["default"] = param.default
            except TypeError:
                pass
        else:
            required.append(param_name)
        properties[param_name] = prop_schema

    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _extract_tool_spec(name: str, tool: Any) -> dict[str, Any]:
    if isinstance(tool, BaseTool):
        tool_name = name or tool.name
        description = tool.description or ""
        parameters = _extract_schema_from_basetool(tool)
        return {
            "name": tool_name,
            "description": description,
            "parameters": parameters,
            "return_hint": "handle",
        }
    if callable(tool):
        tool_name = name or getattr(tool, "__name__", tool.__class__.__name__)
        description = inspect.getdoc(tool) or ""
        parameters = _extract_schema_from_callable(tool)
        return {
            "name": tool_name,
            "description": description,
            "parameters": parameters,
            "return_hint": "handle",
        }
    raise TypeError(f"Unsupported tool object for {name!r}: {type(tool)!r}")


def _parse_literal_options(raw: str) -> list[str] | None:
    cleaned = raw.strip()
    if not cleaned:
        return None
    lower = cleaned.lower()
    if lower.startswith(("e.g.", "eg ", "i.e.", "ie ", "default")):
        return None
    parts = [p.strip().strip("'\"") for p in _OPTION_SPLIT_RE.split(cleaned) if p.strip()]
    if not (2 <= len(parts) <= 5):
        return None
    if any(not _OPTION_TOKEN_RE.match(part) for part in parts):
        return None
    dedup = list(dict.fromkeys(parts))
    return dedup if len(dedup) >= 2 else None


def _extract_param_enum_values(prop_schema: Mapping[str, Any], short_type: str) -> list[str] | None:
    if short_type in ("bool", "list", "dict"):
        return None
    enum_vals = prop_schema.get("enum")
    if enum_vals is None and isinstance(prop_schema.get("anyOf"), list):
        for item in prop_schema["anyOf"]:
            if isinstance(item, Mapping) and isinstance(item.get("enum"), list):
                enum_vals = item["enum"]
                break
    if isinstance(enum_vals, list) and 1 <= len(enum_vals) <= 5:
        if all(isinstance(v, (str, int, float, bool)) for v in enum_vals):
            strs = [str(v) for v in enum_vals]
            if all(s and len(s) <= 16 and not any(ch.isspace() for ch in s) for s in strs):
                return strs
    desc = str(prop_schema.get("description") or "")
    if not desc:
        return None
    for pattern in (_PAREN_OPTIONS_RE, _COLON_OPTIONS_RE):
        for match in pattern.finditer(desc):
            opts = _parse_literal_options(match.group(1))
            if opts is not None:
                return opts
    return None


def _format_compact_default(value: Any) -> str | None:
    if isinstance(value, bool):
        formatted = "True" if value else "False"
    elif isinstance(value, str):
        formatted = f'"{value}"'
    elif isinstance(value, (int, float)):
        formatted = repr(value)
    else:
        return None
    return formatted if len(formatted) <= 10 else None


def _format_compact_signature(
    spec: Mapping[str, Any],
    max_desc_chars: int,
    *,
    include_constraints: bool = False,
) -> str:
    name = str(spec["name"])
    params = spec.get("parameters") or {}
    properties = params.get("properties") or {}
    required = set(params.get("required") or [])

    arg_parts: list[str] = []
    for arg_name in sorted(properties.keys()):
        prop_schema = properties[arg_name]
        if isinstance(prop_schema, Mapping):
            short_type = _format_json_schema_type(prop_schema)
            if include_constraints:
                enum_vals = _extract_param_enum_values(prop_schema, short_type)
                if enum_vals:
                    short_type = f"{short_type}[{'|'.join(enum_vals)}]"
        else:
            short_type = "any"

        if arg_name in required:
            suffix = ""
        elif include_constraints and isinstance(prop_schema, Mapping) and "default" in prop_schema:
            default_str = _format_compact_default(prop_schema["default"])
            suffix = f"={default_str}" if default_str is not None else "?"
        else:
            suffix = "?"
        arg_parts.append(f"{arg_name}:{short_type}{suffix}")

    sig = f"{name}({','.join(arg_parts)})->h"
    short_desc = _truncate_text(str(spec.get("description") or ""), max_desc_chars)
    return f"{sig}: {short_desc}" if short_desc else sig


def serialize_dynamic_tools_for_comparison(
    tools: Mapping[str, Any] | Iterable[Any],
) -> str:
    """Serialize arbitrary domain tools in canonical sorted OpenAI tool JSON.

    Intended strictly for benchmarking and invariance comparisons against
    `KernelABI.serialized_tools_json()`.
    """
    items = _coerce_tool_mapping(tools)
    serialized: list[dict[str, Any]] = []
    for name in sorted(items.keys()):
        tool = items[name]
        if isinstance(tool, BaseTool):
            serialized.append(convert_to_openai_tool(tool))
        elif callable(tool):
            spec = _extract_tool_spec(name, tool)
            serialized.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec["name"],
                        "description": spec["description"],
                        "parameters": spec["parameters"],
                    },
                }
            )
        else:
            raise TypeError(f"Unsupported tool object for {name!r}: {type(tool)!r}")
    return _canonical_json(serialized)


def _coerce_tool_mapping(tools: Mapping[str, Any] | Iterable[Any]) -> dict[str, Any]:
    if isinstance(tools, Mapping):
        return {str(k): v for k, v in tools.items()}
    result: dict[str, Any] = {}
    for tool in tools:
        if isinstance(tool, BaseTool):
            name = tool.name
        elif callable(tool):
            name = getattr(tool, "__name__", tool.__class__.__name__)
        else:
            raise TypeError(f"Unsupported tool object: {type(tool)!r}")
        result[name] = tool
    return result


def _run_coro_sync(coro: Any) -> Any:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    coro.close()
    raise RuntimeError(
        "Async handler invoked synchronously inside a running event loop; "
        "use `await tool.ainvoke(...)` instead."
    )


class KernelABI:
    """Constant-Prefix 3-Tool Kernel ABI manager.

    The exposed `.tools` tuple and `.serialized_tools_json()` output are
    guaranteed byte-for-byte invariant across any number of registered domain
    tools and any runtime handler re-bindings via `.attach_handlers(...)`.
    """

    def __init__(
        self,
        tools: Mapping[str, Any] | Iterable[Any] | None = None,
        *,
        eag_handler: Callable[..., Any] | None = None,
        inspect_handler: Callable[..., Any] | None = None,
        delegate_handler: Callable[..., Any] | None = None,
        todo_tracker: TodoTracker | None = None,
    ) -> None:
        self._registry: dict[str, Any] = {}
        self._eag_handler = eag_handler
        self._inspect_handler = inspect_handler
        self._delegate_handler = delegate_handler
        self.todo_tracker = todo_tracker if todo_tracker is not None else TodoTracker()

        self._tools: tuple[StructuredTool, StructuredTool, StructuredTool] = (
            self._build_kernel_tools()
        )
        self._serialized_tools_json: str = _canonical_json(
            [convert_to_openai_tool(tool) for tool in self._tools]
        )
        self._serialized_tools_sha256: str = hashlib.sha256(
            self._serialized_tools_json.encode("utf-8")
        ).hexdigest()

        if tools is not None:
            self.register_tools(tools)

    @property
    def tools(self) -> tuple[StructuredTool, StructuredTool, StructuredTool]:
        """Immutable 3-tool tuple (`execute_eag`, `inspect_handle`, `delegate_wave`)."""
        return self._tools

    @property
    def registered_tools(self) -> dict[str, Any]:
        """Shallow copy of registered underlying domain/MCP tools."""
        return dict(self._registry)

    def tool_map(self) -> dict[str, StructuredTool]:
        """Return `{tool.name: tool}` mapping for the 3 constant kernel tools."""
        return {tool.name: tool for tool in self._tools}

    def serialized_tools_json(self) -> str:
        """Return canonical sorted-keys JSON schema matching LangChain/OpenAI format."""
        return self._serialized_tools_json

    def serialized_tools_sha256(self) -> str:
        """Return SHA-256 hex digest of `serialized_tools_json()`."""
        return self._serialized_tools_sha256

    def register_tools(
        self,
        tools: Mapping[str, Any] | Iterable[Any],
        *,
        replace: bool = False,
    ) -> None:
        """Register underlying domain/MCP tools without mutating the 3-tool ABI."""
        coerced = _coerce_tool_mapping(tools)
        if replace:
            self._registry.clear()
        self._registry.update(coerced)

    def attach_handlers(
        self,
        *,
        eag_handler: Callable[..., Any] | None = _UNSET,
        inspect_handler: Callable[..., Any] | None = _UNSET,
        delegate_handler: Callable[..., Any] | None = _UNSET,
    ) -> None:
        """Re-bind runtime dispatch handlers without mutating any tool schema byte."""
        if eag_handler is not _UNSET:
            self._eag_handler = eag_handler
        if inspect_handler is not _UNSET:
            self._inspect_handler = inspect_handler
        if delegate_handler is not _UNSET:
            self._delegate_handler = delegate_handler

    def record_turn_metadata(
        self,
        goal_note: str = "",
        completed_subgoal: str = "",
    ) -> TurnProgressEntry | None:
        """Record zero-turn plan/progress metadata emitted alongside `execute_eag`."""
        return self.todo_tracker.record(
            goal_note=goal_note,
            completed_subgoal=completed_subgoal,
        )

    def compile_static_signature_directory(
        self,
        max_desc_chars: int = 48,
        *,
        include_constraints: bool = False,
    ) -> str:
        """Compile a deterministic ultra-compact tool index for immutable Tier 0."""
        if not self._registry:
            return "(no domain tools registered)"
        lines: list[str] = []
        for name in sorted(self._registry.keys()):
            spec = _extract_tool_spec(name, self._registry[name])
            lines.append(
                _format_compact_signature(
                    spec,
                    max_desc_chars=max_desc_chars,
                    include_constraints=include_constraints,
                )
            )
        return "\n".join(lines)

    def build_full_catalog_payload(self) -> str:
        """Build verbose sorted JSON catalog for `$h_tool_catalog` handle storage."""
        catalog_tools: dict[str, dict[str, Any]] = {}
        for name in sorted(self._registry.keys()):
            catalog_tools[name] = _extract_tool_spec(name, self._registry[name])
        payload = {
            "schema_version": 1,
            "tool_count": len(catalog_tools),
            "tools": catalog_tools,
        }
        return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False)

    def _build_kernel_tools(
        self,
    ) -> tuple[StructuredTool, StructuredTool, StructuredTool]:
        execute_eag_tool = StructuredTool(
            name=EXECUTE_EAG_NAME,
            description=EXECUTE_EAG_DESCRIPTION,
            args_schema=ExecuteEAGInput,
            func=self._call_eag_sync,
            coroutine=self._call_eag_async,
        )
        inspect_handle_tool = StructuredTool(
            name=INSPECT_HANDLE_NAME,
            description=INSPECT_HANDLE_DESCRIPTION,
            args_schema=InspectHandleInput,
            func=self._call_inspect_sync,
            coroutine=self._call_inspect_async,
        )
        delegate_wave_tool = StructuredTool(
            name=DELEGATE_WAVE_NAME,
            description=DELEGATE_WAVE_DESCRIPTION,
            args_schema=DelegateWaveInput,
            func=self._call_delegate_sync,
            coroutine=self._call_delegate_async,
        )
        return (execute_eag_tool, inspect_handle_tool, delegate_wave_tool)

    def _dispatch_sync(
        self,
        handler_name: str,
        handler: Callable[..., Any] | None,
        kwargs: dict[str, Any],
    ) -> Any:
        if handler is None:
            raise RuntimeError(
                f"No {handler_name} attached; call KernelABI.attach_handlers(...) first."
            )
        result = handler(**kwargs)
        if inspect.isawaitable(result):
            return _run_coro_sync(result)
        return result

    async def _dispatch_async(
        self,
        handler_name: str,
        handler: Callable[..., Any] | None,
        kwargs: dict[str, Any],
    ) -> Any:
        if handler is None:
            raise RuntimeError(
                f"No {handler_name} attached; call KernelABI.attach_handlers(...) first."
            )
        result = handler(**kwargs)
        if inspect.isawaitable(result):
            return await result
        return result

    def _call_eag_sync(
        self,
        nodes: list[dict[str, Any]],
        goal_note: str = "",
        fold_epoch_on_success: bool = False,
        completed_subgoal: str = "",
    ) -> Any:
        self.record_turn_metadata(
            goal_note=goal_note,
            completed_subgoal=completed_subgoal,
        )
        return self._dispatch_sync(
            "eag_handler",
            self._eag_handler,
            {
                "nodes": nodes,
                "goal_note": goal_note,
                "fold_epoch_on_success": fold_epoch_on_success,
                "completed_subgoal": completed_subgoal,
            },
        )

    async def _call_eag_async(
        self,
        nodes: list[dict[str, Any]],
        goal_note: str = "",
        fold_epoch_on_success: bool = False,
        completed_subgoal: str = "",
    ) -> Any:
        self.record_turn_metadata(
            goal_note=goal_note,
            completed_subgoal=completed_subgoal,
        )
        return await self._dispatch_async(
            "eag_handler",
            self._eag_handler,
            {
                "nodes": nodes,
                "goal_note": goal_note,
                "fold_epoch_on_success": fold_epoch_on_success,
                "completed_subgoal": completed_subgoal,
            },
        )

    def _call_inspect_sync(
        self,
        handle_id: str,
        query: str = "",
        start: int = 0,
        limit: int = 30,
    ) -> Any:
        return self._dispatch_sync(
            "inspect_handler",
            self._inspect_handler,
            {
                "handle_id": handle_id,
                "query": query,
                "start": start,
                "limit": limit,
            },
        )

    async def _call_inspect_async(
        self,
        handle_id: str,
        query: str = "",
        start: int = 0,
        limit: int = 30,
    ) -> Any:
        return await self._dispatch_async(
            "inspect_handler",
            self._inspect_handler,
            {
                "handle_id": handle_id,
                "query": query,
                "start": start,
                "limit": limit,
            },
        )

    def _call_delegate_sync(
        self,
        tasks: list[dict[str, Any]],
        synthesis_mode: str = "handles",
    ) -> Any:
        return self._dispatch_sync(
            "delegate_handler",
            self._delegate_handler,
            {
                "tasks": tasks,
                "synthesis_mode": synthesis_mode,
            },
        )

    async def _call_delegate_async(
        self,
        tasks: list[dict[str, Any]],
        synthesis_mode: str = "handles",
    ) -> Any:
        return await self._dispatch_async(
            "delegate_handler",
            self._delegate_handler,
            {
                "tasks": tasks,
                "synthesis_mode": synthesis_mode,
            },
        )


__all__ = [
    "DELEGATE_WAVE_DESCRIPTION",
    "DELEGATE_WAVE_NAME",
    "DelegateWaveInput",
    "EXECUTE_EAG_DESCRIPTION",
    "EXECUTE_EAG_NAME",
    "ExecuteEAGInput",
    "INSPECT_HANDLE_DESCRIPTION",
    "INSPECT_HANDLE_NAME",
    "InspectHandleInput",
    "KernelABI",
    "TodoTracker",
    "TurnProgressEntry",
    "serialize_dynamic_tools_for_comparison",
]
