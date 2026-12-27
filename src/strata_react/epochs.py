"""Radix-Invariant Stratified Context & Epoch Folding Manager (Pillar III).

Eliminates the sawtooth KV-cache invalidation cliff and cold-cache subagent
forks by organizing every prompt into four strictly ordered prefix bands:
  - Tier 0   (immutable root, cache breakpoint #1)
  - Tier 1   (append-only immutable EpochCheckpoint tape, breakpoint #2 on latest)
  - Tier 1.5 (optional late-bound subagent role capsule, optional breakpoint #3)
  - Tier 2   (ephemeral working epoch, cleared atomically on Epoch Fold)
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
import tiktoken

from strata_react.types import EpochCheckpoint, HandleDigest

MAX_CACHE_BREAKPOINTS = 4
NO_FOLD_DEFAULT_MODEL_PREFIXES: tuple[str, ...] = ("gpt-6-luna", "gpt-6.1-terra")
_CACHE_CONTROL_EPHEMERAL = {"type": "ephemeral"}
_HANDLE_ID_RE = re.compile(r"\$h(?:_[a-zA-Z0-9_]+|\d+)")
_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_KERNEL_CONSTITUTION = (
    "You are a STRATA-ReAct control-plane agent using a constant 3-tool ABI: "
    "`execute_eag`, `inspect_handle`, and `delegate_wave`.\n"
    "1. `execute_eag` node schema: "
    '{"node_id":"n1","op":"<domain_tool_or_dp_op>","args":{...},'
    '"depends_on":[],"guards":[{"kind":"non_empty|not_error|contains|'
    'json_has_keys|min_items|max_items","params":{...},"on_fail":"abort_branch"}]}.\n'
    '2. Pass-by-reference: pass "$n1" (same-wave upstream output) or "$h1" '
    "(persisted handle from prior turns) as an arg value, e.g. "
    '{"node_id":"n2","op":"dp.filter_lines","args":{"source":"$n1","pattern":"ERROR"}}, '
    "to process bulk data in memory with 0 context tokens. Batch multiple independent "
    "reads/greps/tool ops and pipelined steps into ONE multi-node `execute_eag` wave.\n"
    "3. Built-in zero-token `dp.*` ops:\n"
    "- dp.filter_lines(source, pattern, regex=False, ignore_case=True, invert=False, limit=500)\n"
    "- dp.slice(source, start=0, end=None, step=1)\n"
    '- dp.json_select(source, path="", keys=None, where=None)\n'
    "- dp.regex_extract(source, pattern, group=0, unique=False, limit=500)\n"
    '- dp.aggregate(source, op="count|sum|unique|group_count", field=None)\n'
    '- dp.join(left, right, on=None, how="inner", right_on=None)\n'
    "- dp.diff(left, right, context_lines=2)\n"
    '4. Terminal node outputs <= 2KB are auto-shown in full as `[inline]`; do NOT call '
    "`inspect_handle` on handles already marked `[inline]`. Use "
    '`inspect_handle(handle_id, query="", start=0, limit=30)` only for non-inlined handles '
    "(including `$h_tool_catalog` for full domain tool schemas). Check `[DIAGNOSTIC]` "
    "warnings before reporting 0/empty counts, and check `offset`/`limit` on large files.\n"
    "5. `delegate_wave` task schema: "
    '{"task_id":"t1","role":"explorer|analyzer|patcher|verifier",'
    '"objective":"...","input_handles":["$h1"],"depends_on":[],"max_turns":3}. '
    'Use optional "depends_on":["t1"] to pipeline dependent subagents (e.g. verifier '
    "after patcher) inside ONE `delegate_wave` call.\n"
    "6. Record `goal_note` and `completed_subgoal` directly on `execute_eag` calls; "
    "never waste turns on standalone todo updates.\n"
    "7. Keep `fold_epoch_on_success=False` unless an investigation phase is fully verified "
    "and ready to compact into append-only Tier 1. Never rewrite earlier context."
)


@lru_cache(maxsize=4)
def _get_encoding(encoding_name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count tokens deterministically with `tiktoken`."""
    if not text:
        return 0
    return len(_get_encoding(encoding_name).encode(text, disallowed_special=()))


def _normalize_single_line(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _extract_plain_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(json.dumps(block, sort_keys=True, ensure_ascii=False))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, sort_keys=True, ensure_ascii=False) if isinstance(content, dict) else str(content)


def _serialize_message(message: BaseMessage) -> str:
    """Serialize a LangChain message canonically without volatile cache_control tags."""
    role = getattr(message, "type", message.__class__.__name__.lower())
    text = _extract_plain_text(message.content)
    parts: list[str] = [f"[{role}]"]
    if isinstance(message, ToolMessage):
        meta = []
        if message.name:
            meta.append(f"name={message.name}")
        if message.tool_call_id:
            meta.append(f"id={message.tool_call_id}")
        if meta:
            parts.append(f"({','.join(meta)})")
    if text:
        parts.append(text)
    if isinstance(message, AIMessage) and getattr(message, "tool_calls", None):
        calls_json = json.dumps(
            message.tool_calls,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        parts.append(f"tool_calls={calls_json}")
    return " ".join(parts)


def _make_cached_text_blocks(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": dict(_CACHE_CONTROL_EPHEMERAL)}]


_BOUND_REASONING_BLOCK_TYPES = frozenset({"thinking", "redacted_thinking"})


def strip_bound_reasoning_blocks(message: BaseMessage) -> BaseMessage:
    """Strip prefix-bound thinking blocks from an `AIMessage` across a prefix mutation.

    Leaves non-`AIMessage` messages and string-content messages untouched. When
    removing `thinking` / `redacted_thinking` blocks empties a content list
    (e.g. an `AIMessage` that also carries `tool_calls`), replaces `content`
    with `""` cleanly without mutating the original message object.
    """
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    filtered = [
        block
        for block in message.content
        if not (isinstance(block, dict) and block.get("type") in _BOUND_REASONING_BLOCK_TYPES)
    ]
    if len(filtered) == len(message.content):
        return message
    new_content: str | list[Any] = filtered if filtered else ""
    return message.model_copy(update={"content": new_content})


def _split_tail_group(messages: list[BaseMessage]) -> tuple[list[BaseMessage], list[BaseMessage]]:
    """Split Tier 2 into `(older, tail)` keeping the latest `(AIMessage, ToolMessage...)` group."""
    last_ai_idx = -1
    for idx in range(len(messages) - 1, -1, -1):
        if isinstance(messages[idx], AIMessage):
            last_ai_idx = idx
            break
    if last_ai_idx < 0:
        return list(messages), []
    return list(messages[:last_ai_idx]), list(messages[last_ai_idx:])


def _copy_message_with_cache_control(message: BaseMessage) -> BaseMessage:
    """Return a shallow copy of `message` with ephemeral cache_control on content."""
    text = _extract_plain_text(message.content)
    cached_content = _make_cached_text_blocks(text)
    return message.model_copy(update={"content": cached_content})


def _snapshot_checkpoint(checkpoint: EpochCheckpoint) -> EpochCheckpoint:
    return EpochCheckpoint(
        epoch_id=checkpoint.epoch_id,
        completed_subgoal=checkpoint.completed_subgoal,
        verified_facts=list(checkpoint.verified_facts),
        active_handles=list(checkpoint.active_handles),
        next_objective=checkpoint.next_objective,
    )


def _format_tier0(
    kernel_constitution: str,
    tool_signature_directory: str,
    shared_project_digest: str = "",
) -> str:
    sections = [
        f"[KERNEL CONSTITUTION]\n{kernel_constitution.strip()}",
        f"[TOOL DIRECTORY]\n{tool_signature_directory.strip()}",
    ]
    digest_clean = shared_project_digest.strip()
    if digest_clean:
        sections.append(f"[PROJECT DIGEST]\n{digest_clean}")
    return "\n\n".join(sections)


LEAF_SUBAGENT_TIER1_5_CONTRACT = (
    "Leaf worker rules: never invoke `delegate_wave`; batch reads and `dp.*` ops into "
    "`execute_eag`; reply with ONLY a single-line JSON envelope "
    '{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95} '
    "and zero markdown prose."
)


def _format_tier1_5(role_capsule: str, *, leaf_contract: bool = False) -> str:
    clean = role_capsule.strip()
    parts: list[str] = []
    if clean:
        body = clean if clean.startswith("[ROLE CAPSULE]") else f"[ROLE CAPSULE]\n{clean}"
        parts.append(body)
    if leaf_contract and LEAF_SUBAGENT_TIER1_5_CONTRACT not in clean:
        if not parts:
            parts.append("[ROLE CAPSULE]")
        parts.append(LEAF_SUBAGENT_TIER1_5_CONTRACT)
    return "\n".join(parts)


def _extract_handles(texts: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for text in texts:
        for match in _HANDLE_ID_RE.findall(text):
            if match not in seen:
                seen.add(match)
                ordered.append(match)
    return ordered


def _count_breakpoints_in_messages(messages: list[BaseMessage]) -> int:
    count = 0
    for msg in messages:
        if isinstance(msg.content, list):
            for block in msg.content:
                if isinstance(block, dict) and "cache_control" in block:
                    count += 1
    return count


def _should_fold_fallback(
    tier2_tokens: int,
    expected_remaining_turns: int,
    fold_checkpoint_tokens: int = 55,
    cache_hit_weight: float = 0.1,
    write_weight: float = 1.25,
) -> bool:
    """Analytical break-even rule matching `strata_react.physics.should_fold_epoch`."""
    if expected_remaining_turns <= 0 or tier2_tokens <= 0:
        return False
    keep_cost = expected_remaining_turns * cache_hit_weight * tier2_tokens
    fold_cost = (
        write_weight * fold_checkpoint_tokens
        + max(expected_remaining_turns - 1, 0) * cache_hit_weight * fold_checkpoint_tokens
    )
    return keep_cost > fold_cost


def extract_model_name(model: Any) -> str:
    """Extract a canonical model identifier from strings, chat models, bindings, or dicts."""
    seen: set[int] = set()

    def _walk(obj: Any) -> str:
        if obj is None or isinstance(obj, (int, float, bool, bytes)):
            return ""
        if isinstance(obj, str):
            return obj.strip()
        obj_id = id(obj)
        if obj_id in seen:
            return ""
        seen.add(obj_id)
        if isinstance(obj, dict):
            for key in ("model_name", "model", "name"):
                val = obj.get(key)
                if val:
                    found = _walk(val)
                    if found:
                        return found
            return ""
        bound = getattr(obj, "bound", None)
        if bound is not None and bound is not obj:
            found = _walk(bound)
            if found:
                return found
        for attr in ("model_name", "model"):
            val = getattr(obj, attr, None)
            if val is not None and val is not obj:
                found = _walk(val)
                if found:
                    return found
        return ""

    return _walk(model)


def resolve_epoch_folding_policy(
    model: Any,
    enable_epoch_folding: bool | str | None = "auto",
) -> bool:
    """Resolve whether epoch folding is enabled for `model` and mode `enable_epoch_folding`.

    - Explicit `bool` values are honored verbatim.
    - `"auto"` or `None` disables default epoch folding for models matching
      `NO_FOLD_DEFAULT_MODEL_PREFIXES` (`gpt-6-luna`, `gpt-6.1-terra`, including
      provider-prefixed forms like `openai/gpt-6-luna`), and enables it otherwise.
    - Any other value raises `ValueError`.
    """
    if isinstance(enable_epoch_folding, bool):
        return enable_epoch_folding
    if enable_epoch_folding is None or (
        isinstance(enable_epoch_folding, str)
        and enable_epoch_folding.strip().lower() == "auto"
    ):
        name = extract_model_name(model).lower()
        bare = name.rsplit("/", 1)[-1].rsplit(":", 1)[-1]
        for prefix in NO_FOLD_DEFAULT_MODEL_PREFIXES:
            if name.startswith(prefix) or bare.startswith(prefix):
                return False
        return True
    raise ValueError(
        f"Invalid enable_epoch_folding mode {enable_epoch_folding!r}; "
        "expected bool, 'auto', or None."
    )


def _wire_shift_fold_positive(
    *,
    droppable_tokens: int,
    shifted_tokens: int,
    prior_tier1_tokens: int,
    expected_remaining_turns: int,
    fold_checkpoint_tokens: int = 55,
    cache_hit_weight: float = 0.1,
    write_weight: float = 1.25,
) -> bool:
    """Return True iff ΔC(H) = c_r[H(W_drop - S) - (ρ - 1)(S + R_shift + E_prior)] > 0."""
    if expected_remaining_turns <= 0 or droppable_tokens <= 0:
        return False
    net = (
        expected_remaining_turns
        * cache_hit_weight
        * (droppable_tokens - fold_checkpoint_tokens)
        - (write_weight - cache_hit_weight)
        * (fold_checkpoint_tokens + shifted_tokens + prior_tier1_tokens)
    )
    return net > 0.0


class StratifiedContextManager:
    """Radix-invariant 4-band context manager with append-only Epoch Folding."""

    def __init__(
        self,
        tool_signature_directory: str = "",
        *,
        kernel_constitution: str = DEFAULT_KERNEL_CONSTITUTION,
        shared_project_digest: str = "",
        role_capsule: str = "",
        encoding_name: str = "cl100k_base",
        tier1_5_breakpoint_min_tokens: int = 128,
        pin_tier2_tail: bool = False,
        reserved_tool_breakpoints: int = 0,
        min_tier2_tokens_for_auto_fold: int = 0,
        min_turns_between_folds: int = 1,
        keep_tail_on_auto_fold: bool = False,
        pin_initial_human_message: bool = False,
        fold_cache_hit_weight: float = 0.1,
        fold_write_weight: float = 1.25,
        fold_account_for_tail_shift: bool = False,
        max_context_tokens: int | None = None,
        _tier0_override: str | None = None,
        _pinned_task_message: HumanMessage | None = None,
        _tier1_checkpoints: list[EpochCheckpoint] | None = None,
        _tier1_blocks: list[str] | None = None,
        _tier1_5_override: str | None = None,
    ) -> None:
        if reserved_tool_breakpoints < 0 or reserved_tool_breakpoints >= MAX_CACHE_BREAKPOINTS:
            raise ValueError(
                f"reserved_tool_breakpoints must be in [0, {MAX_CACHE_BREAKPOINTS - 1}]"
            )
        if min_tier2_tokens_for_auto_fold < 0:
            raise ValueError("min_tier2_tokens_for_auto_fold must be >= 0")
        if min_turns_between_folds < 0:
            raise ValueError("min_turns_between_folds must be >= 0")
        if fold_cache_hit_weight < 0.0:
            raise ValueError("fold_cache_hit_weight must be >= 0.0")
        if fold_write_weight < 0.0:
            raise ValueError("fold_write_weight must be >= 0.0")
        if max_context_tokens is not None and max_context_tokens < 0:
            raise ValueError("max_context_tokens must be >= 0 or None")
        self.encoding_name = encoding_name
        self.tier1_5_breakpoint_min_tokens = tier1_5_breakpoint_min_tokens
        self.pin_tier2_tail = pin_tier2_tail
        self.reserved_tool_breakpoints = reserved_tool_breakpoints
        self.min_tier2_tokens_for_auto_fold = min_tier2_tokens_for_auto_fold
        self.min_turns_between_folds = min_turns_between_folds
        self.keep_tail_on_auto_fold = keep_tail_on_auto_fold
        self.pin_initial_human_message = pin_initial_human_message
        self.fold_cache_hit_weight = fold_cache_hit_weight
        self.fold_write_weight = fold_write_weight
        self.fold_account_for_tail_shift = fold_account_for_tail_shift
        self.max_context_tokens = max_context_tokens

        self._tier0_text: str = (
            _tier0_override
            if _tier0_override is not None
            else _format_tier0(
                kernel_constitution=kernel_constitution,
                tool_signature_directory=tool_signature_directory,
                shared_project_digest=shared_project_digest,
            )
        )
        self._pinned_task_message: HumanMessage | None = _pinned_task_message
        self._tier1_checkpoints: list[EpochCheckpoint] = (
            [_snapshot_checkpoint(c) for c in _tier1_checkpoints]
            if _tier1_checkpoints
            else []
        )
        self._tier1_blocks: list[str] = list(_tier1_blocks) if _tier1_blocks else []
        self._tier1_5_text: str = (
            _tier1_5_override
            if _tier1_5_override is not None
            else _format_tier1_5(role_capsule)
        )
        self._tier2_messages: list[BaseMessage] = []
        self._ai_turns_in_epoch: int = 0

    @property
    def tier0_text(self) -> str:
        """Immutable Tier 0 root text (pinned breakpoint #1)."""
        return self._tier0_text

    @property
    def tier1_checkpoints(self) -> tuple[EpochCheckpoint, ...]:
        """Snapshot tuple of append-only Tier 1 EpochCheckpoints."""
        return tuple(_snapshot_checkpoint(c) for c in self._tier1_checkpoints)

    @property
    def tier1_blocks(self) -> tuple[str, ...]:
        """Immutable tuple of rendered Tier 1 checkpoint blocks."""
        return tuple(self._tier1_blocks)

    @property
    def tier1_5_text(self) -> str:
        """Late-bound Tier 1.5 subagent role capsule text (empty for root agent)."""
        return self._tier1_5_text

    @property
    def tier2_messages(self) -> tuple[BaseMessage, ...]:
        """Current ephemeral Tier 2 working epoch messages."""
        return tuple(self._tier2_messages)

    @property
    def pinned_task_message(self) -> HumanMessage | None:
        """Original user `HumanMessage` pinned between Tier 0 and Tier 1 (if enabled)."""
        return self._pinned_task_message

    @property
    def ai_turns_in_epoch(self) -> int:
        """Number of `AIMessage` turns appended to Tier 2 since the last fold."""
        return self._ai_turns_in_epoch

    def tier0_sha256(self) -> str:
        return hashlib.sha256(self._tier0_text.encode("utf-8")).hexdigest()

    def tier1_block_hashes(self) -> list[str]:
        return [
            hashlib.sha256(block.encode("utf-8")).hexdigest()
            for block in self._tier1_blocks
        ]

    def tier0_tokens(self) -> int:
        return count_tokens(self._tier0_text, self.encoding_name)

    def pinned_task_tokens(self) -> int:
        if self._pinned_task_message is None:
            return 0
        return count_tokens(_serialize_message(self._pinned_task_message), self.encoding_name)

    def tier1_tokens(self) -> int:
        return sum(count_tokens(b, self.encoding_name) for b in self._tier1_blocks)

    def tier1_5_tokens(self) -> int:
        return count_tokens(self._tier1_5_text, self.encoding_name)

    def tier2_tokens(self) -> int:
        return sum(
            count_tokens(_serialize_message(msg), self.encoding_name)
            for msg in self._tier2_messages
        )

    def total_tokens(self) -> int:
        return (
            self.tier0_tokens()
            + self.pinned_task_tokens()
            + self.tier1_tokens()
            + self.tier1_5_tokens()
            + self.tier2_tokens()
        )

    def append_tier2(self, message: BaseMessage) -> None:
        """Append a message to Tier 2 (or pin the first user task message when enabled)."""
        if (
            self.pin_initial_human_message
            and self._pinned_task_message is None
            and isinstance(message, HumanMessage)
            and not _extract_plain_text(message.content).lstrip().startswith("[TASK FRAME]")
        ):
            self._pinned_task_message = message
            return
        self._tier2_messages.append(message)
        if isinstance(message, AIMessage):
            self._ai_turns_in_epoch += 1

    def append_checkpoint(self, checkpoint: EpochCheckpoint) -> str:
        """Append an immutable rendered checkpoint block to Tier 1."""
        snap = _snapshot_checkpoint(checkpoint)
        rendered = snap.render_immutable_block()
        self._tier1_checkpoints.append(snap)
        self._tier1_blocks.append(rendered)
        return rendered

    def extract_handle_ids_from_tier2(self) -> list[str]:
        """Extract unique `$h...` symbolic handle IDs referenced in Tier 2."""
        return _extract_handles([_serialize_message(m) for m in self._tier2_messages])

    def _select_message_breakpoints(self, *, include_cache_control: bool) -> set[int]:
        """Compute 0-based message indices (post-system) receiving cache_control.

        Breakpoint #1 is always reserved for Tier 0 (`SystemMessage`).
        """
        if not include_cache_control:
            return set()
        remaining = MAX_CACHE_BREAKPOINTS - 1 - self.reserved_tool_breakpoints
        indices: set[int] = set()

        pin_offset = 1 if self._pinned_task_message is not None else 0
        num_tier1 = len(self._tier1_blocks)
        if num_tier1 > 0 and remaining > 0:
            indices.add(pin_offset + num_tier1 - 1)
            remaining -= 1

        has_tier1_5 = bool(self._tier1_5_text)
        tier1_5_idx = pin_offset + num_tier1
        if (
            has_tier1_5
            and remaining > 0
            and self.tier1_5_tokens() >= self.tier1_5_breakpoint_min_tokens
        ):
            indices.add(tier1_5_idx)
            remaining -= 1

        if self.pin_tier2_tail and self._tier2_messages and remaining > 0:
            last_idx = (
                pin_offset
                + num_tier1
                + (1 if has_tier1_5 else 0)
                + len(self._tier2_messages)
                - 1
            )
            indices.add(last_idx)

        return indices

    def build_messages(self, include_cache_control: bool = True) -> list[BaseMessage]:
        """Build the ordered LangChain message list with at most 4 cache breakpoints."""
        messages: list[BaseMessage] = []
        if include_cache_control:
            messages.append(SystemMessage(content=_make_cached_text_blocks(self._tier0_text)))
        else:
            messages.append(SystemMessage(content=self._tier0_text))

        bp_indices = self._select_message_breakpoints(
            include_cache_control=include_cache_control
        )

        # Optional pinned original user task anchor (immediately after Tier 0, before Tier 1)
        offset = 0
        if self._pinned_task_message is not None:
            messages.append(self._pinned_task_message)
            offset += 1

        # Tier 1: immutable append-only checkpoint tape (as HumanMessage for API compatibility)
        for idx, block in enumerate(self._tier1_blocks):
            if (offset + idx) in bp_indices:
                messages.append(HumanMessage(content=_make_cached_text_blocks(block)))
            else:
                messages.append(HumanMessage(content=block))
        offset += len(self._tier1_blocks)

        # Tier 1.5: late-bound subagent role capsule
        if self._tier1_5_text:
            if offset in bp_indices:
                messages.append(
                    HumanMessage(content=_make_cached_text_blocks(self._tier1_5_text))
                )
            else:
                messages.append(HumanMessage(content=self._tier1_5_text))
            offset += 1

        # Tier 2: ephemeral working epoch
        for idx, msg in enumerate(self._tier2_messages):
            if (offset + idx) in bp_indices:
                messages.append(_copy_message_with_cache_control(msg))
            else:
                messages.append(msg)

        return messages

    def count_cache_breakpoints(self, include_cache_control: bool = True) -> int:
        """Return total explicit `cache_control` markers emitted by `build_messages`."""
        return _count_breakpoints_in_messages(
            self.build_messages(include_cache_control=include_cache_control)
        )

    def export_wire_segments(
        self,
        *,
        include_cache_control: bool = True,
    ) -> tuple[str, list[str], list[int]]:
        """Export `(system_prompt, serialized_messages_list, cache_breakpoint_indices)`.

        `cache_breakpoint_indices` holds sorted 0-based indices into
        `serialized_messages_list`; Tier 0 (`system_prompt`) carries pinned
        breakpoint #1 separately.
        """
        serialized: list[str] = []
        if self._pinned_task_message is not None:
            serialized.append(_serialize_message(self._pinned_task_message))
        for block in self._tier1_blocks:
            serialized.append(_serialize_message(HumanMessage(content=block)))
        if self._tier1_5_text:
            serialized.append(_serialize_message(HumanMessage(content=self._tier1_5_text)))
        for msg in self._tier2_messages:
            serialized.append(_serialize_message(msg))

        bp_indices = sorted(
            self._select_message_breakpoints(include_cache_control=include_cache_control)
        )
        return (self._tier0_text, serialized, bp_indices)

    def export_physics_breakpoints(
        self,
        *,
        include_cache_control: bool = True,
    ) -> list[str]:
        """Export breakpoint specs formatted for `strata_react.physics.WireInvocation`."""
        if not include_cache_control:
            return []
        bp_indices = sorted(
            self._select_message_breakpoints(include_cache_control=include_cache_control)
        )
        return ["system", *(f"msg:{idx}" for idx in bp_indices)]

    def inspect_fold_accounting(self, inflight_extra_tokens: int = 0) -> dict[str, int]:
        """Return exact token accounting for a prospective auto-fold at the current wire state."""
        extra = max(0, int(inflight_extra_tokens))
        tier2_before = self.tier2_tokens()
        if self.keep_tail_on_auto_fold:
            older_msgs, tail_msgs = _split_tail_group(self._tier2_messages)
            droppable = sum(
                count_tokens(_serialize_message(msg), self.encoding_name)
                for msg in older_msgs
            )
            retained_tail = sum(
                count_tokens(
                    _serialize_message(strip_bound_reasoning_blocks(msg)),
                    self.encoding_name,
                )
                for msg in tail_msgs
            )
        else:
            droppable = tier2_before
            retained_tail = 0
        return {
            "tier2_tokens_before": tier2_before,
            "droppable_tokens": droppable,
            "retained_tail_tokens": retained_tail,
            "shifted_tokens": retained_tail + extra,
            "prior_tier1_tokens": self.tier1_tokens(),
        }

    def should_auto_fold(
        self,
        expected_remaining_turns: int = 6,
        fold_checkpoint_tokens: int = 55,
        inflight_extra_tokens: int = 0,
    ) -> bool:
        """Evaluate hysteresis, cooldown, and break-even rules for Tier 2 folding."""
        if self._ai_turns_in_epoch < self.min_turns_between_folds:
            return False
        accounting = self.inspect_fold_accounting(inflight_extra_tokens=inflight_extra_tokens)
        tier2_toks = accounting["tier2_tokens_before"]
        if tier2_toks < self.min_tier2_tokens_for_auto_fold:
            return False
        if self.keep_tail_on_auto_fold and not _split_tail_group(self._tier2_messages)[0]:
            return False
        if self.fold_account_for_tail_shift:
            return _wire_shift_fold_positive(
                droppable_tokens=accounting["droppable_tokens"],
                shifted_tokens=accounting["shifted_tokens"],
                prior_tier1_tokens=accounting["prior_tier1_tokens"],
                expected_remaining_turns=expected_remaining_turns,
                fold_checkpoint_tokens=fold_checkpoint_tokens,
                cache_hit_weight=self.fold_cache_hit_weight,
                write_weight=self.fold_write_weight,
            )
        try:
            from strata_react.physics import should_fold_epoch

            return bool(
                should_fold_epoch(
                    tier2_tokens=tier2_toks,
                    expected_remaining_turns=expected_remaining_turns,
                    fold_checkpoint_tokens=fold_checkpoint_tokens,
                    cache_hit_weight=self.fold_cache_hit_weight,
                    write_weight=self.fold_write_weight,
                )
            )
        except ImportError:
            return _should_fold_fallback(
                tier2_tokens=tier2_toks,
                expected_remaining_turns=expected_remaining_turns,
                fold_checkpoint_tokens=fold_checkpoint_tokens,
                cache_hit_weight=self.fold_cache_hit_weight,
                write_weight=self.fold_write_weight,
            )

    def _synthesize_facts_from_messages(
        self,
        messages: list[BaseMessage],
        max_facts: int = 3,
    ) -> list[str]:
        facts: list[str] = []
        for msg in reversed(messages):
            if isinstance(msg, (AIMessage, ToolMessage)):
                clean_msg = strip_bound_reasoning_blocks(msg)
                snippet = _normalize_single_line(_extract_plain_text(clean_msg.content))
                if snippet:
                    if len(snippet) > 72:
                        snippet = snippet[:69].rstrip() + "..."
                    facts.append(snippet)
            if len(facts) >= max_facts:
                break
        facts.reverse()
        return facts

    def _synthesize_facts_from_tier2(self, max_facts: int = 3) -> list[str]:
        return self._synthesize_facts_from_messages(self._tier2_messages, max_facts=max_facts)

    def maybe_fold_epoch(
        self,
        completed_subgoal: str = "",
        verified_facts: list[str] | None = None,
        active_handles: list[str] | None = None,
        next_objective: str = "",
        force: bool = False,
        expected_remaining_turns: int = 6,
        fold_checkpoint_tokens: int = 55,
        inflight_extra_tokens: int = 0,
    ) -> EpochCheckpoint | None:
        """Append an immutable EpochCheckpoint to Tier 1 and clear/trim Tier 2 if warranted."""
        if not force and not self.should_auto_fold(
            expected_remaining_turns=expected_remaining_turns,
            fold_checkpoint_tokens=fold_checkpoint_tokens,
            inflight_extra_tokens=inflight_extra_tokens,
        ):
            return None

        if self.keep_tail_on_auto_fold and not force:
            older_msgs, tail_msgs = _split_tail_group(self._tier2_messages)
            retained_tail = [strip_bound_reasoning_blocks(msg) for msg in tail_msgs]
        else:
            older_msgs = list(self._tier2_messages)
            retained_tail = []

        epoch_id = len(self._tier1_checkpoints) + 1
        resolved_subgoal = _normalize_single_line(completed_subgoal) or (
            f"Completed epoch {epoch_id}"
        )
        if verified_facts is not None:
            resolved_facts = [
                _normalize_single_line(f) for f in verified_facts if _normalize_single_line(f)
            ]
        else:
            resolved_facts = self._synthesize_facts_from_messages(older_msgs)
            if not resolved_facts and retained_tail:
                resolved_facts = self._synthesize_facts_from_messages(self._tier2_messages)

        if active_handles is not None:
            resolved_handles = list(dict.fromkeys(active_handles))
        else:
            resolved_handles = self.extract_handle_ids_from_tier2()
            if not resolved_handles and self._tier1_checkpoints:
                resolved_handles = list(self._tier1_checkpoints[-1].active_handles)

        resolved_next = _normalize_single_line(next_objective) or (
            "Continue using active handles."
        )

        checkpoint = EpochCheckpoint(
            epoch_id=epoch_id,
            completed_subgoal=resolved_subgoal,
            verified_facts=resolved_facts,
            active_handles=resolved_handles,
            next_objective=resolved_next,
        )
        self.append_checkpoint(checkpoint)
        self._tier2_messages = retained_tail
        self._ai_turns_in_epoch = 0
        return _snapshot_checkpoint(checkpoint)

    def needs_emergency_context_fold(self, inflight_extra_tokens: int = 0) -> bool:
        """Return True iff total context (+ inflight tokens) breaches `max_context_tokens`."""
        if self.max_context_tokens is None or self.max_context_tokens <= 0:
            return False
        if len(self._tier2_messages) < 2:
            return False
        return (self.total_tokens() + max(0, int(inflight_extra_tokens))) >= self.max_context_tokens

    def fork_for_subagent(
        self,
        role_capsule: str,
        task_objective: str,
        input_handle_digests: list[HandleDigest] | None = None,
        share_tier1: bool = True,
    ) -> StratifiedContextManager:
        """Fork a child context manager sharing exact byte-identical Tier 0 (and Tier 1)."""
        child = StratifiedContextManager(
            encoding_name=self.encoding_name,
            tier1_5_breakpoint_min_tokens=self.tier1_5_breakpoint_min_tokens,
            pin_tier2_tail=self.pin_tier2_tail,
            reserved_tool_breakpoints=self.reserved_tool_breakpoints,
            min_tier2_tokens_for_auto_fold=self.min_tier2_tokens_for_auto_fold,
            min_turns_between_folds=self.min_turns_between_folds,
            keep_tail_on_auto_fold=self.keep_tail_on_auto_fold,
            pin_initial_human_message=bool(share_tier1 and self._pinned_task_message is not None),
            fold_cache_hit_weight=self.fold_cache_hit_weight,
            fold_write_weight=self.fold_write_weight,
            fold_account_for_tail_shift=self.fold_account_for_tail_shift,
            max_context_tokens=self.max_context_tokens,
            _tier0_override=self._tier0_text,
            _pinned_task_message=self._pinned_task_message if share_tier1 else None,
            _tier1_checkpoints=self._tier1_checkpoints if share_tier1 else [],
            _tier1_blocks=self._tier1_blocks if share_tier1 else [],
            _tier1_5_override=_format_tier1_5(role_capsule, leaf_contract=True),
        )
        prompt_lines = [f"Task: {task_objective.strip()}"]
        if input_handle_digests:
            prompt_lines.append("Input handles:")
            for digest in input_handle_digests:
                prompt_lines.append(f"- {digest.to_compact_prompt()}")
        child.append_tier2(HumanMessage(content="\n".join(prompt_lines)))
        return child


__all__ = [
    "DEFAULT_KERNEL_CONSTITUTION",
    "LEAF_SUBAGENT_TIER1_5_CONTRACT",
    "MAX_CACHE_BREAKPOINTS",
    "NO_FOLD_DEFAULT_MODEL_PREFIXES",
    "StratifiedContextManager",
    "count_tokens",
    "extract_model_name",
    "resolve_epoch_folding_policy",
    "strip_bound_reasoning_blocks",
]
