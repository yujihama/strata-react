"""Radix-Invariant Stratified Context & Epoch Folding Manager (Pillar III).

Eliminates the sawtooth KV-cache invalidation cliff and cold-cache subagent
forks by organizing every prompt into four strictly ordered prefix bands:
  - Tier 0   (immutable root, cache breakpoint #1)
  - Tier 1   (append-only immutable EpochCheckpoint tape, breakpoint #2 on latest)
  - Tier 1.5 (optional late-bound subagent role capsule, optional breakpoint #3)
  - Tier 2   (ephemeral working epoch, cleared atomically on Epoch Fold)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import re
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
import tiktoken

from strata_react.types import EpochCheckpoint, HandleDigest

MAX_CACHE_BREAKPOINTS = 4
DEFAULT_MAX_CHECKPOINT_TOKENS = 90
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
    '2. Pass-by-reference: "$n1" (same wave) or "$h1" (prior turn) as an arg, e.g. '
    '{"node_id":"n2","op":"dp.filter_lines","args":{"source":"$n1","pattern":"ERROR"}}, '
    "for 0-token in-memory processing. Batch independent ops/pipelines into ONE multi-node `execute_eag` wave.\n"
    "3. Zero-token `dp.*` ops:\n"
    "- dp.filter_lines(source, pattern, regex=False, ignore_case=True, invert=False, limit=500)\n"
    "- dp.slice(source, start=0, end=None, step=1)\n"
    '- dp.json_select(source, path="", keys=None, where=None)\n'
    "- dp.regex_extract(source, pattern, group=0, unique=False, limit=500)\n"
    '- dp.aggregate(source, op="count|sum|unique|group_count", field=None)\n'
    '- dp.join(left, right, on=None, how="inner", right_on=None)\n'
    "- dp.diff(left, right, context_lines=2)\n"
    "  v2: aggregate(+min|max|mean|median|p95|p99|stats,group_by,where); "
    "dp.top_k/sort_by; dp.compute(expr,vars); dp.render_template(template,vars); "
    'dotted "$n1.field" refs; chain group_by->compute in ONE wave.\n'
    '4. Outputs <= 2KB show in full as `[inline]` (skip `inspect_handle`). Use '
    '`inspect_handle(handle_id, query="", start=0, limit=30)` only for non-inlined handles '
    "(`$h_tool_catalog` holds full schemas). Check `[DIAGNOSTIC]` before reporting 0, "
    "and `offset`/`limit` on large files.\n"
    "5. `delegate_wave`: "
    '{"task_id":"t1","role":"explorer|analyzer|patcher|verifier",'
    '"objective":"...","input_handles":["$h1"],"depends_on":[],"max_turns":3}. '
    'Use "depends_on":["t1"] to pipeline subagents in ONE call.\n'
    "6. Pass `goal_note`/`completed_subgoal` on `execute_eag`; skip standalone todo turns. "
    "Emit raw ungrouped numerals (e.g. 76760 beside $76,760).\n"
    "7. Keep `fold_epoch_on_success=False` unless a phase is verified for Tier 1. Never rewrite prior context."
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


def resolve_epoch_folding_policy(model_name: str | None, setting: bool | str = "auto") -> bool:
    """Resolve ``enable_epoch_folding`` for ``create_strata_agent``.

    ``"auto"`` disables folding only for GPT-6.1 Terra and GPT-6 Luna, where paired live
    runs were cheaper without it (see ``research/efficiency-v05``). Other models keep it on.
    Explicit booleans always win.
    """
    if isinstance(setting, bool):
        return setting
    if setting != "auto":
        raise ValueError(f"enable_epoch_folding must be bool or 'auto', got {setting!r}")
    normalized = re.sub(r"[^a-z0-9]", "", (model_name or "").lower())
    return not any(key in normalized for key in ("gpt61terra", "gpt6luna"))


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


_PINNED_ID_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Z0-9]+(?:-[A-Z0-9]+){1,}"
    r"|[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){1,}"
    r")\b"
)
_PINNED_ID_NOISE = frozenset(
    {
        "TEST_STATUS",
        "HTTP_ERROR",
        "STRATA_DP_DAG",
        "OFFLOADED_TOOL",
        "EAG_REPORT",
        "GUARD_TRIPPED",
        "DIAG_HINT",
        "BATCH_HINT",
        "TOOL_CALL",
        "TOOL_CALLS",
        "JSON_SELECT",
        "FILTER_LINES",
        "REGEX_EXTRACT",
        "MULTI-PHASE",
        "LONG-HORIZON",
        "SHORT-HORIZON",
        "FOLLOW-UP",
        "READ-ONLY",
        "WRITE-ONLY",
        "END-TO-END",
        "DATA-PLANE",
        "CONTROL-PLANE",
        "ZERO-TOKEN",
        "PASS-BY",
        "IN-MEMORY",
        "NON-EMPTY",
        "NOT-ERROR",
        "AUTO-COMMIT",
        "PRE-PATCH",
        "POST-FOLD",
        "EARLY-PINNED",
    }
)
_EDIT_OP_NAMES = frozenset(
    {"edit", "edit_file", "write", "write_file", "multi_edit", "apply_patch", "patch"}
)
# Matches alphanumeric + hyphen/underscore/dot values (preserves e.g. GRANT-V2-8843, rev-2026-q4).
_SCALAR_KV_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_./-]{0,20})\s*[=:]\s*([A-Za-z0-9][A-Za-z0-9_./+-]{0,23}%?)\b"
)
_PY_ASSIGN_RE = re.compile(r"(?m)^\s*([A-Za-z_][A-Za-z0-9_]{0,24})\s*=\s*(['\"]?[A-Za-z0-9_./+-]{1,20}['\"]?)\s*(?:#.*)?$")
_SCALAR_STOP_KEYS = frozenset(
    {
        "ts",
        "time",
        "id",
        "sha",
        "sha256",
        "limit",
        "start",
        "offset",
        "items",
        "folded",
        "wall_ms",
        "crit_ms",
        "byte_size",
        "offloaded",
        "completed",
        "skipped",
        "epoch",
        "lines",
        "preview",
        "schema",
        "ids",
        "edits",
        "h",
        "vals",
        "done",
        "route",
        "endpoint",
        "svc",
        "note",
        "detail",
        "args",
        "tool_calls",
        "kind",
        "uri",
    }
)
_KEY_LIST_RE = re.compile(r"keys=\[([^\]]+)\]")
_EDITED_FILE_RE = re.compile(r"(?:edited|wrote|patched)\s+([^\s,;]+)", re.IGNORECASE)
_INLINE_TAG_RE = re.compile(r"\[inline\]", re.IGNORECASE)
_PASS_FAIL_RE = re.compile(r"\b(?:TEST_STATUS|VERIFY)=(PASS|FAIL)\b")
_UPPER_CODE_VAL_RE = re.compile(r"^[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)+$")


def _is_meaningful_pinned_id(token: str) -> bool:
    if len(token) < 5 or token in _PINNED_ID_NOISE:
        return False
    if token.startswith(("STRATA_", "CHECKPOINT_", "EPOCH_", "TOOL_", "REQUIRED_")):
        return False
    # Reject pure-letter hyphenated English adjectives/headers (e.g. MULTI-PHASE, FOLLOW-UP)
    # unless they use underscore config constant style (e.g. DLQ_ENABLED) or contain a digit.
    has_digit = any(ch.isdigit() for ch in token)
    if "-" in token and not has_digit:
        return False
    if "_" in token and not has_digit:
        # Keep short uppercase config flags like DLQ_ENABLED / MAX_RETRIES only if <= 24 chars
        # and not generic sentence noise.
        return len(token) <= 24 and len(token.split("_")) <= 3
    return has_digit


def extract_pinned_ids(texts: Sequence[str], *, limit: int = 8) -> list[str]:
    """Extract unique pinned uppercase IDs, ranking digit-bearing IDs ahead of constants."""
    digit_ids: list[str] = []
    const_ids: list[str] = []
    seen: set[str] = set()
    for txt in texts:
        if not txt:
            continue
        for match in _PINNED_ID_RE.findall(txt):
            if match in seen or not _is_meaningful_pinned_id(match):
                continue
            seen.add(match)
            if any(ch.isdigit() for ch in match):
                digit_ids.append(match)
            else:
                const_ids.append(match)
    return [*digit_ids, *const_ids][:limit]


def extract_file_edit_clues(
    messages: Sequence[BaseMessage],
    explicit_clues: Sequence[str] = (),
    *,
    limit: int = 4,
) -> list[str]:
    """Extract compact file edit/write clues from explicit history and tool_calls."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(clue: str) -> None:
        clean = _normalize_single_line(clue)
        if not clean or clean in seen:
            return
        seen.add(clean)
        out.append(clean)

    for c in explicit_clues:
        _add(c)

    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = str(tc.get("name") or "").lower()
                args = tc.get("args") or {}
                if not isinstance(args, Mapping):
                    continue
                if name in _EDIT_OP_NAMES or "edit" in name or "write" in name or "patch" in name:
                    fpath = str(args.get("file_path") or args.get("path") or "").strip()
                    if fpath:
                        verb = "write" if "write" in name else "edit"
                        _add(f"{verb}:{fpath}")
                    elif name == "execute_eag":
                        for nd in args.get("nodes") or ():
                            if isinstance(nd, Mapping):
                                op = str(nd.get("op") or "").lower()
                                nd_args = nd.get("args") or {}
                                if op in _EDIT_OP_NAMES and isinstance(nd_args, Mapping):
                                    np = str(nd_args.get("file_path") or nd_args.get("path") or "").strip()
                                    if np:
                                        _add(f"{op}:{np}")
        elif isinstance(msg, ToolMessage):
            txt = _extract_plain_text(msg.content)
            for m in _EDITED_FILE_RE.findall(txt):
                if "/" in m or "." in m:
                    _add(f"edit:{m}")

    return out[-limit:] if len(out) > limit else out


def _compact_handle_schema(digest: HandleDigest, *, max_keys: int = 4) -> str:
    hid = digest.handle_id if digest.handle_id.startswith("$") else f"${digest.handle_id}"
    m = _KEY_LIST_RE.search(digest.schema_summary or "")
    if m:
        raw_keys = [
            k.strip()
            for k in m.group(1).split(",")
            if k.strip() and not k.strip().startswith("+")
        ]
        shown = ",".join(raw_keys[:max_keys])
        return f"{hid}:{digest.kind}({digest.item_count})[{shown}]"
    return f"{hid}:{digest.kind}({digest.item_count})"


def _norm_hid(raw: str) -> str:
    s = raw.strip()
    return s[1:] if s.startswith("$") else s


def extract_handle_schemas(
    handle_ids: Sequence[str],
    handle_store: Any | None,
    *,
    fallback_texts: Sequence[str] = (),
    max_handles: int = 4,
    max_keys: int = 4,
    prefer_recent: bool = True,
) -> list[str]:
    """Return compact recency-ordered `$hN:kind(n)[k1,k2,...]` schemas from HandleStore."""
    raw_order: list[str] = []
    for raw_hid in handle_ids:
        hid = _norm_hid(raw_hid)
        if hid:
            raw_order.append(hid)
    if fallback_texts:
        for txt in fallback_texts:
            for match in _HANDLE_ID_RE.findall(txt):
                raw_order.append(_norm_hid(match))

    # Deduplicate keeping most-recent occurrence order when prefer_recent=True.
    if prefer_recent:
        seen_rev: set[str] = set()
        dedup_rev: list[str] = []
        for hid in reversed(raw_order):
            if hid not in seen_rev:
                seen_rev.add(hid)
                dedup_rev.append(hid)
        ordered_ids = list(reversed(dedup_rev[:max_handles]))
    else:
        seen: set[str] = set()
        ordered_ids = []
        for hid in raw_order:
            if hid not in seen:
                seen.add(hid)
                ordered_ids.append(hid)
        ordered_ids = ordered_ids[:max_handles]

    if not ordered_ids and handle_store is not None and hasattr(handle_store, "list_digests"):
        try:
            return [
                _compact_handle_schema(d, max_keys=max_keys)
                for d in list(handle_store.list_digests())[-max_handles:]
            ]
        except Exception:
            return []

    rendered: list[str] = []
    for hid in ordered_ids:
        if handle_store is not None and hasattr(handle_store, "has"):
            try:
                if handle_store.has(hid):
                    digest = handle_store.get_digest(hid)
                    rendered.append(_compact_handle_schema(digest, max_keys=max_keys))
                    continue
            except Exception:
                pass
        rendered.append(f"${hid}")
    return rendered[:max_handles]


def _is_valid_scalar_value(val: str) -> bool:
    low = val.lower()
    if low in {"pass", "fail", "ok", "true", "false"}:
        return True
    if any(ch.isdigit() for ch in val):
        return True
    if _UPPER_CODE_VAL_RE.match(val):
        return True
    return False


def _parse_scalars_from_text(txt: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for m in re.finditer(r"\b(TEST_STATUS|VERIFY)=(PASS|FAIL)\b", txt):
        key_raw, verdict = m.group(1), m.group(2)
        pairs.append(("verify" if key_raw == "VERIFY" else "TEST", verdict))
    for k, v in _SCALAR_KV_RE.findall(txt):
        kl = k.lower()
        if kl in _SCALAR_STOP_KEYS or kl in {"wall_ms", "crit_ms"}:
            continue
        if kl in {"ok", "error", "retry_storm"} and v.lower() in {"true", "false"}:
            continue
        if not _is_valid_scalar_value(v):
            continue
        pairs.append((k, v))
    if any(m in txt for m in ('"count"', '"sum"', '"max"', '"min"', '"avg"', '"value"', '"result"')):
        for k, v in re.findall(
            r'"(count|sum|max|min|avg|mean|p99_ms|eviction_pct|value|status|total)"\s*:\s*([+-]?\d+(?:\.\d+)?)',
            txt,
        ):
            pairs.append((k, v))
    return pairs


def extract_inline_scalars(
    messages: Sequence[BaseMessage],
    *,
    carry_forward_scalars: Sequence[str] = (),
    limit: int = 6,
) -> list[str]:
    """Extract compact scalar outputs chronologically, invalidating stale pre-patch values.

    When an `edit`/`write`/`patch` tool call modifies a file:
    - Updated simple assignments (`key = val`) found in `new_string`/`content` replace
      any older value for `key` (preventing stale `backoff_base=0` after patching to `3`).
    - Pre-edit `backoff_base`/`dlq_enabled` style scalars whose keys appear in the edited
      snippet (`old_string`) without a newer value are invalidated rather than carried forward.
    """
    latest_by_key: dict[str, str] = {}
    key_order: list[str] = []

    def _set_kv(k: str, v: str) -> None:
        kl = k.lower()
        if kl in latest_by_key:
            key_order.remove(kl)
        latest_by_key[kl] = f"{k}={v}"
        key_order.append(kl)

    def _drop_key(k: str) -> None:
        kl = k.lower()
        if kl in latest_by_key:
            del latest_by_key[kl]
            key_order.remove(kl)

    # Seed from carry-forward scalars (oldest chronological layer).
    for item in carry_forward_scalars:
        if "=" in item:
            ck, cv = item.split("=", 1)
            ck_clean, cv_clean = ck.strip(), cv.strip()
            if ck_clean and cv_clean and _is_valid_scalar_value(cv_clean):
                _set_kv(ck_clean, cv_clean)

    # Walk messages strictly chronologically so newer observations and patches supersede older ones.
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = str(tc.get("name") or "").lower()
                args = tc.get("args") or {}
                if not isinstance(args, Mapping):
                    continue
                if name in _EDIT_OP_NAMES or "edit" in name or "write" in name or "patch" in name:
                    old_s = str(args.get("old_string") or "")
                    new_s = str(args.get("new_string") or args.get("content") or "")
                    # Invalidate pre-edit keys mentioned in old_string.
                    for ok_k, _ in _PY_ASSIGN_RE.findall(old_s):
                        _drop_key(ok_k)
                    # Record post-edit assignments from new_string / content.
                    for nk, nv in _PY_ASSIGN_RE.findall(new_s):
                        nv_clean = nv.strip("'\"")
                        if _is_valid_scalar_value(nv_clean):
                            _set_kv(nk, nv_clean)
        elif isinstance(msg, ToolMessage):
            txt = _extract_plain_text(msg.content)
            if not txt:
                continue
            is_compact_or_inline = bool(_INLINE_TAG_RE.search(txt)) or len(txt) <= 400
            if is_compact_or_inline or "TEST_STATUS=" in txt or "VERIFY=" in txt or "MIGRATION_GRANT=" in txt:
                for k, v in _parse_scalars_from_text(txt):
                    _set_kv(k, v)
            else:
                # Even on longer logs/previews, still supersede `key=val` if the key is already tracked
                # or extract exact aggregate JSON scalars.
                for k, v in _parse_scalars_from_text(txt):
                    if k.lower() in latest_by_key or k in {"TEST", "count", "sum", "max", "min", "avg", "mean"}:
                        _set_kv(k, v)

    # Return most-recently updated scalars first (highest freshness).
    recent_keys = list(reversed(key_order[-limit:]))
    return [latest_by_key[k] for k in recent_keys]


@dataclass(frozen=True)
class StructuredCheckpointResult:
    """Deterministic `<= max_tokens` structured checkpoint plus audit fields."""

    text: str
    token_count: int
    pinned_ids: tuple[str, ...]
    edit_clues: tuple[str, ...]
    handle_schemas: tuple[str, ...]
    inline_scalars: tuple[str, ...]
    encoding_name: str


def build_structured_checkpoint(
    *,
    epoch_id: int,
    folded_messages: Sequence[BaseMessage],
    handle_store: Any | None = None,
    handle_ids: Sequence[str] | None = None,
    original_goal: str = "",
    edited_files: Sequence[str] = (),
    completed_subgoal: str = "",
    carry_forward_ids: Sequence[str] = (),
    carry_forward_edits: Sequence[str] = (),
    carry_forward_handles: Sequence[str] = (),
    carry_forward_scalars: Sequence[str] = (),
    header_prefix: str = "[EPOCH {epoch_id}]",
    max_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
    encoding_name: str = "cl100k_base",
) -> StructuredCheckpointResult:
    """Deterministically pack structured facts into strictly `<= max_tokens` (default 90).

    Balanced two-pass reservation preserves:
      1. Pinned uppercase IDs/checklist tokens (digit-bearing IDs ranked ahead of header words)
      2. File edit clues (latest edited/written paths)
      3. Recency-ordered active `$hN:kind(n)[k1,k2]` handle schemas from `HandleStore`
      4. Chronologically freshest inline scalar outputs (full `GRANT-V2-8843` values preserved;
         pre-patch config scalars invalidated/superseded after file edits)
    """
    cap = max(24, int(max_tokens))
    msg_texts = [
        _extract_plain_text(strip_bound_reasoning_blocks(m).content) for m in folded_messages
    ]
    pinned = extract_pinned_ids([*carry_forward_ids, original_goal, *msg_texts], limit=8)
    edits = extract_file_edit_clues(folded_messages, [*carry_forward_edits, *edited_files], limit=4)

    # Combine carry-forward + newly referenced handles with NEWEST handles winning recency.
    all_hids: list[str] = []
    for raw in carry_forward_handles:
        for m in (_HANDLE_ID_RE.findall(raw) or [raw]):
            nid = _norm_hid(m)
            if nid:
                all_hids.append(nid)
    for raw in handle_ids or ():
        for m in (_HANDLE_ID_RE.findall(raw) or [raw]):
            nid = _norm_hid(m)
            if nid:
                all_hids.append(nid)
    for txt in msg_texts:
        for m in _HANDLE_ID_RE.findall(txt):
            all_hids.append(_norm_hid(m))

    schemas = extract_handle_schemas(
        all_hids,
        handle_store,
        max_handles=4,
        max_keys=4,
        prefer_recent=True,
    )
    scalars = extract_inline_scalars(
        folded_messages,
        carry_forward_scalars=carry_forward_scalars,
        limit=6,
    )
    subgoal_clean = _normalize_single_line(completed_subgoal)[:28] if completed_subgoal else ""
    header = header_prefix.format(epoch_id=epoch_id)

    kept_ids: list[str] = []
    kept_edits: list[str] = []
    kept_schemas: list[str] = []
    kept_scalars: list[str] = []
    kept_subgoal = ""

    def _compact_edit(item: str) -> str:
        if "/" in item:
            prefix, path_part = item.split(":", 1) if ":" in item else ("edit", item)
            segs = [s for s in path_part.split("/") if s]
            return f"{prefix}:{segs[-1]}" if segs else item
        return item

    def _slim_schema(item: str, max_k: int = 2) -> str:
        if "[" not in item or not item.endswith("]"):
            return item
        head, rest = item.split("[", 1)
        keys = [k.strip() for k in rest[:-1].split(",") if k.strip()]
        return f"{head}[{','.join(keys[:max_k])}]" if keys else head

    def _render(
        ids_: list[str],
        ed_: list[str],
        sc_: list[str],
        val_: list[str],
        sg_: str,
    ) -> str:
        parts = [header]
        if ids_:
            parts.append("ids=" + ",".join(ids_))
        if ed_:
            parts.append("edits=" + ",".join(ed_))
        if sc_:
            parts.append("h=" + ";".join(sc_))
        if val_:
            parts.append("vals=" + ",".join(val_))
        if sg_:
            parts.append("done=" + sg_)
        return " | ".join(parts)

    def _fits(text: str) -> bool:
        return count_tokens(text, encoding_name) <= cap

    # Pass 1: guaranteed balanced slots across all 4 categories (up to 2 each, 3 IDs if compact).
    for item in pinned[:2]:
        cand = [*kept_ids, item]
        if _fits(_render(cand, kept_edits, kept_schemas, kept_scalars, kept_subgoal)):
            kept_ids = cand
    for item in edits[:2]:
        cand = [*kept_edits, _compact_edit(item)]
        if _fits(_render(kept_ids, cand, kept_schemas, kept_scalars, kept_subgoal)):
            kept_edits = cand
    for item in schemas[:2]:
        cand = [*kept_schemas, _slim_schema(item, max_k=2)]
        if _fits(_render(kept_ids, kept_edits, cand, kept_scalars, kept_subgoal)):
            kept_schemas = cand
        else:
            cand_slim = [*kept_schemas, item.split("[", 1)[0]]
            if _fits(_render(kept_ids, kept_edits, cand_slim, kept_scalars, kept_subgoal)):
                kept_schemas = cand_slim
    for item in scalars[:2]:
        cand = [*kept_scalars, item]
        if _fits(_render(kept_ids, kept_edits, kept_schemas, cand, kept_subgoal)):
            kept_scalars = cand

    # Pass 2: opportunistic fill (prioritize remaining digit-bearing pinned IDs, then schemas/scalars).
    for item in pinned[2:6]:
        cand = [*kept_ids, item]
        if _fits(_render(cand, kept_edits, kept_schemas, kept_scalars, kept_subgoal)):
            kept_ids = cand
    for idx_s in range(len(kept_schemas)):
        full_item = schemas[idx_s]
        if kept_schemas[idx_s] != full_item:
            trial = list(kept_schemas)
            trial[idx_s] = full_item
            if _fits(_render(kept_ids, kept_edits, trial, kept_scalars, kept_subgoal)):
                kept_schemas = trial
    for item in edits[2:3]:
        cand = [*kept_edits, _compact_edit(item)]
        if _fits(_render(kept_ids, cand, kept_schemas, kept_scalars, kept_subgoal)):
            kept_edits = cand
    for item in schemas[2:4]:
        cand = [*kept_schemas, _slim_schema(item, max_k=2)]
        if _fits(_render(kept_ids, kept_edits, cand, kept_scalars, kept_subgoal)):
            kept_schemas = cand
        else:
            cand_slim = [*kept_schemas, item.split("[", 1)[0]]
            if _fits(_render(kept_ids, kept_edits, cand_slim, kept_scalars, kept_subgoal)):
                kept_schemas = cand_slim
    for item in scalars[2:6]:
        cand = [*kept_scalars, item]
        if _fits(_render(kept_ids, kept_edits, kept_schemas, cand, kept_subgoal)):
            kept_scalars = cand
    if subgoal_clean and _fits(_render(kept_ids, kept_edits, kept_schemas, kept_scalars, subgoal_clean)):
        kept_subgoal = subgoal_clean

    final_text = _render(kept_ids, kept_edits, kept_schemas, kept_scalars, kept_subgoal)
    tok_count = count_tokens(final_text, encoding_name)
    while tok_count > cap and len(final_text) > len(header):
        final_text = final_text[: max(len(header), len(final_text) - 8)].rstrip()
        tok_count = count_tokens(final_text, encoding_name)

    return StructuredCheckpointResult(
        text=final_text,
        token_count=tok_count,
        pinned_ids=tuple(kept_ids),
        edit_clues=tuple(kept_edits),
        handle_schemas=tuple(kept_schemas),
        inline_scalars=tuple(kept_scalars),
        encoding_name=encoding_name,
    )


def is_post_verify_pass_clean(messages: Sequence[BaseMessage]) -> bool:
    """Return True iff the latest verification/test passed with no subsequent edit, FAIL, or drift."""
    verified_clean = False
    verify_call_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
            for tc in msg.tool_calls:
                name = str(tc.get("name") or "").lower()
                tc_id = str(tc.get("id") or "")
                if (
                    name in _EDIT_OP_NAMES
                    or "edit" in name
                    or "write" in name
                    or "patch" in name
                ):
                    verified_clean = False
                elif any(
                    sub in name
                    for sub in ("test", "verify", "check", "pytest", "unittest", "submit", "validate")
                ):
                    if tc_id:
                        verify_call_ids.add(tc_id)
        elif isinstance(msg, ToolMessage):
            txt = _extract_plain_text(msg.content)
            low = txt.lower()
            has_fail = any(
                tok in low
                for tok in (
                    "test_status=fail",
                    "verify=fail",
                    "assertionerror",
                    "traceback (most recent call last)",
                    "410 gone",
                    "schema_drift",
                )
            ) or low.lstrip().startswith(("error:", "[error]", "fail"))
            if has_fail:
                verified_clean = False
                continue
            tname = str(getattr(msg, "name", "") or "").lower()
            tid = str(getattr(msg, "tool_call_id", "") or "")
            is_verify_msg = (
                bool(tid and tid in verify_call_ids)
                or any(sub in tname for sub in ("test", "verify", "pytest", "unittest", "validate"))
                or "test_status=pass" in low
                or "verify=pass" in low
            )
            if is_verify_msg and any(
                tok in low
                for tok in ("test_status=pass", "verify=pass", "\nok\n", "ok (", "passed")
            ):
                verified_clean = True
    return verified_clean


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
        enable_adaptive_horizon: bool = False,
        use_structured_checkpoints: bool = False,
        max_checkpoint_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
        fold_safety_margin_ratio: float = 0.15,
        fold_min_safety_margin_tokens: float = 120.0,
        max_turns: int = 30,
        provider_or_model: str | None = None,
        breakpoint_pinned_tier1: bool = True,
        suppress_fold_on_verify_pass: bool = False,
        handle_store: Any | None = None,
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
        self.enable_adaptive_horizon = bool(enable_adaptive_horizon)
        self.use_structured_checkpoints = bool(use_structured_checkpoints)
        self.max_checkpoint_tokens = max(24, int(max_checkpoint_tokens))
        self.fold_safety_margin_ratio = float(fold_safety_margin_ratio)
        self.fold_min_safety_margin_tokens = float(fold_min_safety_margin_tokens)
        self.max_turns = max(1, int(max_turns))
        self.provider_or_model = provider_or_model
        self.breakpoint_pinned_tier1 = bool(breakpoint_pinned_tier1)
        self.suppress_fold_on_verify_pass = bool(suppress_fold_on_verify_pass)
        self.handle_store = handle_store
        self._total_ai_turns: int = 0
        self._carry_ids: list[str] = []
        self._carry_edits: list[str] = []
        self._carry_handles: list[str] = []
        self._carry_scalars: list[str] = []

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
            self._total_ai_turns += 1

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
        if self.suppress_fold_on_verify_pass and is_post_verify_pass_clean(self._tier2_messages):
            return False
        if self.fold_account_for_tail_shift:
            if self.enable_adaptive_horizon:
                from strata_react.physics import (
                    FoldingProviderEconomics,
                    infer_observable_phase,
                    should_fold_epoch_adaptive,
                )

                econ = FoldingProviderEconomics(
                    name=self.provider_or_model or "custom",
                    cache_read_price_per_m=self.fold_cache_hit_weight,
                    cache_write_price_per_m=self.fold_write_weight,
                    input_price_per_m=self.fold_write_weight,
                    output_price_per_m=self.fold_write_weight,
                    encoding_name=self.encoding_name,
                )
                tool_names: list[str] = []
                tool_outputs: list[str] = []
                for msg in self._tier2_messages:
                    if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                        for tc in msg.tool_calls:
                            tool_names.append(str(tc.get("name") or ""))
                    elif isinstance(msg, ToolMessage):
                        tool_outputs.append(_extract_plain_text(msg.content))
                phase = infer_observable_phase(tool_names, tool_outputs)
                prompt_text = (
                    _extract_plain_text(self._pinned_task_message.content)
                    if self._pinned_task_message is not None
                    else ""
                )
                dec = should_fold_epoch_adaptive(
                    droppable_tokens=accounting["droppable_tokens"],
                    shifted_tokens=accounting["shifted_tokens"],
                    prior_tier1_tokens=accounting["prior_tier1_tokens"],
                    checkpoint_tokens=fold_checkpoint_tokens,
                    expected_remaining_turns=expected_remaining_turns,
                    economics=econ,
                    safety_margin_ratio=self.fold_safety_margin_ratio,
                    min_safety_margin_tokens=self.fold_min_safety_margin_tokens,
                    min_droppable_tokens=0,
                    breakpoint_pinned_tier1=self.breakpoint_pinned_tier1,
                    enable_adaptive_horizon=True,
                    turn=max(1, self._total_ai_turns),
                    prompt_text=prompt_text,
                    phase=phase,
                    max_turns=self.max_turns,
                )
                return dec.should_fold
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
        bypass_gate: bool = False,
    ) -> EpochCheckpoint | None:
        """Append an immutable EpochCheckpoint to Tier 1 and clear/trim Tier 2 if warranted.

        ``force`` skips the break-even gate and drops all of Tier 2; ``bypass_gate`` skips
        the gate but still keeps the latest tool group.
        """
        if not force and not bypass_gate and not self.should_auto_fold(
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
        if self.use_structured_checkpoints:
            prompt_text = (
                _extract_plain_text(self._pinned_task_message.content)
                if self._pinned_task_message is not None
                else ""
            )
            cp_res = build_structured_checkpoint(
                epoch_id=epoch_id,
                folded_messages=older_msgs,
                handle_store=self.handle_store,
                handle_ids=resolved_handles,
                original_goal=prompt_text,
                completed_subgoal=resolved_subgoal,
                carry_forward_ids=self._carry_ids,
                carry_forward_edits=self._carry_edits,
                carry_forward_handles=self._carry_handles,
                carry_forward_scalars=self._carry_scalars,
                header_prefix="[EPOCH {epoch_id}]",
                max_tokens=self.max_checkpoint_tokens,
                encoding_name=self.encoding_name,
            )
            self._carry_ids = list(dict.fromkeys([*self._carry_ids, *cp_res.pinned_ids]))[:8]
            self._carry_edits = list(dict.fromkeys([*self._carry_edits, *cp_res.edit_clues]))[-4:]
            self._carry_handles = list(dict.fromkeys([*self._carry_handles, *cp_res.handle_schemas]))[-4:]
            self._carry_scalars = list(cp_res.inline_scalars)[:6]
            self._tier1_checkpoints.append(_snapshot_checkpoint(checkpoint))
            self._tier1_blocks.append(cp_res.text)
        else:
            self.append_checkpoint(checkpoint)
        self._tier2_messages = retained_tail
        self._ai_turns_in_epoch = 0
        return _snapshot_checkpoint(checkpoint)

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
            enable_adaptive_horizon=self.enable_adaptive_horizon,
            use_structured_checkpoints=self.use_structured_checkpoints,
            max_checkpoint_tokens=self.max_checkpoint_tokens,
            fold_safety_margin_ratio=self.fold_safety_margin_ratio,
            fold_min_safety_margin_tokens=self.fold_min_safety_margin_tokens,
            max_turns=self.max_turns,
            provider_or_model=self.provider_or_model,
            breakpoint_pinned_tier1=self.breakpoint_pinned_tier1,
            suppress_fold_on_verify_pass=self.suppress_fold_on_verify_pass,
            handle_store=self.handle_store,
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
    "DEFAULT_MAX_CHECKPOINT_TOKENS",
    "LEAF_SUBAGENT_TIER1_5_CONTRACT",
    "MAX_CACHE_BREAKPOINTS",
    "StratifiedContextManager",
    "StructuredCheckpointResult",
    "build_structured_checkpoint",
    "count_tokens",
    "extract_file_edit_clues",
    "extract_handle_schemas",
    "extract_inline_scalars",
    "extract_pinned_ids",
    "is_post_verify_pass_clean",
    "resolve_epoch_folding_policy",
    "strip_bound_reasoning_blocks",
]
