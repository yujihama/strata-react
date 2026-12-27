"""General safety classification, evidence ledger, idempotent writes, and typed Future Handles.

STRATA-ReAct v0.5 core primitives (domain-agnostic, zero workload hardcoding):
- ``ToolSafetyClass`` & ``classify_tool_safety`` (fail-closed to ``irreversible``).
- ``EvidenceRecord`` & ``EvidenceLedger`` (thread/async-safe SHA-256 provenance,
  post-write verification checks, JSON round-tripping, speculative promotion).
- ``IdempotentWriteGuard`` (per-path duplicate write suppression & conflict tracking).
- ``HandleSelector``, ``SlotExtractor``, ``FutureHandle``, ``PartialExpr``
  (``Const``, ``FutureRef``, ``UnaryOp``, ``BinOp``, ``FormatExpr``),
  ``UnboundFutureError``.
- ``OutputContract``, ``FutureCommitResult``, ``PromptFormatSpec``, and
  ``infer_prompt_output_contract``.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from strata_react.handles import (
    HandleStore,
    _extract_path,
    _parse_json_or_jsonl,
    _tokenize_path,
    canonical_bytes,
    normalize_handle_id,
)

ToolSafetyClass = Literal["read_only", "sandbox_verify", "mutating", "irreversible"]
_VALID_SAFETY_CLASSES: frozenset[str] = frozenset(
    {"read_only", "sandbox_verify", "mutating", "irreversible"}
)
_READ_ONLY_EXACT: frozenset[str] = frozenset(
    {
        "ls",
        "read",
        "grep",
        "glob",
        "ls_dir",
        "read_file",
        "read_text_file",
        "grep_text",
        "inspect_handle",
    }
)
_READ_ONLY_PREFIXES: tuple[str, ...] = (
    "dp.",
    "inspect_",
    "read_",
    "list_",
    "search_",
    "query_",
    "get_",
    "fetch_",
    "find_",
    "lookup_",
    "show_",
    "stat_",
    "describe_",
    "view_",
)
_VERIFY_PREFIXES: tuple[str, ...] = (
    "verify_",
    "check_",
    "lint_",
    "validate_",
    "test_",
    "audit_",
)
_VERIFY_RE = re.compile(r"^run_.*test")
_MUTATING_EXACT: frozenset[str] = frozenset(
    {"write", "write_file", "edit", "edit_file", "patch", "update"}
)
_MUTATING_PREFIXES: tuple[str, ...] = (
    "write_",
    "edit_",
    "patch_",
    "update_",
    "modify_",
    "apply_patch",
    "set_",
    "create_file",
    "replace_",
)
_IRREVERSIBLE_TOKENS: tuple[str, ...] = (
    "delete",
    "remove",
    "drop",
    "destroy",
    "deploy",
    "publish",
    "send",
    "email",
    "http_post",
    "post_",
    "revoke",
    "terminate",
    "charge",
    "refund",
    "transfer",
    "exec_sql",
    "execute_sql",
    "submit_",
)


def normalize_target_key(key: str) -> str:
    """Normalize a workspace path/target key for consistent ledger & guard lookups."""
    cleaned = str(key or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    cleaned = cleaned.lstrip("/")
    return cleaned


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify_tool_safety(tool_name: str, tool_obj: Any = None) -> ToolSafetyClass:
    """Classify a tool's side-effect safety class (fails closed to ``irreversible``)."""
    explicit = getattr(tool_obj, "strata_safety", None)
    if isinstance(explicit, str) and explicit in _VALID_SAFETY_CLASSES:
        return explicit  # type: ignore[return-value]
    meta = getattr(tool_obj, "metadata", None)
    if isinstance(meta, Mapping):
        meta_safety = meta.get("strata_safety")
        if isinstance(meta_safety, str) and meta_safety in _VALID_SAFETY_CLASSES:
            return meta_safety  # type: ignore[return-value]

    name = str(tool_name or "").strip().lower()
    if not name:
        return "irreversible"

    # Explicit irreversible operations take precedence
    if any(tok in name for tok in _IRREVERSIBLE_TOKENS):
        return "irreversible"

    if name in _READ_ONLY_EXACT or name.startswith(_READ_ONLY_PREFIXES):
        return "read_only"

    if name.startswith(_VERIFY_PREFIXES) or _VERIFY_RE.match(name):
        return "sandbox_verify"

    if name in _MUTATING_EXACT or name.startswith(_MUTATING_PREFIXES):
        return "mutating"

    # Unknown side-effecting ops fail closed
    return "irreversible"


# ---------------------------------------------------------------------------
# Evidence Record & Ledger
# ---------------------------------------------------------------------------


@dataclass
class EvidenceRecord:
    """Immutable provenance record for a single tool or backend operation."""

    seq: int
    tool_name: str
    safety_class: ToolSafetyClass
    target_key: str
    args_canonical: str
    content_sha256: str
    handle_id: str | None
    ok: bool
    passed_verification: bool | None
    verified_target_sha256s: dict[str, str]
    start_ns: int
    end_ns: int
    agent_id: str
    scope: Literal["main", "speculative"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "tool_name": self.tool_name,
            "safety_class": self.safety_class,
            "target_key": self.target_key,
            "args_canonical": self.args_canonical,
            "content_sha256": self.content_sha256,
            "handle_id": self.handle_id,
            "ok": self.ok,
            "passed_verification": self.passed_verification,
            "verified_target_sha256s": dict(self.verified_target_sha256s),
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "agent_id": self.agent_id,
            "scope": self.scope,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceRecord:
        return cls(
            seq=int(data.get("seq", 0)),
            tool_name=str(data.get("tool_name", "")),
            safety_class=str(data.get("safety_class", "irreversible")),  # type: ignore[arg-type]
            target_key=normalize_target_key(str(data.get("target_key", ""))),
            args_canonical=str(data.get("args_canonical", "{}")),
            content_sha256=str(data.get("content_sha256", "")),
            handle_id=(str(data["handle_id"]) if data.get("handle_id") is not None else None),
            ok=bool(data.get("ok", False)),
            passed_verification=(
                bool(data["passed_verification"])
                if data.get("passed_verification") is not None
                else None
            ),
            verified_target_sha256s={
                normalize_target_key(str(k)): str(v)
                for k, v in (data.get("verified_target_sha256s") or {}).items()
            },
            start_ns=int(data.get("start_ns", 0)),
            end_ns=int(data.get("end_ns", 0)),
            agent_id=str(data.get("agent_id", "root")),
            scope="speculative" if data.get("scope") == "speculative" else "main",
        )


class EvidenceLedger:
    """Thread- and async-safe append-only SHA-256 evidence ledger."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._records: list[EvidenceRecord] = []
        self._next_seq: int = 1
        self.duplicate_writes_prevented: int = 0
        self.conflicting_writes_count: int = 0

    @property
    def records(self) -> list[EvidenceRecord]:
        with self._lock:
            return list(self._records)

    def record(
        self,
        *,
        tool_name: str,
        safety_class: ToolSafetyClass,
        target_key: str = "",
        args_canonical: str = "{}",
        content_sha256: str = "",
        handle_id: str | None = None,
        ok: bool = True,
        passed_verification: bool | None = None,
        verified_target_sha256s: Mapping[str, str] | None = None,
        start_ns: int | None = None,
        end_ns: int | None = None,
        agent_id: str = "root",
        scope: Literal["main", "speculative"] = "main",
    ) -> EvidenceRecord:
        now = time.perf_counter_ns()
        s_ns = now if start_ns is None else int(start_ns)
        e_ns = now if end_ns is None else int(end_ns)
        norm_verified = {
            normalize_target_key(str(k)): str(v)
            for k, v in (verified_target_sha256s or {}).items()
        }
        with self._lock:
            rec = EvidenceRecord(
                seq=self._next_seq,
                tool_name=tool_name,
                safety_class=safety_class,
                target_key=normalize_target_key(target_key),
                args_canonical=args_canonical,
                content_sha256=content_sha256,
                handle_id=handle_id,
                ok=ok,
                passed_verification=passed_verification,
                verified_target_sha256s=norm_verified,
                start_ns=s_ns,
                end_ns=e_ns,
                agent_id=agent_id,
                scope=scope,
            )
            self._next_seq += 1
            self._records.append(rec)
            return rec

    def latest_write_for(
        self,
        target_key: str,
        scope: Literal["main", "speculative"] = "main",
    ) -> EvidenceRecord | None:
        norm = normalize_target_key(target_key)
        with self._lock:
            for rec in reversed(self._records):
                if (
                    rec.scope == scope
                    and rec.safety_class == "mutating"
                    and rec.ok
                    and rec.target_key == norm
                ):
                    return rec
        return None

    def mutated_targets(
        self,
        scope: Literal["main", "speculative"] = "main",
    ) -> list[str]:
        seen: dict[str, None] = {}
        with self._lock:
            for rec in self._records:
                if rec.scope == scope and rec.safety_class == "mutating" and rec.ok and rec.target_key:
                    seen[rec.target_key] = None
        return list(seen.keys())

    def read_hashes_for(
        self,
        scope: Literal["main", "speculative"] = "main",
    ) -> dict[str, str]:
        """Return ``{normalized_target_key: content_sha256}`` for reads in *scope*."""
        hashes: dict[str, str] = {}
        with self._lock:
            for rec in self._records:
                if (
                    rec.scope == scope
                    and rec.safety_class == "read_only"
                    and rec.ok
                    and rec.target_key
                    and rec.content_sha256
                ):
                    hashes[rec.target_key] = rec.content_sha256
        return hashes

    def has_valid_post_write_verification(
        self,
        scope: Literal["main", "speculative"] = "main",
    ) -> tuple[bool, str]:
        """Verify every mutated target in *scope* has a fresh passing post-write check."""
        with self._lock:
            last_writes: dict[str, EvidenceRecord] = {}
            verifications: list[EvidenceRecord] = []
            for rec in self._records:
                if rec.scope != scope or not rec.ok:
                    continue
                if rec.safety_class == "mutating":
                    key = rec.target_key or f"__unnamed__:{rec.tool_name}"
                    last_writes[key] = rec
                elif rec.safety_class == "sandbox_verify":
                    verifications.append(rec)

        if not last_writes:
            return True, "no_writes"

        for target_key, last_write in last_writes.items():
            matched = False
            for ver in verifications:
                if ver.start_ns < last_write.end_ns:
                    continue
                if ver.passed_verification is not True:
                    continue
                if ver.verified_target_sha256s:
                    if target_key in ver.verified_target_sha256s:
                        if (
                            last_write.content_sha256
                            and ver.verified_target_sha256s[target_key] != last_write.content_sha256
                        ):
                            continue
                    elif not (
                        target_key.startswith("__unnamed__:")
                        or target_key.startswith("__tool__:")
                    ):
                        # Disk snapshot was recorded and did not include this mutated target
                        continue
                matched = True
                break
            if not matched:
                return False, f"missing_valid_post_write_verification:{target_key}"
        return True, "ok"

    def promote_speculative_records(
        self,
        records: Sequence[EvidenceRecord],
        expected_hashes: Mapping[str, str],
    ) -> list[EvidenceRecord]:
        """Atomically promote read/verify speculative records whose hashes match mainline."""
        norm_expected = {normalize_target_key(str(k)): str(v) for k, v in expected_hashes.items()}
        for rec in records:
            if rec.safety_class in {"mutating", "irreversible"}:
                return []
            if rec.target_key in norm_expected:
                if rec.content_sha256 != norm_expected[rec.target_key]:
                    return []

        promoted: list[EvidenceRecord] = []
        with self._lock:
            for rec in records:
                copied = EvidenceRecord(
                    seq=self._next_seq,
                    tool_name=rec.tool_name,
                    safety_class=rec.safety_class,
                    target_key=rec.target_key,
                    args_canonical=rec.args_canonical,
                    content_sha256=rec.content_sha256,
                    handle_id=rec.handle_id,
                    ok=rec.ok,
                    passed_verification=rec.passed_verification,
                    verified_target_sha256s=dict(rec.verified_target_sha256s),
                    start_ns=rec.start_ns,
                    end_ns=rec.end_ns,
                    agent_id=rec.agent_id,
                    scope="main",
                )
                self._next_seq += 1
                self._records.append(copied)
                promoted.append(copied)
        return promoted

    def export_summary(self) -> dict[str, Any]:
        with self._lock:
            by_safety: dict[str, int] = {}
            read_targets: set[str] = set()
            mutated_targets: set[str] = set()
            agents: set[str] = set()
            main_count = 0
            spec_count = 0
            ver_count = 0
            ver_passed = 0
            for rec in self._records:
                by_safety[rec.safety_class] = by_safety.get(rec.safety_class, 0) + 1
                agents.add(rec.agent_id)
                if rec.scope == "main":
                    main_count += 1
                else:
                    spec_count += 1
                if rec.safety_class == "read_only" and rec.ok and rec.target_key:
                    read_targets.add(rec.target_key)
                if rec.safety_class == "mutating" and rec.ok and rec.target_key:
                    mutated_targets.add(rec.target_key)
                if rec.safety_class == "sandbox_verify":
                    ver_count += 1
                    if rec.passed_verification is True:
                        ver_passed += 1
            dup = self.duplicate_writes_prevented
            conf = self.conflicting_writes_count
            total = len(self._records)

        ver_ok, ver_reason = self.has_valid_post_write_verification(scope="main")
        return {
            "total_records": total,
            "main_records": main_count,
            "speculative_records": spec_count,
            "by_safety_class": dict(sorted(by_safety.items())),
            "read_targets": sorted(read_targets),
            "mutated_targets": sorted(mutated_targets),
            "verification_records": ver_count,
            "passed_verifications": ver_passed,
            "duplicate_writes_prevented": dup,
            "conflicting_writes_count": conf,
            "post_write_verification_ok": ver_ok,
            "post_write_verification_reason": ver_reason,
            "agents": sorted(agents),
        }

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "next_seq": self._next_seq,
                "duplicate_writes_prevented": self.duplicate_writes_prevented,
                "conflicting_writes_count": self.conflicting_writes_count,
                "records": [r.to_dict() for r in self._records],
            }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EvidenceLedger:
        ledger = cls()
        recs = [EvidenceRecord.from_dict(item) for item in (data.get("records") or [])]
        ledger._records = recs
        max_seq = max((r.seq for r in recs), default=0)
        ledger._next_seq = max(int(data.get("next_seq", 1)), max_seq + 1)
        ledger.duplicate_writes_prevented = int(data.get("duplicate_writes_prevented", 0))
        ledger.conflicting_writes_count = int(data.get("conflicting_writes_count", 0))
        return ledger


# ---------------------------------------------------------------------------
# Idempotent Write Guard
# ---------------------------------------------------------------------------


class IdempotentWriteGuard:
    """Per-path idempotency and conflict guard backed by an ``EvidenceLedger``."""

    def __init__(
        self,
        ledger: EvidenceLedger,
        *,
        reject_conflicting_writes: bool = False,
    ) -> None:
        self.ledger = ledger
        self.reject_conflicting_writes = reject_conflicting_writes

    def check_before_write(
        self,
        target_key: str,
        proposed_sha256: str,
        *,
        current_disk_sha256: str = "",
        scope: Literal["main", "speculative"] = "main",
    ) -> tuple[Literal["proceed", "skip_duplicate", "reject_conflict"], str]:
        if scope != "main":
            return "proceed", ""
        norm_key = normalize_target_key(target_key)
        if not norm_key or not proposed_sha256:
            return "proceed", ""
        last = self.ledger.latest_write_for(norm_key, scope="main")
        if last is None:
            # Suppress redundant writes when an earlier mainline mutator (e.g. a
            # no-path helper tool) already produced these exact bytes on disk.
            if (
                current_disk_sha256
                and current_disk_sha256 == proposed_sha256
                and self.ledger.mutated_targets(scope="main")
            ):
                with self.ledger._lock:
                    self.ledger.duplicate_writes_prevented += 1
                return (
                    "skip_duplicate",
                    f"Idempotent write skipped: {norm_key} on disk already has sha256={proposed_sha256[:12]}.",
                )
            return "proceed", ""
        if last.content_sha256 and last.content_sha256 == proposed_sha256:
            with self.ledger._lock:
                self.ledger.duplicate_writes_prevented += 1
            return (
                "skip_duplicate",
                f"Idempotent write skipped: {norm_key} already written with sha256={proposed_sha256[:12]}.",
            )
        with self.ledger._lock:
            self.ledger.conflicting_writes_count += 1
        if self.reject_conflicting_writes:
            return (
                "reject_conflict",
                f"Conflicting write rejected: {norm_key} already has sha256={last.content_sha256[:12]}, got {proposed_sha256[:12]}.",
            )
        return "proceed", f"conflicting_write:{norm_key}"

    def record_after_write(
        self,
        *,
        tool_name: str,
        target_key: str,
        args_canonical: str,
        content_sha256: str,
        handle_id: str | None = None,
        ok: bool = True,
        start_ns: int | None = None,
        end_ns: int | None = None,
        agent_id: str = "root",
        scope: Literal["main", "speculative"] = "main",
    ) -> EvidenceRecord:
        return self.ledger.record(
            tool_name=tool_name,
            safety_class="mutating",
            target_key=target_key,
            args_canonical=args_canonical,
            content_sha256=content_sha256,
            handle_id=handle_id,
            ok=ok,
            passed_verification=None,
            start_ns=start_ns,
            end_ns=end_ns,
            agent_id=agent_id,
            scope=scope,
        )


# ---------------------------------------------------------------------------
# Future Handles, Selectors, Slot Extractors, & Partial Expressions
# ---------------------------------------------------------------------------


class UnboundFutureError(ValueError):
    """Raised when ``PartialExpr.eval_strict`` encounters an unresolved ``FutureRef``."""


@dataclass(frozen=True)
class HandleSelector:
    handle_id: str | None = None
    tool_name: str | None = None
    target_contains: str | None = None
    path_suffix: str | None = None
    arg_equals: dict[str, Any] = field(default_factory=dict)

    def matches_record(self, rec: EvidenceRecord) -> bool:
        if self.handle_id is not None:
            want = normalize_handle_id(self.handle_id)
            got = normalize_handle_id(rec.handle_id or "")
            if got != want:
                return False
        if self.tool_name is not None and rec.tool_name != self.tool_name:
            return False
        if self.target_contains is not None:
            needle = self.target_contains.lower().replace("\\", "/")
            if needle not in rec.target_key.lower() and needle not in rec.args_canonical.lower():
                return False
        if self.path_suffix is not None:
            suffix = self.path_suffix.lower().replace("\\", "/").lstrip("/")
            if not rec.target_key.lower().endswith(suffix):
                return False
        if self.arg_equals:
            try:
                parsed_args = json.loads(rec.args_canonical) if rec.args_canonical else {}
            except (json.JSONDecodeError, ValueError):
                parsed_args = {}
            if not isinstance(parsed_args, Mapping):
                return False
            for k, v in self.arg_equals.items():
                if parsed_args.get(k) != v:
                    return False
        return True


@dataclass(frozen=True)
class SlotExtractor:
    kind: Literal["json_path", "regex", "kv", "status_token", "post_write_file_regex"]
    pattern_or_path: str
    group: int | str = 1
    value_type: Literal["str", "int", "float", "bool", "json"] = "str"


@dataclass(frozen=True)
class FutureHandle:
    """Declarative late-bound reference (``$future.<slot>``) resolved at commit time."""

    slot: str
    selector: HandleSelector
    extractor: SlotExtractor
    required: bool = True
    default: Any = None

    @property
    def ref(self) -> str:
        return f"$future.{self.slot}"


def _coerce_value(raw: Any, value_type: Literal["str", "int", "float", "bool", "json"]) -> Any:
    if value_type == "str":
        return str(raw)
    if value_type == "int":
        if isinstance(raw, bool):
            raise ValueError(f"Cannot coerce bool {raw!r} to int")
        if isinstance(raw, int):
            return raw
        cleaned = str(raw).strip().replace(",", "")
        return int(cleaned)
    if value_type == "float":
        if isinstance(raw, bool):
            raise ValueError(f"Cannot coerce bool {raw!r} to float")
        if isinstance(raw, (int, float)):
            return float(raw)
        cleaned = str(raw).strip().replace(",", "")
        return float(cleaned)
    if value_type == "bool":
        if isinstance(raw, bool):
            return raw
        low = str(raw).strip().lower()
        if low in {"true", "1", "yes"}:
            return True
        if low in {"false", "0", "no"}:
            return False
        raise ValueError(f"Cannot coerce {raw!r} to bool")
    if value_type == "json":
        if isinstance(raw, str):
            return json.loads(raw)
        json.dumps(raw)
        return raw
    raise ValueError(f"Unsupported value_type: {value_type!r}")


def _extract_slot_value(
    raw: Any,
    extractor: SlotExtractor,
    *,
    target_key: str = "",
    root_dir: Path | None = None,
) -> tuple[bool, Any, str]:
    """Return ``(found, coerced_value, error_reason)``."""
    kind = extractor.kind
    pat = extractor.pattern_or_path

    if kind == "json_path":
        parsed = _parse_json_or_jsonl(raw)
        if not isinstance(parsed, (Mapping, list)):
            return False, None, ""
        val = _extract_path(parsed, _tokenize_path(pat))
        if val is None:
            return False, None, ""
        try:
            return True, _coerce_value(val, extractor.value_type), ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return False, None, f"coercion:{exc}"

    text = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False, default=str)

    if kind == "post_write_file_regex":
        file_rel = target_key
        rx_pattern = pat
        if "::" in pat:
            file_rel, rx_pattern = pat.split("::", 1)
        source_text = text
        if root_dir is not None and file_rel:
            candidate = (root_dir / normalize_target_key(file_rel)).resolve()
            if candidate.is_file():
                source_text = candidate.read_text(encoding="utf-8", errors="replace")
        m = re.search(rx_pattern, source_text, re.MULTILINE)
        if m is None:
            return False, None, ""
        try:
            grp = m.group(extractor.group)
        except IndexError:
            grp = m.group(0)
        try:
            return True, _coerce_value(grp, extractor.value_type), ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return False, None, f"coercion:{exc}"

    if kind == "regex":
        m = re.search(pat, text, re.MULTILINE)
        if m is None:
            return False, None, ""
        try:
            grp = m.group(extractor.group)
        except IndexError:
            grp = m.group(0)
        try:
            return True, _coerce_value(grp, extractor.value_type), ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return False, None, f"coercion:{exc}"

    if kind == "kv":
        rx = re.compile(
            rf"\b{re.escape(pat)}\b\s*(?:=|:)\s*[`\"']?([^,\s;\n`\"']+)[`\"']?",
            re.IGNORECASE,
        )
        m = rx.search(text)
        if m is None:
            return False, None, ""
        try:
            return True, _coerce_value(m.group(1), extractor.value_type), ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return False, None, f"coercion:{exc}"

    if kind == "status_token":
        m = re.search(pat, text, re.IGNORECASE)
        if m is None:
            return False, None, ""
        try:
            tok = m.group(extractor.group)
        except IndexError:
            tok = m.group(0)
        try:
            return True, _coerce_value(tok, extractor.value_type), ""
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            return False, None, f"coercion:{exc}"

    return False, None, f"unknown_extractor_kind:{kind}"


class PartialExpr:
    """Base class for partially evaluatable expressions over ``FutureHandle`` slots."""

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        raise NotImplementedError

    def unbound_slots(self) -> set[str]:
        raise NotImplementedError

    def is_resolved(self) -> bool:
        return isinstance(self, Const)

    def eval_strict(self, bindings: Mapping[str, Any]) -> Any:
        folded = self.partial_eval(bindings)
        if isinstance(folded, Const):
            return folded.value
        raise UnboundFutureError(f"Unresolved future slots: {sorted(folded.unbound_slots())}")


@dataclass(frozen=True)
class Const(PartialExpr):
    value: Any

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        return self

    def unbound_slots(self) -> set[str]:
        return set()


@dataclass(frozen=True)
class FutureRef(PartialExpr):
    slot: str

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        if self.slot in bindings:
            return Const(bindings[self.slot])
        return self

    def unbound_slots(self) -> set[str]:
        return {self.slot}


@dataclass(frozen=True)
class UnaryOp(PartialExpr):
    op: Literal["neg", "not", "abs", "str", "int", "float"]
    operand: PartialExpr

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        sub = self.operand.partial_eval(bindings)
        if not isinstance(sub, Const):
            return UnaryOp(self.op, sub)
        v = sub.value
        if self.op == "neg":
            return Const(-v)
        if self.op == "not":
            return Const(not v)
        if self.op == "abs":
            return Const(abs(v))
        if self.op == "str":
            return Const(str(v))
        if self.op == "int":
            return Const(int(v))
        if self.op == "float":
            return Const(float(v))
        raise ValueError(f"Unsupported UnaryOp: {self.op!r}")

    def unbound_slots(self) -> set[str]:
        return self.operand.unbound_slots()


@dataclass(frozen=True)
class BinOp(PartialExpr):
    op: Literal[
        "add",
        "sub",
        "mul",
        "div",
        "floordiv",
        "mod",
        "eq",
        "ne",
        "lt",
        "lte",
        "gt",
        "gte",
        "and",
        "or",
        "concat",
    ]
    left: PartialExpr
    right: PartialExpr

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        lv = self.left.partial_eval(bindings)
        rv = self.right.partial_eval(bindings)
        if not (isinstance(lv, Const) and isinstance(rv, Const)):
            return BinOp(self.op, lv, rv)
        a, b = lv.value, rv.value
        if self.op == "add":
            return Const(a + b)
        if self.op == "sub":
            return Const(a - b)
        if self.op == "mul":
            return Const(a * b)
        if self.op == "div":
            return Const(a / b)
        if self.op == "floordiv":
            return Const(a // b)
        if self.op == "mod":
            return Const(a % b)
        if self.op == "eq":
            return Const(a == b)
        if self.op == "ne":
            return Const(a != b)
        if self.op == "lt":
            return Const(a < b)
        if self.op == "lte":
            return Const(a <= b)
        if self.op == "gt":
            return Const(a > b)
        if self.op == "gte":
            return Const(a >= b)
        if self.op == "and":
            return Const(bool(a) and bool(b))
        if self.op == "or":
            return Const(bool(a) or bool(b))
        if self.op == "concat":
            return Const(f"{a}{b}")
        raise ValueError(f"Unsupported BinOp: {self.op!r}")

    def unbound_slots(self) -> set[str]:
        return self.left.unbound_slots() | self.right.unbound_slots()


@dataclass(frozen=True)
class FormatExpr(PartialExpr):
    template: str
    parts: dict[str, PartialExpr]

    def partial_eval(self, bindings: Mapping[str, Any]) -> PartialExpr:
        folded_parts = {k: expr.partial_eval(bindings) for k, expr in self.parts.items()}
        if all(isinstance(expr, Const) for expr in folded_parts.values()):
            values = {k: expr.value for k, expr in folded_parts.items()}  # type: ignore[attr-defined]
            return Const(self.template.format(**values))
        return FormatExpr(self.template, folded_parts)

    def unbound_slots(self) -> set[str]:
        missing: set[str] = set()
        for expr in self.parts.values():
            missing |= expr.unbound_slots()
        return missing


# ---------------------------------------------------------------------------
# Prompt Format Inference & Output Contract Commit Gate
# ---------------------------------------------------------------------------

_NARRATIVE_PROMPT_RE = re.compile(
    r"\b(?:explain\s+why|narrative|essay|memo|postmortem|trade[- ]?offs?|"
    r"pros\s+and\s+cons|architectural|free[- ]?form|discuss|walk\s+through|"
    r"justify|rationale|open[- ]?ended|essay-style|design\s+critique)\b",
    re.IGNORECASE,
)
_JSON_PROMPT_RE = re.compile(
    r"\b(?:return\s+(?:only\s+)?(?:valid\s+)?json|output\s+(?:only\s+)?(?:valid\s+)?json|"
    r"json\s+object\s+with\s+keys?|respond\s+(?:only\s+)?in\s+(?:valid\s+)?json|strict\s+json)\b",
    re.IGNORECASE,
)
_RIGID_TEMPLATE_RE = re.compile(
    r"\b(?:respond\s+only\s+with|exact\s+format\s*:|strictly\s+output|"
    r"key\s*=\s*value|output\s+format\s*:)\b",
    re.IGNORECASE,
)
_BACKTICK_FIELD_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.-]{0,40})`")


@dataclass(frozen=True)
class PromptFormatSpec:
    format_kind: Literal["json", "kv", "template", "concise_facts"]
    required_fields: tuple[str, ...] = ()
    raw_hint: str = ""


def is_narrative_prompt(user_prompt: str) -> bool:
    """Return True if *user_prompt* asks for open-ended prose/trade-off reasoning."""
    return bool(user_prompt and _NARRATIVE_PROMPT_RE.search(user_prompt))


def infer_prompt_output_contract(user_prompt: str) -> PromptFormatSpec | None:
    """Infer an explicit rigid output schema from *user_prompt*, or ``None`` for prose."""
    if not user_prompt or not user_prompt.strip():
        return None
    if is_narrative_prompt(user_prompt):
        return None
    if _JSON_PROMPT_RE.search(user_prompt):
        fields = tuple(dict.fromkeys(_BACKTICK_FIELD_RE.findall(user_prompt)))[:12]
        return PromptFormatSpec(format_kind="json", required_fields=fields, raw_hint="json")
    if _RIGID_TEMPLATE_RE.search(user_prompt):
        fields = tuple(dict.fromkeys(_BACKTICK_FIELD_RE.findall(user_prompt)))[:12]
        kind: Literal["kv", "template"] = "kv" if "key=value" in user_prompt.lower().replace(" ", "") else "template"
        return PromptFormatSpec(format_kind=kind, required_fields=fields, raw_hint=kind)
    return None


@dataclass
class FutureCommitResult:
    committed: bool
    rendered_text: str
    bound_values: dict[str, Any]
    provenance: dict[str, dict[str, Any]]
    fallback_reason: str


@dataclass
class OutputContract:
    """Deterministic commit-time binder rendering verified mainline futures."""

    template: str | PartialExpr
    futures: tuple[FutureHandle, ...] = ()
    expressions: dict[str, PartialExpr] = field(default_factory=dict)
    require_post_write_verification: bool = True
    allow_with_narrative_prompt: bool = False
    root_dir: str | Path | None = None

    def try_bind_and_render(
        self,
        store: HandleStore,
        ledger: EvidenceLedger,
        envelopes: Sequence[Any] = (),
        user_prompt: str = "",
    ) -> FutureCommitResult:
        # 1. Free-form / narrative prompts fall back cleanly to the root LLM
        if user_prompt and not self.allow_with_narrative_prompt and is_narrative_prompt(user_prompt):
            return FutureCommitResult(
                committed=False,
                rendered_text="",
                bound_values={},
                provenance={},
                fallback_reason="narrative_prompt_requires_root_llm",
            )

        # 2. Every non-hedge-loser subagent envelope must have status == "ok"
        for env in envelopes:
            digest = str(getattr(env, "digest", "") or "")
            if digest.startswith("cancelled_by_hedge_winner:"):
                continue
            status = getattr(env, "status", None)
            if status != "ok":
                tid = getattr(env, "task_id", "unknown")
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values={},
                    provenance={},
                    fallback_reason=f"subagent_not_ok:{tid}:{status}",
                )

        # 3. Conflicting mainline writes block deterministic commit
        if ledger.conflicting_writes_count > 0:
            return FutureCommitResult(
                committed=False,
                rendered_text="",
                bound_values={},
                provenance={},
                fallback_reason=f"conflicting_writes:{ledger.conflicting_writes_count}",
            )

        # 4. Require fresh, passing post-write verification when mutations occurred,
        # and never short-circuit when the latest mainline verification failed (even with w=0).
        if self.require_post_write_verification:
            ok_ver, ver_reason = ledger.has_valid_post_write_verification(scope="main")
            if not ok_ver:
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values={},
                    provenance={},
                    fallback_reason=ver_reason,
                )
            main_verifications = [
                r
                for r in ledger.records
                if r.scope == "main" and r.safety_class == "sandbox_verify"
            ]
            if main_verifications and main_verifications[-1].passed_verification is False:
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values={},
                    provenance={},
                    fallback_reason="latest_verification_failed",
                )

        all_recs = ledger.records
        bound: dict[str, Any] = {}
        provenance: dict[str, dict[str, Any]] = {}
        root_path = Path(self.root_dir) if self.root_dir is not None else None

        # 5. Bind each FutureHandle strictly from mainline ok=True evidence
        for fh in self.futures:
            main_matches = [
                r for r in all_recs if r.scope == "main" and r.ok and fh.selector.matches_record(r)
            ]
            spec_matches = [
                r for r in all_recs if r.scope == "speculative" and fh.selector.matches_record(r)
            ]

            extracted_candidates: list[tuple[Any, dict[str, Any]]] = []
            coercion_err = ""

            if main_matches:
                for rec in main_matches:
                    raw: Any = None
                    if rec.handle_id and store.has(rec.handle_id):
                        raw = store.get_raw(rec.handle_id)
                    elif fh.extractor.kind != "post_write_file_regex":
                        continue
                    found, val, err = _extract_slot_value(
                        raw,
                        fh.extractor,
                        target_key=rec.target_key,
                        root_dir=root_path,
                    )
                    if err:
                        coercion_err = err
                        break
                    if found:
                        extracted_candidates.append(
                            (
                                val,
                                {
                                    "handle_id": rec.handle_id,
                                    "seq": rec.seq,
                                    "sha256": rec.content_sha256,
                                    "tool_name": rec.tool_name,
                                    "target_key": rec.target_key,
                                    "scope": rec.scope,
                                },
                            )
                        )
            elif fh.selector.handle_id is not None and not spec_matches:
                # Direct HandleStore fallback ONLY when no speculative/failed record owns that ID
                want = normalize_handle_id(fh.selector.handle_id)
                owned_failed_or_spec = any(
                    normalize_handle_id(r.handle_id or "") == want
                    and (r.scope != "main" or not r.ok)
                    for r in all_recs
                )
                if not owned_failed_or_spec and store.has(want):
                    digest = store.get_digest(want)
                    raw = store.get_raw(want)
                    found, val, err = _extract_slot_value(
                        raw, fh.extractor, target_key="", root_dir=root_path
                    )
                    if err:
                        coercion_err = err
                    elif found:
                        extracted_candidates.append(
                            (
                                val,
                                {
                                    "handle_id": digest.handle_id,
                                    "seq": None,
                                    "sha256": digest.sha256,
                                    "tool_name": "handle_store",
                                    "target_key": "",
                                    "scope": "main",
                                },
                            )
                        )

            if coercion_err:
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values=bound,
                    provenance=provenance,
                    fallback_reason=f"type_coercion_error:{fh.slot}:{coercion_err}",
                )

            if not extracted_candidates:
                if fh.required:
                    reason = (
                        f"speculative_only_future:{fh.slot}"
                        if spec_matches
                        else f"unbound_future:{fh.slot}"
                    )
                    return FutureCommitResult(
                        committed=False,
                        rendered_text="",
                        bound_values=bound,
                        provenance=provenance,
                        fallback_reason=reason,
                    )
                bound[fh.slot] = fh.default
                continue

            # Reject conflicting distinct values across mainline handles
            canon_values = {canonical_bytes(val) for val, _prov in extracted_candidates}
            if len(canon_values) > 1:
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values=bound,
                    provenance=provenance,
                    fallback_reason=f"conflicting_future_values:{fh.slot}",
                )

            chosen_val, chosen_prov = extracted_candidates[-1]
            bound[fh.slot] = chosen_val
            provenance[fh.slot] = chosen_prov

        # 6. Evaluate derived partial expressions strictly
        for expr_name, expr in self.expressions.items():
            try:
                bound[expr_name] = expr.eval_strict(bound)
            except UnboundFutureError as exc:
                return FutureCommitResult(
                    committed=False,
                    rendered_text="",
                    bound_values=bound,
                    provenance=provenance,
                    fallback_reason=f"unbound_expression:{expr_name}:{exc}",
                )

        # 7. Render final output text
        try:
            if isinstance(self.template, PartialExpr):
                rendered = str(self.template.eval_strict(bound))
            else:
                rendered = self.template.format(**bound)
        except (UnboundFutureError, KeyError, ValueError) as exc:
            return FutureCommitResult(
                committed=False,
                rendered_text="",
                bound_values=bound,
                provenance=provenance,
                fallback_reason=f"template_render_error:{exc}",
            )

        return FutureCommitResult(
            committed=True,
            rendered_text=rendered,
            bound_values=bound,
            provenance=provenance,
            fallback_reason="ok",
        )


__all__ = [
    "BinOp",
    "Const",
    "EvidenceLedger",
    "EvidenceRecord",
    "FormatExpr",
    "FutureCommitResult",
    "FutureHandle",
    "FutureRef",
    "HandleSelector",
    "IdempotentWriteGuard",
    "OutputContract",
    "PartialExpr",
    "PromptFormatSpec",
    "SlotExtractor",
    "ToolSafetyClass",
    "UnboundFutureError",
    "UnaryOp",
    "classify_tool_safety",
    "infer_prompt_output_contract",
    "is_narrative_prompt",
    "normalize_target_key",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
]
