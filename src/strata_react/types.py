from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal


def _normalize_oneline(text: str, max_chars: int) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    if max_chars <= 3:
        return collapsed[:max_chars]
    return collapsed[: max_chars - 3].rstrip() + "..."


@dataclass
class HandleDigest:
    handle_id: str
    uri: str
    kind: str
    byte_size: int
    item_count: int
    schema_summary: str
    preview: str
    sha256: str

    def to_compact_prompt(self) -> str:
        """Render a deterministic ~35-60 token structural digest line."""
        hid = self.handle_id if self.handle_id.startswith("$") else f"${self.handle_id}"
        short_sha = self.sha256[:8]
        schema = _normalize_oneline(self.schema_summary, 72)
        preview = _normalize_oneline(self.preview, 96)
        return (
            f"{hid} [{self.kind} | {self.byte_size}B | {self.item_count} items | sha:{short_sha}] "
            f"schema={schema} preview={preview}"
        )


@dataclass
class EpistemicGuard:
    kind: Literal["non_empty", "max_items", "min_items", "contains", "not_error", "json_has_keys"]
    params: dict[str, Any] = field(default_factory=dict)
    on_fail: Literal["abort_branch", "abort_all"] = "abort_branch"


@dataclass
class EAGNode:
    node_id: str
    op: str
    args: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    guards: list[EpistemicGuard] = field(default_factory=list)
    speculative: bool = False


@dataclass
class EAGPlan:
    nodes: list[EAGNode]
    goal_note: str = ""
    fold_epoch_on_success: bool = False
    completed_subgoal: str = ""


@dataclass
class EAGExecutionReport:
    completed_nodes: dict[str, HandleDigest]
    tripped_guard: dict[str, Any] | None
    skipped_nodes: list[str]
    wall_time_ms: float
    critical_path_ms: float
    raw_bytes_offloaded: int

    def to_control_plane_observation(self) -> str:
        """Render a compact control-plane observation referencing only handle digests."""
        status = "GUARD_TRIPPED" if self.tripped_guard is not None else "OK"
        lines = [
            (
                f"EAG_REPORT [{status}] completed={len(self.completed_nodes)} "
                f"skipped={len(self.skipped_nodes)} wall_ms={self.wall_time_ms:.1f} "
                f"crit_ms={self.critical_path_ms:.1f} offloaded={self.raw_bytes_offloaded}B"
            )
        ]
        for node_id, digest in self.completed_nodes.items():
            lines.append(f"  {node_id}: {digest.to_compact_prompt()}")
        if self.tripped_guard is not None:
            node = self.tripped_guard.get("node_id", "unknown")
            guard_kind = self.tripped_guard.get("guard", self.tripped_guard.get("kind", "unknown"))
            reason = _normalize_oneline(str(self.tripped_guard.get("reason", "")), 96)
            lines.append(f"  tripped_guard: node={node} kind={guard_kind} reason={reason}")
        if self.skipped_nodes:
            lines.append(f"  skipped: {', '.join(self.skipped_nodes)}")
        return "\n".join(lines)


@dataclass
class EpochCheckpoint:
    epoch_id: int
    completed_subgoal: str
    verified_facts: list[str]
    active_handles: list[str]
    next_objective: str

    def render_immutable_block(self) -> str:
        """Render a canonical deterministic ~50-token immutable Tier-1 checkpoint block."""
        subgoal = _normalize_oneline(self.completed_subgoal, 64)
        facts = "; ".join(_normalize_oneline(f, 48) for f in self.verified_facts[:4]) or "none"
        handles = ",".join(
            h if h.startswith("$") else f"${h}" for h in (x.strip() for x in self.active_handles) if h
        ) or "none"
        nxt = _normalize_oneline(self.next_objective, 56)
        return (
            f"[EPOCH {self.epoch_id}] done={subgoal} | facts={facts} "
            f"| handles={handles} | next={nxt}"
        )


@dataclass
class SubagentTaskSpec:
    task_id: str
    role: str
    objective: str
    input_handles: list[str] = field(default_factory=list)
    max_turns: int = 4
    hedge_group: str | None = None


@dataclass
class SubagentContractEnvelope:
    task_id: str
    status: Literal["ok", "partial", "surprise", "failed"]
    digest: str
    output_handles: list[HandleDigest]
    confidence: float
    wall_time_ms: float = 0.0


@dataclass(frozen=True)
class OutputContract:
    """Declarative evidence-backed finalizer contract (zero task-specific hardcoding)."""

    template: str
    extractors: Mapping[str, Callable[[Any], Any] | str]
    required_paths_read: Sequence[str] = ()
    require_verification_pass: bool = True
    verification_op_prefixes: tuple[str, ...] = ("verify", "run_", "test")
