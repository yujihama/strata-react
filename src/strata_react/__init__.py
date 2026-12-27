"""STRATA-ReAct public API."""

from strata_react import physics, types
from strata_react.abi import KernelABI, TodoTracker, TurnProgressEntry
from strata_react.agent import (
    StrataAgentState,
    create_strata_agent,
    make_backend_tools,
    make_handle_store_for_backend,
)
from strata_react.eag import EAGExecutor
from strata_react.epochs import (
    StratifiedContextManager,
    count_tokens,
    extract_model_name,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.escalation import (
    EscalationPolicy,
    WorkspaceSnapshotter,
    create_escalating_strata_agent,
)
from strata_react.futures import (
    EvidenceLedger,
    EvidenceRecord,
    FutureHandle,
    HandleSelector,
    IdempotentWriteGuard,
    OutputContract,
    PartialExpr,
    SlotExtractor,
)
from strata_react.handles import HandleStore
from strata_react.middleware import STRATA_MIDDLEWARE_PROTOCOL, StrataMiddleware
from strata_react.swarm_runtime import DEFAULT_ROLE_CAPSULES, PrefixCoherentSubagentPool

__version__ = "0.5.0"

__all__ = [
    "DEFAULT_ROLE_CAPSULES",
    "EAGExecutor",
    "EscalationPolicy",
    "EvidenceLedger",
    "EvidenceRecord",
    "FutureHandle",
    "HandleSelector",
    "HandleStore",
    "IdempotentWriteGuard",
    "KernelABI",
    "OutputContract",
    "PartialExpr",
    "PrefixCoherentSubagentPool",
    "STRATA_MIDDLEWARE_PROTOCOL",
    "SlotExtractor",
    "StrataAgentState",
    "StrataMiddleware",
    "StratifiedContextManager",
    "TodoTracker",
    "TurnProgressEntry",
    "WorkspaceSnapshotter",
    "__version__",
    "count_tokens",
    "create_escalating_strata_agent",
    "create_strata_agent",
    "extract_model_name",
    "make_backend_tools",
    "make_handle_store_for_backend",
    "physics",
    "resolve_epoch_folding_policy",
    "strip_bound_reasoning_blocks",
    "types",
]
