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
    build_structured_checkpoint,
    count_tokens,
    is_post_verify_pass_clean,
    resolve_epoch_folding_policy,
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore, safe_ast_eval
from strata_react.middleware import STRATA_MIDDLEWARE_PROTOCOL, StrataMiddleware
from strata_react.physics import OnlineHorizonEstimator, should_fold_epoch_adaptive
from strata_react.swarm_runtime import (
    AutoCommitDecision,
    DEFAULT_ROLE_CAPSULES,
    PrefixCoherentSubagentPool,
    SchedulerMetrics,
    evaluate_verified_turn1_commit,
    verify_pool_prefix_coherence,
)
from strata_react.transactional import (
    CascadeDriftMonitor,
    CommitLedger,
    CoWStaggeredCascadeRunner,
    SlackGatedSpecVerifyPolicy,
    TransactionalOverlayBackend,
)
from strata_react.types import OutputContract

__version__ = "0.5.1"

__all__ = [
    "AutoCommitDecision",
    "CascadeDriftMonitor",
    "CoWStaggeredCascadeRunner",
    "CommitLedger",
    "DEFAULT_ROLE_CAPSULES",
    "EAGExecutor",
    "HandleStore",
    "KernelABI",
    "OnlineHorizonEstimator",
    "OutputContract",
    "PrefixCoherentSubagentPool",
    "STRATA_MIDDLEWARE_PROTOCOL",
    "SchedulerMetrics",
    "SlackGatedSpecVerifyPolicy",
    "StrataAgentState",
    "StrataMiddleware",
    "StratifiedContextManager",
    "TodoTracker",
    "TransactionalOverlayBackend",
    "TurnProgressEntry",
    "__version__",
    "build_structured_checkpoint",
    "count_tokens",
    "create_strata_agent",
    "evaluate_verified_turn1_commit",
    "is_post_verify_pass_clean",
    "make_backend_tools",
    "make_handle_store_for_backend",
    "physics",
    "safe_ast_eval",
    "should_fold_epoch_adaptive",
    "strip_bound_reasoning_blocks",
    "types",
    "verify_pool_prefix_coherence",
]
