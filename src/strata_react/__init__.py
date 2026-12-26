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
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore
from strata_react.middleware import STRATA_MIDDLEWARE_PROTOCOL, StrataMiddleware
from strata_react.swarm_runtime import DEFAULT_ROLE_CAPSULES, PrefixCoherentSubagentPool

__version__ = "0.4.0"

__all__ = [
    "DEFAULT_ROLE_CAPSULES",
    "EAGExecutor",
    "HandleStore",
    "KernelABI",
    "PrefixCoherentSubagentPool",
    "STRATA_MIDDLEWARE_PROTOCOL",
    "StrataAgentState",
    "StrataMiddleware",
    "StratifiedContextManager",
    "TodoTracker",
    "TurnProgressEntry",
    "__version__",
    "count_tokens",
    "create_strata_agent",
    "make_backend_tools",
    "make_handle_store_for_backend",
    "physics",
    "strip_bound_reasoning_blocks",
    "types",
]
