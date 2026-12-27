"""Phase-1 prototype for STRATA-ReAct v0.5 Track 1: Event-Driven Heterogeneous DAG Runtime."""

from .scheduler import (
    PrefixCoherentSubagentPoolV05,
    SchedulerMetrics,
    TaskScheduleEvent,
    compute_dag_priorities,
    verify_pool_prefix_coherence,
)
from .stats import (
    bootstrap_ci_mean,
    paired_comparison,
    sign_test_two_sided,
    wilcoxon_signed_rank,
)

__all__ = [
    "PrefixCoherentSubagentPoolV05",
    "SchedulerMetrics",
    "TaskScheduleEvent",
    "bootstrap_ci_mean",
    "compute_dag_priorities",
    "paired_comparison",
    "sign_test_two_sided",
    "verify_pool_prefix_coherence",
    "wilcoxon_signed_rank",
]
