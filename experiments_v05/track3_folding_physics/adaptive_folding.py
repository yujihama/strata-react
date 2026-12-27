"""Provider- & Wire-Shift-Aware Online Horizon-Adaptive Folding + Structured Checkpoints.

Track 3 prototype (Phase 1 — lives strictly inside experiments_v05/track3_folding_physics/).

Key findings from v0.4 forensics (README §3/§5, P2 claude-sonnet-5-6 W2 +105.09% regression):
1. `StrataMiddleware._maybe_fold_messages` was stateless across `wrap_model_call` invocations:
   once `total_tokens >= 4500` and `ai_turns >= 4`, every subsequent turn re-folded from
   index `fold_start` with a larger `older_slice`, mutating the checkpoint message and
   invalidating the entire KV cache after `[TOOLS][SYS]` on every turn (`c4`: cr=5025/cw=9231,
   `c5`: cr=5025/cw=10374 — $0.0735 wasted in cache rewrites alone).
2. `StrataMiddleware` gated on `total_tokens` instead of `droppable_tokens`, counted
   `ai_turns_since_fold` including surviving tail `AIMessage`s (allowing cascading back-to-back
   folds), and ignored wire-shift rewrite cost `(rho - 1) * (S + R_shift + E_prior)`.
3. `agent.py` defaulted `fold_account_for_tail_shift=False` and used static
   `fold_expected_remaining_turns=6` regardless of task horizon, subgoal velocity, or phase.
4. Both `StrataMiddleware` (61-char raw snippets) and `EpochCheckpoint` (48-char facts) lost
   pinned uppercase IDs/checklist tokens, active `$hN` handle schemas/keys, file edit clues,
   and compact inline scalar outputs.

This module implements:
- `FoldingProviderEconomics`: exact provider pricing & `rho = c_w / c_r` registry.
- `OnlineHorizonEstimator`: non-oracle `H_hat_t` from turn budget, subgoal velocity, and
  observable exploration -> patch -> verify phase transitions with survival conditioning.
- `evaluate_wire_shift_fold`: `Delta_C(H_hat_t) > safety_margin` matching `physics.py`.
- `build_structured_checkpoint`: deterministic `<= 90`-token structured checkpoint packer.
- `StructuredStratifiedContextManager`: drop-in subclass of `StratifiedContextManager`.
- `AdaptiveStrataMiddleware`: drop-in subclass of `StrataMiddleware` with append-only
  epoch tape persistence, wire-shift horizon-adaptive gating, and structured checkpoints.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from strata_react.epochs import (
    DEFAULT_KERNEL_CONSTITUTION,
    StratifiedContextManager,
    _extract_plain_text,
    _normalize_single_line,
    _serialize_message,
    _split_tail_group,
    count_tokens,
    strip_bound_reasoning_blocks,
)
from strata_react.handles import HandleStore, normalize_handle_id
from strata_react.middleware import (
    StrataMiddleware,
    _HANDLE_ID_RE,
    _serialize_message_for_count,
)
from strata_react.physics import (
    wire_fold_breakeven_calls,
    wire_fold_breakeven_dropped_tokens,
    wire_fold_net_savings_usd,
)
from strata_react.types import EpochCheckpoint, HandleDigest

CHECKPOINT_HEADER_PREFIX = "[STRATA CP"
DEFAULT_MAX_CHECKPOINT_TOKENS = 90

# ---------------------------------------------------------------------------
# 1. Provider pricing & write-to-read ratio rho = c_w / c_r
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldingProviderEconomics:
    """Cache read/write pricing economics driving wire-shift break-even math."""

    name: str
    cache_read_price_per_m: float
    cache_write_price_per_m: float
    input_price_per_m: float
    output_price_per_m: float
    min_cache_tokens: int = 1024
    block_size: int = 1
    encoding_name: str = "cl100k_base"
    token_density_multiplier: float = 1.0

    @property
    def rho(self) -> float:
        """Write-to-read cost multiplier rho = c_w / c_r (>= 1.0 for cached providers)."""
        if self.cache_read_price_per_m <= 0.0:
            return math.inf if self.cache_write_price_per_m > 0.0 else 1.0
        return self.cache_write_price_per_m / self.cache_read_price_per_m

    @property
    def write_premium_per_m(self) -> float:
        return max(0.0, self.cache_write_price_per_m - self.cache_read_price_per_m)


PROVIDER_ECONOMICS: dict[str, FoldingProviderEconomics] = {
    "anthropic_sonnet": FoldingProviderEconomics(
        name="anthropic_sonnet",
        cache_read_price_per_m=0.30,
        cache_write_price_per_m=3.75,
        input_price_per_m=3.00,
        output_price_per_m=15.00,
        min_cache_tokens=1024,
        block_size=1,
        encoding_name="cl100k_base",
        token_density_multiplier=1.5991,
    ),
    "anthropic_haiku": FoldingProviderEconomics(
        name="anthropic_haiku",
        cache_read_price_per_m=0.10,
        cache_write_price_per_m=1.25,
        input_price_per_m=1.00,
        output_price_per_m=5.00,
        min_cache_tokens=1024,
        block_size=1,
        encoding_name="cl100k_base",
        token_density_multiplier=1.0,
    ),
    "openai_gpt6_1_terra": FoldingProviderEconomics(
        name="openai_gpt6_1_terra",
        cache_read_price_per_m=0.05,
        cache_write_price_per_m=1.25,
        input_price_per_m=1.00,
        output_price_per_m=5.00,
        min_cache_tokens=1024,
        block_size=128,
        encoding_name="o200k_base",
        token_density_multiplier=1.0,
    ),
    "openai_gpt6_luna": FoldingProviderEconomics(
        name="openai_gpt6_luna",
        cache_read_price_per_m=0.01,
        cache_write_price_per_m=0.125,
        input_price_per_m=0.10,
        output_price_per_m=0.50,
        min_cache_tokens=1024,
        block_size=128,
        encoding_name="o200k_base",
        token_density_multiplier=1.0,
    ),
    "uncached": FoldingProviderEconomics(
        name="uncached",
        cache_read_price_per_m=0.40,
        cache_write_price_per_m=0.40,
        input_price_per_m=0.40,
        output_price_per_m=1.20,
        min_cache_tokens=0,
        block_size=1,
        encoding_name="cl100k_base",
        token_density_multiplier=1.0,
    ),
}


def resolve_provider_economics(
    provider_or_model: FoldingProviderEconomics | str,
) -> FoldingProviderEconomics:
    """Resolve provider economics from canonical profile name or model ID."""
    if isinstance(provider_or_model, FoldingProviderEconomics):
        return provider_or_model
    key = provider_or_model.strip().lower()
    if key in PROVIDER_ECONOMICS:
        return PROVIDER_ECONOMICS[key]
    if "haiku" in key:
        return PROVIDER_ECONOMICS["anthropic_haiku"]
    if "claude" in key or "sonnet" in key or "anthropic" in key or "opus" in key:
        return PROVIDER_ECONOMICS["anthropic_sonnet"]
    if "luna" in key:
        return PROVIDER_ECONOMICS["openai_gpt6_luna"]
    if "terra" in key or "gpt-6" in key or "gpt6" in key:
        return PROVIDER_ECONOMICS["openai_gpt6_1_terra"]
    if "qwen" in key or "uncached" in key or "open" in key:
        return PROVIDER_ECONOMICS["uncached"]
    return PROVIDER_ECONOMICS["anthropic_sonnet"]


# ---------------------------------------------------------------------------
# 2. Online remaining-horizon estimator H_hat_t (zero oracle access)
# ---------------------------------------------------------------------------

TaskPhase = Literal["explore", "patch", "verify_fail", "verify_pass", "synthesis"]

_NUMBERED_STEP_RE = re.compile(r"(?m)^\s*(?:\d+[.)]|-\s*\[\s*\])\s+\S")
_EDIT_TOOL_NAMES = frozenset(
    {"edit", "edit_file", "write", "write_file", "multi_edit", "apply_patch", "patch"}
)
_VERIFY_TOOL_SUBSTRINGS = ("test", "verify", "check", "pytest", "unittest", "submit", "validate")
_PROMPT_PATCH_VERBS_RE = re.compile(
    r"\b(patch|fix|edit|update|refactor|implement|modify|remediate|migrate|submit|unittest|pytest|run_.*test)\b",
    re.IGNORECASE,
)


def estimate_initial_subgoal_count(prompt_text: str) -> int:
    """Heuristically count explicit steps in the initial user prompt (no oracle)."""
    if not prompt_text:
        return 1
    numbered = len(_NUMBERED_STEP_RE.findall(prompt_text))
    if numbered >= 2:
        return numbered
    # Count action clauses in a compact prompt without numbered bullets.
    has_patch = bool(_PROMPT_PATCH_VERBS_RE.search(prompt_text))
    return 4 if has_patch else 2


def infer_observable_phase(
    tool_names_called: Sequence[str],
    tool_outputs: Sequence[str] = (),
    *,
    last_turn_had_no_tools: bool = False,
) -> TaskPhase:
    """Infer execution phase deterministically from observable tool history."""
    if last_turn_had_no_tools:
        return "synthesis"
    saw_edit = False
    saw_verify = False
    last_verify_passed: bool | None = None
    for idx, raw_name in enumerate(tool_names_called):
        name = raw_name.strip().lower()
        if name in _EDIT_TOOL_NAMES or "patch_" in name or name.startswith("edit_") or name.startswith("write_"):
            saw_edit = True
        if any(sub in name for sub in _VERIFY_TOOL_SUBSTRINGS):
            saw_verify = True
            if idx < len(tool_outputs):
                out_low = tool_outputs[idx].lower()
                if any(tok in out_low for tok in ("test_status=pass", "verify=pass", "\nok\n", "ok (", "passed", '"status": "ok"', "submitted")):
                    last_verify_passed = True
                elif any(tok in out_low for tok in ("test_status=fail", "verify=fail", "failed", "traceback", "assertionerror", "error:")):
                    last_verify_passed = False
    if saw_verify:
        if last_verify_passed is True:
            return "verify_pass"
        if last_verify_passed is False:
            return "verify_fail"
        return "verify_fail"
    if saw_edit:
        return "patch"
    return "explore"


@dataclass(frozen=True)
class HorizonEstimate:
    """Transparent breakdown of the online remaining-horizon estimate H_hat_t."""

    h_hat: int
    h_hat_raw: float
    budget_remaining: int
    phase: TaskPhase
    estimated_total_subgoals: int
    completed_subgoals: int
    subgoal_velocity: float
    p_long_horizon: float
    h_subgoal: float
    h_phase_cap: float
    h_survival: float
    reason: str


class OnlineHorizonEstimator:
    """Estimates remaining LLM calls `H_hat_t` from strictly observable signals.

    Combines three non-oracle signals:
    1. Turn budget ceiling: `budget_rem = max(0, max_turns - turn)`.
    2. Subgoal velocity: Bayesian-smoothed rate `(g_t + alpha) / (turn + beta)` against
       prompt-declared step count (or running prior updated when subgoals arrive).
    3. Exploration-to-verification phase transition + survival-conditioned short/long
       posterior `P(long | turn, steps, has_patch_or_drift)` so early short-triage turns
       are conservative (preventing W2-style premature folds) while sustained multi-phase
       sessions smoothly shift upward.
    """

    def __init__(
        self,
        *,
        max_turns: int = 30,
        alpha_vel: float = 0.5,
        beta_vel: float = 1.5,
        short_horizon_mean: float = 2.0,
        long_horizon_floor: float = 6.0,
        min_h: int = 1,
        max_h: int = 24,
    ) -> None:
        self.max_turns = max(1, int(max_turns))
        self.alpha_vel = float(alpha_vel)
        self.beta_vel = float(beta_vel)
        self.short_horizon_mean = float(short_horizon_mean)
        self.long_horizon_floor = float(long_horizon_floor)
        self.min_h = max(1, int(min_h))
        self.max_h = max(self.min_h, int(max_h))

    def estimate(
        self,
        *,
        turn: int,
        completed_subgoals: int = 0,
        prompt_text: str = "",
        declared_total_subgoals: int | None = None,
        phase: TaskPhase = "explore",
        saw_error_or_drift: bool = False,
        expected_amnesia_penalty_turns: float = 0.0,
    ) -> HorizonEstimate:
        t = max(1, int(turn))
        budget_rem = max(0, self.max_turns - t)
        if budget_rem == 0:
            return HorizonEstimate(
                h_hat=0,
                h_hat_raw=0.0,
                budget_remaining=0,
                phase=phase,
                estimated_total_subgoals=max(1, completed_subgoals),
                completed_subgoals=completed_subgoals,
                subgoal_velocity=0.0,
                p_long_horizon=0.0,
                h_subgoal=0.0,
                h_phase_cap=0.0,
                h_survival=0.0,
                reason="budget_exhausted",
            )

        g_done = max(0, int(completed_subgoals))
        if declared_total_subgoals is not None and declared_total_subgoals > 0:
            g_plan = int(declared_total_subgoals)
        else:
            g_plan = estimate_initial_subgoal_count(prompt_text)
        g_est = max(g_plan, g_done + (0 if phase in {"verify_pass", "synthesis"} else 1))
        g_rem = max(0, g_est - g_done)

        # Bayesian-smoothed subgoal completion velocity (subgoals / turn).
        velocity = (g_done + self.alpha_vel) / (t + self.beta_vel)
        # Clamp velocity away from zero so early unlogged subgoals don't explode H_hat.
        eff_vel = max(velocity, 0.35)
        h_subgoal = min(float(self.max_h), g_rem / eff_vel) if g_rem > 0 else 1.0

        # Survival-conditioned posterior P(long_horizon | turn, plan_size, drift/phase).
        # Log-odds prior anchored to observable prompt complexity and elapsed turns.
        log_odds = -1.6  # Conservative default: favors short horizon until evidence accumulates.
        if g_plan >= 6:
            log_odds += 2.2
        elif g_plan >= 4:
            log_odds += 0.9
        if _PROMPT_PATCH_VERBS_RE.search(prompt_text or ""):
            log_odds += 0.7
        if saw_error_or_drift:
            log_odds += 0.8
        # Survival evidence: every turn past turn 4 strongly raises posterior on long session.
        if t > 3:
            log_odds += 0.42 * (t - 3)
        p_long = 1.0 / (1.0 + math.exp(-max(-10.0, min(10.0, log_odds))))

        # Conditional survival remaining horizon for a long session (Lindy-damped).
        h_long = max(self.long_horizon_floor, min(float(self.max_h), 0.75 * t + 3.0))
        h_survival = (1.0 - p_long) * self.short_horizon_mean + p_long * h_long

        # Blend subgoal-implied horizon and survival horizon, then apply phase cap.
        if phase == "explore":
            h_blend = 0.55 * h_subgoal + 0.45 * h_survival
            h_phase_cap = float(self.max_h)
        elif phase == "patch":
            h_blend = 0.60 * h_subgoal + 0.40 * min(h_survival, 6.0)
            h_phase_cap = 8.0
        elif phase == "verify_fail":
            h_blend = 0.50 * max(2.0, h_subgoal) + 0.50 * 3.5
            h_phase_cap = 5.0
        elif phase == "verify_pass":
            h_blend = 1.0
            h_phase_cap = 2.0
        else:  # synthesis
            h_blend = 1.0
            h_phase_cap = 1.0

        # Account for potential post-fold extra turns conservatively by subtracting
        # expected wasted turns from effective payoff horizon (conservative folding).
        h_raw = max(0.0, min(h_blend, h_phase_cap) - max(0.0, expected_amnesia_penalty_turns))
        h_int = int(math.floor(h_raw + 0.25))
        h_final = max(self.min_h, min(budget_rem, self.max_h, h_int))
        if phase in {"verify_pass", "synthesis"}:
            h_final = min(h_final, 1)

        reason = (
            f"phase={phase},t={t},g={g_done}/{g_est},v={velocity:.2f},"
            f"p_long={p_long:.2f},h_sub={h_subgoal:.2f},h_surv={h_survival:.2f}"
        )
        return HorizonEstimate(
            h_hat=h_final,
            h_hat_raw=h_raw,
            budget_remaining=budget_rem,
            phase=phase,
            estimated_total_subgoals=g_est,
            completed_subgoals=g_done,
            subgoal_velocity=velocity,
            p_long_horizon=p_long,
            h_subgoal=h_subgoal,
            h_phase_cap=h_phase_cap,
            h_survival=h_survival,
            reason=reason,
        )


# ---------------------------------------------------------------------------
# 3. Wire-shift-aware decision rule: Delta_C(H_hat_t) > safety_margin
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldDecision:
    """Complete auditable accounting record for a single prospective fold evaluation."""

    should_fold: bool
    delta_c_usd: float
    delta_c_read_equiv_tokens: float
    safety_margin_usd: float
    safety_margin_tokens: float
    breakeven_dropped_tokens: float
    breakeven_calls: float
    rho: float
    h_hat: int
    droppable_tokens: int
    shifted_tokens: int
    prior_tier1_tokens: int
    checkpoint_tokens: int
    keep_cost_usd: float
    rewrite_penalty_usd: float
    reason: str


def evaluate_wire_shift_fold(
    *,
    droppable_tokens: int,
    shifted_tokens: int,
    prior_tier1_tokens: int,
    checkpoint_tokens: int,
    h_hat: int,
    economics: FoldingProviderEconomics | str,
    safety_margin_ratio: float = 0.15,
    min_safety_margin_tokens: float = 120.0,
    min_droppable_tokens: int = 256,
    breakpoint_pinned_tier1: bool = False,
) -> FoldDecision:
    """Evaluate `Delta_C(H_hat_t) > safety_margin` with exact provider `rho = c_w / c_r`.

    Matches `strata_react.physics.wire_fold_net_savings_usd`:
        Delta_C(H) = c_r * [H * (W_drop - S) - (rho - 1) * (S + R_shift + E_prior)]

    When `breakpoint_pinned_tier1=True` (strictly append-only Tier 1 with an explicit
    cache breakpoint placed at the end of the previous Tier 1 block), `E_prior` stays
    cached and is not rewritten on fold. Otherwise (e.g., `StrataMiddleware` running
    under `AnthropicPromptCachingMiddleware` without a dedicated Tier-1 breakpoint),
    `E_prior` is conservatively charged as rewritten.
    """
    econ = resolve_provider_economics(economics)
    w_drop = max(0, int(droppable_tokens))
    r_shift = max(0, int(shifted_tokens))
    e_prior_eff = 0 if breakpoint_pinned_tier1 else max(0, int(prior_tier1_tokens))
    s_tok = max(0, int(checkpoint_tokens))
    h = max(0, int(h_hat))
    rho = econ.rho
    c_r = econ.cache_read_price_per_m
    c_w = econ.cache_write_price_per_m

    if h <= 0 or w_drop < min_droppable_tokens or w_drop <= s_tok:
        return FoldDecision(
            should_fold=False,
            delta_c_usd=0.0,
            delta_c_read_equiv_tokens=0.0,
            safety_margin_usd=0.0,
            safety_margin_tokens=min_safety_margin_tokens,
            breakeven_dropped_tokens=math.inf,
            breakeven_calls=math.inf,
            rho=rho,
            h_hat=h,
            droppable_tokens=w_drop,
            shifted_tokens=r_shift,
            prior_tier1_tokens=e_prior_eff,
            checkpoint_tokens=s_tok,
            keep_cost_usd=0.0,
            rewrite_penalty_usd=0.0,
            reason="below_min_droppable_or_zero_horizon",
        )

    delta_usd = wire_fold_net_savings_usd(
        dropped_tokens=float(w_drop),
        remaining_calls=h,
        checkpoint_tokens=float(s_tok),
        shifted_tail_tokens=float(r_shift),
        prior_epoch_tokens=float(e_prior_eff),
        cache_read_price_per_m=c_r,
        cache_write_price_per_m=c_w,
    )
    be_drop = wire_fold_breakeven_dropped_tokens(
        remaining_calls=h,
        checkpoint_tokens=float(s_tok),
        shifted_tail_tokens=float(r_shift),
        prior_epoch_tokens=float(e_prior_eff),
        cache_read_price_per_m=c_r,
        cache_write_price_per_m=c_w,
    )
    be_calls = wire_fold_breakeven_calls(
        dropped_tokens=float(w_drop),
        checkpoint_tokens=float(s_tok),
        shifted_tail_tokens=float(r_shift),
        prior_epoch_tokens=float(e_prior_eff),
        cache_read_price_per_m=c_r,
        cache_write_price_per_m=c_w,
    )

    rewritten = s_tok + r_shift + e_prior_eff
    write_premium_ratio = max(0.0, rho - 1.0)
    penalty_read_equiv = write_premium_ratio * rewritten
    saved_read_equiv = h * (w_drop - s_tok)
    delta_read_equiv = saved_read_equiv - penalty_read_equiv

    # Dimensionless safety margin: scales cleanly across Anthropic, GPT-6, and uncached.
    margin_read_equiv = max(
        float(min_safety_margin_tokens),
        float(safety_margin_ratio) * penalty_read_equiv,
    )
    # When rho == 1.0 (uncached), require net token reduction > min_safety_margin_tokens
    # (so tiny noisy folds never churn messages).
    margin_usd = (margin_read_equiv * c_r) / 1_000_000.0
    keep_cost_usd = (h * w_drop * c_r) / 1_000_000.0
    rewrite_penalty_usd = (penalty_read_equiv * c_r) / 1_000_000.0

    # Strict dual guard: net savings must exceed safety margin in read-equiv tokens / USD.
    should_fold = delta_read_equiv > margin_read_equiv
    reason = (
        f"fold:delta_eq={delta_read_equiv:.0f}>margin={margin_read_equiv:.0f}"
        if should_fold
        else f"skip:delta_eq={delta_read_equiv:.0f}<=margin={margin_read_equiv:.0f}"
    )
    return FoldDecision(
        should_fold=should_fold,
        delta_c_usd=delta_usd,
        delta_c_read_equiv_tokens=delta_read_equiv,
        safety_margin_usd=margin_usd,
        safety_margin_tokens=margin_read_equiv,
        breakeven_dropped_tokens=be_drop,
        breakeven_calls=be_calls,
        rho=rho,
        h_hat=h,
        droppable_tokens=w_drop,
        shifted_tokens=r_shift,
        prior_tier1_tokens=e_prior_eff,
        checkpoint_tokens=s_tok,
        keep_cost_usd=keep_cost_usd,
        rewrite_penalty_usd=rewrite_penalty_usd,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 4. Structured Fact- & Handle-Schema-Preserving Checkpoints (<= 90 tokens)
# ---------------------------------------------------------------------------

# Matches high-signal uppercase IDs / checklist / config constants while ignoring noise words.
_PINNED_ID_RE = re.compile(
    r"\b(?:"
    r"[A-Z][A-Z0-9]+(?:-[A-Z0-9]+){1,}"      # CHECKLIST-ALPHA-9142, INC-8842, RES-7741-OK, SEV-1
    r"|[A-Z][A-Z0-9]+(?:_[A-Z0-9]+){1,}"     # DLQ_ENABLED, AUTH_JWKS_TTL, MAX_RETRIES
    r")\b"
)
_PINNED_ID_STOPWORDS = frozenset(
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
    }
)
# Compact key=value scalars or inline result tokens (e.g., count=412, max=845, p99_ms=845, PASS).
_SCALAR_KV_RE = re.compile(
    r"\b([a-zA-Z_][a-zA-Z0-9_./-]{0,18})\s*[=:]\s*([+-]?\d+(?:\.\d+)?%?|[A-Z]{2,12}|true|false)\b"
)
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
    }
)
_KEY_LIST_RE = re.compile(r"keys=\[([^\]]+)\]")
_SCHEMA_HINT_RE = re.compile(r"schema=([^\s]+(?:\s+[^\s=]+)?)")
_EDITED_FILE_RE = re.compile(r"(?:edited|wrote|patched)\s+([^\s,;]+)", re.IGNORECASE)
_INLINE_TAG_RE = re.compile(r"\[inline\]", re.IGNORECASE)
_PASS_FAIL_RE = re.compile(r"\b(?:TEST_STATUS|VERIFY)=(PASS|FAIL)\b")


def extract_pinned_ids(texts: Sequence[str], *, limit: int = 8) -> list[str]:
    """Deterministically extract unique pinned uppercase IDs/tokens in appearance order."""
    seen: set[str] = set()
    out: list[str] = []
    for txt in texts:
        if not txt:
            continue
        for match in _PINNED_ID_RE.findall(txt):
            if match in _PINNED_ID_STOPWORDS or len(match) < 5:
                continue
            # Filter pure generic schema header noise like STRATA_EPOCH
            if match.startswith(("STRATA_", "CHECKPOINT_", "EPOCH_", "TOOL_")):
                continue
            if match not in seen:
                seen.add(match)
                out.append(match)
                if len(out) >= limit:
                    return out
    return out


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
                if name in _EDIT_TOOL_NAMES or "edit" in name or "write" in name or "patch" in name:
                    fpath = str(args.get("file_path") or args.get("path") or "").strip()
                    if fpath:
                        verb = "write" if "write" in name else "edit"
                        _add(f"{verb}:{fpath}")
                    elif name == "execute_eag":
                        for nd in args.get("nodes") or ():
                            if isinstance(nd, Mapping):
                                op = str(nd.get("op") or "").lower()
                                nd_args = nd.get("args") or {}
                                if op in _EDIT_TOOL_NAMES and isinstance(nd_args, Mapping):
                                    np = str(nd_args.get("file_path") or nd_args.get("path") or "").strip()
                                    if np:
                                        _add(f"{op}:{np}")
        elif isinstance(msg, ToolMessage):
            txt = _extract_plain_text(msg.content)
            for m in _EDITED_FILE_RE.findall(txt):
                if "/" in m or "." in m:
                    _add(f"edit:{m}")

    # Keep the most recent edits if over limit.
    return out[-limit:] if len(out) > limit else out


def _compact_handle_schema(digest: HandleDigest, *, max_keys: int = 4) -> str:
    hid = digest.handle_id if digest.handle_id.startswith("$") else f"${digest.handle_id}"
    m = _KEY_LIST_RE.search(digest.schema_summary or "")
    if m:
        raw_keys = [k.strip() for k in m.group(1).split(",") if k.strip() and not k.strip().startswith("+")]
        shown = ",".join(raw_keys[:max_keys])
        return f"{hid}:{digest.kind}({digest.item_count})[{shown}]"
    return f"{hid}:{digest.kind}({digest.item_count})"


def extract_handle_schemas(
    handle_ids: Sequence[str],
    handle_store: HandleStore | None,
    *,
    fallback_texts: Sequence[str] = (),
    max_handles: int = 4,
    max_keys: int = 4,
) -> list[str]:
    """Return compact `$hN:kind(n)[k1,k2,...]` schema strings from HandleStore."""
    seen: set[str] = set()
    ordered: list[str] = []
    for raw_hid in handle_ids:
        hid = normalize_handle_id(raw_hid)
        if not hid or hid in seen:
            continue
        seen.add(hid)
        if handle_store is not None and handle_store.has(hid):
            try:
                digest = handle_store.get_digest(hid)
                ordered.append(_compact_handle_schema(digest, max_keys=max_keys))
                continue
            except Exception:
                pass
        ordered.append(f"${hid}")
    if not ordered and handle_store is not None:
        for digest in handle_store.list_digests()[-max_handles:]:
            ordered.append(_compact_handle_schema(digest, max_keys=max_keys))
    if not ordered and fallback_texts:
        for txt in fallback_texts:
            for match in _HANDLE_ID_RE.findall(txt):
                hid = normalize_handle_id(match)
                if hid not in seen:
                    seen.add(hid)
                    ordered.append(f"${hid}")
    return ordered[:max_handles]


def extract_inline_scalars(messages: Sequence[BaseMessage], *, limit: int = 6) -> list[str]:
    """Extract compact scalar outputs (counts, max/sum, PASS/FAIL, status codes) from ToolMessages."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(tok: str) -> None:
        clean = tok.strip()
        if clean and clean not in seen:
            seen.add(clean)
            out.append(clean)

    for msg in reversed(messages):
        if not isinstance(msg, ToolMessage):
            continue
        txt = _extract_plain_text(msg.content)
        if not txt:
            continue
        # High priority: test/verify verdicts.
        for verdict in _PASS_FAIL_RE.findall(txt):
            _add(f"TEST={verdict}")
        # Compact inline outputs or short tool results.
        if _INLINE_TAG_RE.search(txt) or len(txt) <= 320:
            for k, v in _SCALAR_KV_RE.findall(txt):
                kl = k.lower()
                if kl in _SCALAR_STOP_KEYS or kl.endswith("_ms") and kl in {"wall_ms", "crit_ms"}:
                    continue
                if len(v) > 12:
                    continue
                # Skip noisy timestamp fragments or tiny generic booleans.
                if kl in {"ok", "error"} and v.lower() in {"true", "false"}:
                    continue
                _add(f"{k}={v}")
                if len(out) >= limit:
                    return out
        # Also pull JSON {"value": ...} or {"count": ...} from dp.aggregate outputs.
        if any(marker in txt for marker in ('"count"', '"sum"', '"max"', '"min"', '"avg"', '"value"', '"result"')):
            for k, v in re.findall(r'"(count|sum|max|min|avg|mean|p99_ms|eviction_pct|value|status|total)"\s*:\s*([+-]?\d+(?:\.\d+)?)', txt):
                _add(f"{k}={v}")
                if len(out) >= limit:
                    return out
    return out[:limit]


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
    handle_store: HandleStore | None = None,
    handle_ids: Sequence[str] | None = None,
    original_goal: str = "",
    edited_files: Sequence[str] = (),
    completed_subgoal: str = "",
    carry_forward_ids: Sequence[str] = (),
    carry_forward_edits: Sequence[str] = (),
    carry_forward_handles: Sequence[str] = (),
    carry_forward_scalars: Sequence[str] = (),
    max_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
    encoding_name: str = "cl100k_base",
) -> StructuredCheckpointResult:
    """Deterministically pack structured facts into strictly `<= max_tokens` (default 90).

    Priority order (never drops higher-priority items to keep lower-priority ones):
      1. Header `[STRATA CP e{epoch_id}]`
      2. Pinned uppercase IDs / checklist tokens (initial prompt + folded + carry-forward)
      3. File edit clues (latest edited/written paths)
      4. Active `$hN` handle schemas/keys from `HandleStore`
      5. Compact inline scalar outputs (counts, max/sum, PASS/FAIL verdicts)
      6. Short completed subgoal tag (only if token budget remains)
    """
    cap = max(24, int(max_tokens))
    msg_texts = [_extract_plain_text(strip_bound_reasoning_blocks(m).content) for m in folded_messages]
    pinned = extract_pinned_ids([*carry_forward_ids, original_goal, *msg_texts], limit=8)
    edits = extract_file_edit_clues(folded_messages, [*carry_forward_edits, *edited_files], limit=4)

    # Collect handle IDs from folded slice + carry-forward.
    seen_h: set[str] = set()
    all_hids: list[str] = []
    for src in (handle_ids or (), carry_forward_handles):
        for raw in src:
            for m in (_HANDLE_ID_RE.findall(raw) or [raw]):
                nid = normalize_handle_id(m)
                if nid and nid not in seen_h:
                    seen_h.add(nid)
                    all_hids.append(nid)
    for txt in msg_texts:
        for m in _HANDLE_ID_RE.findall(txt):
            nid = normalize_handle_id(m)
            if nid and nid not in seen_h:
                seen_h.add(nid)
                all_hids.append(nid)

    schemas = extract_handle_schemas(all_hids, handle_store, fallback_texts=msg_texts, max_handles=4, max_keys=4)
    scalars = list(dict.fromkeys([*extract_inline_scalars(folded_messages, limit=6), *carry_forward_scalars]))[:6]
    subgoal_clean = _normalize_single_line(completed_subgoal)[:32] if completed_subgoal else ""

    header = f"{CHECKPOINT_HEADER_PREFIX} e{epoch_id}]"

    # Greedy deterministic packing strictly respecting `count_tokens <= cap`.
    kept_ids: list[str] = []
    kept_edits: list[str] = []
    kept_schemas: list[str] = []
    kept_scalars: list[str] = []
    kept_subgoal = ""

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
        if not keys:
            return head
        return f"{head}[{','.join(keys[:max_k])}]"

    # Pass 1 (guaranteed balanced reservation): up to 2 IDs, 2 edits, 2 schemas (compact keys), 2 scalars.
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

    # Pass 2 (opportunistic fill up to cap): upgrade schemas to full keys, then extra IDs/edits/handles/scalars.
    for idx_s in range(len(kept_schemas)):
        full_item = schemas[idx_s]
        if kept_schemas[idx_s] != full_item:
            trial = list(kept_schemas)
            trial[idx_s] = full_item
            if _fits(_render(kept_ids, kept_edits, trial, kept_scalars, kept_subgoal)):
                kept_schemas = trial
    for item in pinned[2:6]:
        cand = [*kept_ids, item]
        if _fits(_render(cand, kept_edits, kept_schemas, kept_scalars, kept_subgoal)):
            kept_ids = cand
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
    if subgoal_clean:
        if _fits(_render(kept_ids, kept_edits, kept_schemas, kept_scalars, subgoal_clean)):
            kept_subgoal = subgoal_clean

    final_text = _render(kept_ids, kept_edits, kept_schemas, kept_scalars, kept_subgoal)
    tok_count = count_tokens(final_text, encoding_name)
    # Hard safety truncation if header alone exceeded unusual tiny cap.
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


@dataclass
class StructuredEpochCheckpoint(EpochCheckpoint):
    """EpochCheckpoint subclass preserving structured <=90-token rendering verbatim."""

    rendered_override: str = ""
    pinned_ids: tuple[str, ...] = ()
    edit_clues: tuple[str, ...] = ()
    handle_schemas: tuple[str, ...] = ()
    inline_scalars: tuple[str, ...] = ()

    def render_immutable_block(self) -> str:
        if self.rendered_override:
            return self.rendered_override
        return super().render_immutable_block()


# ---------------------------------------------------------------------------
# 5. StructuredStratifiedContextManager (Greenfield drop-in subclass)
# ---------------------------------------------------------------------------


class StructuredStratifiedContextManager(StratifiedContextManager):
    """Drop-in `StratifiedContextManager` adding online adaptive wire-shift folding
    and deterministic `<= 90`-token structured checkpoints retaining pinned IDs,
    file edits, `$hN` schemas, and inline scalars.
    """

    def __init__(
        self,
        tool_signature_directory: str = "",
        *,
        provider_or_model: FoldingProviderEconomics | str = "anthropic_sonnet",
        handle_store: HandleStore | None = None,
        max_turns: int = 30,
        max_checkpoint_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
        safety_margin_ratio: float = 0.15,
        min_safety_margin_tokens: float = 120.0,
        min_droppable_tokens: int = 256,
        breakpoint_pinned_tier1: bool = True,
        expected_amnesia_penalty_turns: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.economics = resolve_provider_economics(provider_or_model)
        kwargs.setdefault("fold_cache_hit_weight", self.economics.cache_read_price_per_m)
        kwargs.setdefault("fold_write_weight", self.economics.cache_write_price_per_m)
        kwargs.setdefault("fold_account_for_tail_shift", True)
        kwargs.setdefault("encoding_name", self.economics.encoding_name)
        super().__init__(tool_signature_directory=tool_signature_directory, **kwargs)
        self.handle_store = handle_store
        self.max_checkpoint_tokens = max(24, int(max_checkpoint_tokens))
        self.safety_margin_ratio = float(safety_margin_ratio)
        self.min_safety_margin_tokens = float(min_safety_margin_tokens)
        self.min_droppable_tokens = max(64, int(min_droppable_tokens))
        self.breakpoint_pinned_tier1 = bool(breakpoint_pinned_tier1)
        self.expected_amnesia_penalty_turns = float(expected_amnesia_penalty_turns)
        self.horizon_estimator = OnlineHorizonEstimator(max_turns=max_turns)
        self.fold_decisions: list[FoldDecision] = []
        self._carry_ids: list[str] = []
        self._carry_edits: list[str] = []
        self._carry_handles: list[str] = []
        self._carry_scalars: list[str] = []
        self._total_ai_turns: int = 0

    def append_tier2(self, message: BaseMessage) -> None:
        super().append_tier2(message)
        if isinstance(message, AIMessage):
            self._total_ai_turns += 1

    def evaluate_adaptive_fold(
        self,
        *,
        completed_subgoals: int = 0,
        original_goal: str = "",
        inflight_extra_tokens: int = 0,
        declared_total_subgoals: int | None = None,
        saw_error_or_drift: bool = False,
    ) -> tuple[HorizonEstimate, FoldDecision]:
        tool_names: list[str] = []
        tool_outputs: list[str] = []
        for msg in self._tier2_messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    tool_names.append(str(tc.get("name") or ""))
            elif isinstance(msg, ToolMessage):
                tool_outputs.append(_extract_plain_text(msg.content))
        phase = infer_observable_phase(tool_names, tool_outputs)
        prompt_text = original_goal or (
            _extract_plain_text(self._pinned_task_message.content)
            if self._pinned_task_message is not None
            else ""
        )
        h_est = self.horizon_estimator.estimate(
            turn=max(1, self._total_ai_turns),
            completed_subgoals=completed_subgoals,
            prompt_text=prompt_text,
            declared_total_subgoals=declared_total_subgoals,
            phase=phase,
            saw_error_or_drift=saw_error_or_drift,
            expected_amnesia_penalty_turns=self.expected_amnesia_penalty_turns,
        )
        acct = self.inspect_fold_accounting(inflight_extra_tokens=inflight_extra_tokens)
        decision = evaluate_wire_shift_fold(
            droppable_tokens=acct["droppable_tokens"],
            shifted_tokens=acct["shifted_tokens"],
            prior_tier1_tokens=acct["prior_tier1_tokens"],
            checkpoint_tokens=self.max_checkpoint_tokens,
            h_hat=h_est.h_hat,
            economics=self.economics,
            safety_margin_ratio=self.safety_margin_ratio,
            min_safety_margin_tokens=self.min_safety_margin_tokens,
            min_droppable_tokens=self.min_droppable_tokens,
            breakpoint_pinned_tier1=self.breakpoint_pinned_tier1,
        )
        return h_est, decision

    def maybe_fold_structured(
        self,
        *,
        completed_subgoal: str = "",
        completed_subgoals_count: int = 0,
        original_goal: str = "",
        edited_files: Sequence[str] = (),
        next_objective: str = "",
        inflight_extra_tokens: int = 0,
        declared_total_subgoals: int | None = None,
        saw_error_or_drift: bool = False,
        force: bool = False,
    ) -> StructuredEpochCheckpoint | None:
        if not force:
            if self._ai_turns_in_epoch < self.min_turns_between_folds:
                return None
            if self.keep_tail_on_auto_fold and not _split_tail_group(self._tier2_messages)[0]:
                return None
            _, decision = self.evaluate_adaptive_fold(
                completed_subgoals=completed_subgoals_count,
                original_goal=original_goal,
                inflight_extra_tokens=inflight_extra_tokens,
                declared_total_subgoals=declared_total_subgoals,
                saw_error_or_drift=saw_error_or_drift,
            )
            self.fold_decisions.append(decision)
            if not decision.should_fold:
                return None

        if self.keep_tail_on_auto_fold and not force:
            older_msgs, tail_msgs = _split_tail_group(self._tier2_messages)
            retained_tail = [strip_bound_reasoning_blocks(msg) for msg in tail_msgs]
        else:
            older_msgs = list(self._tier2_messages)
            retained_tail = []

        epoch_id = len(self._tier1_checkpoints) + 1
        prompt_text = original_goal or (
            _extract_plain_text(self._pinned_task_message.content)
            if self._pinned_task_message is not None
            else ""
        )
        cp_res = build_structured_checkpoint(
            epoch_id=epoch_id,
            folded_messages=older_msgs,
            handle_store=self.handle_store,
            original_goal=prompt_text,
            edited_files=edited_files,
            completed_subgoal=completed_subgoal,
            carry_forward_ids=self._carry_ids,
            carry_forward_edits=self._carry_edits,
            carry_forward_handles=self._carry_handles,
            carry_forward_scalars=self._carry_scalars,
            max_tokens=self.max_checkpoint_tokens,
            encoding_name=self.encoding_name,
        )
        self._carry_ids = list(dict.fromkeys([*self._carry_ids, *cp_res.pinned_ids]))[:8]
        self._carry_edits = list(dict.fromkeys([*self._carry_edits, *cp_res.edit_clues]))[-4:]
        self._carry_handles = list(dict.fromkeys([*self._carry_handles, *cp_res.handle_schemas]))[-4:]
        self._carry_scalars = list(dict.fromkeys([*cp_res.inline_scalars, *self._carry_scalars]))[:6]

        scp = StructuredEpochCheckpoint(
            epoch_id=epoch_id,
            completed_subgoal=_normalize_single_line(completed_subgoal) or f"Completed epoch {epoch_id}",
            verified_facts=list(cp_res.inline_scalars),
            active_handles=[s.split(":", 1)[0] for s in cp_res.handle_schemas],
            next_objective=_normalize_single_line(next_objective) or "Continue using active handles.",
            rendered_override=cp_res.text,
            pinned_ids=cp_res.pinned_ids,
            edit_clues=cp_res.edit_clues,
            handle_schemas=cp_res.handle_schemas,
            inline_scalars=cp_res.inline_scalars,
        )
        # Append verbatim structured rendering to immutable Tier 1.
        self._tier1_checkpoints.append(scp)
        self._tier1_blocks.append(cp_res.text)
        self._tier2_messages = retained_tail
        self._ai_turns_in_epoch = 0
        return scp


# ---------------------------------------------------------------------------
# 6. AdaptiveStrataMiddleware (Brownfield drop-in subclass of StrataMiddleware)
# ---------------------------------------------------------------------------


class AdaptiveStrataMiddleware(StrataMiddleware):
    """Brownfield `StrataMiddleware` v0.5 fixing all three v0.4 folding regressions:

    1. **Append-only persistent epoch tape**: commits `(fold_end_idx, frozen_cp_msg)` so
       `wrap_model_call` NEVER mutates prior checkpoints across turns (eliminating the
       v0.4 stateless re-fold cache thrash!).
    2. **Provider- & wire-shift-aware online horizon-adaptive gate**: gates on
       `droppable_tokens` (not `total_tokens`), tracks AI turns strictly *since the last
       fold* (fixing surviving-tail cascading folds), estimates `H_hat_t` online without
       oracle access, and folds iff `Delta_C(H_hat_t) > safety_margin` for provider `rho`.
    3. **Structured `<= 90`-token checkpoints**: deterministically retains pinned uppercase
       IDs/checklist tokens, file edit clues, active `$hN` schemas/keys from `handle_store`,
       and compact inline scalar outputs.

    Note: `STRATA_MIDDLEWARE_PROTOCOL`, `strata_dp_dag`, `inspect_handle`, and offload
    threshold/preview are strictly inherited unchanged from `StrataMiddleware` so A/B tests
    isolate the folding policy & checkpoint representation with zero prompt confounding.
    """

    name: str = "AdaptiveStrataMiddleware"

    def __init__(
        self,
        *,
        provider_or_model: FoldingProviderEconomics | str = "anthropic_sonnet",
        max_turns: int = 24,
        max_checkpoint_tokens: int = DEFAULT_MAX_CHECKPOINT_TOKENS,
        safety_margin_ratio: float = 0.15,
        min_safety_margin_tokens: float = 120.0,
        min_droppable_tokens: int = 800,
        min_turns_between_folds: int = 4,
        keep_tail_messages: int = 4,
        breakpoint_pinned_tier1: bool = False,
        expected_amnesia_penalty_turns: float = 0.0,
        # Keep v0.4-compatible defaults on inherited offloading fields.
        handle_store: HandleStore | None = None,
        offload_threshold_bytes: int = 2048,
        preview_chars: int = 280,
        enable_data_plane_tools: bool = True,
        enable_epoch_folding: bool = True,
        min_tier2_tokens_for_auto_fold: int = 0,
        encoding_name: str | None = None,
        offload_subagent_outputs: bool = False,
    ) -> None:
        self.economics = resolve_provider_economics(provider_or_model)
        eff_enc = encoding_name or self.economics.encoding_name
        super().__init__(
            handle_store=handle_store,
            offload_threshold_bytes=offload_threshold_bytes,
            preview_chars=preview_chars,
            enable_data_plane_tools=enable_data_plane_tools,
            enable_epoch_folding=enable_epoch_folding,
            min_tier2_tokens_for_auto_fold=min_tier2_tokens_for_auto_fold,
            min_turns_between_folds=min_turns_between_folds,
            keep_tail_messages=keep_tail_messages,
            encoding_name=eff_enc,
            offload_subagent_outputs=offload_subagent_outputs,
        )
        self.max_checkpoint_tokens = max(24, int(max_checkpoint_tokens))
        self.safety_margin_ratio = float(safety_margin_ratio)
        self.min_safety_margin_tokens = float(min_safety_margin_tokens)
        self.min_droppable_tokens = max(64, int(min_droppable_tokens))
        # Default False for middleware because deepagents' AnthropicPromptCachingMiddleware
        # only places breakpoints on tools, system, and request tail — not Tier-1 end.
        self.breakpoint_pinned_tier1 = bool(breakpoint_pinned_tier1)
        self.expected_amnesia_penalty_turns = float(expected_amnesia_penalty_turns)
        self.horizon_estimator = OnlineHorizonEstimator(max_turns=max_turns)

        self._epochs: list[tuple[int, HumanMessage]] = []
        self._last_msg_count: int = 0
        self._anchor_fingerprint: str = ""
        self._last_fold_ai_count: int = 0
        self._carry_ids: list[str] = []
        self._carry_edits: list[str] = []
        self._carry_handles: list[str] = []
        self._carry_scalars: list[str] = []
        self.fold_decisions: list[dict[str, Any]] = []
        self.committed_checkpoints: list[StructuredCheckpointResult] = []

    def reset_run_state(self) -> None:
        """Reset per-conversation epoch tape (automatically invoked on new prompts)."""
        self._epochs.clear()
        self._last_msg_count = 0
        self._anchor_fingerprint = ""
        self._last_fold_ai_count = 0
        self._carry_ids.clear()
        self._carry_edits.clear()
        self._carry_handles.clear()
        self._carry_scalars.clear()
        self.fold_decisions.clear()
        self.committed_checkpoints.clear()

    def _sync_run_boundary(self, messages: Sequence[BaseMessage]) -> int:
        anchor_idx = next(
            (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
            -1,
        )
        anchor_fp = _extract_plain_text(messages[anchor_idx].content)[:160] if anchor_idx >= 0 else ""
        if (
            self._last_msg_count > 0
            and (len(messages) < self._last_msg_count or anchor_fp != self._anchor_fingerprint)
        ):
            self.reset_run_state()
        self._last_msg_count = len(messages)
        self._anchor_fingerprint = anchor_fp
        return anchor_idx

    def _extract_observable_signals(
        self, messages: Sequence[BaseMessage]
    ) -> tuple[TaskPhase, int, bool, list[str]]:
        tool_names: list[str] = []
        tool_outputs: list[str] = []
        saw_drift = False
        completed_subgoals = 0
        edited_files: list[str] = []
        for msg in messages:
            if isinstance(msg, AIMessage) and getattr(msg, "tool_calls", None):
                for tc in msg.tool_calls:
                    name = str(tc.get("name") or "")
                    tool_names.append(name)
                    if name in _EDIT_TOOL_NAMES or "edit" in name or "patch" in name:
                        completed_subgoals += 1
                    args = tc.get("args") or {}
                    if isinstance(args, Mapping):
                        fp = str(args.get("file_path") or args.get("path") or "").strip()
                        if fp and (name in _EDIT_TOOL_NAMES or "edit" in name or "write" in name):
                            edited_files.append(f"{name}:{fp}")
            elif isinstance(msg, ToolMessage):
                txt = _extract_plain_text(msg.content)
                tool_outputs.append(txt)
                low = txt.lower()
                if any(marker in low for marker in ("410", "deprecated", "renamed", "schema_drift", "migration", "error:")):
                    saw_drift = True
                if "test_status=pass" in low or "verify=pass" in low:
                    completed_subgoals += 1
        # Rough observable subgoal progress from distinct completed read/audit turns (conservative).
        distinct_tool_batches = sum(1 for m in messages if isinstance(m, ToolMessage))
        completed_subgoals = max(completed_subgoals, distinct_tool_batches // 2)
        phase = infer_observable_phase(tool_names, tool_outputs)
        return phase, completed_subgoals, saw_drift, edited_files

    def _maybe_fold_messages(self, messages: Sequence[BaseMessage]) -> list[BaseMessage] | None:
        if not self.enable_epoch_folding:
            return None

        anchor_idx = self._sync_run_boundary(messages)
        prefix_end = anchor_idx + 1
        total_ai_turns = sum(1 for m in messages if isinstance(m, AIMessage))
        turn = max(1, total_ai_turns + 1)

        # Already-committed immutable prefix (byte-identical across turns).
        prior_cp_msgs = [cp for _, cp in self._epochs]
        fold_start = self._epochs[-1][0] if self._epochs else prefix_end
        if fold_start > len(messages):
            self.reset_run_state()
            fold_start = prefix_end
            prior_cp_msgs = []

        def _assemble_with_committed() -> list[BaseMessage] | None:
            if not prior_cp_msgs:
                return None
            # Strip prefix-bound thinking blocks from surviving messages after the epoch boundary.
            surviving = [strip_bound_reasoning_blocks(m) for m in messages[fold_start:]]
            return [*messages[:prefix_end], *prior_cp_msgs, *surviving]

        ai_turns_since_fold = total_ai_turns - self._last_fold_ai_count
        if ai_turns_since_fold < self.min_turns_between_folds:
            return _assemble_with_committed()

        tail_start = max(fold_start, len(messages) - self.keep_tail_messages)
        # Never split a ToolMessage away from its preceding AIMessage(tool_calls=...).
        while tail_start > fold_start and isinstance(messages[tail_start], ToolMessage):
            tail_start -= 1
        if tail_start <= fold_start:
            return _assemble_with_committed()

        older_slice = messages[fold_start:tail_start]
        tail_slice = messages[tail_start:]
        droppable_tokens = sum(
            count_tokens(_serialize_message_for_count(m), self.encoding_name) for m in older_slice
        )
        shifted_tokens = sum(
            count_tokens(
                _serialize_message_for_count(strip_bound_reasoning_blocks(m)),
                self.encoding_name,
            )
            for m in tail_slice
        )
        prior_tier1_tokens = sum(
            count_tokens(_serialize_message_for_count(cp), self.encoding_name) for cp in prior_cp_msgs
        )
        # Optional extra lower bound if user explicitly set min_tier2_tokens_for_auto_fold.
        if self.min_tier2_tokens_for_auto_fold > 0 and (droppable_tokens + shifted_tokens) < self.min_tier2_tokens_for_auto_fold:
            return _assemble_with_committed()

        # Estimate remaining horizon H_hat_t strictly from observable history.
        phase, completed_subgoals, saw_drift, edited_files = self._extract_observable_signals(messages)
        prompt_text = _extract_plain_text(messages[anchor_idx].content) if anchor_idx >= 0 else ""
        h_est = self.horizon_estimator.estimate(
            turn=turn,
            completed_subgoals=completed_subgoals,
            prompt_text=prompt_text,
            phase=phase,
            saw_error_or_drift=saw_drift,
            expected_amnesia_penalty_turns=self.expected_amnesia_penalty_turns,
        )

        # Evaluate wire-shift economics Delta_C(H_hat_t) > safety_margin.
        decision = evaluate_wire_shift_fold(
            droppable_tokens=droppable_tokens,
            shifted_tokens=shifted_tokens,
            prior_tier1_tokens=prior_tier1_tokens,
            checkpoint_tokens=self.max_checkpoint_tokens,
            h_hat=h_est.h_hat,
            economics=self.economics,
            safety_margin_ratio=self.safety_margin_ratio,
            min_safety_margin_tokens=self.min_safety_margin_tokens,
            min_droppable_tokens=self.min_droppable_tokens,
            breakpoint_pinned_tier1=self.breakpoint_pinned_tier1,
        )
        self.fold_decisions.append(
            {
                "turn": turn,
                "fold_start": fold_start,
                "tail_start": tail_start,
                "ai_turns_since_fold": ai_turns_since_fold,
                "h_hat": h_est.h_hat,
                "h_reason": h_est.reason,
                "phase": h_est.phase,
                "droppable_tokens": decision.droppable_tokens,
                "shifted_tokens": decision.shifted_tokens,
                "prior_tier1_tokens": decision.prior_tier1_tokens,
                "delta_c_usd": round(decision.delta_c_usd, 6),
                "delta_c_read_equiv_tokens": round(decision.delta_c_read_equiv_tokens, 1),
                "safety_margin_tokens": round(decision.safety_margin_tokens, 1),
                "breakeven_dropped_tokens": (
                    round(decision.breakeven_dropped_tokens, 1)
                    if math.isfinite(decision.breakeven_dropped_tokens)
                    else None
                ),
                "should_fold": decision.should_fold,
                "decision_reason": decision.reason,
            }
        )
        if not decision.should_fold:
            return _assemble_with_committed()

        epoch_id = len(self._epochs) + 1
        cp_res = build_structured_checkpoint(
            epoch_id=epoch_id,
            folded_messages=older_slice,
            handle_store=self.handle_store,
            original_goal=prompt_text,
            edited_files=edited_files,
            carry_forward_ids=self._carry_ids,
            carry_forward_edits=self._carry_edits,
            carry_forward_handles=self._carry_handles,
            carry_forward_scalars=self._carry_scalars,
            max_tokens=self.max_checkpoint_tokens,
            encoding_name=self.encoding_name,
        )
        self._carry_ids = list(dict.fromkeys([*self._carry_ids, *cp_res.pinned_ids]))[:8]
        self._carry_edits = list(dict.fromkeys([*self._carry_edits, *cp_res.edit_clues]))[-4:]
        self._carry_handles = list(dict.fromkeys([*self._carry_handles, *cp_res.handle_schemas]))[-4:]
        self._carry_scalars = list(dict.fromkeys([*cp_res.inline_scalars, *self._carry_scalars]))[:6]
        self.committed_checkpoints.append(cp_res)

        cp_msg = HumanMessage(content=cp_res.text)
        self._epochs.append((tail_start, cp_msg))
        self._last_fold_ai_count = total_ai_turns
        self.stats["epoch_folds_applied"] += 1

        surviving_tail = [strip_bound_reasoning_blocks(m) for m in tail_slice]
        return [*messages[:prefix_end], *(cp for _, cp in self._epochs), *surviving_tail]


__all__ = [
    "AdaptiveStrataMiddleware",
    "CHECKPOINT_HEADER_PREFIX",
    "DEFAULT_MAX_CHECKPOINT_TOKENS",
    "FoldingProviderEconomics",
    "FoldDecision",
    "HorizonEstimate",
    "OnlineHorizonEstimator",
    "PROVIDER_ECONOMICS",
    "StructuredCheckpointResult",
    "StructuredEpochCheckpoint",
    "StructuredStratifiedContextManager",
    "build_structured_checkpoint",
    "estimate_initial_subgoal_count",
    "evaluate_wire_shift_fold",
    "extract_file_edit_clues",
    "extract_handle_schemas",
    "extract_inline_scalars",
    "extract_pinned_ids",
    "infer_observable_phase",
    "resolve_provider_economics",
]
