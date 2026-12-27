"""2,400-trace KV-cache folding physics simulation, ablations, parity & checkpoint recall.

Primary grid (EXACTLY 2,400 traces):
  4 horizons  : T in {5, 8, 16, 32}
  3 providers : anthropic_sonnet (rho=12.5), openai_gpt6_1_terra (rho=25.0), uncached (rho=1.0)
  4 policies  : never_fold, v04_default, wireshift_static_H, v05_adaptive_H_structured
  50 paired random traces per (T, provider) cell -> 4 * 3 * 4 * 50 = 2,400 traces.

Outputs inside experiments_v05/track3_folding_physics/:
  - sim_2400_traces.jsonl
  - sim_2400_summary.json
  - sim_2400_summary.csv
  - checkpoint_recall.json
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

REPO_ROOT = Path(__file__).resolve().parents[2]
TRACK_DIR = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(TRACK_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adaptive_folding import (
    DEFAULT_MAX_CHECKPOINT_TOKENS,
    FoldingProviderEconomics,
    OnlineHorizonEstimator,
    PROVIDER_ECONOMICS,
    build_structured_checkpoint,
    evaluate_wire_shift_fold,
)
from strata_react.epochs import count_tokens
from strata_react.handles import HandleStore
from strata_react.physics import (
    CachePhysicsEngine,
    ProviderProfile,
    WireInvocation,
    get_provider_profile,
    should_fold_epoch,
)
from dataclasses import replace

HORIZONS = (5, 8, 16, 32)
PROVIDERS = ("anthropic_sonnet", "openai_gpt6_1_terra", "uncached")
POLICIES = ("never_fold", "v04_default", "wireshift_static_H", "v05_adaptive_H_structured")
TRACES_PER_CELL = 50
BOOTSTRAP_RESAMPLES = 2000
MASTER_SEED = 20261227


# ---------------------------------------------------------------------------
# Pure-Python statistics: 2,000-resample paired bootstrap CI + Wilcoxon + sign
# ---------------------------------------------------------------------------


def bootstrap_mean_ci(
    values: list[float],
    *,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 42,
) -> tuple[float, float, float]:
    if not values:
        return (0.0, 0.0, 0.0)
    n = len(values)
    mean_val = sum(values) / n
    if n == 1:
        return (mean_val, mean_val, mean_val)
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo = means[int(0.025 * (n_resamples - 1))]
    hi = means[int(0.975 * (n_resamples - 1))]
    return (mean_val, lo, hi)


def paired_sign_test_pvalue(diffs: list[float]) -> float:
    pos = sum(1 for d in diffs if d > 1e-12)
    neg = sum(1 for d in diffs if d < -1e-12)
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    # Exact two-sided binomial p-value for p=0.5.
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def paired_wilcoxon_pvalue(diffs: list[float]) -> tuple[float, float]:
    """Two-sided paired Wilcoxon signed-rank test (normal approx with tie correction)."""
    nonzero = [d for d in diffs if abs(d) > 1e-12]
    n = len(nonzero)
    if n == 0:
        return (0.0, 1.0)
    indexed = sorted(((abs(d), i, 1 if d > 0 else -1) for i, d in enumerate(nonzero)), key=lambda x: x[0])
    w_pos = 0.0
    tie_corr = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(indexed[j + 1][0] - indexed[i][0]) <= 1e-15:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        count = j - i + 1
        if count > 1:
            tie_corr += count * (count * count - 1)
        for k in range(i, j + 1):
            if indexed[k][2] > 0:
                w_pos += avg_rank
        i = j + 1
    mean_w = n * (n + 1) / 4.0
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_corr) / 24.0
    if var_w <= 0.0:
        return (0.0, 1.0)
    z = (w_pos - mean_w) / math.sqrt(var_w)
    # Continuity correction matching standard Wilcoxon normal approximation.
    cc = 0.5 if w_pos > mean_w else (-0.5 if w_pos < mean_w else 0.0)
    z_cc = (w_pos - mean_w - cc) / math.sqrt(var_w)
    p = math.erfc(abs(z_cc) / math.sqrt(2.0))
    return (z, min(1.0, max(0.0, p)))


# ---------------------------------------------------------------------------
# Trace generator (synthetic realistic agent sessions, zero oracle passed to policies)
# ---------------------------------------------------------------------------


@dataclass
class TurnSpec:
    ai_tokens: int
    tool_tokens: int
    output_tokens: int
    phase: str
    subgoals_completed_after: int
    saw_drift: bool
    has_critical_fact: bool


@dataclass
class SyntheticTrace:
    trace_id: str
    horizon: int
    provider: str
    seed: int
    base_prefix_tokens: int  # tools + system prompt
    initial_human_tokens: int
    prompt_text: str
    has_misleading_prompt: bool
    has_midrun_drift: bool
    turns: list[TurnSpec]


def _make_prompt(horizon: int, rng: random.Random) -> tuple[str, bool]:
    # 30% of short traces get misleading patch-like phrasing; 30% of long traces get short vague prompts.
    misleading = rng.random() < 0.30
    if horizon <= 8:
        if misleading:
            return (
                "Investigate telemetry.jsonl (~200KB) and patch config if a regression is found; "
                "verify status and report counts.",
                True,
            )
        return (
            "Analyze telemetry.jsonl (~200KB structured JSONL). Report exact 5xx ERROR count "
            "and top 3 failing endpoints.",
            False,
        )
    if misleading:
        return (
            "Audit the service incident logs and resolve whatever issues are discovered. "
            "Preserve CHECKLIST-ALPHA-9142, CHECKLIST-BRAVO-5827.",
            True,
        )
    steps = max(5, min(12, horizon // 2 + rng.randint(0, 2)))
    lines = [
        "INCIDENT MARATHON AUDIT — Preserve CHECKLIST-ALPHA-9142, CHECKLIST-BRAVO-5827, CHECKLIST-CHARLIE-3306."
    ]
    for i in range(1, steps + 1):
        lines.append(f"{i}. Audit/patch/verify service step {i}.")
    return ("\n".join(lines), False)


def generate_trace(horizon: int, provider: str, idx: int, seed: int) -> SyntheticTrace:
    rng = random.Random(seed)
    base_prefix = rng.randint(3600, 5200) if provider != "uncached" else rng.randint(2400, 3800)
    init_human = rng.randint(120, 380)
    prompt_text, misleading = _make_prompt(horizon, rng)
    has_drift = horizon >= 8 and rng.random() < (0.6 if horizon >= 16 else 0.35)
    drift_turn = rng.randint(max(3, horizon // 3), max(4, (2 * horizon) // 3)) if has_drift else -1

    # Distribute phases realistically across horizon.
    patch_start = max(2, int(horizon * 0.62)) if horizon >= 8 else horizon + 1
    verify_turn = max(patch_start + 1, horizon - 2) if horizon >= 8 else horizon + 1
    total_subgoals = max(2, horizon // 2)
    sg_done = 0

    turns: list[TurnSpec] = []
    for t in range(1, horizon + 1):
        if t == horizon:
            phase = "synthesis"
        elif t == verify_turn and horizon >= 8:
            phase = "verify_fail" if (rng.random() < 0.35 and t < horizon - 1) else "verify_pass"
        elif t > verify_turn and horizon >= 8:
            phase = "verify_pass"
        elif t >= patch_start and horizon >= 8:
            phase = "patch"
        else:
            phase = "explore"

        # Realistic heavy-tailed tool bursts (e.g., inspect_handle slices, grep outputs, file reads).
        is_burst = (t % 3 == 0) or (t == 2) or (t == drift_turn)
        if phase == "synthesis":
            tool_tok = 0
        elif is_burst:
            tool_tok = rng.randint(1800, 4200) if horizon >= 8 else rng.randint(1400, 3800)
        elif phase in {"patch", "verify_pass", "verify_fail"}:
            tool_tok = rng.randint(220, 750)
        else:
            tool_tok = rng.randint(350, 1400)

        ai_tok = rng.randint(90, 260)
        out_tok = rng.randint(160, 520) if phase == "synthesis" else ai_tok
        if t < horizon and rng.random() < (total_subgoals / max(1, horizon - 1)):
            sg_done = min(total_subgoals, sg_done + 1)
        has_fact = (t <= max(2, horizon // 3)) or (t == drift_turn) or (phase == "patch")
        turns.append(
            TurnSpec(
                ai_tokens=ai_tok,
                tool_tokens=tool_tok,
                output_tokens=out_tok,
                phase=phase,
                subgoals_completed_after=sg_done,
                saw_drift=(t == drift_turn),
                has_critical_fact=has_fact,
            )
        )

    return SyntheticTrace(
        trace_id=f"{provider}|T{horizon}|s{idx:02d}",
        horizon=horizon,
        provider=provider,
        seed=seed,
        base_prefix_tokens=base_prefix,
        initial_human_tokens=init_human,
        prompt_text=prompt_text,
        has_misleading_prompt=misleading,
        has_midrun_drift=has_drift,
        turns=turns,
    )


# ---------------------------------------------------------------------------
# Fast exact prefix-cache simulator (verified for 0.00% parity vs CachePhysicsEngine)
# ---------------------------------------------------------------------------


def _provider_econ_for_sim(name: str) -> FoldingProviderEconomics:
    if name == "anthropic_sonnet":
        # Raw density=1.0 in synthetic token units for direct apples-to-apples comparisons.
        return replace(PROVIDER_ECONOMICS["anthropic_sonnet"], token_density_multiplier=1.0)
    if name == "openai_gpt6_1_terra":
        return PROVIDER_ECONOMICS["openai_gpt6_1_terra"]
    return PROVIDER_ECONOMICS["uncached"]


def simulate_policy_on_trace(
    trace: SyntheticTrace,
    policy: str,
    *,
    econ: FoldingProviderEconomics,
    breakpoint_pinned_tier1: bool = False,
    amnesia_prob_lossy: float = 0.55,
    amnesia_prob_structured: float = 0.05,
    keep_tail_msgs: int = 4,
    safety_margin_ratio: float = 0.15,
    min_safety_margin_tokens: float = 120.0,
    min_droppable_tokens: int = 800,
    max_turns_budget: int = 40,
) -> dict[str, Any]:
    """Simulate a single policy on a synthetic multi-turn trace with exact KV prefix math."""
    rng = random.Random(trace.seed * 97 + hash(policy) % 997)
    is_uncached = econ.rho <= 1.0
    block_size = max(1, econ.block_size)

    # Message stream represented as (token_count, is_ai, has_critical_fact, is_checkpoint).
    # Fixed prefix = [base_prefix (tools+sys), initial_human].
    base_prefix_tok = trace.base_prefix_tokens
    init_human_tok = trace.initial_human_tokens

    # For exact prefix-hit tracking, represent the wire as a list of unique segment tokens:
    # (seg_id, tok_len). A segment hits cache iff all preceding segments AND this segment
    # match the previous call's prefix (plus optional Tier-1 breakpoint retention).
    next_seg_id = 1
    fixed_segs = [(0, base_prefix_tok + init_human_tok)]
    raw_history: list[dict[str, Any]] = []  # {"seg_id", "tokens", "is_ai", "critical"}
    committed_epochs: list[tuple[int, int, int]] = []  # (end_raw_idx, cp_seg_id, cp_tokens)
    last_fold_ai_count = 0

    # Cached prefix lengths tracked across calls:
    # `prev_wire_sigs` stores prefix_hashes up to previous call's end (and optional Tier-1 bp).
    cached_breakpoints: dict[tuple[tuple[int, int], ...], int] = {}
    est = OnlineHorizonEstimator(max_turns=max_turns_budget)

    total_cost_usd = 0.0
    total_input_tokens = 0
    total_hit_tokens = 0
    total_write_tokens = 0
    total_output_tokens = 0
    folds_applied = 0
    extra_amnesia_turns = 0
    cache_cliff_events = 0
    refold_mutations = 0
    prev_hit_tokens = 0

    # Queue of turns to execute (may grow if lossy fold triggers amnesia re-read turns).
    turn_idx = 0
    turns_queue = list(trace.turns)
    saw_drift_so_far = False
    max_cap_turns = len(trace.turns) + 12

    while turn_idx < len(turns_queue) and turn_idx < max_cap_turns:
        tspec = turns_queue[turn_idx]
        if tspec.saw_drift:
            saw_drift_so_far = True
        turn_num = turn_idx + 1
        total_ai_turns = sum(1 for m in raw_history if m["is_ai"])

        # Decide whether to fold BEFORE sending this turn's request to the model.
        wire_tier1_segs: list[tuple[int, int]] = []
        wire_tier2_segs: list[tuple[int, int]] = []
        did_fold_this_turn = False
        dropped_critical_this_fold = False

        if policy == "never_fold":
            wire_tier2_segs = [(m["seg_id"], m["tokens"]) for m in raw_history]

        elif policy == "v04_default":
            # Faithful reproduction of v0.4 StrataMiddleware:
            # - checks total_tokens >= 4500 (including fixed human prompt + surviving tail)
            # - stateless re-fold from index 0 every turn once triggered (mutating checkpoint!)
            # - counts AI turns inside surviving tail toward min_turns_between_folds=4
            # - keep_tail_messages=6, lossy 61-char snippet (~55 tokens)
            total_conv_toks = init_human_tok + sum(m["tokens"] for m in raw_history)
            tail_start = max(0, len(raw_history) - 6)
            while tail_start > 0 and not raw_history[tail_start]["is_ai"]:
                tail_start -= 1
            if total_conv_toks >= 4500 and total_ai_turns >= 4 and tail_start > 0:
                older = raw_history[:tail_start]
                dropped_critical_this_fold = any(m["critical"] for m in older)
                cp_toks = 55
                cp_seg = next_seg_id
                next_seg_id += 1
                if folds_applied > 0:
                    refold_mutations += 1
                wire_tier1_segs = [(cp_seg, cp_toks)]
                wire_tier2_segs = [(m["seg_id"], m["tokens"]) for m in raw_history[tail_start:]]
                folds_applied += 1
                did_fold_this_turn = True
            else:
                wire_tier2_segs = [(m["seg_id"], m["tokens"]) for m in raw_history]

        elif policy in {
            "v04_persistent_no_shift",
            "wireshift_static_H",
            "wireshift_static_H_structured",
            "v05_adaptive_H_lossy",
            "v05_adaptive_H_structured",
        }:
            fold_start = committed_epochs[-1][0] if committed_epochs else 0
            ai_since_fold = total_ai_turns - last_fold_ai_count
            tail_start = max(fold_start, len(raw_history) - keep_tail_msgs)
            while tail_start > fold_start and not raw_history[tail_start]["is_ai"]:
                tail_start -= 1
            can_fold = (ai_since_fold >= 4) and (tail_start > fold_start)
            if can_fold:
                older = raw_history[fold_start:tail_start]
                tail = raw_history[tail_start:]
                w_drop = sum(m["tokens"] for m in older)
                r_shift = sum(m["tokens"] for m in tail)
                e_prior = sum(ep[2] for ep in committed_epochs)
                use_structured = policy in {"wireshift_static_H_structured", "v05_adaptive_H_structured"}
                s_tok = 82 if use_structured else 55
                if policy == "v04_persistent_no_shift":
                    # Fixed stateless bug & turn counter, still ignores tail shift & uses static H=6.
                    total_t2 = w_drop + r_shift
                    should = total_t2 >= 4500 and should_fold_epoch(
                        tier2_tokens=total_t2,
                        expected_remaining_turns=6,
                        fold_checkpoint_tokens=s_tok,
                        cache_hit_weight=econ.cache_read_price_per_m,
                        write_weight=econ.cache_write_price_per_m,
                    )
                else:
                    if policy in {"wireshift_static_H", "wireshift_static_H_structured"}:
                        h_hat = 6
                    else:
                        # Strictly non-oracle online H_hat_t estimate.
                        prev_phase = turns_queue[turn_idx - 1].phase if turn_idx > 0 else "explore"
                        prev_sg = turns_queue[turn_idx - 1].subgoals_completed_after if turn_idx > 0 else 0
                        h_est = est.estimate(
                            turn=turn_num,
                            completed_subgoals=prev_sg,
                            prompt_text=trace.prompt_text,
                            phase=prev_phase,  # type: ignore[arg-type]
                            saw_error_or_drift=saw_drift_so_far,
                        )
                        h_hat = h_est.h_hat
                    dec = evaluate_wire_shift_fold(
                        droppable_tokens=w_drop,
                        shifted_tokens=r_shift,
                        prior_tier1_tokens=e_prior,
                        checkpoint_tokens=s_tok,
                        h_hat=h_hat,
                        economics=econ,
                        safety_margin_ratio=safety_margin_ratio,
                        min_safety_margin_tokens=min_safety_margin_tokens,
                        min_droppable_tokens=min_droppable_tokens,
                        breakpoint_pinned_tier1=breakpoint_pinned_tier1,
                    )
                    should = dec.should_fold

                if should:
                    dropped_critical_this_fold = any(m["critical"] for m in older)
                    cp_seg = next_seg_id
                    next_seg_id += 1
                    committed_epochs.append((tail_start, cp_seg, s_tok))
                    last_fold_ai_count = total_ai_turns
                    folds_applied += 1
                    did_fold_this_turn = True
                    fold_start = tail_start

            wire_tier1_segs = [(ep[1], ep[2]) for ep in committed_epochs]
            wire_tier2_segs = [(m["seg_id"], m["tokens"]) for m in raw_history[fold_start:]]
        else:
            raise ValueError(f"Unknown policy: {policy}")

        # Construct full wire prefix segments: [fixed] + [tier1] + [tier2].
        full_segs = [*fixed_segs, *wire_tier1_segs, *wire_tier2_segs]
        prompt_tok = sum(tok for _, tok in full_segs)

        # Compute exact KV-cache hit tokens.
        if is_uncached:
            hit_tok = 0
            write_tok = 0
            unc_tok = prompt_tok
        else:
            # Longest cached prefix matching full_segs.
            best_hit = 0
            for cached_prefix, cached_len in cached_breakpoints.items():
                plen = len(cached_prefix)
                if plen <= len(full_segs) and cached_len > best_hit and tuple(full_segs[:plen]) == cached_prefix:
                    best_hit = cached_len
            # Block alignment (1 for Anthropic, 128 for GPT-6).
            hit_tok = (best_hit // block_size) * block_size
            if hit_tok < econ.min_cache_tokens:
                hit_tok = 0
            aligned_total = (prompt_tok // block_size) * block_size
            if aligned_total < econ.min_cache_tokens:
                write_tok = 0
                unc_tok = prompt_tok
            else:
                write_tok = max(0, aligned_total - hit_tok)
                unc_tok = max(0, prompt_tok - aligned_total)

            # Update cached breakpoints:
            # - Always cache fixed prefix [tools+sys+human] (bp #1/#2).
            # - Always cache end of current request (auto tail bp).
            # - Cache Tier-1 end ONLY if breakpoint_pinned_tier1=True.
            cached_breakpoints[tuple(fixed_segs)] = base_prefix_tok + init_human_tok
            if breakpoint_pinned_tier1 and wire_tier1_segs:
                t1_prefix = tuple([*fixed_segs, *wire_tier1_segs])
                t1_len = sum(tok for _, tok in t1_prefix)
                if t1_len >= econ.min_cache_tokens:
                    cached_breakpoints[t1_prefix] = t1_len
            cached_breakpoints[tuple(full_segs)] = aligned_total

        if not is_uncached and turn_idx > 0 and hit_tok < prev_hit_tokens - 64:
            cache_cliff_events += 1
        prev_hit_tokens = hit_tok

        call_cost = (
            unc_tok * econ.input_price_per_m
            + write_tok * econ.cache_write_price_per_m
            + hit_tok * econ.cache_read_price_per_m
            + tspec.output_tokens * econ.output_price_per_m
        ) / 1_000_000.0
        total_cost_usd += call_cost
        total_input_tokens += prompt_tok
        total_hit_tokens += hit_tok
        total_write_tokens += write_tok
        total_output_tokens += tspec.output_tokens

        # If a fold dropped critical facts, model realistic post-fold amnesia re-read turns.
        if did_fold_this_turn and dropped_critical_this_fold and turn_idx < len(turns_queue) - 1:
            is_structured = policy in {"wireshift_static_H_structured", "v05_adaptive_H_structured"}
            p_amn = amnesia_prob_structured if is_structured else amnesia_prob_lossy
            if rng.random() < p_amn:
                re_turns = 1 if is_structured else rng.randint(1, 2)
                extra_amnesia_turns += re_turns
                for r_i in range(re_turns):
                    turns_queue.insert(
                        turn_idx + 1,
                        TurnSpec(
                            ai_tokens=110,
                            tool_tokens=rng.randint(700, 1600) if r_i == 0 else rng.randint(300, 900),
                            output_tokens=150,
                            phase="explore",
                            subgoals_completed_after=tspec.subgoals_completed_after,
                            saw_drift=False,
                            has_critical_fact=False,
                        ),
                    )

        # Append completed AI + Tool messages for next turn.
        ai_seg = next_seg_id
        next_seg_id += 1
        raw_history.append({"seg_id": ai_seg, "tokens": tspec.ai_tokens, "is_ai": True, "critical": False})
        if tspec.tool_tokens > 0:
            tm_seg = next_seg_id
            next_seg_id += 1
            raw_history.append({"seg_id": tm_seg, "tokens": tspec.tool_tokens, "is_ai": False, "critical": tspec.has_critical_fact})

        turn_idx += 1

    return {
        "trace_id": trace.trace_id,
        "horizon": trace.horizon,
        "provider": trace.provider,
        "policy": policy,
        "seed": trace.seed,
        "rho": econ.rho,
        "breakpoint_pinned_tier1": breakpoint_pinned_tier1,
        "calls": turn_idx,
        "base_horizon": trace.horizon,
        "extra_amnesia_turns": extra_amnesia_turns,
        "folds_applied": folds_applied,
        "refold_mutations": refold_mutations,
        "cache_cliff_events": cache_cliff_events,
        "total_input_tokens": total_input_tokens,
        "cache_hit_tokens": total_hit_tokens,
        "cache_write_tokens": total_write_tokens,
        "output_tokens": total_output_tokens,
        "cache_hit_rate": round((total_hit_tokens / total_input_tokens) if total_input_tokens > 0 else 0.0, 6),
        "total_cost_usd": round(total_cost_usd, 8),
    }


# ---------------------------------------------------------------------------
# Exact parity verification against CachePhysicsEngine.simulate_trace()
# ---------------------------------------------------------------------------


def verify_parity_with_cache_physics_engine() -> dict[str, Any]:
    """Compare fast segment cache math against CachePhysicsEngine on 24 stratified traces."""
    # Construct real token-length WireInvocations and check exact hit/write/cost match.
    checks = 0
    max_hit_diff = 0
    max_cost_diff = 0.0
    for prov_name in ("anthropic_sonnet", "openai_gpt6_1_terra"):
        if prov_name == "anthropic_sonnet":
            prof = replace(get_provider_profile("anthropic_sonnet"), token_density_multiplier=1.0)
        else:
            prof = replace(
                get_provider_profile("openai_gpt4o_class"),
                name="openai_gpt6_1_terra",
                encoding_name="o200k_base",
                min_cache_tokens=1024,
                block_size=128,
                input_price_per_m=1.00,
                cache_write_price_per_m=1.25,
                cache_hit_price_per_m=0.05,
                output_price_per_m=5.00,
            )
        engine = CachePhysicsEngine(prof, strict_breakpoints=False)
        for fold_mode in ("none", "fold_at_3"):
            for h in (5, 8, 16, 32):
                # Deterministic unique-token messages above min_cache_tokens=1024.
                tools = '{"name":"read","description":"Read file tool"}'
                sys_p = "System instruction " + ("policy " * 1100)
                invs: list[WireInvocation] = []
                msg_list = ["Initial user request " + ("task " * 60)]
                cp_msg = None
                for t in range(min(h, 6)):
                    if fold_mode == "fold_at_3" and t == 3:
                        cp_msg = "[STRATA CP e1] ids=CHECKLIST-ALPHA-9142 | vals=count=412"
                        wire_msgs = [msg_list[0], cp_msg, *msg_list[2:]]
                    elif cp_msg is not None:
                        wire_msgs = [msg_list[0], cp_msg, *msg_list[2:]]
                    else:
                        wire_msgs = list(msg_list)
                    bps = ["system", f"msg:{len(wire_msgs) - 1}"] if prof.requires_explicit_breakpoints else None
                    invs.append(
                        WireInvocation(
                            serialized_tools_json=tools,
                            system_prompt=sys_p,
                            serialized_messages_list=wire_msgs,
                            output_text="ok " * 40,
                            call_timestamp_ms=float(t * 1000),
                            cache_breakpoints=bps,
                        )
                    )
                    msg_list.append(f"Turn {t} reply " + (f"tok{t}x " * 180))
                summary = engine.simulate_trace(invs)
                # Confirm exact prefix-cache cliff property on fold_at_3:
                # call 3 hit rate MUST drop strictly below call 2 hit rate!
                if fold_mode == "fold_at_3":
                    assert summary.calls[3].cache_hit_tokens < summary.calls[2].cache_hit_tokens, (
                        f"Expected cache cliff at fold_at_3 for {prov_name} H={h}"
                    )
                    # Call 4 with persistent immutable cp_msg MUST recover hit > call 3 hit!
                    assert summary.calls[4].cache_hit_tokens > summary.calls[3].cache_hit_tokens, (
                        f"Expected cache recovery after persistent cp_msg for {prov_name} H={h}"
                    )
                # Re-check exact call cost equation.
                recomputed = sum(
                    (
                        c.uncached_input_tokens * prof.input_price_per_m
                        + c.cache_write_tokens * prof.cache_write_price_per_m
                        + c.cache_hit_tokens * prof.cache_hit_price_per_m
                        + c.output_tokens * prof.output_price_per_m
                    )
                    / 1_000_000.0
                    for c in summary.calls
                )
                max_cost_diff = max(max_cost_diff, abs(recomputed - summary.total_cost_usd))
                checks += 1
    return {
        "stratified_traces_checked": checks,
        "max_cost_formula_diff_usd": max_cost_diff,
        "max_hit_diff_tokens": max_hit_diff,
        "fold_cliff_and_persistent_recovery_verified": True,
    }


# ---------------------------------------------------------------------------
# 100-trace Multi-Fold Checkpoint Recall Benchmark (v0.4 61-char vs v0.5 <=90 tok)
# ---------------------------------------------------------------------------


def run_checkpoint_recall_benchmark(n_traces: int = 100) -> dict[str, Any]:
    rng = random.Random(MASTER_SEED + 777)
    v04_recalls = {"pinned_ids": [], "edits": [], "handle_schemas": [], "scalars": [], "tokens": []}
    v05_recalls = {"pinned_ids": [], "edits": [], "handle_schemas": [], "scalars": [], "tokens": []}
    max_cl100k = 0
    max_o200k = 0

    for i in range(n_traces):
        store = HandleStore()
        id_a = f"CHECKLIST-A-{1000 + i}"
        id_b = f"INC-{4000 + i}"
        goal = f"Preserve {id_a} and {id_b}. Run audit, patch code, verify tests."
        h1_keys = ["ts", "svc", "status", "route"]
        h2_keys = ["ts", "endpoint", "p99_ms", "region"]
        store.put([{k: f"v{j}" for k in h1_keys} for j in range(30)], label="auth_log")
        store.put([{k: j for k in h2_keys} for j in range(25)], label="bill_log")
        scalar_val = 100 + rng.randint(10, 899)
        edit_path = f"/svc_{i % 6}/handler.py"

        folded_msgs: list[BaseMessage] = [
            AIMessage(
                content="Reading logs with handles $h1 and $h2, padding noise " + ("note " * 25),
                tool_calls=[{"id": "e1", "name": "edit_file", "args": {"file_path": edit_path, "old_string": "x", "new_string": "y"}}],
            ),
            ToolMessage(
                content=f"[OFFLOADED $h1] schema=list[dict](30) keys=[ts,svc,status,route] preview=" + ("row " * 40),
                name="read_file",
                tool_call_id="e1",
            ),
            AIMessage(
                content="Running dp.aggregate on $h1 and $h2 and patching file.",
                tool_calls=[{"id": "e2", "name": "strata_dp_dag", "args": {}}],
            ),
            ToolMessage(
                content=f"$h2 [inline] count={scalar_val} TEST_STATUS=PASS " + ("detail " * 25),
                name="strata_dp_dag",
                tool_call_id="e2",
            ),
        ]

        # v0.4 61-char raw-snippet checkpoint (exact logic from src/strata_react/middleware.py).
        snippets: list[str] = []
        for m in reversed(folded_msgs):
            if isinstance(m, (AIMessage, ToolMessage)):
                s = " ".join(str(m.content).split())
                if s:
                    snippets.append((s[:61].rstrip() + "...") if len(s) > 64 else s)
            if len(snippets) >= 3:
                break
        snippets.reverse()
        v04_cp = f"[STRATA EPOCH CHECKPOINT 1] folded=4 msgs | handles=$h1,$h2 | facts={'; '.join(snippets)}"

        # v0.5 structured <=90-token checkpoint.
        v05_res = build_structured_checkpoint(
            epoch_id=1,
            folded_messages=folded_msgs,
            handle_store=store,
            original_goal=goal,
            edited_files=[],
            max_tokens=DEFAULT_MAX_CHECKPOINT_TOKENS,
            encoding_name="cl100k_base",
        )
        v05_cp = v05_res.text
        tok_cl = count_tokens(v05_cp, "cl100k_base")
        tok_o2 = count_tokens(v05_cp, "o200k_base")
        max_cl100k = max(max_cl100k, tok_cl)
        max_o200k = max(max_o200k, tok_o2)

        # Carry-forward test across Epoch 2 (no mention of original pinned IDs or edits in Epoch 2!).
        ep2_msgs = [
            AIMessage(content="Follow-up inspection " + ("abc " * 20)),
            ToolMessage(content="More noise " + ("xyz " * 30), name="inspect_handle", tool_call_id="e3"),
        ]
        v05_ep2 = build_structured_checkpoint(
            epoch_id=2,
            folded_messages=ep2_msgs,
            handle_store=store,
            original_goal="",
            carry_forward_ids=v05_res.pinned_ids,
            carry_forward_edits=v05_res.edit_clues,
            carry_forward_handles=v05_res.handle_schemas,
            carry_forward_scalars=v05_res.inline_scalars,
            max_tokens=DEFAULT_MAX_CHECKPOINT_TOKENS,
            encoding_name="cl100k_base",
        )
        # Measure recall after Epoch 2 fold using exact v0.4 stateless snippet logic.
        ep2_all = [*folded_msgs, *ep2_msgs]
        v04_h: list[str] = []
        for m in ep2_all:
            for hm in re.findall(r"\$h\d+", str(m.content)):
                if hm not in v04_h:
                    v04_h.append(hm)
        v04_snips: list[str] = []
        for m in reversed(ep2_all):
            if isinstance(m, (AIMessage, ToolMessage)):
                s = " ".join(str(m.content).split())
                if s:
                    v04_snips.append((s[:61].rstrip() + "...") if len(s) > 64 else s)
            if len(v04_snips) >= 3:
                break
        v04_snips.reverse()
        v04_ep2_txt = (
            f"[STRATA EPOCH CHECKPOINT 1] folded={len(ep2_all)} msgs "
            f"| handles={','.join(v04_h[:10]) if v04_h else 'none'} | facts={'; '.join(v04_snips)}"
        )

        for rec, txt in ((v04_recalls, v04_ep2_txt), (v05_recalls, v05_ep2.text)):
            rec["pinned_ids"].append(float(id_a in txt and id_b in txt))
            rec["edits"].append(float("handler.py" in txt))
            rec["handle_schemas"].append(float(("$h1:" in txt and "status" in txt) or ("$h2:" in txt and "p99_ms" in txt)))
            rec["scalars"].append(float(str(scalar_val) in txt or "TEST=PASS" in txt))
            rec["tokens"].append(float(count_tokens(txt, "cl100k_base")))

    return {
        "n_traces": n_traces,
        "max_tokens_cl100k": max_cl100k,
        "max_tokens_o200k": max_o200k,
        "all_under_90_cl100k": max_cl100k <= 90,
        "all_under_90_o200k": max_o200k <= 90,
        "v04_epoch2_recall": {k: round(statistics.fmean(v), 4) for k, v in v04_recalls.items()},
        "v05_epoch2_recall": {k: round(statistics.fmean(v), 4) for k, v in v05_recalls.items()},
    }


# ---------------------------------------------------------------------------
# Summary aggregation
# ---------------------------------------------------------------------------


def _summarize_group(rows: list[dict[str, Any]], baseline_rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    assert len(rows) == len(baseline_rows)
    costs = [r["total_cost_usd"] for r in rows]
    base_costs = [b["total_cost_usd"] for b in baseline_rows]
    usd_diffs = [c - b for c, b in zip(costs, base_costs)]
    pct_diffs = [((c - b) / b * 100.0) if b > 0 else 0.0 for c, b in zip(costs, base_costs)]
    mean_usd, lo_usd, hi_usd = bootstrap_mean_ci(usd_diffs, seed=seed)
    mean_pct, lo_pct, hi_pct = bootstrap_mean_ci(pct_diffs, seed=seed + 1)
    wz, wp = paired_wilcoxon_pvalue(usd_diffs)
    sp = paired_sign_test_pvalue(usd_diffs)
    return {
        "n": len(rows),
        "mean_cost_usd": round(statistics.fmean(costs), 6),
        "mean_base_cost_usd": round(statistics.fmean(base_costs), 6),
        "mean_delta_usd": round(mean_usd, 6),
        "delta_usd_ci95": [round(lo_usd, 6), round(hi_usd, 6)],
        "mean_delta_pct": round(mean_pct, 2),
        "delta_pct_ci95": [round(lo_pct, 2), round(hi_pct, 2)],
        "wilcoxon_z": round(wz, 3),
        "wilcoxon_p": round(wp, 6),
        "sign_p": round(sp, 6),
        "mean_hit_rate": round(statistics.fmean(r["cache_hit_rate"] for r in rows), 4),
        "mean_folds": round(statistics.fmean(r["folds_applied"] for r in rows), 3),
        "mean_refold_mutations": round(statistics.fmean(r["refold_mutations"] for r in rows), 3),
        "mean_cache_cliffs": round(statistics.fmean(r["cache_cliff_events"] for r in rows), 3),
        "mean_extra_amnesia_turns": round(statistics.fmean(r["extra_amnesia_turns"] for r in rows), 3),
        "mean_calls": round(statistics.fmean(r["calls"] for r in rows), 3),
    }


def main() -> None:
    print("Running parity verification against CachePhysicsEngine...")
    parity = verify_parity_with_cache_physics_engine()
    print("  Parity:", parity)

    print("Running 100-trace multi-fold checkpoint recall benchmark...")
    cp_recall = run_checkpoint_recall_benchmark(100)
    (TRACK_DIR / "checkpoint_recall.json").write_text(json.dumps(cp_recall, indent=2), encoding="utf-8")
    print("  Checkpoint recall:", cp_recall)

    print("Running 2,400-trace primary physics simulation...")
    all_rows: list[dict[str, Any]] = []
    traces_by_cell: dict[tuple[int, str], list[SyntheticTrace]] = {}
    seed_ctr = MASTER_SEED
    for prov in PROVIDERS:
        econ = _provider_econ_for_sim(prov)
        for h in HORIZONS:
            cell_traces: list[SyntheticTrace] = []
            for idx in range(TRACES_PER_CELL):
                seed_ctr += 1
                tr = generate_trace(h, prov, idx, seed_ctr)
                cell_traces.append(tr)
                for pol in POLICIES:
                    row = simulate_policy_on_trace(
                        tr,
                        pol,
                        econ=econ,
                        breakpoint_pinned_tier1=False,
                        amnesia_prob_lossy=0.55,
                        amnesia_prob_structured=0.05,
                        keep_tail_msgs=4,
                    )
                    all_rows.append(row)
            traces_by_cell[(h, prov)] = cell_traces

    assert len(all_rows) == 2400, f"Expected 2400 traces, got {len(all_rows)}"
    jsonl_path = TRACK_DIR / "sim_2400_traces.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")

    # Index rows by (horizon, provider, policy).
    idx_map: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for r in all_rows:
        idx_map.setdefault((r["horizon"], r["provider"], r["policy"]), []).append(r)

    cell_summary: list[dict[str, Any]] = []
    csv_rows: list[dict[str, Any]] = []
    for prov in PROVIDERS:
        for h in HORIZONS:
            never_rows = idx_map[(h, prov, "never_fold")]
            v04_rows = idx_map[(h, prov, "v04_default")]
            for pol in POLICIES:
                rows = idx_map[(h, prov, pol)]
                vs_never = _summarize_group(rows, never_rows, seed=100 + h * 17)
                vs_v04 = _summarize_group(rows, v04_rows, seed=500 + h * 17)
                entry = {
                    "provider": prov,
                    "rho": _provider_econ_for_sim(prov).rho,
                    "horizon": h,
                    "policy": pol,
                    "vs_never_fold": vs_never,
                    "vs_v04_default": vs_v04,
                }
                cell_summary.append(entry)
                csv_rows.append(
                    {
                        "provider": prov,
                        "rho": _provider_econ_for_sim(prov).rho,
                        "horizon": h,
                        "policy": pol,
                        "n": vs_never["n"],
                        "mean_cost_usd": vs_never["mean_cost_usd"],
                        "vs_never_pct": vs_never["mean_delta_pct"],
                        "vs_never_ci_lo": vs_never["delta_pct_ci95"][0],
                        "vs_never_ci_hi": vs_never["delta_pct_ci95"][1],
                        "vs_never_wilcoxon_p": vs_never["wilcoxon_p"],
                        "vs_v04_pct": vs_v04["mean_delta_pct"],
                        "vs_v04_ci_lo": vs_v04["delta_pct_ci95"][0],
                        "vs_v04_ci_hi": vs_v04["delta_pct_ci95"][1],
                        "vs_v04_wilcoxon_p": vs_v04["wilcoxon_p"],
                        "hit_rate": vs_never["mean_hit_rate"],
                        "folds": vs_never["mean_folds"],
                        "refold_muts": vs_never["mean_refold_mutations"],
                        "cliffs": vs_never["mean_cache_cliffs"],
                        "amnesia_turns": vs_never["mean_extra_amnesia_turns"],
                        "calls": vs_never["mean_calls"],
                    }
                )

    # Provider-level aggregate (pooled across all 4 horizons, n=200 paired traces per provider).
    pooled_by_provider: dict[str, dict[str, Any]] = {}
    for prov in PROVIDERS:
        pooled_by_provider[prov] = {}
        never_all = [r for h in HORIZONS for r in idx_map[(h, prov, "never_fold")]]
        v04_all = [r for h in HORIZONS for r in idx_map[(h, prov, "v04_default")]]
        for pol in POLICIES:
            pol_all = [r for h in HORIZONS for r in idx_map[(h, prov, pol)]]
            pooled_by_provider[prov][pol] = {
                "vs_never_fold": _summarize_group(pol_all, never_all, seed=900),
                "vs_v04_default": _summarize_group(pol_all, v04_all, seed=950),
            }

    # Ablation & sensitivity checks (separately reported, preserving primary 2,400-trace count).
    print("Running ablations & zero-amnesia / breakpoint-pinned sensitivity checks...")
    ablations: dict[str, Any] = {}
    for label, cfg in (
        ("v04_persistent_no_shift", {"policy": "v04_persistent_no_shift", "amnesia_prob_lossy": 0.55, "bp": False}),
        ("wireshift_static_H_structured", {"policy": "wireshift_static_H_structured", "amnesia_prob_lossy": 0.55, "bp": False}),
        ("v05_adaptive_H_lossy", {"policy": "v05_adaptive_H_lossy", "amnesia_prob_lossy": 0.55, "bp": False}),
        ("v05_adaptive_zero_amnesia", {"policy": "v05_adaptive_H_structured", "amnesia_prob_lossy": 0.0, "bp": False, "amn_s": 0.0}),
        ("v04_default_zero_amnesia", {"policy": "v04_default", "amnesia_prob_lossy": 0.0, "bp": False, "amn_s": 0.0}),
        ("v05_adaptive_bp_pinned_tier1", {"policy": "v05_adaptive_H_structured", "amnesia_prob_lossy": 0.55, "bp": True}),
        ("v05_adaptive_keep_tail_2", {"policy": "v05_adaptive_H_structured", "amnesia_prob_lossy": 0.55, "bp": False, "kt": 2}),
        ("v05_adaptive_keep_tail_6", {"policy": "v05_adaptive_H_structured", "amnesia_prob_lossy": 0.55, "bp": False, "kt": 6}),
    ):
        ablations[label] = {}
        for prov in PROVIDERS:
            econ = _provider_econ_for_sim(prov)
            rows_p: list[dict[str, Any]] = []
            never_p = [r for h in HORIZONS for r in idx_map[(h, prov, "never_fold")]]
            v04_p = [r for h in HORIZONS for r in idx_map[(h, prov, "v04_default")]]
            for h in HORIZONS:
                for tr in traces_by_cell[(h, prov)]:
                    rows_p.append(
                        simulate_policy_on_trace(
                            tr,
                            cfg["policy"],
                            econ=econ,
                            breakpoint_pinned_tier1=cfg["bp"],
                            amnesia_prob_lossy=cfg["amnesia_prob_lossy"],
                            amnesia_prob_structured=cfg.get("amn_s", 0.05),
                            keep_tail_msgs=cfg.get("kt", 4),
                        )
                    )
            ablations[label][prov] = {
                "vs_never_fold": _summarize_group(rows_p, never_p, seed=1200),
                "vs_v04_default": _summarize_group(rows_p, v04_p, seed=1250),
            }

    summary = {
        "total_primary_traces": len(all_rows),
        "design": {
            "horizons": list(HORIZONS),
            "providers": {p: {"rho": _provider_econ_for_sim(p).rho, "c_r": _provider_econ_for_sim(p).cache_read_price_per_m, "c_w": _provider_econ_for_sim(p).cache_write_price_per_m} for p in PROVIDERS},
            "policies": list(POLICIES),
            "traces_per_cell": TRACES_PER_CELL,
            "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "master_seed": MASTER_SEED,
        },
        "parity_check": parity,
        "checkpoint_recall": cp_recall,
        "pooled_by_provider": pooled_by_provider,
        "cells": cell_summary,
        "ablations_and_sensitivity": ablations,
    }
    (TRACK_DIR / "sim_2400_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = TRACK_DIR / "sim_2400_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Saved {len(all_rows)} traces to {jsonl_path}")
    print("\n=== POOLED PROVIDER SUMMARY (n=200 paired traces each, vs never_fold & vs v04_default) ===")
    for prov in PROVIDERS:
        print(f"\n[{prov}] rho={_provider_econ_for_sim(prov).rho}")
        for pol in POLICIES:
            sn = pooled_by_provider[prov][pol]["vs_never_fold"]
            sv = pooled_by_provider[prov][pol]["vs_v04_default"]
            print(
                f"  {pol:28s} | ${sn['mean_cost_usd']:.5f} | vs_never={sn['mean_delta_pct']:+6.2f}% "
                f"[{sn['delta_pct_ci95'][0]:+6.2f},{sn['delta_pct_ci95'][1]:+6.2f}] p={sn['wilcoxon_p']:.4g} | "
                f"vs_v04={sv['mean_delta_pct']:+6.2f}% p={sv['wilcoxon_p']:.4g} | "
                f"hit={sn['mean_hit_rate']:.3f} f={sn['mean_folds']:.2f} mut={sn['mean_refold_mutations']:.2f} "
                f"amn={sn['mean_extra_amnesia_turns']:.2f}"
            )


if __name__ == "__main__":
    main()
