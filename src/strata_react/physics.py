from __future__ import annotations

import hashlib
import json
import math
import re
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import lru_cache
import statistics
from typing import Any, Mapping, Sequence

try:
    import tiktoken
except ImportError:  # pragma: no cover - optional fallback only if tiktoken is missing
    tiktoken = None  # type: ignore[assignment]


_FALLBACK_TOKEN_RE = re.compile(r"\S+|\n")
_SECTION_TOOLS_END = "\n<</TOOLS>>\n"
_SECTION_SYS = "<<SYS>>\n"
_SECTION_SYS_END = "\n<</SYS>>\n"
_SECTION_MSG_FMT = "<<MSG:{idx}>>\n"
_SECTION_MSG_END = "\n<</MSG>>\n"


@dataclass(frozen=True)
class ProviderProfile:
    """KV-cache, pricing, and latency physics for a target LLM serving stack."""

    name: str
    encoding_name: str
    min_cache_tokens: int
    block_size: int
    ttl_ms: float
    input_price_per_m: float
    cache_write_price_per_m: float
    cache_hit_price_per_m: float
    output_price_per_m: float
    uncached_ttft_base_ms: float
    uncached_ttft_ms_per_1k: float
    cached_ttft_base_ms: float
    cached_ttft_ms_per_1k: float
    decode_ms_per_tok: float
    requires_explicit_breakpoints: bool = False
    max_cache_breakpoints: int | None = None
    hbm_capacity_blocks: int | None = None
    gpu_cache_ttl_ms: float | None = None
    token_density_multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.token_density_multiplier <= 0.0:
            raise ValueError(
                f"token_density_multiplier must be > 0.0, got {self.token_density_multiplier}"
            )

    @property
    def effective_ttl_ms(self) -> float:
        return self.gpu_cache_ttl_ms if self.gpu_cache_ttl_ms is not None else self.ttl_ms


PROVIDER_PROFILES: dict[str, ProviderProfile] = {
    "anthropic_sonnet": ProviderProfile(
        name="anthropic_sonnet",
        encoding_name="cl100k_base",
        min_cache_tokens=1024,
        block_size=1,
        ttl_ms=300_000.0,
        input_price_per_m=3.00,
        cache_write_price_per_m=3.75,
        cache_hit_price_per_m=0.30,
        output_price_per_m=15.00,
        uncached_ttft_base_ms=180.0,
        uncached_ttft_ms_per_1k=45.0,
        cached_ttft_base_ms=120.0,
        cached_ttft_ms_per_1k=6.0,
        decode_ms_per_tok=14.0,
        requires_explicit_breakpoints=True,
        max_cache_breakpoints=4,
        hbm_capacity_blocks=None,
        gpu_cache_ttl_ms=None,
    ),
    "openai_gpt4o_class": ProviderProfile(
        name="openai_gpt4o_class",
        encoding_name="o200k_base",
        min_cache_tokens=1024,
        block_size=128,
        ttl_ms=300_000.0,
        input_price_per_m=2.50,
        cache_write_price_per_m=2.50,
        cache_hit_price_per_m=1.25,
        output_price_per_m=10.00,
        uncached_ttft_base_ms=170.0,
        uncached_ttft_ms_per_1k=40.0,
        cached_ttft_base_ms=115.0,
        cached_ttft_ms_per_1k=5.5,
        decode_ms_per_tok=11.0,
        requires_explicit_breakpoints=False,
        max_cache_breakpoints=None,
        hbm_capacity_blocks=None,
        gpu_cache_ttl_ms=None,
    ),
    "gemini_pro_class": ProviderProfile(
        name="gemini_pro_class",
        encoding_name="o200k_base",
        min_cache_tokens=1024,
        block_size=128,
        ttl_ms=300_000.0,
        input_price_per_m=1.25,
        cache_write_price_per_m=1.25,
        cache_hit_price_per_m=0.3125,
        output_price_per_m=10.00,
        uncached_ttft_base_ms=210.0,
        uncached_ttft_ms_per_1k=32.0,
        cached_ttft_base_ms=135.0,
        cached_ttft_ms_per_1k=4.5,
        decode_ms_per_tok=12.0,
        requires_explicit_breakpoints=False,
        max_cache_breakpoints=None,
        hbm_capacity_blocks=None,
        gpu_cache_ttl_ms=None,
    ),
    "vllm_sglang_radix": ProviderProfile(
        name="vllm_sglang_radix",
        encoding_name="cl100k_base",
        min_cache_tokens=16,
        block_size=16,
        ttl_ms=30_000.0,
        input_price_per_m=0.40,
        cache_write_price_per_m=0.40,
        cache_hit_price_per_m=0.04,
        output_price_per_m=1.20,
        uncached_ttft_base_ms=45.0,
        uncached_ttft_ms_per_1k=22.0,
        cached_ttft_base_ms=25.0,
        cached_ttft_ms_per_1k=2.5,
        decode_ms_per_tok=7.0,
        requires_explicit_breakpoints=False,
        max_cache_breakpoints=None,
        hbm_capacity_blocks=4096,
        gpu_cache_ttl_ms=30_000.0,
    ),
}


CALIBRATED_PROVIDER_PROFILES: dict[str, ProviderProfile] = {
    # Empirically calibrated median server-to-cl100k_base ratio across 18 live
    # claude-sonnet-5-6 runs (live_summary.json + live_v02_summary.json):
    # min=1.2035, max=1.8380, mean=1.5642, median=1.5991.
    "anthropic_sonnet_5_6_calibrated": replace(
        PROVIDER_PROFILES["anthropic_sonnet"],
        name="anthropic_sonnet_5_6_calibrated",
        token_density_multiplier=1.5991,
    ),
}


def make_calibrated_profile(
    base_name: str,
    token_density_multiplier: float,
    *,
    name: str | None = None,
) -> ProviderProfile:
    """Clone a base provider profile with a custom tokenizer density multiplier."""
    base = get_provider_profile(base_name)
    return replace(
        base,
        name=name or f"{base.name}_cal_{token_density_multiplier:.3f}",
        token_density_multiplier=token_density_multiplier,
    )


def get_provider_profile(name: str, **overrides: Any) -> ProviderProfile:
    """Fetch a named provider profile (canonical or calibrated) with optional overrides."""
    if name in PROVIDER_PROFILES:
        profile = PROVIDER_PROFILES[name]
    elif name in CALIBRATED_PROVIDER_PROFILES:
        profile = CALIBRATED_PROVIDER_PROFILES[name]
    else:
        valid = sorted({*PROVIDER_PROFILES, *CALIBRATED_PROVIDER_PROFILES})
        raise KeyError(f"Unknown provider profile {name!r}; expected one of {valid}")
    if not overrides:
        return profile
    return replace(profile, **overrides)


@dataclass(frozen=True)
class WireInvocation:
    """Exact wire-level LLM invocation record in canonical order [tools][system][messages...]."""

    serialized_tools_json: str
    system_prompt: str
    serialized_messages_list: list[str]
    output_text: str
    call_timestamp_ms: float = 0.0
    parallel_wave_id: str | None = None
    agent_id: str = "root"
    tool_wait_ms: float = 0.0
    cache_breakpoints: list[int | str] | None = None
    pinned_prefix_tokens: int = 0


@dataclass(frozen=True)
class CallPhysicsMetrics:
    """Exact per-invocation cache, cost, and latency accounting."""

    call_index: int
    agent_id: str
    parallel_wave_id: str | None
    call_timestamp_ms: float
    total_input_tokens: int
    cache_hit_tokens: int
    cache_write_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    cache_hit_rate: float
    cost_usd: float
    ttft_ms: float
    decode_ms: float
    llm_latency_ms: float
    tool_wait_ms: float
    total_call_latency_ms: float
    evicted_blocks_this_call: int
    ttl_expired_blocks_this_call: int
    active_breakpoints: tuple[int, ...]
    breakpoint_overflow: int
    prompt_byte_len: int
    used_fallback_tokenizer: bool


@dataclass(frozen=True)
class TracePhysicsSummary:
    """Run-level aggregate metrics across a multi-turn, multi-agent invocation tree."""

    provider_name: str
    call_count: int
    total_input_tokens: int
    cache_hit_tokens: int
    cache_write_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    cache_hit_rate: float
    total_cost_usd: float
    summed_latency_ms: float
    critical_path_ms: float
    summed_llm_latency_ms: float
    critical_path_llm_ms: float
    evicted_blocks_total: int
    ttl_expired_blocks_total: int
    per_turn_cache_hit_rates: tuple[float, ...]
    calls: tuple[CallPhysicsMetrics, ...]
    used_fallback_tokenizer: bool


class _TokenCodec:
    """Wrapper around tiktoken encodings with deterministic offline fallback."""

    def __init__(self, encoding_name: str) -> None:
        self.encoding_name = encoding_name
        self.is_fallback = False
        self._enc = None
        if tiktoken is not None:
            try:
                self._enc = tiktoken.get_encoding(encoding_name)
            except Exception:
                self.is_fallback = True
        else:
            self.is_fallback = True

    def encode(self, text: str) -> tuple[int, ...]:
        if self._enc is not None:
            return tuple(self._enc.encode(text, disallowed_special=()))
        ids: list[int] = []
        for match in _FALLBACK_TOKEN_RE.finditer(text):
            piece = match.group(0).encode("utf-8")
            digest = hashlib.blake2b(piece, digest_size=4).digest()
            ids.append(int.from_bytes(digest, "big"))
        return tuple(ids)


@lru_cache(maxsize=8)
def _get_codec(encoding_name: str) -> _TokenCodec:
    return _TokenCodec(encoding_name)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Count exact tokens using tiktoken (cl100k_base or o200k_base)."""
    return len(_get_codec(encoding_name).encode(text))


def _coerce_str(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def serialize_canonical_wire(inv: WireInvocation) -> tuple[str, dict[str, int]]:
    """Serialize [tools_json][system_prompt][messages...] preserving exact byte-0 ordering.

    Each segment terminates with a canonical closing delimiter so appending later messages
    never triggers cross-boundary BPE merges with trailing whitespace in prior segments.
    Returns the full wire string and segment end character offsets.
    """
    tools_str = _coerce_str(inv.serialized_tools_json)
    sys_str = _coerce_str(inv.system_prompt)
    parts: list[str] = []
    offsets: dict[str, int] = {}
    cursor = 0

    if tools_str:
        tools_chunk = f"{tools_str}{_SECTION_TOOLS_END}"
        parts.append(tools_chunk)
        cursor += len(tools_chunk)
    offsets["tools"] = cursor

    sys_prefix = _SECTION_SYS if tools_str else ""
    sys_chunk = f"{sys_prefix}{sys_str}{_SECTION_SYS_END}"
    parts.append(sys_chunk)
    cursor += len(sys_chunk)
    offsets["system"] = cursor

    for idx, msg in enumerate(inv.serialized_messages_list):
        msg_chunk = _SECTION_MSG_FMT.format(idx=idx) + _coerce_str(msg) + _SECTION_MSG_END
        parts.append(msg_chunk)
        cursor += len(msg_chunk)
        offsets[f"msg:{idx}"] = cursor

    offsets["end"] = cursor
    offsets["messages"] = cursor
    return "".join(parts), offsets


def _prefix_token_len(codec: _TokenCodec, full_wire: str, char_offset: int) -> int:
    if char_offset <= 0:
        return 0
    return len(codec.encode(full_wire[:char_offset]))


def _hash_block(parent_hash: bytes, block_tokens: tuple[int, ...]) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(parent_hash)
    for tok in block_tokens:
        h.update(int(tok).to_bytes(4, "big", signed=False))
    return h.hexdigest()


@dataclass
class _RadixBlockEntry:
    block_hash: str
    token_count: int
    last_access_ms: float
    owner_agent_id: str
    pinned: bool = False


@dataclass
class _BreakpointCacheEntry:
    prefix_tokens: tuple[int, ...]
    last_access_ms: float
    owner_agent_id: str


def _resolve_breakpoints(
    inv: WireInvocation,
    profile: ProviderProfile,
    codec: _TokenCodec,
    full_wire: str,
    char_offsets: dict[str, int],
    total_tokens: int,
    strict_breakpoints: bool,
) -> tuple[tuple[int, ...], int]:
    """Resolve explicit or default cache breakpoint token offsets."""
    if not profile.requires_explicit_breakpoints:
        return (), 0

    max_bp = profile.max_cache_breakpoints
    if inv.cache_breakpoints is None:
        candidates: list[int] = []
        tools_end = _prefix_token_len(codec, full_wire, char_offsets["tools"])
        sys_end = _prefix_token_len(codec, full_wire, char_offsets["system"])
        if tools_end >= profile.min_cache_tokens:
            candidates.append(tools_end)
        if sys_end >= profile.min_cache_tokens and sys_end not in candidates:
            candidates.append(sys_end)
        if total_tokens >= profile.min_cache_tokens and total_tokens not in candidates:
            candidates.append(total_tokens)
        if max_bp is not None and len(candidates) > max_bp:
            candidates = candidates[-max_bp:]
        return tuple(sorted(candidates)), 0

    resolved: list[int] = []
    msg_count = len(inv.serialized_messages_list)
    for spec in inv.cache_breakpoints:
        if isinstance(spec, bool):
            raise TypeError(f"Invalid cache breakpoint specifier: {spec!r}")
        if isinstance(spec, int):
            tok_pos = max(0, min(total_tokens, spec))
        elif isinstance(spec, str):
            if spec in ("tools", "system", "messages", "end"):
                tok_pos = _prefix_token_len(codec, full_wire, char_offsets[spec])
            elif spec.startswith("msg:"):
                raw_idx = int(spec[4:])
                idx = msg_count + raw_idx if raw_idx < 0 else raw_idx
                key = f"msg:{idx}"
                if key not in char_offsets:
                    raise ValueError(f"Message breakpoint index out of range: {spec!r}")
                tok_pos = _prefix_token_len(codec, full_wire, char_offsets[key])
            elif spec.startswith("tok:"):
                tok_pos = max(0, min(total_tokens, int(spec[4:])))
            else:
                raise ValueError(f"Unknown cache breakpoint specifier: {spec!r}")
        else:
            raise TypeError(f"Unsupported cache breakpoint type: {type(spec).__name__}")
        resolved.append(tok_pos)

    overflow = 0
    if max_bp is not None and len(resolved) > max_bp:
        overflow = len(resolved) - max_bp
        if strict_breakpoints:
            raise ValueError(
                f"Provider {profile.name!r} allows at most {max_bp} cache breakpoints, "
                f"got {len(resolved)}"
            )
        resolved = resolved[:max_bp]

    dedup_sorted = tuple(sorted(set(resolved)))
    return dedup_sorted, overflow


class CachePhysicsEngine:
    """Stateful byte/token-exact KV-cache, cost, and latency simulator."""

    def __init__(
        self,
        profile: ProviderProfile | str,
        *,
        strict_breakpoints: bool = True,
    ) -> None:
        self.profile = get_provider_profile(profile) if isinstance(profile, str) else profile
        self.strict_breakpoints = strict_breakpoints
        self._codec = _get_codec(self.profile.encoding_name)
        self._radix_blocks: OrderedDict[str, _RadixBlockEntry] = OrderedDict()
        self._breakpoint_cache: dict[tuple[int, ...], _BreakpointCacheEntry] = {}
        self._active_wave_id: str | None = None
        self._pending_bp_writes: dict[tuple[int, ...], _BreakpointCacheEntry] = {}
        self._pending_bp_refreshes: dict[tuple[int, ...], float] = {}
        self._pending_bp_deletes: set[tuple[int, ...]] = set()
        self._pending_radix_writes: dict[str, _RadixBlockEntry] = {}
        self._pending_radix_touches: dict[str, tuple[float, bool]] = {}
        self._pending_radix_deletes: set[str] = set()

    def _clear_pending_wave(self) -> None:
        self._active_wave_id = None
        self._pending_bp_writes.clear()
        self._pending_bp_refreshes.clear()
        self._pending_bp_deletes.clear()
        self._pending_radix_writes.clear()
        self._pending_radix_touches.clear()
        self._pending_radix_deletes.clear()

    def reset(self) -> None:
        self._radix_blocks.clear()
        self._breakpoint_cache.clear()
        self._clear_pending_wave()

    def _commit_pending_wave(self) -> int:
        """Atomically commit deferred cache writes/refreshes from the finished parallel wave."""
        # Explicit breakpoint cache commits
        for key in self._pending_bp_deletes:
            if key not in self._pending_bp_refreshes and key not in self._pending_bp_writes:
                self._breakpoint_cache.pop(key, None)
        for key, ts in self._pending_bp_refreshes.items():
            entry = self._breakpoint_cache.get(key)
            if entry is not None:
                entry.last_access_ms = max(entry.last_access_ms, ts)
        for key, pending_entry in self._pending_bp_writes.items():
            existing = self._breakpoint_cache.get(key)
            if existing is not None:
                existing.last_access_ms = max(existing.last_access_ms, pending_entry.last_access_ms)
                existing.owner_agent_id = pending_entry.owner_agent_id
            else:
                self._breakpoint_cache[key] = pending_entry

        # Radix block cache commits
        for bhash in self._pending_radix_deletes:
            if bhash not in self._pending_radix_touches and bhash not in self._pending_radix_writes:
                self._radix_blocks.pop(bhash, None)
        for bhash, (ts, is_pinned) in self._pending_radix_touches.items():
            entry = self._radix_blocks.get(bhash)
            if entry is not None:
                entry.last_access_ms = max(entry.last_access_ms, ts)
                if is_pinned:
                    entry.pinned = True
                self._radix_blocks.move_to_end(bhash)
        for bhash, pending_entry in self._pending_radix_writes.items():
            existing = self._radix_blocks.get(bhash)
            if existing is not None:
                existing.last_access_ms = max(existing.last_access_ms, pending_entry.last_access_ms)
                existing.owner_agent_id = pending_entry.owner_agent_id
                if pending_entry.pinned:
                    existing.pinned = True
                self._radix_blocks.move_to_end(bhash)
            else:
                self._radix_blocks[bhash] = pending_entry

        evicted = self._evict_radix_for_capacity()
        self._clear_pending_wave()
        return evicted

    def _find_expired_breakpoints(self, inv: WireInvocation) -> list[tuple[int, ...]]:
        ttl = self.profile.effective_ttl_ms
        expired_keys: list[tuple[int, ...]] = []
        for key, entry in self._breakpoint_cache.items():
            elapsed = inv.call_timestamp_ms - entry.last_access_ms
            agent_wait = inv.tool_wait_ms if entry.owner_agent_id == inv.agent_id else 0.0
            if max(elapsed, agent_wait) > ttl:
                expired_keys.append(key)
        return expired_keys

    def _find_expired_radix_blocks(self, inv: WireInvocation) -> list[str]:
        ttl = self.profile.effective_ttl_ms
        expired_keys: list[str] = []
        for bhash, entry in self._radix_blocks.items():
            if entry.pinned:
                continue
            elapsed = inv.call_timestamp_ms - entry.last_access_ms
            agent_wait = inv.tool_wait_ms if entry.owner_agent_id == inv.agent_id else 0.0
            if max(elapsed, agent_wait) > ttl:
                expired_keys.append(bhash)
        return expired_keys

    def _evict_radix_for_capacity(self) -> int:
        cap = self.profile.hbm_capacity_blocks
        if cap is None:
            return 0
        evicted = 0
        while len(self._radix_blocks) > cap:
            victim_key: str | None = None
            for bhash, entry in self._radix_blocks.items():
                if not entry.pinned:
                    victim_key = bhash
                    break
            if victim_key is None:
                break
            del self._radix_blocks[victim_key]
            evicted += 1
        return evicted

    def _process_explicit_breakpoints(
        self,
        inv: WireInvocation,
        tokens: tuple[int, ...],
        active_bps: tuple[int, ...],
        *,
        defer_writes: bool = False,
    ) -> tuple[int, int, int, int]:
        """Return (hit_tokens, write_tokens, uncached_tokens, ttl_expired_count)."""
        expired_keys = self._find_expired_breakpoints(inv)
        expired_set = set(expired_keys)
        if not defer_writes:
            for key in expired_keys:
                del self._breakpoint_cache[key]
        elif expired_keys:
            self._pending_bp_deletes.update(expired_keys)

        min_tok = self.profile.min_cache_tokens
        density = self.profile.token_density_multiplier
        total = len(tokens)

        best_hit = 0
        best_prefix: tuple[int, ...] | None = None
        for prefix, entry in self._breakpoint_cache.items():
            if defer_writes and prefix in expired_set:
                continue
            plen = len(prefix)
            if plen * density < min_tok or plen > total or plen <= best_hit:
                continue
            if tokens[:plen] == prefix:
                best_hit = plen
                best_prefix = prefix

        if best_prefix is not None:
            # Refresh TTL on every cached ancestor breakpoint matching this prompt prefix.
            for prefix, entry in self._breakpoint_cache.items():
                if defer_writes and prefix in expired_set:
                    continue
                plen = len(prefix)
                if plen <= best_hit and tokens[:plen] == prefix:
                    if defer_writes:
                        prev_ts = self._pending_bp_refreshes.get(prefix, -math.inf)
                        self._pending_bp_refreshes[prefix] = max(prev_ts, inv.call_timestamp_ms)
                    else:
                        entry.last_access_ms = inv.call_timestamp_ms

        eligible_bps = [bp for bp in active_bps if bp * density >= min_tok]
        max_bp = max(eligible_bps) if eligible_bps else 0
        write_end = max(max_bp, best_hit)
        write_tokens = max(0, write_end - best_hit)
        uncached_tokens = max(0, total - write_end)

        for bp in eligible_bps:
            if bp > best_hit:
                prefix = tokens[:bp]
                new_entry = _BreakpointCacheEntry(
                    prefix_tokens=prefix,
                    last_access_ms=inv.call_timestamp_ms,
                    owner_agent_id=inv.agent_id,
                )
                if defer_writes:
                    prev = self._pending_bp_writes.get(prefix)
                    if prev is None or inv.call_timestamp_ms >= prev.last_access_ms:
                        self._pending_bp_writes[prefix] = new_entry
                else:
                    self._breakpoint_cache[prefix] = new_entry

        return best_hit, write_tokens, uncached_tokens, len(expired_keys)

    def _process_radix_blocks(
        self,
        inv: WireInvocation,
        tokens: tuple[int, ...],
        *,
        defer_writes: bool = False,
    ) -> tuple[int, int, int, int, int]:
        """Return (hit_tokens, write_tokens, uncached_tokens, evicted_blocks, ttl_expired_blocks)."""
        expired_keys = self._find_expired_radix_blocks(inv)
        expired_set = set(expired_keys)
        if not defer_writes:
            for bhash in expired_keys:
                del self._radix_blocks[bhash]
        elif expired_keys:
            self._pending_radix_deletes.update(expired_keys)

        block_size = self.profile.block_size
        min_tok = self.profile.min_cache_tokens
        density = self.profile.token_density_multiplier
        total = len(tokens)

        num_full_blocks = total // block_size
        aligned_tokens = num_full_blocks * block_size

        parent_hash = b"\x00" * 16
        block_hashes: list[str] = []
        matched_blocks = 0
        prefix_still_matching = True

        for i in range(num_full_blocks):
            chunk = tokens[i * block_size : (i + 1) * block_size]
            bhash = _hash_block(parent_hash, chunk)
            block_hashes.append(bhash)
            parent_hash = bytes.fromhex(bhash)
            if prefix_still_matching:
                entry = self._radix_blocks.get(bhash)
                if entry is not None and not (defer_writes and bhash in expired_set):
                    matched_blocks += 1
                else:
                    prefix_still_matching = False

        matched_tokens = matched_blocks * block_size
        if matched_tokens * density < min_tok:
            hit_tokens = 0
            hit_blocks = 0
        else:
            hit_tokens = matched_tokens
            hit_blocks = matched_blocks
            for i in range(hit_blocks):
                bhash = block_hashes[i]
                is_pinned = (i + 1) * block_size <= inv.pinned_prefix_tokens
                if defer_writes:
                    prev_ts, prev_pin = self._pending_radix_touches.get(bhash, (-math.inf, False))
                    self._pending_radix_touches[bhash] = (
                        max(prev_ts, inv.call_timestamp_ms),
                        prev_pin or is_pinned,
                    )
                else:
                    entry = self._radix_blocks[bhash]
                    entry.last_access_ms = inv.call_timestamp_ms
                    if is_pinned:
                        entry.pinned = True
                    self._radix_blocks.move_to_end(bhash)

        evicted = 0
        if aligned_tokens * density < min_tok:
            write_tokens = 0
            uncached_tokens = total
        else:
            write_tokens = aligned_tokens - hit_tokens
            uncached_tokens = total - aligned_tokens
            for i in range(hit_blocks, num_full_blocks):
                bhash = block_hashes[i]
                is_pinned = (i + 1) * block_size <= inv.pinned_prefix_tokens
                if defer_writes:
                    prev = self._pending_radix_writes.get(bhash)
                    if prev is not None:
                        prev.last_access_ms = max(prev.last_access_ms, inv.call_timestamp_ms)
                        prev.owner_agent_id = inv.agent_id
                        prev.pinned = prev.pinned or is_pinned
                    else:
                        self._pending_radix_writes[bhash] = _RadixBlockEntry(
                            block_hash=bhash,
                            token_count=block_size,
                            last_access_ms=inv.call_timestamp_ms,
                            owner_agent_id=inv.agent_id,
                            pinned=is_pinned,
                        )
                else:
                    existing = self._radix_blocks.get(bhash)
                    if existing is not None:
                        existing.last_access_ms = inv.call_timestamp_ms
                        existing.owner_agent_id = inv.agent_id
                        if is_pinned:
                            existing.pinned = True
                        self._radix_blocks.move_to_end(bhash)
                    else:
                        self._radix_blocks[bhash] = _RadixBlockEntry(
                            block_hash=bhash,
                            token_count=block_size,
                            last_access_ms=inv.call_timestamp_ms,
                            owner_agent_id=inv.agent_id,
                            pinned=is_pinned,
                        )
            if not defer_writes:
                evicted = self._evict_radix_for_capacity()

        return hit_tokens, write_tokens, uncached_tokens, evicted, len(expired_keys)

    def record_call(
        self,
        inv: WireInvocation,
        call_index: int = 0,
        *,
        defer_writes: bool = False,
    ) -> CallPhysicsMetrics:
        full_wire, char_offsets = serialize_canonical_wire(inv)
        prompt_tokens = self._codec.encode(full_wire)
        output_raw = len(self._codec.encode(_coerce_str(inv.output_text)))
        total_raw = len(prompt_tokens)

        active_bps, bp_overflow = _resolve_breakpoints(
            inv=inv,
            profile=self.profile,
            codec=self._codec,
            full_wire=full_wire,
            char_offsets=char_offsets,
            total_tokens=total_raw,
            strict_breakpoints=self.strict_breakpoints,
        )

        if self.profile.requires_explicit_breakpoints:
            hit_raw, write_raw, uncached_raw, ttl_expired = (
                self._process_explicit_breakpoints(
                    inv, prompt_tokens, active_bps, defer_writes=defer_writes
                )
            )
            evicted_blocks = 0
        else:
            hit_raw, write_raw, uncached_raw, evicted_blocks, ttl_expired = (
                self._process_radix_blocks(inv, prompt_tokens, defer_writes=defer_writes)
            )

        density = self.profile.token_density_multiplier
        if density == 1.0:
            total_input = total_raw
            hit_tokens = hit_raw
            write_tokens = write_raw
            uncached_tokens = uncached_raw
            output_tokens = output_raw
        else:
            total_input = int(round(total_raw * density))
            hit_tokens = min(total_input, int(round(hit_raw * density)))
            write_tokens = min(total_input - hit_tokens, int(round(write_raw * density)))
            uncached_tokens = max(0, total_input - hit_tokens - write_tokens)
            output_tokens = int(round(output_raw * density))

        hit_rate = (hit_tokens / total_input) if total_input > 0 else 0.0
        cost_usd = (
            uncached_tokens * self.profile.input_price_per_m
            + write_tokens * self.profile.cache_write_price_per_m
            + hit_tokens * self.profile.cache_hit_price_per_m
            + output_tokens * self.profile.output_price_per_m
        ) / 1_000_000.0

        prefill_tokens = uncached_tokens + write_tokens
        if hit_tokens > 0:
            ttft_ms = (
                self.profile.cached_ttft_base_ms
                + (hit_tokens / 1000.0) * self.profile.cached_ttft_ms_per_1k
                + (prefill_tokens / 1000.0) * self.profile.uncached_ttft_ms_per_1k
            )
        else:
            ttft_ms = (
                self.profile.uncached_ttft_base_ms
                + (prefill_tokens / 1000.0) * self.profile.uncached_ttft_ms_per_1k
            )

        decode_ms = output_tokens * self.profile.decode_ms_per_tok
        llm_latency_ms = ttft_ms + decode_ms
        total_call_latency_ms = llm_latency_ms + inv.tool_wait_ms

        return CallPhysicsMetrics(
            call_index=call_index,
            agent_id=inv.agent_id,
            parallel_wave_id=inv.parallel_wave_id,
            call_timestamp_ms=inv.call_timestamp_ms,
            total_input_tokens=total_input,
            cache_hit_tokens=hit_tokens,
            cache_write_tokens=write_tokens,
            uncached_input_tokens=uncached_tokens,
            output_tokens=output_tokens,
            cache_hit_rate=hit_rate,
            cost_usd=cost_usd,
            ttft_ms=ttft_ms,
            decode_ms=decode_ms,
            llm_latency_ms=llm_latency_ms,
            tool_wait_ms=inv.tool_wait_ms,
            total_call_latency_ms=total_call_latency_ms,
            evicted_blocks_this_call=evicted_blocks,
            ttl_expired_blocks_this_call=ttl_expired,
            active_breakpoints=active_bps,
            breakpoint_overflow=bp_overflow,
            prompt_byte_len=len(full_wire.encode("utf-8")),
            used_fallback_tokenizer=self._codec.is_fallback,
        )

    def simulate_trace(self, invocations: Sequence[WireInvocation]) -> TracePhysicsSummary:
        self.reset()
        metrics: list[CallPhysicsMetrics] = []
        evicted_from_flushes = 0
        for idx, inv in enumerate(invocations):
            wid = inv.parallel_wave_id
            if wid is None:
                if self._active_wave_id is not None:
                    evicted_from_flushes += self._commit_pending_wave()
                metrics.append(self.record_call(inv, call_index=idx, defer_writes=False))
            else:
                if self._active_wave_id is not None and self._active_wave_id != wid:
                    evicted_from_flushes += self._commit_pending_wave()
                self._active_wave_id = wid
                metrics.append(self.record_call(inv, call_index=idx, defer_writes=True))
        if self._active_wave_id is not None:
            evicted_from_flushes += self._commit_pending_wave()

        total_input = sum(m.total_input_tokens for m in metrics)
        total_hit = sum(m.cache_hit_tokens for m in metrics)
        total_write = sum(m.cache_write_tokens for m in metrics)
        total_uncached = sum(m.uncached_input_tokens for m in metrics)
        total_output = sum(m.output_tokens for m in metrics)
        total_cost = sum(m.cost_usd for m in metrics)
        summed_latency = sum(m.total_call_latency_ms for m in metrics)
        summed_llm_latency = sum(m.llm_latency_ms for m in metrics)
        evicted_total = sum(m.evicted_blocks_this_call for m in metrics) + evicted_from_flushes
        ttl_expired_total = sum(m.ttl_expired_blocks_this_call for m in metrics)

        wave_max_total: dict[str, float] = {}
        wave_max_llm: dict[str, float] = {}
        seq_total = 0.0
        seq_llm = 0.0
        for m in metrics:
            if m.parallel_wave_id is None:
                seq_total += m.total_call_latency_ms
                seq_llm += m.llm_latency_ms
            else:
                wid = m.parallel_wave_id
                wave_max_total[wid] = max(wave_max_total.get(wid, 0.0), m.total_call_latency_ms)
                wave_max_llm[wid] = max(wave_max_llm.get(wid, 0.0), m.llm_latency_ms)

        crit_total = seq_total + sum(wave_max_total.values())
        crit_llm = seq_llm + sum(wave_max_llm.values())
        overall_hit_rate = (total_hit / total_input) if total_input > 0 else 0.0

        return TracePhysicsSummary(
            provider_name=self.profile.name,
            call_count=len(metrics),
            total_input_tokens=total_input,
            cache_hit_tokens=total_hit,
            cache_write_tokens=total_write,
            uncached_input_tokens=total_uncached,
            output_tokens=total_output,
            cache_hit_rate=overall_hit_rate,
            total_cost_usd=total_cost,
            summed_latency_ms=summed_latency,
            critical_path_ms=crit_total,
            summed_llm_latency_ms=summed_llm_latency,
            critical_path_llm_ms=crit_llm,
            evicted_blocks_total=evicted_total,
            ttl_expired_blocks_total=ttl_expired_total,
            per_turn_cache_hit_rates=tuple(m.cache_hit_rate for m in metrics),
            calls=tuple(metrics),
            used_fallback_tokenizer=self._codec.is_fallback,
        )


def simulate_wire_trace(
    invocations: Sequence[WireInvocation],
    provider: ProviderProfile | str = "anthropic_sonnet",
    *,
    strict_breakpoints: bool = True,
) -> TracePhysicsSummary:
    """Convenience entry point to simulate an entire wire invocation trace."""
    return CachePhysicsEngine(provider, strict_breakpoints=strict_breakpoints).simulate_trace(
        invocations
    )


def epoch_fold_savings(
    tier2_tokens: int,
    expected_remaining_turns: int,
    fold_checkpoint_tokens: int = 55,
    cache_hit_weight: float = 0.1,
    write_weight: float = 1.25,
) -> float:
    """Net cache-normalized token cost saved by folding Tier-2 into a Tier-1 checkpoint.

    Keep cost: H * c_hit * W
    Fold cost: c_write * S + max(H - 1, 0) * c_hit * S
    """
    if expected_remaining_turns <= 0 or tier2_tokens <= 0:
        return 0.0
    keep_cost = expected_remaining_turns * cache_hit_weight * tier2_tokens
    fold_cost = (
        write_weight * fold_checkpoint_tokens
        + max(expected_remaining_turns - 1, 0) * cache_hit_weight * fold_checkpoint_tokens
    )
    return keep_cost - fold_cost


def epoch_fold_breakeven_tokens(
    expected_remaining_turns: int,
    fold_checkpoint_tokens: int = 55,
    cache_hit_weight: float = 0.1,
    write_weight: float = 1.25,
) -> float:
    """Closed-form Tier-2 token threshold above which epoch folding is strictly cheaper."""
    if expected_remaining_turns <= 0 or cache_hit_weight <= 0.0:
        return math.inf
    return fold_checkpoint_tokens * (
        1.0 + (write_weight - cache_hit_weight) / (expected_remaining_turns * cache_hit_weight)
    )


def should_fold_epoch(
    tier2_tokens: int,
    expected_remaining_turns: int,
    fold_checkpoint_tokens: int = 55,
    cache_hit_weight: float = 0.1,
    write_weight: float = 1.25,
) -> bool:
    """Analytical optimal-stopping rule for append-only Tier-1 epoch folding."""
    return (
        epoch_fold_savings(
            tier2_tokens=tier2_tokens,
            expected_remaining_turns=expected_remaining_turns,
            fold_checkpoint_tokens=fold_checkpoint_tokens,
            cache_hit_weight=cache_hit_weight,
            write_weight=write_weight,
        )
        > 0.0
    )


def optimal_eag_horizon(
    surprise_prob: float,
    turn_overhead: float,
    abort_cost: float = 1.0,
    max_k: int = 16,
) -> int:
    """Compute the optimal EAG micro-DAG depth k* minimizing cost per useful step.

    Expected useful steps in a guarded chain of depth k under surprise probability p_s:
        E[U(k)] = (1 - (1 - p_s)^k) / p_s   (lim_{p_s -> 0} = k)
    Expected wasted work under replan/abort penalty c_w:
        E[waste(k)] = c_w * (k - E[U(k)])
    Objective:
        J(k) = (turn_overhead + E[waste(k)]) / E[U(k)]
    """
    if max_k < 1:
        raise ValueError("max_k must be >= 1")
    if not (0.0 <= surprise_prob <= 1.0):
        raise ValueError("surprise_prob must be in [0.0, 1.0]")
    if turn_overhead < 0.0:
        raise ValueError("turn_overhead must be >= 0.0")
    if abort_cost < 0.0:
        raise ValueError("abort_cost must be >= 0.0")

    best_k = 1
    best_obj = math.inf
    for k in range(1, max_k + 1):
        if surprise_prob == 0.0:
            expected_useful = float(k)
        elif surprise_prob == 1.0:
            expected_useful = 1.0
        else:
            expected_useful = (1.0 - (1.0 - surprise_prob) ** k) / surprise_prob
        expected_wasted = max(0.0, k - expected_useful)
        obj = (turn_overhead + abort_cost * expected_wasted) / expected_useful
        if obj < best_obj - 1e-12:
            best_obj = obj
            best_k = k
    return best_k


# Two-sided 95% Student-t critical values t_{0.975, df} for df = 1..30 (normal z=1.95996 above 30).
_T_CRIT_95: dict[int, float] = {
    1: 12.706204736432095,
    2: 4.302652729911275,
    3: 3.182446305284263,
    4: 2.7764451051977987,
    5: 2.5705818366147395,
    6: 2.4469118487916806,
    7: 2.3646242510102993,
    8: 2.3060041350333704,
    9: 2.2621571627409915,
    10: 2.2281388519649385,
    11: 2.200985160082949,
    12: 2.1788128296634177,
    13: 2.1603686564610127,
    14: 2.1447866879169273,
    15: 2.131449545559323,
    16: 2.1199052992210112,
    17: 2.1098155778331806,
    18: 2.10092204024096,
    19: 2.093024054408263,
    20: 2.0859634472658364,
    21: 2.079613844727662,
    22: 2.0738730679040147,
    23: 2.0686576104190406,
    24: 2.0638985616280205,
    25: 2.059538552753294,
    26: 2.055529438642871,
    27: 2.0518305164802833,
    28: 2.048407141795244,
    29: 2.045229642132703,
    30: 2.0422724563012373,
}
_Z_CRIT_95 = 1.959963984540054


@dataclass(frozen=True)
class MetricStats:
    """Summary statistics across repeated benchmark trials (sample std, Student-t 95% CI)."""

    mean: float
    std: float
    min: float
    max: float
    median: float
    ci95_half_width: float
    n: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "mean": self.mean,
            "std": self.std,
            "min": self.min,
            "max": self.max,
            "median": self.median,
            "ci95_half_width": self.ci95_half_width,
        }


def _compute_metric_stats(values: Sequence[float]) -> MetricStats:
    n = len(values)
    if n == 0:
        return MetricStats(
            mean=0.0,
            std=0.0,
            min=0.0,
            max=0.0,
            median=0.0,
            ci95_half_width=0.0,
            n=0,
        )
    mean_val = float(statistics.fmean(values))
    med_val = float(statistics.median(values))
    min_val = float(min(values))
    max_val = float(max(values))
    if n == 1:
        std_val = 0.0
        ci95 = 0.0
    else:
        std_val = float(statistics.stdev(values))
        t_crit = _T_CRIT_95.get(n - 1, _Z_CRIT_95)
        ci95 = t_crit * std_val / math.sqrt(n)
    return MetricStats(
        mean=mean_val,
        std=std_val,
        min=min_val,
        max=max_val,
        median=med_val,
        ci95_half_width=ci95,
        n=n,
    )


def summarize_repeated_trials(
    trials: Sequence[Mapping[str, Any]],
    keys: Sequence[str] | None = None,
) -> dict[str, MetricStats]:
    """Aggregate repeated-trial result dicts into ``MetricStats`` per numeric/bool key.

    Skips ``None``, non-numeric values, and non-finite floats. Booleans are coerced
    to ``0.0``/``1.0`` so pass rates (e.g. ``strict_task_success``) can be summarized
    alongside cost, latency, token, and cache-hit metrics.
    """
    if not trials:
        return {}

    if keys is None:
        discovered: list[str] = []
        seen: set[str] = set()
        for trial in trials:
            for k, v in trial.items():
                if k in seen:
                    continue
                if isinstance(v, (int, float)) and math.isfinite(float(v)):
                    seen.add(k)
                    discovered.append(k)
        target_keys: Sequence[str] = discovered
    else:
        target_keys = keys

    summary: dict[str, MetricStats] = {}
    for key in target_keys:
        vals: list[float] = []
        for trial in trials:
            if key not in trial:
                continue
            raw = trial[key]
            if isinstance(raw, (int, float)):
                fval = float(raw)
                if math.isfinite(fval):
                    vals.append(fval)
        summary[key] = _compute_metric_stats(vals)
    return summary


def idealized_fold_breakeven_calls(
    compression_ratio: float,
    write_to_read_ratio: float,
) -> float:
    """Idealized zero-shift break-even remaining calls for epoch folding.

    H*_ideal = alpha * (rho - 1) / (1 - alpha)
    where alpha = S / W (compression ratio) and rho = c_w / c_r (write-to-read ratio).
    """
    if compression_ratio < 0.0:
        raise ValueError(f"compression_ratio must be >= 0.0, got {compression_ratio}")
    if compression_ratio >= 1.0:
        return math.inf
    if write_to_read_ratio <= 1.0 or compression_ratio == 0.0:
        return 0.0
    return (compression_ratio * (write_to_read_ratio - 1.0)) / (1.0 - compression_ratio)


def wire_fold_net_savings_usd(
    dropped_tokens: float,
    remaining_calls: int,
    checkpoint_tokens: float = 55.0,
    shifted_tail_tokens: float = 0.0,
    prior_epoch_tokens: float = 0.0,
    cache_read_price_per_m: float = 0.05,
    cache_write_price_per_m: float = 1.25,
) -> float:
    """Net USD saved by folding on a real prefix-cache wire with tail/epoch re-write penalties.

    Delta C(H) = c_r * [H * (W_drop - S) - (rho - 1) * (S + R_shift + E_prior)]
    with c_r = cache_read_price_per_m / 1e6, c_w = cache_write_price_per_m / 1e6,
    and rho = c_w / c_r. Positive values indicate folding is strictly cheaper than keeping.
    """
    if remaining_calls < 0:
        raise ValueError(f"remaining_calls must be >= 0, got {remaining_calls}")
    rewritten_tokens = checkpoint_tokens + shifted_tail_tokens + prior_epoch_tokens
    saved_read_tokens = remaining_calls * (dropped_tokens - checkpoint_tokens)
    write_premium_per_m = cache_write_price_per_m - cache_read_price_per_m
    return (
        saved_read_tokens * cache_read_price_per_m
        - write_premium_per_m * rewritten_tokens
    ) / 1_000_000.0


def wire_fold_breakeven_calls(
    dropped_tokens: float,
    checkpoint_tokens: float = 55.0,
    shifted_tail_tokens: float = 0.0,
    prior_epoch_tokens: float = 0.0,
    cache_read_price_per_m: float = 0.05,
    cache_write_price_per_m: float = 1.25,
) -> float:
    """Minimum remaining calls H*_wire for a wire-level fold to break even.

    H*_wire = (rho - 1) * (S + R_shift + E_prior) / (W_drop - S)
    """
    net_drop = dropped_tokens - checkpoint_tokens
    if net_drop <= 0.0:
        return math.inf
    if cache_read_price_per_m <= 0.0:
        return math.inf if cache_write_price_per_m > 0.0 else 0.0
    rho = cache_write_price_per_m / cache_read_price_per_m
    if rho <= 1.0:
        return 0.0
    rewritten = checkpoint_tokens + shifted_tail_tokens + prior_epoch_tokens
    return ((rho - 1.0) * rewritten) / net_drop


def wire_fold_breakeven_dropped_tokens(
    remaining_calls: int,
    checkpoint_tokens: float = 55.0,
    shifted_tail_tokens: float = 0.0,
    prior_epoch_tokens: float = 0.0,
    cache_read_price_per_m: float = 0.05,
    cache_write_price_per_m: float = 1.25,
) -> float:
    """Minimum droppable Tier-2 tokens W*_drop for a wire-level fold to break even.

    W*_drop = S + ((rho - 1) / H) * (S + R_shift + E_prior)
    """
    if remaining_calls <= 0:
        return math.inf
    if cache_read_price_per_m <= 0.0:
        return math.inf if cache_write_price_per_m > 0.0 else float(checkpoint_tokens)
    rho = cache_write_price_per_m / cache_read_price_per_m
    if rho <= 1.0:
        return float(checkpoint_tokens)
    rewritten = checkpoint_tokens + shifted_tail_tokens + prior_epoch_tokens
    return checkpoint_tokens + ((rho - 1.0) / remaining_calls) * rewritten


def speculative_critical_path_utility(
    *,
    hit_prob: float,
    upstream_rem_s: float,
    target_dur_s: float,
    other_parallel_rem_s: float,
    recover_overhead_s: float,
    extra_cost_usd: float,
    cost_per_sec_tradeoff_usd: float = 0.002,
) -> dict[str, float | bool]:
    """Decision rule for launching a speculative downstream task on a parallel wave.

    Only pays off when the upstream -> target chain actually sits on the wave's
    critical path (`critical_path_saved_s > 0`) AND expected latency value exceeds
    recovery overhead and extra API/compute cost.
    """
    if not (0.0 <= hit_prob <= 1.0):
        raise ValueError(f"hit_prob must be in [0.0, 1.0], got {hit_prob}")
    if upstream_rem_s < 0.0 or target_dur_s < 0.0 or other_parallel_rem_s < 0.0:
        raise ValueError("duration arguments must be >= 0.0")
    if recover_overhead_s < 0.0 or extra_cost_usd < 0.0 or cost_per_sec_tradeoff_usd < 0.0:
        raise ValueError("overhead and cost arguments must be >= 0.0")

    baseline_wave_rem_s = max(other_parallel_rem_s, upstream_rem_s + target_dur_s)
    spec_hit_wave_rem_s = max(other_parallel_rem_s, upstream_rem_s, target_dur_s)
    critical_path_saved_s = max(0.0, baseline_wave_rem_s - spec_hit_wave_rem_s)
    expected_time_saved_s = (
        hit_prob * critical_path_saved_s - (1.0 - hit_prob) * recover_overhead_s
    )
    net_utility = expected_time_saved_s * cost_per_sec_tradeoff_usd - extra_cost_usd
    return {
        "baseline_wave_rem_s": baseline_wave_rem_s,
        "spec_hit_wave_rem_s": spec_hit_wave_rem_s,
        "critical_path_saved_s": critical_path_saved_s,
        "expected_time_saved_s": expected_time_saved_s,
        "net_utility": net_utility,
        "should_speculate": bool(critical_path_saved_s > 0.0 and net_utility > 0.0),
    }


def staged_escalation_expected_cost(
    *,
    luna_cost_usd: float,
    terra_cost_usd: float,
    luna_pass_rate: float,
    false_pass_rate: float = 0.0,
    unnecessary_escalation_rate: float = 0.0,
) -> dict[str, float]:
    """Expected cost and reliability of Luna-first staged escalation to Terra.

    `false_pass_rate`: probability a failing Luna run slips past the verifier un-escalated.
    `unnecessary_escalation_rate`: probability a passing Luna run still escalates to Terra.
    """
    if luna_cost_usd < 0.0 or terra_cost_usd < 0.0:
        raise ValueError("costs must be >= 0.0")
    for name, val in (
        ("luna_pass_rate", luna_pass_rate),
        ("false_pass_rate", false_pass_rate),
        ("unnecessary_escalation_rate", unnecessary_escalation_rate),
    ):
        if not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")

    p_fail = 1.0 - luna_pass_rate
    p_true_esc = p_fail * (1.0 - false_pass_rate)
    p_false_pass = p_fail * false_pass_rate
    p_unnec_esc = luna_pass_rate * unnecessary_escalation_rate
    escalation_prob = min(1.0, p_true_esc + p_unnec_esc)
    expected_cost_usd = luna_cost_usd + escalation_prob * terra_cost_usd
    savings_vs_terra_usd = terra_cost_usd - expected_cost_usd
    savings_vs_terra_pct = (
        (savings_vs_terra_usd / terra_cost_usd) * 100.0 if terra_cost_usd > 0.0 else 0.0
    )
    effective_pass_rate = luna_pass_rate + p_true_esc
    cost_per_expected_success_usd = (
        expected_cost_usd / effective_pass_rate if effective_pass_rate > 0.0 else math.inf
    )
    return {
        "luna_only_cost_usd": luna_cost_usd,
        "always_terra_cost_usd": terra_cost_usd,
        "escalation_prob": escalation_prob,
        "true_escalation_prob": p_true_esc,
        "unnecessary_escalation_prob": p_unnec_esc,
        "false_pass_prob": p_false_pass,
        "effective_pass_rate": effective_pass_rate,
        "expected_cost_usd": expected_cost_usd,
        "savings_vs_terra_usd": savings_vs_terra_usd,
        "savings_vs_terra_pct": savings_vs_terra_pct,
        "cost_per_expected_success_usd": cost_per_expected_success_usd,
    }
