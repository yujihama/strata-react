# STRATA-ReAct v0.3 課題監査・根本原因分析・設計仕様書

本文書は、Phase 2（`live_summary.json`: 32 ラン / `$1.427976`）および Phase B（`live_v02_summary.json`: 35 ラン / `$0.465563`）の計 **67 実運用ラン（総実費 `$1.893539`）** から抽出された **7 つの根本原因（Root Causes）** を定量監査し、候補解のトレードオフ検討を経て STRATA-ReAct v0.3 アーキテクチャ仕様を確定した設計文書である。

> 先行レポート（[`docs/01`–`05`](05_strata_v02_and_gpt6_report.md)）および [`live_summary.json`](../benchmarks/results/live_summary.json)・[`live_v02_summary.json`](../benchmarks/results/live_v02_summary.json) は無改変で保持する。

---

## 1. 7 つの根本原因マトリクス

| # | 分類 | 該当箇所 | 観測事象（実ラン証拠） | 影響度 | v0.3 担当モジュール |
|---:|---|---|---|---:|---|
| RC-1 | Data Plane パース盲点 | `handles.py:277,289` (`_parse_json_or_jsonl`) | `W2` `openai/gpt-4.1-mini` (`strata_v02`): 206,030 B オフロード後 2 ターンで `"0 HTTP 5xx ERROR entries"` と早期誤答（`ok=False`） | 高（正答破綻） | `handles.py`, `eag.py` |
| RC-2 | スキーマ圧縮時の制約欠落 | `abi.py:397` (`_format_compact_signature`) | `W4` `qwen/qwen3.6-flash` & `openai/gpt-4.1-mini` (`strata_v02`): enum/default 欠落により `"$0 (no paid invoices on file)"` と誤報告（`sem=False`） | 高（正答破綻） | `abi.py` |
| RC-3 | Epoch Fold 時の元課題切詰 | `agent.py:496` (`_build_fold_verified_facts`, 134–140 chars) & `epochs.py` | `W1` `gpt-6.1-terra` (`strata_v02`, `fold=1`): 最終回答で `apply_tiered_discount` / `17000` を欠落（`fails=['missing:apply_tiered_discount','missing:17000']`） | 中〜高（指示忘却） | `epochs.py`, `agent.py` |
| RC-4 | Singleton EAG ピンポン | `agent.py` (EAG ループ制御) | `W1` `openai/gpt-4.1-mini` (`strata_v02`): Turn 0 の 3 並列以降、**15 連続ターン 1 ノード `execute_eag`**（17 calls / 18 `execute_eag`, `$0.00787` vs DA `$0.0048`） | 中（コスト/遅延劣化） | `agent.py` |
| RC-5 | 2-Wave 親往復 & サブエージェント冗長出力 | `swarm_runtime.py` (`parse_subagent_tasks`, `run_wave`, `DEFAULT_ROLE_CAPSULES`) | `W5` `gpt-6.1-terra` `strata_v02`: `out=1,468 tok`（vs `fork` `871 tok`）; `gpt-6-luna`: `out=1,563 tok`（vs `fork` `571 tok`）; `claude-sonnet-5-6` v0.1: `out=4,401 tok`（vs `fork` `3,289 tok`） | 中（出力コスト・親往復） | `swarm_runtime.py`, `epochs.py` |
| RC-6 | 物理シミュレータの波内非因果書込 | `physics.py` (`simulate_trace`) | `W5` `deepagents_isolated`: `gpt-6.1-terra` **`53.2%` srv vs `67.2%` phys（`-14.0 pp`）**, `gpt-6-luna` **`49.0%` srv vs `67.9%` phys（`-18.9 pp`）**。波 `da_sub_t0` 内の 3 兄弟は実サーバーで全件 `0.0%` ヒット | 高（計測忠実度） | `physics.py` |
| RC-7 | 厳密リテラル採点と意味採点の乖離 | ベンチ検証器表記（`17,000` / `$31,000`） | `W1` `sonnet-5-6`・`gpt-6-luna` や `W4` `terra`・`luna`・`sonnet-5-6`・`haiku-5-5` が正答・テスト通過しつつもカンマ表記等で `strict ok=False` | 低〜中（評価透明性） | `benchmarks/`（検証側） |

---

## 2. 各根本原因の詳細分析とトレードオフ審議

### RC-1: 行番号付き JSONL パース盲点（`handles.py:277,289`）

**原因証拠**:
`_parse_json_or_jsonl` は全非空行の先頭文字が `{` または `[` である場合のみ JSONL としてパースしていた（`all(ln[0] in "{[" for ln in lines)`）。ところが `read_text_file` や `deepagents` の `FilesystemBackend.read` は `"1: {...}"` や `"     1\t{...}"` のように行番号プレフィックスを付与する。その結果 `dp.filter_lines -> dp.json_select -> dp.aggregate` の連鎖が空配列/0 件または生文字列フォールバックへ落ち、`W2` `openai/gpt-4.1-mini`（`offload=206,030 B`, `calls=2`）は `"The telemetry.jsonl contains 0 HTTP 5xx ERROR entries."` と誤結論した。

**候補解比較**:
- 案 A（却下）: ツール側（`read` 等）で行番号を除去する → `deepagents` 標準仕様や参照行番号引用と不整合。
- 案 B（採用）: **`handles.py` の `_parse_json_or_jsonl` で `^\s*\d+\s*[:\t|→]\s*(?=[{\[])` を剥がし、非 JSON ヘッダ/フッタ行も有効行比率 $\ge 80\%$ かつ $\ge 2$ 行なら許容**。さらに `_matches_condition` で短英字ステータス文字列（`len <= 32`, 例 `"PAID"` vs `"paid"`）に限り完全一致失敗時の大小文字非区別フォールバックを入れる。
- 補完策（採用）: **`eag.py` でゼロ結果診断 `_zero_result_hints`** を付与。`dp.filter_lines` / `dp.json_select` / `dp.regex_extract` / `dp.aggregate` が `0`/空を返し、直前 `$ref` 入力が `item_count >= 20` または `byte_size >= 1024` の場合、サイレント `0` ではなく `[DIAGNOSTIC: 0/empty result from non-empty upstream ...]` を返す。これにより小型モデルでも早期誤答の前にフィルタキー・行制限・大小文字を見直せる。

### RC-2: 静的ツールディレクトリでの制約欠落（`abi.py:397`）

**原因証拠**:
`compile_static_signature_directory` は `arg_name:short_type?` のみに圧縮しており、JSON Schema の `enum`（例: `all|paid|open`）や既定値（`default="all"`）を完全に削ぎ落としていた。50 ツール環境（`W4`）で `qwen/qwen3.6-flash` と `openai/gpt-4.1-mini` は `billing_list_invoices` の `status_filter` 規約を外して呼び、**`"$0 (no paid invoices on file)"`**（`sem=False`）を出力した。

**候補解比較**:
- 案 A（却下）: フル JSON スキーマを Tier 0 へ戻す → `n=50` で 6,353 tok へ逆戻りし、`ABI` の圧縮利得（70.2% 削減）を喪失。
- 案 B（採用）: **制約保持マイクロシグネチャ `include_constraints=True`**（既定 `False` で既存テスト後方互換）。`enum`（$\le 5$ 短リテラル）や説明文中の列挙選択肢を `str[all|paid|open]` へ、短スカラー既定値を `="all"` へ圧縮埋め込みする。50 ツール圧縮率 `< 35%`（v0.2 の `~30%` 水準を維持しつつ重要制約のみ数トークン/ツールで保持）を達成する。

### RC-3: Epoch Fold による元ユーザープロンプト切詰（`agent.py:496` / `epochs.py`）

**原因証拠**:
`_build_fold_verified_facts` が `original_goal` を **134 文字**（`_normalize_single_line(original_goal, 134)`）で切り詰めていたため、`fold_epoch` 発火後に後半に書かれた要求識別子（例: `apply_tiered_discount` や出力書式・算出値 `17000`）が消失し、`W1` `gpt-6.1-terra`（`fold=1`）で `fails=['missing:apply_tiered_discount','missing:17000']` が生じた。

**候補解比較**:
- 案 A（却下）: `max_chars` を 1,000 文字へ増やす → `EpochCheckpoint` が ~50 tok から肥大し、複数回 Fold 時に毎エポック重複書込が発生する。
- 案 B（採用）: **Pinned Original Task Anchor（`pin_initial_human_message=True`）**。最初のユーザー `HumanMessage` を `Tier 0` 直後かつ `Tier 1` チェックポイント群の前に **無損失・不変** で固定配置する。
  - 数理的優位性: `[Tier 0 + Original User Prompt]` が全エポック・全 Fold を通じて **バイト完全一致（100% KV-cache ヒット）** となり、重複コストゼロかつ要求欠落ゼロを両立する。
  - あわせて `min_tier2_tokens_for_auto_fold: 2400 -> 4500`、`min_turns_between_folds: 3 -> 4` へ引き上げ、中規模タスクでの不要な Fold 発生率も抑制する。

### RC-4: Singleton EAG ピンポン（`agent.py`）

**原因証拠**:
`W1` `openai/gpt-4.1-mini`（`strata_v02`）では Turn 0 の 3 並列 `execute_eag` 以降、**15 ターン連続で 1 ターン 1 ノード `execute_eag`** を発行し、合計 17 呼び出し / 18 `execute_eag`（`$0.00787` vs DA `$0.0048`）へ劣化した。これは **Epistemic Horizon Principle**（[02_theoretical_framework_and_math.md](02_theoretical_framework_and_math.md) §3.1）において、低〜中サプライズ率タスクで小型モデルが $k=1$（純粋 ReAct 相当）へ退化し、EAG ラッパー費用のみ支払っている状態である。

**採用解**:
- `consecutive_singleton_eags` を `meta` で追跡し、**2 回連続で 1 ノード `execute_eag`** が続いた際にツール観測末尾へ簡潔なバッチ化ナッジ `\n[BATCH HINT: ...]` を追記する。Tier 0 やツールスキーマは一切変異させないため **byte-0 キャッシュ影響ゼロ** である。

### RC-5: 2-Wave 親往復 & サブエージェント冗長出力（`swarm_runtime.py`）

**原因証拠**:
`W5`（4 サブエージェント並列）では、`strata_v02` は入力トークンで `deepagents_fork` を **24.4%（`terra`: 53,728 vs 71,024）〜 43.2%（`luna`: 43,618 vs 76,820）** 下回った一方、出力トークンが `terra` で **`1,468` vs `871`（1.69×）**、`luna` で **`1,563` vs `571`（2.74×）**、`claude-sonnet-5-6` v0.1 で **`4,401` vs `3,289`（1.34×）** と膨らんでいた。また `verifier` のような依存サブエージェントを親が別ターンで起動するため、余計な親往復が発生し得た。

**採用解**:
1. `parse_subagent_tasks` / `PrefixCoherentSubagentPool.run_wave` に **`depends_on` によるトポロジカル Sub-Wave 実行** を追加し、`patcher -> verifier` のような依存チェーンを **1 回の親 `delegate_wave` 呼び出し内** で完結させる（サイクル検出付き）。
2. `DEFAULT_ROLE_CAPSULES` を引き締め、前置き散文ゼロ・ツールバッチ実行・`<= 45` 語・定量メトリクス/ハンドルのみ返却を徹底する（Tier 0 はバイト完全同一を維持）。

### RC-6: `physics.py` の波内非因果キャッシュ書込（`simulate_trace`）

**原因証拠**:
実 GPT-6 `W5 deepagents_isolated` の `da_sub_t0` 並列波（`call 1, 2, 3`）では、実サーバーで 3 兄弟すべてが **`0.0%` ヒット** であった:
- `gpt-6.1-terra`: `per_turn_server = [0.0, 0.0, 0.0, 0.0, 0.972, ...]`（全体 **`53.2%` srv vs `67.2%` phys, `-14.0 pp`**）
- `gpt-6-luna`: `per_turn_server = [0.0, 0.0, 0.0, 0.0, 0.970, ...]`（全体 **`49.0%` srv vs `67.9%` phys, `-18.9 pp`**）

原因は `CachePhysicsEngine.simulate_trace` が `parallel_wave_id` をレイテンシの `max` 集計にのみ使用し、KV キャッシュ状態は逐次即時コミットしていたため、同一波の兄弟 2・3 が兄弟 1 の未完了書込を「先読みヒット」していたことにある。

**数理的修正（Wave-Causal Commit Semantics）**:
同一 `parallel_wave_id = W`（$\ne \text{None}$）に属する全呼び出し $c \in \mathcal{W}$ は、波 $W$ 開始直前に確定済みのキャッシュ状態 $\mathcal{C}_{\text{pre}(W)}$ のみに対して読込判定を行い、新規書込・TTL 更新・削除は波 $W$ 終了時（次の `parallel_wave_id` への遷移時またはトレース終了時）に一括コミットする:

$$
N_c^{\text{hit}} = \mathrm{LCP}\bigl(X_c, \mathcal{C}_{\text{pre}(W)}\bigr) \quad (\forall c \in \mathcal{W}), \qquad
\mathcal{C}_{\text{post}(W)} = \mathrm{Commit}\Bigl(\mathcal{C}_{\text{pre}(W)}, \{X_c\}_{c \in \mathcal{W}}\Bigr)
$$

あわせて `ProviderProfile` に既定値 `1.0` の `token_density_multiplier: float = 1.0` を追加し、既存 4 プロファイルをビット完全維持したまま、`live_summary.json` + `live_v02_summary.json` の `claude-sonnet-5-6` 実測 18 ラン（`min=1.2035, max=1.8380, mean=1.5642, median=1.5991`）で較正した `anthropic_sonnet_5_6_calibrated`（`CALIBRATED_PROVIDER_PROFILES`）を提供する。トークン保存則 $N^{\text{hit}} + N^{\text{write}} + N^{\text{uncached}} = N^{\text{total}}$ は倍率適用後も厳密成立する。

### RC-7: 厳密リテラル採点と意味採点の透明化

`17000` vs `17,000`、`31000` vs `$31,000` のような人間可読カンマ表記により、`pytest` 通過・全数値正答のランが `strict ok=False` と分類されていた。スコア改ざんは一切行わず、今後の評価でも **strict リテラル正答率** と **カンマ/通貨記号正規化済み semantic 正答率** の 2 列を必ず併記する。

---

## 3. v0.3 受け入れ基準

1. **物理学エンジン（`physics.py`）**:
   - `wave_1` の 3 コールド並列兄弟が全 4 プロバイダで **`0.0%` クロス兄弟ヒット**、`wave_2` で **`> 90%` ヒット**。
   - `root` 暖機後の `wave_1` 兄弟同士は Tier 0 のみヒットし、互いの新規テールブロックを参照しない。
   - 既存 4 プロファイルは `token_density_multiplier == 1.0` で無改変、`anthropic_sonnet_5_6_calibrated` はトークン保存則を厳密保持。
2. **Data Plane & EAG（`handles.py`, `eag.py`）**:
   - `"1: {...}"`・`"     1\t{...}"` 行番号付き JSONL が `dp.filter_lines -> dp.json_select -> dp.aggregate` を通過。
   - 非空上流からの 0/空結果時に `_zero_result_hints` を付与。
3. **ABI & Context（`abi.py`, `epochs.py`）**:
   - `include_constraints=True` が `enum`/既定値をマイクロシグネチャに保持（3-Tool ABI の `sha256=7c7acbeb8013...` は不変）。
   - `pin_initial_human_message=True` が 3 連続 Fold 後も元ユーザー課題全文を無損失・プレフィックス不変で保持。
4. **統合ランタイム（`swarm_runtime.py`, `agent.py`）**:
   - `delegate_wave` 1 呼び出し内の `depends_on` トポロジカル Sub-Wave 実行。
   - 2 連続 singleton `execute_eag` でのバッチ化ナッジ発火。
   - 全ユニット・統合テストがリグレッションゼロで通過。
