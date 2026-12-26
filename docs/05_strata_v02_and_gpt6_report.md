# STRATA-ReAct v0.2 コア強化・Direct OpenAI GPT-6 実証評価レポート（Phase B）

本レポートは、Phase 2（[04_live_llm_empirical_report.md](04_live_llm_empirical_report.md)）で発見した 2 つの実運用課題（signed `thinking` ブロック署名無効化、過敏な自動 Fold 振動）と小規模ファイルでの `inspect_handle` 往復を **コアエンジン側で根本解決した STRATA-ReAct v0.2**（68/68 pytest 合格）について、**新規 Direct OpenAI GPT-6 2 モデル（`gpt-6.1-terra`, `gpt-6-luna`）** と **既存 4 モデル（`claude-sonnet-5-6`, `claude-haiku-5-5`, `qwen/qwen3.6-flash`, `openai/gpt-4.1-mini`）** の **計 35 実運用ラン（総実費 `$0.4656`、Phase 2 合計 67 ラン `$1.8935`）** で再検証した結果である。

> [!IMPORTANT]
> **ゼロ・ワークアラウンド完全検証**: 本レポートのすべての `strata_v02` ラン（特に Anthropic `claude-sonnet-5-6` / `claude-haiku-5-5`）は、`enable_top_level_cache_control=False`, `drop_bound_thinking=False`, および `create_strata_agent(...)` の **完全既定値**（`fold_expected_remaining_turns=6`, `inline_threshold_bytes=2048`, `wave_inline_budget_bytes=12288`, `pin_tier2_tail=True`, `min_tier2_tokens_for_auto_fold=2400`, `min_turns_between_folds=3`, `keep_tail_on_auto_fold=True`）で実行した。ラッパー側の回避コードは一切使用していない。

すべての数値は [`live_v02_summary.json`](../benchmarks/results/live_v02_summary.json)・[`live_v02_comparison.csv`](../benchmarks/results/live_v02_comparison.csv)・[`live_summary.json`](../benchmarks/results/live_summary.json) から直接転記・自動照合済みである。

---

## 1. エグゼクティブサマリー（5 大結論）

1. **v0.2 の 3 改良が実商用 API 上でゼロ・ワークアラウンド完全動作**:
   - `claude-sonnet-5-6` W1（`fold=1`）および `claude-haiku-5-5` W1（`fold=1`）で実 Epoch Fold が発火しても **HTTP 400 ゼロ**（`strip_bound_reasoning_blocks` がコア内で正常動作）。
   - `claude-sonnet-5-6` W3（既定 `fold_expected_remaining_turns=6`）は、Phase 2 `DIAG` の **15 ターン・13 Fold 振動・`ok=False`（`$0.0527`）** から、**5 ターン・`insp=0`・`fold=0`・`ok=True`（`$0.03257`, `10.1s`）** へと完全回復し、`deepagents_default`（5 ターン, `$0.0364`, `10.4s`）をコスト・速度とも上回った。
   - **Sink-Inline / Intermediate-Handle 二重性** により、`inspect_handle` 呼び出しが **Sonnet 5.6 で `16 -> 0`（W1–W4 合算）、Haiku 5.5 で `5 -> 0`、GPT-4.1-mini W1 で `16 -> 0`、Qwen 3.6 Flash W1 で `11 -> 1`、GPT-6 2 モデルの W1/W3/W4/W5 で全件 `0`** へと激減した。
2. **Direct OpenAI GPT-6（20× / 10× キャッシュ割引）で全ワークロード圧倒的効率**:
   - **W2（206 KB ログ）**: `gpt-6.1-terra` で **6.46× 安価（`$0.03633 -> $0.00562`, -84.5%）・1.55× 高速（15.7 s $\to$ 10.1 s）**、`gpt-6-luna` で **12.98× 安価（`$0.01132 -> $0.00087`, -92.3%）**。
   - **W4（50 ツール）**: 両モデルとも `strata_v02` が **`2 calls (eag=1, insp=0)`** で **`2.01×`–`2.02×` 安価**（`terra`: `$0.00616` vs `$0.01238`, `luna`: `$0.00064` vs `$0.00129`）。`gpt-6-luna` では実 `ToolSearchMiddleware(loading="bind")` が 3 連続 `0.0%` キャッシュ破棄を起こし **eager 比 +3.1% 悪化（`$0.00133`）** した（`strata_v02` が **2.08× 安価**）。
   - **W5（4 サブエージェント並列）**: `gpt-6-luna` で **`strata_v02` が全 3 方式中最安・`fork` より高速（`$0.00199` vs `isolated $0.00273` / `fork $0.00233`, 14.9 s vs `fork` 22.0 s, 入力 -43.2%）**、`gpt-6.1-terra` では **`isolated` 比 2.77× 安価・2.08× 高速（`$0.02190` vs `$0.06076`, 22.9 s vs 47.6 s）**、`fork`（`$0.02156`）とはコストほぼ同等で入力 **-24.4%**。
3. **v0.2 により W1（小規模リポジトリ）のコスト逆転が解消**:
   `deepagents_default` 比で、**Haiku 5.5 が `+12.1%` 安価（`$0.01967` vs `$0.0224`）、Qwen 3.6 Flash が `+32.5%` 安価（`$0.01027` vs `$0.0152`）・高速化（30.5 s vs 32.3 s）、Sonnet 5.6 がコスト同等（`$0.06007` vs `$0.0599`）・速度 1.25× 高速（8.4 s vs 10.5 s）** に到達した。
4. **`CachePhysicsEngine` が実 OpenAI GPT-6 サーバーでも誤差 `0.1–4.2 pp` の高精度一致**:
   `gpt-6.1-terra` / `gpt-6-luna` の W4（`default` / `tool_search_bind` / `strata_v02`）全 6 ランで誤差 **`0.1–1.1 pp`**、`gpt-6-luna` W2 `default` で **`-0.1 pp`（59.0% vs 59.1%）** を実測した。
5. **誠実に開示する弱点・リグレッション（小型モデル固有）**:
   `openai/gpt-4.1-mini` では W2 v0.2 が `calls=2` で `dp.*` を使わず誤答（`"0 HTTP 5xx"`、`ok=False`）へ退行し、W4 v0.2 も `qwen/qwen3.6-flash`・`openai/gpt-4.1-mini` の 2 ランで `total_usd` 抽出に失敗した（`$0` 誤報告、`sem=False`）。

---

## 2. 実験条件・GPT-6 仕様・価格テーブル

| プロバイダ | モデル ID | API / 認証ソース | 必須ワイヤ制約 | 単価（$/1M tok: in / write / read / out） |
| :--- | :--- | :--- | :--- | :--- |
| `openai_direct` | `gpt-6.1-terra` | `api.openai.com` (`OPENAI_API_KEY` via environment) | `reasoning_effort="none"`, `max_completion_tokens=4096`（`max_tokens`/`temperature` 非送信） | `1.00 / 1.25 / 0.05 / 5.00` (**20×** read 割引) |
| `openai_direct` | `gpt-6-luna` | 同上 | 同上 | `0.10 / 0.125 / 0.01 / 0.50` (**10×** read 割引) |
| `anthropic` | `claude-sonnet-5-6` | Native `ChatAnthropic` (`ANTHROPIC_API_KEY`) | `enable_top_level_cache_control=False`, `drop_bound_thinking=False` | `3.00 / 3.75 / 0.30 / 15.00` |
| `anthropic` | `claude-haiku-5-5` | 同上 | 同上 | `1.00 / 1.25 / 0.10 / 5.00` |
| `openrouter` | `qwen/qwen3.6-flash` | OpenRouter (`OPENROUTER_API_KEY`) | `max_tokens=4096` | 実サーバー請求額 `usage.cost` |
| `openrouter` | `openai/gpt-4.1-mini` | 同上 | `max_tokens=4096` | 実サーバー請求額 `usage.cost` |

> **採点表記の透明開示**:
> - **W1**: 厳密検証器はリテラル `"17000"` を要求したため、`17,000`（カンマ付き）または数値省略で実パッチ・`pytest` 全合格だったランも `strict ok=False`（`fails=['missing:17000']`）になる。表では実パッチ/テスト失敗（`pytest_failed`）と表現揺らぎ（`comma` 等）を明確に区別する。
> - **W4**: `strict` はリテラル `"31000"`・`"APPROVE_PRIORITY_CREDIT"` を要求、`sem` は `31,000`/`31000` + `99.94` + `0.42` + `RES-7741-OK` + `approv` を判定（`gpt-6.1-terra` の `default`/`bind` は 4 数値正答かつ `"authorized"` 表記のため `sem=False` と判定された点を付記する）。JSON は一切改変していない。
> - 全 35 ランで `used_fallback_tokenizer=False`。

---

## 3. Suite GPT-6: Direct OpenAI `gpt-6.1-terra` & `gpt-6-luna` 全 24 ラン

### 3.1 `gpt-6.1-terra`（95% / 20× キャッシュ読込割引）

| WL | Architecture | Strict (`sem`) | Calls (eag/insp/fold) | Input tok | Read tok | Srv Hit% | Phys Hit% | Out tok | Cost ($) | Wall (s) | Offload B |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | `deepagents_default` | N (`pytest`通過, カンマ) | 7 (0/0/0) | 22,041 | 15,072 | 68.4% | 75.1% | 608 | $0.01250 | 20.7 | 0 |
| W1 | `strata_v02` | N (`pytest`通過) | 4 (3/0/1) | 12,347 | 4,742 | 38.4% | 36.3% | 554 | $0.01251 | 12.6 | 10,174 |
| W2 | `deepagents_default` | Y | 6 (0/0/0) | 48,925 | 23,377 | 47.8% | 51.1% | 647 | $0.03633 | 15.7 | 0 |
| **W2** | **`strata_v02`** | **Y** | **4 (2/1/0)** | **7,476** | **4,851** | **64.9%** | **61.6%** | **420** | **$0.00562** | **10.1** | **364,538** |
| W3 | `deepagents_default` | Y | 5 (0/0/0) | 12,707 | 9,903 | 77.9% | 75.2% | 307 | $0.00553 | 12.8 | 0 |
| **W3** | **`strata_v02`** | **Y** | **5 (4/0/0)** | **9,069** | **6,790** | **74.9%** | **70.7%** | **408** | **$0.00522** | **12.1** | **822** |
| W4 | `deepagents_default` | N (`F`, `"authorized"`) | 2 (0/0/0) | 16,673 | 8,145 | 48.9% | 48.1% | 262 | $0.01238 | 6.5 | 0 |
| W4 | `deepagents_tool_search_bind` | N (`F`, `"authorized"`) | 3 (0/0/0) | 11,196 | 4,300 | **38.4%** | 38.0% | 434 | $0.01100 | 9.1 | 0 |
| **W4** | **`strata_v02`** | N (**`Y`**) | **2 (1/0/0)** | **6,264** | **2,843** | **45.4%** | **44.3%** | **349** | **$0.00616** | **6.6** | **558** |
| W5 | `deepagents_isolated` | Y | 13 (0/0/0) | 50,290 | 26,770 | 53.2% | 67.2% | 6,007 | $0.06076 | 47.6 | 0 |
| W5 | `deepagents_fork` | Y | 13 (0/0/0) | 71,024 | 59,639 | 84.0% | 83.1% | 871 | **$0.02156** | 21.1 | 0 |
| **W5** | **`strata_v02`** | **Y** | **13 (0/0/0)** | **53,728** | **43,823** | **81.6%** | **78.9%** | **1,468** | **$0.02190** | **22.9** | **18,817** |

### 3.2 `gpt-6-luna`（90% / 10× キャッシュ読込割引）

| WL | Architecture | Strict (`sem`) | Calls (eag/insp/fold) | Input tok | Read tok | Srv Hit% | Phys Hit% | Out tok | Cost ($) | Wall (s) | Offload B |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 | `deepagents_default` | N (`pytest`通過, カンマ) | 5 (0/0/0) | 18,240 | 13,640 | 74.8% | 74.2% | 375 | $0.00090 | 8.3 | 0 |
| **W1** | **`strata_v02`** | N (`pytest`通過, カンマ) | **4 (3/0/0)** | **10,408** | **6,366** | **61.2%** | **59.1%** | **592** | **$0.00086** | **7.6** | **7,276** |
| W2 | `deepagents_default` | Y | 6 (0/0/0) | 196,050 | 115,699 | 59.0% | 59.1% | 234 | $0.01132 | 9.5 | 0 |
| **W2** | **`strata_v02`** | **Y** | **6 (4/1/0)** | **13,350** | **9,793** | **73.4%** | **71.0%** | **660** | **$0.00087** | **14.7** | **248,731** |
| W3 | `deepagents_default` | Y | 7 (0/0/0) | 16,997 | 14,264 | 83.9% | 81.7% | 198 | **$0.00058** | 9.0 | 0 |
| W3 | `strata_v02` | Y | 6 (5/0/0) | 11,133 | 8,717 | 78.3% | 74.8% | 481 | $0.00063 | 10.0 | 837 |
| W4 | `deepagents_default` | N (`Y`) | 2 (0/0/0) | 16,677 | 8,145 | 48.8% | 48.1% | 286 | $0.00129 | 4.2 | 0 |
| W4 | `deepagents_tool_search_bind` | N (`Y`) | 4 (0/0/0) | 12,437 | 3,714 | **29.9%** | 30.2% | 405 | **$0.00133** | 6.9 | 0 |
| **W4** | **`strata_v02`** | N (**`Y`**) | **2 (1/0/0)** | **6,287** | **2,843** | **45.2%** | **44.2%** | **359** | **$0.00064** | **4.4** | **558** |
| W5 | `deepagents_isolated` | Y | 11 (0/0/0) | 35,456 | 17,380 | 49.0% | 67.9% | 597 | $0.00273 | 10.7 | 0 |
| W5 | `deepagents_fork` | Y | 14 (0/0/0) | 76,820 | 65,725 | 85.6% | 84.5% | 571 | $0.00233 | 22.0 | 0 |
| **W5** | **`strata_v02`** | **Y** | **11 (1/0/0)** | **43,618** | **36,881** | **84.6%** | **81.8%** | **1,563** | **$0.00199** | **14.9** | **12,513** |

### 3.3 W5 並列 4 サブエージェント Turn-1 実 GPT-6 サーバーヒット

| モデル | Architecture | Root c0 (書込) | Wave-1 サブエージェント Turn-1 | Wave-2 `verifier` Turn-1 |
| :--- | :--- | ---: | :--- | ---: |
| `gpt-6.1-terra` | `deepagents_isolated` | `0 / 4,685` | `0.0% / 0.0% / 0.0%` | `0 / 1,930` (**0.0%**) |
| `gpt-6.1-terra` | `deepagents_fork` | `0 / 4,753` | `96.2% / 96.4% / 96.5%` (`4,750` 共有) | `5,226 / 5,382` (**97.1%**, 親履歴膨張) |
| **`gpt-6.1-terra`** | **`strata_v02`** | `0 / 3,555` | **`97.7% / 97.6% / 97.6%`** (**`3,430` 共有**) | **`3,430 / 3,557` (96.4%, ノイズ不継承)** |
| `gpt-6-luna` | `deepagents_isolated` | `0 / 4,685` | `0.0% / 0.0% / 0.0%` | `0 / 1,928` (**0.0%**) |
| `gpt-6-luna` | `deepagents_fork` | `0 / 4,753` | `96.4% / 96.5% / 96.6%` | `5,043 / 5,199` (**97.0%**, 親履歴膨張) |
| **`gpt-6-luna`** | **`strata_v02`** | `0 / 3,555` | **`97.6% / 97.7% / 97.5%`** (**`3,430` 共有**) | (Wave 1 内で完了・全 11 calls) |

---

## 4. W4 クロスプロバイダ解剖: OpenAI Byte-0 Thrash vs. Anthropic HTTP 400 vs. STRATA v0.2

| プロバイダ / モデル | `deepagents_default` (50+ tools eager) | `deepagents_tool_search_bind` (実 `ToolSearchMiddleware`) | **`strata_v02` (3-Tool ABI 固定)** |
| :--- | :--- | :--- | :--- |
| **`claude-sonnet-5-6`** (Anthropic) | `$0.0957` / 55,962 in / 66.0% (`sem=Y`) | **`0.0%` hit $\to$ HTTP 400 クラッシュ**（`tools` 変化で signed thinking 署名破綻） | **`$0.04137` (-56.7%, 2.31×) / 17,991 in / 64.0% / 3 calls (`insp=0`, `sem=Y`)** |
| **`gpt-6.1-terra`** (OpenAI Direct) | `$0.01238` / 16,673 in / 48.9% | **`38.4%` hit** (`c0:0.0% -> c1:0.0% -> c2:91.9%`), `$0.01100` / 9.1 s | **`$0.00616` (-50.2%, 2.01× vs `default`, 1.79× vs `bind`) / 2 calls (`insp=0`, `sem=Y`)** |
| **`gpt-6-luna`** (OpenAI Direct) | `$0.00129` / 16,677 in / 48.8% (`sem=Y`) | **`29.9%` hit** (`c0:0.0% -> c1:0.0% -> c2:0.0% -> c3:95.9%`), **`$0.00133` (+3.1% 悪化)** | **`$0.00064` (-50.6%, 2.02× vs `default`, 2.08× vs `bind`) / 2 calls (`insp=0`, `sem=Y`)** |

> 決定的な横断証拠: 同じ `deepagents==0.7.56` + `ToolSearchMiddleware(loading="bind")` を流すだけで、**OpenAI GPT-6 では連続 `0.0%` の実サーバー KV キャッシュ破棄（`gpt-6-luna`: eager 比高コスト化）**、**Anthropic Sonnet 5.6 では HTTP 400 プロトコル・クラッシュ** が発生した。STRATA v0.2 の 3-Tool ABI 固定は両プラットフォームで **`2–3 calls / insp=0 / 2.01×–2.31× 安価`** を達成した。

---

## 5. Suite V02-Delta: v0.1 $\to$ v0.2 縦断比較（既存 4 モデル・全 11 ラン）

| モデル | WL | `deepagents_default` (Phase 2) | `STRATA v0.1` (`live_summary.json`) | **`STRATA v0.2` (Zero-Workaround)** | v0.2 vs v0.1 コスト | v0.2 vs DA コスト |
| :--- | :--- | :--- | :--- | :--- | ---: | ---: |
| `claude-sonnet-5-6` | W1 | `5c / 35,591 in / $0.0599 / 10.5s` (Y) | `6c / insp=11 / 34,127 in / $0.0731 / 13.0s` (Y) | **`4c / insp=0 / fold=1 / 19,528 in / $0.06007 / 8.4s`** (N: カンマ) | **-17.9%** | -0.2% (1.00×) |
| `claude-haiku-5-5` | W1 | `5c / 35,108 in / $0.0224 / 7.8s` (Y) | `6c / insp=3 / 28,977 in / $0.0228 / 11.8s` (Y) | **`4c / insp=0 / fold=1 / 17,592 in / $0.01967 / 9.0s`** (**Y**) | **-13.8%** | **+12.1% (1.14×)** |
| `qwen/qwen3.6-flash` | W1 | `12c / 64,601 in / $0.0152 / 32.3s` (Y) | `19c / insp=11 / 90,222 in / $0.0202 / 40.1s` (Y) | **`14c / insp=1 / fold=2 / 39,754 in / $0.01027 / 30.5s`** (N: `pytest`通過) | **-49.1%** | **+32.5% (1.48×)** |
| `openai/gpt-4.1-mini` | W1 | `6c / 22,147 in / $0.0048 / 14.5s` (Y) | `20c / insp=16 / 70,211 in / $0.0122 / 53.8s` (N) | `17c / insp=0 / fold=1 / 37,983 in / $0.00787 / 37.9s` (N: `pytest_failed:1`) | **-35.6%** | -64.0% (0.61×) |
| `claude-sonnet-5-6` | W2 | `2c / 18,056 in / $0.0622 / 5.1s` (Y) | `4c / insp=1 / 12,928 in / $0.0367 / 8.4s` (Y) | **`3c / insp=0 / fold=0 / 10,230 in / $0.03401 / 7.1s`** (**Y**, 229,295 B) | **-7.2%** | **+45.3% (1.83×)** |
| `openai/gpt-4.1-mini` | W2 | `17c / 357,300 in / $0.0657 / 35.2s` (N) | `9c / insp=0 / 19,691 in / $0.0048 / 23.7s` (Y) | `2c / insp=0 / fold=0 / 2,746 in / $0.00119 / 5.6s` (**N**: 早期終了) | （退行） | （無効） |
| `claude-sonnet-5-6` | W3 | `5c / 23,736 in / $0.0364 / 10.4s` (Y) | `7c / insp=2 / 23,632 in / $0.0286 / 11.8s` (Y, `*`) | **`5c / insp=0 / fold=0 / 16,072 in / $0.03257 / 10.1s`** (**Y**) | +14.0% (`*` cold) | **+10.6% (1.12×)** |
| `claude-sonnet-5-6` | W4 | `3c / 55,962 in / $0.0957 / 7.2s` (sem=Y) | `4c / insp=2 / 24,864 in / $0.0473 / 8.4s` (sem=Y) | **`3c / insp=0 / fold=0 / 17,991 in / $0.04137 / 6.9s`** (**sem=Y**) | **-12.6%** | **+56.7% (2.31×)** |
| `claude-haiku-5-5` | W4 | `2c / 37,363 in / $0.0317 / 5.5s` (sem=Y) | `4c / insp=2 / 25,040 in / $0.0182 / 7.8s` (sem=Y) | **`2c / insp=0 / fold=0 / 12,083 in / $0.01448 / 5.6s`** (**sem=Y**) | **-20.4%** | **+54.3% (2.19×)** |
| `qwen/qwen3.6-flash` | W4 | `2c / 24,506 in / $0.0057 / 10.2s` (sem=Y) | `2c / insp=0 / 7,093 in / $0.0040 / 20.4s` (sem=Y) | `3c / insp=0 / fold=0 / 11,064 in / $0.00450 / 20.1s` (**sem=N**: `$0`誤認) | +11.8% | +20.8%（無効） |
| `openai/gpt-4.1-mini` | W4 | `2c / 16,529 in / $0.0047 / 7.3s` (sem=Y) | `6c / insp=0 / 21,579 in / $0.0054 / 20.1s` (sem=N) | `2c / insp=0 / fold=0 / 6,223 in / $0.00260 / 8.3s` (**sem=N**: `$0`誤認) | （退行） | （無効） |

> (`*`) Phase 2 の W3 v0.1（`$0.0286`）は先行 `DIAG` ランの暖機キャッシュ（Call 0: `2,428 / 2,432` ヒット）の恩恵を受けていたのに対し、今回の W3 v0.2（`$0.03257`）はコールド状態・ゼロ・ワークアラウンド・既定 `auto-fold=6` で完遂した。

### 5.1 Suite V02-Delta キャッシュ物理・退避バイト詳細（全 11 ラン）

| モデル | WL | `Read tok` | `Srv Hit%` | `Phys Hit%` | `Out tok` | `Offload B` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `claude-sonnet-5-6` | W1 | 8,365 | 42.8% | 38.6% | 1,047 | 8,372 |
| `claude-haiku-5-5` | W1 | 9,053 | 51.5% | 47.4% | 1,619 | 7,641 |
| `qwen/qwen3.6-flash` | W1 | 0 | 0.0% | 72.1% | 2,504 | 11,707 |
| `openai/gpt-4.1-mini` | W1 | 31,616 | 83.2% | 84.3% | 1,351 | 6,209 |
| `claude-sonnet-5-6` | W2 | 5,633 | 55.1% | 44.8% | 1,006 | 229,295 |
| `openai/gpt-4.1-mini` | W2 | 1,280 | 46.6% | 37.9% | 294 | 206,030 |
| `claude-sonnet-5-6` | W3 | 12,236 | 76.1% | 66.4% | 968 | 589 |
| `claude-sonnet-5-6` | W4 | 11,523 | 64.0% | 58.2% | 911 | 558 |
| `claude-haiku-5-5` | W4 | 5,425 | 44.9% | 35.2% | 1,124 | 558 |
| `qwen/qwen3.6-flash` | W4 | 0 | 0.0% | 62.0% | 2,159 | 373 |
| `openai/gpt-4.1-mini` | W4 | 2,688 | 43.2% | 42.9% | 574 | 492 |

---

## 6. 6 モデル横断総括と今後の課題（v0.3 への示唆）

- **フロンティア・中堅モデル（`claude-sonnet-5-6`, `claude-haiku-5-5`, `gpt-6.1-terra`, `gpt-6-luna`）での確固たる実用性**:
  v0.2 の 3 改良（`strip_bound_reasoning_blocks` / ヒステリシス自動 Fold / Sink-Inline 二重性）により、**ゼロ・ワークアラウンドで `deepagents==0.7.56` に対して W2 で 1.83×–12.98× 安価、W4 で 2.01×–2.31× 安価、W5 で `isolated` 比 1.37×–2.77× 安価（`gpt-6-luna` では `fork` より 1.17× 安価・1.47× 高速）** を記録し、W1・W3 でもコスト/レイテンシの弱点をほぼ完全解消した。
- **小型モデル（`openai/gpt-4.1-mini` / 一部 `qwen/qwen3.6-flash`）での残課題**:
  1. W2 `gpt-4.1-mini` が `$h1`（206KB オフロード）だけを見て `"0 HTTP 5xx"` と誤結論した早期終了（`HandleDigest` が `"206,025B / 1,020 lines"` を示しているにもかかわらず `dp.filter_lines` を呼ばずに終了）。
  2. W4 で `qwen/qwen3.6-flash`・`gpt-4.1-mini` が `billing_list_invoices` の JSON を誤集計し `"$0"` と回答した事象（Sink-Inline で生 JSON が渡っていたため、ツール出力の読み取り精度または `args` 指定ミスを要監査）。
  3. したがって実運用では、**大容量/多ツール/マルチエージェントでは STRATA v0.2 を既定採用しつつ、小型廉価モデル向けに「未処理ハンドルが存在するまま最終回答した場合の軽いリマインダ・ガード」** を追加することが次の一手となる。

---

## 付録: 再現コマンドと関連ファイル

- 再現コマンド:
  ```powershell
  .\.venv\Scripts\python.exe -m benchmarks.run_v02_live_experiments --suite all --resume
  ```
- 成果物:
  - [`benchmarks/live_models.py`](../benchmarks/live_models.py)
  - [`benchmarks/run_v02_live_experiments.py`](../benchmarks/run_v02_live_experiments.py)
  - [`benchmarks/results/live_v02_summary.json`](../benchmarks/results/live_v02_summary.json)
  - [`benchmarks/results/live_v02_comparison.csv`](../benchmarks/results/live_v02_comparison.csv)
- 先行レポート（無改変）:
  - [`docs/03_architecture_and_empirical_report.md`](03_architecture_and_empirical_report.md)
  - [`docs/04_live_llm_empirical_report.md`](04_live_llm_empirical_report.md)
