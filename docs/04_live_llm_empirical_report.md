# STRATA-ReAct 実運用 LLM API 実証評価レポート（Phase 2）

本レポートは、決定論的ワイヤリプレイ評価（[03_architecture_and_empirical_report.md](03_architecture_and_empirical_report.md)）に続き、**4 種類の実商用 LLM API**（Native Anthropic: `claude-sonnet-5-6`, `claude-haiku-5-5` / OpenRouter: `qwen/qwen3.6-flash`, `openai/gpt-4.1-mini`）上で、**ゼロショット（few-shot 例示なし）・実ツール実行・実 KV キャッシュ課金** により STRATA-ReAct と `deepagents==0.7.56` を比較した **全 32 ラン（総実費 `$1.4280`）** の実証結果を報告する。

> [!NOTE]
> すべての数値は [`live_summary.json`](../benchmarks/results/live_summary.json) および [`live_comparison.csv`](../benchmarks/results/live_comparison.csv) から直接転記・自動照合済みである。失敗・クラッシュ・劣化ケースも一切省略せずそのまま掲載する。

---

## 1. エグゼクティブサマリー（5 大実運用発見）

1. **W2（206 KB 構造化ログ分析）で 4/4 全モデル圧倒的勝利**:
   - `claude-sonnet-5-6`: **`$0.0622 -> $0.0367`（-41.1% / 1.70× 安価）**、229,469 B 退避、`ok=True`
   - `claude-haiku-5-5`: **`$0.0393 -> $0.0180`（-54.1% / 2.18× 安価）**、入力 **-82.5%**、230,011 B 退避、`ok=True`
   - `qwen/qwen3.6-flash`: **`$0.0410 -> $0.0061`（-85.1% / 6.73× 安価）**、入力 **-90.3%**、速度 **2.04× 高速**（52.4 s $\to$ 25.6 s）、436,042 B 退避、`ok=True`
   - `openai/gpt-4.1-mini`: `deepagents_default` が **`ok=False`（357,300 tok / `$0.0657` / 35.2 s）** で破綻した一方、`strata_full` は **`ok=True`（19,691 tok / -94.5% / `$0.0048` / 13.71× 安価 / 23.7 s / 1.49× 高速）** を達成。
2. **【重要発見】`claude-sonnet-5-6` の signed-thinking 制約下で `ToolSearchMiddleware(loading="bind")` が HTTP 400 クラッシュ**:
   W4（50 ツール）で実 `deepagents==0.7.56` + `ToolSearchMiddleware(loading="bind")` を実行したところ、Call 1（ツール追加直後）で **実サーバー KV キャッシュヒット率 `0.0%`** を記録し、続く Call 2 で **`AnthropicInvalidRequestError: 400`（`The tools list differs from the one this block was created`）** によりクラッシュした。**Constant-Prefix 3-Tool ABI（Pillar II）はもはや単なるコスト最適化ではなく、最新 signed-thinking モデルにおけるプロトコル必須要件**である。
3. **W5 並列 4 サブエージェントで実 Anthropic サーバー Turn-1 ヒット `96.6%–97.3%`**:
   `strata_full` の `delegate_wave` は異種 4 役割（`explorer`, `analyzer`, `patcher`, `verifier`）すべてで `Tier 0` の **6,232 tok を実サーバー上で共有ヒット（96.6% / 96.6% / 96.9% / 97.3%）** し、`deepagents_isolated`（`$0.1722`）比 **-3.8%（`$0.1656`）** で完遂した。ただし本小規模ログでは `deepagents_fork`（`$0.1511`, 96.9%–97.9% ヒット）が出力トークン差（3,289 vs 4,401）で STRATA を **8.8%** 下回った（`strata_full` が `fork` 比 **+9.6%**）。
4. **`CachePhysicsEngine` が実商用 OpenAI サーバーのキャッシュヒット率を誤差 `0.1–1.4 pp` で予測**:
   `openai/gpt-4.1-mini` の 6 ラン中 5 ランで `srv_hit` と `phys_hit` の乖離は **`-0.6 pp / +0.6 pp / -1.4 pp / -0.1 pp / +0.9 pp`** であった（残り 1 ランも `+4.1 pp`）。一方 Anthropic 5.5/5.6 は `cl100k_base` より **1.20×–1.84× 高密度トークン化** する特徴があり、`qwen/qwen3.6-flash` の OpenRouter 経由ルートは **`cached_tokens=0`（0.0%）** であった（§4）。
5. **実運用で露呈した 2 つの STRATA 課題と誠実な適用境界**:
   - **課題 A**: `claude-sonnet-5-6` の signed `thinking` ブロックは Epoch Fold 後の先頭書換と衝突するため、`deepagents` の `_drop_bound_reasoning` 同様のストリップ処理が必要。
   - **課題 B**: 既定 `fold_expected_remaining_turns=6` は約 167 tok で自動 Fold が発火し、W3 カナリアで **15 ターン中 13 回 Fold の振動（`ok=False`, `$0.0527`）** を引き起こした（`fold_expected_remaining_turns=0` で即時 `ok=True`, 7 ターン, 93.0% ヒット, `$0.0286` に回復）。
   - **境界**: 小規模リポジトリ（W1）や小規模モデル（`openai/gpt-4.1-mini` W1/W4）では、ネイティブ並列 tool-call を持つ `deepagents_default` がコスト・遅延・安定性で STRATA を上回った（§5）。

---

## 2. 実験環境・公平性・認証・価格設定

### 2.1 モデルと課金算出基準（API キーはメモリ読込のみ・一切保存/出力なし）

| Suite | プロバイダ | モデル ID | 認証ソース | 課金算出方式 | 単価（$/1M tok: in / write / read / out） |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **A** | `anthropic` | `claude-sonnet-5-6` | `ANTHROPIC_API_KEY` | 透過開示テーブル（`anthropic_pricing_table`） | `3.00 / 3.75 / 0.30 / 15.00` |
| **B** | `anthropic` | `claude-haiku-5-5` | `ANTHROPIC_API_KEY` | 透過開示テーブル（`anthropic_pricing_table`） | `1.00 / 1.25 / 0.10 / 5.00` |
| **B** | `openrouter` | `qwen/qwen3.6-flash` | `OPENROUTER_API_KEY` | **実サーバー請求額 `usage.cost`** | OpenRouter 返却実値 |
| **B** | `openrouter` | `openai/gpt-4.1-mini` | `OPENROUTER_API_KEY` | **実サーバー請求額 `usage.cost`** | OpenRouter 返却実値 |

- **Native Anthropic キャッシュ検証**: [`LiveInstrumentedChatAnthropic`](../benchmarks/live_models.py) は `langchain_anthropic.ChatAnthropic` を直接継承し、`deepagents.middleware._utils.is_anthropic_chat_model(model) == True` を全 Anthropic ランで確認済み（`temperature` 未指定・`max_tokens=4096`）。`ChatAnthropic._generate` は `usage` を `result.llm_output["usage"]` へ格納するため、実サーバー返却の `input_tokens`, `cache_creation_input_tokens`, `cache_read_input_tokens`, `output_tokens`, `thinking_tokens` を厳密記録した。
- **キャッシュ機能の対等条件**: `deepagents_*` は標準搭載の `AnthropicPromptCachingMiddleware` をネイティブ稼働させ、`strata_full` は `Tier 0/1/1.5` の `cache_control` ブロック + 同等のトップレベル `cache_control`（`enable_top_level_cache_control=True`）を有効化した。`vanilla_react` は素の `create_agent`（キャッシュ middleware なし）とした。
- **答えリーク除去**: 決定論的テスト向け `workloads.py` の W1/W2 プロンプトに含まれていた数値ヒント（`17000`, `87? verify!`）は、[`run_live_experiments.py`](../benchmarks/run_live_experiments.py) 側で完全除去した。
- **W5 共有コンテキスト対等条件**: `SHARED_W5_INCIDENT_RUNBOOK`（運用手順書・メトリック辞書）を `deepagents_isolated` / `deepagents_fork` の `system_prompt` と `strata_full` の `project_digest` に**バイト同一**で渡し、Anthropic の最小キャッシュ閾値を公平に超えさせた。
- **カナリア調整の開示**: 初期 W3 カナリアで (a) Epoch Fold による signed `thinking` ブロック署名無効化（HTTP 400）と (b) 既定 `fold_expected_remaining_turns=6` の過敏な自動 Fold 振動（`DIAG` ランに保存）を発見したため、`src/strata_react/` は無改変のまま、`benchmarks/live_models.py` 側で `strata_full` のみ `drop_bound_thinking=True` を適用し、`fold_expected_remaining_turns=0`（明示 Fold のみ有効）で全 Suite A/B を統一実行した。

> [!IMPORTANT]
> **W4 厳密検証 vs. 意味正答の開示**:
> W4 の厳密文字列検証器はリテラル `"31000"` および `"APPROVE_PRIORITY_CREDIT"` を要求していたが、実プロンプトにその表記指定がなかったため、8 ラン中 7 ランのモデルが `"$31,000"`（カンマ付き）および `"Approved"` と自然記述し、`strict task_success=False` と判定された。**`live_summary.json` は一切書き換えず**、本レポートでは厳密値（`strict`）と意味正答判定（`sem_ok`）の両方を併記する（意味的に誤答だったのは `openai/gpt-4.1-mini` の `strata_full` 1 ランのみ）。

---

## 3. 実測結果テーブル

### 3.1 Suite A: `claude-sonnet-5-6`（Native Anthropic API, W1–W5 + 診断ラン）

| WL | Architecture | Strict OK (`sem`) | Calls | Input tok | Read tok | Write tok | Srv Hit% | Phys Hit% | Out (Reas) | Cost ($) | Wall (s) | Offload B |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W1** | `vanilla_react` | Y | 5 | 16,577 | 0 | 0 | 0.0% | 58.4% | 1,117 (79) | $0.0665 | 10.0 | 0 |
| **W1** | `deepagents_default` | Y | 5 | 35,591 | 26,366 | 9,213 | 74.1% | 39.0% | 1,162 (62) | **$0.0599** | 10.5 | 0 |
| **W1** | `strata_full` | Y | 6 | 34,127 | 23,656 | 10,457 | 69.3% | 24.5% | 1,786 (129) | $0.0731 | 13.0 | 9,981 |
| **W2** | `deepagents_default` | Y | 2 | 18,056 | 4,183 | 13,867 | 23.2% | 21.1% | 595 (170) | $0.0622 | 5.1 | 0 |
| **W2** | **`strata_full`** | **Y** | **4** | **12,928** | **8,418** | **4,500** | **65.1%** | **41.1%** | **1,149 (177)** | **$0.0367** | **8.4** | **229,469** |
| **W3** | `deepagents_default` | Y | 5 | 23,736 | 18,635 | 5,089 | 78.5% | 61.8% | 780 (48) | $0.0364 | 10.4 | 0 |
| **W3** | **`strata_full`** (`*`) | **Y** | **7** | **23,632** | **21,970** | **1,646** | **93.0%** | **43.0%** | **1,050 (110)** | **$0.0286** | **11.8** | **823** |
| **W3** | `strata_autofold_default6_diag` (`*`) | **N** | 15 | 47,273 | 43,080 | 4,161 | 91.1% | 79.0% | 1,603 (388) | $0.0527 | 25.4 | 410 |
| **W4** | `deepagents_default` | N (`Y`) | 3 | 55,962 | 36,919 | 19,035 | 66.0% | 60.5% | 878 (77) | $0.0957 | 7.2 | 0 |
| **W4** | `deepagents_tool_search_bind` | **ERR** | 2 | 9,129 | 0 | 9,123 | **0.0%** | 0.0% | 238 (19) | $0.0378 | 3.3 | 0 |
| **W4** | **`strata_full`** | N (`Y`) | **4** | **24,864** | **17,996** | **6,858** | **72.4%** | **55.4%** | **1,079 (124)** | **$0.0473** | **8.4** | **558** |
| **W5** | `deepagents_isolated` | Y | 11 | 67,411 | 37,553 | 29,826 | 55.7% | 55.6% | 3,268 (391) | $0.1722 | 20.3 | 0 |
| **W5** | **`deepagents_fork`** | **Y** | **11** | **113,215** | **93,561** | **19,622** | **82.6%** | **66.9%** | **3,289 (317)** | **$0.1511** | **19.5** | **0** |
| **W5** | `strata_full` | Y | 13 | 99,781 | 79,580 | 20,165 | 79.8% | 68.9% | 4,401 (621) | $0.1656 | 23.3 | 18,754 |

> (`*`) **クロスセッション暖機キャッシュ注記**: W3 の `strata_autofold_default6_diag` および `strata_full` は、先行カナリア直後に同一プロンプトを実行したため、Call 0 時点で `2,428 / 2,432` tok（99.8%）のサーバー側暖機キャッシュがヒットしている。一方 W1, W2, W4, W5 のすべてのランは Call 0 で `cr=0`（完全コールドスタート）である。

**W4 `deepagents_tool_search_bind` の実エラー内容（バイト単位抜粋）**:
```text
c0: tools=9  schema_bytes=10364  in=4103  cr=0  cw=4099  hit=0.000  tcs=['tool_search']
c1: tools=12 schema_bytes=12065  in=5026  cr=0  cw=5024  hit=0.000  tcs=['tool_search', 'tool_search']
-> AnthropicInvalidRequestError: 400 messages.3.content.0: Invalid `signature` in `thinking` block.
   The block is bound to a different conversation. ... The `tools` list differs from the one this block was created
```
対照的に **`strata_full`** は全 4 ターンで **`tools=3, schema_bytes=2075`** を完全固定し、ヒット率 **`[0.000, 0.870, 0.947, 0.946]`**・コスト **`$0.0473`（`deepagents_default` `$0.0957` 比 -50.5% / 2.02× 安価）** を記録した。

**Suite A 主要比較比（丸め前実値基準）**:
- W1 `deepagents_default` $\to$ `strata_full`: コスト `-22.1%`（0.82×）、入力 `+4.1%`、wall `0.81×`
- W2 `deepagents_default` $\to$ `strata_full`: コスト **`+41.1%` 削減（1.70× 安価）**、入力 **`+28.4%` 削減**、wall `0.61×`
- W3 `deepagents_default` $\to$ `strata_full` (`*`): コスト **`+21.6%` 削減（1.27× 安価）**、wall `0.88×`
- W4 `deepagents_default` $\to$ `strata_full`: コスト **`+50.5%` 削減（2.02× 安価）**、入力 **`+55.6%` 削減**、wall `0.85×`
- W5 `deepagents_isolated` $\to$ `strata_full`: コスト **`+3.8%` 削減（1.04×）**、入力 `-48.0%`（67,411 $\to$ 99,781）
- W5 `deepagents_fork` $\to$ `strata_full`: コスト `-9.6%`（0.91×）、入力 **`+11.9%` 削減（113,215 $\to$ 99,781）**

### 3.2 Suite B: クロスモデル・クロスプロバイダ汎化（W1, W2, W4）

| モデル | WL | Architecture | Strict OK (`sem`) | Calls | Input tok | Read tok | Srv Hit% | Phys Hit% | Out (Reas) | Cost ($) | Wall (s) | Offload B |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `claude-haiku-5-5` | W1 | `deepagents_default` | Y | 5 | 35,108 | 25,777 | 73.4% | 35.1% | 1,626 (242) | **$0.0224** | 7.8 | 0 |
| `claude-haiku-5-5` | W1 | `strata_full` | Y | 6 | 28,977 | 22,278 | 76.9% | 29.0% | 2,443 (496) | $0.0228 | 11.8 | 8,545 |
| `claude-haiku-5-5` | W2 | `deepagents_default` | Y | 6 | 82,679 | 65,538 | 79.3% | 17.8% | 2,274 (1,221) | $0.0393 | 12.0 | 0 |
| `claude-haiku-5-5` | **W2** | **`strata_full`** | **Y** | **4** | **14,474** | **9,355** | **64.6%** | **35.4%** | **2,142 (678)** | **$0.0180** | **10.6** | **230,011** |
| `claude-haiku-5-5` | W4 | `deepagents_default` | N (`Y`) | 2 | 37,363 | 18,115 | 48.5% | 44.3% | 1,158 (335) | $0.0317 | 5.5 | 0 |
| `claude-haiku-5-5` | **W4** | **`strata_full`** | N (`Y`) | **4** | **25,040** | **18,063** | **72.1%** | **54.8%** | **1,533 (548)** | **$0.0182** | **7.8** | **558** |
| `qwen/qwen3.6-flash` | W1 | `deepagents_default` | Y | 12 | 64,601 | 0 | 0.0% | 87.1% | 2,757 (1,284) | **$0.0152** | 32.3 | 0 |
| `qwen/qwen3.6-flash` | W1 | `strata_full` | Y | 19 | 90,222 | 0 | 0.0% | 89.6% | 2,892 (1,063) | $0.0202 | 40.1 | 10,760 |
| `qwen/qwen3.6-flash` | W2 | `deepagents_default` | Y | 7 | 190,094 | 0 | 0.0% | 53.0% | 4,792 (3,479) | $0.0410 | 52.4 | 0 |
| `qwen/qwen3.6-flash` | **W2** | **`strata_full`** | **Y** | **6** | **18,408** | **0** | **0.0%** | **73.4%** | **2,355 (1,370)** | **$0.0061** | **25.6** | **436,042** |
| `qwen/qwen3.6-flash` | W4 | `deepagents_default` | N (`Y`) | 2 | 24,506 | 0 | 0.0% | 48.1% | 972 (425) | $0.0057 | 10.2 | 0 |
| `qwen/qwen3.6-flash` | **W4** | **`strata_full`** | N (`Y`) | **2** | **7,093** | **0** | **0.0%** | **44.6%** | **2,399 (1,758)** | **$0.0040** | **20.4** | **491** |
| `openai/gpt-4.1-mini` | W1 | `deepagents_default` | Y | 6 | 22,147 | 16,896 | 76.3% | 76.9% | 631 (0) | **$0.0048** | 14.5 | 0 |
| `openai/gpt-4.1-mini` | W1 | `strata_full` | **N** | 20 | 70,211 | 64,512 | 91.9% | 91.3% | 2,176 (0) | $0.0122 | 53.8 | 8,672 |
| `openai/gpt-4.1-mini` | W2 | `deepagents_default` | **N** | 17 | 357,300 | 260,736 | 73.0% | 74.3% | 601 (0) | $0.0657 | 35.2 | 0 |
| `openai/gpt-4.1-mini` | **W2** | **`strata_full`** | **Y** | **9** | **19,691** | **16,512** | **83.9%** | **79.8%** | **1,166 (0)** | **$0.0048** | **23.7** | **231,145** |
| `openai/gpt-4.1-mini` | W4 | `deepagents_default` | N (`Y`) | 2 | 16,529 | 7,936 | 48.0% | 48.1% | 306 (0) | **$0.0047** | 7.3 | 0 |
| `openai/gpt-4.1-mini` | W4 | `strata_full` | N (`N`) | 6 | 21,579 | 17,152 | 79.5% | 78.5% | 1,179 (0) | $0.0054 | 20.1 | 492 |

**Suite B コスト削減率（`deepagents_default` $\to$ `strata_full`, 丸め前実値基準）**:
- `claude-haiku-5-5`: W1 `-2.0%`（0.98×） / **W2 `+54.1%`（2.18× 安価, 1.13× 高速）** / **W4 `+42.5%`（1.74× 安価）**
- `qwen/qwen3.6-flash`: W1 `-32.6%`（0.75×） / **W2 `+85.1%`（6.73× 安価, 2.04× 高速）** / **W4 `+29.2%`（1.41× 安価）**
- `openai/gpt-4.1-mini`: W1 `-154.4%`（0.39×, 失敗） / **W2 `+92.7%`（13.71× 安価, 1.49× 高速, 唯一成功）** / W4 `-13.8%`（0.88×, 意味失敗）

---

## 4. `CachePhysicsEngine` 予測値 vs. 実商用サーバー KV キャッシュ検証

### 4.1 W5 並列 4 サブエージェント Turn-1 実 Anthropic サーバーヒット比較

| Architecture | Root c0 (書込) | Subagent 1 (Wave 1) | Subagent 2 (Wave 1) | Subagent 3 (Wave 1) | Verifier (Wave 2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `deepagents_isolated` | `0 / 8,598` (0.0%) | `0 / 3,723` (**0.0%**) | `0 / 3,746` (**0.0%**) | `0 / 3,750` (**0.0%**) | `3,542 / 3,686` (**96.1%**, `c1..3` 共有部ヒット) |
| `deepagents_fork` | `0 / 8,690` (0.0%) | `8,686 / 8,946` (**97.1%**) | `8,686 / 8,956` (**97.0%**) | `8,686 / 8,962` (**96.9%**) | `10,581 / 10,807` (**97.9%**, 親履歴ごと継承) |
| **`strata_full`** | `0 / 6,506` (0.0%) | `6,232 / 6,433` (**96.9%**) | `6,232 / 6,452` (**96.6%**) | `6,232 / 6,453` (**96.6%**) | `6,232 / 6,408` (**97.3%**, **親 Wave-1 ノイズ不継承**) |

> 注目すべき物理現象: `strata_full` の `verifier`（`t4`）は、Wave 1 の結果が親に戻った後でも **`6,232 / 6,408`**（クリーンな Tier 0 のみ）でヒットしているのに対し、`deepagents_fork` は親の増大履歴を抱えて **`10,581 / 10,807`** に膨張していた。今回の小規模インシデントでは差が約 4.4k tok に留まったが、数十ターンの実障害調査ではこの差が線形〜二乗で拡大する。

### 4.2 トークナイザ密度比とヒット率誤差（全 4 モデル整理）

| モデル群 | `srv_in / phys_in` 比 | `srv_hit - phys_hit` 範囲 | 主因の診断 |
| :--- | ---: | :--- | :--- |
| **`openai/gpt-4.1-mini`** (`o200k_base`) | **`0.71× – 0.97×`** | **`-1.4 pp` ～ `+4.1 pp`** | **ブロック整合モデルが実 OpenAI サーバーとほぼ完全一致**（W4 `default`: **-0.1 pp**, W1: **±0.6 pp**）。`phys_in` がやや多いのは正規区切りトークン `<<MSG:i>>` 分。 |
| **`claude-sonnet-5-6`** (`cl100k_base`) | **`1.20× – 1.84×`** | `+0.1 pp` ～ `+50.0 pp`（`vanilla_react` のみ `-58.4 pp`） | Anthropic 5.6 の実トークナイザは `cl100k_base` 比で約 1.4–1.8× 多く計数するため、`Tier 0` が最小キャッシュ閾値を早期突破し、物理予測より**高ヒット**。`vanilla_react` は `cache_control` 非付与のため `0.0%`。 |
| **`claude-haiku-5-5`** (`cl100k_base`) | **`1.23× – 1.80×`** | `+4.2 pp` ～ `+61.5 pp` | Sonnet 5.6 と同様のトークナイザ高密度化により全 6 ランで実ヒットが予測を大きく超過（`48.5%–79.3%`）。 |
| **`qwen/qwen3.6-flash`** (OpenRouter) | `1.01× – 1.22×` | `-44.6 pp` ～ `-89.6 pp` | 利用した OpenRouter 上流ルートが `cached_tokens=0`（プレフィックスキャッシュ非提供/未レポート）。**この条件下でも Handle + `dp.*` の総トークン削減により W2 で 6.73× 安価**になった。 |

---

## 5. 実 LLM の創発的ゼロショット挙動と正直な失敗分析

| モデル | WL | `calls` | `nodes` / ターン | 使用した `dp.*` 演算子 | `guards` | `$ref` | `inspect_handle` | 評価 |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | :--- |
| `claude-sonnet-5-6` | W1 | 6 | `[1, 10, 2]` | — | — | 0 | 11 | 10 ファイル並列読込を自律構成するも個別 `inspect_handle` 11 回で微割高 |
| `claude-sonnet-5-6` | **W2** | **4** | `[2, 7]` | `slice:1, filter_lines:2, regex_extract:1, aggregate:4` | — | **8** | **1** | **ゼロショットで 7 ノード DP パイプライン構築・229KB 退避・完全正答** |
| `claude-sonnet-5-6` | W3 | 7 | `[3, 2, 1, 1]` | — | — | 0 | 2 | HTTP 410 から自律回復、`submit_migration_report` 成功 |
| `claude-sonnet-5-6` | W4 | 4 | `[4, 1]` | — | `not_error:1` | 0 | 2 | 4 ツール並列 + 自律ガード、`tools` 2,075 B 不変で `$0.0473` |
| `claude-sonnet-5-6` | **W5** | **13** | `[3]` + `delegate_wave×2` | `regex_extract:3` | — | **3** | 0 | 4 異種サブエージェント並列起動・`6,232` tok 実共有ヒット |
| `claude-haiku-5-5` | **W2** | **4** | `[3, 6]` | `filter_lines:4, regex_extract:1, aggregate:3` | **`non_empty:1`** | **8** | **2** | **Haiku でもゼロショット 6 ノード DP + ガード構築成功（2.18× 安価）** |
| `qwen/qwen3.6-flash` | **W2** | **6** | `[4, 4]` | `json_select:1, filter_lines:2, regex_extract:1, aggregate:4` | — | **8** | **2** | **Qwen でもゼロショット DP 構築・436KB 退避・6.73× 安価・2.04× 高速** |
| `openai/gpt-4.1-mini` | W1 | 20 | `[1]×18` | `slice:5, filter_lines:1` | `min_items:17` | 6 | 16 | **失敗**: バッチ化せず 1 ノードずつ実行し 20 ターン上限でタイムアウト |
| `openai/gpt-4.1-mini` | **W2** | **9** | `[3,2,3,3,2,4,2,5]` | `filter_lines:9, json_select:5, aggregate:5` | — | **19** | **0** | **成功**: `deepagents` が破綻した 206KB ログを `inspect` ゼロ・13.71× 安価で突破 |
| `openai/gpt-4.1-mini` | W4 | 6 | `[5,2,2,1,1,1]` | `aggregate:4` | `non_empty:2, min_items:2, json_has_keys:2, not_error:1` | 4 | 0 | **失敗**: `availability_pct` を誤って `availability` と検証し、集計対象も誤認 |

> **構造的示唆**:
> 1. **大容量データプレーン処理（W2）は小型モデルにとっても簡単**: `gpt-4.1-mini` すら `$ref` 19 回・`dp.*` 19 回を駆使し、`deepagents_default` が 357k トークンで窒息したタスクを 19.7k トークンで突破した。
> 2. **コード読込中心の小規模タスク（W1）では小型モデルが `inspect_handle` ループに陥りやすい**: ソースファイルが小さい場合、生コードのインライン返却（または閾値付きハイブリッド Handle 化）が有効である。
> 3. **JSON スキーマの厳密キー確認**: `gpt-4.1-mini` が W4 で `availability` と誤指定した事象は、`HandleDigest.schema_summary` を確認してから `dp.json_select` を組む誘導が効くことを示す。

---

## 6. 実測に基づく STRATA-ReAct v0.2 改善ロードマップ

本実験は **実運用 API だからこそ発見できた 3 つの具体的改良点** を明らかにした。

1. **Epoch Fold 前の signed `thinking` ブロック自動ストリップ（必須）**:
   `claude-sonnet-5-6` の署名検証 HTTP 400 を回避するため、[`epochs.py`](../src/strata_react/epochs.py) / [`agent.py`](../src/strata_react/agent.py) 側で `deepagents` の `_drop_bound_reasoning` 同等のブロック除去を標準搭載すべきである。
2. **自動 Fold のヒステリシスと `min_tier2_messages` ガード（必須）**:
   W3 カナリアで起きた 15 ターン中 13 回の自動 Fold 振動を防ぐため、`should_auto_fold` に最小メッセージ数（例: `>= 6`）と直前 `inspect_handle` 結果の保持猶予（クールダウン 2 ターン）を設けるべきである。
3. **サイズ閾値付きハイブリッド Handle 化（推奨）**:
   W1 のような極小ファイル（例: `< 1.5 KB`）では `inspect_handle` の追加ターン費用が圧縮利得を上回るため、小出力はインライン返却し、閾値超過ペイロードのみ `$hN` 化する適応ポリシーが最も実用的である（`deepagents` の 20k tok 閾値よりはるかに低い `512–1,500 tok` 帯が最適点候補）。

---

## 付録: 再現コマンドと成果物

- 全量実行（既存ランは `--resume` でスキップ）:
  ```powershell
  .\.venv\Scripts\python.exe -m benchmarks.run_live_experiments --suite all --resume
  ```
- 成果物:
  - [`benchmarks/live_models.py`](../benchmarks/live_models.py)
  - [`benchmarks/run_live_experiments.py`](../benchmarks/run_live_experiments.py)
  - [`benchmarks/results/live_summary.json`](../benchmarks/results/live_summary.json)
  - [`benchmarks/results/live_comparison.csv`](../benchmarks/results/live_comparison.csv)
- 既存決定論的ホワイトペーパー（無改変）:
  - [`docs/03_architecture_and_empirical_report.md`](03_architecture_and_empirical_report.md)
