# STRATA-ReAct v0.4 プロダクション実証レポート（P1〜P4・36 ライブ API ラン）

> **位置づけ**: 本レポートは [`docs/08_v04_production_readiness_design.md`](08_v04_production_readiness_design.md) のプロダクション検証プロトコル（P1〜P4）に基づき、STRATA-ReAct v0.4（pytest **93/93 通過**）を **36 の新規ライブ API ラン（エラー 0 件・HTTP 400 0 件・ワークアラウンド完全ゼロ、実費 `$1.378968`）** で検証した最終実証報告である。Phase 2（32 ラン / `$1.427976`）・Phase B（35 ラン / `$0.465563`）・v0.3（21 ラン / `$0.442916`）と合わせた **累計実運用実証は 124 ラン / 総実費 `$3.715423`** に達した。

- 生成元アーティファクト（先行ファイル群は無改変保持）:
  - v0.4（新規 36 ラン）: [`live_v04_summary.json`](../benchmarks/results/live_v04_summary.json) / [`live_v04_comparison.csv`](../benchmarks/results/live_v04_comparison.csv)（`total_cost_usd = $1.378968`）
  - 先行 JSON: [`live_summary.json`](../benchmarks/results/live_summary.json) / [`live_v02_summary.json`](../benchmarks/results/live_v02_summary.json) / [`live_v03_summary.json`](../benchmarks/results/live_v03_summary.json)
  - 実行ハーネス: [`run_v04_production_suite.py`](../benchmarks/run_v04_production_suite.py) / [`live_models.py`](../benchmarks/live_models.py)

---

## 1. エグゼクティブサマリー

| 項目 | 結果 | 備考 |
|---|---|---|
| **v0.4 ライブラン数 / 実費** | **36 ラン / `$1.378968`** | **実行エラー 0 件・HTTP 400 0 件・CSV↔JSON 36/36 完全一致・漏洩 0 件** |
| **v0.4 総合正答率（全 36 ラン）** | **strict `27/36` / norm `31/36`** | P1: `4/6`, P2: `7/10` (`8/10`), **P3: `11/11`**, **P4a: `3/3`**, P4b: `2/4` (`3/4`), P4c: `0/2` (`2/2`) |
| **累計実証規模（v0.1〜v0.4）** | **124 ラン / `$3.715423`** | v0.1: 32 (`$1.427976`) + v0.2: 35 (`$0.465563`) + v0.3: 21 (`$0.442916`) + v0.4: 36 (`$1.378968`) |
| **P1 長期マラソン（210.3 KB / 8 svc）** | **コスト `-81.16%`〜`-85.20%`、入力 `-93.47%`〜`-94.48%`** | `terra`/`luna` が実 API 上で **`folds_performed=3`** を発火、**6/6 全ランで `checklist=3/3` 維持** |
| **P2 `StrataMiddleware` 導入検証** | **`create_deep_agent` 無エラー動作（HTTP 400 ゼロ）** | `terra` W2 `-13.03%`（224,820 B → 1,225 B 圧縮）、一方 `sonnet` W2 は折畳 2 回で `+105.09%`（正直開示） |
| **P3 W5 統計分散 & `cap=640`** | **11/11 strict、`sonnet` cold `t1` が `fork` に全指標勝利** | `sonnet` cold `t1`: cost **`-21.69%`**, in **`-19.91%`**, out **`-19.28%`**, wall **`-5.63%`** vs `fork` |
| **P4a 実障害 `hedge_group` キャンセル** | **`terra` `primary` を `3.002s` で実キャンセル、`wall -34.20%`** | `8.43s`（hedged）vs `12.80s`（unhedged、`4.38s` 短縮） |
| **P4b 小型モデル自己修復再テスト** | **`gpt-4.1-mini` W1 が `F/F → S=T N=T` へ初突破** | `qwen3.6-flash` W1 も `S=T N=T`。残課題: `gpt-4.1-mini` W4 (`S=F N=F`) |
| **P4c GPT-6 `/v1/responses` API** | **初回無エラー動作・`2/2 norm=True`・コスト `-19.76%`〜`-52.66%`** | `schema=2,162→2,162 B` 不変、`terra` `reas=8`、`wall -30.85%`〜`-38.74%` vs v0.3 chat |
| **Sonnet 5.6 密度較正（out-of-sample）** | **v0.4 新規 7 ランで MAE `55.95% → 7.60%`（平均比 `0.9753×`）** | `anthropic_sonnet_5_6_calibrated`（`1.5991×`）の汎化精度を再実証 |

### 不変条件（36/36 ラン検証済み）
- 全 36 ランで `enable_top_level_cache_control=False`、`drop_bound_thinking=False`、`http_400_error=False`、`error=""`、`used_fallback_tokenizer=False`。
- Anthropic 全ランで純正 `ChatAnthropic` 継承（`isinstance_chat_anthropic=True`）を確認。
- 全 `W5` P3 サブエージェント呼び出しに `strata_max_output_tokens=640` がワイヤ到達したことを `max_out_cap_640_calls` で確認（バインド済みツールスキーマバイト数は一切不変）。

---

## 2. Campaign P1 — 長期マルチエポック折畳マラソン（6 ラン）

**ワークロード設計**: 8 サービス（`auth_svc`, `billing_svc`, `cache_svc`, `queue_svc`, `orders_svc`, `search_svc`, `notify_svc`, `gateway_svc`）、6 構造化 JSONL ログ計 **`215,394 B`（`210.3 KB`）**（正解: auth 401 = `412`, `/v2/payments/charge` 5xx = `42`, billing max `p99_ms` = `845`, cache max `eviction_pct` = `63`）、2 ファイル実バグ修正（`billing_svc/discounts.py` → `17000`、`queue_svc/retry.py` → `backoff_base = 2, DLQ_ENABLED = True`）+ 実 `unittest`（`test_incident_fixes.py`）、および初期 `HumanMessage` に埋め込んだ 3 個の早期チェックリスト識別子（`CHECKLIST-ALPHA-9142`, `CHECKLIST-BRAVO-5827`, `CHECKLIST-CHARLIE-3306`）。

> **閾値開示**: `strata_v04_marathon` は実 API 上で自動 Epoch Fold を意図的にストレス発火させるため **`min_tier2_tokens_for_auto_fold=1400`, `min_turns_between_folds=2`** を明示設定している（v0.4 既定値は `4500` / `4`）。Anthropic ワークアラウンドはゼロ（`drop_bound_thinking=False`）。

| モデル | 系統 | S/N | chk | c | f | in | cr | cw | out (reas) | srv% | phys% | cost ($) | wall (s) | off (B) | 対 DA (cost / in / wall) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `claude-sonnet-5-6` | `deepagents_default` | T/T | 3/3 | 6 | 0 | 317,795 | 218,103 | 99,678 | 2,630 (581) | 68.63% | 5.34% | `$0.478715` | 21.18 | 0 | 基準 |
| `claude-sonnet-5-6` | **`strata_v04_marathon`** | **T/T** | **3/3** | 3 | 0 | **18,554** | 8,979 | 8,750 | 2,446 (403) | 48.39% | 41.82% | **`$0.074671`** | **15.98** | 210,356 | **`-84.40%` / `-94.16%` / `-24.57%`** |
| `gpt-6.1-terra` | `deepagents_default` | T/T | 3/3 | 11 | 0 | 482,142 | 422,710 | 59,399 | 620 (0) | 87.67% | 87.54% | `$0.098517` | 32.15 | 0 | 基準 |
| `gpt-6.1-terra` | **`strata_v04_marathon`** | **T/T** | **3/3** | 10 | **3** | **26,608** | 18,677 | 7,901 | 1,544 (0) | 70.19% | 69.37% | **`$0.018560`** | **31.91** | 208,835 | **`-81.16%` / `-94.48%` / `-0.75%`** |
| `gpt-6-luna` | `deepagents_default` | F/F | 3/3 | 5 | 0 | 340,766 | 256,052 | 84,699 | 546 (0) | 75.14% | 75.06% | `$0.013422` | 13.60 | 0 | （※`missing:412`） |
| `gpt-6-luna` | `strata_v04_marathon` | F/F | **3/3** | 7 | **3** | 22,253 | 12,981 | 9,251 | 1,398 (0) | 58.33% | 58.62% | `$0.001987` | 21.90 | 213,863 | **`-85.20%` / `-93.47%` / `+60.98%`**（`missing:412,845,63`） |

### 実 API マルチエポック折畳の実証軌跡（`gpt-6.1-terra`、`folds_performed=3`）
- **Epoch 0**（calls `#0`–`#4`）: `in = 1,657 → 1,848 → 2,095 → 2,579 → 2,974`（ヒット `0.0% → 89.5% → 88.1% → 81.1% → 86.6%`）
- **Epoch 1**（calls `#5`–`#6`、Fold #1 直後）: `in = 2,482`（固定プレフィックス **`cr = 1,654`、`66.6%` 即時ヒット！**）→ `3,137`（`79.0%`）
- **Epoch 2**（calls `#7`–`#8`、Fold #2 直後）: `in = 3,072`（**`cr = 1,654`、`53.8%` 即時ヒット！**）→ `3,532`（`86.9%`）
- **Epoch 3**（call `#9`、Fold #3 直後）: `in = 3,232`（**`cr = 1,654`、`51.2%` 即時ヒット！**）、**チェックリスト `3/3` 完全保持・`unittest` 全件 PASS・HTTP 400 ゼロ！**

> [!NOTE]
> `claude-sonnet-5-6` の `deepagents_default` で `srv=68.63%` vs `phys=5.34%`（`+63.29 pp`）となった理由は、calls `#3`–`#5`（`98,925 → 99,465 → 99,680 tok`）で `AnthropicPromptCachingMiddleware` が巨大な `read_file` 応答末尾へ動的ブレークポイントを付与して `99.5%` / `99.8%` ヒットした一方、ローカル物理シミュレータがその動的ツール応答ブレークポイントを模倣していないためである。なお `strata_v04_marathon` 側の `sonnet` は 3 コールで完遂したため折畳未発火（`f=0`）だが、`P2` では Claude 5.6 実ランで `epoch_folds_applied=2` が HTTP 400 ゼロで動作している（§3）。

---

## 3. Campaign P2 — ブラウンフィールド `StrataMiddleware` 相互運用（10 ラン）

`create_deep_agent(model=..., tools=spec.tools, backend=backend, middleware=[StrataMiddleware(offload_threshold_bytes=2048)])` による 1 行ドロップイン導入を検証した。**登録フック不整合ゼロ、HTTP 400 ゼロ、Claude 5.6 実運用での `epoch_folds_applied=2` 通過を確認**した。

| WL | モデル | 系統 | S/N | c | f | in | cr | cw | out (reas) | srv% | cost ($) | wall (s) | off (B) | `mw.stats` 要約 / 対 vanilla |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| W2 | `gpt-6.1-terra` | `deepagents_vanilla` | T/T | 6 | 0 | 29,221 | 16,227 | 12,976 | 596 (0) | 55.53% | `$0.020029` | 16.38 | 0 | 基準 |
| W2 | `gpt-6.1-terra` | **`deepagents_strata_middleware`** | **T/T** | 11 | **2** | 48,723 | 38,567 | 10,123 | 561 (0) | 79.16% | **`$0.017420`** | 24.43 | 224,820 | **`-13.03%`** / emit `1,225 B` (`dp=6, insp=3, h=5`) |
| W2 | `gpt-6.1-terra` | **`strata_v04_native`** | **T/T** | 4 | 0 | 7,678 | 4,978 | 2,688 | 464 (0) | 64.83% | **`$0.005941`** | **10.73** | 248,907 | **`-70.34%`** vs vanilla |
| W2 | `gpt-6-luna` | `deepagents_vanilla` | T/T | 6 | 0 | 189,412 | 109,162 | 80,232 | 227 (0) | 57.63% | `$0.011236` | 9.73 | 0 | 基準 |
| W2 | `gpt-6-luna` | `deepagents_strata_middleware` | **F/F** | 11 | **3** | 57,065 | 33,476 | 23,556 | 742 (0) | 58.66% | `$0.003654` | 18.83 | 206,025 | `-67.48%`（`missing:42,16`）emit `617 B` (`dp=4, insp=5, h=1`) |
| W2 | `gpt-6-luna` | `strata_v04_native` | **F/F** | 5 | 0 | 11,655 | 8,257 | 3,383 | 788 (0) | 70.85% | `$0.000901` | 9.95 | 243,660 | `-91.98%`（`dh=3`, `missing:/v2/payments/charge,42,/v2/checkout/confirm,29`） |
| W2 | `claude-sonnet-5-6` | `deepagents_vanilla` | T/T | 3 | 0 | 25,093 | 9,760 | 15,325 | 693 (165) | 38.90% | `$0.070816` | 6.23 | 0 | 基準 |
| W2 | `claude-sonnet-5-6` | `deepagents_strata_middleware` | **T/T** | 6 | **2** | 56,664 | 26,639 | 30,011 | 1,644 (720) | 47.01% | **`$0.145235`** | 15.65 | 37,590 | **`+105.09%`** / emit `1,216 B` (`dp=1, insp=3, h=1`) |
| W1 | `claude-sonnet-5-6` | `deepagents_strata_middleware` | T/T | 5 | 0 | 38,585 | 29,126 | 9,447 | 1,140 (29) | 75.49% | `$0.061300` | 10.03 | 0 | 無干渉パススルー（`mw.stats` 全 0） |
| W1 | `gpt-6.1-terra` | `deepagents_strata_middleware` | F/T | 8 | 0 | 29,108 | 21,020 | 8,064 | 664 (0) | 72.21% | `$0.014475` | 18.60 | 0 | 無干渉パススルー（`mw.stats` 全 0） |

**正直な導入知見**:
- `terra` W2 では `StrataMiddleware` が 224,820 B を `1,225 B`（`99.46%` 圧縮）へオフロードし、コード無改造のまま `-13.03%` のコスト削減に成功した（ネイティブ `create_strata_agent` なら `-70.34%`）。
- 一方 **`claude-sonnet-5-6` W2** では、2 回の自動折畳がターン数を `3 → 6` へ増やしキャッシュ書込も倍増（`cw=30,011` vs `15,325`）させたため、コストが **`+105.09%`** に悪化した（ただし署名付き thinking での HTTP 400 は 0 件）。短期（`<10` ターン）の Claude ブラウンフィールド統合では `enable_epoch_folding=False` または高い折畳閾値を推奨する。
- `gpt-6-luna` W2 では本ランで `middleware`（`42`/`16` 欠落）と `native`（`dh=3` でも過集約）の両方が誤答した（先行 v0.3 `strata_v03` は正答）。小型モデルでの複数ターン jsonl 集計の揺らぎとして記録する。

---

## 4. Campaign P3 — 反復試行統計分散（`N=2/3`）& `subagent_max_output_tokens=640`（11 ラン）

**11/11（100%）`strict=True norm=True`** を達成。全 W5 サブエージェント呼び出しに `max_out_cap=640` がワイヤ到達し（`terra`: 各 10/12 calls、`luna`: 7–9/11–12 calls、`sonnet`: 各 10/12 calls）、最大単発サブエージェント出力は `344 tok` で途中切詰はゼロだった。

### 4.1 統計要約（`strata_react.physics.summarize_repeated_trials`、`MetricStats`）

> [!IMPORTANT]
> **クロストライアル・サーバーキャッシュ暖機の透明開示**: 同一プロンプトを連続実行した `t2`/`t3` ではプロバイダ側キャッシュが `t1` で暖機される（例: `terra` W5 `srv=84.64% → 90.56% → 92.18%`、`sonnet` W5 `83.53% → 90.24%`、`terra` W2 では P2 ランから引き継ぎ `80.29% → 81.42% → 82.38%`）。そのため、先行単発ベースライン（`v0.3`, `deepagents_fork`, `deepagents_isolated`）との比較では **コールド `t1` と `mean` の両方を並記**する。

| グループ（`strata_v04_native`） | n | 正答率 | `cost_usd` mean ± std (95% CI) | `wall_s` mean ± std | `in` mean ± std | `out` mean ± std (`sub` mean) | `srv%` mean ± std |
|---|---:|---:|---|---|---|---|---|
| `claude-sonnet-5-6` W5 | 2 | **100%** | `$0.109014 ± $0.013151` (±`$0.118155`) | `18.55 ± 0.16` | `90,931.5 ± 371.2` | `2,723.5 ± 96.9` (`1,529.5 ± 41.7`) | `86.89% ± 4.74%` |
| `gpt-6.1-terra` W5 | 3 | **100%** | `$0.015398 ± $0.002459` (±`$0.006107`) | `19.73 ± 0.24` | `49,265.0 ± 474.9` | `1,303.3 ± 32.9` (`954.7 ± 16.4`) | `89.12% ± 3.97%` |
| `gpt-6-luna` W5 | 3 | **100%** | `$0.001748 ± $0.000198` (±`$0.000491`) | `13.53 ± 0.81` | `49,585.7 ± 1,716.6` | `1,323.3 ± 176.4` (`774.0 ± 124.0`) | `89.61% ± 3.59%` |
| `gpt-6.1-terra` W2 | 3 | **100%** | `$0.004264 ± $0.000233` (±`$0.000578`) | `10.19 ± 0.71` | `7,726.0 ± 129.6` | `430.3 ± 26.4` (`0.0`) | `81.36% ± 1.05%` |

*(注: `claude-sonnet-5-6` W5 は `n=2, df=1` のため Student-$t_{0.975,1}=12.706$ により 95% CI 半幅が広く算出される。)*

### 4.2 W5 コールド `t1`・`mean` vs `v0.3` / `deepagents_fork` / `deepagents_isolated`

| モデル | 比較対象（基準値） | コールド `t1` 差分 (cost / in / out / wall) | `mean` 差分 (cost / in / out / wall) |
|---|---|---|---|
| `claude-sonnet-5-6` | v0.3 (`$0.149253` / `99,801` / `4,407` / `28.52s`) | **`-20.73%` / `-9.15%` / `-39.75%` / `-35.37%`** | `-26.96%` / `-8.89%` / `-38.20%` / `-34.96%` |
| `claude-sonnet-5-6` | **`deepagents_fork`** (`$0.151082` / `113,215` / `3,289` / `19.53s`) | **`-21.69%` / `-19.91%` / `-19.28%` / `-5.63%`** | **`-27.84%` / `-19.68%` / `-17.19%` / `-5.04%`** |
| `claude-sonnet-5-6` | `deepagents_isolated` (`$0.172229` / `67,411` / `3,268` / `20.27s`) | `-31.30%` / `+34.50%` / `-18.76%` / `-9.05%` | `-36.70%` / `+34.89%` / `-16.66%` / `-8.47%` |
| `gpt-6.1-terra` | v0.3 (`$0.021041` / `51,074` / `1,319` / `21.13s`) | `-13.84%` / `-3.93%` / `+0.68%` / `-5.39%` | `-26.82%` / `-3.54%` / `-1.19%` / `-6.63%` |
| `gpt-6.1-terra` | `deepagents_fork` (`$0.021558` / `71,024` / `871` / `21.13s`) | **`-15.91%` / `-30.92%` / `+52.47%` / `-5.39%`** | `-28.57%` / `-30.64%` / `+49.64%` / `-6.63%` |
| `gpt-6.1-terra` | `deepagents_isolated` (`$0.060764` / `50,290` / `6,007` / `47.60s`) | **`-70.17%` / `-2.43%` / `-77.89%` / `-58.00%`** | `-74.66%` / `-2.04%` / `-78.30%` / `-58.55%` |
| `gpt-6-luna` | v0.3 (`$0.002132` / `55,761` / `1,600` / `14.41s`) | `-9.38%` / `-10.92%` / `-22.50%` / `-12.53%` | `-18.01%` / `-11.07%` / `-17.29%` / `-6.14%` |
| `gpt-6-luna` | `deepagents_fork` (`$0.002329` / `76,820` / `571` / `21.97s`) | **`-17.05%` / `-35.34%` / `+117.16%` / `-42.62%`** | `-24.95%` / `-35.45%` / `+131.76%` / `-38.43%` |
| `gpt-6-luna` | `deepagents_isolated` (`$0.002731` / `35,456` / `597` / `10.73s`) | `-29.26%` / `+40.09%` / `+107.71%` / `+17.53%` | `-35.99%` / `+39.85%` / `+121.66%` / `+26.11%` |

**画期的到達点**: v0.4 の `LEAF_SUBAGENT_TIER1_5_CONTRACT` + `subagent_max_output_tokens=640` により、**`claude-sonnet-5-6` W5 はコールド `t1` 単体で `deepagents_fork` をコスト（`-21.69%`）・入力（`-19.91%`）・出力（`-19.28%`）・wall-clock（`-5.63%`）の全 4 指標で同時撃破**した。`terra` と `luna` は依然出力トークンが `fork` 比で高い（`+52.47%` / `+117.16%`）ものの、コスト・入力・wall-clock の 3 指標すべてで `fork` を下回った。

---

## 5. Campaign P4 — 耐障害ヘッジキャンセル・小型モデル自己修復・GPT-6 `/v1/responses`（9 ラン）

### 5.1 P4a: 実障害注入 `hedge_group` キャンセル（3 ラン、`primary` `9.0s` 遅延 vs `replica` `0.05s`）

```mermaid
flowchart LR
  Root["root (gpt-6.1-terra): delegate_wave"] --> R["replica_probe (0.05s) -> WIN"]
  Root --> P["primary_probe (9.0s stall) -> CANCELLED at 3.002s"]
  R --> Done["wall = 8.43s (vs unhedged 12.80s, -34.20%)"]
```

| モデル | 系統 | S/N | c | `hdg_c` | `cap` | in | cr | out (reas) | srv% | cost ($) | wall (s) | 実テレメトリイベント |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gpt-6.1-terra` | **`strata_v04_hedged`** | **T/T** | 5 | **1** | 3 | 7,900 | 5,688 | 353 (0) | 72.00% | `$0.004811` | **`8.43`** | `replica` 完了 `0.05s` / **`primary` キャンセル `3.002s`** |
| `gpt-6.1-terra` | `strata_v04_unhedged_primary` | T/T | 2 | 0 | 0 | 2,744 | 2,494 | 113 (0) | 90.89% | `$0.001001` | `12.80` | `primary` 完了 `9.01s`（暖機済みキャッシュ再利用） |
| `claude-haiku-5-5` | `strata_v04_hedged` | T/T | 8 | 1 | 5 | 26,940 | 19,737 | 2,605 (596) | 73.26% | `$0.023903` | `18.67` | `replica`×2（`0.051s`）+ `primary`×2（`9.016s`/`9.014s`） |

`gpt-6.1-terra` では `replica_probe` が即勝利し、`primary_probe` の実行中 `asyncio.Task` を **`3.002s` 地点で実キャンセル**（`cancelled_by_hedge_winner:replica_probe`）して wall-clock を **`12.80s → 8.43s`（`-34.20%`, `4.38s` 短縮）** へ圧縮した。一方 `claude-haiku-5-5` では Turn 1 で子サブエージェントが `delegate_wave` を試み（`allow_nested_delegation=False` で安全遮断）、その後 `primary`/`replica` 両方を呼んだため `primary_probe` が勝者となった（`hdg_c=1` だが遅延回避は不完全）。

### 5.2 P4b: 小型モデル自己修復再テスト（4 ラン、vs v0.3）

| モデル | WL | v0.3 (S/N, cost) | **v0.4 (S/N, cost)** | c | eag / bh / dh / ref_h / err_h | in | out (reas) | wall (s) | off (B) | 判定 / 備考 |
|---|---|---|---|---:|---|---:|---:|---:|---:|---|
| `openai/gpt-4.1-mini` | W1 | F/F (`$0.003100`) | **`T/T` (`$0.005529`)** | 7 | `14 / 10 / 0 / 0 / 0` | 23,690 | 1,061 (0) | 18.42 | 3,895 | **初突破（v0.1〜v0.3 全敗から回復）** |
| `openai/gpt-4.1-mini` | W4 | F/F (`$0.005601`) | `F/F` (`$0.002826`) | 2 | `1 / 0 / 0 / 0 / 0` | 6,597 | 645 (0) | 8.31 | 631 | 残課題（`missing:31000,APPROVE_PRIORITY_CREDIT`） |
| `qwen/qwen3.6-flash` | W1 | F/T (`$0.008136`) | **`T/T` (`$0.009441`)** | 7 | `6 / 2 / 0 / 0 / 0` | 37,669 | 2,114 (826) | 21.97 | 10,887 | **strict 昇格** |
| `qwen/qwen3.6-flash` | W4 | F/T (`$0.002939`) | `F/T` (`$0.003074`) | 2 | `1 / 0 / 0 / 0 / 0` | 7,402 | 1,499 (818) | 13.85 | 491 | 安定維持（`norm=True`） |

`openai/gpt-4.1-mini` W1 が v0.4 の仮想パス正規化＋あいまいサジェストにより **`F/F → S=T N=T`** へ突破した（`bh=10` は依然 1 ノード EAG 多発を示唆）。`openai/gpt-4.1-mini` W4 は `99.94`, `0.42`, `RES-7741-OK` を正しく取得したものの、請求書合計算出をパラメータ不足と判断して見送ったため `dh`/`ref_h` 発火前に終了した。

### 5.3 P4c: GPT-6 `/v1/responses`（`reasoning_effort="low"`）vs `/v1/chat/completions`（W1、2 ラン）

| モデル | API / 系統 | S/N | c | in | cr | srv% | phys% | Δ(pp) | out (reas) | cost ($) | wall (s) | 対 v0.3 chat (cost / in / wall) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `gpt-6.1-terra` | `/v1/chat/completions` (v0.3) | F/T | 9 | 24,358 | 15,562 | 63.89% | 61.96% | +1.93 | 1,183 (0) | `$0.017681` | 23.28 | 基準（自律 `delegate_wave`） |
| `gpt-6.1-terra` | **`/v1/responses` (`low`)** | **F/T** | **4** | **11,056** | 6,851 | 61.97% | 60.68% | **+1.29** | 555 (**8**) | **`$0.008371`** | **16.10** | **`-52.66%` / `-54.61%` / `-30.85%`** |
| `gpt-6-luna` | `/v1/chat/completions` (v0.3) | F/T | 5 | 16,412 | 11,873 | 72.34% | 70.42% | +1.92 | 815 (0) | `$0.001093` | 12.88 | 基準 |
| `gpt-6-luna` | **`/v1/responses` (`low`)** | **F/T** | **4** | **11,552** | 7,301 | 63.20% | 62.31% | **+0.89** | 545 (0) | **`$0.000877`** | **7.89** | **`-19.76%` / `-29.61%` / `-38.74%`** |

`LiveDirectOpenAIResponsesChatModel` は初回からエラーゼロで機能し、ツールスキーマバイト長は完全不変（`2,162 → 2,162 B`）、物理シミュレータ誤差は `+1.29 pp`（`terra`）/ `+0.89 pp`（`luna`）と極めて精密だった（いずれも `17,000` カンマ表記差のみ `strict=False, norm=True`）。

---

## 6. Out-of-Sample `anthropic_sonnet_5_6_calibrated`（`1.5991×`）再検証（v0.4 新規 7 ラン）

| キャンペーン / WL / 系統 | `srv_in` | `phys_in` | `srv / phys` | `cal_in` | `srv / cal` | `srv%` | `cal%` |
|---|---:|---:|---:|---:|---:|---:|---:|
| P1 / P1 / `deepagents_default` | 317,795 | 214,528 | `1.4814×` | 343,051 | `0.9264×` | 68.63% | 5.34% |
| P1 / P1 / `strata_v04_marathon` | 18,554 | 12,954 | `1.4323×` | 20,715 | `0.8957×` | 48.39% | 41.82% |
| P2 / W2 / `deepagents_vanilla` | 25,093 | 16,367 | `1.5331×` | 26,173 | `0.9587×` | 38.90% | 28.82% |
| P2 / W2 / `deepagents_strata_middleware` | 56,664 | 38,388 | `1.4761×` | 61,386 | `0.9231×` | 47.01% | 36.57% |
| P2 / W1 / `deepagents_strata_middleware` | 38,585 | 25,573 | `1.5088×` | 40,893 | `0.9436×` | 75.49% | 46.21% |
| P3 / W5 / `strata_v04_native` (t1) | 90,669 | 51,650 | `1.7555×` | 82,594 | `1.0978×` | 83.53% | 79.22% |
| P3 / W5 / `strata_v04_native` (t2) | 91,194 | 52,733 | `1.7294×` | 84,324 | `1.0815×` | 90.24% | 77.80% |
| **平均 / MAE%** | — | — | **`1.5595×` (MAE `55.95%`)** | — | **`0.9753×` (MAE `7.60%`)** | — | — |

---

## 7. 残存課題・限界・プロダクション推奨事項

1. **推奨デプロイ構成**:
   - **新規構築（Greenfield）**: `create_strata_agent(...)` デフォルト設定（`subagent_max_output_tokens=640`, `allow_nested_delegation=False`, `min_tier2_tokens_for_auto_fold=4500`）を推奨。W5 で `sonnet` は `deepagents_fork` を全 4 指標で上回り、P1 長期マラソンでは `DA` 比 **`-81.16%`〜`-84.40%`** を達成した。
   - **既存 `deepagents` 導入（Brownfield）**: `StrataMiddleware()` はフック互換性・Thinking 安全性ともに完全実証済み。ただし **10 ターン未満の短期 Claude 5.6 ワークロード** では折畳頻発（`+105.09%`）を避けるため `enable_epoch_folding=False` または高閾値を推奨。
   - **GPT-6 推論**: `/v1/responses`（`reasoning_effort="low"`）が `/v1/chat/completions`（`none`）比で大幅高速・低コスト化（W1 `-19.76%`〜`-52.66%`）。
2. **誠実に残存する限界**:
   - `openai/gpt-4.1-mini` W4（`S=F N=F`）、`gpt-6-luna` の P1（`S=F`、`checklist=3/3` だがログ集計誤り）および P2 W2（`middleware`/`native` 双方 `S=F`）。
   - `P3` の `t2`/`t3` におけるクロストライアル・サーバーキャッシュ暖機（本レポートでは `cold t1` を分離評価）。
   - `claude-haiku-5-5` P4a のリーフ契約違反（子による `delegate_wave` 試行は安全遮断されたが `primary`/`replica` 両方呼び出し遅延回避が不完全）。
   - `W5` における `gpt-6.1-terra`/`gpt-6-luna` の出力トークンは依然 `deepagents_fork` を上回る（ただし総コスト・wall-clock は全モデルで勝利）。
   - `P1` `deepagents_default` `claude-sonnet-5-6` の `phys=5.34%` vs `srv=68.63%`（動的ツール応答ブレークポイント差）。

---

*検証済み整合性*: 先行 Wave 1 pytest **93/93 通過**、`live_v04_comparison.csv` ↔ `live_v04_summary.json` **36/36 完全一致**、自動突合スクリプト **438/438 アサーション一致（0 数値ミスマッチ）**、シークレット漏洩スキャン **0 件**（対象: `live_models.py`, `run_v04_production_suite.py`, `live_v04_summary.json`, `live_v04_comparison.csv`, `docs/09_strata_v04_production_validation_report.md`）。
