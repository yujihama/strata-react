# STRATA-ReAct (`v0.4.0`)

**STRATA-ReAct** は、LangChain [`deepagents==0.7.56`](docs/01_deepagents_forensics_and_literature.md) および ReAct 系エージェントの **5 大構造的ボトルネック**（観測値の値渡し $O(T^2)$ 肥大化、1-hop 逐次遅延、ツールスキーマ肥大化 vs. byte-0 KV キャッシュ破棄、鋸歯状要約クリフ、コールドキャッシュ・散文媒介 SubAgent）を、**追加学習ゼロ（training-free）のハーネス層設計**で同時に解消する Python ライブラリである。

- **バージョン**: `strata-react 0.4.0`（`__version__ = "0.4.0"`）
- **対応環境**: Python `>=3.13,<3.14`（検証環境: CPython `3.13.12` / Windows）、`deepagents==0.7.56`、`langchain==1.7.1`、`langchain-core==1.9.6`、`langgraph==1.3.6`、`tiktoken==0.14.0`
- **累計実運用検証**: **124 ライブ API ラン / 総費用推計 `$3.715423`**（v0.1: 32 ラン / `$1.427976`、v0.2: 35 ラン / `$0.465563`、v0.3: 21 ラン / `$0.442916`、v0.4: 36 ラン / `$1.378968`）

## W5 全体の評価

4役で障害調査、修正、検証、報告を行う課題を実 API で測定しました。Terra の平均所要時間は通常実行で 21.13 秒、依存が満たされた時点での実行と定型報告の組み合わせで 13.41 秒、さらに先行検証を加えると 14.39 秒でした。各条件は同一課題で4回ずつ測定しています。

[全体評価と制約](whole/REPORT.md) · [実測値](whole/TABLES.md) · [再現手順](whole/METHODS.md) · [タイムラインの HTML](whole/Timeline.html)

## はじめに

Python 3.13 と uv を使います。以下のテストと保存済みデータの照合に API キーは不要です。

~~~sh
uv sync --frozen
uv run --frozen python -m pytest -q tests lab/test_safety.py whole/test_whole.py
uv run --frozen python check.py
uv run --frozen python -m whole.analyze --complete
~~~

- [ライブラリ](src/strata_react/) と [既存の評価資料](docs/) は v0.4 を基にしたスナップショットです。
- [投機実行の研究](REPORT.md) は [実験用コード](lab/) と [集計表](results/summary.csv) を含みます。ライブラリで自動的には有効になりません。
- 実 API のベンチマークは料金が発生します。利用するプロバイダーのキーだけを環境変数に設定してください。保存済み結果の上書きを避けるため、再測定には別の作業コピーを使ってください。

---

## 1. 4 本柱のアーキテクチャと固定 3-Tool `KernelABI`

1. **Pillar I — Symbolic Handle Store + Zero-Token Data-Plane & EAG (`handles.py`, `eag.py`)**
   - 大容量ツール出力を SHA-256 重複排除付き `$hN` レジスタ（および `BackendProtocol` 任意永続化）へ退避し、Control Plane にはコンパクトな `HandleDigest`（構造サマリ + 短いプレビュー）のみ返す。
   - 純 Python のゼロトークン演算子 7 種（`dp.filter_lines`, `dp.slice`, `dp.json_select`, `dp.regex_extract`, `dp.aggregate`, `dp.join`, `dp.diff`）を提供。
   - `EAGExecutor` が `$node_id` / `$node_id.<attr>` / `$hN` 参照から DAG 依存関係を自動推論し、独立ノードを `asyncio` で並列実行。`EpistemicGuard`（`abort_branch` / `abort_all`）、`speculative=True` ヘッジング並列キャンセル、クロス波ラベルエイリアス解決（`$n2 -> $h2`）、`<1KB` スキーマ・エラー・未解決 `$ref` 診断を備える。
2. **Pillar II — Constant-Prefix 3-Tool `KernelABI` (`abi.py`)**
   - 登録ツールが 0 本・5 本・50 本であっても、wire 先頭（byte-0）のツール JSON スキーマを**完全バイト不変**な 3 ツールに固定する:
     - `execute_eag(nodes, goal_note="", fold_epoch_on_success=False, completed_subgoal="")`
     - `inspect_handle(handle_id, query="", start=0, limit=30)`
     - `delegate_wave(tasks, synthesis_mode="handles")`
   - 実測不変値（`KernelABI.serialized_tools_json()`）: **`2,162 B` / `455` `cl100k_base` tok / `468` `o200k_base` tok / `sha256=7c7acbeb8013...`**（`7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`）。
   - 全ツール索引は不変 `Tier 0` の制約保持マイクロ・シグネチャに置き、詳細 JSON スキーマは `$h_tool_catalog` としてオンデマンド参照する。進捗追跡は `execute_eag` の `goal_note` / `completed_subgoal` に相乗りさせ、Todo 更新の追加ターンをゼロ化する。
3. **Pillar III — Radix-Invariant Stratified Context & Epoch Folding (`epochs.py`)**
   - 4 層プレフィックス構成（`Tier 0`: 不変 Constitution + ツール索引 / Pinned 元課題、`Tier 1`: append-only 不変 `EpochCheckpoint` テープ、`Tier 1.5`: 遅延注入ロールカプセル、`Tier 2`: 作業エポック）。
   - 閉形式の最適停止条件（`physics.should_fold_epoch`）で `Tier 2` を折り畳む際も過去の `Tier 0 + Tier 1` ブロックを 1 バイトも変更せず、`strip_bound_reasoning_blocks` により Anthropic 署名付き `thinking` / `redacted_thinking` を安全処理する。
4. **Pillar IV — Prefix-Coherent Fork-Join Subagents (`swarm_runtime.py`) & Brownfield `StrataMiddleware` (`middleware.py`)**
   - `PrefixCoherentSubagentPool` が `[Tier 0 + Pinned 元課題 + Tier 1]` を親とバイト完全共有したまま、`depends_on` による Sub-Wave DAG、Tier 1.5 葉ワーカー契約（単一行 JSON エンベロープ返却）、`subagent_max_output_tokens=640`（`KernelABI` スキーマ非変更で `run_config["configurable"]` 経由注入）、および `hedge_group` 実キャンセルを提供する。
   - 既存の `deepagents.create_deep_agent(...)` アプリ向けには、1 行で導入できる `StrataMiddleware(AgentMiddleware, BackendConsumer)` を同梱する。

---

## 2. クイックスタート

### 2.1 Greenfield（新規構築）: `create_strata_agent(...)`

[`src/strata_react/agent.py`](src/strata_react/agent.py) の `create_strata_agent` は `deepagents.create_deep_agent` と同様に LangGraph `CompiledStateGraph` を返す。

```python
from deepagents.backends import FilesystemBackend
from langchain_anthropic import ChatAnthropic
from strata_react import create_strata_agent

# 注意: Claude 5.5/5.6 および GPT-6 系には temperature を渡さないこと
model = ChatAnthropic(model_name="claude-sonnet-5-6")
backend = FilesystemBackend(root_dir="./workspace", virtual_mode=True)

agent = create_strata_agent(
    model=model,
    tools=[],  # 任意のドメイン / MCP ツールを追加しても wire 先頭 3-Tool ABI は 2,162 B 不変
    system_prompt="You are a concise incident investigation agent.",
    project_digest="8-service monorepo; run tests via unittest.",
    backend=backend,
    max_turns=40,
    fold_expected_remaining_turns=6,
    include_cache_control=True,
    enable_handles=True,
    enable_eag=True,
    enable_constant_abi=True,
    enable_epoch_folding=True,
    enable_prefix_subagents=True,
    enable_fast_path=True,
    inline_threshold_bytes=2048,
    wave_inline_budget_bytes=12288,
    pin_tier2_tail=True,
    pin_initial_human_message=True,
    min_tier2_tokens_for_auto_fold=4500,
    min_turns_between_folds=4,
    keep_tail_on_auto_fold=True,
    subagent_max_output_tokens=640,
    allow_nested_delegation=False,
)

result = await agent.ainvoke({"messages": [("user", "Diagnose the 5xx spike in logs.")]})
```

### 2.2 Brownfield（既存 `deepagents` へ 1 行移行）: `StrataMiddleware`

[`src/strata_react/middleware.py`](src/strata_react/middleware.py) の `StrataMiddleware` は `BackendConsumer` を実装しており、`create_deep_agent` が自動でバックエンドをバインドする。既存ツール・サブエージェント・承認フローを壊さずに大容量出力オフロード、`strata_dp_dag` / `inspect_handle`、および署名付き Thinking 対応 Epoch Folding を追加できる。

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from strata_react import StrataMiddleware

mw = StrataMiddleware(
    offload_threshold_bytes=2048,
    preview_chars=280,
    enable_data_plane_tools=True,
    enable_epoch_folding=True,  # 10 ターン未満の短期 Claude 5.6 タスクでは False 推奨（§4 参照）
    min_tier2_tokens_for_auto_fold=4500,
    min_turns_between_folds=4,
    keep_tail_messages=6,
    encoding_name="cl100k_base",
    offload_subagent_outputs=False,
)

agent = create_deep_agent(
    model="openai:gpt-6.1-terra",  # または初期化済み BaseChatModel
    backend=FilesystemBackend(root_dir="./workspace", virtual_mode=True),
    middleware=[mw],
)

result = await agent.ainvoke({"messages": [("user", "Analyze the 200KB incident log.")]})
print(mw.stats)
# {'offloaded_tool_calls': ..., 'raw_bytes_offloaded': ..., 'replacement_bytes_emitted': ...,
#  'dp_dag_calls': ..., 'inspect_calls': ..., 'epoch_folds_applied': ..., 'handles_stored': ...}
```

---

## 3. 実証ハイライト（STRATA-ReAct v0.4 — 36 ライブ API ラン）

出典: [`benchmarks/results/live_v04_summary.json`](benchmarks/results/live_v04_summary.json)（36/36 ラン、**実行エラー 0 件・HTTP 400 0 件・Anthropic ワークアラウンド完全ゼロ**、推定費用 **`$1.378968`**、総合正答率 `strict 27/36` / `norm 31/36`）。

| キャンペーン | 検証対象 / 比較条件 | 実測ハイライト |
|---|---|---|
| **P1 長期マラソン**<br>(`210.3 KB`, 8 svc, 2-file patch + unittest, 3 早期チェックリスト) | `strata_v04_marathon`（`min_tier2_tokens_for_auto_fold=1400, min_turns_between_folds=2` 明示設定）vs `deepagents_default` | ・`claude-sonnet-5-6`: **`$0.074671` vs `$0.478715`（`-84.40%` cost / `-94.16%` in / `-24.57%` wall）**、`S=T`, `chk=3/3`, `folds=0`<br>・`gpt-6.1-terra`: **`$0.018560` vs `$0.098517`（`-81.16%` cost / `-94.48%` in）**、`S=T`, **`folds=3`**, `chk=3/3`<br>・`gpt-6-luna`: `$0.001987` vs `$0.013422`（**`folds=3`**, `chk=3/3`, 両者集計 `S=F`） |
| **P2 `StrataMiddleware`**<br>(`create_deep_agent` 1 行導入) | `deepagents_strata_middleware` vs `deepagents_vanilla`（`W2`） | ・`gpt-6.1-terra`: `S=T`, **`$0.017420` vs `$0.020029`（`-13.03%`）**, `224,820 B -> 1,225 B`, `dp=6, insp=3, folds=2`（native は `$0.005941`, `-70.34%`）<br>・`claude-sonnet-5-6`（**正直開示**）: `S=T`, `folds=2`, HTTP 400 ゼロだが **`$0.145235` vs `$0.070816`（`+105.09%`）**（短期ターン倍増＋キャッシュ書込増）<br>・`gpt-6-luna`: `$0.003654` vs `$0.011236`（`-67.48%`、ただし本ランは `mw`/`native` 双方 `S=F`） |
| **P3 反復統計 (`N=2/3`) & W5 `cap=640`** | `strata_v04_native`（**11/11 strict**）の **cold `t1`** vs `deepagents_fork` | ・`claude-sonnet-5-6` cold `t1`: **`$0.118313`（`-21.69%`）, `in=90,669`（`-19.91%`）, `out=2,655`（`-19.28%`）, `wall=18.43s`（`-5.63%`）— 全 4 指標勝利**（`mean n=2: $0.109014 ± $0.013151`）<br>・`gpt-6.1-terra` cold `t1`: **`$0.018128`（`-15.91%`）, `in -30.92%`, `wall -5.39%`**, `out +52.47%`（`mean n=3: $0.015398 ± $0.002459`）<br>・`gpt-6-luna` cold `t1`: **`$0.001932`（`-17.05%`）, `in -35.34%`, `wall -42.62%`**, `out +117.16%`（`mean n=3: $0.001748 ± $0.000198`） |
| **P4a `hedge_group` 実キャンセル** | `primary` `9.0s` 遅延 vs `replica` `0.05s` | ・`gpt-6.1-terra`: `replica_probe` 勝利、**`primary_probe` を `3.002s` で実キャンセル**（`cancelled_by_hedge_winner:replica_probe`）、**`wall 8.43s` vs unhedged `12.80s`（`-34.20%`）**<br>・`claude-haiku-5-5`: `S=T`, `hdg_c=1`, `18.67s` |
| **P4b 小型モデル自己修復** | 仮想パス正規化・曖昧候補・`<1KB` 診断 | ・`openai/gpt-4.1-mini` W1: **`S=T N=T`（`$0.005529`）へ初突破**（v0.1〜v0.3 全敗から回復）<br>・`qwen/qwen3.6-flash` W1: **`S=T N=T`（`$0.009441`）**<br>・`qwen/qwen3.6-flash` W4: `S=F N=T`（`$0.003074`）、`openai/gpt-4.1-mini` W4: `S=F N=F`（`$0.002826`） |
| **P4c GPT-6 `/v1/responses`** | `reasoning_effort="low"` vs v0.3 `/v1/chat/completions` (`W1`) | ・`gpt-6.1-terra`: **`$0.008371`（`-52.66%`）, `in -54.61%`, `wall 16.10s`（`-30.85%`）**, `reas=8`, `N=T`, `schema 2,162->2,162 B`<br>・`gpt-6-luna`: **`$0.000877`（`-19.76%`）, `in -29.61%`, `wall 7.89s`（`-38.74%`）**, `reas=0`, `N=T`, `schema 2,162->2,162 B` |

---

## 4. 実践 6 モデル・ルーティング指針

| モデル | 推奨用途 | 導入構成と注意点 |
|---|---|---|
| **`claude-sonnet-5-6`** | 複雑なリポジトリ改修、高不確実性タスク、並列協調（Greenfield 既定推奨） | W5 で `deepagents_fork` に全 4 指標勝利、P1 長期タスク `-84.40%`。`temperature` 指定禁止。 |
| **`gpt-6.1-terra`** | コスパ主力（大規模ログ + 並列 Sub-Wave + 長期折畳） | 20× キャッシュ割引と高自律性（P1 `folds=3`・P4a `-34.20%`・P4c `-52.66%`）。`temperature` 指定禁止。 |
| **`gpt-6-luna`** | 高スループット・超低コスト並列ワーカー、定型オーケストレーション | W5 コールド `t1` `$0.001932`（`-17.05%` vs `fork`）、P4c `$0.000877`。複雑集計では上位モデルと併用推奨。 |
| **`claude-haiku-5-5`** | 高速ルータ、50 ツール級分類、短周期 EAG | v0.3 W4 `-50.14%`。P4a では子が再帰委譲を試みた後（安全遮断済み）に両エンドポイントを呼ぶ挙動を観測。 |
| **`qwen/qwen3.6-flash`** | オープンウェイト／非キャッシュ環境の低コスト実行 | Pass-by-Reference と固定 ABI の純入力削減が有効（P4b W1 `S=T`・W4 `N=T`）。 |
| **`openai/gpt-4.1-mini`** | 単純ログ抽出（W2 型）・軽量ファイル調査（W1 は v0.4 で回復） | 複雑 JSON 結合（W4）は依然 `S=F N=F` のため本番では `gpt-6-luna` への置換を推奨。 |

---

## 5. 正直な制限事項とデプロイ時の注意点

- **モデル固有パラメータ制約**: Claude 5.5/5.6 および OpenAI GPT-6 系に `temperature` を渡さないこと。Direct OpenAI の GPT-6 を `/v1/chat/completions` でツール呼び出しする場合は `reasoning_effort="none"` が必要であり、推論を併用したい場合は `/v1/responses`（`reasoning_effort="low"` 等）を使用する（[`benchmarks/live_models.py`](benchmarks/live_models.py)）。
- **短期 Claude ブラウンフィールド統合**: `StrataMiddleware` の `min_tier2_tokens_for_auto_fold`（既定 `4500`）は長期セッション向けである。10 ターン未満の短期 `claude-sonnet-5-6` ログ解析では折畳がターン数・書込コストを増やす場合がある（P2 W2 で **`+105.09%`**）ため、`enable_epoch_folding=False` または高い閾値へ調整すること。
- **残存する小型モデル・集計の揺らぎ**: `openai/gpt-4.1-mini` の W4（請求書合計算出を見送り `S=F N=F`）、`gpt-6-luna` の P1（`chk=3/3` だがログ集計 `S=F`）および P2 W2（`mw`/`native` 双方 `S=F`）が残る。
- **P3 連続試行のキャッシュ暖機**: 同一プロンプトの `t2`/`t3` ではプロバイダ側キャッシュが暖機されるため、先行単発ベースラインとの比較は `cold t1` を基準に解釈すること。
- **シークレット管理**: ライブ実行スクリプトは `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` / `OPENROUTER_API_KEY` をメモリ内のみへ読み込み、ログや結果ファイルへ一切出力しない。

---

## 6. テスト実行

```powershell
# 全ユニット・統合テスト（Wave 1 実測: 93 passed）
.\.venv\Scripts\python.exe -m pytest -v

# 個別テストモジュール
.\.venv\Scripts\python.exe -m pytest tests/test_physics.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_handles_and_eag.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_abi_and_epochs.py -v
.\.venv\Scripts\python.exe -m pytest tests/test_multi_agent_and_integration.py -v
```

> Windows 環境で `uv` が未承認の `.pyd` を拾わないよう、`pyproject.toml` では `requires-python = ">=3.13,<3.14"`・`uuid-utils==0.15.0`・`regex==2026.5.9` を固定している。テストは `.venv\Scripts\python.exe` から直接実行する。

---

## 7. ドキュメント索引

| 文書 | 内容 |
|---|---|
| [`docs/01_deepagents_forensics_and_literature.md`](docs/01_deepagents_forensics_and_literature.md) | `deepagents==0.7.56` ソースコード・フォレンジクスと 2022–2026 先行研究サーベイ |
| [`docs/02_theoretical_framework_and_math.md`](docs/02_theoretical_framework_and_math.md) | STRATA-ReAct 理論的枠組みと数理モデル（最適停止定理・Epistemic Horizon） |
| [`docs/03_architecture_and_empirical_report.md`](docs/03_architecture_and_empirical_report.md) | アーキテクチャ設計と実測評価ホワイトペーパー（オフライン 36 ラン） |
| [`docs/04_live_llm_empirical_report.md`](docs/04_live_llm_empirical_report.md) | 実運用 LLM API 実証評価レポート（Phase 2 / 32 ラン） |
| [`docs/05_strata_v02_and_gpt6_report.md`](docs/05_strata_v02_and_gpt6_report.md) | v0.2 コア強化・Direct OpenAI GPT-6 実証評価レポート（Phase B / 35 ラン） |
| [`docs/06_v03_issue_audit_and_design.md`](docs/06_v03_issue_audit_and_design.md) | v0.3 課題監査・根本原因分析・設計仕様書 |
| [`docs/07_strata_v03_empirical_report.md`](docs/07_strata_v03_empirical_report.md) | v0.3 実運用 6 モデル実証レポート（第 3 次検証 / 21 ラン） |
| [`docs/08_v04_production_readiness_design.md`](docs/08_v04_production_readiness_design.md) | v0.4 本番投入設計・統計検証プロトコル（P1–P4・Greenfield/Brownfield） |
| [`docs/09_strata_v04_production_validation_report.md`](docs/09_strata_v04_production_validation_report.md) | v0.4 プロダクション実証レポート（P1–P4 / 36 ラン・累計 124 ラン） |
