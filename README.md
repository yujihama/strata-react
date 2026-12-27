# STRATA-ReAct (`v0.5.0`)

**STRATA-ReAct** は、LangChain [`deepagents==0.7.56`](docs/01_deepagents_forensics_and_literature.md) および ReAct 系エージェントの **5 大構造的ボトルネック**（観測値の値渡し $O(T^2)$ 肥大化、1-hop 逐次遅延、ツールスキーマ肥大化 vs. byte-0 KV キャッシュ破棄、鋸歯状要約クリフ、コールドキャッシュ・散文媒介 SubAgent）を、**追加学習ゼロ（training-free）のハーネス層設計**で同時に解消する Python ライブラリである。

- **バージョン**: `strata-react 0.5.0`（`__version__ = "0.5.0"`）
- **対応環境**: Python `>=3.13,<3.14`（検証環境: CPython `3.13.12` / Windows）、`deepagents==0.7.56`、`langchain==1.7.1`、`langchain-core==1.9.6`、`langgraph==1.3.6`、`tiktoken==0.14.0`
- **テスト状況**: **`155 passed in 6.10s`**（`pytest -q tests`）
- **累計実運用検証**: **`286` アクティブライブラン / ログに基づく費用推計 `$6.524610`**（`294` ラン incl. Phase 3 差替再実行 8 件; `~$6.54–$6.55` est. incl. Track 4 中断 Haiku 1 件）
  - v0.1: 32 ラン / `$1.427976` · v0.2: 35 ラン / `$0.465563` · v0.3: 21 ラン / `$0.442916` · v0.4: 36 ラン / `$1.378968`（小計 124 ラン / `$3.715423`）
  - v0.5 Phase 1（4 トラック）: 138 ログ記録ラン / `$1.791599`（+ 中断 Haiku 推定 `~$0.020–$0.025`）
  - v0.5 Phase 3（統合本番ベンチ V5-1〜V5-5）: 24 アクティブラン / `$0.856468` + 差替再実行 `$0.161120` = **`$1.017588`**（厳密合格 15/24 件、HTTP 400 ゼロ）

## はじめに

Python 3.13 と uv を使います。ライブラリのテストと保存済み結果の照合には API キーは不要です。

~~~sh
uv sync --frozen
uv run --frozen python -m pytest -q tests lab/test_safety.py whole/test_whole.py
uv run --frozen python verify_v05.py
~~~

- [統合評価](docs/10_strata_v05_challenging_experiments_and_generalization.md) の24件には対照条件と失敗例を含みます。各条件の試行数が少なく、全業務での高速化を保証するものではありません。
- [4つの先行実験](experiments_v05/audit/PHASE1_AUDIT_SUMMARY.md) は統合前の記録です。公開版では応答の抜粋や端末固有のパスを除きました。[元のハッシュ](experiments_v05/source-hashes.json) と [公開版のハッシュ](snapshot_v05.json) を区別しています。先行実験の監査で使った51ファイルには未公開ファイルや変更前のソースも含むため、現在の構成では当時の全件一致を再現できません。
- 実 API の再測定は有料です。必要なキーだけを環境変数で指定し、保存済み結果の上書きを避けるため別の作業コピーを使ってください。
- [投機実行の研究](REPORT.md) と W5 は v0.4 時点の記録です。旧版の照合と再実行には次の固定コミットを使います。Git 履歴を含むリポジトリから別ディレクトリへ複製してください。

~~~sh
git clone --no-hardlinks . ../strata-react-v04
git -C ../strata-react-v04 checkout --detach 6bb4d004d5e611e23636813295b0d36a637e5f19
cd ../strata-react-v04
uv run --frozen python check.py
uv run --frozen python -m whole.analyze --complete
~~~


## v0.4 の W5 全体評価

4役で障害調査、修正、検証、報告を行う課題を実 API で測定しました。Terra の平均所要時間は通常実行で 21.13 秒、依存が満たされた時点での実行と定型報告の組み合わせで 13.41 秒、さらに先行検証を加えると 14.39 秒でした。各条件は同一課題で4回ずつ測定しています。

[全体評価と制約](whole/REPORT.md) · [実測値](whole/TABLES.md) · [再現手順](whole/METHODS.md) · [タイムラインの HTML](whole/Timeline.html)

---

## 1. アーキテクチャと固定 3-Tool `KernelABI`（v0.5.0）

1. **Pillar I — Symbolic Handle Store, `dp.*` v2 & Transactional EAG (`handles.py`, `eag.py`, `transactional.py`)**
   - ゼロトークン演算子 **11 種**: 既存 7 種（`dp.filter_lines`, `dp.slice`, `dp.json_select`, `dp.regex_extract`, `dp.aggregate`, `dp.join`, `dp.diff`）に加え、`dp.aggregate` v2（`min|max|mean|avg|median|p50|p95|p99|stats` + `group_by`/`where`）、`dp.top_k`、`dp.sort_by`、**AST ホワイトリスト型ゼロ `eval` `dp.compute`**、および来歴チェック付き **`dp.render_template`**（`{{var}}`）を搭載。
   - 汎用ドット JSON パス `$ref`（`$n1.max_p99`, `$h1.totals.net_cents`, `$h1.rows[0].amount`、dunder 遮断・通貨リテラル保護）と `<200 B` UTF-8 あいまいキー診断。
   - **`TransactionalOverlayBackend` + `CommitLedger`**: `BackendProtocol` 準拠のゼロ依存 Copy-on-Write オーバーレイ（`ls`/`read`/`write`/`edit`/`delete`/`grep`/`glob`/`upload_files`/`download_files` + `fork()` + `materialize_to_tempdir()` + 単調バージョン ABA 検知 + 二重パッチ防止 + `abort_all` 自動ロールバック）。
2. **Pillar II — Constant-Prefix 3-Tool `KernelABI` (`abi.py`)**
   - 登録ツールが 0 本・5 本・50 本であっても byte-0 のツール JSON スキーマを**完全不変**:
     - `execute_eag(nodes, goal_note="", fold_epoch_on_success=False, completed_subgoal="")`
     - `inspect_handle(handle_id, query="", start=0, limit=30)`
     - `delegate_wave(tasks, synthesis_mode="handles")`
   - 実測不変値（`KernelABI.serialized_tools_json()`）: **`2,162 B` / `455` `cl100k_base` tok / `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`**。
   - `DEFAULT_KERNEL_CONSTITUTION` に `dp.*` v2 と `group_by -> dp.compute` レシピを 1 行追記（`643` cl100k tok `< 650`）。
3. **Pillar III — Wire-Shift-Aware Epoch Folding & Structured Checkpoints (`physics.py`, `epochs.py`)**
   - プロバイダ別書込/読込比 $\rho = c_w / c_r$（Anthropic `12.5`、`gpt-6.1-terra` `25.0`、`gpt-6-luna` `12.5`、`uncached` `1.0`）を織り込んだ閉形式ゲート $\Delta C(H) > \text{safety\_margin}$（既定静的 `H=6`、`OnlineHorizonEstimator` はオプトイン `enable_adaptive_horizon=False`）。
   - **`<=90` トークンの構造化チェックポイント**（桁付きピン留め ID 優先、編集ファイル手掛かり、最新順 `$hN` スキーマ、完全値保持＆パッチ後旧スカラー失効）。
4. **Pillar IV — Event-Driven Fork-Join DAG & Brownfield `StrataMiddleware` v0.5 (`swarm_runtime.py`, `middleware.py`)**
   - `asyncio.FIRST_COMPLETED` 連続イベント駆動 DAG 既定 ON（`enable_continuous_dag=True`）、`hedge_group` 勝者リダイレクト、`short_circuit_on_failure=True`、構造的 `critical_path` 優先入場（`max_concurrency` 指定時）、**役割・ガード検証済み 1 ターン Leaf Auto-Commit**（`enable_one_turn_leaf_commit=True`、`$h_tool_catalog` 参照付き）、オプトイン異種モデル `role_models`（プール別 byte-identical プレフィックス共有）。
   - Brownfield `StrataMiddleware` は v0.4 のステートレス再折畳バグを**永続 append-only エポックテープ**で根本修正し、`droppable_tokens` ゲート・尾ターン除外クールダウン・`keep_tail_messages=2` 既定・構造化 `<=90` tok チェックポイントを採用。
   - オプトイン・厳格ゲート付きヘルパー: `SlackGatedSpecVerifyPolicy`（`slack < -1`, `free_slots >= 3`）、`CoWStaggeredCascadeRunner`（`cost_ratio_min=5.0`, `CascadeDriftMonitor`）。

---

## 2. クイックスタート

### 2.1 Greenfield（新規構築）: `create_strata_agent(...)`（v0.5.0）

```python
from deepagents.backends import FilesystemBackend
from langchain_anthropic import ChatAnthropic
from strata_react import create_strata_agent

# 注意: Claude 5.5/5.6 および GPT-6 系には temperature を渡さないこと
model = ChatAnthropic(model_name="claude-sonnet-5-6")
backend = FilesystemBackend(root_dir="./workspace", virtual_mode=True)

agent = create_strata_agent(
    model=model,
    tools=[],  # 任意のツールを追加しても byte-0 ABI は 2,162 B 不変
    backend=backend,
    max_turns=40,
    fold_expected_remaining_turns=6,
    # v0.5.0 既定 ON の改善機能
    enable_continuous_dag=True,
    short_circuit_on_failure=True,
    priority_policy="critical_path",
    enable_one_turn_leaf_commit=True,
    enable_transactions=True,
    fold_account_for_tail_shift=True,
    use_structured_checkpoints=True,
    # オプトイン（必要時のみ有効化）
    max_concurrency=None,
    role_models=None,
    enable_adaptive_horizon=False,
)

result = await agent.ainvoke({"messages": [("user", "Diagnose the 5xx spike in logs.")]})
```

### 2.2 Brownfield（既存 `deepagents` へ 1 行移行）: `StrataMiddleware`（v0.5.0）

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from strata_react import StrataMiddleware

mw = StrataMiddleware(
    provider_or_model="claude-sonnet-5-6",  # 未指定時は request.model から自動推論
    offload_threshold_bytes=2048,
    min_tier2_tokens_for_auto_fold=4500,
    min_turns_between_folds=4,
    min_droppable_tokens=800,
    keep_tail_messages=2,
    expected_remaining_turns=6,
    enable_adaptive_horizon=False,  # オプトイン
    breakpoint_pinned_tier1=False,
)

agent = create_deep_agent(
    model="openai:gpt-6.1-terra",
    backend=FilesystemBackend(root_dir="./workspace", virtual_mode=True),
    middleware=[mw],
)
```

---

## 3. 実証ハイライト（v0.5.0 Phase 1 & Phase 3）

詳細・全 CI・全 `p` 値・棄却仮説は [`docs/10_strata_v05_challenging_experiments_and_generalization.md`](docs/10_strata_v05_challenging_experiments_and_generalization.md) を参照。

| 検証項目 | 条件 / スケール | 実測ハイライト |
|---|---|---|
| **T1 連続 DAG & 異種プール** | 1,680 ストレス行 + 23 ライブラン (`$0.408212`) | fork-join `-32.5%`, diamond `-28.2%`, fail cascade `-38.2%` (`p<=3.16e-9`), poison `87.5% -> 0%`; ライブ異種 `terra+luna` `-47.1%` USD (`p=0.03125`, ただし exact `4/6`) |
| **T2 `dp.*` v2 & 1-Turn Commit** | 1,560 オフライン + 72 ライブラン (`$0.280666`) | 埋没異常/W4-Hard オフライン `0% -> 100%` (`-99.93%` tok), 23/23 & 6/6 エクスプロイト遮断; ライブ `Exp A` コスト `-26.0%` (`W_p=0.0162` exact); 検証済み 1-turn `-47.5%` wall / `0%` 早期終了 |
| **T3 Wire-Shift & 構造化 CP** | 2,400 トレース + 10 ライブラン (`$0.687288`) | v0.4 再折畳 `+78.81%/+98.26%` -> `wireshift_static_H_structured` **`-11.50%`/`-6.03%`** (`keep_tail=2`: **`-16.23%`/`-9.04%`/`-45.47%`**); Epoch-2 再現率 `0% -> 100%` (`<=76 tok`); ライブ `T3_terra_r1` **`-54.25%`** vs v0.4 クラッシュ |
| **T4 CoW & Cascade** | `N=48` 安全 + 33 ライブラン (`$0.415433`+中断1件) | 破損 `50% -> 0%`, `48/48` ABA & 二重パッチ検知 (`0.371 ms`); ライブ GPT-6 cascade `6/6` pub+hold, **`-71.8%`** vs terra (`W_p=0.0625`); Anthropic 2.3× 比は `+70.6%` で棄却 |
| **Phase 3 V5-1..V5-5 統合ライブ** | 24 アクティブラン (`$0.856468`, all-in `$1.017588`) | V5-1 `-27.3%` calls / `-22.0%` wall; V5-2 `luna` **`$0.001424`** で `$76,760` 到達 (カンマ表記差); V5-3a W2 `terra` **`-65.0%`**, `sonnet` `-33.8%` vs v0.4 P2; V5-4 cascade **`-89.9%`/`-89.1%`**; V5-5 `terra` **`-92.5%`** vs DA (`luna` strict PASS `$0.002013`) |

---

## 4. 正直な制限事項・棄却された設計

- **モデル固有パラメータ制約**: Claude 5.5/5.6 および GPT-6 系には `temperature` を渡さないこと（Direct OpenAI `/v1/chat/completions` は `reasoning_effort="none"`、推論併用は `/v1/responses`）。
- **`V5-3b marathon sonnet` 攻撃的折畳設定の回帰**: Phase 3 ハーネスが明示した攻撃的設定（`min_tier2_tokens_for_auto_fold=1800, min_turns_between_folds=2, min_droppable_tokens=400`, `breakpoint_pinned_tier1=False`）下では 2 ターンごとに `cr=5,226` へリセットされ 7 折畳・`GraphRecursionError@34`・`$0.290251` となった。本番では既定の保守設定（`4500/4/800`）または短期 Claude セッションでの `enable_epoch_folding=False` を維持すること。
- **カンマ表記・小型モデル課題**: Phase 3 の V5-2（`terra`/`luna`）・V5-5（`terra`）は `1,864`/`$76,760`/`45,000` のカンマ表記差で strict 不一致（実質一致）。`openai/gpt-4.1-mini` は通貨別集計と `disputed=7` を正確に算出したが最終 FX 乗算前に停止した。
- **v0.5 で棄却した機能（既定 OFF / 非採用）**: `defer_backups`、`naive_unconditional_1turn`、無支援小型モデル FX DAG、ステートレス v0.4 再折畳 & `v04_persistent_no_shift`、無ゲート投機検証、無条件 S2 デュアルパッチャー、同時異種ヘッジ、低コスト比（`<5x`）Anthropic カスケード。
- **オプトイン制限**: `OnlineHorizonEstimator` は構造化 CP 下の統合コストで静的 `H=6` を下回らなかったため既定 OFF。異種 `role_models` はタスク種別ゲート＋Claude `max_tokens` 引き上げ併用を推奨。
- **シークレット管理**: ライブ実行スクリプトは API キーをメモリ内のみへ読み込み、ログ・JSON・CSV・ドキュメントへ一切出力しない。

---

## 5. テスト実行

```powershell
# 全ユニット・統合テスト（v0.5.0 実測: 155 passed in 6.10s）
.\.venv\Scripts\python.exe -m pytest -q tests

# v0.5.0 新規テスト群
.\.venv\Scripts\python.exe -m pytest -q tests/test_v05_swarm_dag.py tests/test_v05_dataplane_eag.py tests/test_v05_folding_middleware.py tests/test_v05_transactional_cow.py tests/test_v05_integration.py
```

---

## 6. ドキュメント索引

| 文書 | 内容 |
|---|---|
| [`docs/01_deepagents_forensics_and_literature.md`](docs/01_deepagents_forensics_and_literature.md) | `deepagents==0.7.56` フォレンジクスと 2022–2026 先行研究サーベイ |
| [`docs/02_theoretical_framework_and_math.md`](docs/02_theoretical_framework_and_math.md) | 理論的枠組みと数理モデル（最適停止定理・Epistemic Horizon） |
| [`docs/03_architecture_and_empirical_report.md`](docs/03_architecture_and_empirical_report.md) | アーキテクチャ設計とオフライン実測ホワイトペーパー |
| [`docs/04_live_llm_empirical_report.md`](docs/04_live_llm_empirical_report.md) | 実運用 LLM API 実証評価レポート（v0.1 / 32 ラン） |
| [`docs/05_strata_v02_and_gpt6_report.md`](docs/05_strata_v02_and_gpt6_report.md) | v0.2 コア強化・Direct OpenAI GPT-6 実証レポート（35 ラン） |
| [`docs/06_v03_issue_audit_and_design.md`](docs/06_v03_issue_audit_and_design.md) | v0.3 課題監査・根本原因分析・設計仕様書 |
| [`docs/07_strata_v03_empirical_report.md`](docs/07_strata_v03_empirical_report.md) | v0.3 実運用 6 モデル実証レポート（21 ラン） |
| [`docs/08_v04_production_readiness_design.md`](docs/08_v04_production_readiness_design.md) | v0.4 本番投入設計・統計検証プロトコル |
| [`docs/09_strata_v04_production_validation_report.md`](docs/09_strata_v04_production_validation_report.md) | v0.4 プロダクション実証レポート（36 ラン） |
| [`docs/10_strata_v05_challenging_experiments_and_generalization.md`](docs/10_strata_v05_challenging_experiments_and_generalization.md) | **v0.5.0 挑戦的実験（4 トラック）・棄却仮説・一般化・本番ライブ実証レポート** |
