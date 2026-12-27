# STRATA-ReAct (`v0.5.1`)

**STRATA-ReAct** は、LangChain [`deepagents==0.7.56`](docs/01_deepagents_forensics_and_literature.md) および ReAct 系エージェントの **5 大構造的ボトルネック**（観測値の値渡し $O(T^2)$ 肥大化、1-hop 逐次遅延、ツールスキーマ肥大化 vs. byte-0 KV キャッシュ破棄、鋸歯状要約クリフ、コールドキャッシュ・散文媒介 SubAgent）を、**追加学習ゼロ（training-free）のハーネス層設計**で同時に解消する Python ライブラリである。

- **バージョン**: `strata-react 0.5.1`（`__version__ = "0.5.1"`）
- **対応環境**: Python `>=3.13,<3.14`（検証環境: CPython `3.13.12` / Windows）、`deepagents==0.7.56`、`langchain==1.7.1`、`langchain-core==1.9.6`、`langgraph==1.3.6`、`tiktoken==0.14.0`
- **テスト状況**: **`172 passed in 9.60s`**（`pytest -q tests`）
- **累計実運用検証**: **`314` アクティブライブラン / ログに基づく費用推計 `$7.770369`**（`322` ラン incl. Phase 3 差替再実行 8 件; `~$7.79–$7.80` est. incl. Track 4 中断 Haiku 1 件）
  - v0.1–v0.4: 124 ラン / `$3.715423`（v0.1: 32 / `$1.427976` · v0.2: 35 / `$0.465563` · v0.3: 21 / `$0.442916` · v0.4: 36 / `$1.378968`）
  - v0.5.0 Phase 1（4 トラック）: 138 ログ記録ラン / `$1.791599`（+ 中断 Haiku 推定 `~$0.020–$0.025`）
  - v0.5.0 Phase 3（統合ベンチ V5-1〜V5-5）: 24 アクティブラン / `$0.856468` + 差替再実行 `$0.161120` = `$1.017588`（厳密合格 15/24 件）
  - v0.5.1 Wave C（`gpt-6.2-sol` & 改善検証 C1〜C5）: **28 ラン / `$1.245759`**（厳密合格 19/28 件、HTTP 400 ゼロ）

## はじめに

Python 3.13 と uv を使います。ライブラリのテストと保存済み結果の照合には API キーは不要です。

~~~sh
uv sync --frozen
uv run --frozen python -m pytest -q tests lab/test_safety.py whole/test_whole.py
uv run --frozen python verify_v051.py
~~~

- [統合評価](docs/10_strata_v05_challenging_experiments_and_generalization.md) の24件と [v0.5.1 の評価](docs/11_strata_v051_improvements_and_gpt62_sol_report.md) の28件には対照条件と失敗例を含みます。各条件の試行数が少なく、全業務での高速化を保証するものではありません。
- [4つの先行実験](experiments_v05/audit/PHASE1_AUDIT_SUMMARY.md) は統合前の記録です。公開版では応答の抜粋や端末固有のパスを除きました。[元のハッシュ](experiments_v05/source-hashes.json) と [公開版のハッシュ](snapshot_v05.json) を区別しています。v0.5.1 の配布ファイルは [snapshot_v051.json](snapshot_v051.json) に記録しています。先行実験の監査で使った51ファイルには未公開ファイルや変更前のソースも含むため、現在の構成では当時の全件一致を再現できません。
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

## 1. アーキテクチャと固定 3-Tool `KernelABI`（v0.5.1）

1. **Pillar I — Symbolic Handle Store, `dp.*` v2 & Transactional EAG (`handles.py`, `eag.py`, `transactional.py`)**
   - ゼロトークン演算子 **11 種**（`dp.aggregate` v2 `min|max|mean|avg|median|p50|p95|p99|stats|group_by|where`, `dp.top_k`, `dp.sort_by`, AST ホワイトリスト型ゼロ `eval` **`dp.compute`** [`weighted_sum`/`dot` 対応], 来歴チェック付き **`dp.render_template`** [既定カンマなし数値出力 `76760`, `45000`]）。
   - 汎用ドット JSON パス `$ref`（dunder 遮断・通貨リテラル保護）、`<200 B` UTF-8 あいまいキー診断、**`HandleStore` 読込/変更/検証来歴台帳**（`record_provenance` / `verified_paths_read`）、**冪等重複変更ガード**（`deduplicate_identical_mutations=True`、`[IDEMPOTENT_NOOP]`）、および **`TransactionalOverlayBackend` + `CommitLedger`**（単調バージョン ABA 検知・`CommitResult.ok`・`abort_all` 自動ロールバック）。
2. **Pillar II — Constant-Prefix 3-Tool `KernelABI` (`abi.py`)**
   - 登録ツールが 0 本・5 本・50 本であっても byte-0 のツール JSON スキーマを**完全不変**:
     - `execute_eag(nodes, goal_note="", fold_epoch_on_success=False, completed_subgoal="")`
     - `inspect_handle(handle_id, query="", start=0, limit=30)`
     - `delegate_wave(tasks, synthesis_mode="handles")`
   - 実測不変値（`KernelABI.serialized_tools_json()`）: **`2,162 B` / `455` `cl100k_base` tok / `sha256=7c7acbeb8013dfcf0ca86efc13c521292291ed567bcc2240aa6ee56b48294dbf`**。
   - `DEFAULT_KERNEL_CONSTITUTION`: 1 行 `group_by->compute` レシピと未グループ生数値指示（`76760 beside $76,760`）を収録（**`586` `cl100k_base` tok `< 650`**）。
3. **Pillar III — Wire-Shift-Aware Epoch Folding & Structured Checkpoints (`physics.py`, `epochs.py`)**
   - **`gpt-6.2-sol`** 経済プロファイル対応（`$2.00/$2.50/$0.10/$10.00`, $\rho=25.0$, `o200k_base`, `sol/luna=20.0x`）に加え、Anthropic `12.5`・`gpt-6.1-terra` `25.0`・`gpt-6-luna` `12.5`・`uncached` `1.0`。
   - 閉形式ゲート $\Delta C(H) > \text{safety\_margin}$（既定静的 `H=6`、`OnlineHorizonEstimator` はオプトイン）、**`<=90` トークン構造化チェックポイント**（桁付き ID 優先、編集手掛かり、最新順 `$hN` スキーマ、パッチ後旧スカラー失効、`VERIFY=PASS` 保持）、および検証 PASS 後の折畳抑止（`suppress_fold_on_verify_pass=True`）。
4. **Pillar IV — Event-Driven Fork-Join DAG, `OutputContract` & Brownfield `StrataMiddleware` (`swarm_runtime.py`, `agent.py`, `middleware.py`)**
   - 連続イベント駆動 DAG（`enable_continuous_dag=True`）、`hedge_group` 勝者リダイレクト、`short_circuit_on_failure=True`、構造的 `critical_path` 優先入場、検証済み 1-turn Leaf Auto-Commit（`$h_tool_catalog` 参照付き）、**ランタイム CoW 段階的カスケード**（`cascade_strong_model`, `cascade_cost_ratio_min=5.0` で Anthropic `3.0x` を自動無効化）、**ランタイム Slack ゲート**（`slack_spec_policy`）、および **`OutputContract` 0 ターン最終出力コミット**（全読込・変更後 verify PASS・厳格テンプレート充足時に親 LLM 呼び出しゼロで `END`）。
   - Brownfield `StrataMiddleware`: 永続 append-only エポックテープ、`droppable_tokens` ゲート、尾除外クールダウン、`keep_tail_messages=2`、`breakpoint_pinned_tier1="auto"`（Anthropic 最新 CP のみ `<4` 上限内でピン留め）、`suppress_fold_after_verify_pass=True`。

---

## 2. クイックスタート（v0.5.1）

### 2.1 Greenfield: `create_strata_agent(...)`（`OutputContract` + CoW Cascade）

```python
from deepagents.backends import FilesystemBackend
from strata_react import OutputContract, create_strata_agent
from benchmarks.live_models import LiveTraceRecorder, make_live_gpt6_model

# 注意: GPT-6 / Claude 5.5+ には temperature を渡さないこと。
# gpt-6.2-sol はツール結合時に /v1/chat/completions が HTTP 400 のため /v1/responses 自動選択。
rec = LiveTraceRecorder(label="sol_run", provider="openai_direct", model_name="gpt-6.2-sol")
sol = make_live_gpt6_model(model_name="gpt-6.2-sol", recorder=rec, prompt_cache_key="shared-root")
luna = make_live_gpt6_model(model_name="gpt-6-luna", recorder=rec, prompt_cache_key="shared-root")

agent = create_strata_agent(
    model=sol,
    backend=FilesystemBackend(root_dir="./workspace", virtual_mode=True),
    enable_continuous_dag=True,
    enable_one_turn_leaf_commit=True,
    enable_transactions=True,
    deduplicate_identical_mutations=True,
    suppress_fold_on_verify_pass=True,
    role_models={"explorer": luna, "verifier": luna},
    cascade_strong_model=sol,
    cascade_cost_ratio_min=5.0,  # sol/luna = 20.0x >= 5.0x
    output_contract=None,        # OutputContract(...) 指定で 0 ターン検証済みコミット
)
```

#### 履歴圧縮の既定値

`enable_epoch_folding="auto"`（既定値）では、`gpt-6.1-terra` と `gpt-6-luna` の履歴圧縮を行いません。[実 API の比較](research/efficiency-v05/README.md) で、圧縮しないほうが1正答あたりの費用が低かったためです。他のモデルでは従来どおり圧縮します。

| 設定 | 動作 |
|---|---|
| `enable_epoch_folding="auto"` | 上記2モデルでは、文脈が `max_context_tokens`（既定 110,000）に達したときだけ圧縮 |
| `enable_epoch_folding=True` | モデルによらず費用計算に基づいて圧縮 |
| `enable_epoch_folding=False` | 上限に達しても圧縮しない |

比較した課題の1回の入力は最大約16,000トークンです。それより長い対話では圧縮が有利になる可能性があり、[試算](experiments_v05/track3_folding_physics/ANALYSIS.md) では16〜32ターンの Terra で費用が下がっています。`StrataMiddleware` は圧縮の処理が異なるため、既定値を変えていません。v0.5.1 の計測はこの変更前の [`cca2f1d`](https://github.com/yujihama/strata-react/tree/cca2f1dde510bb6033dba4a0d34543dd4ea120ff) で行いました。

### 2.2 Brownfield: `StrataMiddleware`（v0.5.1）

```python
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from strata_react import StrataMiddleware

mw = StrataMiddleware(
    provider_or_model="claude-sonnet-5-6",  # 未指定時は request.model から自動推論
    min_tier2_tokens_for_auto_fold=4500,
    min_turns_between_folds=4,
    min_droppable_tokens=800,
    keep_tail_messages=2,
    breakpoint_pinned_tier1="auto",         # Anthropic 最新 CP のみ <4 上限内でピン留め
    suppress_fold_after_verify_pass=True,
)
agent = create_deep_agent(
    model="openai:gpt-6.1-terra",
    backend=FilesystemBackend(root_dir="./workspace", virtual_mode=True),
    middleware=[mw],
)
```

---

## 3. 実証ハイライト（v0.5.0 Phase 1/3 & v0.5.1 Wave C）

全比較・CI・`p` 値・棄却仮説は [`docs/10_strata_v05_challenging_experiments_and_generalization.md`](docs/10_strata_v05_challenging_experiments_and_generalization.md) および [`docs/11_strata_v051_improvements_and_gpt62_sol_report.md`](docs/11_strata_v051_improvements_and_gpt62_sol_report.md)（HTML ダッシュボード: [`v051_sol_comparison.html`](benchmarks/results/v051_sol_comparison.html)）を参照。

| 検証フェーズ | スケール / モデル | 実測ハイライト |
|---|---|---|
| **v0.5.1 C1 W5 (`N=3` Latin)** | `gpt-6.2-sol` (+`luna`), 12/12 PASS | `sol_luna_v051_contract`: **`11.94s` (`-48.5%` / `1.94x` vs barrier `23.19s`)**, `contract=3/3`, `pcalls=1.0` (`$0.02679`; Terra `13.41s`・Luna `16.69s` 超え) |
| **v0.5.1 C2 `V5-5` 248KB** | `gpt-6.2-sol` vs `deepagents` | `strata_v051` **`strict=True`** (`$0.019946`, 4 calls, 全 6 `sha8` + `45000`) vs `deepagents` FAIL (**`$0.224255` = `11.24x` 高価**) |
| **v0.5.1 C3 `V5-2-Neutral`** | `gpt-6.2-sol`（`dp.*` 指示ゼロ!） | `strata_v051` **`strict=True`** (**`$0.015530`, 3 calls, `12.06s`**) vs `deepagents` FAIL (**`$0.076794` = `4.94x` 高価, `30.71s` = `2.55x` 遅延**) |
| **v0.5.1 C4 CoW Cascade (`20x`)** | `gpt-6-luna` → `gpt-6.2-sol` | `ledger_settlement` **`20.3x` 安価** (`$0.000378` vs `$0.007656`, pub+hold PASS); `ttl_lru_cache` は正直に `pub=True`/`hold=False` 逃逸 |
| **v0.5.0 Phase 1 (T1–T4)** | 138 ログ記録ラン + 大規模 sim | T1 `-32.5%` fork-join / poison `87.5%->0%`; T2 埋没異常 `0%->100%` / `-26.0%` USD; T3 v0.4 再折畳 `+78.81%/+98.26%` → `-11.50%/-6.03%` (`keep_tail=2`: `-16.23%/-9.04%/-45.47%`); T4 破損 `50%->0%` / GPT-6 cascade `-71.8%` |
| **v0.5.0 Phase 3 (V5-1..V5-5)** | 24 アクティブラン (`$0.856468`) | V5-1 `-27.3%` calls / `-22.0%` wall; V5-3a W2 `terra` `-65.0%`, `sonnet` `-33.8%` vs v0.4 P2; V5-4 cascade `-89.9%/-89.1%`; V5-5 `terra` `-92.5%` vs DA |

---

## 4. 正直な制限事項・`v0.5.2` 課題

- **`gpt-6.2-sol` 制約**: ツール結合時に `/v1/chat/completions` は HTTP 400 のため、`make_live_gpt6_model(...)`（`/v1/responses`）を使用すること（`temperature` 指定禁止）。
- **`/v1/responses` コールドシャード課金（C1）**: 役割別サフィックス付き `prompt_cache_key_prefix` が同一プレフィックス SubAgent を別キャッシュシャード（`cw=3,679, cr=0`）へ誘導し `~$0.02/run` 増となった。`v0.5.2` で親と完全同一の `prompt_cache_key` 共有へ修正予定。
- **`V5-3b`（`1800/2/400` 攻撃的設定, C5）**: `breakpoint_pinned_tier1="auto"` により Sonnet キャッシュクリフは解消（`cr=5226 -> 8125`, `76.2%` hit; Sol `88.9%` hit）したが、双方が **`strata_dp_dag` 9–11 ターン再試行**で `GraphRecursionError@34` に到達。本番では保守既定（`4500/4/800`）または短期 Claude での `enable_epoch_folding=False` を推奨。
- **その他**: `C2 marathon_35step` は WS-only（`0/3` strict / `3/3` `ws_norm=True`）・来歴 `4/10`（`ops_shard_1..6.log` 未記録）；`C4 ttl_lru_cache` は公開テスト通過・holdout 失敗のガード逃逸。棄却済み機能（`defer_backups`, `naive_unconditional_1turn`, 無支援小型 FX DAG, ステートレス再折畳, 無ゲート投機検証, 無条件 S2, 低コスト比 `<5x` Anthropic カスケード）は既定 OFF / 非採用。
- **シークレット管理**: 全ライブスクリプトは API キーをメモリ内のみへ読み込み、ログ・JSON・CSV・HTML・ドキュメントへ一切出力しない。

---

## 5. テスト実行

```powershell
# 全ユニット・統合テスト（v0.5.1 実測: 172 passed in 9.60s）
.\.venv\Scripts\python.exe -m pytest -q tests

# v0.5.1 / v0.5.0 新規テスト群
.\.venv\Scripts\python.exe -m pytest -q tests/test_v051_sol_and_contracts.py tests/test_v05_folding_middleware.py tests/test_v05_dataplane_eag.py tests/test_v05_swarm_dag.py tests/test_v05_transactional_cow.py tests/test_v05_integration.py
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
| [`docs/10_strata_v05_challenging_experiments_and_generalization.md`](docs/10_strata_v05_challenging_experiments_and_generalization.md) | v0.5.0 挑戦的実験（4 トラック）・棄却仮説・一般化・本番ライブ実証レポート |
| [`docs/11_strata_v051_improvements_and_gpt62_sol_report.md`](docs/11_strata_v051_improvements_and_gpt62_sol_report.md) | **v0.5.1 改善・`gpt-6.2-sol` ライブ評価（C1–C5）・`v0.5.2` 課題レポート** |
| [`research/efficiency-v05`](research/efficiency-v05/README.md) | 別実装による GPT-6 の履歴圧縮の検証（274 試行）と効率化アーキテクチャの評価（192 試行） |
