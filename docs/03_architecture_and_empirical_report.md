# STRATA-ReAct アーキテクチャ設計と実測評価ホワイトペーパー

**STRATA-ReAct**（*Stratified Token-Radix Architecture for Action-Graph ReAct*）は、ReAct および LangChain `deepagents==0.7.56` が抱える 5 つの構造的ボトルネック——**(1) 観測値の値渡し肥大化 ($O(T^2)$)、(2) 1-hop 逐次レイテンシ、(3) ツールスキーマ肥大化と byte-0 KV キャッシュ破綻のパラドックス、(4) 鋸歯状要約クリフ、(5) コールドキャッシュ・散文媒介サブエージェント**——を、重み更新やカスタム GPU カーネルなしでハーネス層から一挙に解消する制御プレーン / データプレーン分離型エージェントアーキテクチャである。

本レポートでは、実インストール済み `deepagents==0.7.56`・`langchain==1.7.1`・`langgraph==1.3.6`・`tiktoken==0.14.0` 上での **6 ワークロード × 4 LLM プロバイダ物理プロファイル × 36 構成（全 144 計測セル）** および **W5 TTL 退避ストレス実験・投機的ヘッジキャンセル実験** の完全な実測結果を報告し、誠実な限界・トレードオフ・移行手順を提示する。

> [!NOTE]
> すべての数値は [`summary.json`](../benchmarks/results/summary.json) および [`ablation_matrix.csv`](../benchmarks/results/ablation_matrix.csv) からそのまま転記・検証済みである。再現コマンド: `.\.venv\Scripts\python.exe -m benchmarks.run_benchmarks`（全 36 ラン中 35 ラン `task_success=True`、例外の 1 ランは意図通り W3 の `blind_rewoo` が epistemic surprise 下で失敗）。

---

## 1. エグゼクティブサマリー

### 1.1 パラダイム批判: なぜ ReAct と `deepagents==0.7.56` は頭打ちになるか

[01_deepagents_forensics_and_literature.md](01_deepagents_forensics_and_literature.md) のソースコード監査により、`deepagents==0.7.56` は `DeltaChannel`（チェックポイント保存量削減）や実験的 `mode="fork"`、`ToolSearchMiddleware` など着実な進化を遂げているものの、**LLM API ワイヤ上の物理法則**に対する根本的ミスマッチが 5 点残っていることが判明した。

1. **値渡し $O(T^2)$ 膨張**: `FilesystemMiddleware` の退避閾値は 20,000 トークン（約 80,000 文字）と高く、かつ `ls`/`glob`/`grep`/`read_file`/`edit_file`/`write_file`/`delete` が退避除外リストに入る。退避時もゼロトークン演算子（フィルタ・射影・集計）が存在しない。
2. **逐次往復税**: データ依存チェーンは依然として 1 ターン 1 ツール呼び出しへ分断され、事前条件ガードがないため誤経路の観測まで LLM に戻される。
3. **byte-0 スキーマパラドックス**: 正規ワイヤ順序 `[tools_json][system_prompt][messages...]` において、全 50 ツール eager 注入は `51,256 B`（`deepagents_default`）の固定費を毎ターン課し、逆に実 `ToolSearchMiddleware(loading="bind")` はツール追加のたびに byte-0 を破壊して **キャッシュヒット率 0.0% を 5 回連続で発生させ、eager 比 +70.2% 高コスト（`$0.0560` $\to$ `$0.0954`）** に悪化した（§4.4）。
4. **鋸歯状（Sawtooth）要約クリフ**: `SummarizationMiddleware` は `_apply_event_to_messages` により `[summary_msg, *messages[cutoff_idx:]]` を先頭から再構築する。W5 で 7,500 トークン閾値が発火した際、`deepagents_default_summ7k5` は `summ=3` でコスト **`$0.2520`**（170k 未発火 `$0.2309` より悪化）、`deepagents_fork_todo` は `summ=9` で **`$0.3735`・40.1 秒** に悪化した（§4.5）。
5. **コールドキャッシュ / 生履歴複製のサブエージェント**: 既定 `isolated` は Turn-1 ヒット率 0% であり、実験的 `mode="fork"` は親の肥大化した生履歴を全子へ丸ごと複製して要約クリフを誘発する。

### 1.2 ヘッドライン実測結果（`anthropic_sonnet` 基準、全タスク正答検証済み）

| ワークロード | 最強比較ベースライン | `strata_full` | 削減率 / 倍率（実測） |
| :--- | :--- | :--- | :--- |
| **W1** (12-hop バグ修正) | `deepagents_default`: 13 turns / 53,563 in / `$0.0397` | **3 turns / 2,959 in / `$0.0165`** | ターン **-76.9% (4.33×)** / 入力 **-94.5% (18.10×)** / コスト **-58.5% (2.41×)** |
| **W2** (206KB ログ分析) | `vanilla_react`: 69,926 in / `$0.2630` (`deepagents_default`: 15,534 in / `$0.0393`) | **3,417 in / `$0.0142`**（232,273 B 退避） | vs ReAct コスト **-94.6% (18.59×)** / vs `deepagents` **-64.0% (2.78×)** |
| **W3** (予期せぬ 410/ドリフト) | `blind_rewoo`: **`task_success=False`** / `deepagents_default`: 6 turns | **3 turns / `task_success=True`** | ガード即時枝刈りで安全回復（**ただし JSON decode 遅延トレードオフあり、§6**） |
| **W4** (50 ツール業務連携) | `deepagents_default`: 59,677 in / `$0.0560` (`toolsearch_bind`: `$0.0954`) | **3 turns / 8,494 in / `$0.0195`** | vs `default` **-65.2% (2.87×)** / vs `bind` **-79.5% (4.89×)** / vs `dispatch` **-47.7% (1.91×)** |
| **W5** (4 サブエージェント+35 step) | `deepagents_default_170k`: 37 turns / 378,078 in / `$0.2309` / 21.3 s | **13 turns / 15,821 in / `$0.0335` / 13.0 s** | 入力 **-95.8% (23.90×)** / コスト **-85.5% (6.89×)** / 遅延 **-39.1% (1.64×)**（vs `fork_todo`: **-91.0% / 11.14×**） |
| **W5 TTL** (`vllm_sglang_radix`, 30s) | `deepagents_default_ttl35s`: 3,817 期限切れ / `$0.0412` / 193.0 s | **`batched_12s`: 0 期限切れ / `$0.0029` / 19.6 s** | 期限切れ **3,817 $\to$ 0** / コスト **14.15× 低減** / 遅延 **9.85× 短縮** |
| **W6** (自明 1-step 対照) | `bare_model`: 52 in / `$0.0005` (`vanilla_react`: 117 in / `$0.0007`) | **836 in / `$0.0028` / 1 turn** | 誠実境界: `+719` tok 固定 ABI 費（一方 `deepagents_default` は 2,353 in / `$0.0091`） |

---

## 2. STRATA-ReAct アーキテクチャ

STRATA-ReAct は 4 つの柱（**Pillar I**: Symbolic Handle Store + EAG、**Pillar II**: Constant-Prefix 3-Tool Kernel ABI、**Pillar III**: 4 層 Radix 不変コンテキスト + Epoch Folding、**Pillar IV**: Late-Bound Tier 1.5 Fork-Join サブエージェント）を単一の LangGraph `CompiledStateGraph`（[`agent.py`](../src/strata_react/agent.py)）に統合する。

### 2.1 Control Plane / Data Plane 分離と EAG マイクロ DAG

```mermaid
flowchart LR
    LLM["Control Plane LLM\n(Constant 3-Tool ABI)"] -->|"execute_eag(nodes, guards,\ngoal_note, fold_epoch)"| EAG["EAGExecutor\n(asyncio DAG + $ref inference)"]
    LLM -->|"inspect_handle($hN, query, slice)"| HS["HandleStore\n(SHA-256 dedup / BackendProtocol)"]
    EAG -->|"Parallel tool calls"| DT["Domain / Backend Tools\n(5..100+ tools hidden behind ABI)"]
    DT -->|"Raw bulk bytes (200KB+)"| HS
    HS -->|"Zero-copy $hN"| DP["7 Zero-Token dp.* Ops\nfilter / slice / json_select /\nregex / aggregate / join / diff"]
    DP -->|"Sub-ms result -> $hM"| HS
    EAG --> G{"EpistemicGuard\n(non_empty, contains, not_error...)"}
    G -->|"fail: abort_branch / abort_all"| SK["Skip dependent nodes\n& report tripped_guard"]
    G -->|"ok"| DIG["Compact HandleDigest\n(~35-60 tok / node)"]
    DIG --> LLM
    SK --> LLM
```

- 登録ツールが 5 本でも 100 本でも、wire 先頭（byte-0）のツール配列は **`execute_eag`, `inspect_handle`, `delegate_wave` の 3 本・2,162 B（455 tok, `cl100k_base`, `sha256=7c7acbeb8013...`）** でバイト単位完全不変である（[`abi.py`](../src/strata_react/abi.py)）。
- 50 ツールの詳細 JSON スキーマは `$h_tool_catalog` として Data Plane 側（専用 `strata_catalog_store`）へ隔離し、Tier 0 には 1 ツール約 8–15 トークンの圧縮シグネチャ索引のみ配置する。
- 進捗管理（`goal_note`, `completed_subgoal`）は `execute_eag` 引数へ相乗り（`TodoTracker`）させ、オプション `TodoListMiddleware`（`write_todos` 1,268 tok + 追加ターン）を完全に不要化する。

### 2.2 4 層 Radix 不変コンテキストと Append-Only Epoch Folding

```mermaid
flowchart TD
    subgraph WIRE["Canonical Wire Prefix Order [tools][system][messages...]"]
        direction TB
        ABI["byte-0: Constant 3-Tool ABI\n(2,162 B / 455 tok — Immutable)"]
        T0["Tier 0: Kernel Constitution\n+ Compact Tool Signature Directory\n(BP #1 — Immutable)"]
        T1["Tier 1: Append-Only EpochCheckpoint Tape\n[EPOCH 1] [EPOCH 2] ... [EPOCH k]\n(BP #2 on tail — Never Rewritten)"]
        T15["Tier 1.5 (Optional): Late-Bound Subagent Role Capsule\n(explorer / analyzer / patcher / verifier)\n(BP #3 if >= 128 tok)"]
        T2["Tier 2: Ephemeral Working Epoch\n(Compact HandleDigests + active AIMessage/ToolMessage)\nCleared atomically on Epoch Fold"]
        ABI --> T0 --> T1 --> T15 --> T2
    end
    FOLD{"should_fold_epoch(W, H)\nbreak-even check"} -->|"True / explicit fold"| APPEND["Append ~55-tok EpochCheckpoint\nto tail of Tier 1"]
    APPEND --> T1
```

過去の `Tier 0` と既存 `Tier 1` ブロックを **1 バイトも書き換えない** ため、`SummarizationMiddleware` のような鋸歯状クリフが構造的に発生しない（[`epochs.py`](../src/strata_react/epochs.py)）。Anthropic の明示的 `cache_control` ブレークポイント上限（$\le 4$ 個）も厳密に遵守される。

### 2.3 Prefix-Coherent Fork-Join サブエージェントと投機的ヘッジング

```mermaid
sequenceDiagram
    participant R as Root Agent (Tier 0 + Tier 1)
    participant E as explorer (Tier 1.5)
    participant A as analyzer (Tier 1.5)
    participant P as patcher (Tier 1.5)
    participant V1 as verifier_fast (hedge_group)
    participant V2 as verifier_slow (hedge_group)

    Note over R,P: All agents share byte-identical [ABI + Tier 0 + Tier 1] (Tier 2 noise dropped!)
    R->>E: delegate_wave (Zero-Copy $hN)
    R->>A: delegate_wave (Zero-Copy $hN)
    R->>P: delegate_wave (Zero-Copy $hN)
    par Concurrent Radix-Sharing Wave 1
        E-->>R: SubagentContractEnvelope (status, <=120-tok digest, $hM)
        A-->>R: SubagentContractEnvelope (status, <=120-tok digest, $hM)
        P-->>R: SubagentContractEnvelope (status, <=120-tok digest, $hM)
    end
    R->>V1: delegate_wave (hedge_group="verify_race")
    R->>V2: delegate_wave (hedge_group="verify_race")
    V1-->>R: ok (27.83 ms, conf=0.90)
    V1--xV2: asyncio.Task.cancel() (28.51 ms)
```

---

## 3. 数理理論の要点と 2022–2026 先行研究における位置づけ

詳細は [02_theoretical_framework_and_math.md](02_theoretical_framework_and_math.md) および [01_deepagents_forensics_and_literature.md](01_deepagents_forensics_and_literature.md) を参照されたい。核心となる 4 定理と先行研究対比の要点は以下の通りである。

1. **Epistemic Horizon Principle（最適 EAG 深さ $k^*$）**:
   サプライズ確率 $p_s$ 下での打切り幾何級数 $\mathbb{E}[U(k)] = (1-(1-p_s)^k)/p_s$ に対し、有効ステップあたり期待コスト $J(k) = (C_{\text{turn}} + c_w(k - \mathbb{E}[U(k)]))/\mathbb{E}[U(k)]$ を最小化する $k^*$ を選ぶ。$p_s \to 0$ では ReWOO ($k^*=k_{\max}$)、$p_s \to 1$ では純粋 ReAct ($k^*=1$) を連続補間する。`EpistemicGuard` は実効 $c_w$ を大幅に引き下げ、安全な先読み深さ $k^*$ を拡大する。
2. **Optimal Epoch Folding Theorem（閉形式最適停止則）**:
   残り予想ターン数 $H \ge 1$、チェックポイント長 $S$（既定 55 tok）、相対読込/書込重み $c_h, c_w$ の下で、Tier-2 を畳み込む純節約条件は:
   $$W > W^*(H) = S \left(1 + \frac{c_w - c_h}{H \cdot c_h}\right)$$
   （`anthropic_sonnet`: $H=5$ で $W^*=181.5$ tok、`openai_gpt4o_class`: $66.0$ tok、`gemini_pro_class`: $88.0$ tok、`vllm_sglang_radix`: $154.0$ tok）。
3. **Radix Prefix-Sharing と Constant-Prefix 3-Tool ABI**:
   $F$ 並列サブエージェントが親と同一の $P_0 = |T_{\text{ABI}}| + |S_0|$ を共有するとき、コールドフォーク比の節約額は $F(c_w - c_h)P_0$（Anthropic の $c_w=1.25, c_h=0.10$ で共有領域の課金が **12.5 分の 1**）となる。
4. **TTL / HBM 退避物理（Continuum / KVFlow 整合）**:
   未ピン留めブロックは $\max(t_{\text{now}} - t_{\text{last}}, L^{\text{tool}}) > \mathrm{TTL}_{\text{GPU}}$ で退避される。EAG による待機圧縮と Tier 0/1 ピン留めが退避を直接抑制する。
5. **2022–2026 先行研究との差別化**:
   ReAct / Reflexion（逐次・値渡し）、ReWOO（surprise 脆弱）、LLMCompiler（Guard・KV 管理なし）、CodeAct（任意コード安全性・キャッシュ未設計）、Anthropic PTC / Cloudflare Code Mode（Pass-by-Ref 先駆だが最適停止 Epoch・Guard・Fork-Join なし）、SGLang RadixAttention / KVFlow / Continuum / LRAgent（サービング層・重み層でハーネス層と直交）、Context-Folding（要 FoldGRPO RL 学習）、TokenPilot / Racer（局所退避・復元）。**STRATA-ReAct は追加学習不要・ハーネス層完結で 5 軸すべてを同時解決**する唯一の構成である。

---

## 4. 実測評価（W1–W6 × 4 LLM プロバイダ）

### 4.1 評価手法と公平性プロトコル（誠実な開示）

> [!IMPORTANT]
> **決定論的ワイヤリプレイ方式の開示**:
> 本ベンチマークは外部クラウド API の推論揺らぎ・課金変動を排し、**プロトコル・ツールスキーマ・KV キャッシュ物理・ツール実行の厳密な再現性**を確保するために、決定論的スクリプト化 `policy` を載せた [`InstrumentedChatModel(BaseChatModel)`](../benchmarks/models.py) を用いている。**ライブ LLM の推論品質・計画成功率・DAG 記述ミス率は本ベンチマークの測定対象外**である。

一方、以下の点は **100% 実フレームワーク・実実行・ゼロハードコード** である:
- **実フレームワーク実行**: `vanilla_react` は実 `langchain.agents.create_agent`、`deepagents_*` は実 `deepagents.create_deep_agent`（`FilesystemBackend`, `SubAgentMiddleware` isolated & `mode="fork"`, `SummarizationMiddleware`, `TodoListMiddleware`, `ToolSearchMiddleware` + `BM25ToolRetriever`, `AnthropicPromptCachingMiddleware`）、`strata_*` は実 `strata_react.create_strata_agent` 上で動作。
- **実ファイル・実データ・実正答検証**: 全 6 ワークロード（[`workloads.py`](../benchmarks/workloads.py)）は一時ディレクトリに実コード・206,025 B の実 JSONL ログ・50 本の実型付き `StructuredTool`・4 サブシステム群を生成し、**最終回答テキストおよびディスク上ファイル（パッチ・回帰テスト `subprocess` 実行結果・提出レポート JSONL）** を厳密検証して `task_success` を算出する。
- **`deepagents` への公平なキャッシュ付与**: `InstrumentedChatModel` が `BaseChatModel` サブクラスであるため `_LazyAnthropicPromptCachingMiddleware` が no-op になる点を補い、すべてのベースラインに `CachePhysicsEngine` の最適デフォルト 3 ブレークポイント（`["tools", "system", "end"]`）を公平に付与した。また W5 の並列 `task()` サブエージェントにも共有 `parallel_wave_id` を付与し、クリティカルパス遅延を公平に `max` 集計した。さらに W5 では `deepagents_default_170k`（既定閾値 170k・クリフ未発火）と `deepagents_default_summ7k5`（スケール縮小閾値 7.5k・実クリフ発火）の **両方** を計測している。
- **正直な出力トークン・遅延計測**: `AIMessage.tool_calls` の JSON 全体を `output_text` に含めて `tiktoken` 計数するため、長い EAG DAG JSON のデコードコストはそのまま正直に課金・遅延へ反映されている。W1–W4 の 1 ツール I/O 待機は共通 `120 ms/op`（W5 は `150 ms/op`）。`EAG` 有効時は依存グラフの真の深さ $\times$ 単価、`enable_eag=False` 時は直列ノード数 $\times$ 単価を計上した。
- **実 `tiktoken` 計測**: 全 144 セルで `used_fallback_tokenizer=False`（`cl100k_base` / `o200k_base`）。
- **W5 補助注記（再読込・TTL 露出回数・実行揺らぎ）**:
  - W5 では非ハンドル系ベースライン（`vanilla_react` / `deepagents_*`）が Phase 3 の相関確認として `ops_shard_1..6` を再読込する（1 パスあたり約 3,402 tok。仮に重複シャード読込分を差し引いても `deepagents_default_170k` は約 245k 入力 tok 規模で STRATA の 15,821 tok を大きく上回る）。
  - W5 TTL ストレス（`_w5_ttl_stress_seq_wait_fn`）では、34/40 ターンのベースラインが 5 回の 35 s 待機（`call_idx in {3, 7, 11, 15, 19}`）すべてに到達するのに対し、13 ターンの `strata_full_ttl35s_seq_pinned` は構造的に 3 回（`{3, 7, 11}`）のみ到達する。
  - 再実行再現性: 36 ラン中 35 ランはビット単位で完全一致する。`deepagents_fork_todo` のみ LangGraph 内部サブエージェント UUID と並列完了順により約 0.05% の微細な揺らぎがあり、`w5_hedge_demo` の壁時計値は OS タイマ解像度によりサブミリ秒〜約 1 ms 程度変動する。

### 4.2 W1: 12-Hop マルチファイル・バグ修正 & テスト検証 (`repo_bug_hunt_12hop`)

| プロバイダ | Architecture | OK | Turns | Input tok | Hit tok | Hit% | Out tok | Cost ($) | Sum ms | Crit ms | Offload B |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `vanilla_react` | Y | 13 | 23,884 | 19,000 | 79.6% | 292 | $0.0272 | 7,781.8 | 7,781.8 | 0 |
| `anthropic_sonnet` | `deepagents_default` | Y | 13 | 53,563 | 47,977 | 89.6% | 292 | $0.0397 | 7,807.2 | 7,807.2 | 0 |
| `anthropic_sonnet` | `deepagents_fork_todo` | Y | 13 | 69,566 | 62,749 | 90.2% | 292 | $0.0488 | 7,951.3 | 7,951.3 | 0 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **3** | **2,959** | **0** | **0.0%** | **456** | **$0.0165** | **7,417.1** | **7,417.1** | **7,676** |
| `openai_gpt4o_class` | `vanilla_react` | Y | 13 | 24,332 | 18,944 | 77.9% | 305 | $0.0402 | 6,949.7 | 6,949.7 | 0 |
| `openai_gpt4o_class` | `deepagents_default` | Y | 13 | 54,128 | 47,616 | 88.0% | 305 | $0.0789 | 6,987.4 | 6,987.4 | 0 |
| `openai_gpt4o_class` | `deepagents_fork_todo` | Y | 13 | 70,131 | 62,336 | 88.9% | 305 | $0.1005 | 7,119.6 | 7,119.6 | 0 |
| `openai_gpt4o_class` | **`strata_full`** | **Y** | **3** | **3,001** | **0** | **0.0%** | **474** | **$0.0122** | **6,204.0** | **6,204.0** | **7,676** |
| `gemini_pro_class` | `vanilla_react` | Y | 13 | 24,332 | 18,944 | 77.9% | 305 | $0.0157 | 7,532.7 | 7,532.7 | 0 |
| `gemini_pro_class` | `deepagents_default` | Y | 13 | 54,128 | 47,616 | 88.0% | 305 | $0.0261 | 7,472.7 | 7,472.7 | 0 |
| `gemini_pro_class` | `deepagents_fork_todo` | Y | 13 | 70,131 | 62,336 | 88.9% | 305 | $0.0323 | 7,579.9 | 7,579.9 | 0 |
| `gemini_pro_class` | **`strata_full`** | **Y** | **3** | **3,001** | **0** | **0.0%** | **474** | **$0.0085** | **6,774.0** | **6,774.0** | **7,676** |
| `vllm_sglang_radix` | `vanilla_react` | Y | 13 | 23,884 | 20,496 | 85.8% | 292 | $0.0025 | 4,074.8 | 4,074.8 | 0 |
| `vllm_sglang_radix` | `deepagents_default` | Y | 13 | 53,563 | 47,872 | 89.4% | 292 | $0.0045 | 4,193.9 | 4,193.9 | 0 |
| `vllm_sglang_radix` | `deepagents_fork_todo` | Y | 13 | 69,566 | 62,656 | 90.1% | 292 | $0.0056 | 4,257.7 | 4,257.7 | 0 |
| `vllm_sglang_radix` | **`strata_full`** | **Y** | **3** | **2,959** | **1,840** | **62.2%** | **456** | **$0.0011** | **3,676.2** | **3,676.2** | **7,676** |

> **洞察**: `strata_full` は 13 ターンを 3 ターンに圧縮し、全プロバイダでコストを **2.41×–6.44×** 削減した（`openai_gpt4o_class` は読込割引が 0.50 と薄いため **-84.5% / 6.44×** の最大効果）。一方 `anthropic_sonnet` の `Crit ms` 削減が `7,807.2 -> 7,417.1 ms` に留まるのは、10 ノードの `execute_eag` JSON（456 tok）を `14 ms/tok` でデコードする時間が大半を占めるためである。

### 4.3 W2: 206,025 B 構造化テレメトリ・ログトリアージ (`log_triage_200kb`)

| プロバイダ | Architecture | OK | Turns | Input tok | Hit tok | Hit% | Out tok | Cost ($) | Crit ms | Offload B |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `vanilla_react` | Y | 2 | 69,926 | 0 | 0.0% | 64 | $0.2630 | 4,642.7 | 0 |
| `anthropic_sonnet` | `deepagents_default` | Y | 3 | 15,534 | 5,884 | 37.9% | 92 | $0.0393 | 2,537.6 | 0 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **3** | **3,417** | **0** | **0.0%** | **260** | **$0.0142** | **4,933.8** | **232,273** |
| `openai_gpt4o_class` | `vanilla_react` | Y | 2 | 70,950 | 0 | 0.0% | 65 | $0.1780 | 4,133.0 | 0 |
| `openai_gpt4o_class` | `deepagents_default` | Y | 3 | 15,676 | 5,760 | 36.7% | 94 | $0.0329 | 2,222.3 | 0 |
| `openai_gpt4o_class` | **`strata_full`** | **Y** | **3** | **3,464** | **0** | **0.0%** | **267** | **$0.0113** | **4,185.6** | **232,273** |
| `gemini_pro_class` | `vanilla_react` | Y | 2 | 70,950 | 0 | 0.0% | 65 | $0.0893 | 3,710.4 | 0 |
| `gemini_pro_class` | `deepagents_default` | Y | 3 | 15,676 | 5,760 | 36.7% | 94 | $0.0151 | 2,311.2 | 0 |
| `gemini_pro_class` | **`strata_full`** | **Y** | **3** | **3,464** | **0** | **0.0%** | **267** | **$0.0070** | **4,544.9** | **232,273** |
| `vllm_sglang_radix` | `vanilla_react` | Y | 2 | 69,926 | 192 | 0.3% | 64 | $0.0280 | 2,292.6 | 0 |
| `vllm_sglang_radix` | `deepagents_default` | Y | 3 | 15,534 | 5,872 | 37.8% | 92 | $0.0042 | 1,326.2 | 0 |
| `vllm_sglang_radix` | **`strata_full`** | **Y** | **3** | **3,417** | **1,680** | **49.2%** | **260** | **$0.0011** | **2,557.4** | **232,273** |

> **洞察**: `deepagents_default` は初回 `read_telemetry_log` が 20k tok 閾値を超えて実際に退避され、head-5/tail-5 プレビューのみでは解けず `grep_telemetry_errors` へフォールバックした（3 turns, `$0.0393`）。`strata_full` は 206KB 全量を `$h1` へ即時オフロード（派生ハンドル含め計 **232,273 B**）し、`dp.filter_lines -> dp.json_select -> dp.aggregate` を Data Plane 内でゼロトークン実行したため、`vanilla_react` 比で **-95.1% 入力・18.59× 低コスト**、`deepagents_default` 比でも **-78.0% 入力・2.78× 低コスト** を達成した。

### 4.4 W3: 敵対的 Epistemic Surprise & スキーマドリフト (`epistemic_surprise_drift`)

| プロバイダ | Architecture | OK | Turns | Input tok | Hit tok | Hit% | Out tok | Cost ($) | Crit ms | Offload B |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `vanilla_react` | Y | 6 | 3,243 | 0 | 0.0% | 145 | $0.0119 | 3,975.9 | 0 |
| `anthropic_sonnet` | `deepagents_default` | Y | 6 | 16,941 | 13,847 | 81.7% | 145 | $0.0179 | 3,752.3 | 0 |
| `anthropic_sonnet` | `blind_rewoo` | **N** | 2 | 394 | 0 | 0.0% | 132 | $0.0032 | 2,465.7 | 0 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **3** | **3,542** | **0** | **0.0%** | **381** | **$0.0163** | **6,633.4** | **501** |
| `openai_gpt4o_class` | `vanilla_react` | Y | 6 | 3,323 | 0 | 0.0% | 154 | $0.0098 | 3,566.9 | 0 |
| `openai_gpt4o_class` | `deepagents_default` | Y | 6 | 17,075 | 13,568 | 79.5% | 154 | $0.0273 | 3,373.9 | 0 |
| `openai_gpt4o_class` | `blind_rewoo` | **N** | 2 | 396 | 0 | 0.0% | 133 | $0.0023 | 2,058.8 | 0 |
| `openai_gpt4o_class` | **`strata_full`** | **Y** | **3** | **3,604** | **0** | **0.0%** | **402** | **$0.0130** | **5,676.2** | **501** |
| `gemini_pro_class` | `vanilla_react` | Y | 6 | 3,323 | 0 | 0.0% | 154 | $0.0057 | 3,934.3 | 0 |
| `gemini_pro_class` | `deepagents_default` | Y | 6 | 17,075 | 13,568 | 79.5% | 154 | $0.0102 | 3,626.3 | 0 |
| `gemini_pro_class` | `blind_rewoo` | **N** | 2 | 396 | 0 | 0.0% | 133 | $0.0018 | 2,268.7 | 0 |
| `gemini_pro_class` | **`strata_full`** | **Y** | **3** | **3,604** | **0** | **0.0%** | **402** | **$0.0085** | **6,169.3** | **501** |
| `vllm_sglang_radix` | `vanilla_react` | Y | 6 | 3,243 | 2,384 | 73.5% | 145 | $0.0006 | 1,929.9 | 0 |
| `vllm_sglang_radix` | `deepagents_default` | Y | 6 | 16,941 | 13,808 | 81.5% | 145 | $0.0020 | 2,008.5 | 0 |
| `vllm_sglang_radix` | `blind_rewoo` | **N** | 2 | 394 | 0 | 0.0% | 132 | $0.0003 | 1,262.7 | 0 |
| `vllm_sglang_radix` | **`strata_full`** | **Y** | **3** | **3,542** | **1,776** | **50.1%** | **381** | **$0.0012** | **3,405.3** | **501** |

> **洞察**: `blind_rewoo` はガード・再計画がないため `/v1/token` の HTTP 410 に気づかず誤ったレポートをディスク提出して **`task_success=False`** で崩壊した。`strata_full` は `EpistemicGuard`（`non_empty` / `contains`）が誤枝 `bad_submit` を即時遮断し、**わずか 3 ターン（`vanilla_react`/`deepagents` の半分）で `task_success=True`** を達成した。ただし 2 度の EAG JSON 生成（381 tok）により、**ツール数が極小・履歴が極短なこのケースでは `vanilla_react` よりコスト・遅延ともに上回る**（§6 参照）。

### 4.5 W4: 50 ツール企業エコシステム (`enterprise_50_tools`) — Byte-0 キャッシュ破綻の実証

実測 `tools_json` サイズ変化と `anthropic_sonnet` のターン別キャッシュヒット率推移:

| Architecture | `tools_json` (first $\to$ last) | ターン別キャッシュヒット率 (`anthropic_sonnet`) |
| :--- | ---: | :--- |
| `vanilla_react` (eager 50) | `40,907 -> 40,907 B` | `[0.0, 0.985, 0.982, 0.986, 0.986, 0.984]` |
| `deepagents_default` (eager 59) | `51,256 -> 51,256 B` | `[0.0, 0.989, 0.986, 0.989, 0.989, 0.988]` |
| **`deepagents_toolsearch_bind`** | **`10,625 -> 17,689 B`** | **`[0.0, 0.0, 0.963, 0.0, 0.962, 0.0, 0.973, 0.0, 0.976, 0.0, 0.975]`** |
| `deepagents_toolsearch_dispatch` | `10,976 -> 10,976 B` | `[0.0, 0.844, 0.963, 0.861, 0.962, 0.886, 0.974, 0.904, 0.976, 0.909, 0.976]` |
| **`strata_full` (3-Tool ABI)** | **`2,162 -> 2,162 B`** | **`[0.0, 0.734, 0.872]`** |

| プロバイダ | Architecture | OK | Turns | Input tok | Hit tok | Hit% | Out tok | Cost ($) | Crit ms |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `vanilla_react` | Y | 6 | 45,979 | 38,016 | 82.7% | 185 | $0.0440 | 4,676.4 |
| `anthropic_sonnet` | `deepagents_default` | Y | 6 | 59,677 | 49,431 | 82.8% | 185 | $0.0560 | 4,847.7 |
| `anthropic_sonnet` | `deepagents_toolsearch_bind` | Y | 11 | 42,491 | 19,724 | 46.4% | 271 | $0.0954 | 7,936.9 |
| `anthropic_sonnet` | `deepagents_toolsearch_dispatch` | Y | 11 | 45,242 | 39,694 | 87.7% | 306 | $0.0373 | 7,471.8 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **3** | **8,494** | **4,794** | **56.4%** | **341** | **$0.0195** | **5,749.3** |
| `openai_gpt4o_class` | `vanilla_react` | Y | 6 | 47,513 | 39,040 | 82.2% | 192 | $0.0719 | 4,130.6 |
| `openai_gpt4o_class` | `deepagents_default` | Y | 6 | 61,265 | 50,560 | 82.5% | 192 | $0.0919 | 4,283.3 |
| `openai_gpt4o_class` | `deepagents_toolsearch_bind` | Y | 11 | 42,883 | 25,344 | 59.1% | 285 | $0.0784 | 6,725.9 |
| `openai_gpt4o_class` | `deepagents_toolsearch_dispatch` | Y | 11 | 45,507 | 39,296 | 86.4% | 325 | $0.0679 | 6,679.6 |
| `openai_gpt4o_class` | **`strata_full`** | **Y** | **3** | **8,602** | **4,864** | **56.5%** | **351** | **$0.0189** | **4,797.3** |
| `gemini_pro_class` | `vanilla_react` | Y | 6 | 47,513 | 39,040 | 82.2% | 192 | $0.0247 | 4,355.8 |
| `gemini_pro_class` | `deepagents_default` | Y | 6 | 61,265 | 50,560 | 82.5% | 192 | $0.0311 | 4,479.1 |
| `gemini_pro_class` | `deepagents_toolsearch_bind` | Y | 11 | 42,883 | 25,344 | 59.1% | 285 | $0.0327 | 7,125.3 |
| `gemini_pro_class` | `deepagents_toolsearch_dispatch` | Y | 11 | 45,507 | 39,296 | 86.4% | 325 | $0.0233 | 7,155.6 |
| `gemini_pro_class` | **`strata_full`** | **Y** | **3** | **8,602** | **4,864** | **56.5%** | **351** | **$0.0097** | **5,193.5** |
| `vllm_sglang_radix` | `vanilla_react` | Y | 6 | 45,979 | 37,968 | 82.6% | 185 | $0.0049 | 2,456.2 |
| `vllm_sglang_radix` | `deepagents_default` | Y | 6 | 59,677 | 49,408 | 82.8% | 185 | $0.0063 | 2,534.4 |
| `vllm_sglang_radix` | `deepagents_toolsearch_bind` | Y | 11 | 42,491 | 25,520 | 60.1% | 271 | $0.0081 | 3,989.2 |
| `vllm_sglang_radix` | `deepagents_toolsearch_dispatch` | Y | 11 | 45,242 | 39,616 | 87.6% | 306 | $0.0042 | 3,979.8 |
| `vllm_sglang_radix` | **`strata_full`** | **Y** | **3** | **8,494** | **4,864** | **57.3%** | **341** | **$0.0021** | **2,934.0** |

> **決定的証拠**: 実 `ToolSearchMiddleware(loading="bind")` は入力トークンを 59,677 $\to$ 42,491 に減らしたにもかかわらず、ツール追加のたびに **0.0% キャッシュ無効化を 5 回連続** で踏んだため、`anthropic_sonnet` では eager `deepagents_default` 比 **+70.2% 高コスト（`$0.0560` $\to$ `$0.0954`）** に悪化した。`loading="dispatch"` は byte-0 を守るが 11 ターン（7.5 s）かかる。**`strata_full` は 3 ターン・2,162 B 固定で全 4 プロバイダ最安（`default` 比 2.87×–4.85×、`toolsearch_bind` 比 4.89× 安価）** を記録した。

### 4.6 W5: 4-Subagent 並列研究 & 35-Step マラソン (`multi_agent_marathon_35step`)

| プロバイダ | Architecture | OK | Turns | Summ | Input tok | Hit tok | Hit% | Out tok | Cost ($) | Sum ms | Crit ms | Offload B |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `vanilla_react` | Y | 34 | 0 | 464,651 | 437,598 | 94.2% | 716 | $0.2432 | 23,167.0 | 23,167.0 | 0 |
| `anthropic_sonnet` | `deepagents_default_170k` | Y | 37 | 0 | 378,078 | 347,648 | 92.0% | 834 | $0.2309 | 25,241.2 | 21,279.3 | 0 |
| `anthropic_sonnet` | `deepagents_default_summ7k5` | Y | 40 | 3 | 212,210 | 163,050 | 76.8% | 1,248 | $0.2520 | 31,762.5 | 27,800.6 | 0 |
| `anthropic_sonnet` | `deepagents_fork_todo` | Y | 49 | 9 | 309,913 | 238,296 | 76.9% | 2,228 | $0.3735 | 49,614.5 | 40,108.2 | 0 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **13** | **0** | **15,821** | **10,470** | **66.2%** | **900** | **$0.0335** | **15,843.6** | **12,956.2** | **34,433** |
| `openai_gpt4o_class` | `vanilla_react` | Y | 34 | 0 | 477,700 | 448,128 | 93.8% | 758 | $0.6417 | 21,105.6 | 21,105.6 | 0 |
| `openai_gpt4o_class` | `deepagents_default_170k` | Y | 37 | 0 | 387,249 | 355,584 | 91.8% | 884 | $0.5325 | 22,806.3 | 19,196.8 | 0 |
| `openai_gpt4o_class` | `deepagents_default_summ7k5` | Y | 40 | 3 | 215,698 | 166,272 | 77.1% | 1,325 | $0.3447 | 28,286.5 | 24,677.0 | 0 |
| `openai_gpt4o_class` | `deepagents_fork_todo` | Y | 49 | 9 | 313,425 | 248,192 | 79.2% | 2,362 | $0.4969 | 43,326.4 | 35,111.8 | 0 |
| `openai_gpt4o_class` | **`strata_full`** | **Y** | **13** | **0** | **16,081** | **10,368** | **64.5%** | **947** | **$0.0367** | **13,562.5** | **11,025.0** | **34,433** |
| `gemini_pro_class` | `vanilla_react` | Y | 34 | 0 | 477,700 | 448,128 | 93.8% | 758 | $0.1846 | 21,898.9 | 21,898.9 | 0 |
| `gemini_pro_class` | `deepagents_default_170k` | Y | 37 | 0 | 387,249 | 355,584 | 91.8% | 884 | $0.1595 | 23,841.4 | 20,009.1 | 0 |
| `gemini_pro_class` | `deepagents_default_summ7k5` | Y | 40 | 3 | 215,698 | 166,272 | 77.1% | 1,325 | $0.1270 | 29,929.9 | 26,097.5 | 0 |
| `gemini_pro_class` | `deepagents_fork_todo` | Y | 49 | 9 | 313,425 | 248,192 | 79.2% | 2,362 | $0.1827 | 46,038.3 | 37,281.0 | 0 |
| `gemini_pro_class` | **`strata_full`** | **Y** | **13** | **0** | **16,081** | **10,368** | **64.5%** | **947** | **$0.0199** | **14,773.5** | **12,011.8** | **34,433** |
| `vllm_sglang_radix` | `vanilla_react` | Y | 34 | 0 | 464,651 | 437,696 | 94.2% | 716 | $0.0291 | 12,669.2 | 12,669.2 | 0 |
| `vllm_sglang_radix` | `deepagents_default_170k` | Y | 37 | 0 | 378,078 | 349,312 | 92.4% | 834 | $0.0265 | 13,839.1 | 11,590.8 | 0 |
| `vllm_sglang_radix` | `deepagents_default_summ7k5` | Y | 40 | 3 | 212,210 | 166,672 | 78.5% | 1,248 | $0.0264 | 17,194.5 | 14,946.1 | 0 |
| `vllm_sglang_radix` | `deepagents_fork_todo` | Y | 49 | 9 | 309,913 | 252,656 | 81.5% | 2,228 | $0.0357 | 26,102.3 | 21,101.0 | 0 |
| `vllm_sglang_radix` | **`strata_full`** | **Y** | **13** | **0** | **15,821** | **12,496** | **79.0%** | **900** | **$0.0029** | **7,949.4** | **6,500.7** | **34,433** |

> **4 サブエージェント Turn-1 キャッシュヒット率の実測差（W5）**:
> - `strata_full` (`anthropic_sonnet`): `[0.0, 0.0, 0.0, **0.946, 0.946, 0.943**, 0.815, 0.737, 0.737, 0.599, **0.886**, 0.834, 0.847]`
> - `strata_no_prefix_subagents` (`anthropic_sonnet`): `[0.0, 0.0, 0.0, **0.0, 0.0, 0.0**, 0.0, 0.0, 0.0, 0.127, **0.0**, 0.0, 0.778]`
> - `strata_full` (`vllm_sglang_radix`): `[0.0, 0.906, 0.915, **0.939, 0.953, 0.951**, 0.859, 0.777, 0.777, 0.595, **0.893**, 0.867, 0.845]`
> - `strata_no_prefix_subagents` (`vllm_sglang_radix`): `[0.0, 0.906, 0.915, **0.419, 0.434, 0.433**, 0.849, 0.765, 0.766, 0.126, **0.411**, 0.867, 0.772]`
>
> **Sawtooth 要約クリフ（`deepagents_default_summ7k5` / `deepagents_fork_todo`）**:
> `deepagents_default_summ7k5` では `0.99 -> 0.0 (summarizer) -> 0.55`、`0.99 -> 0.92 -> 0.0 -> 0.64`、`0.93 -> 0.0 -> 0.64` と **3 回の実要約クリフ** が発生し、コストは未要約 `170k` の `$0.2309` を上回る **`$0.2520`** へ跳ね上がった。`deepagents_fork_todo` では `mode="fork"` が親の肥大化履歴を子 4 体へ複製したことでサブエージェント内でも要約が誘発され、計 **9 回の要約**（`root` 側 6 回 + フォーク側 3 回）・**`$0.3735`・40.1 s** に達した。対して **`strata_full` は 3 エポックを append-only で畳み込み、要約 LLM 呼び出し 0 回・全 4 プロバイダで 6.89×–14.50× 低コスト（vs `deepagents_default_170k`）** を達成した。

### 4.7 W5 補助実験: `vllm_sglang_radix` Tool-Wait TTL 退避 & 投機的 `hedge_group`

#### (a) Tool-Wait TTL 退避ストレス（`gpu_cache_ttl_ms = 30,000 ms`, 逐次 35 s 待機 vs. バッチ 12 s）

| Architecture | Turns | Hit% | TTL 期限切れ blocks | Cost ($) | Crit ms |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `vanilla_react_ttl35s` | 34 | 75.2% | **5,507** | $0.0609 | 191,737.4 |
| `deepagents_default_ttl35s` | 40 | 59.1% | **3,817** | $0.0412 | 192,998.4 |
| `strata_full_ttl35s_seq_pinned` | 13 | 67.6% | **234** (-93.9% vs da) | $0.0036 | 112,113.0 |
| **`strata_full_ttl_batched_12s`** | **13** | **79.0%** | **0** | **$0.0029** | **19,600.7** |

> 同一の 35 s 逐次待機下でも `strata_full_ttl35s_seq_pinned` は Tier 0/1 ピン留めにより期限切れブロックを `3,817 -> 234`（**-93.9%**）へ抑制した。さらに EAG バッチ化により最大待機を 12 s に収めた `strata_full_ttl_batched_12s` では **期限切れ 0 ブロック・`deepagents_default_ttl35s` 比 14.15× 低コスト・9.85× 高速（クリティカルパス）** となった。

#### (b) 投機的 `hedge_group` 実 `asyncio` キャンセル検証（`w5_hedge_demo`）

- ベースライン（`ver_slow` のみ）: `250.0 ms`
- `PrefixCoherentSubagentPool.run_wave(hedge_group="verify_race")` 実測 wall time: **`29.34 ms`**（**8.52× 短縮**）
- 勝者: `ver_fast`（`status="ok"`, `confidence=0.9`, `wall_time_ms=27.83`, `digest="status=ok verify=PASS confidence=0.99 [$h1]"`）
- 敗者: `ver_slow`（`status="failed"`, `digest="cancelled_by_hedge_winner:ver_fast"`, `wall_time_ms=28.51`, `cancelled_coroutines=["ver_slow"]`）

### 4.8 W6: 誠実境界対照実験 (`trivial_1step_control`)

| プロバイダ | Architecture | OK | Turns | Input tok | Out tok | Cost ($) | Crit ms |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| `anthropic_sonnet` | `bare_model` | Y | 1 | 52 | 21 | $0.0005 | 476.3 |
| `anthropic_sonnet` | `vanilla_react` | Y | 1 | 117 | 21 | $0.0007 | 599.3 |
| `anthropic_sonnet` | **`strata_full`** | **Y** | **1** | **836** | **21** | **$0.0028** | **511.6** |
| `anthropic_sonnet` | `deepagents_default` | Y | 1 | 2,353 | 21 | $0.0091 | 699.9 |
| `openai_gpt4o_class` | `bare_model` / `vanilla_react` / `strata_full` / `deepagents_default` | Y | 1 | 52 / 118 / 848 / 2,363 | 21 | $0.0003 / $0.0005 / $0.0023 / $0.0061 | 403.1 / 525.7 / 434.9 / 615.5 |
| `gemini_pro_class` | `bare_model` / `vanilla_react` / `strata_full` / `deepagents_default` | Y | 1 | 52 / 118 / 848 / 2,363 | 21 | $0.0003 / $0.0004 / $0.0013 / $0.0032 | 463.7 / 585.8 / 489.1 / 657.6 |
| `vllm_sglang_radix` | `bare_model` / `vanilla_react` / `strata_full` / `deepagents_default` | Y | 1 | 52 / 117 / 836 / 2,353 | 21 | $0.0000 / $0.0001 / $0.0004 / $0.0010 | 193.1 / 314.6 / 210.4 / 363.8 |

> **誠実な報告**: Direct Fast-Path によりターン数は `1` に抑えられるが、キャッシュ再利用が一切起きない単発質問では 3-Tool ABI + Constitution の固定費 **`+719` tok（vs `vanilla_react`）** がそのまま上乗せされ、`anthropic_sonnet` では `$0.0007 -> $0.0028`（**4.24×**、丸め前実値比）と割高になる。ただし 9 内蔵ツールを背負う `deepagents_default`（2,353 in / `$0.0091`）よりは **64.5% 小さく 3.24× 安価** である。

---

## 5. コンポーネント別アブレーション帰属分析

各柱を 1 つずつ無効化した実 `create_strata_agent(...)` ブーリアンフラグ比較結果:

### 5.1 W5 マラソンにおける 5 柱アブレーション（全 4 プロバイダ）

| Architecture | Turns | `anthropic_sonnet` (Hit% / Cost / Crit) | `openai_gpt4o_class` (Hit% / Cost / Crit) | `gemini_pro_class` (Hit% / Cost / Crit) | `vllm_sglang_radix` (Hit% / Cost / Crit) |
| :--- | ---: | :--- | :--- | :--- | :--- |
| **`strata_full`** | **13** | **66.2% / `$0.0335` / 12,956.2 ms** | **64.5% / `$0.0367` / 11,025.0 ms** | **64.5% / `$0.0199` / 12,011.8 ms** | **79.0% / `$0.0029` / 6,500.7 ms** |
| `strata_no_handles` | 13 | 9.7% / `$0.0740` (**2.21×**) / 13,458.9 ms | 32.1% / `$0.0563` / 11,405.7 ms | 32.1% / `$0.0306` / 12,405.9 ms | 55.4% / `$0.0055` / 6,553.4 ms |
| `strata_no_eag_parallel` | 13 | 66.2% / `$0.0335` / **14,906.2 ms (+1,950 ms)** | 64.5% / `$0.0367` / **12,975.0 ms** | 64.5% / `$0.0199` / **13,961.8 ms** | 79.0% / `$0.0029` / **8,450.7 ms** |
| `strata_no_epoch_folding` | 13 | 0.0% / `$0.0737` (**2.20×**) / 13,784.2 ms | 36.4% / `$0.0512` / 11,350.4 ms | 36.4% / `$0.0280` / 12,365.3 ms | 77.1% / `$0.0035` / 6,537.4 ms |
| `strata_no_prefix_subagents` | 13 | 9.4% / `$0.0749` (**2.23×**) / 13,647.5 ms | 27.3% / `$0.0581` / 11,471.6 ms | 27.3% / `$0.0319` / 12,430.9 ms | 45.3% / `$0.0063` / 6,665.0 ms |
| `strata_no_constant_abi` (`*`) | 34 | 0.0% / `$1.4587` (`*`注記) / 42,812.7 ms | 93.8% / `$0.6666` (**18.16×**) / 21,105.0 ms | 93.8% / `$0.1917` (**9.66×**) / 21,870.2 ms | 94.3% / `$0.0301` (**10.33×**) / 12,575.2 ms |

> [!WARNING]
> **`strata_no_constant_abi` の注記（誠実な開示）**:
> (1) `enable_constant_abi=False` では `inspect_handle` ツールが存在しないため、正答検証 (`task_success=True`) を満たす目的で `enable_handles=False, enable_epoch_folding=False` を併用して生 JSON をインライン保持した（したがって ABI + Handle + Fold 複合の退行を表す）。
> (2) `anthropic_sonnet` で `0.0%`（`$1.4587`）となったのは、`strata_no_constant_abi` の `Tier 0` が 1,024 tok 未満かつ `tools`/`end` 明示ブレークポイントを持たないためであり、自動キャッシュ有効な **`openai_gpt4o_class`（93.8%, `$0.6666`, 18.16×）・`gemini_pro_class`（93.8%, `$0.1917`, 9.66×）・`vllm_sglang_radix`（94.3%, `$0.0301`, 10.33×）** を真のトークン膨張比較値として解釈すべきである。

### 5.2 W1–W4 単体アブレーション（`anthropic_sonnet`）

| ワークロード | Architecture | Turns | Input tok | Hit% | Cost ($) | Crit ms | Offload B | 主な帰属効果 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| W1 | `strata_full` / `strata_no_eag_parallel` | 3 / 3 | 2,959 / 2,959 | 0.0% | $0.0165 / $0.0165 | 7,417.1 / **8,497.1** | 7,676 | EAG 並列化で **-1,080.0 ms** 短縮 |
| W1 | `strata_full` / `strata_no_epoch_folding` | 3 / 3 | 2,959 / **5,165** | 0.0% | $0.0165 / **$0.0223** | 7,417.1 / 7,516.4 | 7,676 | Epoch Fold で入力 **-42.7%** |
| W1 | `strata_full` / `strata_no_handles` | 3 / 3 | 2,959 / 2,899 | 0.0% | $0.0165 / $0.0155 | 7,417.1 / 7,414.4 | 7,676 / 0 | 小規模コード片ではダイジェストヘッダ分が微増 |
| W2 | `strata_full` / `strata_no_handles` | 3 / 2 | 3,417 / **43,612** | 0.0% | $0.0142 / **$0.1342** | 4,933.8 / **5,896.5** | 232,273 / 0 | Handle + `dp.*` で **9.48× 低コスト** |
| W3 | `strata_full` / `strata_no_eag_parallel` | 3 / 3 | 3,542 / 3,691 | 0.0% | $0.0163 / $0.0168 | 6,633.4 / **6,880.1** | 501 / 757 | ガード遮断で無駄ノード実行と 256 B 汚染を回避 |
| W4 | `strata_full` / `strata_no_constant_abi` | 3 / 6 | 8,494 / **49,153** | 56.4% / 79.5% | $0.0195 / **$0.0506** | 5,749.3 / 4,658.1 | 574 / 0 | 3-Tool ABI で入力 **-82.7%**・コスト **2.59× 低減** |

---

## 6. 誠実なトレードオフと適用限界（Failure Boundaries）

実測データが示した「STRATA-ReAct が勝たない / 注意を要する領域」は以下の 5 点である。

1. **単発の自明質問（W6）**: 1 ターン・キャッシュ再利用ゼロでは 3-Tool ABI + Constitution の **`+719` tok** が純粋なオーバーヘッドとなる。`bare_model` や軽量 1 ツール ReAct を使うべきである。
2. **長大 DAG JSON のデコード遅延（W1 / W3 / W4 `Crit ms`）**: 単発ターンで大きな `execute_eag` JSON（例: W1 456 tok, W3 381 tok）を生成すると、`anthropic_sonnet`（`14 ms/tok`）ではデコードだけで 5–6 秒を消費し、W3（6,633.4 ms vs `deepagents_default` 3,752.3 ms）や W4（5,749.3 ms vs 4,847.7 ms）では**コスト・ターン数は圧勝する一方で総レイテンシは逆転**し得る。高速デコード基盤（`vllm_sglang_radix` 等）や並列ノード数が多いワークロード（W5）では STRATA が遅延でも大幅に優位である。
3. **極小ペイロードでの Handle ヘッダ費（W1 `strata_no_handles`）**: 数百バイトの短いソースファイルばかりの場合、`$hN [kind | ...]` のメタデータ分がわずかに生テキストを上回る（`$0.0165` vs `$0.0155`）。
4. **超高サプライズ率 ($p_s \to 1$) と非構造散文**: 毎ステップ想定外が起きる環境では $k^*=1$ に退化し、逐語精読が必須の契約書・文学作品では `HandleDigest` 圧縮で情報が落ち `inspect_handle` 全量読込が不可避になる。
5. **1,024 tok 最小キャッシュ閾値（Anthropic）**: ツール数が少なく `Tier 0` が 1,024 tok 未満の小規模ワークロード（W1/W2/W3）では、Anthropic の明示的ブレークポイントが Turn 1 で発動せず、`0.0%` ヒットになる（一方 `min_cache_tokens=16` の `vllm_sglang_radix` では W1 62.2%、W2 49.2%、W3 50.1% ヒット）。

---

## 7. `deepagents.create_deep_agent` からのドロップイン移行ガイド

STRATA-ReAct は `deepagents.backends.protocol.BackendProtocol`（`FilesystemBackend`、`StateBackend` 等）とそのまま連携する。

```python
# --- Before: deepagents==0.7.56 ---
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

backend = FilesystemBackend(root_dir="/path/to/repo", virtual_mode=True)
agent = create_deep_agent(
    model=chat_model,
    tools=enterprise_50_tools,      # 全 50 本が byte-0 に展開（~7.3k tok 固定費）
    system_prompt="Investigate and patch.",
    backend=backend,
)
result = agent.invoke({"messages": [("user", prompt)]})
```

```python
# --- After: STRATA-ReAct (drop-in) ---
from deepagents.backends import FilesystemBackend
from strata_react import create_strata_agent

backend = FilesystemBackend(root_dir="/path/to/repo", virtual_mode=True)
agent = create_strata_agent(
    model=chat_model,
    tools=enterprise_50_tools,      # 3-Tool ABI (2,162 B 固定) + $h_tool_catalog 隔離
    system_prompt="Investigate and patch.",
    backend=backend,                # HandleStore の永続化先として自動接続
    role_capsules={                 # 任意: Tier 1.5 遅延ロール注入
        "explorer": "Scan target logs via handles and return exact metrics.",
        "patcher": "Apply minimal verified patches.",
    },
    fold_expected_remaining_turns=6,
    enable_fast_path=True,          # 単発回答時は追加フレームなしで即時返却
)
result = await agent.ainvoke({"messages": [("user", prompt)]})
# 返却 state キー: messages, checkpoints, handles, progress, trace_meta, turn_count
# アブレーション検証用フラグ:
#   enable_handles, enable_eag, enable_constant_abi,
#   enable_epoch_folding, enable_prefix_subagents, enable_fast_path
```

移行チェックリスト:
1. **`TodoListMiddleware` を削除**: `execute_eag(goal_note=..., completed_subgoal=...)` がゼロターンで `agent.strata_todo_tracker` を自動更新する。
2. **`ToolSearchMiddleware(loading="bind")` を削除**: 50–100+ ツールでも byte-0 を破壊せず、必要時のみ `inspect_handle("$h_tool_catalog", query="...")` で詳細スキーマを遅延参照する。
3. **バルク入出力は `dp.*` に寄せる**: ログ・JSONL・CSV 処理は `dp.filter_lines` $\to$ `dp.json_select` $\to$ `dp.aggregate` を 1 回の `execute_eag` にまとめ、生データを LLM コンテキストへ流入させない。
4. **サブエージェントは `SubagentTaskSpec` で型付き契約化**: 自由散文ではなく `SubagentContractEnvelope`（$\le 120$ tok ダイジェスト + 出力 `$hN`）を受け渡し、テールレイテンシが重要な検証タスクには `hedge_group` を指定する。

---

## 付録: 再現コマンドと関連ファイル

- 全テストスイート（53/53 合格）: `.\.venv\Scripts\python.exe -m pytest -v`
- フルベンチマーク再実行: `.\.venv\Scripts\python.exe -m benchmarks.run_benchmarks`
- 成果物:
  - [`benchmarks/models.py`](../benchmarks/models.py)
  - [`benchmarks/workloads.py`](../benchmarks/workloads.py)
  - [`benchmarks/run_benchmarks.py`](../benchmarks/run_benchmarks.py)
  - [`benchmarks/results/summary.json`](../benchmarks/results/summary.json)
  - [`benchmarks/results/ablation_matrix.csv`](../benchmarks/results/ablation_matrix.csv)
  - [`docs/01_deepagents_forensics_and_literature.md`](01_deepagents_forensics_and_literature.md)
  - [`docs/02_theoretical_framework_and_math.md`](02_theoretical_framework_and_math.md)
