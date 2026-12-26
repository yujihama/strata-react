# STRATA-ReAct v0.4 本番投入設計・統計検証プロトコル

本文書は、累計 **88 実運用 API ラン（`$2.336455`）** を経た v0.3 実証（[`docs/07_strata_v03_empirical_report.md`](07_strata_v03_empirical_report.md)）で明らかになった残課題（クロス波 `$n2 -> $h2` 参照破綻、`<1KB` JSON の無言 0 件、サブエージェント出力トークンの膨張、既存 `deepagents` 導入先への段階的適用コスト、単発試行の分散未定量化、実 API 長時間マルチ Fold 未検証）を解消し、**STRATA-ReAct v0.4 を本番リリース可能水準へ引き上げる設計仕様と P1–P4 検証プロトコル**を定義する。

---

## 1. Greenfield vs. Brownfield 導入アーキテクチャ

本番現場では、新規構築（Greenfield）と既存 LangChain `deepagents` グラフへの後付け導入（Brownfield）の 2 経路を明確に分離して提供する。

| 軸 | Greenfield: `create_strata_agent(...)` | Brownfield: `create_deep_agent(..., middleware=[StrataMiddleware()])` |
|---|---|---|
| **対象** | 新規エージェント基盤・大規模ツール群（$M \ge 15$）・並列サブエージェント必須ワークロード | 既存の `deepagents` アプリケーション（`BackendProtocol`・既存ツール/サブエージェント定義を無改変維持） |
| **ワイヤツール ABI** | 固定 3-Tool ABI（`execute_eag`, `inspect_handle`, `delegate_wave`: **2,162 B / 455 tok / `sha256=7c7acbeb8013...` 完全不変**） | 既存ツール群 + `strata_dp_dag` & `inspect_handle` の最小追加（`enable_data_plane_tools=True`） |
| **KV-Cache 構造** | Tier 0 + Pinned 元課題 + Append-Only Tier 1 + Tier 1.5 Role Capsule + Tier 2（バイト完全不変） | 既存 `SystemMessage` ブロック・`cache_control` を保持したまま静的プロトコルブロックを追記（`request.override(...)`）、中間履歴を append-only `[STRATA EPOCH CHECKPOINT]` へ畳み込み |
| **大容量オフロード** | `EAGExecutor` の Sink-Inline / Intermediate-Handle 二重性（既定 2KB 閾値 / 12KB 波予算） | `wrap_tool_call` / `awrap_tool_call` が非エラー出力 `> offload_threshold_bytes`（既定 2,048 B）を `HandleStore` へ退避し、コンパクトダイジェスト + `preview[:280]` に置換 |
| **署名付き Thinking 安全性** | Fold 時に `strip_bound_reasoning_blocks` を適用 | 同様に Fold 残存 `AIMessage` に対して `strip_bound_reasoning_blocks` を適用（Claude 5.6 互換） |
| **サブエージェント** | `PrefixCoherentSubagentPool`（`depends_on` Sub-Wave、Tier 1.5 葉ワーカー契約、`subagent_max_output_tokens=640`） | 既存 `task` 出力は既定で非オフロード（`offload_subagent_outputs=False`）し、既存契約を破壊しない |
| **期待効果（理論上限）** | 大容量・多ツール・並列の 3 軸すべてで最大削減（W2 `-42.8%〜-92.0%`, W4 `-44.6%〜-50.1%`, W5 `-1.2%〜-8.5%` vs `fork`） | ツールスキーマ全面移行コストゼロで、主に大容量観測膨張 $O(T^2 \bar{o})$ と鋸歯状要約クリフを遮断 |

**選択規準**:
- 新規構築でツール数 $M \ge 15$、または複数サブエージェントの並列協調が想定される場合は **Greenfield (`create_strata_agent`)** を第一選択とする。
- 既存 `deepagents` グラフにカスタムミドルウェア・チェックポインタ・承認フローが既に組み込まれている場合は **Brownfield (`StrataMiddleware`)** をゼロ改修で差し込み、観測オフロード統計（`mw.stats`: `raw_bytes_offloaded`, `replacement_bytes_emitted`, `dp_dag_calls`, `epoch_folds_applied`）を計測した上で、ツール数膨張が支配的であれば Greenfield へ移行する。

---

## 2. クロス波ラベルエイリアスと `<1KB` スキーマ自己修復のセマンティクス

### 2.1 クロス波ラベルエイリアス解決（`HandleStore._label_aliases`）

v0.3 実証の `openai/gpt-4.1-mini` W4 では、Turn $t$ の `EAGNode(node_id="n2")` が返したハンドル `$h2` に対し、Turn $t+1$ でモデルが誤って `$n2` を参照し失敗する事象が観測された。これを **ゼロトークン・データプレーン側** で吸収する形式仕様は以下の通りである。

- **写像定義**: $\alpha: \mathcal{L} \to \mathcal{H}$ を正規化済みラベル文字列（`label`）から正規ハンドル ID（`h1, h2, ...`）への部分写像とする。
  - 衝突防止不変条件: 正規ハンドル ID 空間 $\mathcal{H}$（`self._digests` のキー集合）と衝突するラベルは $\alpha$ に登録しない。
  - 解決優先順位: $\mathrm{resolve}(x)$ は (1) $x \in \mathcal{H}$ なら $x$、(2) $x \in \mathrm{dom}(\alpha)$ なら $\alpha(x)$、(3) それ以外は未解決エラー。
  - `clear()` 時は $\mathcal{H}$ と同時に $\alpha$ も完全破棄する。
- **行動可能エラーカタログ**: 未解決時の `KeyError` は単なる `"not found"` ではなく、直近最大 8 件の利用可能ハンドルを `($h1, alias=$n1, kind, item_count, schema_summary)` 形式で列挙する。これにより LLM は `inspect_handle` 浪費なしに次ターンで自己修復できる。
- **リスクと境界**: 同一ラベルが複数波で再利用された場合は **最新登録値へ上書き（last-write-wins）** とし、過去の不変ハンドルは引き続き正規 ID `$hN` で一意参照可能とする。

### 2.2 `<1KB` スキーマ認識・エラー・未解決 `$ref` 診断（`EAGExecutor`）

v0.3 の診断閾値（`item_count >= 20 or byte_size >= 1024`）は 200KB ログ（`W2`）を救済した一方、マイクロサービス応答（例: `observability_query_slo` の数百バイト JSON）でのキー名不一致を素通りさせていた。v0.4 では以下 3 種の決定的診断を `report._zero_result_hints` へ統合する（`types.py` 無改変）。

1. **小規模非空上流からのゼロ/空結果診断**:
   閾値を **`item_count >= 1 or byte_size >= 32`** へ引き下げ、かつメッセージに **`schema={up_digest.schema_summary}`** を必須添付する。これにより 1 回失敗しただけでモデルが実在キー名集合を把握し、次ターンで確実に修正クエリを発行できる。
2. **暗黙エラー出力診断**:
   `not_error` ガード未発火でも `digest.kind == "error"` または `looks_like_error(raw_val)` の場合に `[DIAGNOSTIC: error output on <nid>: <preview[:140]>]` を添付する。
3. **未解決 `$ref` 診断**:
   `args` 内の `$ref_name` が同波 `node_ids` にも `handle_store.has(ref_name)` にも一致しない場合に、有効な同波ノード集合および利用可能ハンドル集合を `[DIAGNOSTIC: unresolved reference ...]` で通知する。

---

## 3. サブエージェント出力上限と葉ワーカー KV-Cache 保存則

v0.3 W5 では、STRATA は 3/3 モデルで `deepagents_fork` を **USD コストで上回った（`-1.21%〜-8.46%`）** ものの、サブエージェント出力トークン数が **`+33.99%`（`sonnet`）〜`+180.21%`（`luna`）** 多い状態が残っていた。入力トークン単価に対し出力トークン単価は **5×（Anthropic / OpenAI 読込比では 50×〜100×！）** 高価であるため、葉ワーカー出力規律は本番コスト支配項である。

### 3.1 コスト感度モデル

子エージェント数 $F$、1 子あたりの平均出力トークン削減量を $\Delta N_o > 0$、キャッシュ読込単価を $p_h$、出力単価を $p_o$ とする。`gpt-6.1-terra`（$p_o = \$5.00, p_h = \$0.05$）では出力 1 トークンの削減が **キャッシュ読込 100 トークン分の節約** に等価であり、`claude-sonnet-5-6`（$p_o = \$15.00, p_h = \$0.30$）では **50 トークン分** に等価である。

$$
\frac{\partial C_{\text{wave}}}{\partial N_o} = F \cdot p_o \gg F \cdot p_h \quad \Bigl(\frac{p_o}{p_h} = 50\text{–}100\Bigr)
$$

### 3.2 Byte-0 不変の二重制御（Schema 非変更 + Config 注入）

1. **Tier 1.5 葉ワーカー契約（`epochs.py` & `swarm_runtime.py`）**:
   `delegate_wave` の再帰呼び出しを禁止し、散文・Markdown 装飾ゼロの単一行 JSON エンベロープ `{"status":"ok","digest":"<=40 words exact facts + $h IDs","confidence":0.95}` のみを要求する。Role Capsule は **Tier 1.5（後置メッセージ領域）** にのみ配置されるため、親子間の共有プレフィックス `[Tier 0 + Pinned Root HumanMessage + Tier 1]` の **バイト完全一致（v0.3 実測 Turn-1 ヒット 86.4%–97.9%）** を一切損なわない。
2. **実行時出力上限（`subagent_max_output_tokens=640`, `allow_nested_delegation=False`）**:
   `KernelABI` の 3 ツール JSON スキーマ（2,162 B / `sha256=7c7acbeb8013...`）を一切変更せず、`run_config["configurable"]["strata_max_output_tokens"]` で子呼び出しの生成上限のみを注入する。ツールスキーマを変異させて子から `delegate_wave` を削ると byte-0 キャッシュが全損（Anthropic で 12.5× 課金悪化）するため、**スキーマは保持しつつランタイム側で再帰を短絡拒否する** のが KV-Cache 物理上唯一の最適解である。

---

## 4. モデルティア別ルーティング規則（実証 88 ラン基準）

v0.1〜v0.3 の累計 88 ライブ API ランに基づく本番推奨ルーティング規則を以下に示す。

| モデルティア / ID | キャッシュ読込比 ($p_{\text{in}}/p_h$) | v0.3 実証傾向（W1–W5） | 本番推奨構成 & 適用境界 |
|---|---|---|---|
| **Frontier 汎用**<br>`claude-sonnet-5-6` | 10× | W1 `-15.46%`、W2 `-42.79%`、W3 `-10.32%`、W4 `-48.02%`、W5 `-1.21%` vs `fork`（**全 5 WL 厳密/正規完全制覇**） | **Greenfield `create_strata_agent` 既定推奨**（大規模リポジトリ修正・高不確実性・並列協調）。長期タスクで Fold が発生しても `strip_bound_reasoning_blocks` によりゼロ・エラー |
| **Frontier 低コスト**<br>`gpt-6.1-terra` | **20×** | W2 `-86.21%`、W4 `-48.15%`、W5 `-2.40%` vs `fork`（**全 5 WL norm 制覇**、自律 `delegate_wave` / `depends_on`） | **最有力コスパ主力**。並列 Sub-Wave と 20× 割引の相乗効果が極大。出力単価が読込の 100× のため `subagent_max_output_tokens=640` の効果が最も大きい |
| **High-Throughput / 超安価**<br>`gpt-6-luna` | 10× | W2 **`-92.01%`**、W4 `-44.62%`、W5 **`-8.46%` vs `fork`**（**全検証 WL norm 制覇**） | 大容量ログ解析・定型ツールオーケストレーション・並列ワーカー（Leaf Subagent）の既定推奨 |
| **Mid-Fast**<br>`claude-haiku-5-5` | 10× | W1 `T/T`（DA 同等）、W4 **`-50.14%`**（`2c / insp=0`） | 50 ツール級の高速ルータ・低遅延分類・短周期 EAG |
| **Open-Weight Flash**<br>`qwen/qwen3.6-flash` | （OpenRouter 非キャッシュ） | W1 `-46.52%`、W4 `-48.33%`（制約保持シグネチャで `$0` 誤答から完全復旧） | キャッシュ割引がない環境でも **Pass-by-Reference と固定 ABI による純入力トークン削減** で大幅コスト減。ただし W1–W5 の高信頼要件では上位ティアへエスカレーション |
| **Legacy Mini**<br>`openai/gpt-4.1-mini` | 2×〜4× | W2 `-90.14%`（`dh=6` で復旧）、**W1・W4 は依然未達**（パス解決ミス・同一波 `$ref`・SLO キー不一致） | **単純ログ抽出（W2 型）に限定**。複雑リポジトリ編集や多段階 JSON 結合には非推奨（本番では `gpt-6-luna` への置換を強く推奨） |

**フォールバック・ガードレール**:
- `virtual_mode=True` のファイルバックエンドでは `PurePosixPath` 正規化と `glob("**/basename")` による曖昧候補提示を有効化する。
- `gpt-4.1-mini` 級で同一タスクが `DIAGNOSTIC` を 2 ターン連続発火させた場合、上位ティア（`gpt-6-luna` / `gpt-6.1-terra`）へ自動エスカレーションする設計が安全である。

---

## 5. P1–P4 本番検証プロトコル（Wave 2 実行計画）

単発試行（$N=1$）には確率的揺らぎが存在するため、v0.4 本番リリース判定は以下の **4 段階プロトコル（P1–P4）** を通じて統計的・構造的に実施する。統計集計は [`physics.py`](../src/strata_react/physics.py) の **`MetricStats`** および **`summarize_repeated_trials(trials, keys=...)`**（標本標準偏差 $s$、自由度 $n-1$ の **Student-$t$ 95% 信頼区間** $\pm t_{0.975, n-1} \cdot s / \sqrt{n}$）を使用する。

> 小標本（例: $n=3$）では正規近似 $z=1.96$ は信頼区間を過小評価するため、$t_{0.975, 2} = 4.3027$ を厳密適用する。$n > 30$ で $z_{0.975} = 1.9600$ へ滑らかに接続する。

| Protocol | 検証目的 | 実験設計 | 定量合格基準（Pass Gate） |
|---|---|---|---|
| **P1: 反復試行・分散評価** | 単発勝ちの偶然性を排除し、主要優位主張の信頼区間を確定 | 代表セル（W2 / W4 / W5 × `gpt-6.1-terra`, `gpt-6-luna`, `claude-sonnet-5-6` 等）で **$n \ge 3$ 反復試行**を実施し、`summarize_repeated_trials` で `cost_usd`, `wall_total_ms`, `total_input_tokens`, `server_cache_hit_rate`, `strict_task_success`, `normalized_task_success` を集計 | 主要主張セルで平均コスト優位の方向性が一貫し、正規化正答率と 95% CI 幅を隠さず完全開示 |
| **P2: 実 API 長期マルチ Fold ストレステスト** | v0.3 で `folds_performed=0` のため実機未検証だった **Triggered Epoch Folding** を強制検証 | 25 ターン超の多段階ワークロードで実 API 上 **`folds_performed >= 2`**（理想的には $K \ge 4$）を発火させ、`claude-sonnet-5-6`（署名付き `thinking` 有効・ゼロワークアラウンド）および GPT-6 で実行 | **HTTP 400 エラー 0 件**、`pin_initial_human_message=True` による課題要件の無損失保持、Fold 後の Tier 0 + 元課題プレフィックスのキャッシュ再ヒット確認、`cache_control` ブレークポイント $\le 4$ |
| **P3: Brownfield `StrataMiddleware` 実互換検証** | 既存 `deepagents.create_deep_agent(...)` への後付け動作と削減効果を実証 | 実 `create_deep_agent(..., middleware=[StrataMiddleware()])` と素の `create_deep_agent(...)` を同期/非同期双方・大容量ツール出力タスク（W2 等）で比較 | `mw.stats.raw_bytes_offloaded > 0`、`strata_dp_dag` 実行成功、Fold 発生時も署名付き Thinking 互換維持、既存 `deepagents` 契約破損ゼロ |
| **P4: 自己修復 & 葉サブエージェント出力上限検証** | v0.3 で残った 3 課題（`4.1-mini` W1/W4、W5 サブエージェント出力長）の改善度合いを定量評価 | (a) W1 仮想パス正規化・曖昧候補、(b) W4 クロス波 `$n2 -> $h2` エイリアス & `<1KB` スキーマ診断、(c) W5 `subagent_max_output_tokens=640` + JSON エンベロープ葉契約をライブ実行 | W5 で `strata_v04` サブエージェント出力トークン数が v0.3 比で有意低下しつつ Turn-1 共有ヒット率（`>= 90%`）とコスト優位を維持。`4.1-mini` W1/W4 は成功・部分改善・未達を誠実に判定 |

---

## 6. 実装トレーサビリティ

| 設計要素 | 実装モジュール |
|---|---|
| `MetricStats` / `summarize_repeated_trials`（Student-$t$ 95% CI） | [`src/strata_react/physics.py`](../src/strata_react/physics.py) |
| Wave-Causal Physics & `anthropic_sonnet_5_6_calibrated` (`1.5991×`) | [`src/strata_react/physics.py`](../src/strata_react/physics.py) |
| クロス波ラベルエイリアス・`<1KB` スキーマ/エラー/未解決 `$ref` 診断 | `src/strata_react/handles.py` / `src/strata_react/eag.py`（`@core-eag`） |
| 固定 3-Tool ABI (`sha256=7c7acbeb8013...`)・`K=4` Fold・Tier 1.5 葉契約 | `src/strata_react/abi.py` / `src/strata_react/epochs.py`（`@cache-strata`） |
| `StrataMiddleware`・仮想パス正規化・`subagent_max_output_tokens` | `src/strata_react/middleware.py` / `agent.py` / `swarm_runtime.py`（`@multi-agent`） |
| 統計・物理不変量ユニットテスト | [`tests/test_physics.py`](../tests/test_physics.py) |
