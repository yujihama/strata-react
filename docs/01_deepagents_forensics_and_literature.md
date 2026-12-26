# `deepagents==0.7.56` ソースコード・フォレンジクスと 2022–2026 先行研究サーベイ

本レポートは、実インストール済み LangChain `deepagents==0.7.56`（`.venv\Lib\site-packages\deepagents\`）のソースコード監査、実測 `tiktoken` トークン計測、および 2022–2026 年の主要先行研究サーベイを通じて、ReAct および `deepagents` が抱える **5 つの構造的ボトルネック** を特定し、**STRATA-ReAct** の設計位置づけを明確化する。

---

## 1. 検証環境と主要パッケージ構成

- **Python**: `3.13.12`（システム公式ビルド `python3.13`、`OpenSSL 3.0.18`）
- **仮想環境・ロック**: `uv sync`（[`pyproject.toml`](../pyproject.toml) / `uv.lock`）
- **主要ライブラリバージョン**（実測）:
  - `deepagents==0.7.56`（`deepagents/_version.py:21`）
  - `langchain==1.7.1`
  - `langchain-core==1.9.6`
  - `langgraph==1.3.6`
  - `tiktoken==0.14.0`
  - `pydantic==2.14.4`
  - `uuid-utils==0.15.0` / `regex==2026.5.9`（Windows Smart App Control による最新ホイール `uuid-utils==1.3.0` / `regex==2026.12.25` の `.pyd` ブロックを避けるため、正規 PyPI 既知承認バージョンに固定）

> [!NOTE]
> `deepagents==0.7.56` は `DeepAgentState` で `DeltaChannel(_messages_delta_reducer, snapshot_frequency=50)` を採用し、**LangGraph のチェックポイント保存量**を $O(N^2) \to O(N)$ に改善している（`deepagents/graph.py:77-80`）。しかしこれは永続ストレージ最適化であり、**LLM API へ毎ターン送信される wire 入力の prefill 量 $O(T^2)$** は未解決のままである。

---

## 2. `deepagents==0.7.56` 実アーキテクチャと API 契約

### 2.1 `create_deep_agent(...)` エントリポイントとシグネチャ

- **Import path**: `from deepagents import create_deep_agent`（実体: `deepagents.graph.create_deep_agent`、`deepagents/graph.py:330-350`）
- **State schema**: `from deepagents import DeepAgentState`（`deepagents.graph.DeepAgentState`、`deepagents/graph.py:77-80`）

```python
def create_deep_agent(
    model: str | BaseChatModel | None = None,
    tools: Sequence[BaseTool | Callable | dict[str, Any]] | None = None,
    *,
    system_prompt: str | SystemMessage | None = None,
    middleware: Sequence[AgentMiddleware[StateT_co, ContextT]] = (),
    subagents: Sequence[SubAgent | CompiledSubAgent | AsyncSubAgent] | None = None,
    skills: list[str] | None = None,
    memory: list[str] | None = None,
    permissions: list[FilesystemPermission] | None = None,
    backend: BackendProtocol | None = None,
    interrupt_on: dict[str, bool | InterruptOnConfig] | None = None,
    response_format: ResponseFormat[ResponseT] | type[ResponseT] | dict[str, Any] | None = None,
    state_schema: type[DeepAgentState] | None = None,
    context_schema: type[ContextT] | None = None,
    checkpointer: Checkpointer | None = None,
    store: BaseStore | None = None,
    debug: bool = False,
    name: str | None = None,
    cache: BaseCache | None = None,
) -> CompiledStateGraph[AgentState[ResponseT], ContextT, InputAgentState, OutputAgentState[ResponseT]]:
```

- `model=None` は `0.5.3` 以降非推奨（`1.0.0` で削除予定）。内部デフォルトは `ChatAnthropic(model_name="claude-sonnet-4-6")`（`deepagents/graph.py:158`）。
- 返り値は LangGraph `CompiledStateGraph` で、`recursion_limit=9_999` および LangSmith メタデータ（`ls_integration="deepagents"`）が設定される（`deepagents/graph.py:1131-1153`）。
- `BASE_AGENT_PROMPT` は `0.7.0` で非推奨化（`0.9.0` で削除予定、`deepagents/graph.py:128-144`）。現行 `0.7.56` では、ビルトインのツール利用説明の大部分は各ツールの JSON スキーマ `description` に埋め込まれ、モデル別の指示は `HarnessProfile.system_prompt_suffix` から付与される（`deepagents/graph.py:792-799`）。

### 2.2 `deepagents==0.7.56` の実 Middleware スタック順

`deepagents/graph.py:430-460` および `1024-1129` による実際の組み立て順序は以下の通りである。

| 層 | Middleware / 要素 | 有効条件 | 参照箇所 |
| :--- | :--- | :--- | :--- |
| **Base** | `FilesystemMiddleware` | 常時（除外不可・必須） | `graph.py:300-303, 1026` |
| **Base** | `SubAgentMiddleware` (`task` ツール) | inline `SubAgent` / `CompiledSubAgent` 有効時（既定で `general-purpose` 追加、除外不可） | `graph.py:300-303, 954-1045` |
| **Base** | `_ParentNotifierMiddleware` | 常時 | `graph.py:1048` |
| **Base** | `SummarizationMiddleware` (`create_summarization_middleware`) | 常時（profile で除外可） | `graph.py:1049`, `summarization.py:2165` |
| **Base** | `PatchToolCallsMiddleware` | 常時 | `graph.py:1050` |
| **Base** | `AsyncSubAgentMiddleware` | `graph_id` を持つ `AsyncSubAgent` 指定時 | `graph.py:812-813, 1054-1057` |
| **User** | ユーザー指定 `middleware`（同名置換 or core 直後挿入） | 任意 | `graph.py:259-297, 1101` |
| **Tail** | Harness profile `extra_middleware` | モデル別プロファイル依存 | `graph.py:1065` |
| **Tail** | `SkillsMiddleware` | `skills` 指定時（または同名 middleware 置換） | `graph.py:1066-1071` |
| **Tail** | `ToolSearchMiddleware` | 呼び出し側 `middleware` に `name == "ToolSearchMiddleware"` がある場合（`SkillsMiddleware` の後へ再配置） | `graph.py:216-218, 470-474, 1074` |
| **Tail** | `AnthropicPromptCachingMiddleware`（`_LazyAnthropicPromptCachingMiddleware`） | **無条件で常時追加**（非 Anthropic では no-op、`ttl="5m"` 既定） | `graph.py:1075`, `_prompt_caching.py:27-68, 138-149` |
| **Tail** | `BedrockPromptCachingMiddleware` / `FireworksPromptCachingMiddleware` / `OpenAIPromptCachingMiddleware` | 各パッケージがインストール済みの場合のみ追加 | `_prompt_caching.py:94-149` |
| **Tail** | `MemoryMiddleware` (`add_cache_control=True`) | `memory` 指定時 | `graph.py:1076-1085` |
| **Tail** | `HumanInTheLoopMiddleware` | `interrupt_on` または `mode="interrupt"` の `permissions` がある場合 | `graph.py:1086-1091` |
| **Tail** | `UnsupportedContentMiddleware` | 常時 | `graph.py:1092` |
| **Tail** | `ModelRefusalMiddleware` | 常時 | `graph.py:1094` |
| **Tail** | `_ToolExclusionMiddleware` | profile に `excluded_tools` がある場合 | `graph.py:1110-1111` |

> [!IMPORTANT]
> **`TodoListMiddleware` に関する重要な事実（`0.7.56`）**:
> 旧バージョンと異なり、`deepagents==0.7.56` の**既定スタックに `TodoListMiddleware` は含まれない**。ただし `subagents.py:458` の `_EXCLUDED_STATE_KEYS` には互換の名残として `"todos"` が残っており、`TodoListMiddleware` 自体は `langchain.agents.middleware.TodoListMiddleware` に**オプション**として存在する（ツール `write_todos` 1 本 + 専用システムプロンプト）。

### 2.3 `BackendProtocol` と標準 Backend 実装

- **Import path**:
  - `from deepagents.backends.protocol import BackendProtocol, SandboxBackendProtocol, BackendConsumer`（`deepagents/backends/protocol.py:404, 821, 915`）
  - 再エクスポート: `from deepagents.backends import BackendProtocol, BackendConsumer, StateBackend, FilesystemBackend, StoreBackend, CompositeBackend, LocalShellBackend, ContextHubBackend, LangSmithSandbox`（`deepagents/backends/__init__.py:1-24`）
- **`BackendProtocol` の全 18 メソッド**（同期 9 + 非同期 9、`protocol.py:436-817`）:
  - 同期: `ls(path) -> LsResult`, `read(file_path, offset=0, limit=2000) -> ReadResult`, `grep(pattern, path=None, glob=None, *, max_count=None, ignore_case=False) -> GrepResult`, `glob(pattern, path=None) -> GlobResult`, `write(file_path, content) -> WriteResult`, `edit(file_path, old_string, new_string, replace_all=False) -> EditResult`, `delete(file_path) -> DeleteResult`（任意）, `upload_files(files: list[tuple[str, bytes]]) -> list[FileUploadResponse]`, `download_files(paths: list[str]) -> list[FileDownloadResponse]`
  - 非同期（`asyncio.to_thread` デフォルトラッパー）: `als`, `aread`, `agrep`, `aglob`, `awrite`, `aedit`, `adelete`, `aupload_files`, `adownload_files`
- **`SandboxBackendProtocol(BackendProtocol)` 追加 3 メンバ**（`protocol.py:915-970`）:
  - `id`（property `-> str`）, `execute(command: str, *, timeout: int | None = None) -> ExecuteResponse`, `aexecute(...) -> ExecuteResponse`
- **`BackendConsumer`（`@runtime_checkable Protocol`）**: `bind_backend(self, backend: BackendProtocol) -> None`（`protocol.py:820-830`）
- **主要実装の `__init__` シグネチャとデフォルト**:
  - `StateBackend()`（**既定バックエンド**、`graph.py:774`、`backends/state.py:38-51`）: LangGraph `files` チャネル経由で `CONFIG_KEY_READ`/`CONFIG_KEY_SEND` を操作（グラフ実行外では `RuntimeError`）。
  - `FilesystemBackend(root_dir=None, virtual_mode=True, max_file_size_mb=10)`（`backends/filesystem.py`）
  - `StoreBackend(*, namespace: Callable[[Runtime[Any]], tuple[str, ...]], store: BaseStore | None = None)`
  - `CompositeBackend(default, routes, *, artifacts_root="/")`
  - `LocalShellBackend(root_dir=None, *, virtual_mode=True, timeout=120, max_output_bytes=100000, env=None, inherit_env=False)`
  - `ContextHubBackend(identifier, *, client=None)` / `LangSmithSandbox(sandbox)`

STRATA-ReAct の `HandleStore` は `upload_files`/`download_files` および `write`/`read`（`ReadResult.file_data["content"]`）を duck-type し、`StateBackend` のようなグラフ外エラーや `NotImplementedError` にも安全にフォールバックすることで、`BackendProtocol` と疎結合に連携できる。

---

## 3. 実測 `tiktoken` 静的トークン・フットプリント

`create_deep_agent()` のデフォルトツール 9 本（`FilesystemMiddleware` 8 本 + `general-purpose` 付き `SubAgentMiddleware` の `task` 1 本）および主要プロンプト定数を、`tiktoken==0.14.0`（`cl100k_base` / `o200k_base`）および `json.dumps(..., sort_keys=True, ensure_ascii=False)` で実測した。

### 3.1 デフォルト内蔵ツールの JSON Schema トークン数

| ツール名 | OpenAI Schema (chars) | `cl100k_base` | `o200k_base` | 備考 |
| :--- | ---: | ---: | ---: | :--- |
| `ls` | 290 | 74 | 74 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `read_file` | 1,602 | 396 | 393 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `write_file` | 735 | 177 | 177 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `edit_file` | 1,075 | 254 | 254 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `delete` | 636 | 146 | 146 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `glob` | 1,771 | 467 | 465 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `grep` | 2,633 | 645 | 642 | `TOOLS_EXCLUDED_FROM_EVICTION` |
| `execute` | 1,020 | 244 | 245 | 20k tok 超のみ退避対象 |
| `task` | 1,952 | 415 | 411 | 既定 `general-purpose` 1 件含む |
| **合計（OpenAI JSON 配列・9 本）** | **11,732** | **2,820** | **2,809** | 個別合計: 2,818 / 2,807 |
| **合計（Anthropic JSON 配列・9 本）** | **11,444** | **2,739** | **2,728** | `convert_to_anthropic_tool` |

### 3.2 システムプロンプトおよびオプション Middleware の静的コスト

| 構成要素 | chars | `cl100k_base` | `o200k_base` | 出現条件 |
| :--- | ---: | ---: | ---: | :--- |
| `anthropic:claude-sonnet-4-6` suffix | 1,455 | 275 | 275 | `profiles/harness/_anthropic_sonnet_4_6.py:32-43` |
| `anthropic:claude-opus-4-7` suffix | 2,148 | 417 | 417 | `_anthropic_opus_4_7.py` |
| `anthropic:claude-haiku-4-5` suffix | 1,455 | 275 | 275 | `_anthropic_haiku_4_5.py` |
| `openai_codex` suffix | 1,166 | 228 | 227 | `_openai_codex.py` |
| `_LEGACY_BASE_AGENT_PROMPT`（参考） | 2,258 | 472 | 460 | `0.7.0` で非推奨（既定では未使用） |
| `AsyncSubAgentMiddleware`（5 ツール） | 4,212 | 989 | 987 | `async` subagent 指定時 |
| `SKILLS_SYSTEM_PROMPT`（テンプレート） | 1,807 | 383 | 387 | `skills` 指定時（実スキル一覧は別加算） |
| `MEMORY_SYSTEM_PROMPT`（空プレースホルダ） | 5,120 | 1,102 | 1,093 | `memory` 指定時（`AGENTS.md` 本文は別加算） |
| `TodoListMiddleware`（`write_todos` スキーマ） | 4,369 | 982 | 978 | オプション（`deepagents 0.7.56` 既定外） |
| `TodoListMiddleware.system_prompt` | 1,370 | 286 | 285 | オプション（合計 **1,268 / 1,263 tok**） |
| `DEEPAGENTS_DEFAULT_SUMMARY_PROMPT` | 3,362 | 617 | 610 | 要約イベント発火時 |
| `TASK_TOOL_DESCRIPTION` / `DEFAULT_SUBAGENT_PROMPT` / `_FORK_TASK_PREAMBLE` | — | 217 / 55 / 109 | 213 / 55 / 109 | SubAgent / `mode="fork"` 関連 |

### 3.3 Out-of-the-Box 静的トークン合計（カスタムツール・`skills`・`memory` ゼロ時）

| 構成 | OpenAI 形式 (`cl100k` / `o200k`) | Anthropic 形式 (`cl100k` / `o200k`) |
| :--- | ---: | ---: |
| 素の汎用モデル（profile suffix なし） | **2,820 / 2,809** | **2,739 / 2,728** |
| `anthropic:claude-sonnet-4-6`（+suffix） | **3,095 / 3,084** | **3,014 / 3,003** |
| 上記 + `memory` テンプレ + `skills` テンプレ（本文除く） | **4,580 / 4,564** | **4,499 / 4,483** |
| 上記 + オプション `TodoListMiddleware` + `AsyncSubAgentMiddleware` | **6,837 / 6,814** | — |

さらに実業務で MCP / ドメインツール 20〜50 本を登録すると、**1 ツールあたり ~200〜400 トークン**の JSON スキーマがそのまま wire 先頭（byte-0）に積まれるため、**開始時点で 8,000〜20,000+ トークンの静的固定費**が毎ターン課金・attention 圧迫を引き起こす。

---

## 4. ReAct および `deepagents==0.7.56` の 5 大構造的ボトルネック

### ボトルネック 1: 観測値の値渡し（Pass-by-Value）肥大化と $O(T^2)$ Prefill 増大

- 従来の ReAct では各ツールの生出力 $O_t$ がそのまま `ToolMessage` として会話履歴へ追記されるため、総 prefill トークン数は $T$ ターンで $\sum_{t=1}^{T} (S_0 + \sum_{j<t} |O_j|) = \Theta(T^2 \bar{O})$ に膨張する。
- `deepagents==0.7.56` の `FilesystemMiddleware` は退避機能を持つが、ソースコード上は以下の限界がある:
  1. 退避閾値 `_tool_token_limit_before_evict = 20000`（`NUM_CHARS_PER_TOKEN=4` で **80,000 文字相当**、`middleware/filesystem.py:1214, 2016`）、`_human_message_token_limit_before_evict = 50000`（**200,000 文字相当**）と極めて巨大。
  2. `TOOLS_EXCLUDED_FROM_EVICTION = ('ls', 'glob', 'grep', 'read_file', 'edit_file', 'write_file', 'delete')`（`middleware/filesystem.py:1867`）のため、**大半のファイル探索・読込ツールの出力は一切自動退避されない**。
  3. 退避された場合でも `_create_content_preview`（`middleware/_message_eviction.py:42, 115-157`）が head 5 行 + tail 5 行（各行最大 1,000 文字、最大 ~10,000 文字）のテキストプレビューをコンテキストへ埋め込み、再参照手段は `read_file(offset, limit)` のみ。**フィルタ・結合・差分・集計をゼロトークンで行う Data-Plane 演算子が存在しない**。
  4. `_blob_offload.py` はバイナリを SHA-256 退避する一方、モデル呼び出し時に base64 へ再水和（`_hydrate_messages`）する。
- **STRATA-ReAct の解（Pillar I: Symbolic Handle Store + `dp.*`）**: すべてのバルク出力を SHA-256 重複排除付き `$hN` レジスタへ即時オフロードし、Control Plane には `HandleDigest`（約 35〜60 トークン）のみ返す。フィルタ・スライス・JSON 抽出・集計・結合・差分は純 Python のゼロトークン `dp.*` 演算子（実測サブミリ秒）で Data Plane 内で完結する。

### ボトルネック 2: 1-hop 逐次レイテンシ（Sequential Round-Trip Tax）

- 通常の ReAct ループは「1 思考 $\to$ 1 ツール実行 $\to$ LLM 再呼び出し」で $N$ 依存ホップに $N$ 回の TTFT + decode を要する。
- `claude-sonnet-4-6` プロファイルは `<use_parallel_tool_calls>` を促すが（`_anthropic_sonnet_4_6.py:33-35`）、**データ依存関係のあるチェーン**（例: `search_logs -> filter -> parse_json -> aggregate`）は依然として複数 LLM ターンへ分断される。また `read_file` と `grep` の結果を検証する **事前条件ガード** がなく、空結果・エラーを後続ステップへ流してから LLM ターンを浪費する。
- **STRATA-ReAct の解（Epistemic Action Graph: EAG）**: `$node_id` / `$node_id.<attr>` 参照でエッジを自動推論する有界マイクロ DAG を 1 ターンで投入し、独立ブランチを `asyncio` で並列実行、依存チェーンを Data Plane 内で即座に直列・並列処理する。`EpistemicGuard`（`abort_branch` / `abort_all`）と `speculative=True` ヘッジング並列キャンセルにより、誤経路の早期遮断とテールレイテンシ削減を同時に達成する。

### ボトルネック 3: ツールスキーマ肥大化 vs. Prefix-Cache 無効化パラドックス

- プロバイダ API の正規プロンプト直列化順序は `[tools_json][system_prompt][messages...]` であり、`tools_json` は **byte-0（最先頭）** に位置する。
- **Eager 方式**（全 50 ツール登録）は毎ターン数千〜数万トークンを圧迫する一方、**従来の動的 Tool RAG**（ターン毎に `tools` 配列を書き換える方式）は byte-0 を破壊し **KV キャッシュを 100% 無効化**する。
- `deepagents==0.7.56` は `langchain.agents.middleware.ToolSearchMiddleware`（`loading="bind"|"dispatch"|None|"native"`）および `middleware/_tool_disclosure.py`（`mid_conversation_tools` 対応モデル向けのインライン `tool_addition` / `additional_tools` 挿入）という進歩を持つが、以下の構造的限界が残る:
  1. `ToolSearchMiddleware` の既定 `loading="bind"` はロードしたツールを `request.tools` へ追記する（`mid_conversation_tools` 非対応モデルでは **byte-0 キャッシュ全破棄**）。
  2. `mid_conversation_tools` 対応モデルや `loading="dispatch"`（`tool_search` + `call_tool`）でツール配列を不変にしても、**(a) ツール探索のための余分な LLM ターンが必ず発生**し、**(b) 取得した冗長 JSON スキーマが `messages` 内に単調蓄積されアンロードされない**。
  3. `call_tool(name, arguments)` は単発呼び出しであり、DAG 並列化・Handle 連携・ゼロトークン演算子を持たない。
- **STRATA-ReAct の解（Pillar II: Constant-Prefix 3-Tool Kernel ABI）**: 登録ツールが 5 本でも 100 本でも、wire 先頭のツール配列は **バイト単位で完全不変な 3 ツール**（`execute_eag`, `inspect_handle`, `delegate_wave`）に固定する。全ツール索引は不変 `Tier 0` の超圧縮シグネチャディレクトリ（1 ツール ~8–15 トークン）に置き、詳細 JSON スキーマは `$h_tool_catalog` としてオンデマンド `inspect_handle` 参照する。探索ターン不要かつ byte-0 キャッシュ破損ゼロ。

### ボトルネック 4: 鋸歯状（Sawtooth）要約 KV-Cache 無効化クリフと Todo ターン浪費

- `deepagents==0.7.56` の `create_summarization_middleware`（`middleware/summarization.py:325-356, 2165`）は、既定で `trigger=("fraction", 0.85)`（profile 未設定時は `170,000` トークン）、`keep=("fraction", 0.10)`（または 6 メッセージ）、`trim_tokens_to_summarize=None` で発火する。
- 状態管理上は `_summarization_event` に記録し `state["messages"]` 本体を破壊しない工夫があるものの、**wire 送信直前の `_apply_event_to_messages`（`summarization.py:1129-1169`）が `[summary_msg, *messages[cutoff_idx:]]` へ先頭から再構成**し、さらに `_drop_bound_reasoning`（`summarization.py:627`）で保持メッセージ内の thinking/reasoning ブロックまで削除する。結果として要約発火のたびに **`system_prompt` 以降の KV キャッシュが 100% 無効化される鋸歯状（Sawtooth）クリフ**と、長大履歴に対する追加 LLM 要約コストが発生する。
- また、オプションの `TodoListMiddleware`（`write_todos`: 982/978 tok + system prompt 286/285 tok）を有効化すると、計画更新のたびに余分な LLM ターンとツール往復を消費する。
- **STRATA-ReAct の解（Pillar III: Radix-Invariant 4 層コンテキスト & 最適停止 Epoch Folding）**:
  - `Tier 0`（不変 Constitution + 圧縮ツール索引）と `Tier 1`（append-only 不変 `EpochCheckpoint` テープ）を先頭で永続ピン留めし、`Tier 2`（作業エポック）のみをエポック完了時に閉形式の最適停止条件（`should_fold_epoch`）で畳み込む。過去の `Tier 0 + Tier 1` ブロックは **1 バイトも書き換えない**ため、クリフ自体が消滅する。
  - 進捗管理は `execute_eag` の `goal_note` / `completed_subgoal` メタデータへ相乗りさせ、**追加ターン・追加スキーマ 0** を達成する。

### ボトルネック 5: コールドキャッシュ・散文媒介 SubAgent（`mode="fork"` との比較を含む）

- `deepagents==0.7.56` の既定 `SubAgent`（`mode="isolated"`）は、親とは異なる先頭 `system_prompt` と独自の `tools` 配列を持ち、`task(description=...)` に散文で文脈を再説明して起動する。結果として **Turn-1 の KV キャッシュヒット率は 0%**、返却値も自由散文の最終 `AIMessage`（構造検証なし）である。
- **`deepagents==0.7.56` の実験的 `mode="fork"` に対する批判的評価**（`graph.py:510-517, 937-942`, `middleware/subagents.py:54-94, 415-448`）:
  - `mode="fork"` は親の `system_prompt` をバイト同一に保ち、子の指示を `_FORK_INSTRUCTIONS_KEY` として末尾の `HumanMessage`（`_fork_messages` + 109 tok の `_FORK_TASK_PREAMBLE`）に配置することで、親のプレフィックス共有を狙う意欲的な機構である。
  - しかし以下の **5 つの本質的欠陥** が残る:
    1. **実験的機能**（`subagents.py:129-131`）であり、`skills` 定義禁止（`subagents.py:374-376`）、`AsyncSubAgentMiddleware` 併用禁止（`graph.py:221-235`）、再帰委譲拒否（`_FORK_RECURSION_REFUSAL`）。
    2. **肥大化した生履歴の丸ごと継承**: 親の Tier-2 に溜まった Pass-by-Value 観測値や試行錯誤ログを全子エージェントへそのまま複製・再読込させる。
    3. **契約型返却エンベロープの不在**: 既定では散文 `AIMessage` が返り、子だけに `response_format` を設定すると親とリクエスト構造が乖離して **キャッシュ再利用が阻害される** と公式 docstring 自体が警告している（`graph.py:514-517`）。
    4. **異種ツール定義との非両立**: 子ごとにツール一覧を絞ると先頭 `tools_json` が変わりキャッシュヒットを失う。
    5. **投機的ヘッジング・キャンセルや共有 `$hN` レジスタ連携がない**。
- **STRATA-ReAct の解（Late-Bound Tier 1.5 Fork-Join + `SubagentContractEnvelope`）**: すべての異種役割サブエージェントが **バイト完全同一の `Tier 0`（+ 任意で不変 `Tier 1`）と 3-Tool ABI** を共有し、役割固有プロンプトのみを **`Tier 1.5`** へ遅延注入する。親の肥大化した `Tier 2` を複製せず、バルク入力は `$hN` 参照で渡し、返却は型付き `SubagentContractEnvelope`（`status`, `digest`, `output_handles`, `confidence`）に統一する。これにより Turn-1 共有 Radix ヒットと低トークン契約協調を両立する。

---

## 5. 2022–2026 先行研究サーベイと比較マトリクス

### 5.1 主要先行研究の整理

1. **ReAct**（Yao et al., ICLR 2023, `arXiv:2210.03629`）: Thought-Action-Observation の逐次交互実行を確立したが、Pass-by-Value・1-hop 逐次・キャッシュ無自覚という 5 大ボトルネックの起点となった。
2. **Reflexion**（Shinn et al., 2023, `arXiv:2303.11366`）: 言語的自己反省メモリを追加したが、エピソード内/間の観測肥大化と逐次レイテンシは解消しない。
3. **ReWOO**（Xu et al., 2023, `arXiv:2305.18323`）: 計画（Planner）と実行（Worker）を分離し変数参照で中間観測を省いた先駆的研究。ただし**事前一括計画**であるため、実行時の epistemic surprise（空検索・例外・スキーマ変化）に対して計画全体が破綻する。
4. **LLMCompiler**（Kim et al., 2023, `arXiv:2312.04511`）: DAG 並列関数呼び出しでレイテンシを大幅に削減。しかし静的な出力流し込み・KV キャッシュ不変性・Epoch 圧縮・サブエージェント共有は扱わない。
5. **CodeAct**（Wang et al., 2024, `arXiv:2402.01030`）: 実行可能 Python コードをアクション空間とすることで表現力・合成性を向上。ただしコード生成コストとサンドボックス実行安全性の管理、プロンプトキャッシュ層設計は別課題として残る。
6. **SGLang / RadixAttention**（Zheng et al., 2023, `arXiv:2312.07104`）: サービング層で Radix Tree によるブロック単位の KV キャッシュ自動再利用を実現。STRATA-ReAct はこの Radix 構造（およびクラウド API の LCP キャッシュ）を**ハーネス層のバイト不変配置**で最大限に引き出す相補関係にある。
7. **Anthropic Programmatic Tool Calling (PTC) / Cloudflare Code Mode**（2025–2026 産業界標準化）: MCP のツールスキーマ爆発・中間 JSON 値渡し問題を「コード実行サンドボックス + Pass-by-Reference ハンドル」で緩和。STRATA-ReAct はこれを **型付き EAG マイクロ DAG + EpistemicGuard + ゼロトークン `dp.*` + 最適停止 Epoch 層 + Fork-Join KV 共有**へと一般化・理論化する。
8. **KVFlow**（Pan et al., 2025 / NeurIPS, `arXiv:2507.07400`）: マルチエージェントワークフローを Agent Step Graph としてモデル化し、LRU 退避の誤破棄を防ぐワークフロー認識 KV 退避・CPU→GPU 先読み（prefetch）を実現（SGLang 比で最大 1.83×〜2.19× 高速化）。ただし**推論エンジン層**のアプローチであり、ハーネス側の Pass-by-Value 削減やツール ABI 固定は対象外。
9. **Continuum**（Li et al., 2025 / ICLR Lifelong Agent Workshop, `arXiv:2511.02230`）: マルチターンツールの待ち時間で KV キャッシュが退避される問題に対し、**TTL（Time-to-Live）ピン留め**とプログラム単位 FCFS スケジューリングを導入。EAG によりツール往復自体をバッチ圧縮し待ち時間（TTL 超過リスク）を減らす STRATA-ReAct と直交・相補する。
10. **Context-Folding**（Sun et al., ICML 2026）: サブ軌道を能動的に分岐・要約してメインスレッドへ折り畳む **FoldGRPO**（RL 訓練）を提案。STRATA-ReAct は **追加学習なし（training-free）** の閉形式最適停止定理（`should_fold_epoch`）と append-only テープで KV キャッシュを維持しつつ同等のコンテキスト制御を達成する。
11. **TokenPilot**（Xu et al., Findings of EMNLP 2026）: テキスト削除と KV キャッシュ断絶のトレードオフに対し、Ingestion-Aware Compaction と Lifecycle-Aware Eviction を提案（LightMem2 統合）。STRATA-ReAct はそもそも生観測をコンテキストへ「取り込まない（Handle 化）」ことでより根本的に問題を回避し、局所退避ではなく不変 `Tier 1` 境界で折り畳む。
12. **Racer**（OpenReview 2026, *Recoverable KV Cache Management for Multi-Turn LLM Agents*）: 圧縮による軌跡ドリフト（compression-induced trajectory drift）に対し、重要 KV 保護とリスク検知・選択的復元を導入（なお同名別研究として KG 推論の *RACER* や投機的デコードの *RACER* が存在するが、本サーベイではエージェント KV 管理の *Racer* を比較対象とする）。STRATA-ReAct の `inspect_handle` によるオンデマンド可逆参照は、モデル層 KV 復元ではなくハーネス層の決定論的可逆参照に対応する。
13. **LRAgent**（Jeon et al., ICML 2026, `arXiv:2602.01053`）: Multi-LoRA マルチエージェントでベース重み由来 KV とアダプタ由来低ランク KV を分離共有し `Flash-LoRA-Attention` で高速化する。同一基盤モデル + Tier 1.5 遅延ロール注入を使う STRATA-ReAct とはレイヤが異なる（重み層 vs. プロンプト・ハーネス層）。

### 5.2 構造比較マトリクス（2022–2026 vs. STRATA-ReAct）

凡例: `◎` 体系的・本質的に解決 / `△` 部分的・条件付き対応 / `×` 未対応 / `—` 対象外（別レイヤ）

| 手法 / フレームワーク (年 / 出典) | Data Plane (値渡し回避・ゼロtok演算) | Action Graph (並列・Guard) | Tool ABI (byte-0 キャッシュ不変) | Context 寿命 (鋸歯回避) | SubAgent (KV 共有・契約返却) | 適用層 / 追加学習 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **ReAct** (2022, `2210.03629`) | × | × (1-hop) | × | × | × | Harness / 不要 |
| **Reflexion** (2023, `2303.11366`) | × | × | × | × | × | Harness / 不要 |
| **ReWOO** (2023, `2305.18323`) | △ (変数置換) | △ (一括計画・surprise脆い) | × | × | × | Harness / 不要 |
| **LLMCompiler** (2023, `2312.04511`) | × | ◎ (DAG並列, Guardなし) | × | × | × | Harness / 不要 |
| **CodeAct** (2024, `2402.01030`) | △ (コード内処理) | △ (任意コード実行) | △ | × | × | Harness / 任意 |
| **SGLang / RadixAttention** (2023, `2312.07104`) | — | — | — | △ (LRU依存) | △ (プレフィックス共有支援) | Serving / 不要 |
| **Anthropic PTC / CF Code Mode** (2025–26) | ◎ (Pass-by-Ref) | △ (コード制御, Guard弱) | ◎ (コード実行口固定) | × | × | Harness+Sandbox / 不要 |
| **KVFlow** (2025, `2507.07400`) | — | — | — | △ (退避・先読み) | ◎ (Step Graph KV管理) | Serving / 不要 |
| **Continuum** (2025, `2511.02230`) | — | — | — | △ (TTL ピン留め) | — | Serving / 不要 |
| **Context-Folding** (ICML 2026) | × | × | × | △ (分岐折畳, RL要) | △ (自己折畳) | Harness+RL / **要 (FoldGRPO)** |
| **TokenPilot** (EMNLP 2026) | △ (Ingestion圧縮) | × | × | ◎ (Cache整合退避) | × | Harness / 不要 |
| **Racer** (OpenReview 2026) | △ (選択KV保持) | × | △ (関連ツール保持) | ◎ (可逆KV復元) | × | Serving+KV / 不要 |
| **LRAgent** (ICML 2026, `2602.01053`) | — | — | — | — | ◎ (Multi-LoRA KV分離) | Serving Kernel / LoRA |
| **`deepagents==0.7.56`** (現行基準) | △ (20k超・一部除外・読込のみ) | △ (並列tool call促しのみ) | △ (`ToolSearch`/`mid_conv`も増大・追加ターン) | × (`_apply_event`でSawtooth再構築) | △ (`mode="fork"`実験的・生履歴複製・契約なし) | Harness / 不要 |
| **STRATA-ReAct (本研究)** | **◎ (`$hN` + SHA-256 + 7種 `dp.*`)** | **◎ (EAG + Guard + Hedge)** | **◎ (3-Tool ABI byte-0完全不変)** | **◎ (Tier 0/1不変 + 最適停止Fold)** | **◎ (Tier 1.5共有 + 型付きEnvelope)** | **Harness / 不要** |

---

## 6. STRATA-ReAct がもたらす統合的優位性と次フェーズへの示唆

1. **既存ハーネス・サービング基盤との直交性**: STRATA-ReAct は重み更新やカスタム GPU カーネルを一切要求せず、SGLang RadixAttention / KVFlow / Continuum の**上層（ハーネス層）**で動作する。`deepagents==0.7.56` とも `BackendProtocol` 経由で疎結合に共存できる。
2. **「1 軸最適化」の限界突破**: 先行研究の多くは (a) 値渡し削減（PTC/Code Mode）、(b) DAG 並列（LLMCompiler）、(c) キャッシュ整合圧縮（TokenPilot/Racer）、(d) KV 共有（KVFlow/LRAgent）のいずれか 1 軸に集中していた。STRATA-ReAct は **3-Tool ABI（byte-0 固定）× `$hN` + `dp.*`（Tier-2 抑制）× EAG+Guard（ターン数と TTL 超過リスク圧縮）× Append-Only Tier 1（鋸歯クリフ排除）× Tier 1.5 Fork-Join（共有ルートヒット）** の 5 要素が互いに増幅し合う設計である。
3. **Wave 2 実装・評価への引き継ぎ要点**:
   - ベンチマーク比較ベースラインには、`deepagents==0.7.56` の正確なデフォルト構造（`FilesystemMiddleware` 20k 閾値・除外リスト、`SummarizationMiddleware` 85% / 170k トークン再構築、`SubAgentMiddleware` の `isolated` と `mode="fork"` の両方、および `ToolSearchMiddleware` の `bind` / `dispatch`）を忠実にモデル化する。
   - すべてのトークン/コスト/レイテンシ計測は、本レポートと同一の `tiktoken` (`cl100k_base` / `o200k_base`) および `src/strata_react/physics.py` の厳密な LCP / Radix-Tree エンジン上で行う。
   - 理論限界（1 ステップ単純質問、surprise 確率 $p_s \to 1$、極小ツールセット、全文精読必須の非構造化散文）は [02_theoretical_framework_and_math.md](02_theoretical_framework_and_math.md) と整合させ、誠実にアブレーション・限界報告する。

---

## 付録: 再現コマンドと実測ログ出典

- 環境構築・ネイティブ検証:
  ```powershell
  uv sync --python 3.13
  .\.venv\Scripts\python.exe -c "import deepagents, langchain_core.tools, langgraph, tiktoken, regex, uuid_utils; print('OK', deepagents.__version__, 'regex:', regex.__version__, 'uuid_utils:', uuid_utils.__version__)"
  ```
- 監査対象実ファイル（`.venv\Lib\site-packages\deepagents\`）:
  - `__init__.py`
  - `graph.py`
  - `backends/protocol.py`
  - `backends/state.py`
  - `middleware/filesystem.py`
  - `middleware/_message_eviction.py`
  - `middleware/_blob_offload.py`
  - `middleware/subagents.py`
  - `middleware/async_subagents.py`
  - `middleware/summarization.py`
  - `middleware/_prompt_caching.py`
  - `middleware/_tool_disclosure.py`
  - `profiles/harness/_anthropic_sonnet_4_6.py`
