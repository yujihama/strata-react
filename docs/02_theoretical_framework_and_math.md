# STRATA-ReAct 理論的枠組みと数理モデル

本文書では、ReAct・ReWOO・LangChain `deepagents` の構造的ボトルネックを KV-cache・トークン課金・クリティカルパス遅延の物理法則に基づいて定式化し、STRATA-ReAct の 4 つの設計原理（Epistemic Horizon Principle、Optimal Epoch Folding Theorem、Radix Prefix-Sharing、Self-Hosted TTL/HBM Eviction）および理論的失敗境界を厳密に導出する。すべての式は [physics.py](../src/strata_react/physics.py) に実装されたバイト/トークン厳密シミュレータと 1 対 1 で対応する。

---

## 1. 正規ワイヤ表現と KV-Cache 物理モデル

### 1.1 正規直列化順序（Canonical Wire Format）

各 LLM 呼び出し $t \in \{1, \dots, T\}$ の入力トークン列 $X_t \in \mathcal{V}^{N_t}$ は、実プロバイダのプレフィックス構成に合わせて以下の連結順序で直列化される。

$$
X_t = \underbrace{T_t}_{\text{serialized\_tools\_json}} \;\|\; \underbrace{S_t}_{\text{system\_prompt}} \;\|\; \underbrace{M_{t,0} \| M_{t,1} \| \dots \| M_{t,m_t-1}}_{\text{messages}}
$$

この順序により、先頭（byte-0）にある $T_t$ が 1 バイトでも変化すると、位置 $0$ 以降のすべての KV ブロックが無効化される。

### 1.2 Longest-Common-Prefix（LCP）およびブロック整合ヒット

過去の呼び出し履歴が保持する有効（TTL 未期限切れかつ HBM から未退避）なプレフィックス集合を $\mathcal{C}_t$、プロバイダの最小キャッシュ長を $L_{\min}$、ブロックアライメント幅を $B$ とする。

- **自動ブロック整合型（OpenAI / Gemini / vLLM-SGLang Radix）**
  連鎖ハッシュ $h_k = H(h_{k-1} \,\|\, X_t[kB : (k+1)B])$ により、先頭から連続一致するブロック数 $k^*$ を求める。
  $$
  N_t^{\text{hit}} = \begin{cases} k^* B & \text{if } k^* B \ge L_{\min} \\ 0 & \text{otherwise} \end{cases}
  $$
  アライメント済み全長 $N_t^{\text{align}} = \lfloor N_t / B \rfloor B$ が $L_{\min}$ 以上なら $N_t^{\text{write}} = N_t^{\text{align}} - N_t^{\text{hit}}$、$N_t^{\text{uncached}} = N_t - N_t^{\text{align}}$ となる。

- **明示的ブレークポイント型（Anthropic）**
  最大 $K_{\max} = 4$ 個の `cache_control` ブレークポイント集合 $\mathcal{B}_t \subseteq \{0, \dots, N_t\}$ のうち $b \ge L_{\min}$ のみ有効化される。
  $$
  N_t^{\text{hit}} = \max \bigl(\{0\} \cup \{ |P| \mid P \in \mathcal{C}_t,\; |P| \ge L_{\min},\; X_t[:|P|] = P \}\bigr)
  $$
  最大有効ブレークポイント $b_{\max} = \max(\{0\} \cup \{b \in \mathcal{B}_t \mid b \ge L_{\min}\})$ に対し、書込位置を $w = \max(b_{\max}, N_t^{\text{hit}})$ として $N_t^{\text{write}} = w - N_t^{\text{hit}}$、$N_t^{\text{uncached}} = N_t - w$ となる。

### 1.3 プロバイダ物理パラメータ（`PROVIDER_PROFILES`）

| プロバイダ | Tokenizer | $L_{\min}$ | $B$ | TTL (ms) | Input / Write / Hit / Output ($/1M tok) | TTFT / Decode |
|---|---|---:|---:|---:|---|---|
| `anthropic_sonnet` | `cl100k_base` | 1024 | 1 (最大4 BP) | 300,000 | 3.00 / 3.75 / 0.30 / 15.00 | uncached: $180 + 45\frac{N_p}{1000}$, cached: $120 + 6\frac{N_h}{1000} + 45\frac{N_p}{1000}$, decode: $14 N_o$ |
| `openai_gpt4o_class` | `o200k_base` | 1024 | 128 | 300,000 | 2.50 / 2.50 / 1.25 / 10.00 | uncached: $170 + 40\frac{N_p}{1000}$, cached: $115 + 5.5\frac{N_h}{1000} + 40\frac{N_p}{1000}$, decode: $11 N_o$ |
| `gemini_pro_class` | `o200k_base` | 1024 | 128 | 300,000 | 1.25 / 1.25 / 0.3125 / 10.00 | uncached: $210 + 32\frac{N_p}{1000}$, cached: $135 + 4.5\frac{N_h}{1000} + 32\frac{N_p}{1000}$, decode: $12 N_o$ |
| `vllm_sglang_radix` | `cl100k_base` | 16 | 16 | 30,000 (`gpu_cache_ttl_ms`) | 0.40 / 0.40 / 0.04 / 1.20 | uncached: $45 + 22\frac{N_p}{1000}$, cached: $25 + 2.5\frac{N_h}{1000} + 22\frac{N_p}{1000}$, decode: $7 N_o$ |

ここで $N_p = N_t^{\text{uncached}} + N_t^{\text{write}}$（再プレフィル対象トークン数）、$N_h = N_t^{\text{hit}}$、$N_o$ は出力トークン数である。単一呼び出しのコストおよび遅延は以下で計算される。

$$
C_t = 10^{-6}\bigl(p_{\text{in}} N_t^{\text{uncached}} + p_w N_t^{\text{write}} + p_h N_t^{\text{hit}} + p_o N_t^{\text{out}}\bigr), \qquad
L_t = \mathrm{TTFT}_t + d \cdot N_t^{\text{out}} + L_t^{\text{tool}}
$$

並列波動識別子 `parallel_wave_id` を共有する集合 $\mathcal{W}_g$ に対し、総遅延 $\sum_t L_t$ とクリティカルパス遅延は以下で区別される。

$$
L_{\text{crit}} = \sum_{t:\,\text{seq}} L_t + \sum_{g} \max_{t \in \mathcal{W}_g} L_t
$$

---

## 2. 既存アーキテクチャの数学的批判

### 2.1 ReAct: $O(T^2)$ プレフィル膨張と $O(T)$ 逐次遅延

初期静的プレフィックス長を $P_0 = |T_0| + |S_0|$、1 ターンあたりに追加される平均ツール観測値渡し（pass-by-value）トークン数を $\bar{o}$、思考・行動出力長を $\bar{a}$ とし、1 ターン増加分を $\Delta = \bar{o} + \bar{a}$ とする。ReAct は $T$ ステップの間、過去の全観測値を履歴に保持し続けるため、ターン $t$ の入力長は $N_t = P_0 + (t - 1)\Delta$ となる。

累積入力トークン数は:

$$
\sum_{t=1}^{T} N_t = T P_0 + \frac{T(T - 1)}{2} \Delta = \Theta(T^2 \Delta)
$$

仮に KV-cache ヒット率が完璧であっても、キャッシュ読込単価 $p_h > 0$ とアテンション帯域負荷は累積 $\Theta(T^2 \Delta)$ で増大する。さらに観測が巨大（$\bar{o} \sim 2\text{k} \text{--} 10\text{k}$）な場合、$p_h = 0.1 p_{\text{in}}$ でも $T=20$ で実質コストが未キャッシュの単発読込の $19\text{--}20\times$ に到達する。加えて 1 ターン 1 ツール依存の逐次ループであるため、クリティカルパス遅延は $L_{\text{crit}}^{\text{ReAct}} = \sum_{t=1}^T (L_t^{\text{LLM}} + L_t^{\text{tool}}) = \Omega(T)$ から削減できない。

### 2.2 ReWOO: Epistemic Surprise 確率 $p_s$ 下での崩壊

ReWOO は全 $K$ ステップの実行計画を 1 ターンで先読み生成し、観測を見ずに全ノードを実行する。各ステップが事前の想定（空結果でない、件数上限内、期待スキーマ保持など）を満たさない **epistemic surprise** 確率を独立同分布で $p_s \in (0, 1)$ とおく。

計画全体が無傷で完遂する確率は指数的に減衰する:

$$
\Pr[\text{no surprise in } K \text{ steps}] = (1 - p_s)^K
$$

例えば $p_s = 0.2$ のとき $K = 8$ での完遂確率は $0.8^8 \approx 0.168$（83% 超が途中で破綻）となる。最初の破綻ステップまでに完了した有効ステップ数の期待値は打切り幾何級数で与えられる:

$$
\mathbb{E}[U(K)] = \sum_{j=0}^{K-1} (1 - p_s)^j = \frac{1 - (1 - p_s)^K}{p_s}
$$

したがって、ガード無しの ReWOO が無駄に実行する期待ステップ数は:

$$
\mathbb{E}[W_{\text{ReWOO}}(K)] = K - \frac{1 - (1 - p_s)^K}{p_s}
$$

たとえば $p_s = 0.2, K = 8$ では $\mathbb{E}[U] \approx 4.16$ に対し $\mathbb{E}[W_{\text{ReWOO}}] \approx 3.84$ ステップ（約 48%）が無駄なツール呼出・コンテキスト汚染となる。

### 2.3 LangChain `deepagents` の 3 つの構造的欠陥

1. **鋸歯状要約クリフ（Sawtooth Summarization Cliff）**
   時刻 $\tau$ でメッセージ配列の前方・中央を要約文 $R$（$|R| \ll |M_{0:m}|$）へ置換すると、位置 $P_0$ 以降の全トークンで LCP が破断する。その時点のキャッシュ損失（再書込ペナルティ）は、直前プレフィル長 $N_{\tau-1}$ から $P_0$ を除いた再構築および要約直後の新履歴書込であり、Anthropic では書込係数 $c_w = 1.25$ が課される。要約が周期 $D$ ごとに発生すると、ヒット率が $1 \to \frac{P_0}{N_\tau} \to 1 \to \dots$ と鋸歯状に急落する。
   $$
   C_{\text{cliff}} \approx c_w \bigl(|R| + |M_{\text{tail}}|\bigr) - c_h \bigl(|M_{0:m}| + |M_{\text{tail}}|\bigr)
   $$
   特に $|M_{\text{tail}}|$（要約されない直近履歴）とツールスキーマ変化が重なる場合、再書込費用が節約分を上回り得る。

2. **スキーマ肥大 vs. 動的 Tool RAG のパラドックス**
   ツール数 $M$、1 ツール平均スキーマ長 $\bar{s}$ に対し:
   - **Eager 全量注入**: $P_0 = M \bar{s} + |S_0|$ が全 $T$ ターンに掛け算され、固定キャッシュ費が $T \cdot c_h \cdot M \bar{s}$ に膨張する。
   - **動的 Tool RAG**: 毎ターン `tools_json` 集合 $T_t \ne T_{t-1}$ を差し替えると、正規ワイヤ表現の **byte-0** が変異し、$N_t^{\text{hit}} = 0$（0% ヒット）となる。その結果、ターン費用が $c_h (P_0 + H_t)$ から $c_w (P_0 + H_t)$（Anthropic で **12.5 倍** の単価ジャンプ）へ跳ね上がる。

3. **コールドキャッシュ散文媒介サブエージェント（Cold Subagent Fork）**
   親が子エージェント $j \in \{1, \dots, F\}$ を起動する際、子専用の役割プロンプト $S^{(j)} \ne S_0$ を先頭 token-0 に配置すると、親と子の間で $P_0$ のキャッシュ共有が完全に失われる。
   $$
   N_{\text{hit}}^{\text{cold}} = 0 \implies C_{\text{fork}}^{\text{cold}} = F \cdot c_w \bigl(|T_0| + |S^{(j)}| + |M^{(j)}|\bigr)
   $$
   並列数 $F$ に比例して未キャッシュ・プレフィル遅延と課金が線形爆発する。

---

## 3. STRATA-ReAct の理論的基盤

### 3.1 Epistemic Horizon Principle（最適 EAG 深さ $k^*$）

STRATA-ReAct は 1 回の制御プレーン思考で、深さ $k$ のマイクロ DAG（Epistemic Action Graph: EAG）と各ノードの決定的ガード（`EpistemicGuard`）を発行する。1 ターンあたりの制御プレーン固定オーバーヘッド（LLM プレフィル + 計画デコード、キャッシュヒット時基準）を $C_{\text{turn}} \ge 0$、サプライズ時のアボート・再計画・投機的無駄コスト係数を $c_w \ge 0$ とする。

有効ステップ 1 つあたりの期待コスト（`physics.optimal_eag_horizon` の目的関数）は次式で与えられる:

$$
J(k; p_s, C_{\text{turn}}, c_w) = \frac{C_{\text{turn}} + c_w \bigl(k - \mathbb{E}[U(k)]\bigr)}{\mathbb{E}[U(k)]}, \qquad \mathbb{E}[U(k)] = \begin{cases} k & p_s = 0 \\ \dfrac{1 - (1 - p_s)^k}{p_s} & 0 < p_s < 1 \\ 1 & p_s = 1 \end{cases}
$$

最適認識ホライズン（Optimal Epistemic Horizon）は:

$$
k^* = \arg\min_{k \in \{1, \dots, k_{\max}\}} J(k; p_s, C_{\text{turn}}, c_w)
$$

**連続補間性（境界極限）**:
1. **$p_s \to 0$（決定論的環境）**: $\mathbb{E}[U(k)] \to k$、無駄項 $\to 0$ となり $J(k) = C_{\text{turn}}/k$。よって $k^* = k_{\max}$（**ReWOO に一致**）。
2. **$p_s \to 1$（極端な不確実環境）**: $\mathbb{E}[U(k)] \to 1$、無駄項 $\to k - 1$ となり $J(k) = C_{\text{turn}} + c_w (k - 1)$。よって $k^* = 1$（**純粋 ReAct に一致**）。
3. **Epistemic Guard の効果**: ガード無し（ReWOO）の $c_w^{\text{ReWOO}}$ は後続依存ノードの全実行 + 大規模観測汚染を含むのに対し、決定的ガードで即時枝刈りする EAG は依存枝をスキップするため実効 $c_w^{\text{EAG}} \ll c_w^{\text{ReWOO}}$ となり、同じ $p_s$ の下でより大きな $k^*$ を安全に享受できる。

### 3.2 Optimal Epoch Folding Theorem（最適エポック畳み込み定理）

STRATA-ReAct のコンテキスト階層は **Tier 0**（不変 ABI + 不変システム指示）、**Tier 1**（append-only 不変 `EpochCheckpoint` 列）、**Tier 2**（現在の揮発ワーキングセット長 $W$）に分離される。

残り予想ターン数を $H \in \mathbb{Z}_{\ge 1}$、新規 Tier-1 チェックポイント長を $S$（既定 $\approx 55$ tok）、キャッシュ読込相対重みを $c_h = p_h / p_{\text{in}}$、書込相対重みを $c_w = p_w / p_{\text{in}}$ とする。Tier 0 と既存 Tier-1 ブロックは不変のまま保持されるため、両戦略で相殺される。

- **戦略 A（Fold せず Tier 2 を保持）**:
  既にキャッシュ済みの $W$ トークンを残り $H$ ターン読む。
  $$
  C_{\text{keep}}(W, H) = H \cdot c_h \cdot W
  $$
- **戦略 B（Tier 2 を Tier-1 へ append-only で畳み込む）**:
  初回ターンに新規チェックポイント $S$ を書込み（$c_w S$）、残り $H - 1$ ターンはキャッシュから読む（$(H-1)c_h S$）。
  $$
  C_{\text{fold}}(S, H) = c_w S + \max(H - 1, 0)\, c_h S
  $$

**定理（Epoch Folding Break-Even）**:
$H \ge 1$ かつ $c_h > 0$ のとき、純節約額 $\Delta C(W, H) = C_{\text{keep}} - C_{\text{fold}} > 0$（すなわち Fold が厳密に有利）となる必要十分条件は:

$$
W > W^*(H) = S \left( 1 + \frac{c_w - c_h}{H \cdot c_h} \right)
$$

（実装: `physics.should_fold_epoch`, `epoch_fold_savings`, `epoch_fold_breakeven_tokens`）

**数値例（$S = 55$ トークン）**:

| プロバイダ | $c_h$ | $c_w$ | $H=1$ | $H=3$ | $H=5$ | $H=10$ | $H \to \infty$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `anthropic_sonnet` | 0.10 | 1.25 | 687.5 | 265.8 | 181.5 | 118.3 | 55.0 |
| `openai_gpt4o_class` | 0.50 | 1.00 | 110.0 | 73.3 | 66.0 | 60.5 | 55.0 |
| `gemini_pro_class` | 0.25 | 1.00 | 220.0 | 110.0 | 88.0 | 71.5 | 55.0 |
| `vllm_sglang_radix` | 0.10 | 1.00 | 550.0 | 220.0 | 154.0 | 104.5 | 55.0 |

なお $H = 0$ または $c_h = 0$ のとき、Fold による将来回収は存在しないため $W^* = +\infty$（Fold しない）が厳密に最適となる。また Handle Pass-by-Reference（生ペイロード $B_{\text{raw}}$ ではなくコンパクトダイジェスト $d_h \approx 35\text{--}60$ tok を制御プレーンへ返す）を併用することで、そもそも Tier 2 膨張 $\bar{o}$ 自体を 1〜2 桁圧縮する。

### 3.3 Radix Prefix-Sharing（Fork-Join サブエージェント）と Constant-Prefix 3-Tool ABI

#### (a) Constant-Prefix 3-Tool ABI によるパラドックス解消

ツール空間のサイズが $M \gg 3$ であっても、LLM のワイヤ上に露出するツールスキーマを不変の最小 ABI（例: `exec_eag`, `peek`, `delegate` の 3 ツール、サイズ $P_{\text{ABI}} = O(1)$）へ固定し、実ツール群のディスパッチはランタイム側 EAG 実行エンジンへ隠蔽する。これにより:

- バイト位置 0 の $T_t \equiv T_{\text{ABI}}$ が全ターン・全エージェントで完全一致（**100% prefix 不変性**）。
- スキーマ費用は $O(M)$ から $O(1)$ へ削減され、かつ動的ツール選択による cache cliff が原理的に消滅する。

#### (b) Fork-Join サブエージェントの遅延ロール注入（Tier 1.5 Capsule）

$F$ 個の子サブエージェントが親と完全に同一の Tier 0（長 $P_0 = |T_{\text{ABI}}| + |S_0|$）を先頭に保持し、役割定義（長 $R_j$）と課題指示（長 $Q_j$）を後置のメッセージ領域（Tier 1.5 カプセル）に配置する。

- **コールドフォーク総コスト**: $C_{\text{cold}} = F \cdot c_w (P_0 + R_j + Q_j)$
- **Radix 共有フォーク総コスト**（親が $P_0$ を既に書込済みの場合）:
  $$
  C_{\text{shared}} = F \cdot \bigl(c_h P_0 + c_w (R_j + Q_j)\bigr)
  $$
- **絶対節約額**:
  $$
  C_{\text{cold}} - C_{\text{shared}} = F (c_w - c_h) P_0
  $$

$c_w = 1.25, c_h = 0.10$（Anthropic）では、$F$ 個のサブエージェント間で共有される Tier 0 部分のコストとプレフィル TTFT がそれぞれ約 **12.5 分の 1**（書込比）および約 **7.5 分の 1**（45 ms/1k vs. 6 ms/1k）に圧縮される。さらに子の戻り値は生履歴ではなく `SubagentContractEnvelope`（要約 + 出力ハンドル列）のみを親に返すため、親の Tier 2 汚染も $O(F)$ 個のコンパクトな要約で済む。

### 3.4 並列波動クリティカルパスとヘッジ実行

EAG 内の独立ノード群や Fork-Join サブエージェント集合 $\mathcal{W}_g$（要素数 $F$）が並列実行されるとき、波動の待ち時間は $\sum_{i=1}^F L_i$ から $\max_{i=1}^F L_i$ へ縮退する。また、同一の `hedge_group` に属する冗長候補 $r$ 個を並列投入し最速完了を採用できる場合、レイテンシは第 1 順序統計量 $L_{(1)} = \min(L_1, \dots, L_r)$ に従う（例: 独立指数分布 $L_i \sim \mathrm{Exp}(\lambda)$ なら平均遅延が $\frac{1}{\lambda}$ から $\frac{1}{r\lambda}$ へ短縮され、テールリスクが劇的に低下する）。

### 3.5 Self-Hosted RadixAttention（TTL 退避・HBM 容量制約）

`vllm_sglang_radix`（Continuum / KVFlow モデル）では、各 KV ブロック $b$ は直近アクセス時刻 $t_{\text{last}}(b)$ および所属エージェントのツール待機時間 $L^{\text{tool}}$ を受けて、未ピン留め（unpinned）ブロックが

$$
\max\bigl(t_{\text{now}} - t_{\text{last}}(b),\; \mathbb{I}[\text{owner}(b) = a]\, L^{\text{tool}}\bigr) > \mathrm{TTL}_{\text{GPU}}
$$

を満たすと退避され、再プレフィル費用が発生する。また総ブロック数が $C_{\text{HBM}}$（`hbm_capacity_blocks`）を超えると LRU 順に未ピン留めブロックから退避される。STRATA-ReAct が **Tier 0 / Tier 1 の短い共有プレフィックスをピン留め（または高頻度で参照維持）し、並列 EAG で待機時間を圧縮する** ことは、TTL 退避と HBM 圧迫の双方を同時に抑制し、高ヒット率を維持する物理的合理性を持つ。

---

## 4. 理論的失敗境界（STRATA-ReAct が勝たない条件）

以下の領域では、STRATA-ReAct の構造的オーバーヘッドが利得を上回るか、近似・参照化が不適切となるため、素朴な ReAct や単発プロンプトの方が合理的である。

1. **自明な 1 ステップクエリ（$T = 1$）**
   キャッシュ再利用が一切起きないため、Constant-Prefix ABI の説明コストや EAG 計画 JSON 生成トークンが純粋なオーバーヘッドとなる。`should_fold_epoch` も $H=0$ で常に `False` を返す。
2. **超高サプライズ率環境（$p_s \to 1$）**
   §3.1 の通り最適ホライズンは $k^* = 1$ に退化する。事前計画ノードの構築・ガード記述・再計画ループが逐次 ReAct の 1 ステップ実行と等価か、やや割高になる。
3. **極小ツールセット（$M \le 3$ かつ総スキーマ長が数百トークン以下）**
   Eager スキーマでも $P_0$ が最小キャッシュ長 $L_{\min} = 1024$ 未満で済むか無視できるほど小さく、Constant-Prefix ABI で間接化する利得が存在しない。
4. **逐語的精読が必須の非構造散文（ハンドル参照・ダイジェストが不適切）**
   契約書・文学作品・微細なニュアンス検証など、原文トークンを 1 語ずつアテンションで照合しないと正答できないタスクでは、`HandleDigest` への圧縮で必要情報が落ち、`peek` による全量読込が不可避となり Pass-by-Reference の圧縮利得が消失する。
5. **極短 TTL 下での長大逐次待機・キャッシュ非対応 API**
   ツール待機時間が毎回 $\mathrm{TTL}_{\text{GPU}}$ を超えて Tier 0 まで退避される場合や、プロバイダがプレフィックスキャッシュを一切提供しない場合（$c_h = c_w = 1$）、Epoch Folding の閾値は $W^*(H) = S$ に縮退する一方、Radix Prefix-Sharing のコスト利得は失われる（ただしハンドル圧縮による総入力トークン削減と並列波動クリティカルパス短縮は引き続き有効）。

---

## 5. 実装との対応表

| 理論概念 | 対応モジュール / シンボル |
|---|---|
| 共有契約（Handle / Guard / EAG / Checkpoint / Subagent） | [types.py](../src/strata_react/types.py) |
| 正規ワイヤ直列化 `[tools][system][messages...]` | `physics.serialize_canonical_wire` |
| 4 プロバイダ物理パラメータ | `physics.PROVIDER_PROFILES` / `get_provider_profile` |
| LCP / Radix 16-tok ブロック / 明示的 4 BP / TTL・HBM 退避 | `physics.CachePhysicsEngine` / `simulate_wire_trace` |
| 最適エポック畳み込み定理 | `physics.should_fold_epoch` / `epoch_fold_savings` / `epoch_fold_breakeven_tokens` |
| Epistemic Horizon Principle | `physics.optimal_eag_horizon` |
| 物理不変量・回帰テストスイート | [test_physics.py](../tests/test_physics.py) |
