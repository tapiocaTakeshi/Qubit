---
license: mit
language:
  - ja
  - en
library_name: pytorch
pipeline_tag: text-generation
tags:
  - qubit-ai
  - qbnn
  - apqb
  - quantum-inspired
  - transformer
  - japanese
  - text-generation
  - pytorch
model_name: Qubit AI
---

# Qubit AI

## 量子ビットに着想を得た、次世代のAI

Qubit AIは、**量子ビットの考え方とニューラルネットワークを組み合わせた量子インスパイアAI**です。

統計的な相関、量子状態の重ね合わせ、AIの確率的な振る舞いを、ひとつの計算モデルとして扱うことを目指しています。Qubit AIの中核には、調整可能擬似量子ビット（**APQB: Adjustable Pseudo Quantum Bit**）と、それをニューラルネットワークへ応用した**QBNN**があります。

> Qubit AIは、量子コンピュータ上で動作するAIではありません。  
> 古典コンピュータ上で、量子ビットや量子もつれから着想を得た計算構造を実装するAIです。

---

## Qubit AIのビジョン

現在のAIは、正確な回答と創造的な回答のバランスを、主にtemperatureなどの外部パラメータで調整します。

Qubit AIは、この「確定性」と「ゆらぎ」の関係を、モデル内部の状態として捉えます。

- 高い確信度：安定した、再現性の高い判断
- 高いゆらぎ：多様で、創造的な探索
- 状況に応じた調整：正確さと柔軟性の両立

Qubit AIが目指すのは、単にランダムな出力を生成することではありません。**文脈に応じて、慎重にも大胆にも振る舞えるAI**です。

---

## APQB：Qubit AIの基本単位

APQBは、内部角度 θ によって状態を連続的に調整する計算モデルです。

~~~text
|ψ⟩ = cosθ|0⟩ + sinθ|1⟩
~~~

APQBでは、相関 r ∈ [−1, 1] から角度 θ と補助座標 q を作ります（「APQB/QBNN 改訂版」論文（2026年10月9日）式(1)–(2)。以下、式番号は同論文、参照実装は `apqb_qbnn_v2.py`）。

~~~text
θ = ½·arccos r      (0 ≤ θ ≤ π/2)
r = cos(2θ) = ⟨Z⟩
q = sin(2θ) = √(1 − r²) = ⟨X⟩   （旧稿の T）
r² + q² = 1
~~~

r と q は単位円 r² + q² = 1 の上を連続的に動きます。q はこの状態族のコヒーレンス座標であり、AIのtemperatureそのものではありません。

| 概念 | Qubit AIでの意味 |
| :--- | :--- |
| θ | AI内部状態を調整するパラメータ |
| r | 相関（Z期待値）。確信度として使う場合は校正データとの対応を別途定義 |
| q（旧T） | コヒーレンス座標（温度そのものではない）。論文では温度を校正式 τ_AI = τ_min + (τ_max − τ_min)·q̄^γ（式(18)、参照実装 `apqb_qbnn_v2.calibrated_temperature`）で定義。現行の生成コード（`neuroquantum_layered.py`）の既定はステップ依存の正弦スケジュールで、q からは計算しない。`generate(temperature_mode="apqb")` を指定すると、最終ブロックの QBNN 層が記録した最終トークンの平均コヒーレンス η̄ = mean sech(h̃) を文脈内の分布で正規化した値 η̃ を使い、u = 1 − η̃ を同じ形の式 τ_min + (τ_max − τ_min)·u^γ に通して温度を決める。`neuroq_checkpoint.pt` では η̄ が高いほど予測エントロピーが低い（相関 −0.55）ので、モデルが迷うほど高温になる向きにしている（式(18)とは逆向き） |
| 0状態・1状態 | 二つの基本状態 |
| 重ね合わせ | 複数の可能性を保持する状態 |

### 平方根振幅座標 (n, φ, κ)

研究草稿「APQBにおける平方根振幅座標の定式化」（2026年10月17日、v0.1）は、APQB を n = 4P(1) ∈ [0, 4]、相対位相 φ、コヒーレンス係数 κ で表します。n は北極 |0⟩ からの弦距離の二乗（命題1）、r = 1 − n/2、η = √(n(4 − n))/2 は上の q と同じ量です。ρ(n, φ, κ) は任意の1量子ビット密度行列を表せます（命題2）。参照実装は `apqb_sqrt_amplitude.py`、検証は `tests/test_apqb_sqrt_amplitude.py` です。論文の範囲を超える一般ユニタリの回転則や位相緩和・振幅減衰の閉形式には、`[supplement]` と付記しています。

NeuroQuantum の `QBNNLayer` は、論文の式(11)–(12)（r = tanh s、η = sech s、dr/ds = η²）に基づいて、直近の forward の APQB 座標を記録します。

| 診断値 | 意味 |
| :--- | :--- |
| `apqb_n_mean` / `apqb_p1_mean` | s_raw = tanh(h̃) を r とみなしたときの平均 n と P(1) = n/4 |
| `apqb_eta_mean` | 平均コヒーレンス η̄ = mean sech(h̃) |
| `apqb_grad_gain` | 相関補正項の tanh 経路の勾配係数 η² の平均 |
| `apqb_saturation` | η² < 0.01（\|h̃\| ≳ 3）で勾配が 1% 未満になったユニットの割合 |

### 3次元ブロッホニューロン

`QBNNLayer`（既定 `bloch=True`、`NeuroQuantumConfig(qbnn_bloch=True, qbnn_bloch_rank=16)`）の各出力ニューロンは、z 座標 tanh(h̃) だけでなく、論文の式(6)のブロッホベクトルを持ちます。

~~~text
b_j = (κ_j η_j cos φ_j,  κ_j η_j sin φ_j,  z_j)
z_j = tanh h̃_j,  η_j = sech h̃_j,  n_j = 2(1 − z_j) = 4P(1)
φ_j, κ_j = 入力からの低ランク射影（κ = σ(·) ∈ (0, 1)）
Δ_j = (J_xᵀ s)_j x_j + (J_yᵀ s)_j y_j + (J_zᵀ s)_j z_j
~~~

‖b‖² = z² + κ²η² ≤ 1 なので、各ニューロンはつねに妥当な密度行列 ρ(n, φ, κ) に対応します（命題2）。z だけでは位相の違いによる干渉を区別できません（式(9)）。この位相情報を x, y 成分が運びます。J_z は従来の J です。J_x, J_y は低ランクで、ゼロから学習を始めます。そのため、1次元版のチェックポイントを読み込むと出力は1次元版と完全に一致します（欠けたパラメータは読み込み時に補われます）。追加されるパラメータは約2%です（`neuroq_checkpoint.pt` の構成で +1.05M）。

### 測定サンプリング

n = 4P(1)（論文の式(2)）を使い、QBNN の各ニューロンを計算基底で「測定」できます。測定したニューロンの z は期待値 1 − n/2 の代わりに、確率 P(1) = n/4 で −1、それ以外で +1 になります。E[測定値] = z なので平均は変わりません。測定したニューロンは位相とコヒーレンスを失います（x = y = 0）。既定では無効です。

~~~python
ai.generate(prompt, measurement_rate=0.5)          # 半分のニューロンを測定して多様性を加える
with ai.model.measurement(1.0):                    # 任意の forward で測定を有効にする
    logits = ai.model(tokens)
ai.measurement_uncertainty(prompt, shots=8)        # 測定ごとに貪欲生成し、答えの割れ方で迷いを測る
~~~

`measurement_uncertainty` は MC ドロップアウトと同じ考え方の不確かさ推定です。返り値は、回答の一致率（`answer_agreement`）、回答どうしの類似度（`answer_similarity`）、次トークンの相互情報量（`next_token.mutual_information`）です。`neuroq_checkpoint.pt` で6問を試すと、覚えている定型回答（「あなたは誰ですか？」など）では8回すべて同じ回答になり、提案や列挙を求める質問では一致率が 25〜50% に下がりました。ただし、割れることは誤りを意味しません（正しく答えた「日本の首都」も 50%）。次トークン1つだけの指標は、ほとんど差が出ませんでした。

### ガウス記号による n の整数化

`generate(n_floor=True)` または `with ai.model.n_floor():` で、各 QBNN ニューロンの n をガウス記号で ⌊n⌋ ∈ {0, 1, 2, 3, 4} に切り捨てます。z = 1 − ⌊n⌋/2 ∈ {1, ½, 0, −½, −1}、η = √(⌊n⌋(4 − ⌊n⌋))/2 となり、z² + η² = 1 なのでブロッホベクトルは球の内側に残ります。勾配は straight-through で連続値のものを流します。n は (0, 4) を動くので ⌊n⌋ = 4 は飽和時にしか現れず、切り捨てで n は平均約 0.5 小さくなります。`neuroq_checkpoint.pt` では ⌊n⌋ = 0, 1, 2, 3 がそれぞれ 19%, 30%, 31%, 21% で、予測の変化はごく小さい値でした（1位の予測の一致 98.3%）。

`NeuroQuantum.get_quantum_info()` はブロックごとにこれらを返します（3次元ニューロンでは κ の平均 `bloch_kappa_mean`、‖b‖ の平均 `bloch_norm_mean`、純度 (1 + ‖b‖²)/2 の平均 `bloch_purity_mean` も返します）。学習の終わりと対話モードの `/quantum` コマンドでも表示されます。どの値もチェックポイントには保存されません。

### 完全ブロッホ球と完全QBNN

**完全ブロッホ球**は、二葉双曲面と2つの半球体の組です。

- 二葉双曲面 ζ² − u² − v² = 1 の上の葉は、射影 P(q) = (u, v, 1)/ζ で北半球（|0⟩ 側）に移ります。下の葉は南半球（|1⟩ 側）に移ります。
- 偏極 m = tanh c を掛けた b = m·P(q) は、2つの半球体でブロッホ球体全体を覆います。
- 葉軸で測定すると、状態はどちらかの葉に収縮します。

完全QBNN は、このニューロンだけで隠れ層を作ったネットワークです。分類器 `CompleteQBNN` と、再帰型の文字言語モデル `CompleteQBNNLM` / `CompleteQBNNAI` があります。実装は `complete_qbnn.py`、検証は `tests/test_complete_qbnn.py`、詳細は [COMPLETE_QBNN.md](COMPLETE_QBNN.md) にあります。

NeuroQuantum では `NeuroQuantumConfig(qbnn_bloch_mode='complete')` または `NeuroQuantumAI(qbnn_bloch_mode='complete')` を指定すると、全 QBNN 層のニューロンが完全ブロッホ球になります。

- 双曲面の座標 (u, v) とゲートはゼロで初期化します。このとき全ニューロンは葉の頂点（両極）にあり、1次元版のチェックポイントを読み込んだときの出力はビット単位で変わりません。
- `get_quantum_info()` は、上の葉にいるニューロンの割合 `bloch_upper_sheet_frac` と、双曲深さの中央値 `bloch_depth_median` も返します。

---

## QBNN：APQBを利用したニューラルネットワーク

QBNN（APQB Neural Network）は、通常のアフィン経路に APQB の相関ゲートを掛け合わせる、検証可能な古典ニューラルネットワークです（式(13)–(14)、参照実装 `apqb_qbnn_v2.QBNNLayerV2`）。

~~~text
u = W h + b                         （通常の線形変換）
a = P h + c,  r = tanh a,  q = sech a   （APQB座標, r² + q² = 1）
c_r = J_rᵀ r,  c_q = J_qᵀ q
g = 1 + λ_r c_r + λ_q c_q           （相関ゲート）
h′ = σ(u ⊙ g)
~~~

1. **古典的な線形結合**：重み行列 W によって情報を伝達します。
2. **相関ゲート**：APQB 座標 (r, q) を学習可能な行列 J で混ぜ、出力を要素ごとに調整します。J は学習可能な古典的相互作用であり、物理的な量子もつれを実現する演算子ではありません。

J = 0 または λ = 0 のとき、出力は通常の層 σ(Wh + b) と厳密に一致します（命題4）。初期化では J = 0、λ を小さな非ゼロ値にするため、学習開始時は通常の層と同じ出力から相関経路の学習が始まります。層間に加算型の補正を加える旧稿の設計は比較用の設計候補です。なお、現行の生成モデル（`neuroquantum_layered.py` の `QBNNLayer`）と `qbnn_layered.py` は、この加算型の設計を使っています。

---

## Qubit AIが目指す能力

### 1. 確信度と創造性の調整

質問への回答では確定性を高め、アイデア生成では探索性を高めるなど、タスクに応じた振る舞いを目指します。

### 2. 相関を利用した文脈理解

単語や特徴を個別に処理するだけでなく、層間・特徴間の相関を利用して、文脈的な情報処理を行います。

### 3. 日本語を中心とした生成

日本語の文章理解・生成を重視し、将来的には英語やコードを含む多言語処理にも対応します。

### 4. ローカル・クラウド両対応

PyTorchによる学習・推論に加え、将来的には量子化モデルやGGUF形式を通じたローカル実行を目指します。

### 5. AIエージェントへの応用

Qubit AIを判断・計画・探索の中核として利用し、ツール実行や役割分担を行うAIエージェントへの発展を目指します。

---

## 現在のモデル

現在は、QBNNを基盤とする独自モデルを開発しています。

| 項目 | 内容 |
| :--- | :--- |
| モデル名 | Qubit Fox 1（QTPU Fox で動かす） |
| アーキテクチャ | NeuroQuantum Transformer |
| 規模 | 119.3Mパラメータ（埋め込みを除く 100.8M、QBNN 部 50.4M） |
| 語彙数 | 8,000（SentencePiece） |
| 埋め込み次元 | 1,024 |
| QBNN 層の中間次元 | 2,048 |
| 層数 | 6 ブロック（QBNN 層は各ブロック 2 つ、計 12 層） |
| ヘッド数 | 16 |
| 最大系列長 | 2,048 |
| 主な学習対象 | 日本語、一般知識、指示、会話、数学、コード |

Fox 1 は、現行の NeuroQuantum（Fox 0、約 21M、埋め込み 512 / 中間 1024 / 8 ヘッド）の幅を 2 倍にしたモデルです。仕様は Q-TPU の `docs/fox1_spec.md` にあります。

### Qubit のモデル名と大きさ（Q-TPU のグレードと対応）

| モデル | Q-TPU | 級 | embed / hidden | ヘッド / 層 | 設定の元 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Qubit Fox | QTPU Fox | 100M | 544 / 1280 | 8 / 7 | `pretrain_fresh_100m.py` の `ARCH` |
| Qubit Wolf | QTPU Wolf | 1B | 1792 / 4864 | 16 / 24 | `billion_1b` |
| Qubit Cheetah | QTPU Cheetah | 3B | 2560 / 6912 | 20 / 26 | `billion_3b` |
| Qubit Tiger | QTPU Tiger | 13B | 5120 / 13824 | 40 / 40 | `billion_13b` |
| Qubit Lion | QTPU Lion | 70B | 8192 / 28672 | 64 / 80 | `billion_70b` |

「級」は呼び名で、実際のパラメータ数は `billion_*` の名前とは一致しません（詳細は Q-TPU の `docs/grades.md`）。Wolf 以上は乱数重みで Q-TPU の回路を確認した段階で、学習済みではありません。

---

## 数学的な考え方

活性化を持たない全結合層はアフィン変換の合成であり、高次の交互作用項が自動的に現れるわけではありません。APQBとニューラルネットワークの対応は、次の限定された範囲で扱います（同論文 第4章）。

~~~text
ブール入力 x ∈ {−1,+1}ᵈ：
f(x) = Σ_{S⊆{1..d}} f̂(S) ∏_{i∈S} xᵢ      （2ᵈ 個の直交基底で一意に展開, 式(10)）

独立な APQB 座標 zᵢ = rᵢ + i qᵢ の部分集合積：
Φ_S(z) = ∏_{i∈S} zᵢ                       （rᵢ = xᵢ, qᵢ = 0 で上の基底と一致, 式(12)）
~~~

一変数の F = Σ_k A_k zᵏ（z = e^(i2θ)）は次数 K で K+1 個の係数しか持たず、n 変数の 2ⁿ 個の係数とは同一視しません。一般のニューラルネットワークとの同型性も主張しません。

この限定された対応を利用し、ニューラルネットワークの特徴表現に、相関・重ね合わせ・ゆらぎという量子インスパイアの視点を導入します。

---

## 使い方

### Python

~~~bash
git clone https://github.com/tapiocaTakeshi/Qubit.git
cd Qubit
pip install -r requirements.txt
~~~

RunPodでのサーバーレス利用では、ハンドラーへ次のような入力を送信します。

~~~json
{
  "input": {
    "action": "inference",
    "prompt": "Qubit AIとは何ですか？"
  }
}
~~~

### 日本語の回答生成と KV キャッシュ

学習済みの `NeuroQuantumAI` では、`max_length` は**新しく生成するトークン数**の上限です。長い質問や参考文を渡しても、この上限は減りません。通常の `generate()` は従来どおり入力を含む文字列を返します。対話モードと `generate_with_search()` は既定で回答部分のみを返します。

~~~python
answer = ai.generate("日本の首都は", max_length=64, return_full_text=False)
answer, hits = ai.generate_with_search("量子ビットとは？", max_length=80, return_results=True)
~~~

通常の生成ではリクエストごとに各層の直近のキーと値を保持します。初回は入力全体、以降は新しい1トークンを処理し、最後の位置だけで語彙ごとのスコアを計算します。保存範囲は各層の `attention_window` で制限されます。次の場合は文脈を再計算します。

- 入力が `max_seq_len` を超え、先頭を切り落とすたびに絶対位置が変わる場合
- 外部埋め込み、測定サンプリング、または文脈全体のコヒーレンスを使う `temperature_mode="apqb"` を利用する場合

比較用に Python では `use_cache=False`、RunPod の `action="inference"` では `parameters.use_cache` に `false` を指定できます。キャッシュはモデルの重みに保存されません。計算順に伴う丸め誤差やサンプリングにより、生成文が変わることがあります。

学習機能では、Qubit独自のモデルを日本語データセット、指示データ、会話データ、数学・コードデータへ段階的に適応させる構成を採用しています。

### TypeScript / JavaScript

~~~bash
npm install qubit_ai
~~~

~~~typescript
import { QubitAI } from "qubit_ai";

const qubit = new QubitAI({
  productName: "Qubit AI",
  enableLogging: true
});

const result = await qubit.judge(
  "ユーザーデータを外部へ送信する",
  "本番環境"
);

console.log(result.decision);
console.log(result.reasoning);
~~~

---

## 研究上の位置付け

Qubit AIは、量子コンピュータを使用した実装ではなく、量子力学の概念を計算モデルへ応用する**量子インスパイア研究**です。

APQBおよびQBNNの理論は、次のテーマを扱います。

- 相関と確率的挙動の統一
- コヒーレンス座標 q から AI 温度への校正写像（式(18)）
- ブール基底・部分集合積とニューラルネットワーク特徴の限定的な対応
- 量子もつれに着想を得た層間相互作用
- 確信度と創造性のトレードオフ
- AIエージェントの計画・判断への応用

理論の詳細は、リポジトリ内の実装・ドキュメントおよびAPQB/QBNNに関する研究資料を参照してください。

---

## 数値テストによる検証

小型設定（1層・埋め込み8次元・語彙16・AdamW）でのQBNN実装の数値テスト結果です。

![Qubit AI 数値テスト結果](assets/numerical_validation.png)

- **(A)(B) 学習挙動**：K=1（密なJ）、K=2（rank=2）、K=3（密なJ）の3設定で、5 seedの平均±標準偏差を計測。学習損失は単調に減少し、学習トークン精度は約90%まで到達（同じ合成データを16回更新し、学習データ上で再評価）。
- **(C) 数式との一致**：実装したQBNN層の出力を、独立に導出した総和式と照合。最大絶対誤差は1.11e-16（float64の丸め誤差の範囲内）で、実装が数式どおりに動作することを確認。
- **(D) 通常層への回帰**：相互作用強度λまたは結合Jをゼロにすると、QBNN層の出力は通常の（量子インスパイアでない）層と完全に一致（差分=0）することを実測で確認。

※ これは小型モデルでの実装の動作検証です。未学習データへの汎化性能、日本語能力、約3Bモデルでの性能、他モデルとの比較優位性については、これらのテストでは評価していません。

---

## ロードマップ

- [x] APQBの基本モデルを定式化
- [x] QBNNのプロトタイプを実装
- [x] RunPodでの学習基盤を構築
- [ ] 約3Bモデルの学習を安定化
- [ ] 日本語データセットによる段階学習
- [ ] 数学・コード能力の強化
- [ ] 評価ベンチマークの整備
- [ ] GGUF量子化とローカル推論
- [ ] Qubit Agentへの統合
- [ ] Qubit AI Web / Orchestraとの連携

---

## 注意事項

Qubit AIは研究・開発中のプロジェクトです。

- 「量子ビット」は量子インスパイアな計算概念として使用しています
- 量子コンピュータ上での量子優位性を主張するものではありません
- APQB/QBNNの有効性は、今後の実験とベンチマークによって検証します
- 学習済みモデルの品質は、学習データと学習条件に依存します

---

## License

MIT License

Copyright (c) tapiocaTakeshi

---

## TypeSafe AI Jevによる判断レイヤー

Qubit AIは、TypeSafe AIのJevをチャット生成モデルとしてではなく、回答評価・再試行判断・エージェント分岐を行う型付き判断レイヤーとして利用できます。

### サーバー設定

RunPodワーカーの環境変数に次を設定します。

~~~bash
TYPESAFE_JEV_URL=https://<your-typesafe-endpoint>
TYPESAFE_API_KEY=<your-typesafe-api-key>
TYPESAFE_JEV_MODEL=jev
TYPESAFE_JEV_TIMEOUT=20
~~~

APIキーはクライアントへ渡さず、RunPodワーカー側だけに設定してください。

### RunPodリクエスト

~~~json
{
  "input": {
    "action": "jev_judge",
    "prompt": "ユーザーの質問に対するQubit AIの回答です。",
    "parameters": {
      "labels": ["answer", "needs_retry", "needs_tool"],
      "instruction": "この回答が質問に適切か判断してください。"
    }
  }
}
~~~

返却値はJevの判断結果を `decision` に格納します。Qubit AIの生成処理と分離しているため、Jevが未設定でも通常の推論は動作します。TypeSafe AIの実際のAPI URLとレスポンス形式に合わせて、`TYPESAFE_JEV_URL`を設定してください。
