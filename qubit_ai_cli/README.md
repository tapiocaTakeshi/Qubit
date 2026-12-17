# Qubit Chat — TUI チャットボット CLI

[Textual](https://textual.textualize.io/) 製のフルスクリーン・ターミナルチャット
インターフェースです。Qubit の **NeuroQuantum** 推論エンジンと対話できます。

![chat bubbles](https://img.shields.io/badge/UI-Textual-blueviolet)

## インストール

```bash
pip install textual          # もしくは pip install -r ../requirements.txt
```

NeuroQuantum / Quantum / Echo バックエンドは pure Python なので追加依存はありません。
学習済みモデルを使う場合は `torch`、`numpy`、`sentencepiece` と、学習時のチェックポイントおよび対応するトークナイザーが必要です。

## 起動

```bash
# プロジェクトルートから
python -m qubit_ai_cli.app
# もしくはランチャー
python qubit_ai_cli.py

# バックエンドを指定
python -m qubit_ai_cli.app --backend neuroquantum         # 既定 (会話エンジン, pure Python)
python -m qubit_ai_cli.app --backend neuroquantum-model   # 学習済みモデル (torch + checkpoint)
python -m qubit_ai_cli.app --backend quantum              # 判断エンジン (pure Python)
python -m qubit_ai_cli.app --backend echo                 # 動作確認用
```

引数を省略すると、利用可能な最良のバックエンドを自動選択します
（`neuroquantum` → `quantum` → `echo`）。

### 学習済みモデルを指定する

`train_hf_dataset.py` で保存したファイルを使う例です。語彙数が同じでもトークン ID の割り当てが異なることがあるため、必ず学習時のペアを指定してください。

```bash
export QUBIT_CHECKPOINT=./neuroq_small_checkpoint.pt
export QUBIT_TOKENIZER=./neuroq_small_tokenizer.model
python -m qubit_ai_cli.app --backend neuroquantum-model
```

指定を省略すると、重みは `./checkpoints/` の候補、次に `./neuroq_checkpoint.pt` の順で探し、トークナイザーは `./neuroq_tokenizer.model` を使います。このバックエンドは直近の質問を「質問」「回答」の形式に整えて推論します。前のターンの履歴は入力に含めません。

## 使い方

メッセージを入力して **Enter** で送信。応答は UI をブロックしないよう
別スレッドで生成されます。

### スラッシュコマンド

| コマンド | 説明 |
| --- | --- |
| `/help` | コマンド一覧を表示 |
| `/clear` | 会話履歴をクリア |
| `/backend <name>` | バックエンドを切替 (`neuroquantum`, `neuroquantum-model`, `quantum`, `echo`) |
| `/quit` | 終了 |

### キーバインド

| キー | 動作 |
| --- | --- |
| `Enter` | メッセージ送信 |
| `Ctrl+L` | 会話をクリア |
| `Ctrl+C` | 終了 |

## 構成

```
qubit_ai_cli/
├── app.py       # Textual アプリ本体 (UI / 入力 / ワーカー)
├── backend.py   # バックエンド抽象化と各エンジン実装
└── __init__.py
```

`backend.py` の `Backend` プロトコルは `reply(message, history) -> str` のみ。
新しいエンジンを追加するには、このメソッドを実装したクラスを `_BACKENDS` に
登録するだけです。
