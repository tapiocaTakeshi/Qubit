#!/usr/bin/env python3
"""
NeuroQuantum 推論スクリプト
チェックポイントから日本語テキストを生成
"""
import sys
import os
import torch
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neuroquantum_layered import (
    NeuroQuantum,
    NeuroQuantumConfig,
    NeuroQuantumDecoder,
    next_token_probabilities,
    NeuroQuantumTokenizer,
)


def load_model(checkpoint_path=None, tokenizer_path=None):
    """train_hf_dataset.py が保存したチェックポイントからモデル/トークナイザーを復元する。

    Returns:
        (model, tokenizer, config_dict, device)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = (checkpoint_path or os.environ.get("QUBIT_CHECKPOINT")
                       or find_latest_checkpoint() or "neuroq_checkpoint.pt")
    tokenizer_path = tokenizer_path or os.environ.get("QUBIT_TOKENIZER") or "neuroq_tokenizer.model"
    if not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Set QUBIT_CHECKPOINT to a trained checkpoint. Missing {checkpoint_path}")
    if not Path(tokenizer_path).is_file():
        raise FileNotFoundError(f"Set QUBIT_TOKENIZER to its SentencePiece model. Missing {tokenizer_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state" in checkpoint and "config" in checkpoint:
        config_dict = checkpoint["config"]
        state = checkpoint["model_state"]
    else:
        # Legacy megabyte_100mb demo saved a bare state_dict.
        config_dict = dict(vocab_size=32000, embed_dim=1024, hidden_dim=2048,
                           num_heads=16, num_layers=10, max_seq_len=512)
        state = checkpoint

    tokenizer = NeuroQuantumTokenizer(vocab_size=config_dict["vocab_size"], model_file=tokenizer_path)

    if tokenizer.sp is None or len(tokenizer) != config_dict["vocab_size"]:
        raise ValueError("A matching SentencePiece tokenizer is required. Check QUBIT_TOKENIZER.")
    config = NeuroQuantumConfig.from_checkpoint(config_dict)

    model = NeuroQuantum(config=config).to(device)
    model.load_state_dict(state)
    model.eval()

    return model, tokenizer, config_dict, device


def find_latest_checkpoint():
    """最低ロスのチェックポイントを探す"""
    checkpoint_dir = Path("./checkpoints")

    if not checkpoint_dir.exists():
        return None

    # SFT best を優先（最低ロス）
    sft_best_files = sorted(checkpoint_dir.glob("*sft_best.pt"))
    if sft_best_files:
        return sft_best_files[-1]

    # その他の best を探す
    best_files = sorted(checkpoint_dir.glob("*_best.pt"))
    if best_files:
        return best_files[-1]

    # マージされたチェックポイント
    merged_files = sorted(checkpoint_dir.glob("*merged.pt"))
    if merged_files:
        return merged_files[-1]

    # 通常のチェックポイント
    checkpoint_files = sorted(checkpoint_dir.glob("*.pt"))
    if checkpoint_files:
        return checkpoint_files[-1]

    return None


def generate_text(model, tokenizer, prompt: str, max_length: int = 100, device=None,
                  *, return_full_text: bool = True, use_cache: bool = True):
    """Greedy generation using the checkpoint's context length, without padding."""
    model.eval()
    prompt_ids = tokenizer.encode(prompt, add_special=False)
    if not prompt_ids:
        return ""
    if device is None:
        device = next(model.parameters()).device

    input_ids = [tokenizer.bof_id, tokenizer.bos_id] + prompt_ids
    tokens = torch.tensor([input_ids], dtype=torch.long, device=device)
    decoder = NeuroQuantumDecoder(model, use_cache=use_cache)
    generated = []
    for _ in range(max_length):
        probs = next_token_probabilities(
            decoder.step(tokens)[0], generated, tokenizer,
            temperature=1, top_k=1, top_p=1, repetition_penalty=1, no_repeat_ngram_size=0,
        )
        if probs is None:
            break
        tokens = probs.argmax().reshape(1, 1)
        token_id = tokens.item()
        if token_id in (tokenizer.eos_id, tokenizer.eof_id):
            break
        generated.append(token_id)
    return tokenizer.decode(prompt_ids + generated if return_full_text else generated)


def main():
    print("NeuroQuantum テキスト生成")
    model, tokenizer, config, device = load_model()
    print(f"Device: {device}, context: {config['max_seq_len']}")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   パラメータ数: {n_params:,}")

    print("\n" + "=" * 80)
    print("💬 テキスト生成デモ")
    print("=" * 80)

    prompts = [
        "こんにちは",
        "日本語",
        "人工知能",
        "自然言語処理は",
        "今日の天気は",
    ]

    for prompt in prompts:
        print(f"\n📝 プロンプト: '{prompt}'")
        print("   生成中...", end="", flush=True)

        generated = generate_text(model, tokenizer, prompt, max_length=50, device=device, return_full_text=False)

        if generated:
            print(f"\n   ✓ 生成結果:")
            print(f"   \"{generated[:200]}\"")
        else:
            print("   ❌ テキスト生成に失敗しました")

    print("\n" + "=" * 80)
    print("✅ 推論デモ完了")
    print("=" * 80)

if __name__ == "__main__":
    main()
