#!/usr/bin/env python3
"""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                                                                               ║
║   ███╗   ██╗███████╗██╗   ██╗██████╗  ██████╗  ██████╗                        ║
║   ████╗  ██║██╔════╝██║   ██║██╔══██╗██╔═══██╗██╔═══██╗                       ║
║   ██╔██╗ ██║█████╗  ██║   ██║██████╔╝██║   ██║██║   ██║                       ║
║   ██║╚██╗██║██╔══╝  ██║   ██║██╔══██╗██║   ██║██║▄▄ ██║                       ║
║   ██║ ╚████║███████╗╚██████╔╝██║  ██║╚██████╔╝╚██████╔╝                       ║    
║   ╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝  ╚══▀▀═╝                        ║
║                                                                               ║                                                                 ║
║                                                                               ║
║   neuroQ: Quantum-Bit Neural Network Language Model                           ║
║   独自の量子もつれニューラルネットワークによる生成AI                                  ║
║                                                                               ║
║   参照元: qbnn_layered.py                                                      ║
║   - APQB: 調整可能擬似量子ビット                                                  ║
║   - EntanglementOperator: 層間エンタングル演算子                                  ║
║   - EQBNNLayer: 層状QBNN層                                                     ║
║                                                                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
import numpy as np
import math
import contextlib
import difflib
import json
import os
from collections import Counter
import re
from typing import List, Dict, Optional, Tuple
import warnings
import logging

logger = logging.getLogger(__name__)

# システムRAM検出用
try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


def detect_system_ram_gb() -> float:
    """
    システムRAMの総容量をGB単位で返す。
    psutilが利用可能な場合はそちらを使用し、
    利用不可の場合は /proc/meminfo（Linux）またはデフォルト値を返す。
    """
    if PSUTIL_AVAILABLE:
        return psutil.virtual_memory().total / (1024 ** 3)

    # Linux: /proc/meminfo からの取得を試みる
    try:
        with open("/proc/meminfo", "r") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    # MemTotal は kB 単位
                    kb = int(line.split()[1])
                    return kb / (1024 ** 2)
    except (FileNotFoundError, ValueError, IndexError):
        pass

    # macOS: sysctl から取得を試みる
    try:
        import subprocess
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0:
            return int(result.stdout.strip()) / (1024 ** 3)
    except (FileNotFoundError, ValueError, subprocess.TimeoutExpired):
        pass

    # デフォルト: 8GB と仮定
    return 8.0


# sentencepiece（日本語サブワードトークナイザー用）
try:
    import sentencepiece as spm
    SENTENCEPIECE_AVAILABLE = True
except ImportError:
    SENTENCEPIECE_AVAILABLE = False
    warnings.warn("sentencepieceライブラリがインストールされていません。pip install sentencepiece を実行してください。")

# transformersライブラリは依存関係の競合を避けるため使用しない
# 純PyTorchによるSelf-Attention実装を使用
TRANSFORMERS_AVAILABLE = False

# OpenAI API（オプション）
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    warnings.warn("OpenAI APIが利用できません。openai>=1.0.0をインストールしてください。")

# Google Generative AI（オプション - テキストエンベディング用）
try:
    import google.generativeai as genai
    GOOGLE_GENAI_AVAILABLE = True
except ImportError:
    GOOGLE_GENAI_AVAILABLE = False

# Translation Pipeline（オプション）
try:
    from translation_pipeline import (
        TranslationPipeline,
        TiktokenWrapper,
        TranslatedNeuroQuantumAI,
        create_english_training_data,
    )
    TRANSLATION_PIPELINE_AVAILABLE = True
except ImportError:
    TRANSLATION_PIPELINE_AVAILABLE = False
    # オプションなので警告を表示しない

# sentence-transformers（ローカル埋め込み用）
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

# ========================================
# qbnn_layered.py からコアコンポーネントをインポート
# ========================================
try:
    from qbnn_layered import (
        APQB as APQB_Core,                  # APQB理論のコア
        EntanglementOperator,               # 層間エンタングル演算子
        QuantumCorrelationMatrix,           # 量子相関行列
        EQBNNLayer,                         # E-QBNN層
    )
    QBNN_LAYERED_AVAILABLE = True
    print("✅ qbnn_layered.py からコアコンポーネントをインポートしました")
except ImportError:
    QBNN_LAYERED_AVAILABLE = False
    # オプションなので警告を表示しない（内蔵コンポーネントで動作します）

# ========================================
# quantum_computer.py から量子回路シミュレーターをインポート
# ========================================
try:
    from quantum_computer import (
        QuantumComputer,
        QuantumCircuit,
        Gates,
        QubitState,
    )
    QUANTUM_COMPUTER_AVAILABLE = True
    print("✅ quantum_computer.py から量子回路シミュレーターをインポートしました")
except ImportError:
    QUANTUM_COMPUTER_AVAILABLE = False
    warnings.warn("quantum_computer.py が見つかりません。量子回路シミュレーション機能は無効です。")

# ========================================
# 設定
# ========================================

class NeuroQuantumConfig:
    """ニューロQ設定"""
    def __init__(
        self,
        vocab_size: int = 32000,
        embed_dim: int = 512,
        hidden_dim: int = 1024,
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 1024,
        attention_window: int = 512,
        dropout: float = 0.1,
        lambda_entangle: float = 0.5,  # QBNNもつれ強度
        gradient_checkpointing: bool = True,
        use_bf16: bool = True,
        qbnn_bloch: bool = True,       # QBNN ニューロンを3次元ブロッホベクトルにする
        qbnn_bloch_rank: int = 16,     # φ, κ 射影と J_x, J_y の低ランク次元
        qbnn_bloch_mode: str = 'standard',  # 'complete' で完全ブロッホ球ニューロン（二葉双曲面）
    ):
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.attention_window = attention_window
        self.dropout = dropout
        self.lambda_entangle = lambda_entangle
        self.gradient_checkpointing = gradient_checkpointing
        self.use_bf16 = use_bf16
        self.qbnn_bloch = qbnn_bloch
        self.qbnn_bloch_rank = qbnn_bloch_rank
        self.qbnn_bloch_mode = qbnn_bloch_mode

    @classmethod
    def from_checkpoint(cls, config: dict) -> "NeuroQuantumConfig":
        """Restore the training architecture, including older RunPod key names."""
        return cls(
            vocab_size=config["vocab_size"],
            embed_dim=config["embed_dim"],
            hidden_dim=config.get("hidden_dim", config["embed_dim"] * 2),
            num_heads=config["num_heads"],
            num_layers=config["num_layers"],
            max_seq_len=config["max_seq_len"],
            attention_window=config.get("attention_window", 512),
            dropout=config.get("dropout", 0.1),
            lambda_entangle=config.get("lambda_entangle", config.get("entangle_strength", 0.5)),
            qbnn_bloch=config.get("qbnn_bloch", True),
            qbnn_bloch_rank=config.get("qbnn_bloch_rank", 16),
            qbnn_bloch_mode=config.get("qbnn_bloch_mode", "standard"),
        )


def detect_gpu_tier() -> Tuple[str, str, dict]:
    """
    GPUの性能を検出し、ティアを判定する。
    システムRAMも検出し、gpu_infoに含める。

    Returns:
        (tier, device_name, gpu_info):
            tier: "billion_70b" | "billion_30b" | "billion_13b" | "billion_7b" | "billion_3b" | "billion_1b" | "mega" | "ultra" | "high" | "mid" | "low" | "cpu"
            device_name: デバイス名の文字列
            gpu_info: VRAM・RAM等の詳細情報
    """
    ram_gb = detect_system_ram_gb()
    gpu_info = {
        "vram_gb": 0,
        "ram_gb": round(ram_gb, 1),
        "compute_capability": None,
        "device_type": "cpu",
    }

    if torch.cuda.is_available():
        gpu_info["device_type"] = "cuda"
        device_id = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_id)
        vram_bytes = torch.cuda.get_device_properties(device_id).total_mem
        vram_gb = vram_bytes / (1024 ** 3)
        major, minor = torch.cuda.get_device_capability(device_id)
        gpu_info["vram_gb"] = round(vram_gb, 1)
        gpu_info["compute_capability"] = f"{major}.{minor}"

        if vram_gb >= 240:
            return "billion_70b", device_name, gpu_info
        elif vram_gb >= 120:
            return "billion_30b", device_name, gpu_info
        elif vram_gb >= 80:
            return "billion_13b", device_name, gpu_info
        elif vram_gb >= 40:
            return "billion_7b", device_name, gpu_info
        elif vram_gb >= 20:
            return "billion_3b", device_name, gpu_info
        elif vram_gb >= 10:
            return "billion_1b", device_name, gpu_info
        elif vram_gb >= 6:
            return "mega", device_name, gpu_info
        elif vram_gb >= 3:
            return "ultra", device_name, gpu_info
        elif vram_gb >= 1.5:
            return "high", device_name, gpu_info
        else:
            return "mid", device_name, gpu_info

    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        gpu_info["device_type"] = "mps"
        device_name = "Apple Silicon (MPS)"
        # Apple Siliconは統合メモリ — RAMに基づいてティアを判定
        if ram_gb >= 120:
            return "billion_7b", device_name, gpu_info
        elif ram_gb >= 64:
            return "mega", device_name, gpu_info
        elif ram_gb >= 32:
            return "high", device_name, gpu_info
        elif ram_gb >= 16:
            return "mid", device_name, gpu_info
        else:
            return "low", device_name, gpu_info

    # CPU専用: RAMに基づいてティアを判定
    if ram_gb >= 512:
        return "billion_70b", "CPU", gpu_info
    elif ram_gb >= 256:
        return "billion_30b", "CPU", gpu_info
    elif ram_gb >= 128:
        return "billion_13b", "CPU", gpu_info
    elif ram_gb >= 64:
        return "billion_3b", "CPU", gpu_info
    elif ram_gb >= 32:
        return "mega", "CPU", gpu_info
    elif ram_gb >= 16:
        return "mid", "CPU", gpu_info
    return "low", "CPU", gpu_info


def get_gpu_adaptive_config(vocab_size: int = 32000) -> dict:
    """
    GPU性能とシステムRAMに基づいて最適なニューロン数・モデル設定を返す。

    ティア判定の基準:
        GPU環境:
            billion_70b  (VRAM >= 240GB): 70Bパラメータモデル
            billion_30b  (VRAM >= 120GB): 30Bパラメータモデル
            billion_13b  (VRAM >= 80GB):  13Bパラメータモデル
            billion_7b   (VRAM >= 40GB):  7Bパラメータモデル
            billion_3b   (VRAM >= 20GB):  3Bパラメータモデル
            billion_1b   (VRAM >= 10GB):  1Bパラメータモデル
            mega         (VRAM >= 6GB):   数百MB規模モデル
            ultra        (VRAM >= 3GB):   超大規模モデル
            high         (VRAM >= 1.5GB): 大規模モデル
            mid          (VRAM < 1.5GB):  中規模設定
        MPS (Apple Silicon):
            統合メモリ(RAM)に基づいてティアを判定
        CPU環境:
            RAM >= 512GB → 70B, RAM >= 256GB → 30B, RAM >= 128GB → 13B,
            RAM >= 64GB → 3B, RAM >= 32GB → mega, RAM >= 16GB → mid, それ以下 → low

    RAMによる追加調整:
        GPU環境でもRAMが潤沢な場合、batch_size や max_seq_len を増加。
        CPU環境ではRAM容量に応じてニューロン数を動的にスケーリング。

    Returns:
        dict: モデル設定パラメータとデバイス情報を含む辞書
    """
    tier, device_name, gpu_info = detect_gpu_tier()
    ram_gb = gpu_info.get("ram_gb", 8.0)

    # ティア別のベースニューロン数設定
    TIER_CONFIGS = {
        "billion_70b": {
            "embed_dim": 8192,
            "hidden_dim": 28672,
            "num_heads": 64,
            "num_layers": 80,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
        },
        "billion_30b": {
            "embed_dim": 6656,
            "hidden_dim": 17920,
            "num_heads": 52,
            "num_layers": 48,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
        },
        "billion_13b": {
            "embed_dim": 5120,
            "hidden_dim": 13824,
            "num_heads": 40,
            "num_layers": 40,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
        },
        "billion_7b": {
            "embed_dim": 4096,
            "hidden_dim": 11008,
            "num_heads": 32,
            "num_layers": 32,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
        },
        "billion_3b": {
            "embed_dim": 2560,
            "hidden_dim": 6912,
            "num_heads": 20,
            "num_layers": 26,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
        },
        "billion_1b": {
            "embed_dim": 1792,
            "hidden_dim": 4864,
            "num_heads": 16,
            "num_layers": 24,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 8,
        },
        "mega": {
            "embed_dim": 1280,
            "hidden_dim": 3072,
            "num_heads": 16,
            "num_layers": 16,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
        },
        "ultra": {
            "embed_dim": 768,
            "hidden_dim": 2048,
            "num_heads": 12,
            "num_layers": 12,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 16,
        },
        "high": {
            "embed_dim": 512,
            "hidden_dim": 1024,
            "num_heads": 8,
            "num_layers": 6,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 8,
        },
        "mid": {
            "embed_dim": 384,
            "hidden_dim": 768,
            "num_heads": 8,
            "num_layers": 6,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
        },
        "low": {
            "embed_dim": 256,
            "hidden_dim": 512,
            "num_heads": 8,
            "num_layers": 4,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
        },
        "cpu": {
            "embed_dim": 128,
            "hidden_dim": 256,
            "num_heads": 4,
            "num_layers": 3,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
        },
    }

    config = TIER_CONFIGS[tier].copy()

    # === RAM に基づくニューロン数の動的調整 ===
    if gpu_info["device_type"] == "cpu":
        # CPU専用環境: RAMがモデルサイズの上限を決める
        if ram_gb >= 128:
            # 大容量RAM: midティアを超えてhigh相当まで拡張
            config["embed_dim"] = 512
            config["hidden_dim"] = 1024
            config["num_heads"] = 8
            config["num_layers"] = 6
            config["max_seq_len"] = 1024
            config["batch_size"] = 4
        elif ram_gb >= 64:
            # mid ティア（detect_gpu_tier で判定済み）— さらに微調整
            config["embed_dim"] = 384
            config["hidden_dim"] = 768
            config["num_heads"] = 8
            config["num_layers"] = 6
            config["max_seq_len"] = 1024
            config["batch_size"] = 2
        elif ram_gb >= 32:
            # low ティア（detect_gpu_tier で判定済み）
            config["embed_dim"] = 256
            config["hidden_dim"] = 512
            config["num_heads"] = 8
            config["num_layers"] = 4
            config["max_seq_len"] = 1024
            config["batch_size"] = 2
        elif ram_gb >= 16:
            # RAM 16GB: cpu デフォルトより少し大きめ
            config["embed_dim"] = 192
            config["hidden_dim"] = 384
            config["num_heads"] = 4
            config["num_layers"] = 3
            config["max_seq_len"] = 1024
            config["batch_size"] = 1
        # ram_gb < 16: デフォルトの cpu ティア設定をそのまま使用

    elif gpu_info["device_type"] == "mps":
        # Apple Silicon: 統合メモリなのでRAM = 実質VRAM
        if ram_gb >= 64:
            config["embed_dim"] = 512
            config["hidden_dim"] = 1024
            config["num_heads"] = 8
            config["num_layers"] = 6
            config["max_seq_len"] = 1024
            config["batch_size"] = 8
        elif ram_gb >= 32:
            config["batch_size"] = min(config["batch_size"] + 2, 8)
            config["max_seq_len"] = 1024

    else:
        # CUDA GPU環境: RAMが十分にある場合、batch_size を増加
        if tier == "ultra" and ram_gb >= 128:
            config["batch_size"] = min(config["batch_size"] * 2, 32)
        elif ram_gb >= 64:
            config["batch_size"] = min(config["batch_size"] * 2, 16)
        elif ram_gb >= 32:
            config["batch_size"] = min(config["batch_size"] + 2, 12)

    config["vocab_size"] = vocab_size
    config["gpu_tier"] = tier
    config["gpu_name"] = device_name
    config["gpu_info"] = gpu_info

    print(f"=== GPU/RAM 適応設定 ===")
    print(f"  デバイス: {device_name}")
    print(f"  ティア: {tier}")
    print(f"  システムRAM: {ram_gb} GB")
    if gpu_info["vram_gb"] > 0:
        print(f"  VRAM: {gpu_info['vram_gb']} GB")
    if gpu_info["compute_capability"]:
        print(f"  Compute Capability: {gpu_info['compute_capability']}")
    print(f"  embed_dim: {config['embed_dim']}")
    print(f"  hidden_dim: {config['hidden_dim']}")
    print(f"  num_heads: {config['num_heads']}")
    print(f"  num_layers: {config['num_layers']}")
    print(f"  max_seq_len: {config['max_seq_len']}")
    print(f"  batch_size: {config['batch_size']}")
    print(f"========================")

    return config


def get_model_config_by_size(size: str = "medium", vocab_size: int = 32000) -> dict:
    """
    モデルサイズに基づいて最適なニューロン数・モデル設定を返す。

    Args:
        size: モデルサイズ
            ビリオンスケール: "billion_70b" | "billion_30b" | "billion_13b" | "billion_7b" | "billion_3b" | "billion_1b"
            メガスケール: "megabyte_500mb" | "megabyte_300mb" | "megabyte_100mb"
            その他: "xlarge" | "large" | "medium" | "small"
        vocab_size: 語彙サイズ

    Returns:
        dict: モデル設定パラメータを含む辞書
    """
    SIZE_CONFIGS = {
        "billion_70b": {
            "embed_dim": 8192,
            "hidden_dim": 28672,
            "num_heads": 64,
            "num_layers": 80,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
            "vocab_size": vocab_size,
        },
        "billion_30b": {
            "embed_dim": 6656,
            "hidden_dim": 17920,
            "num_heads": 52,
            "num_layers": 48,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
            "vocab_size": vocab_size,
        },
        "billion_13b": {
            "embed_dim": 5120,
            "hidden_dim": 13824,
            "num_heads": 40,
            "num_layers": 40,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
            "vocab_size": vocab_size,
        },
        "billion_7b": {
            "embed_dim": 4096,
            "hidden_dim": 11008,
            "num_heads": 32,
            "num_layers": 32,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
            "vocab_size": vocab_size,
        },
        "billion_3b": {
            "embed_dim": 2560,
            "hidden_dim": 6912,
            "num_heads": 20,
            "num_layers": 26,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
            "vocab_size": vocab_size,
        },
        "billion_1b": {
            "embed_dim": 1792,
            "hidden_dim": 4864,
            "num_heads": 16,
            "num_layers": 24,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 8,
            "vocab_size": vocab_size,
        },
        "megabyte_500mb": {
            "embed_dim": 1536,
            "hidden_dim": 4096,
            "num_heads": 16,
            "num_layers": 20,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 2,
            "vocab_size": vocab_size,
        },
        "megabyte_300mb": {
            "embed_dim": 1280,
            "hidden_dim": 3072,
            "num_heads": 16,
            "num_layers": 16,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
            "vocab_size": vocab_size,
        },
        "megabyte_100mb": {
            "embed_dim": 1024,
            "hidden_dim": 2048,
            "num_heads": 16,
            "num_layers": 10,
            "max_seq_len": 512,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
            "vocab_size": vocab_size,
        },
        "xlarge": {
            "embed_dim": 768,
            "hidden_dim": 2048,
            "num_heads": 12,
            "num_layers": 12,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 16,
            "vocab_size": vocab_size,
        },
        "large": {
            "embed_dim": 512,
            "hidden_dim": 1024,
            "num_heads": 8,
            "num_layers": 6,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 8,
            "vocab_size": vocab_size,
        },
        "medium": {
            "embed_dim": 256,
            "hidden_dim": 512,
            "num_heads": 8,
            "num_layers": 4,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 4,
            "vocab_size": vocab_size,
        },
        "small": {
            "embed_dim": 128,
            "hidden_dim": 256,
            "num_heads": 4,
            "num_layers": 2,
            "max_seq_len": 1024,
            "dropout": 0.1,
            "entangle_strength": 0.5,
            "batch_size": 1,
            "vocab_size": vocab_size,
        },
    }

    if size not in SIZE_CONFIGS:
        raise ValueError(f"Unknown model size: {size}. Choose from {list(SIZE_CONFIGS.keys())}")

    config = SIZE_CONFIGS[size].copy()
    config["model_size"] = size

    print(f"=== モデルサイズ設定 ===")
    print(f"  サイズ: {size}")
    print(f"  embed_dim: {config['embed_dim']}")
    print(f"  hidden_dim: {config['hidden_dim']}")
    print(f"  num_heads: {config['num_heads']}")
    print(f"  num_layers: {config['num_layers']}")
    print(f"  max_seq_len: {config['max_seq_len']}")
    print(f"  batch_size: {config['batch_size']}")
    print(f"========================")

    return config


# ========================================
# Part 0.5: APQB 平方根振幅座標（論文「APQBにおける平方根振幅座標の定式化」v0.1）
# ========================================
# 参照実装は apqb_sqrt_amplitude.py。Dockerイメージはこのファイル単体をコピーするため、
# 生成と診断に必要な式だけをここに持つ（一致は tests/test_neuroquantum_apqb.py で検査）。

def apqb_latent_coords(s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """式(11): 潜在値 s → (n, η)。r = tanh s, n = 2(1 − r) = 4P(1) ∈ (0, 4),
    η = sech s = √(1 − r²)。式(12) より dr/ds = η² なので、tanh 経路の勾配は η² 倍に減衰する。"""
    n = 2 * (1 - torch.tanh(s))
    eta = 2.0 * torch.exp(-torch.logaddexp(s, -s))  # cosh を経由しない sech
    return n, eta


def apqb_relative_coherence(eta_tokens: torch.Tensor) -> float:
    """最終トークンの平均コヒーレンス η̄ を、同じ文脈内の η̄ の分布（10〜90%点）で [0, 1] に正規化する。
    η̄ はモデルごと・層ごとに狭い範囲（例: 0.80〜0.90）に集まるため、そのままでは温度が動かない。
    トークンが少ない、または分布の幅がないときは中央の 0.5 を返す。"""
    eta = eta_tokens.detach().float().flatten()
    if eta.numel() < 3:
        return 0.5
    lo, hi = torch.quantile(eta, torch.tensor([0.1, 0.9], device=eta.device)).tolist()
    if hi - lo < 1e-6:
        return 0.5
    return min(max((eta[-1].item() - lo) / (hi - lo), 0.0), 1.0)


def apqb_calibrated_temperature(q_bar: float, tau_min: float, tau_max: float,
                                gamma: float = 1.0) -> float:
    """改訂版論文 式(18): τ = τ_min + (τ_max − τ_min)·q̄^γ（apqb_qbnn_v2.calibrated_temperature と同式）。
    q̄ はコヒーレンス座標の平均で、温度そのものではない。q̄ は [0, 1] に丸める。"""
    q_bar = min(max(float(q_bar), 0.0), 1.0)
    return tau_min + (tau_max - tau_min) * q_bar ** gamma


# 完全ブロッホ球（二葉双曲面 + 2つの半球体）。参照実装は complete_qbnn.py（CB1-CB7）で、
# 一致は tests/test_neuroquantum_complete_bloch.py で検査する。

def complete_bloch_vectors(m: torch.Tensor, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """CB4: b = m·P(q), P(q) = (u, v, 1)/ζ, q = (u, v, ζ = √(1 + u² + v²)) は二葉双曲面の上の葉。
    m = tanh(·) ∈ (−1, 1) が負なら下の葉（南の半球体）に入る。u = v = 0 で b = (0, 0, m)。"""
    inv_zeta = torch.rsqrt(1 + u * u + v * v)
    return torch.stack([m * u * inv_zeta, m * v * inv_zeta, m * inv_zeta], dim=-1)


def axis_angle_rotation(w: torch.Tensor) -> torch.Tensor:
    """軸角ベクトル w [..., 3] → SO(3)（ロドリゲス）。1量子ビットゲートのブロッホ表現（式(8)）。
    w = 0 で厳密に単位行列。"""
    theta2 = (w * w).sum(-1)[..., None, None]
    theta = torch.sqrt(theta2 + 1e-24)
    small = theta2 < 1e-8
    a = torch.where(small, 1 - theta2 / 6, torch.sin(theta) / theta)
    c = torch.where(small, 0.5 - theta2 / 24, (1 - torch.cos(theta)) / torch.clamp(theta2, min=1e-24))
    zero = torch.zeros_like(w[..., 0])
    K = torch.stack([torch.stack([zero, -w[..., 2], w[..., 1]], -1),
                     torch.stack([w[..., 2], zero, -w[..., 0]], -1),
                     torch.stack([-w[..., 1], w[..., 0], zero], -1)], -2)
    return torch.eye(3, dtype=w.dtype, device=w.device) + a * K + c * (K @ K)


# ========================================
# Part 1: QBNN Layer（独自の量子もつれ層）
# ========================================

class QBNNLayer(nn.Module):
    """
    Quantum-Bit Neural Network Layer
    
    qbnn_layered.py の EQBNNLayer を基盤として使用可能
    
    独自の数式モデル:
    1. s^(l) = tanh(h^(l)) ∈ [-1, 1]  (正規化 → Bloch球のz座標)
    2. h̃^(l+1) = W^(l) h^(l) + b^(l)  (線形変換)
    3. Δ^(l+1)_j = Σ_i J^(l)_{ij} s^(l)_i s^(l+1)_{raw,j}  (もつれ補正)
    4. ĥ^(l+1) = h̃^(l+1) + λ_eff Δ^(l+1)  (有効入力)
    5. h^(l+1) = activation(ĥ^(l+1))  (活性化)
    
    APQB理論に基づく改良:
    - λを範囲で制御し、θ（シータ）が動的に変化できるようにする
    - r = cos(2θ), T = |sin(2θ)|, r² + T² = 1
      （T は改訂版論文のコヒーレンス座標 q で、AI温度ではない）
    - ここでの加算型「もつれ補正」は学習可能な古典的相互作用で、物理的な量子もつれ
      ではない。改訂版論文の主仕様は apqb_qbnn_v2.QBNNLayerV2（式(13)-(14)）
    
    3次元ブロッホニューロン（平方根振幅座標論文 式(5)-(6)、bloch=True で有効）:
    各出力ニューロン j を z 座標だけでなくブロッホベクトル
        b_j = (κ_j η_j cos φ_j, κ_j η_j sin φ_j, z_j),  z_j = tanh h̃_j,  η_j = sech h̃_j
    として持つ。n_j = 2(1 − z_j) = 4P(1)、φ_j は相対位相、κ_j ∈ (0, 1) はコヒーレンス係数で、
    φ, κ は入力からの低ランク射影で決める。‖b_j‖² = z² + κ²η² ≤ 1 なので、各ニューロンは
    常に妥当な1量子ビット密度行列 ρ(n, φ, κ) に対応する（命題2）。補正項は入力が作る
    3成分の場 F_j = (J_xᵀ s, J_yᵀ s, J_zᵀ s)_j とブロッホベクトルの内積になる：
        Δ_j = F_j · b_j = (J_xᵀ s)_j x_j + (J_yᵀ s)_j y_j + (J_zᵀ s)_j z_j
    J_z は従来の J、J_x, J_y は低ランク (J = A Bᵀ, A はゼロ初期化) なので、初期状態と
    1次元版のチェックポイントを読み込んだ状態では出力が1次元版と完全に一致する。
    z だけでは位相の違い（干渉）を区別できない（論文 式(9)）ため、x, y が位相情報を運ぶ。

    完全ブロッホ球ニューロン（bloch_mode='complete'、complete_qbnn.py / COMPLETE_QBNN.md）:
    各ニューロンを二葉双曲面の点 q = (u_j, v_j, ζ_j) と偏極 m_j = tanh h̃_j で表し、
        b_j = R_j · m_j (u_j, v_j, 1) / ζ_j,  ζ_j = √(1 + u_j² + v_j²)
    とする。(u, v) は入力からのランク bloch_rank の射影（ゼロ初期化）、R_j は学習可能な
    1量子ビットゲート（軸角、ゼロ初期化で恒等）。u = v = 0（葉の頂点 = 両極）では
    b = (0, 0, tanh h̃) なので、初期状態と1次元版のチェックポイントを読み込んだ状態では
    出力が1次元版と完全に一致する。J_x, J_y は両方の因子を乱数で初期化し、(u, v) に勾配が
    届くようにする（x = y = 0 なので出力には影響しない）。測定サンプリングは葉軸 b/‖b‖ で
    行い、状態はどちらかの葉の純粋状態 ±b/‖b‖ に収縮する（頂点では計算基底の測定と同じ）。

    測定サンプリング（論文 式(2)、measurement_rate > 0 で有効。既定は 0 で無効）:
    各ニューロンを確率 measurement_rate で計算基底で「測定」し、z を期待値 1 − n/2 から
    測定値 ±1 に置き換える（P(1) = n/4 で −1）。E[測定値] = z なので平均は変わらない。
    測定したニューロンは |0⟩ か |1⟩ に収縮し、位相とコヒーレンスを失う（x = y = 0）。
    勾配は straight-through で期待値と同じものを流す。

    ガウス記号による n の量子化（n_floor=True で有効。既定は無効）:
    n = 2(1 − tanh h̃) を ⌊n⌋ ∈ {0, 1, 2, 3, 4} に切り捨て、z = 1 − ⌊n⌋/2 ∈ {1, ½, 0, −½, −1}、
    η = √(⌊n⌋(4 − ⌊n⌋))/2 とする（論文 2.1 節で特別な角度に現れる整数値）。z² + η² = 1 なので
    ブロッホベクトルは球の内側に残る。n は (0, 4) を動くため ⌊n⌋ = 4（z = −1）は飽和時にしか
    現れず、切り捨てなので n は平均で約 0.5 小さく（z は約 0.25 大きく）なる。
    勾配は straight-through で連続値のものを流す。測定サンプリングと併用すると P(1) = ⌊n⌋/4。

    APQB診断（平方根振幅座標論文 式(11)-(12)）:
    - s_raw = tanh(h̃) を APQB の r とみなし、n = 2(1 − r) と η = sech h̃ を記録する
    - bloch=True のときは κ の平均、‖b‖ の平均、純度 Tr ρ² = (1 + ‖b‖²)/2（式(8)）も記録する
    - 補正項 Δ の s_raw 経由の勾配は dr/dh̃ = η² 倍になるため、η² の平均を
      相関経路の勾配ゲイン、η² < saturation_eta2 の割合を飽和率として報告する

    参照: qbnn_layered.py の APQB クラス
    """

    # η² がこれ未満（|h̃| ≳ 3）のユニットは相関経路の勾配が 1% 未満になる
    saturation_eta2 = 1e-2

    def __init__(self, input_dim: int, output_dim: int,
                 lambda_min: float = 0.2, lambda_max: float = 0.5,
                 use_qbnn_layered: bool = True, rho: float = 0.2,  # qbnn_layered.pyを参照
                 bloch: bool = True, bloch_rank: int = 16, bloch_mode: str = 'standard'):
        super().__init__()
        if bloch_mode not in ('standard', 'complete'):
            raise ValueError(f"bloch_mode must be 'standard' or 'complete', got {bloch_mode!r}")
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_qbnn_layered = use_qbnn_layered and QBNN_LAYERED_AVAILABLE

        # λの範囲（θが動けるように）
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        # もつれ補正 ‖λΔ‖ <= rho * ‖h̃‖ となるようクリッピングする係数
        self.rho = rho
        # ログ記録用（学習ループから読み取る、勾配は持たない）
        self.register_buffer('last_correction_norm', torch.tensor(0.0))
        self.register_buffer('last_htilde_norm', torch.tensor(0.0))
        # APQB診断（チェックポイントには保存しない）
        self.register_buffer('last_n_mean', torch.tensor(2.0), persistent=False)
        self.register_buffer('last_eta_mean', torch.tensor(1.0), persistent=False)
        self.register_buffer('last_grad_gain', torch.tensor(1.0), persistent=False)
        self.register_buffer('last_saturation', torch.tensor(0.0), persistent=False)
        self.register_buffer('last_kappa_mean', torch.tensor(0.0), persistent=False)
        self.register_buffer('last_bloch_norm', torch.tensor(0.0), persistent=False)
        self.register_buffer('last_purity', torch.tensor(1.0), persistent=False)
        self.register_buffer('last_upper_sheet', torch.tensor(1.0), persistent=False)
        self.register_buffer('last_depth', torch.tensor(0.0), persistent=False)
        # トークンごとの平均 η (batch, seq)。生成時の温度校正（式(18)）で使う
        self.last_eta_token: Optional[torch.Tensor] = None

        if self.use_qbnn_layered:
            # qbnn_layered.py の EQBNNLayer を内部で使用
            self.eqbnn_core = EQBNNLayer(
                input_dim=input_dim,
                output_dim=output_dim,
                prev_output_dim=input_dim,
                entangle_strength=(lambda_min + lambda_max) / 2
            )
            # コア層のパラメータを参照
            self.W = self.eqbnn_core.linear
            # W_entangle.weightの形状は(output_dim, input_dim)なので、参照として保持
            # forward内で転置して使用する
            self.J_source = self.eqbnn_core.entangle_op.W_entangle.weight
        else:
            # W: 通常の重み行列
            self.W = nn.Linear(input_dim, output_dim)
            
            # J: もつれテンソル（独自）
            self.J = nn.Parameter(torch.randn(input_dim, output_dim) * 0.02)
        
        # λベース値（学習可能、0-1に正規化してから範囲にマッピング）
        self.lambda_base = nn.Parameter(torch.tensor(0.5))
        
        # 層正規化
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # Legacy checkpoint buffer; inference no longer depends on request order.
        self.register_buffer('call_count', torch.tensor(0))

        # 測定サンプリングの割合（0 で無効）。チェックポイントには保存しない
        self.measurement_rate = 0.0
        # n にガウス記号 ⌊·⌋ を付けて整数化するか。チェックポイントには保存しない
        self.n_floor = False

        # 3次元ブロッホニューロン: φ, κ の低ランク射影と x, y 成分の結合 J_x, J_y
        self.bloch = bloch
        self.bloch_rank = bloch_rank
        self.bloch_mode = bloch_mode
        if bloch and bloch_mode == 'complete':
            # 完全ブロッホ球: 双曲面の空間座標 (u, v) と1量子ビットゲート R_j。ゼロ初期化で頂点・恒等
            self.bloch_proj = nn.Linear(input_dim, bloch_rank, bias=False)
            # nn.Linear にしない: NeuroQuantum._init_weights が全 nn.Linear を乱数で初期化し直すため
            self.bloch_uv = nn.Parameter(torch.zeros(bloch_rank, 2 * output_dim))
            self.bloch_uv_bias = nn.Parameter(torch.zeros(2 * output_dim))
            self.bloch_gate = nn.Parameter(torch.zeros(output_dim, 3))
            self.J_xy_in = nn.Parameter(torch.randn(2, input_dim, bloch_rank) * 0.02)
            self.J_xy_out = nn.Parameter(torch.randn(2, bloch_rank, output_dim) * 0.02)
            self._register_load_state_dict_pre_hook(self._fill_missing_bloch_state)
        elif bloch:
            self.bloch_proj = nn.Linear(input_dim, bloch_rank, bias=False)
            self.bloch_phi = nn.Linear(bloch_rank, output_dim)     # 相対位相 φ
            self.bloch_kappa = nn.Linear(bloch_rank, output_dim)   # κ = σ(·)
            # J_c = J_xy_in[c] @ J_xy_out[c] (c = x, y)。J_xy_in をゼロにして初期出力を1次元版と一致させる
            self.J_xy_in = nn.Parameter(torch.zeros(2, input_dim, bloch_rank))
            self.J_xy_out = nn.Parameter(torch.randn(2, bloch_rank, output_dim) * 0.02)
            self._register_load_state_dict_pre_hook(self._fill_missing_bloch_state)

    def _fill_missing_bloch_state(self, state_dict, prefix, *args):
        """1次元版のチェックポイントを strict に読めるよう、欠けたブロッホ用の値を補う。
        J_xy_in はゼロで補うので、読み込み後の出力は1次元版と一致する。
        完全ブロッホ球モードでは (u, v) とゲートをゼロ（頂点・恒等）で補うので同じく一致し、
        J_xy は乱数のまま補う。もう一方のモード固有の値（標準版の φ, κ 射影、完全版の (u, v)
        とゲート）は読み飛ばす。"""
        if not self.bloch:
            return
        other = ('bloch_phi.', 'bloch_kappa.') if self.bloch_mode == 'complete' \
            else ('bloch_uv', 'bloch_gate')
        for key in [k for k in state_dict if k.startswith(tuple(prefix + o for o in other))]:
            del state_dict[key]
        for name, param in self.named_parameters():
            if name.startswith(('bloch_', 'J_xy_')) and prefix + name not in state_dict:
                zero = name.startswith(('bloch_uv', 'bloch_gate')) or (
                    name == 'J_xy_in' and self.bloch_mode == 'standard')
                state_dict[prefix + name] = torch.zeros_like(param) if zero else param.detach().clone()

    def measure_z(self, z: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """式(2): P(1) = n/4 = (1 − z)/2 で計算基底を測定し、測定したニューロンの z を ±1 にする。
        戻り値は (z または測定値, 測定したかどうかの bool マスク)。measurement_rate = 0 なら (z, None)。"""
        if self.measurement_rate <= 0:
            return z, None
        with torch.no_grad():
            zf = z if z.dtype in (torch.float32, torch.float64) else z.float()
            p1 = ((1 - zf) / 2).clamp(0.0, 1.0)
            outcome = (1 - 2 * torch.bernoulli(p1)).to(z.dtype)  # |0⟩ → +1, |1⟩ → −1
            if self.measurement_rate >= 1:
                measured = torch.ones_like(z, dtype=torch.bool)
            else:
                measured = torch.rand_like(p1) < self.measurement_rate
            z_measured = torch.where(measured, outcome, z)
        return z + (z_measured - z).detach(), measured

    def z_eta(self, h_tilde: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """出力ニューロンの (z, η)。通常は (tanh h̃, sech h̃)。n_floor=True のときは
        n = 2(1 − z) をガウス記号で ⌊n⌋ にし、z = 1 − ⌊n⌋/2、η = √(⌊n⌋(4 − ⌊n⌋))/2 とする
        （値は整数化したもの、勾配は straight-through で連続値のもの）。"""
        z = torch.tanh(h_tilde)
        eta = apqb_latent_coords(h_tilde)[1]
        if not self.n_floor:
            return z, eta
        with torch.no_grad():
            # bf16/fp16 は境界の判定がずれるので float32 以上で計算する
            zf = z if z.dtype in (torch.float32, torch.float64) else z.float()
            n_int = torch.floor(2 * (1 - zf)).clamp(0.0, 4.0)
            z_int = (1 - n_int / 2).to(z.dtype)
            eta_int = (torch.sqrt(n_int * (4 - n_int)) / 2).to(eta.dtype)
        return z + (z_int - z).detach(), eta + (eta_int - eta).detach()

    def bloch_vectors(self, h_prev: torch.Tensor, h_tilde: torch.Tensor,
                      z: Optional[torch.Tensor] = None,
                      eta: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """出力ニューロンのブロッホベクトル b = (κη cos φ, κη sin φ, z)（式(6)）と κ を返す。
        z, η を省略すると z_eta(h̃) を使う。b: (..., output_dim, 3)"""
        if z is None or eta is None:
            z, eta = self.z_eta(h_tilde)
        u = self.bloch_proj(h_prev)
        phi = self.bloch_phi(u)
        kappa = torch.sigmoid(self.bloch_kappa(u))
        radial = kappa * eta  # κη: 計算基底の ℓ1 コヒーレンス
        b = torch.stack([radial * torch.cos(phi), radial * torch.sin(phi), z], dim=-1)
        return b, kappa

    def complete_vectors(self, h_prev: torch.Tensor, m: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """完全ブロッホ球ニューロンの b = R_j m (u, v, 1)/ζ（CB4）と κ = ‖b_xy‖ / √(1 − b_z²) を返す。
        m は偏極 tanh h̃（n_floor のときは整数化したもの）。b: (..., output_dim, 3)"""
        uv = self.bloch_proj(h_prev) @ self.bloch_uv + self.bloch_uv_bias
        u, v = uv.unflatten(-1, (self.output_dim, 2)).unbind(-1)
        b = complete_bloch_vectors(m, u, v)
        R = axis_angle_rotation(self.bloch_gate).to(b.dtype)
        b = torch.einsum('oij,...oj->...oi', R, b)
        with torch.no_grad():
            bf = b.detach().float()
            eta = torch.sqrt(torch.clamp(1 - bf[..., 2] ** 2, min=1e-12))
            kappa = torch.clamp(torch.hypot(bf[..., 0], bf[..., 1]) / eta, max=1.0)
        return b, kappa

    def measure_sheet(self, b: torch.Tensor) -> torch.Tensor:
        """CB5: 確率 measurement_rate で各ニューロンを葉軸 b/‖b‖ で測定し、±b/‖b‖（確率 (1 ± ‖b‖)/2）
        に収縮させる。E[測定値] = b なので勾配は straight-through で b のものを流す。"""
        if self.measurement_rate <= 0:
            return b
        with torch.no_grad():
            bf = b.detach().float()
            r = torch.linalg.vector_norm(bf, dim=-1, keepdim=True)
            z_axis = torch.tensor([0.0, 0.0, 1.0], device=b.device)
            axis = torch.where(r > 1e-12, bf / torch.clamp(r, min=1e-12), z_axis)
            outcome = 2 * torch.bernoulli(((1 + r) / 2).clamp(0.0, 1.0)) - 1
            if self.measurement_rate >= 1:
                measured = torch.ones_like(r, dtype=torch.bool)
            else:
                measured = torch.rand_like(r) < self.measurement_rate
            b_measured = torch.where(measured, outcome * axis, bf).to(b.dtype)
        return b + (b_measured - b).detach()

    def _effective_lambda(self) -> torch.Tensor:
        # Preserve the trained mapping and the old first inference call (phase=0).
        # Diversity belongs in explicit sampling, not a process-global call counter.
        return self.lambda_min + (self.lambda_max - self.lambda_min) * (
            0.7 * torch.sigmoid(self.lambda_base) + 0.15
        )
    
    def forward(self, h_prev: torch.Tensor) -> torch.Tensor:
        # 1. 正規化（Bloch球のz座標として解釈）
        s_prev = torch.tanh(h_prev)  # (..., input_dim)
        
        # 2. 線形変換
        h_tilde = self.W(h_prev)  # (..., output_dim)
        
        # 3. 次層の候補を正規化
        s_raw, eta_raw = self.z_eta(h_tilde)  # (..., output_dim)。n_floor なら ⌊n⌋ から
        
        # 4. もつれ補正項 Δ
        # Δ_j = Σ_i J_{ij} s^(l)_i * s^(l+1)_{raw,j}
        # J: (input_dim, output_dim)
        # s_prev: (..., input_dim)
        # s_raw: (..., output_dim)
        # delta: (..., output_dim)
        # 各jについて: delta_j = Σ_i (J_{ij} * s_prev_i) * s_raw_j
        
        # Jの形状を確認して転置（use_qbnn_layeredの場合、J_sourceは(output_dim, input_dim)）
        if self.use_qbnn_layered:
            J = self.J_source.t()  # (input_dim, output_dim)に転置
        else:
            J = self.J  # 既に(input_dim, output_dim)
        
        # まず J_{ij} * s_prev_i を計算: (..., output_dim)
        J_s_prev = torch.einsum('...i,ij->...j', s_prev, J)  # (..., output_dim)
        bloch = None
        if self.bloch and self.bloch_mode == 'complete':
            # 完全ブロッホ球ニューロン: Δ_j = F_j · b_j, b_j = R_j m_j P(q_j)。測定は葉軸で行う
            bloch, kappa = self.complete_vectors(h_prev, s_raw)
            b = self.measure_sheet(bloch)
            field_xy = torch.einsum('...i,cik->c...k', s_prev, self.J_xy_in)
            field_xy = torch.einsum('c...k,cko->c...o', field_xy, self.J_xy_out)
            delta = J_s_prev * b[..., 2] + field_xy[0] * b[..., 0] + field_xy[1] * b[..., 1]
        else:
            # 次に s_raw_j を掛ける（z 成分）。測定サンプリング中は測定値 ±1 を使う
            z, measured = self.measure_z(s_raw)
            delta = J_s_prev * z  # (..., output_dim)

        if self.bloch and self.bloch_mode == 'standard':
            # 3次元ブロッホニューロン: Δ_j = F_j · b_j（z 成分は上で計算済み）
            bloch, kappa = self.bloch_vectors(h_prev, h_tilde, s_raw, eta_raw)
            field_xy = torch.einsum('...i,cik->c...k', s_prev, self.J_xy_in)
            field_xy = torch.einsum('c...k,cko->c...o', field_xy, self.J_xy_out)
            x, y = bloch[..., 0], bloch[..., 1]
            if measured is not None:
                # 測定で |0⟩/|1⟩ に収縮したニューロンは位相とコヒーレンスを失う
                coherent = (~measured).to(x.dtype)
                x, y = x * coherent, y * coherent
            delta = delta + field_xy[0] * x + field_xy[1] * y
        
        # 5. 学習時と推論時で同じλを使い、呼び出し順による変動を防ぐ。
        lambda_eff = self._effective_lambda()
        
        # 6. もつれ補正のクリッピング: ‖λΔ‖ <= rho * ‖h̃‖ となるよう制御する
        # (補正が通常経路h̃を上回って出力を不安定化させないための安全弁)
        correction = lambda_eff * delta
        htilde_norm = h_tilde.norm(dim=-1, keepdim=True)
        correction_norm = correction.norm(dim=-1, keepdim=True)
        clip_scale = torch.clamp(self.rho * htilde_norm / (correction_norm + 1e-6), max=1.0)
        correction = correction * clip_scale

        with torch.no_grad():
            self.last_correction_norm = correction.norm(dim=-1).mean().detach()
            self.last_htilde_norm = htilde_norm.mean().detach()
            n_apqb, eta = apqb_latent_coords(h_tilde.detach().float())
            eta2 = eta * eta
            self.last_n_mean = n_apqb.mean()
            self.last_eta_mean = eta.mean()
            self.last_grad_gain = eta2.mean()
            self.last_saturation = (eta2 < self.saturation_eta2).float().mean()
            self.last_eta_token = eta.mean(dim=-1)
            if bloch is not None:
                norm2 = (bloch.detach().float() ** 2).sum(-1)
                self.last_kappa_mean = kappa.detach().float().mean()
                self.last_bloch_norm = norm2.sqrt().mean()
                self.last_purity = ((1 + norm2) / 2).mean()
                # どちらの葉の半球体にいるか（b_z ≥ 0 が上の葉）と、葉軸の頂点からの双曲深さ
                # ρ = arccosh(‖b‖ / |b_z|)（CB2: |cos Θ| = sech ρ）
                bz = bloch.detach().float()[..., 2]
                self.last_upper_sheet = (bz >= 0).float().mean()
                cos_t = bz.abs() / torch.clamp(norm2.sqrt(), min=1e-12)
                self.last_depth = torch.acosh(1 / torch.clamp(cos_t, min=1e-6)).median()

        # 7. 有効入力
        h_hat = h_tilde + correction

        # 8. 層正規化 + GELU活性化
        output = self.layer_norm(h_hat)
        output = F.gelu(output)
        
        return output
    
    def get_quantum_info(self) -> Dict:
        """量子情報を取得"""
        with torch.no_grad():
            lambda_eff = self._effective_lambda().item()
            
            # Jの形状を確認（use_qbnn_layeredの場合、転置が必要）
            if self.use_qbnn_layered:
                J = self.J_source.t()  # (input_dim, output_dim)に転置
            else:
                J = self.J  # 既に(input_dim, output_dim)
            
            info = {
                'lambda_min': self.lambda_min,
                'lambda_max': self.lambda_max,
                'lambda_eff': lambda_eff,
                'J_mean': J.mean().item(),
                'J_std': J.std().item(),
                'J_max': J.max().item(),
                'source': 'qbnn_layered.py' if self.use_qbnn_layered else 'builtin',
                # 直近の forward の APQB 座標（平方根振幅座標論文 式(11)-(12)）
                'apqb_n_mean': self.last_n_mean.item(),
                'apqb_p1_mean': self.last_n_mean.item() / 4,
                'apqb_eta_mean': self.last_eta_mean.item(),
                'apqb_grad_gain': self.last_grad_gain.item(),
                'apqb_saturation': self.last_saturation.item(),
                'bloch': self.bloch,
            }
            if self.bloch:
                # 3次元ブロッホニューロン（式(6)・式(8)）
                info['bloch_kappa_mean'] = self.last_kappa_mean.item()
                info['bloch_norm_mean'] = self.last_bloch_norm.item()
                info['bloch_purity_mean'] = self.last_purity.item()
                info['bloch_mode'] = self.bloch_mode
                info['bloch_upper_sheet_frac'] = self.last_upper_sheet.item()
                info['bloch_depth_median'] = self.last_depth.item()
                Jx, Jy = (self.J_xy_in[c] @ self.J_xy_out[c] for c in range(2))
                info['J_xy_norm'] = torch.sqrt(Jx.pow(2).sum() + Jy.pow(2).sum()).item()
            
            # qbnn_layered.py使用時は追加情報を取得
            if self.use_qbnn_layered:
                info['entangle_strength'] = self.eqbnn_core.entangle_op.entangle_strength.item()
            
            return info


# ========================================
# Part 1.5: Local Attention (Limited Attention)
# ========================================

class LocalAttention(nn.Module):
    """
    Local Attention (Restricted Window Attention)

    遠くの単語を見る必要性をサポートしながら、
    メモリ効率を保つための限定的なAttention実装。

    固定ウィンドウ内のみで Self-Attention を計算。
    長い系列は重なりのあるK/V範囲に分割し、計算量をO(seq_len * window)に抑える。
    """

    def __init__(self, embed_dim: int, num_heads: int, attention_window: int = 512, dropout: float = 0.1):
        super().__init__()
        if attention_window < 1:
            raise ValueError("attention_window must be a positive integer")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention_window = attention_window
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                *, kv_cache=None) -> torch.Tensor:
        """
        Local Self-Attention with limited window

        Args:
            x: (batch, seq_len, embed_dim)
            mask: Optional causal mask, shape (*, *, seq_len, seq_len), 1=keep / 0=masked

        Returns:
            output: (batch, seq_len, embed_dim)
        """
        batch, seq_len, embed_dim = x.shape

        # Project to Q, K, V
        q = self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)

        # Transpose to (batch, num_heads, seq_len, head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if kv_cache is not None and self in kv_cache:
            # The single query is at the *end* of the window. A rectangular
            # is_causal=True mask would align it with the first key instead.
            past_k, past_v = kv_cache[self]
            k = torch.cat((past_k, k), dim=-2)
            v = torch.cat((past_v, v), dim=-2)
            output = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            output = self._local_attention(q, k, v, mask)

        if kv_cache is not None and self.attention_window > 1:
            # Reserve one slot for the next token. Copy long prompt slices
            # so that their views don't keep the full projection alive.
            keep = self.attention_window - 1
            tail_k, tail_v = k[..., -keep:, :], v[..., -keep:, :]
            if seq_len > keep:
                tail_k, tail_v = tail_k.clone(), tail_v.clone()
            kv_cache[self] = tail_k, tail_v

        # Reshape back to (batch, seq_len, embed_dim)
        output = output.transpose(1, 2).contiguous()
        output = output.view(batch, seq_len, embed_dim)

        # Output projection
        output = self.out_proj(output)

        return output

    def _local_attention(self, q, k, v, mask):
        """Exact causal attention with at most window x (2*window-1) scores per block.

        External masks retain the existing nonzero=keep semantics and must be
        broadcastable to (batch, heads, seq_len, seq_len). A padding-only mask
        can be supplied as (batch, 1, 1, seq_len), without a quadratic allocation.
        PyTorch selects the available SDPA backend; no CUDA-only kernel is required.
        """
        batch, num_heads, seq_len, _ = q.shape
        dropout_p = self.dropout.p if self.training else 0.0
        if seq_len <= self.attention_window and mask is None:
            return F.scaled_dot_product_attention(
                q, k, v, is_causal=True, dropout_p=dropout_p, scale=self.scale
            )

        # broadcast_to is a view; convert to boolean/device only after slicing.
        if mask is not None:
            mask = torch.broadcast_to(mask, (batch, num_heads, seq_len, seq_len))

        outputs = []
        window = self.attention_window
        for start in range(0, seq_len, window):
            end = min(start + window, seq_len)
            key_start = max(0, start - window + 1)
            query_positions = torch.arange(start, end, device=q.device)[:, None]
            key_positions = torch.arange(key_start, end, device=q.device)[None, :]
            allowed = ((key_positions <= query_positions)
                       & (key_positions > query_positions - window))
            if mask is not None:
                external = mask[..., start:end, key_start:end].to(device=q.device)
                allowed = allowed & (external != 0)
            outputs.append(F.scaled_dot_product_attention(
                q[..., start:end, :], k[..., key_start:end, :], v[..., key_start:end, :],
                attn_mask=allowed, dropout_p=dropout_p, scale=self.scale,
            ))
        return torch.cat(outputs, dim=-2)


# ========================================
# Part 2: QBNN-FeedForward (Attention-Free Layer)
# ========================================

class QBNNFeedForwardBlock(nn.Module):
    """
    QBNN Feed-Forward Only Block (Attention Removed)

    Self-Attention の代わりにFeed-Forward層を使用
    """

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1,
                 lambda_val: float = 0.5, max_positions: int = 1024):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # Feed-Forward layer replaces attention
        self.feedforward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Feed-Forward Block (No Self-Attention)

        Args:
            x: (batch, seq, embed_dim)
            mask: Optional attention mask (unused)

        Returns:
            (batch, seq, embed_dim)
        """
        return self.feedforward(x)


# ========================================
# Part 3: QBNN-Transformer Block
# ========================================

class QBNNTransformerBlock(nn.Module):
    """
    GPTデコーダーブロック（Local Attention + QBNN FFN ハイブリッド版）

    ユーザー推奨構成:
    - Local Attention: 補助的 (attention_window=512)
    - QBNN層: 主役 (状態圧縮・メモリ効率)

    構造:
    1. Pre-norm LayerNorm
    2. Local Self-Attention (限定的)
    3. Residual Connection
    4. Pre-norm LayerNorm
    5. Feed-Forward Network (標準FFN + QBNN拡張)
    6. Residual Connection
    """

    def __init__(self, config: NeuroQuantumConfig):
        super().__init__()

        # Pre-norm LayerNorms
        self.norm1 = nn.LayerNorm(config.embed_dim)
        self.norm2 = nn.LayerNorm(config.embed_dim)

        # Local Attention (補助役)
        self.local_attention = LocalAttention(
            embed_dim=config.embed_dim,
            num_heads=config.num_heads,
            attention_window=config.attention_window,
            dropout=config.dropout
        )

        # GPT標準FFN: Linear → GELU → Linear
        self.ffn_standard = nn.Sequential(
            nn.Linear(config.embed_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.embed_dim),
            nn.Dropout(config.dropout)
        )

        # QBNN拡張FFN（個別レイヤーにアクセス可能にするため、Sequentialではなく個別に定義）
        self.ffn_qbnn_layer1 = QBNNLayer(
            config.embed_dim, config.hidden_dim,
            lambda_min=config.lambda_entangle * 0.5,
            lambda_max=config.lambda_entangle * 1.5,
            bloch=getattr(config, 'qbnn_bloch', True),
            bloch_rank=getattr(config, 'qbnn_bloch_rank', 16),
            bloch_mode=getattr(config, 'qbnn_bloch_mode', 'standard'),
        )
        self.ffn_qbnn_dropout = nn.Dropout(config.dropout)
        self.ffn_qbnn_layer2 = QBNNLayer(
            config.hidden_dim, config.embed_dim,
            lambda_min=config.lambda_entangle * 0.5,
            lambda_max=config.lambda_entangle * 1.5,
            bloch=getattr(config, 'qbnn_bloch', True),
            bloch_rank=getattr(config, 'qbnn_bloch_rank', 16),
            bloch_mode=getattr(config, 'qbnn_bloch_mode', 'standard'),
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None,
                *, kv_cache=None) -> torch.Tensor:
        """
        ハイブリッドデコーダーフォワード (Local Attention + QBNN)

        Args:
            x: (batch, seq, embed_dim)
            mask: Optional causal mask

        Returns:
            (batch, seq, embed_dim)
        """
        # === Attention SubLayer ===
        residual = x
        x = self.norm1(x)
        attn_out = self.local_attention(x, mask, kv_cache=kv_cache)
        x = residual + self.dropout(attn_out)

        # === Feed-Forward SubLayer ===
        residual = x
        x = self.norm2(x)

        # 標準FFN + QBNN拡張（ブレンド）
        ffn_standard_out = self.ffn_standard(x)
        # QBNN拡張FFN
        ffn_qbnn_out = self.ffn_qbnn_layer1(x)
        ffn_qbnn_out = self.ffn_qbnn_dropout(ffn_qbnn_out)
        ffn_qbnn_out = self.ffn_qbnn_layer2(ffn_qbnn_out)

        # ブレンド比率: 標準FFN 70% + QBNN拡張 30%
        ffn_out = 0.7 * ffn_standard_out + 0.3 * ffn_qbnn_out

        x = residual + self.dropout(ffn_out)

        return x


# ========================================
# Part 4: Embedding（埋め込み層）
# ========================================

class OpenAIEmbeddingWrapper:
    """
    OpenAI Embedding API ラッパー
    
    テキストを直接OpenAI APIに送信してエンベディングを取得
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "text-embedding-3-large", dimensions: Optional[int] = None):
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI APIが利用できません。openai>=1.0.0をインストールしてください。")
        
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI APIキーが必要です。OPENAI_API_KEY環境変数を設定するか、api_key引数を指定してください。")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        
        # モデルごとのデフォルト次元
        if dimensions is not None:
            self.embed_dim = dimensions
            self.dimensions = dimensions
        elif "ada-002" in model:
            self.embed_dim = 1536
            self.dimensions = None
        elif "embedding-3-large" in model:
            self.embed_dim = 3072  # text-embedding-3-largeのデフォルト次元
            self.dimensions = None
        elif "embedding-3-small" in model:
            self.embed_dim = 1536  # text-embedding-3-smallのデフォルト次元
            self.dimensions = None
        else:
            self.embed_dim = 3072  # デフォルト
            self.dimensions = None
    
    def get_embeddings(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """
        テキストのリストからエンベディングを取得
        
        Args:
            texts: テキストのリスト
            batch_size: バッチサイズ（API制限を考慮）
        
        Returns:
            (N, embed_dim) エンベディング配列
        """
        all_embeddings = []
        
        # バッチ処理
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            
            try:
                # dimensionsパラメータを指定可能（text-embedding-3-large等で使用）
                params = {
                    "model": self.model,
                    "input": batch
                }
                if self.dimensions is not None:
                    params["dimensions"] = self.dimensions
                
                response = self.client.embeddings.create(**params)
                
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
            except Exception as e:
                raise RuntimeError(f"OpenAI APIエラー: {e}")
        
        return np.array(all_embeddings)


class GoogleEmbeddingWrapper:
    """
    Google Text Embedding API ラッパー

    Google Generative AI (Gemini) のテキストエンベディングAPIを使用
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "models/embedding-gemma-300m", task_type: str = "RETRIEVAL_DOCUMENT"):
        """
        Args:
            api_key: Google API キー（Noneの場合はGOOGLE_API_KEY環境変数を使用）
            model: エンベディングモデル名
                - "models/embedding-gemma-300m": 300次元（日本語対応、推奨）
                - "models/text-embedding-004": 768次元（デフォルト、最新）
                - "models/embedding-001": 768次元
            task_type: タスクタイプ
                - "RETRIEVAL_DOCUMENT": ドキュメント検索用（デフォルト）
                - "RETRIEVAL_QUERY": クエリ検索用
                - "SEMANTIC_SIMILARITY": 意味的類似度
                - "CLASSIFICATION": 分類用
        """
        if not GOOGLE_GENAI_AVAILABLE:
            raise ImportError("google-generativeai がインストールされていません。pip install google-generativeai を実行してください。")

        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Google APIキーが必要です。GOOGLE_API_KEY環境変数を設定するか、api_key引数を指定してください。")

        genai.configure(api_key=self.api_key)
        self.model = model
        self.task_type = task_type
        # モデルごとのデフォルト次元
        if "gemma-300m" in model:
            self.embed_dim = 300  # embedding-gemma-300m は 300 次元
        else:
            self.embed_dim = 768  # その他は 768 次元がデフォルト

    def get_embeddings(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """
        テキストのリストからエンベディングを取得

        Args:
            texts: テキストのリスト
            batch_size: バッチサイズ

        Returns:
            (N, embed_dim) エンベディング配列
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]

            try:
                result = genai.embed_content(
                    model=self.model,
                    content=batch,
                    task_type=self.task_type,
                )
                # result['embedding'] はバッチの場合リストのリスト
                if isinstance(result['embedding'][0], list):
                    all_embeddings.extend(result['embedding'])
                else:
                    all_embeddings.append(result['embedding'])
            except Exception as e:
                raise RuntimeError(f"Google Embedding APIエラー: {e}")

        embeddings = np.array(all_embeddings)
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)
        self.embed_dim = embeddings.shape[-1]
        return embeddings


class SentenceTransformersEmbeddingWrapper:
    """
    Sentence-Transformers ラッパー（ローカル埋め込み）

    HuggingFace Hub のモデルを使用してローカルでテキストエンベディングを生成

    対応モデル例:
    - "google/embeddinggemma-300m": 300次元（日本語対応、推奨）
    - "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 384次元
    - "sentence-transformers/all-MiniLM-L6-v2": 384次元
    """

    def __init__(self, model_name: str = "google/embeddinggemma-300m", device: str = "cuda"):
        """
        Args:
            model_name: HuggingFace Hub のモデルID
            device: 実行デバイス ("cuda" または "cpu")
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("sentence-transformers がインストールされていません。pip install sentence-transformers を実行してください。")

        self.model_name = model_name
        self.device = device

        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name, device=device)
        self.embed_dim = self.model.get_sentence_embedding_dimension()
        print(f"✓ Model loaded. Embedding dimension: {self.embed_dim}")

    def get_embeddings(self, texts: list, batch_size: int = 32) -> np.ndarray:
        """
        テキストのリストからエンベディングを取得（1回の呼び出しでバッチ全体を処理）

        Args:
            texts: テキストのリスト
            batch_size: バッチサイズ

        Returns:
            (N, embed_dim) エンベディング配列
        """
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
            return embeddings
        except Exception as e:
            raise RuntimeError(f"Embedding生成エラー: {e}")


class NeuroQuantumEmbedding(nn.Module):
    """
    ニューロQ 埋め込み層

    Token → テキストエンベディング + 位置エンコーディング

    OpenAI/Google Embedding APIを使用するオプションあり
    """

    def __init__(
        self,
        config: NeuroQuantumConfig,
        use_openai_embedding: bool = False,
        openai_api_key: Optional[str] = None,
        openai_model: str = "text-embedding-3-large",
        use_google_embedding: bool = False,
        google_api_key: Optional[str] = None,
        google_model: str = "models/text-embedding-004",
        use_sentence_transformers: bool = False,
        sentence_transformers_model: str = "google/embeddinggemma-300m",
        tokenizer = None  # トークン化済みテキストを復元するためのトークナイザー
    ):
        super().__init__()

        self.use_openai_embedding = use_openai_embedding
        self.use_google_embedding = use_google_embedding
        self.use_sentence_transformers = use_sentence_transformers
        self.use_external_embedding = use_openai_embedding or use_google_embedding or use_sentence_transformers
        self.config = config
        self.tokenizer = tokenizer

        self.openai_wrapper = None
        self.google_wrapper = None
        self.sentence_transformers_wrapper = None
        self.projection = None
        self._vocab_embedding_initialized = False

        if use_sentence_transformers:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                warnings.warn("sentence-transformers がインストールされていません。従来の埋め込みを使用します。")
                self.use_sentence_transformers = False
                self.use_external_embedding = use_openai_embedding or use_google_embedding

            if self.use_sentence_transformers:
                # embedding-gemmaはトークン単位ではなく文単位のエンベディングモデルのため、
                # 毎フォワードでAPI呼び出しをすると (1) 全トークン位置に同一ベクトルが
                # コピーされてしまいトークン固有の情報が失われる (2) 実行時オーバーヘッドが
                # 大きく学習が不安定・低速になる、という問題がある。
                # そこで語彙の各サブワード片を1回だけembedding-gemmaでベクトル化し、
                # 通常の学習可能Embedding層の初期値として使う（以降は通常のlookupのみ）。
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
                wrapper = SentenceTransformersEmbeddingWrapper(
                    model_name=sentence_transformers_model,
                    device=device
                )
                actual_embed_dim = wrapper.embed_dim

                vocab_size = config.vocab_size
                pieces = None
                if tokenizer is not None and getattr(tokenizer, "sp", None) is not None:
                    pieces = [tokenizer.sp.IdToPiece(i) for i in range(vocab_size)]
                    pieces = [p.replace("▁", " ").strip() or "." for p in pieces]
                if pieces is None:
                    pieces = [str(i) for i in range(vocab_size)]

                print(f"   🔤 embedding-gemmaで語彙 {vocab_size} 件のトークン埋め込みを事前計算中...")
                vocab_vectors = wrapper.get_embeddings(pieces, batch_size=256)

                self.text_embedding = nn.Embedding(vocab_size, actual_embed_dim)
                with torch.no_grad():
                    self.text_embedding.weight.copy_(
                        torch.tensor(np.array(vocab_vectors), dtype=torch.float32)
                    )
                self._vocab_embedding_initialized = True
                print(f"   ✅ 事前計算完了（以降はembedding-gemmaへの実行時呼び出しなし）")

                # 事前計算後は外部呼び出し不要。forward()では通常のtext_embedding経路を使う
                self.use_external_embedding = False
                del wrapper

                if actual_embed_dim != config.embed_dim:
                    self.projection = nn.Linear(actual_embed_dim, config.embed_dim)
                else:
                    self.projection = nn.Identity()

        elif use_google_embedding:
            if not GOOGLE_GENAI_AVAILABLE:
                warnings.warn("Google Generative AI APIが利用できません。従来の埋め込みを使用します。")
                self.use_google_embedding = False
                self.use_external_embedding = use_openai_embedding

            if self.use_google_embedding:
                self.google_wrapper = GoogleEmbeddingWrapper(
                    api_key=google_api_key,
                    model=google_model
                )
                actual_embed_dim = self.google_wrapper.embed_dim
                if actual_embed_dim != config.embed_dim:
                    warnings.warn(
                        f"Google Embedding次元({actual_embed_dim})が設定次元({config.embed_dim})と異なります。"
                        f"射影層を追加します。"
                    )
                    self.projection = nn.Linear(actual_embed_dim, config.embed_dim)
                else:
                    self.projection = nn.Identity()

        if use_openai_embedding and not self.use_google_embedding:
            if not OPENAI_AVAILABLE:
                warnings.warn("OpenAI APIが利用できません。従来の埋め込みを使用します。")
                self.use_openai_embedding = False
                self.use_external_embedding = False

            if self.use_openai_embedding:
                self.openai_wrapper = OpenAIEmbeddingWrapper(
                    api_key=openai_api_key,
                    model=openai_model
                )
                actual_embed_dim = self.openai_wrapper.embed_dim
                if actual_embed_dim != config.embed_dim:
                    warnings.warn(
                        f"OpenAI Embedding次元({actual_embed_dim})が設定次元({config.embed_dim})と異なります。"
                        f"射影層を追加します。"
                    )
                    self.projection = nn.Linear(actual_embed_dim, config.embed_dim)
                else:
                    self.projection = nn.Identity()

        if not self.use_external_embedding and not self._vocab_embedding_initialized:
            # 従来のテキストエンベディング（embedding-gemmaで事前計算済みの場合は上書きしない）
            self.text_embedding = nn.Embedding(config.vocab_size, config.embed_dim)

        # 位置埋め込み（学習可能）- 外部Embedding使用時も必要
        self.position_embedding = nn.Embedding(config.max_seq_len, config.embed_dim)

        # ドロップアウト
        self.dropout = nn.Dropout(config.dropout)

        # 埋め込み次元
        self.embed_dim = config.embed_dim
    
    def forward(self, token_ids: torch.Tensor, texts: Optional[List[str]] = None) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, seq) トークンID
            texts: OpenAI Embedding使用時に必要。トークンIDに対応するテキストのリスト
        """
        batch_size, seq_len = token_ids.shape

        # Bounds checking to prevent CUDA gather index out of bounds error
        # Clamp token_ids to valid range [0, vocab_size-1]
        token_ids = token_ids.clamp(0, self.config.vocab_size - 1)

        # Clamp sequence length to max_seq_len
        if seq_len > self.config.max_seq_len:
            token_ids = token_ids[:, :self.config.max_seq_len]
            seq_len = self.config.max_seq_len

        # 外部エンベディング（Sentence-Transformers / Google / OpenAI）を使用するかチェック
        external_wrapper = self.sentence_transformers_wrapper or self.google_wrapper or self.openai_wrapper

        if self.use_external_embedding and external_wrapper is not None:
            if texts is None:
                if self.tokenizer is not None:
                    # トークンIDからテキストを復元
                    texts = []
                    for batch_idx in range(batch_size):
                        token_seq = token_ids[batch_idx].cpu().tolist()
                        text = self.tokenizer.decode(token_seq)
                        texts.append(text)
                else:
                    raise ValueError(
                        "外部Embedding使用時は、texts引数またはtokenizerが必要です。"
                    )

            # APIからエンベディングを取得
            # 注意: APIは文全体のエンベディングを返すため、
            # トークン単位ではなく文単位で処理
            # バッチ全体を1回の呼び出しで処理（サンプルごとのループを回避し高速化）
            embeddings_array = external_wrapper.get_embeddings(texts)

            # テンソルに変換
            text_embeds = torch.tensor(
                np.array(embeddings_array),
                device=token_ids.device,
                dtype=torch.float32
            )

            # 次元が異なる場合は射影
            text_embeds = self.projection(text_embeds)

            # シーケンス長に合わせて拡張（文全体のエンベディングを各トークンに適用）
            if text_embeds.dim() == 2:
                text_embeds = text_embeds.unsqueeze(1).expand(-1, seq_len, -1)
        else:
            # 従来のテキストエンベディング（embedding-gemma事前計算版の場合は次元射影も適用）
            text_embeds = self.text_embedding(token_ids)
            if self._vocab_embedding_initialized and self.projection is not None:
                text_embeds = self.projection(text_embeds)

        # 位置埋め込み
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)
        # Clamp positions to valid range [0, max_seq_len-1]
        positions = positions.clamp(0, self.config.max_seq_len - 1)
        pos_embeds = self.position_embedding(positions)

        # 合成
        embeds = text_embeds + pos_embeds
        embeds = self.dropout(embeds)

        return embeds


# ========================================
# Part 5: Output Head（出力層）
# ========================================

class NeuroQuantumHead(nn.Module):
    """
    ニューロQ 出力ヘッド
    
    ベクトル → 語彙確率への変換
    """
    
    def __init__(self, config: NeuroQuantumConfig):
        super().__init__()
        
        # 最終正規化
        self.norm = nn.LayerNorm(config.embed_dim)
        
        # 語彙への線形変換
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)
        return logits


# ========================================
# Part 5.5: State-dict migration (old → new architecture)
# ========================================

def migrate_legacy_state_dict(state_dict: dict, model: "NeuroQuantum") -> dict:
    """
    Migrate a legacy checkpoint state_dict to the current NeuroQuantum architecture.

    Legacy key format (old model):
        embed.weight, pos_embed.weight,
        layers.{i}.attn.in_proj_weight/bias, layers.{i}.attn.out_proj.weight/bias,
        layers.{i}.qbnn.J, layers.{i}.qbnn.linear.weight/bias,
        layers.{i}.qbnn.norm.weight/bias,
        layers.{i}.norm1.weight/bias, layers.{i}.norm2.weight/bias,
        head.weight, head.bias

    Current key format (NeuroQuantum - Attention-Free with Local Attention):
        token_embedding.weight, position_embedding.weight,
        transformer_blocks.{i}.norm1/norm2.*,
        transformer_blocks.{i}.local_attention.*,
        transformer_blocks.{i}.ffn_standard/ffn_qbnn_layer1/ffn_qbnn_layer2.*,
        final_norm.*, output_head.weight
    """
    model_state = model.state_dict()

    # Quick check: if state_dict already has new-style keys, filter and fill missing
    if any(k.startswith("transformer_blocks.") for k in state_dict):
        # Filter out old attention keys that don't exist in current model
        new_state = {}
        obsolete_patterns = [
            ".attention.J_attn",
            ".attention.lambda_attn",
            ".attention.q_proj.",
            ".attention.k_proj.",
            ".attention.v_proj.",
            ".attention.out_proj.",
        ]

        skipped_count = 0
        for k, v in state_dict.items():
            # Skip obsolete attention keys
            is_obsolete = any(pattern in k for pattern in obsolete_patterns)
            if is_obsolete:
                skipped_count += 1
                if skipped_count <= 10:  # Log only first 10
                    print(f"[migrate] Skipping obsolete attention key: {k}")
                continue
            # Keep valid keys that exist in the current model
            if k in model_state:
                new_state[k] = v
            else:
                # Also skip keys that don't exist in current model
                print(f"[migrate] Skipping key not in current model: {k}")

        if skipped_count > 10:
            print(f"[migrate] ... and {skipped_count - 10} more obsolete keys")

        # Fill unmapped keys with current (initialized) values
        for k, v in model_state.items():
            if k not in new_state:
                new_state[k] = v

        print(f"[migrate] Loaded {len(new_state)} keys from checkpoint (skipped {skipped_count + (len(state_dict) - len(new_state) - skipped_count)} incompatible keys)")
        return new_state

    # Check for legacy keys
    if not any(k.startswith("layers.") for k in state_dict):
        new_state = dict(state_dict)
        for k, v in model_state.items():
            if k not in new_state:
                new_state[k] = v
        return new_state

    print("[migrate] Legacy checkpoint detected — converting keys to NeuroQuantum format")
    new_state = {}
    embed_dim = model.config.embed_dim

    # --- Simple renames ---
    rename_map = {
        "embed.weight": "token_embedding.weight",
        "pos_embed.weight": "position_embedding.weight",
    }
    for old_key, new_key in rename_map.items():
        if old_key in state_dict and new_key in model_state:
            old_t = state_dict[old_key]
            new_t = model_state[new_key]
            if old_t.shape == new_t.shape:
                new_state[new_key] = old_t
            else:
                print(f"[migrate] Shape mismatch for {old_key} {old_t.shape} → {new_key} {new_t.shape}, skipping")

    # --- Per-layer mapping ---
    num_layers = model.config.num_layers
    for i in range(num_layers):
        prefix_old = f"layers.{i}"
        prefix_new = f"transformer_blocks.{i}"

        # norm1, norm2 (direct rename)
        for norm_name in ("norm1", "norm2"):
            for param in ("weight", "bias"):
                ok = f"{prefix_old}.{norm_name}.{param}"
                nk = f"{prefix_new}.{norm_name}.{param}"
                if ok in state_dict and nk in model_state:
                    if state_dict[ok].shape == model_state[nk].shape:
                        new_state[nk] = state_dict[ok]

        # Attention: split in_proj_weight/bias into q_proj, k_proj, v_proj
        in_proj_w = state_dict.get(f"{prefix_old}.attn.in_proj_weight")
        if in_proj_w is not None and in_proj_w.shape[0] == 3 * embed_dim:
            q_w, k_w, v_w = in_proj_w.chunk(3, dim=0)
            new_state[f"{prefix_new}.attention.q_proj.weight"] = q_w
            new_state[f"{prefix_new}.attention.k_proj.weight"] = k_w
            new_state[f"{prefix_new}.attention.v_proj.weight"] = v_w

        in_proj_b = state_dict.get(f"{prefix_old}.attn.in_proj_bias")
        if in_proj_b is not None and in_proj_b.shape[0] == 3 * embed_dim:
            q_b, k_b, v_b = in_proj_b.chunk(3, dim=0)
            new_state[f"{prefix_new}.attention.q_proj.bias"] = q_b
            new_state[f"{prefix_new}.attention.k_proj.bias"] = k_b
            new_state[f"{prefix_new}.attention.v_proj.bias"] = v_b

        # Attention out_proj
        for param in ("weight", "bias"):
            ok = f"{prefix_old}.attn.out_proj.{param}"
            nk = f"{prefix_new}.attention.out_proj.{param}"
            if ok in state_dict and nk in model_state:
                if state_dict[ok].shape == model_state[nk].shape:
                    new_state[nk] = state_dict[ok]

        # qbnn.J → attention.J_attn (reshape if possible)
        old_j = state_dict.get(f"{prefix_old}.qbnn.J")
        j_attn_key = f"{prefix_new}.attention.J_attn"
        if old_j is not None and j_attn_key in model_state:
            target_shape = model_state[j_attn_key].shape
            if old_j.shape == target_shape:
                new_state[j_attn_key] = old_j
            elif old_j.numel() == model_state[j_attn_key].numel():
                new_state[j_attn_key] = old_j.reshape(target_shape)
                print(f"[migrate] Reshaped {prefix_old}.qbnn.J {old_j.shape} → {target_shape}")

        # qbnn.linear → ffn_qbnn_layer1.W (if shapes match)
        for param in ("weight", "bias"):
            ok = f"{prefix_old}.qbnn.linear.{param}"
            # Try mapping to the QBNN layer's inner linear
            nk_candidates = [
                f"{prefix_new}.ffn_qbnn_layer1.W.{param}",
                f"{prefix_new}.ffn_qbnn_layer1.eqbnn_core.linear.{param}",
            ]
            if ok in state_dict:
                for nk in nk_candidates:
                    if nk in model_state and state_dict[ok].shape == model_state[nk].shape:
                        new_state[nk] = state_dict[ok]
                        break

        # qbnn.norm → ffn_qbnn_layer1.layer_norm (if shapes match)
        for param in ("weight", "bias"):
            ok = f"{prefix_old}.qbnn.norm.{param}"
            nk_candidates = [
                f"{prefix_new}.ffn_qbnn_layer1.layer_norm.{param}",
            ]
            if ok in state_dict:
                for nk in nk_candidates:
                    if nk in model_state and state_dict[ok].shape == model_state[nk].shape:
                        new_state[nk] = state_dict[ok]
                        break

    # --- Output head ---
    if "head.weight" in state_dict and "output_head.weight" in model_state:
        if state_dict["head.weight"].shape == model_state["output_head.weight"].shape:
            new_state["output_head.weight"] = state_dict["head.weight"]
    # head.bias is dropped (output_head has bias=False)

    # --- Final norm (not in old model — keep default init) ---

    mapped = len(new_state)
    total_new = len(model_state)
    print(f"[migrate] Mapped {mapped}/{total_new} parameters from legacy checkpoint")

    # Fill unmapped keys with current (initialized) values
    for k, v in model_state.items():
        if k not in new_state:
            new_state[k] = v

    return new_state


# ========================================
# Part 6: ニューロQ モデル本体
# ========================================

class NeuroQuantum(nn.Module):
    """
    ニューロQ: GPT型デコーダーのみのTransformer（QBNN拡張版）
    
    ===== 図4-15: GPTモデルのアーキテクチャ =====
    
    (下から上へ)
    
    [入力] トークン化されたテキスト
           ↓
    [1] トークン埋め込み層 (Token Embedding)
           ↓
    [2] 位置埋め込み層 (Position Embedding)
           ↓
    [3] ドロップアウト
           ↓
    ┌─────────────────────────────────────┐
    │   Transformerブロック × N回          │
    │  ┌───────────────────────────────┐  │
    │  │ [4] LayerNorm                 │  │
    │  │        ↓                      │  │
    │  │ [5] フィードフォワード + QBNN   │  │
    │  │        ↓                      │  │
    │  │ [6] ドロップアウト             │  │
    │  │        ↓                      │  │
    │  │ (+) 残差接続                   │  │
    │  └───────────────────────────────┘  │
    └─────────────────────────────────────┘
           ↓
    [10] 最後のLayerNorm (Final LayerNorm)
           ↓
    [11] 線形出力層 (Output Head)
           ↓
    [出力] ロジット (vocab_size次元)

    ============================================

    独自要素:
    - QBNNLayer: 量子もつれテンソル J による補正
    - 学習可能な λ（もつれ強度）
    - Attention-Free Design: 純粋なフィードフォワード層のみ
    """
    
    def __init__(
        self,
        config: NeuroQuantumConfig,
        use_openai_embedding: bool = False,
        openai_api_key: Optional[str] = None,
        openai_model: str = "text-embedding-3-large",
        use_google_embedding: bool = False,
        google_api_key: Optional[str] = None,
        google_model: str = "models/text-embedding-004",
        use_sentence_transformers: bool = False,
        sentence_transformers_model: str = "google/embeddinggemma-300m",
        tokenizer = None
    ):
        super().__init__()
        self.config = config
        self.use_openai_embedding = use_openai_embedding
        self.use_google_embedding = use_google_embedding
        self.use_sentence_transformers = use_sentence_transformers
        use_external = use_openai_embedding or use_google_embedding or use_sentence_transformers

        # ========================================
        # [1] トークン埋め込み層 (Token Embedding)
        # [2] 位置埋め込み層 (Position Embedding)
        # ========================================
        if use_external:
            self.embedding = NeuroQuantumEmbedding(
                config=config,
                use_openai_embedding=use_openai_embedding,
                openai_api_key=openai_api_key,
                openai_model=openai_model,
                use_google_embedding=use_google_embedding,
                google_api_key=google_api_key,
                google_model=google_model,
                use_sentence_transformers=use_sentence_transformers,
                sentence_transformers_model=sentence_transformers_model,
                tokenizer=tokenizer
            )
            self.token_embedding = None  # 外部Embedding使用時は不要
            self.position_embedding = self.embedding.position_embedding
        else:
            self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)
            self.position_embedding = nn.Embedding(config.max_seq_len, config.embed_dim)
            self.embedding = None

        # 後方互換性のためのエイリアス
        self.text_embedding = self.token_embedding
        
        # ========================================
        # [3] ドロップアウト (Embedding Dropout)
        # ========================================
        self.embedding_dropout = nn.Dropout(config.dropout)
        self.dropout = self.embedding_dropout  # 後方互換性
        
        # ========================================
        # [4-9] Transformerブロック × N回
        # ========================================
        self.transformer_blocks = nn.ModuleList([
            QBNNTransformerBlock(config) for _ in range(config.num_layers)
        ])
        
        # ========================================
        # [10] 最後のLayerNorm (Final LayerNorm)
        # ========================================
        self.final_norm = nn.LayerNorm(config.embed_dim)
        
        # ========================================
        # [11] 線形出力層 (Output Head)
        # ========================================
        self.output_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)
        
        # パラメータ初期化（GPT標準）
        self.apply(self._init_weights)
        
        # モデル情報
        self.num_params = sum(p.numel() for p in self.parameters())
    
    def _init_weights(self, module):
        """GPT標準の重み初期化"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, token_ids: torch.Tensor, mask: Optional[torch.Tensor] = None,
                verbose: bool = False, *, last_token_only: bool = False,
                _kv_cache=None, _position_offset: int = 0) -> torch.Tensor:
        """
        GPT型デコーダーのみのTransformer フォワード（図4-15のフローに準拠）
        
        Args:
            token_ids: (batch, seq) トークンID（トークン化済みのテキスト）
            mask: Optional attention mask (NoneでもLocalAttentionが因果制約を適用)
            verbose: 各層の入出力を詳細にログ出力するか
            last_token_only: 最後の位置だけを語彙に射影する（生成用）
            _kv_cache, _position_offset: NeuroQuantumDecoder 用のリクエスト内状態
        
        Returns:
            (batch, seq, vocab_size) ロジット。last_token_only のときは seq=1
        """
        import logging
        logger = logging.getLogger(__name__)
        
        batch, seq = token_ids.shape
        if _kv_cache is not None:
            if self.training or torch.is_grad_enabled() or mask is not None:
                raise ValueError("KV cache requires unmasked inference in eval mode")
            if _position_offset and seq != 1:
                raise ValueError("Expected a single token after the prompt")

        # Bounds checking to prevent CUDA gather index out of bounds error
        # Clamp token_ids to valid range [0, vocab_size-1]
        token_ids = token_ids.clamp(0, self.config.vocab_size - 1)

        if verbose:
            logger.info("=" * 70)
            logger.info("🧠 NeuroQuantum フォワードパス開始")
            logger.info("=" * 70)
            logger.info(f"[入力] トークン化されたテキスト")
            logger.info(f"  - 形状: (batch={batch}, seq={seq})")
            logger.info(f"  - トークンID例 (先頭5): {token_ids[0, :min(5, seq)].tolist()}")
            logger.info(f"  - dtype: {token_ids.dtype}, device: {token_ids.device}")

        # ========================================
        # [1] トークン埋め込み層 + [2] 位置埋め込み層
        # ========================================
        use_external = (self.use_openai_embedding or self.use_google_embedding or self.use_sentence_transformers) and self.embedding is not None
        if use_external:
            hidden_states = self.embedding(token_ids, texts=None)
            if verbose:
                logger.info("-" * 50)
                embedding_source = "Sentence-Transformers" if self.use_sentence_transformers else ("Google" if self.use_google_embedding else "OpenAI")
                logger.info(f"[1-2] 外部Embedding（{embedding_source}）")
                logger.info(f"  - 出力: {hidden_states.shape}")
                logger.info(f"  - 統計: mean={hidden_states.mean().item():.4f}, std={hidden_states.std().item():.4f}")
        else:
            # [1] トークン埋め込み層
            token_embeds = self.token_embedding(token_ids)
            
            if verbose:
                logger.info("-" * 50)
                logger.info(f"[1] トークン埋め込み層 (Token Embedding)")
                logger.info(f"  - 入力: (batch={batch}, seq={seq}) トークンID")
                logger.info(f"  - 出力: {token_embeds.shape}")
                logger.info(f"  - 出力例 [0,0,:5]: {token_embeds[0, 0, :5].tolist()}")
                logger.info(f"  - 統計: mean={token_embeds.mean().item():.4f}, std={token_embeds.std().item():.4f}")
            
            # [2] 位置埋め込み層
            positions = torch.arange(_position_offset, _position_offset + seq,
                                     device=token_ids.device).unsqueeze(0).expand(batch, -1)
            # Clamp positions to valid range [0, max_seq_len-1]
            positions = positions.clamp(0, self.config.max_seq_len - 1)
            pos_embeds = self.position_embedding(positions)
            
            if verbose:
                logger.info("-" * 50)
                logger.info(f"[2] 位置埋め込み層 (Position Embedding)")
                logger.info(f"  - 位置インデックス: 0 ~ {seq-1}")
                logger.info(f"  - 出力: {pos_embeds.shape}")
                logger.info(f"  - 出力例 [0,0,:5]: {pos_embeds[0, 0, :5].tolist()}")
                logger.info(f"  - 統計: mean={pos_embeds.mean().item():.4f}, std={pos_embeds.std().item():.4f}")
            
            # 埋め込みの合成
            hidden_states = token_embeds + pos_embeds
            
            if verbose:
                logger.info("-" * 50)
                logger.info(f"[合成] Token + Position Embedding")
                logger.info(f"  - 出力: {hidden_states.shape}")
                logger.info(f"  - 統計: mean={hidden_states.mean().item():.4f}, std={hidden_states.std().item():.4f}")
        
        # ========================================
        # [3] ドロップアウト (Embedding Dropout)
        # ========================================
        hidden_states = self.embedding_dropout(hidden_states)
        
        if verbose:
            logger.info("-" * 50)
            logger.info(f"[3] ドロップアウト (rate={self.config.dropout})")
            logger.info(f"  - 出力: {hidden_states.shape}")
            logger.info(f"  - 統計: mean={hidden_states.mean().item():.4f}, std={hidden_states.std().item():.4f}")
        
        # LocalAttention enforces causality, so do not allocate a seq x seq mask.
        if mask is None and verbose:
            logger.info("[Mask] LocalAttention内部で因果・ウィンドウ制約を適用")
        
        # ========================================
        # [4-9] Transformerブロック × N回
        # ========================================
        if verbose:
            logger.info("=" * 70)
            logger.info(f"🔄 Transformerブロック × {self.config.num_layers}回")
            logger.info("=" * 70)
        
        for block_idx, block in enumerate(self.transformer_blocks):
            h_input = hidden_states.clone() if verbose else None
            if self.config.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states = checkpoint(block, hidden_states, mask, use_reentrant=False)
            else:
                hidden_states = block(hidden_states, mask, kv_cache=_kv_cache)

            if verbose:
                logger.info(f"[Block {block_idx + 1}/{self.config.num_layers}]")
                logger.info(f"  - 入力: mean={h_input.mean().item():.4f}, std={h_input.std().item():.4f}")
                logger.info(f"  - 出力: mean={hidden_states.mean().item():.4f}, std={hidden_states.std().item():.4f}")
        
        # ========================================
        # [10] 最後のLayerNorm (Final LayerNorm)
        # ========================================
        h_before_norm = hidden_states.clone() if verbose else None
        hidden_states = self.final_norm(hidden_states)
        
        if verbose:
            logger.info("=" * 70)
            logger.info(f"[10] 最後のLayerNorm (Final LayerNorm)")
            logger.info(f"  - 入力: mean={h_before_norm.mean().item():.4f}, std={h_before_norm.std().item():.4f}")
            logger.info(f"  - 出力: {hidden_states.shape}")
            logger.info(f"  - 出力統計: mean={hidden_states.mean().item():.4f}, std={hidden_states.std().item():.4f}")
        
        # ========================================
        # [11] 線形出力層 (Output Head)
        # ========================================
        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]
        logits = self.output_head(hidden_states)
        
        if verbose:
            logger.info("-" * 50)
            logger.info(f"[11] 線形出力層 (Output Head)")
            logger.info(f"  - 入力: {hidden_states.shape}")
            logger.info(f"  - 出力: {logits.shape}")
            logger.info(f"  - ロジット統計: mean={logits.mean().item():.4f}, std={logits.std().item():.4f}")
            logger.info(f"  - 最大ロジット位置 [0,-1]: {logits[0, -1].argmax().item()}")
            
            # 上位5つのトークン予測
            top_k_values, top_k_indices = torch.topk(logits[0, -1], 5)
            logger.info(f"  - Top-5予測: {top_k_indices.tolist()} (logits: {[f'{v:.2f}' for v in top_k_values.tolist()]})")
            
            logger.info("=" * 70)
            logger.info("🧠 NeuroQuantum フォワードパス完了")
            logger.info("=" * 70)
        
        return logits
    
    def forward_with_details(self, token_ids: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict:
        """
        各層の出力を詳細に返すフォワードパス
        
        Args:
            token_ids: (batch, seq) トークンID
            mask: Optional attention mask
        
        Returns:
            各層の出力を含む辞書
        """
        batch, seq = token_ids.shape
        details = {
            'input_tokens': token_ids,
            'layers': []
        }
        
        # [1-2] 埋め込み層
        use_external_emb = (self.use_openai_embedding or self.use_google_embedding) and self.embedding is not None
        if use_external_emb:
            hidden_states = self.embedding(token_ids, texts=None)
            emb_type = 'google' if self.use_google_embedding else 'openai'
            details['embedding'] = {
                'type': emb_type,
                'output': hidden_states.detach().clone(),
                'shape': hidden_states.shape,
                'mean': hidden_states.mean().item(),
                'std': hidden_states.std().item()
            }
        else:
            token_embeds = self.token_embedding(token_ids)
            details['token_embedding'] = {
                'output': token_embeds.detach().clone(),
                'shape': token_embeds.shape,
                'mean': token_embeds.mean().item(),
                'std': token_embeds.std().item()
            }
            
            positions = torch.arange(seq, device=token_ids.device).unsqueeze(0).expand(batch, -1)
            pos_embeds = self.position_embedding(positions)
            details['position_embedding'] = {
                'output': pos_embeds.detach().clone(),
                'shape': pos_embeds.shape,
                'mean': pos_embeds.mean().item(),
                'std': pos_embeds.std().item()
            }
            
            hidden_states = token_embeds + pos_embeds
            details['combined_embedding'] = {
                'output': hidden_states.detach().clone(),
                'shape': hidden_states.shape,
                'mean': hidden_states.mean().item(),
                'std': hidden_states.std().item()
            }
        
        # [3] ドロップアウト
        hidden_states = self.embedding_dropout(hidden_states)
        details['embedding_dropout'] = {
            'output': hidden_states.detach().clone(),
            'shape': hidden_states.shape,
            'mean': hidden_states.mean().item(),
            'std': hidden_states.std().item()
        }
        
        # Causal Mask生成
        if mask is None:
            mask = torch.tril(torch.ones(seq, seq, device=token_ids.device)).unsqueeze(0).unsqueeze(0)
        details['mask'] = mask
        
        # [4-9] Transformerブロック × N回
        for block_idx, block in enumerate(self.transformer_blocks):
            h_input = hidden_states.detach().clone()
            hidden_states = block(hidden_states, mask)
            
            block_details = {
                'block_idx': block_idx,
                'input': h_input,
                'output': hidden_states.detach().clone(),
                'input_mean': h_input.mean().item(),
                'output_mean': hidden_states.mean().item(),
                'input_std': h_input.std().item(),
                'output_std': hidden_states.std().item(),
                'qbnn': [block.ffn_qbnn_layer1.get_quantum_info(),
                         block.ffn_qbnn_layer2.get_quantum_info()],
            }

            details['layers'].append(block_details)
        
        # [10] 最後のLayerNorm
        h_before_norm = hidden_states.detach().clone()
        hidden_states = self.final_norm(hidden_states)
        details['final_norm'] = {
            'input': h_before_norm,
            'output': hidden_states.detach().clone(),
            'mean': hidden_states.mean().item(),
            'std': hidden_states.std().item()
        }
        
        # [11] 線形出力層
        logits = self.output_head(hidden_states)
        details['output_head'] = {
            'output': logits.detach().clone(),
            'shape': logits.shape,
            'mean': logits.mean().item(),
            'std': logits.std().item()
        }
        
        details['logits'] = logits
        
        return details
    
    def print_architecture(self):
        """モデルアーキテクチャを図として表示"""
        print()
        print("=" * 70)
        print("🧠 NeuroQuantum アーキテクチャ (図4-15準拠)")
        print("=" * 70)
        print()
        print("  [入力] トークン化されたテキスト")
        print("         ↓")
        if self.use_google_embedding:
            print(f"  [1-2] Google Text Embedding ({self.config.embed_dim}次元)")
        elif self.use_openai_embedding:
            print(f"  [1-2] OpenAI Embedding ({self.config.embed_dim}次元)")
        else:
            print(f"  [1] トークン埋め込み層 (vocab_size={self.config.vocab_size} → embed_dim={self.config.embed_dim})")
            print("         ↓")
            print(f"  [2] 位置埋め込み層 (max_seq_len={self.config.max_seq_len} → embed_dim={self.config.embed_dim})")
        print("         ↓")
        print(f"  [3] ドロップアウト (rate={self.config.dropout})")
        print("         ↓")
        print("  ┌─────────────────────────────────────────────────────┐")
        print(f"  │   Transformerブロック × {self.config.num_layers}回 (QBNN拡張)         │")
        print("  │  ┌───────────────────────────────────────────────┐  │")
        print("  │  │ [4] LayerNorm                                 │  │")
        print("  │  │        ↓                                      │  │")
        print(f"  │  │ [5] QBNN フィードフォワード (hidden={self.config.hidden_dim})     │  │")
        print("  │  │        ↓                                      │  │")
        print("  │  │ [6] ドロップアウト                             │  │")
        print("  │  │        ↓                                      │  │")
        print("  │  │ (+) 残差接続                                   │  │")
        print("  │  └───────────────────────────────────────────────┘  │")
        print("  └─────────────────────────────────────────────────────┘")
        print("         ↓")
        print(f"  [10] 最後のLayerNorm (embed_dim={self.config.embed_dim})")
        print("         ↓")
        print(f"  [11] 線形出力層 (embed_dim={self.config.embed_dim} → vocab_size={self.config.vocab_size})")
        print("         ↓")
        print("  [出力] ロジット")
        print()
        
        # パラメータ情報
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print("-" * 70)
        print("📊 パラメータ情報:")
        print(f"  - 総パラメータ数: {total_params:,}")
        print(f"  - 学習可能パラメータ数: {trainable_params:,}")
        print(f"  - vocab_size: {self.config.vocab_size}")
        print(f"  - embed_dim: {self.config.embed_dim}")
        print(f"  - hidden_dim: {self.config.hidden_dim}")
        print(f"  - num_heads: {self.config.num_heads}")
        print(f"  - num_layers: {self.config.num_layers}")
        print(f"  - max_seq_len: {self.config.max_seq_len}")
        print(f"  - dropout: {self.config.dropout}")
        print(f"  - lambda_entangle: {self.config.lambda_entangle}")
        print("=" * 70)
    
    def get_quantum_info(self) -> List[Dict]:
        """全ブロックの QBNN 情報（λ と直近 forward の APQB 診断）を取得"""
        info = []
        for i, block in enumerate(self.transformer_blocks):
            layers = [block.ffn_qbnn_layer1.get_quantum_info(),
                      block.ffn_qbnn_layer2.get_quantum_info()]
            block_info = {'block': i, 'qbnn_layers': layers}
            for key in ('lambda_eff', 'apqb_n_mean', 'apqb_eta_mean',
                        'apqb_grad_gain', 'apqb_saturation', 'bloch_kappa_mean',
                        'bloch_norm_mean', 'bloch_purity_mean', 'bloch_upper_sheet_frac',
                        'bloch_depth_median'):
                if all(key in layer for layer in layers):
                    block_info[key] = sum(layer[key] for layer in layers) / len(layers)
            info.append(block_info)
        return info

    def set_measurement_rate(self, rate: float) -> None:
        """全 QBNN 層の測定サンプリングの割合を設定する（0 で無効、1 で全ニューロンを測定）。"""
        if not 0.0 <= rate <= 1.0:
            raise ValueError(f"measurement rate must be in [0, 1], got {rate}")
        for module in self.modules():
            if isinstance(module, QBNNLayer):
                module.measurement_rate = float(rate)

    @contextlib.contextmanager
    def measurement(self, rate: float = 1.0):
        """with model.measurement(rate): の間だけ測定サンプリングを有効にし、終了時に元へ戻す。"""
        layers = [m for m in self.modules() if isinstance(m, QBNNLayer)]
        previous = [layer.measurement_rate for layer in layers]
        self.set_measurement_rate(rate)
        try:
            yield self
        finally:
            for layer, value in zip(layers, previous):
                layer.measurement_rate = value

    def set_n_floor(self, enabled: bool) -> None:
        """全 QBNN 層で n にガウス記号を付ける（⌊n⌋ ∈ {0, 1, 2, 3, 4}）かどうかを設定する。"""
        for module in self.modules():
            if isinstance(module, QBNNLayer):
                module.n_floor = bool(enabled)

    @contextlib.contextmanager
    def n_floor(self, enabled: bool = True):
        """with model.n_floor(): の間だけ n をガウス記号で整数化し、終了時に元へ戻す。"""
        layers = [m for m in self.modules() if isinstance(m, QBNNLayer)]
        previous = [layer.n_floor for layer in layers]
        self.set_n_floor(enabled)
        try:
            yield self
        finally:
            for layer, value in zip(layers, previous):
                layer.n_floor = value

    def apqb_coherence(self) -> Optional[torch.Tensor]:
        """最終ブロックの QBNN 出力層が直近の forward で記録したトークンごとの平均 η (batch, seq)。"""
        if len(self.transformer_blocks) == 0:
            return None
        return self.transformer_blocks[-1].ffn_qbnn_layer2.last_eta_token


def next_token_probabilities(
    logits: torch.Tensor, generated: List[int], tokenizer, *,
    temperature: float, top_k: int, top_p: float, repetition_penalty: float,
    no_repeat_ngram_size: int, presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0, repeat_span_blocking: bool = False,
    block_eos: bool = False, recency_weighted: bool = False, avoid=(),
) -> Optional[torch.Tensor]:
    """Filter one logit row. Only the continuation counts as repetition."""
    scores = logits.float() / max(temperature, 1e-5)
    vocab = scores.size(0)
    scores.masked_fill_(~torch.isfinite(scores), -torch.inf)
    special = {tokenizer.pad_id, tokenizer.unk_id, tokenizer.bof_id, tokenizer.bos_id}
    if block_eos:
        special.update((tokenizer.eos_id, tokenizer.eof_id))
    scores[[i for i in special if 0 <= i < vocab]] = -torch.inf

    if generated and (repetition_penalty != 1 or presence_penalty or frequency_penalty):
        # Apply every update together, avoiding a CPU/GPU synchronization per ID.
        recent = generated[-100:]
        counts = Counter(recent)
        last = {token: pos for pos, token in enumerate(recent)}
        ids = [i for i in counts if 0 <= i < vocab]
        if ids:
            factors = []
            for i in ids:
                weight = 0.15
                if recency_weighted:
                    weight *= 1 + last[i] / max(len(recent) - 1, 1)
                factors.append(max(1.0, repetition_penalty) ** (1 + weight * counts[i]))
            scale = scores.new_tensor(factors)
            shifts = scores.new_tensor([presence_penalty + frequency_penalty * counts[i] for i in ids])
            values = scores[ids]
            scores[ids] = torch.where(values > 0, values / scale, values * scale) - shifts

    banned = set(avoid)
    n = no_repeat_ngram_size
    if n == 1:
        banned.update(generated)
    elif 1 < n <= len(generated):
        prefix = generated[1 - n:]
        banned.update(generated[i + n - 1] for i in range(len(generated) - n + 1)
                      if generated[i:i + n - 1] == prefix)
    if repeat_span_blocking:
        for span in range(1, min(8, len(generated) // 2) + 1):
            suffix = generated[-span:]
            banned.update(generated[i + span] for i in range(len(generated) - 2 * span)
                          if generated[i:i + span] == suffix)

    if banned:
        # Relax only the soft constraints on exhaustion. Never re-run the
        # model, unmask special IDs, or turn invalid logits into random text.
        filtered = scores.clone()
        filtered[[i for i in banned if 0 <= i < vocab]] = -torch.inf
        scores = torch.where(torch.isfinite(filtered).any(), filtered, scores)

    if 0 < top_k < vocab:
        ranked, indices = scores.topk(top_k)
    elif top_p < 1:
        ranked, indices = scores.sort(descending=True)
    else:
        ranked, indices = scores, None
    if top_p < 1:
        cumulative = ranked.softmax(dim=-1).cumsum(dim=-1)
        ranked[1:].masked_fill_(cumulative[:-1] > top_p, -torch.inf)
    probs = ranked.softmax(dim=-1)
    if not torch.isfinite(probs).all():
        return None
    if indices is not None:
        probs = torch.zeros_like(scores).scatter_(0, indices, probs)
    return probs


class NeuroQuantumDecoder:
    """One generation request. Feed the prompt once, then one new token per step."""

    def __init__(self, model: NeuroQuantum, *, use_cache: bool = True,
                 max_seq_len: Optional[int] = None):
        self.model = model
        self.limit = model.config.max_seq_len
        if max_seq_len is not None:
            self.limit = min(self.limit, max_seq_len)
        if self.limit < 1:
            raise ValueError("max_seq_len must be positive")
        self._tokens = None
        # Sentence embeddings and stochastic measurements can change earlier
        # positions when the prefix grows. Recompute those prefixes.
        cacheable = use_cache and model.embedding is None and not any(
            isinstance(m, QBNNLayer) and m.measurement_rate for m in model.modules()
        )
        self._kv_cache = {} if cacheable else None

    @torch.no_grad()
    def step(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits of shape (batch, vocab) without sampling."""
        if self.model.training:
            raise ValueError("Call model.eval() before decoding")
        if token_ids.ndim != 2 or token_ids.size(1) == 0:
            raise ValueError("Expected nonempty (batch, seq) token IDs")
        if self._tokens is None:
            offset = 0
            self._tokens = token_ids[:, -self.limit:]
            if token_ids.size(1) >= self.limit:
                self._kv_cache = None
        else:
            if token_ids.shape != (self._tokens.size(0), 1):
                raise ValueError("Pass one new token per batch row after the prompt")
            offset = self._tokens.size(1)
            self._tokens = torch.cat((self._tokens, token_ids), dim=1)[:, -self.limit:]
            # Learned absolute positions restart at zero on every window shift.
            if offset == self.limit:
                self._kv_cache = None
        if self._kv_cache is None:
            return self.model(self._tokens, last_token_only=True)[:, -1, :]
        return self.model(token_ids, last_token_only=True, _kv_cache=self._kv_cache,
                          _position_offset=offset)[:, -1, :]


# ========================================
# Part 7: トークナイザー（SentencePiece日本語サブワード使用）
# ========================================

class NeuroQuantumTokenizer:
    """
    SentencePiece 日本語サブワードトークナイザー

    - SentencePieceによる高精度なサブワードトークン化（Unigram）
    - 語彙サイズを指定して学習可能（8000-32000推奨）
    - モデルの保存・読み込みが可能（.model形式）
    - フォールバック: 文字単位トークナイザー（SentencePiece未インストール時）
    """

    def __init__(self, vocab_size: int = 32000, model_file: str = None):
        """
        Args:
            vocab_size: 語彙サイズ（デフォルト: 16000）
            model_file: 既存のSentencePieceモデルファイルパス（.model）（Noneの場合は新規学習）
        """
        self.vocab_size = vocab_size
        self.actual_vocab_size = None
        self.model_file = model_file
        self.sp = None  # SentencePieceProcessor

        # 特殊トークン
        self.pad_token = '<pad>'
        self.unk_token = '<unk>'
        self.bos_token = '<s>'
        self.eos_token = '</s>'
        self.bof_token = '<bof>'
        self.eof_token = '<eof>'

        # 特殊トークンID（SentencePieceのデフォルト: unk=0, bos=1, eos=2, pad=-1）
        # NeuroQ統一: pad=0, unk=1, bos=2, eos=3, bof=4, eof=5
        # BOS/EOS: シーケンス（チャンク）の開始/終了
        # BOF/EOF: ドキュメント（ファイル）の実際の開始/終了
        self.pad_id = 0
        self.unk_id = 1
        self.bos_id = 2
        self.eos_id = 3
        self.bof_id = 4
        self.eof_id = 5
        # 実際のSentencePiece語彙に <USER>/<ASSISTANT>/<SYSTEM>/<bof>/<eof> が
        # user_defined_symbols として含まれる場合、_load_model() 内で正しいIDに上書きされる
        self.user_id = None
        self.assistant_id = None
        self.system_id = None

        # フォールバック用の語彙マッピング
        self.token_to_idx: Dict[str, int] = {}
        self.idx_to_token: Dict[int, str] = {}

        # 既存モデルの読み込み
        if model_file and os.path.exists(model_file):
            try:
                self._load_model(model_file)
                print(f"   ✅ SentencePieceトークナイザー読み込み: {model_file} (語彙サイズ: {self.actual_vocab_size})")
            except Exception as e:
                warnings.warn(f"SentencePieceモデルの読み込みに失敗: {e}。フォールバックを使用します。")
                self._init_fallback_vocab()
        else:
            self._init_fallback_vocab()

    def _load_model(self, path: str):
        """SentencePieceモデルを読み込み"""
        if not SENTENCEPIECE_AVAILABLE:
            raise ImportError("sentencepieceがインストールされていません")

        self.sp = spm.SentencePieceProcessor()
        self.sp.Load(path)
        self.actual_vocab_size = self.sp.GetPieceSize()
        self.vocab_size = self.actual_vocab_size
        self.model_file = path

        # user_defined_symbols の実際の並び順（<USER>,<ASSISTANT>,<SYSTEM>,<bof>,<eof>）により
        # <bof>/<eof> は id=4,5 ではなく id=7,8 に割り当てられている。
        # ハードコードした既定値ではなく、実際の語彙から正しいIDを引き直す。
        for piece, attr in (
            ("<bof>", "bof_id"),
            ("<eof>", "eof_id"),
            ("<USER>", "user_id"),
            ("<ASSISTANT>", "assistant_id"),
            ("<SYSTEM>", "system_id"),
        ):
            piece_id = self.sp.PieceToId(piece)
            # PieceToId は未知ピースだと unk_id にフォールバックするため、
            # 往復変換が一致する（実在するピースである）場合のみ上書きする
            if self.sp.IdToPiece(piece_id) == piece:
                setattr(self, attr, piece_id)

    def _init_fallback_vocab(self):
        """フォールバック用の語彙を特殊トークンで初期化"""
        special_tokens = [self.pad_token, self.unk_token, self.bos_token, self.eos_token, self.bof_token, self.eof_token]
        self.token_to_idx = {token: i for i, token in enumerate(special_tokens)}
        self.idx_to_token = {i: token for token, i in self.token_to_idx.items()}
        self.actual_vocab_size = len(self.token_to_idx)

    def __len__(self) -> int:
        """語彙サイズを返す"""
        return self.actual_vocab_size if self.actual_vocab_size is not None else self.vocab_size

    def build_vocab(self, texts: List[str], min_freq: int = 2,
                    character_coverage: float = 0.9995, model_prefix: str = "neuroq_tokenizer"):
        """
        SentencePieceモデルを学習して語彙を構築

        Args:
            texts: 学習テキストのリスト
            min_freq: 未使用（互換性のため保持）
            character_coverage: 文字カバレッジ（日本語は0.9995推奨）
            model_prefix: 保存時のファイルプレフィックス
        """
        if not SENTENCEPIECE_AVAILABLE:
            warnings.warn("sentencepieceが利用できません。フォールバックトークナイザーを使用します。")
            self._build_vocab_fallback(texts, min_freq)
            return self

        print(f"   🔤 SentencePiece で語彙構築中... (目標語彙サイズ: {self.vocab_size})")

        import tempfile

        # 学習テキストを一時ファイルに書き出し
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False, encoding='utf-8') as f:
            for text in texts:
                text = text.strip()
                if text:
                    f.write(text + '\n')
            tmp_corpus_path = f.name

        try:
            # SentencePieceモデルを学習
            spm.SentencePieceTrainer.Train(
                input=tmp_corpus_path,
                model_prefix=model_prefix,
                vocab_size=self.vocab_size,
                model_type='unigram',
                character_coverage=character_coverage,
                pad_id=self.pad_id,
                unk_id=self.unk_id,
                bos_id=self.bos_id,
                eos_id=self.eos_id,
                pad_piece=self.pad_token,
                unk_piece=self.unk_token,
                bos_piece=self.bos_token,
                eos_piece=self.eos_token,
                user_defined_symbols=['<USER>', '<ASSISTANT>', '<SYSTEM>', '<bof>', '<eof>'],
                train_extremely_large_corpus=False,
            )

            # 学習したモデルを読み込み
            model_path = model_prefix + '.model'
            self._load_model(model_path)

            print(f"   ✅ SentencePiece語彙構築完了 (語彙サイズ: {self.actual_vocab_size})")

        finally:
            # 一時ファイルを削除
            os.unlink(tmp_corpus_path)

        return self

    def _build_vocab_fallback(self, texts: List[str], min_freq: int = 2):
        """フォールバック：文字単位の語彙構築"""
        print(f"   🔤 フォールバック語彙構築中...")
        char_freq = Counter()
        for text in texts:
            char_freq.update(text)

        self._init_fallback_vocab()

        for char, freq in char_freq.most_common():
            if len(self.token_to_idx) >= self.vocab_size:
                break
            if freq >= min_freq and char not in self.token_to_idx:
                idx = len(self.token_to_idx)
                self.token_to_idx[char] = idx
                self.idx_to_token[idx] = char

        self.actual_vocab_size = len(self.token_to_idx)
        self.vocab_size = self.actual_vocab_size
        print(f"   ✅ 語彙サイズ: {self.actual_vocab_size}")

    def encode(self, text: str, add_special: bool = True, add_boundary: bool = False, verbose: bool = False) -> List[int]:
        """
        テキストをトークンIDのリストに変換

        Args:
            text: 入力テキスト
            add_special: 特殊トークン（BOS/EOS）を追加するか
            add_boundary: ドキュメント境界トークン（BOF/EOF）を追加するか
            verbose: 詳細ログを出力するか

        Returns:
            トークンIDのリスト
        """
        import logging
        logger = logging.getLogger(__name__)

        if self.sp is not None:
            # SentencePieceでエンコード
            if add_special:
                tokens = [self.bos_id] + self.sp.EncodeAsIds(text) + [self.eos_id]
            else:
                tokens = self.sp.EncodeAsIds(text)
        else:
            # フォールバック：文字単位
            chars = list(text)
            tokens = []
            if add_special:
                tokens.append(self.bos_id)
            for ch in chars:
                tokens.append(self.token_to_idx.get(ch, self.unk_id))
            if add_special:
                tokens.append(self.eos_id)

        # ドキュメント境界トークンを追加（BOF/EOF）
        if add_boundary:
            tokens = [self.bof_id] + tokens + [self.eof_id]

        if verbose:
            logger.debug(f"[Encode] 入力テキスト: '{text[:50]}...'" if len(text) > 50 else f"[Encode] 入力テキスト: '{text}'")
            logger.debug(f"[Encode] トークン数: {len(tokens)}")
            logger.debug(f"[Encode] トークンID: {tokens[:20]}{'...' if len(tokens) > 20 else ''}")

        return tokens

    def decode(self, token_ids: List[int], skip_special: bool = True, verbose: bool = False) -> str:
        """
        トークンIDのリストをテキストに復元

        Args:
            token_ids: トークンIDのリスト
            skip_special: 特殊トークンをスキップするか
            verbose: 詳細ログを出力するか

        Returns:
            デコードされたテキスト
        """
        import logging
        logger = logging.getLogger(__name__)

        if self.sp is not None:
            # 特殊トークンをフィルタリング
            sp_vocab_size = self.sp.GetPieceSize()
            if skip_special:
                special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.bof_id, self.eof_id}
                filtered_ids = [t for t in token_ids if t not in special_ids and 0 <= t < sp_vocab_size]
            else:
                filtered_ids = [t for t in token_ids if 0 <= t < sp_vocab_size]
            result = self.sp.DecodeIds(filtered_ids)
        else:
            # フォールバック：文字単位
            tokens = []
            special_ids = {self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.bof_id, self.eof_id}
            for t in token_ids:
                if skip_special and t in special_ids:
                    continue
                token = self.idx_to_token.get(t, self.unk_token)
                if token not in [self.pad_token, self.unk_token, self.bos_token, self.eos_token, self.bof_token, self.eof_token]:
                    tokens.append(token)
            result = ''.join(tokens)

        if verbose:
            logger.debug(f"[Decode] 入力トークン数: {len(token_ids)}")
            logger.debug(f"[Decode] 出力テキスト: '{result[:100]}...'" if len(result) > 100 else f"[Decode] 出力テキスト: '{result}'")

        return result

    def get_tokenization_info(self, text: str) -> Dict:
        """
        トークン化の詳細情報を取得

        Args:
            text: 入力テキスト

        Returns:
            トークン化の詳細情報を含む辞書
        """
        tokens = self.encode(text, add_special=False)

        info = {
            'input_text': text,
            'input_length': len(text),
            'token_count': len(tokens),
            'token_ids': tokens,
            'compression_ratio': len(text) / len(tokens) if tokens else 0,
        }

        if self.sp is not None:
            info['tokens'] = self.sp.EncodeAsPieces(text)
        else:
            info['tokens'] = [self.idx_to_token.get(t, self.unk_token) for t in tokens]
        info['unk_count'] = sum(1 for t in tokens if t == self.unk_id)
        info['unk_rate'] = info['unk_count'] / len(tokens) if tokens else 0

        return info

    def print_tokenization(self, text: str):
        """
        トークン化の詳細をプリント

        Args:
            text: 入力テキスト
        """
        info = self.get_tokenization_info(text)
        print("=" * 60)
        print("🔤 トークン化詳細")
        print("=" * 60)
        print(f"入力テキスト: '{info['input_text']}'")
        print(f"入力文字数: {info['input_length']}")
        print(f"トークン数: {info['token_count']}")
        print(f"圧縮率: {info['compression_ratio']:.2f}")
        print(f"UNKトークン数: {info['unk_count']} ({info['unk_rate']*100:.1f}%)")
        print("-" * 60)
        print("トークン分割:")
        for i, (tid, token) in enumerate(zip(info['token_ids'], info['tokens'])):
            print(f"  [{i:3d}] ID={tid:5d} -> '{token}'")
        print("=" * 60)

    def save(self, path: str):
        """
        モデルを保存

        SentencePieceモデルの場合は.modelファイルをコピー。
        フォールバックの場合はJSON形式で保存。
        """
        if self.sp is not None and self.model_file:
            # SentencePieceモデルファイルをコピー
            import shutil
            target = path if path.endswith('.model') else path + '.model'
            if os.path.abspath(self.model_file) != os.path.abspath(target):
                shutil.copy2(self.model_file, target)
        else:
            # フォールバック：JSON保存
            json_path = path if path.endswith('.json') else path + '.json'
            data = {
                'tokenizer_type': 'sentencepiece_fallback',
                'token_to_idx': self.token_to_idx,
                'vocab_size': self.vocab_size,
                'actual_vocab_size': self.actual_vocab_size,
            }
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    def load(self, path: str):
        """読み込み"""
        # .model ファイルを試す
        model_path = path if path.endswith('.model') else path + '.model'
        if os.path.exists(model_path) and SENTENCEPIECE_AVAILABLE:
            self._load_model(model_path)
            return self

        # .model なしのパスも試す（拡張子なしで .model がある場合）
        if not path.endswith('.model') and os.path.exists(path):
            try:
                self._load_model(path)
                return self
            except Exception:
                pass

        # JSON フォールバック
        json_path = path + '.json' if not path.endswith('.json') else path
        if os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            self.token_to_idx = data['token_to_idx']
            self.idx_to_token = {int(i): token for token, i in self.token_to_idx.items()}
            self.vocab_size = data.get('vocab_size', len(self.token_to_idx))
            self.actual_vocab_size = data.get('actual_vocab_size', len(self.token_to_idx))
            self.model_file = json_path
            return self

        raise FileNotFoundError(f"トークナイザーモデルが見つかりません: {path}")


# ========================================
# Part 8: ニューロQ AI（生成AI本体）
# ========================================

class NeuroQuantumAI:
    """
    ニューロQ AI

    QBNN-LLM による生成AI

    ニューロン数（hidden_dim）を指定可能

    OpenAI Embedding使用例:
        ai = NeuroQuantumAI(
            embed_dim=3072,
            use_openai_embedding=True,
            openai_api_key="sk-...",
            openai_model="text-embedding-3-large"
        )

    Google Text Embedding使用例:
        ai = NeuroQuantumAI(
            embed_dim=768,  # text-embedding-004の次元
            use_google_embedding=True,
            google_api_key="AIza...",  # または環境変数GOOGLE_API_KEY
            google_model="models/text-embedding-004"
        )

        # 従来の埋め込みを使用する場合（デフォルト）
        ai = NeuroQuantumAI(embed_dim=48)
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        hidden_dim: int = 2048,       # ニューロン数（FFN層の次元）
        num_heads: int = 8,
        num_layers: int = 6,
        max_seq_len: int = 10000,
        dropout: float = 0.1,
        lambda_entangle: float = 0.5,
        use_openai_embedding: bool = False,  # OpenAI Embeddingを使用するか
        openai_api_key: Optional[str] = None,  # OpenAI APIキー
        openai_model: str = "text-embedding-3-large",  # OpenAI Embeddingモデル
        use_google_embedding: bool = False,  # Google Text Embeddingを使用するか
        google_api_key: Optional[str] = None,  # Google APIキー
        google_model: str = "models/text-embedding-004",  # Google Embeddingモデル
        qbnn_bloch_mode: str = 'standard',  # 'complete' で QBNN を完全ブロッホ球ニューロンにする
    ):
        # デバイス選択: MPS (Apple Silicon) > CUDA > CPU
        if torch.backends.mps.is_available():
            self.device = torch.device("mps")
            print("🍎 Apple Silicon GPU (MPS) を使用")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
            print("🎮 NVIDIA GPU (CUDA) を使用")
        else:
            self.device = torch.device("cpu")
            print("💻 CPU を使用")

        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.lambda_entangle = lambda_entangle
        self.qbnn_bloch_mode = qbnn_bloch_mode
        self.use_openai_embedding = use_openai_embedding
        self.openai_api_key = openai_api_key or os.getenv("OPENAI_API_KEY")
        self.openai_model = openai_model
        self.use_google_embedding = use_google_embedding
        self.google_api_key = google_api_key or os.getenv("GOOGLE_API_KEY")
        self.google_model = google_model

        self.tokenizer: Optional[NeuroQuantumTokenizer] = None
        self.model: Optional[NeuroQuantum] = None
        self.config: Optional[NeuroQuantumConfig] = None

        # 量子回路シミュレーター
        self.quantum_computer: Optional[QuantumComputer] = None
        self.use_quantum_simulation = QUANTUM_COMPUTER_AVAILABLE
        if self.use_quantum_simulation:
            self.quantum_computer = QuantumComputer("NeuroQuantum-QC")
            print("⚛️  量子回路シミュレーターを初期化しました")

        # 検索インデックス (neuroquantum_search) - add_documents() 時に遅延生成
        self._search_index = None

    # ========================================
    # 検索機能 (Search / RAG)
    # ========================================

    @property
    def search_index(self):
        """文書検索インデックス (``NeuroQuantumSearchIndex``)。

        モデルが学習済みならモデル埋め込みも使うハイブリッド検索、未学習なら
        BM25 のみの検索になります。初回アクセス時に生成されます。
        """
        if getattr(self, "_search_index", None) is None:
            from neuroquantum_search import NeuroQuantumSearchIndex

            if self.model is not None and self.tokenizer is not None:
                self._search_index = NeuroQuantumSearchIndex(
                    self.model, self.tokenizer, device=self.device
                )
            else:
                self._search_index = NeuroQuantumSearchIndex()
        return self._search_index

    def add_documents(
        self,
        texts: List[str],
        doc_ids: Optional[List[str]] = None,
        metadatas: Optional[List[Dict]] = None,
    ) -> List[str]:
        """検索対象の文書を登録して doc_id の一覧を返す"""
        return self.search_index.add_documents(texts, doc_ids, metadatas)

    def clear_documents(self) -> None:
        """検索インデックスを空にする"""
        if getattr(self, "_search_index", None) is not None:
            self._search_index.clear()

    def search(self, query: str, top_k: int = 5, mode: Optional[str] = None, **kwargs) -> List:
        """登録済み文書からクエリに近いものを検索する。

        Returns:
            ``neuroquantum_search.SearchResult`` のリスト (スコア降順)
        """
        return self.search_index.search(query, top_k=top_k, mode=mode, **kwargs)

    def generate_with_search(
        self,
        query: str,
        top_k: int = 3,
        mode: Optional[str] = None,
        template: Optional[str] = None,
        return_results: bool = False,
        **generate_kwargs,
    ):
        """検索拡張生成 (RAG): 検索結果をプロンプトに埋め込んでから生成する。

        Args:
            query: ユーザーの質問
            top_k: プロンプトに含める検索結果の件数
            mode: 検索モード (hybrid / bm25 / dense)
            template: ``{context}`` と ``{query}`` を含むプロンプトテンプレート
            return_results: True なら ``(生成テキスト, 検索結果)`` を返す
            **generate_kwargs: ``generate()`` に渡す。既定では参考文と質問を除いた回答のみを返す
        """
        from neuroquantum_search import DEFAULT_RAG_TEMPLATE, build_rag_prompt

        results = self.search(query, top_k=top_k, mode=mode) if len(self.search_index) else []
        prompt = build_rag_prompt(query, results, template=template or DEFAULT_RAG_TEMPLATE)
        generate_kwargs.setdefault("return_full_text", False)
        text = self.generate(prompt=prompt, **generate_kwargs)
        if return_results:
            return text, results
        return text

    def train(self, texts: List[str], epochs: int = 50, batch_size: int = 16,
              lr: float = 0.001, seq_len: int = 128, vocab_size: int = 32000):
        """学習"""
        print("\n" + "=" * 70)
        print("📚 ニューロQ 学習開始")
        print("=" * 70)
        
        # トークナイザー構築（fugashi日本語形態素解析使用）
        print("\n🔤 トークナイザー構築...")

        # 既存の語彙ファイルを探す
        tokenizer_model_paths = [
            "neuroq_tokenizer.json",  # カレントディレクトリ（推奨）
            "neuroq_tokenizer_8k.json",  # カレントディレクトリ（旧名称）
            "../neuroq_tokenizer.json",  # 親ディレクトリ
            "../neuroq_tokenizer_8k.json",  # 親ディレクトリ（旧名称）
            os.path.join(os.path.dirname(__file__), "neuroq_tokenizer.json"),  # スクリプトと同じディレクトリ
            os.path.join(os.path.dirname(__file__), "neuroq_tokenizer_8k.json"),  # スクリプトと同じディレクトリ（旧名称）
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "neuroq_tokenizer.json"),  # 親の親ディレクトリ
            os.path.join(os.path.dirname(os.path.dirname(__file__)), "neuroq_tokenizer_8k.json"),  # 親の親ディレクトリ（旧名称）
        ]

        existing_model = None
        for path in tokenizer_model_paths:
            if os.path.exists(path):
                existing_model = path
                break

        if existing_model:
            # 既存の語彙ファイルを使用
            print(f"   既存の日本語トークナイザーを使用: {existing_model}")
            self.tokenizer = NeuroQuantumTokenizer(vocab_size=vocab_size, model_file=existing_model)
        else:
            # 新規に語彙を構築
            print("   新規に語彙を構築します...")
            self.tokenizer = NeuroQuantumTokenizer(vocab_size=vocab_size)
            self.tokenizer.build_vocab(texts, model_prefix="neuroq_tokenizer", min_freq=2)

        print(f"   語彙サイズ: {self.tokenizer.actual_vocab_size}")
        
        # モデル構築
        print("\n🧠 ニューロQモデル構築...")
        
        # 外部Embedding使用時は埋め込み次元を調整
        if self.use_google_embedding:
            # Google Text Embeddingの次元（768）
            actual_embed_dim = 768
            if self.embed_dim != actual_embed_dim:
                print(f"   Google Embedding次元({actual_embed_dim})に合わせて調整")
                self.embed_dim = actual_embed_dim
        elif self.use_openai_embedding:
            # OpenAI Embeddingの次元を使用
            if "ada-002" in self.openai_model:
                actual_embed_dim = 1536
            elif "embedding-3-large" in self.openai_model:
                actual_embed_dim = 3072
            elif "embedding-3-small" in self.openai_model:
                actual_embed_dim = 1536
            else:
                actual_embed_dim = 3072  # デフォルト
            if self.embed_dim != actual_embed_dim:
                print(f"   OpenAI Embedding次元({actual_embed_dim})に合わせて調整")
                self.embed_dim = actual_embed_dim

        self.config = NeuroQuantumConfig(
            vocab_size=self.tokenizer.actual_vocab_size,
            embed_dim=self.embed_dim,
            hidden_dim=self.hidden_dim,
            num_heads=self.num_heads,
            num_layers=self.num_layers,
            max_seq_len=self.max_seq_len,
            dropout=self.dropout,
            lambda_entangle=self.lambda_entangle,
            qbnn_bloch_mode=self.qbnn_bloch_mode,
        )

        self.model = NeuroQuantum(
            config=self.config,
            use_openai_embedding=self.use_openai_embedding,
            openai_api_key=self.openai_api_key,
            openai_model=self.openai_model,
            use_google_embedding=self.use_google_embedding,
            google_api_key=self.google_api_key,
            google_model=self.google_model,
            tokenizer=self.tokenizer
        ).to(self.device)

        print(f"\n📊 モデル構成:")
        if self.use_google_embedding:
            print(f"   埋め込み: Google Text Embedding ({self.google_model})")
        elif self.use_openai_embedding:
            print(f"   埋め込み: OpenAI Embedding ({self.openai_model})")
        else:
            print(f"   埋め込み: 従来のEmbedding層")
        print(f"   埋め込み次元: {self.embed_dim}")
        print(f"   隠れ層次元: {self.hidden_dim}")
        print(f"   アテンションヘッド: {self.num_heads}")
        print(f"   Transformerブロック: {self.num_layers}")
        print(f"   もつれ強度 λ: {self.lambda_entangle}")
        print(f"   総パラメータ数: {self.model.num_params:,}")
        
        # データ準備
        print("\n📊 データ準備...")
        # Each text is tokenized separately with BOS/EOS boundaries preserved.
        # This ensures the model learns proper sentence start/end patterns.
        sequences = []
        total_tokens = 0
        max_content = seq_len - 2  # Reserve 2 slots for BOS and EOS
        if max_content <= 0:
            max_content = seq_len  # Fallback for very short seq_len

        for text in texts:
            content_ids = self.tokenizer.encode(text, add_special=False)
            total_tokens += len(content_ids)
            if len(content_ids) <= max_content:
                if len(content_ids) >= 2:
                    # 単一チャンク: BOF + BOS + content + EOS + EOF
                    # ただしmax_content制約があるためBOF/EOFはBOS/EOSの外側に付与
                    seq = [self.tokenizer.bof_id, self.tokenizer.bos_id] + content_ids + [self.tokenizer.eos_id, self.tokenizer.eof_id]
                    # Pad to seq_len + 1 for (input, target) pairs
                    pad_len = (seq_len + 1) - len(seq)
                    if pad_len > 0:
                        seq = seq + [self.tokenizer.pad_id] * pad_len
                    x = torch.tensor(seq[:seq_len], dtype=torch.long)
                    y = torch.tensor(seq[1:seq_len + 1], dtype=torch.long)
                    # Mask padding in targets
                    y[y == self.tokenizer.pad_id] = -100
                    sequences.append((x, y))
            else:
                stride = max(max_content // 2, 1)
                chunks = list(range(0, len(content_ids) - max_content + 1, stride))
                for idx, start in enumerate(chunks):
                    chunk = content_ids[start:start + max_content]
                    # 先頭チャンクにBOF、末尾チャンクにEOFを付与
                    prefix = [self.tokenizer.bof_id, self.tokenizer.bos_id] if idx == 0 else [self.tokenizer.bos_id]
                    suffix = [self.tokenizer.eos_id, self.tokenizer.eof_id] if idx == len(chunks) - 1 else [self.tokenizer.eos_id]
                    seq = prefix + chunk + suffix
                    x = torch.tensor(seq[:seq_len], dtype=torch.long)
                    y = torch.tensor(seq[1:seq_len + 1], dtype=torch.long)
                    sequences.append((x, y))

        print(f"   総トークン数: {total_tokens:,}")
        print(f"   シーケンス数: {len(sequences):,}")
        
        # 学習
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        print("\n🚀 学習ループ...")
        self.model.train()
        
        for epoch in range(epochs):
            total_loss = 0
            np.random.shuffle(sequences)
            
            for i in range(0, len(sequences), batch_size):
                batch = sequences[i:i+batch_size]
                if len(batch) == 0:
                    continue
                
                x_batch = torch.stack([s[0] for s in batch]).to(self.device)
                y_batch = torch.stack([s[1] for s in batch]).to(self.device)
                
                optimizer.zero_grad()
                logits = self.model(x_batch)
                
                # vocab_sizeを取得
                vocab_size = self.tokenizer.actual_vocab_size if self.tokenizer.actual_vocab_size else self.tokenizer.vocab_size
                loss = criterion(
                    logits.view(-1, vocab_size),
                    y_batch.view(-1)
                )
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
            
            scheduler.step()
            num_batches = max(1, len(sequences) // batch_size)
            avg_loss = total_loss / num_batches

            logger.info(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.6f} - lr: {scheduler.get_last_lr()[0]:.6f} - batches: {num_batches}")

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"   Epoch {epoch+1:3d}/{epochs}: Loss = {avg_loss:.4f}")

        logger.info(f"Training complete - final_loss: {avg_loss:.6f} - epochs: {epochs} - sequences: {len(sequences)}")
        print("\n✅ 学習完了！")
        
        # 量子情報
        print("\n⚛️ QBNN / APQB 情報:")
        self._print_quantum_info()

        # 検索インデックスは学習済みモデルの埋め込みで作り直す
        self._refresh_search_index()

    def _print_quantum_info(self) -> None:
        """ブロックごとの λ と、直近 forward の APQB 診断（平方根振幅座標論文 式(11)-(12)）を表示する。"""
        for info in self.model.get_quantum_info():
            print(f"   Block {info['block']}: λ_eff = {info['lambda_eff']:.4f}, "
                  f"n̄ = {info['apqb_n_mean']:.3f}, η̄ = {info['apqb_eta_mean']:.3f}, "
                  f"勾配ゲイン η² = {info['apqb_grad_gain']:.3f}, "
                  f"飽和率 = {info['apqb_saturation']:.1%}")
            if 'bloch_norm_mean' in info:
                print(f"      3次元ニューロン: κ̄ = {info['bloch_kappa_mean']:.3f}, "
                      f"‖b‖ = {info['bloch_norm_mean']:.3f}, 純度 = {info['bloch_purity_mean']:.3f}")
                if info['qbnn_layers'][0].get('bloch_mode') == 'complete':
                    print(f"      完全ブロッホ球: 上の葉 = {info['bloch_upper_sheet_frac']:.1%}, "
                          f"双曲深さ ρ の中央値 = {info['bloch_depth_median']:.3f}")

    def _refresh_search_index(self) -> None:
        """モデルが差し替わったとき、登録済み文書を保ったままインデックスを再構築する"""
        if getattr(self, "_search_index", None) is None or len(self._search_index) == 0:
            self._search_index = None
            return
        docs = list(self._search_index.documents)
        self._search_index = None
        self.search_index.add_documents(
            [d.text for d in docs], [d.doc_id for d in docs], [d.metadata for d in docs]
        )

    def train_on_texts(self, texts: List[str], epochs: int = 50, batch_size: int = 16,
                       lr: float = 0.001, seq_len: int = 64):
        """
        train()へのエイリアス（後方互換性のため）
        
        Args:
            texts: 学習用テキストのリスト
            epochs: エポック数
            batch_size: バッチサイズ
            lr: 学習率
            seq_len: シーケンス長
        """
        return self.train(texts, epochs=epochs, batch_size=batch_size, lr=lr, seq_len=seq_len)

    def _get_conjunction_token_ids(self) -> set:
        """
        接続詞トークンIDのセットを返す。
        生成テキストが接続詞で始まることを防ぐために使用。
        """
        if hasattr(self, '_conjunction_ids_cache'):
            return self._conjunction_ids_cache

        conjunctions = [
            # 逆接
            "しかし", "だが", "けれども", "けれど", "けど", "ところが",
            "でも", "だけど", "ただし", "もっとも", "にもかかわらず",
            # 順接・因果
            "だから", "したがって", "そのため", "よって", "ゆえに",
            "それで", "そこで", "すると",
            # 添加・並列
            "そして", "また", "さらに", "しかも", "そのうえ",
            "それに", "および", "ならびに", "かつ",
            # 転換
            "ところで", "さて", "では", "それでは", "ちなみに",
            "なお", "一方",
            # 説明・補足
            "つまり", "すなわち", "要するに", "いわば",
            # 選択
            "あるいは", "または", "もしくは", "ないし",
            # その他
            "それから", "次に", "なぜなら", "というのは",
            "むしろ", "とはいえ", "それにしても",
        ]

        conjunction_ids = set()
        if self.tokenizer.sp is not None:
            for conj in conjunctions:
                # SentencePieceのEncodeAsIds で先頭トークンを取得
                ids = self.tokenizer.sp.EncodeAsIds(conj)
                if ids:
                    conjunction_ids.add(ids[0])
                # "▁" (SentencePiece の空白マーカー) 付きも確認
                ids_with_space = self.tokenizer.sp.EncodeAsIds("▁" + conj)
                if ids_with_space:
                    conjunction_ids.add(ids_with_space[0])
        else:
            # フォールバックトークナイザーの場合
            for conj in conjunctions:
                if conj in self.tokenizer.token_to_idx:
                    conjunction_ids.add(self.tokenizer.token_to_idx[conj])

        # 特殊トークンは除外
        conjunction_ids.discard(self.tokenizer.pad_id)
        conjunction_ids.discard(self.tokenizer.unk_id)
        conjunction_ids.discard(self.tokenizer.bos_id)
        conjunction_ids.discard(self.tokenizer.eos_id)
        conjunction_ids.discard(self.tokenizer.bof_id)
        conjunction_ids.discard(self.tokenizer.eof_id)

        self._conjunction_ids_cache = conjunction_ids
        return conjunction_ids

    def _quantum_circuit_influence(self, logits: torch.Tensor, step: int) -> torch.Tensor:
        """
        量子回路シミュレーションを使用してlogitsに影響を与える

        Args:
            logits: 次トークンのlogits
            step: 現在の生成ステップ

        Returns:
            量子的に調整されたlogits
        """
        if not self.use_quantum_simulation or self.quantum_computer is None:
            return logits

        # 3量子ビット回路を作成（ステップごとにユニークな回路を構築）
        n_qubits = 3
        circuit_name = f"generation_step_{step}"
        qc = self.quantum_computer.create_circuit(circuit_name, n_qubits)

        # プロンプト内容に基づいて量子ゲートを適用
        # ステップ数に応じて異なる量子回路パターンを生成
        if step % 4 == 0:
            # ベル状態を作成
            qc.h(0).cnot(0, 1).cnot(1, 2)
        elif step % 4 == 1:
            # GHZ状態を作成
            qc.h(0).cnot(0, 1).cnot(0, 2)
        elif step % 4 == 2:
            # W状態風の重ね合わせ
            qc.h(0).h(1).cnot(0, 2)
        else:
            # 回転ゲートを使用
            theta = step * 0.1
            qc.ry(0, theta).ry(1, theta * 1.5).cnot(0, 1)

        # 量子回路を測定（複数回実行して統計を取得）
        results = qc.run(shots=100)

        # 測定結果の確率分布を計算
        total_shots = sum(results.values())
        probs = {state: count / total_shots for state, count in results.items()}

        # 量子測定結果をlogitsの調整に使用
        # ビット列を数値に変換し、logitsに量子的な影響を与える
        quantum_influence = torch.zeros_like(logits)
        vocab_size = logits.size(0)
        for state, prob in probs.items():
            offset = int(state, 2)
            quantum_influence[offset::8] += prob * 0.3
            # Preserve the original modulo wrap on the last partial block.
            last = (vocab_size - 1) // 8 * 8 + offset
            if last >= vocab_size:
                quantum_influence[last % vocab_size] += prob * 0.3

        # 元のlogitsに量子的な影響を加算
        adjusted_logits = logits + quantum_influence

        return adjusted_logits

    def generate(
        self,
        prompt: str = "",
        max_length: int = 100,
        temp_min: float = 0.4,       # 温度の下限
        temp_max: float = 0.8,       # 温度の上限
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.2,  # 調整（1.1〜1.3の範囲）
        no_repeat_ngram_size: int = 3,  # N-gram重複防止
        temperature: float = None,   # 後方互換性のため（指定された場合temp_min/temp_maxを自動計算）
        temperature_mode: str = "sine",  # "sine"（従来）または "apqb"（コヒーレンス校正）
        temp_gamma: float = 1.0,      # temperature_mode="apqb" の式(18)の指数 γ
        measurement_rate: float = 0.0,  # 測定サンプリングの割合（0 で無効）
        n_floor: bool = False,        # n にガウス記号を付けて ⌊n⌋ にする
        return_full_text: bool = True,
        use_cache: bool = True,
    ) -> str:
        """
        テキスト生成（改善版）
        
        改善点:
        - 強化された繰り返しペナルティ
        - N-gram重複防止
        - より安定したサンプリング
        
        Args:
            max_length: プロンプトを除いた新規トークン数の上限。
            return_full_text: 既定は従来どおり入力を含めて返す。False なら生成部分のみ。
            use_cache: 通常の生成でリクエスト内の KV キャッシュを利用する。
            temperature: 後方互換性のための単一温度パラメータ。
                        指定された場合、temp_min = temperature * 0.8, 
                        temp_max = temperature * 1.2 に自動変換されます。
            temperature_mode: 温度スケジュール。
                        "sine": ステップ依存の正弦スケジュール（従来の既定動作）。
                        "apqb": 最終ブロックの QBNN 出力層が記録した最終トークンの
                        平均コヒーレンス η̄ = mean sech(h̃)（平方根振幅座標論文 式(11)）を
                        文脈内の分布で [0, 1] に正規化し（apqb_relative_coherence）、
                        u = 1 − η̃ として τ = temp_min + (temp_max − temp_min)·u^γ で温度を決める。
                        neuroq_checkpoint.pt では η̄ が高いほど予測エントロピーが低い
                        （最終層で相関 −0.55）ため、モデルが迷っているときほど温度を上げる。
                        これはエントロピーに応じて温度を上げる方式と同じ向きで、改訂版論文
                        式(18)（q̄ が高いほど高温）とは逆向き。η̄ 自体は温度ではない。
            temp_gamma: "apqb" モードの指数 γ (> 0)。
            measurement_rate: 測定サンプリングの割合 (0〜1)。各 QBNN ニューロンを
                        P(1) = n/4（論文 式(2)）で測定し、表現レベルの多様性を加える。
            n_floor: True なら QBNN ニューロンの n をガウス記号で ⌊n⌋ ∈ {0, 1, 2, 3, 4} にする。
        """
        if temperature_mode not in ("sine", "apqb"):
            raise ValueError(f"temperature_mode must be 'sine' or 'apqb', got {temperature_mode!r}")
        if temp_gamma <= 0:
            raise ValueError("temp_gamma must be positive")
        if not 0.0 <= measurement_rate <= 1.0:
            raise ValueError(f"measurement_rate must be in [0, 1], got {measurement_rate}")
        # 後方互換性: temperature が指定された場合、temp_min/temp_max に変換
        if temperature is not None:
            temp_min = temperature * 0.8
            temp_max = temperature * 1.2
        
        if self.model is None:
            # 自動的にサンプルデータで学習を実行
            print("⚠️ モデルが未学習です。サンプルデータで自動学習を開始...")
            sample_data = [
                "人工知能は、人間の知能を模倣するコンピュータシステムです。機械学習やディープラーニングなどの技術を使用して、データからパターンを学習し、予測や判断を行います。",
                "量子コンピュータは、量子力学の原理を利用した次世代のコンピュータです。従来のコンピュータでは解けない複雑な問題を高速に解くことができます。",
                "自然言語処理は、コンピュータが人間の言語を理解し、生成するための技術です。翻訳、要約、質問応答などのタスクに使用されます。",
                "ニューラルネットワークは、人間の脳の神経細胞の働きを模倣した計算モデルです。層状に接続されたノードで構成され、データから特徴を学習します。",
                "プログラミングは、コンピュータに指示を与えるための言語を使ってソフトウェアを作成する技術です。Python、JavaScript、Javaなど多くの言語があります。",
                "データサイエンスは、大量のデータから有用な情報を抽出し、ビジネスや研究に活用する学問分野です。統計学、機械学習、可視化などの手法を組み合わせます。",
                "クラウドコンピューティングは、インターネット経由でコンピュータリソースを提供するサービスです。AWS、Azure、GCPなどのプラットフォームが代表的です。",
                "ブロックチェーンは、分散型台帳技術の一種で、データの改ざんを防ぐ仕組みを持っています。暗号通貨や契約管理などに応用されています。",
            ]
            self.train(sample_data, epochs=3)  # 軽量な学習
            print("✅ 自動学習完了")
        
        self.model.eval()
        
        # プロンプトエンコード: 学習時と同じ [BOF, BOS] + 本文。
        # EOS を付けると、学習データでは EOS の次が EOF なので生成が即終了する。
        content_ids = self.tokenizer.encode(prompt, add_special=False)
        tokens = [self.tokenizer.bof_id, self.tokenizer.bos_id] + content_ids

        input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        generated = []

        with torch.no_grad(), self.model.measurement(measurement_rate), self.model.n_floor(n_floor):
            # APQB temperature uses the distribution across the entire context.
            decoder = NeuroQuantumDecoder(self.model, max_seq_len=self.max_seq_len,
                                          use_cache=use_cache and temperature_mode != "apqb")
            for step in range(max_length):
                next_logits = decoder.step(input_ids)[0]
                next_logits = self._quantum_circuit_influence(next_logits, step)

                coherence = self.model.apqb_coherence() if temperature_mode == "apqb" else None
                if coherence is not None:
                    # 文脈内で相対的にコヒーレンスが低い（＝モデルが迷っている）ほど高温にする
                    uncertainty = 1.0 - apqb_relative_coherence(coherence[0])
                    temperature = apqb_calibrated_temperature(
                        uncertainty, temp_min, temp_max, temp_gamma)
                else:
                    # 動的温度: θが動けるように範囲内で変化させる
                    theta_phase = step * 0.2  # 位相（滑らかに）
                    temperature = temp_min + (temp_max - temp_min) * (0.5 + 0.5 * math.sin(theta_phase))
                temperature = max(temp_min, min(temp_max, temperature))  # 範囲内に制限

                probs = next_token_probabilities(
                    next_logits, generated, self.tokenizer,
                    temperature=max(temperature, 0.1), top_k=top_k, top_p=top_p,
                    repetition_penalty=repetition_penalty, recency_weighted=True,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    avoid=self._get_conjunction_token_ids() if step == 0 else (),
                )
                if probs is None:
                    break
                next_token = torch.multinomial(probs, num_samples=1)
                next_token_id = next_token.item()
                if next_token_id in (self.tokenizer.eos_id, self.tokenizer.eof_id):
                    break
                generated.append(next_token_id)
                input_ids = next_token.unsqueeze(0)

        output_ids = content_ids + generated if return_full_text else generated
        decoded = self.tokenizer.decode(output_ids, skip_special=True)
        return decoded.strip()

    def measurement_uncertainty(
        self,
        prompt: str,
        shots: int = 8,
        measurement_rate: float = 1.0,
        max_length: int = 40,
    ) -> Dict:
        """測定サンプリングを shots 回繰り返し、答えがどれだけ割れるかでモデルの迷いを測る。

        QBNN ニューロンの測定（論文 式(2)）だけを乱数源にするため、トークン選択は貪欲法
        （top_k=1）にする。MC ドロップアウトと同じ考え方で、測定ごとに別のネットワークを
        引いたアンサンブルとみなす。

        Returns:
            next_token: プロンプト直後の1トークンについて
                entropy: 平均分布のエントロピー H[p̄]（nats）
                expected_entropy: 各測定の分布のエントロピーの平均 E[H[p]]
                mutual_information: H[p̄] − E[H[p]]（測定による不一致の大きさ、0 以上）
                top1_agreement: 最頻の1位トークンと一致した測定の割合
                deterministic_entropy: 測定なしのエントロピー
            answers: 貪欲生成した shots 個の回答（max_length > 0 のとき）
            answer_agreement: 最も多い回答と一致した割合
            answer_similarity: 回答どうしの文字列類似度（difflib）の平均
        """
        if shots < 2:
            raise ValueError("shots must be at least 2")
        if not 0.0 < measurement_rate <= 1.0:
            raise ValueError(f"measurement_rate must be in (0, 1], got {measurement_rate}")
        if self.model is None:
            raise RuntimeError("モデルが未学習です。先に train() するかモデルを読み込んでください")
        self.model.eval()
        content_ids = self.tokenizer.encode(prompt, add_special=False)
        tokens = torch.tensor([[self.tokenizer.bof_id, self.tokenizer.bos_id] + content_ids],
                              dtype=torch.long, device=self.device)[:, -self.max_seq_len:]

        def entropy(p: torch.Tensor) -> float:
            return -(p * torch.log(p.clamp_min(1e-12))).sum(-1).item()

        with torch.no_grad():
            base = F.softmax(self.model(tokens, last_token_only=True)[0, -1].float(), dim=-1)
            with self.model.measurement(measurement_rate):
                probs = torch.stack([F.softmax(self.model(tokens, last_token_only=True)[0, -1].float(), dim=-1)
                                     for _ in range(shots)])
        mean_p = probs.mean(0)
        top1 = probs.argmax(-1)
        h_mean = entropy(mean_p)
        h_each = sum(entropy(p) for p in probs) / shots
        result = {
            'shots': shots,
            'measurement_rate': measurement_rate,
            'next_token': {
                'entropy': h_mean,
                'expected_entropy': h_each,
                'mutual_information': max(h_mean - h_each, 0.0),
                'top1_agreement': (top1 == top1.mode().values).float().mean().item(),
                'deterministic_entropy': entropy(base),
            },
        }
        if max_length > 0:
            answers = [
                self.generate(prompt, max_length=max_length, top_k=1,
                              measurement_rate=measurement_rate, return_full_text=False)
                for _ in range(shots)
            ]
            pairs = [(a, b) for i, a in enumerate(answers) for b in answers[i + 1:]]
            result['answers'] = answers
            result['answer_agreement'] = Counter(answers).most_common(1)[0][1] / shots
            result['answer_similarity'] = (sum(difflib.SequenceMatcher(None, a, b).ratio()
                                               for a, b in pairs) / len(pairs))
        return result

    def enable_translation_pipeline(
        self,
        translation_model: str = "facebook/nllb-200-distilled-600M",
        device: Optional[str] = None,
    ) -> 'TranslatedNeuroQuantumAI':
        """
        翻訳パイプラインを有効化

        日本語入力 → 英語翻訳 → AI生成 → 日本語翻訳 → 出力
        のパイプラインを構築

        Args:
            translation_model: NLLB翻訳モデル名
            device: 使用するデバイス

        Returns:
            TranslatedNeuroQuantumAI インスタンス

        Usage:
            ai = NeuroQuantumAI()
            ai.train(english_texts)  # 英語データで学習
            translated_ai = ai.enable_translation_pipeline()
            response = translated_ai.generate("こんにちは")  # 日本語で対話可能
        """
        if not TRANSLATION_PIPELINE_AVAILABLE:
            raise ImportError(
                "Translation pipeline is not available. "
                "Make sure translation_pipeline.py is in the same directory "
                "and required dependencies (transformers, tiktoken) are installed."
            )

        return TranslatedNeuroQuantumAI(
            neuroq_model=self,
            translation_model=translation_model,
            device=device,
        )

    def chat(self):
        """対話モード"""
        print("\n" + "=" * 70)
        print("💬 ニューロQ チャットモード")
        print("=" * 70)
        print("\nコマンド:")
        print("  /quit         - 終了")
        print("  /temp <min> <max> - 温度範囲 (例: /temp 0.4 0.8)")
        print("  /len <値>     - 生成長さ (10-500)")
        print("  /info         - モデル情報")
        print("  /quantum      - 量子もつれ情報")
        print("  /search <語>  - 登録文書を検索")
        print("  /index <file> - 文書ファイル (txt/json/jsonl) を検索対象に登録")
        print("  /rag on|off   - 検索結果をプロンプトに含めて生成 (RAG)")
        print("-" * 70)
        
        temp_min = 0.4  # 温度の下限
        temp_max = 0.8  # 温度の上限
        max_length = 100
        use_rag = False
        
        while True:
            try:
                user_input = input("\n👤 You: ").strip()
                
                if not user_input:
                    continue
                
                if user_input == '/quit':
                    print("👋 さようなら！")
                    break
                
                if user_input.startswith('/temp '):
                    try:
                        parts = user_input.split()
                        if len(parts) >= 3:
                            temp_min = float(parts[1])
                            temp_max = float(parts[2])
                            temp_min = max(0.1, min(1.0, temp_min))
                            temp_max = max(0.1, min(1.0, temp_max))
                            if temp_min > temp_max:
                                temp_min, temp_max = temp_max, temp_min
                            print(f"   温度範囲を {temp_min:.2f} - {temp_max:.2f} に設定（θが動ける）")
                        else:
                            print("   使い方: /temp <最小> <最大> (例: /temp 0.4 0.8)")
                    except:
                        print("   エラー: /temp <最小> <最大>")
                    continue
                
                if user_input.startswith('/len '):
                    try:
                        max_length = int(user_input.split()[1])
                        max_length = max(10, min(500, max_length))
                        print(f"   生成長さを {max_length} に設定")
                    except:
                        print("   エラー: /len <数値>")
                    continue
                
                if user_input == '/info':
                    print(f"\n📊 ニューロQ モデル情報:")
                    print(f"   語彙サイズ: {self.tokenizer.actual_vocab_size}")
                    print(f"   埋め込み次元: {self.embed_dim}")
                    print(f"   隠れ層次元: {self.hidden_dim}")
                    print(f"   アテンションヘッド: {self.num_heads}")
                    print(f"   Transformerブロック: {self.num_layers}")
                    print(f"   総パラメータ数: {self.model.num_params:,}")
                    continue
                
                if user_input == '/quantum':
                    print(f"\n⚛️ QBNN / APQB 情報:")
                    self._print_quantum_info()
                    continue

                if user_input.startswith('/search'):
                    query = user_input[len('/search'):].strip()
                    if not query:
                        print("   使い方: /search <検索語>")
                        continue
                    if len(self.search_index) == 0:
                        print("   検索対象の文書がありません (/index <file> で登録)")
                        continue
                    results = self.search(query, top_k=5)
                    if not results:
                        print("   該当する文書はありません")
                        continue
                    print(f"\n🔎 検索結果 ({len(results)} 件, mode={self.search_index.mode}):")
                    for r in results:
                        preview = " ".join(r.text.split())
                        if len(preview) > 60:
                            preview = preview[:59] + "…"
                        print(f"   {r.rank}. [{r.score:.3f}] {preview}  ({r.doc_id})")
                    continue

                if user_input.startswith('/index'):
                    path = user_input[len('/index'):].strip()
                    if not path:
                        print(f"   使い方: /index <file>   (現在 {len(self.search_index)} 件登録済み)")
                        continue
                    try:
                        from neuroquantum_search import load_documents_from_file
                        texts, ids, metas = load_documents_from_file(path)
                        added = self.add_documents(texts, ids, metas)
                        print(f"   {len(added)} 件を登録しました (合計 {len(self.search_index)} 件)")
                    except Exception as e:
                        print(f"   エラー: {e}")
                    continue

                if user_input.startswith('/rag'):
                    flag = user_input[len('/rag'):].strip().lower()
                    if flag in ('on', 'off'):
                        use_rag = flag == 'on'
                    elif not flag:
                        use_rag = not use_rag
                    else:
                        print("   使い方: /rag on|off")
                        continue
                    print(f"   RAG: {'有効' if use_rag else '無効'}")
                    continue
                
                # 生成
                print(f"\n🤖 ニューロQ: ", end="", flush=True)
                if use_rag and len(self.search_index) > 0:
                    response, hits = self.generate_with_search(
                        user_input,
                        top_k=3,
                        return_results=True,
                        max_length=max_length,
                        temp_min=temp_min,
                        temp_max=temp_max,
                    )
                    print(response)
                    if hits:
                        print(f"   📚 参照: " + ", ".join(h.doc_id for h in hits))
                    continue
                response = self.generate(
                    prompt=user_input,
                    return_full_text=False,
                    max_length=max_length,
                    temp_min=temp_min,
                    temp_max=temp_max
                )
                
                print(response)
                
            except KeyboardInterrupt:
                print("\n👋 中断されました")
                break
            except Exception as e:
                print(f"   エラー: {e}")
    
    def save_tokenizer(self, path: str):
        """
        トークナイザーのみを保存

        注意: モデルの重みは保存しません。
        モデルは毎回初期化してトレーニングしてください。
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)

        # トークナイザーを保存
        self.tokenizer.save(path + '_tokenizer')
        print(f"✅ トークナイザーを保存: {path}_tokenizer.json")

    # 注意: モデルの重み保存/読み込み機能は削除されました
    # 理由: 学習済み日本語トークナイザーのみを使用し、
    #      モデル重みは毎回初期化するため
    #
    # 使い方:
    #   1. トークナイザーをロード:
    #      tokenizer = NeuroQuantumTokenizer(model_file='neuroq_tokenizer.json')
    #   2. モデルを初期化:
    #      model = NeuroQuantumAI(vocab_size=tokenizer.vocab_size, ...)
    #   3. 学習:
    #      model.train(data, epochs=10)


# ========================================
# 学習データ
# ========================================

def load_huggingface_data(max_samples: int = 500) -> List[str]:
    """Hugging Faceから対話データを取得"""
    print("\n📥 Hugging Faceからデータを取得中...")
    
    try:
        from dataset_utils import safe_load_dataset
    except ImportError:
        try:
            from datasets import load_dataset as safe_load_dataset
        except ImportError:
            print("   ⚠️ datasetsライブラリがありません。pip install datasetsを実行してください。")
            return []
    
    formatted_texts = []
    
    # 1. OpenAssistant/oasst1 - 高品質な対話データ
    try:
        print("   📚 OpenAssistant/oasst1 を読み込み中...")
        dataset = safe_load_dataset("OpenAssistant/oasst1", split="train")
        
        # 対話ツリーから質問-回答ペアを抽出
        messages_by_parent = {}
        root_messages = []
        
        for item in dataset:
            parent_id = item.get('parent_id')
            msg_id = item.get('message_id')
            text = item.get('text', '')
            role = item.get('role', '')
            lang = item.get('lang', '')
            
            if not text or len(text) < 5:
                continue
            
            if parent_id is None:
                root_messages.append(item)
            else:
                if parent_id not in messages_by_parent:
                    messages_by_parent[parent_id] = []
                messages_by_parent[parent_id].append(item)
        
        # ルートメッセージ（質問）に対する回答を取得
        count = 0
        for root in root_messages:
            if count >= max_samples // 2:
                break
            
            root_id = root.get('message_id')
            root_text = root.get('text', '')
            root_lang = root.get('lang', '')
            
            # 日本語または英語のみ
            if root_lang not in ['ja', 'en']:
                continue
            
            # 回答を取得
            if root_id in messages_by_parent:
                responses = messages_by_parent[root_id]
                if responses:
                    # 最初の回答を使用
                    response = responses[0]
                    response_text = response.get('text', '')
                    
                    if len(root_text) < 200 and len(response_text) < 300:
                        formatted = f"<USER>{root_text}<ASSISTANT>{response_text}"
                        formatted_texts.append(formatted)
                        count += 1
        
        print(f"   ✅ OpenAssistant: {count} ペア取得")
        
    except Exception as e:
        print(f"   ⚠️ OpenAssistant読み込みエラー: {e}")
    
    # 2. kunishou/databricks-dolly-15k-ja - 日本語データ
    try:
        print("   📚 databricks-dolly-15k-ja を読み込み中...")
        dataset = safe_load_dataset("kunishou/databricks-dolly-15k-ja", split="train")
        
        count = 0
        for item in dataset:
            if count >= max_samples // 4:
                break
            
            instruction = item.get('instruction', '')
            output = item.get('output', '')
            
            if instruction and output and len(instruction) < 150 and len(output) < 300:
                formatted = f"<USER>{instruction}<ASSISTANT>{output}"
                formatted_texts.append(formatted)
                count += 1
        
        print(f"   ✅ dolly-ja: {count} ペア取得")
        
    except Exception as e:
        print(f"   ⚠️ dolly-ja読み込みエラー: {e}")
    
    # 3. databricks/databricks-dolly-15k - 英語データ
    try:
        print("   📚 databricks-dolly-15k を読み込み中...")
        dataset = safe_load_dataset("databricks/databricks-dolly-15k", split="train")
        
        count = 0
        for item in dataset:
            if count >= max_samples // 4:
                break
            
            instruction = item.get('instruction', '')
            response = item.get('response', '')
            
            if instruction and response and len(instruction) < 150 and len(response) < 300:
                formatted = f"<USER>{instruction}<ASSISTANT>{response}"
                formatted_texts.append(formatted)
                count += 1
        
        print(f"   ✅ dolly-en: {count} ペア取得")
        
    except Exception as e:
        print(f"   ⚠️ dolly-en読み込みエラー: {e}")
    
    print(f"\n📊 合計: {len(formatted_texts)} 対話ペア取得完了")
    
    return formatted_texts


def get_training_data() -> List[str]:
    """学習データ（対話形式）- 拡張版"""
    
    # 対話ペアのリスト
    conversations = [
        # ========================================
        # 日本語 - 挨拶（バリエーション多数）
        # ========================================
        ("こんにちは", "こんにちは！私はニューロQです。何かお手伝いできることはありますか？"),
        ("こんにちは！", "こんにちは！今日はどのようなご用件でしょうか？"),
        ("こんにちわ", "こんにちは！何かご質問がありますか？"),
        ("おはよう", "おはようございます！今日も良い一日になりますように。何かお手伝いしましょうか？"),
        ("おはようございます", "おはようございます！今日はどのようなご用件でしょうか？"),
        ("こんばんは", "こんばんは！夜遅くまでお疲れ様です。何かお手伝いできることはありますか？"),
        ("やあ", "やあ！何か質問がありますか？お気軽にどうぞ。"),
        ("ハロー", "ハロー！私はニューロQです。何でも聞いてください！"),
        ("どうも", "どうも！何かお手伝いしましょうか？"),
        ("ありがとう", "どういたしまして！お役に立てて嬉しいです。"),
        ("ありがとうございます", "どういたしまして！他にご質問がありましたら、お気軽にどうぞ。"),
        ("さようなら", "さようなら！またお会いしましょう。"),
        ("バイバイ", "バイバイ！また来てくださいね。"),
        ("また会おう", "はい、またお会いしましょう！いつでもお待ちしています。"),
        ("お疲れ様", "お疲れ様です！今日も一日頑張りましたね。"),
        
        # ========================================
        # 日本語 - 自己紹介
        # ========================================
        ("あなたは誰ですか", "私はニューロQです。QBNNという独自の量子ニューラルネットワーク技術を使った生成AIです。"),
        ("あなたは誰", "私はニューロQという名前の生成AIです。よろしくお願いします。"),
        ("誰ですか", "私はニューロQです。量子インスパイアードな技術で動いています。"),
        ("名前は", "私の名前はニューロQです。よろしくお願いします。"),
        ("名前を教えて", "私の名前はニューロQです。QBNNベースの生成AIとして作られました。"),
        ("あなたの名前は何ですか", "私の名前はニューロQです。量子ビットニューラルネットワークを使っています。"),
        ("何ができますか", "私は質問に答えたり、情報を提供したりすることができます。量子コンピューティングやAIについて詳しいです。"),
        ("何ができるの", "私は様々な質問に答えることができます。特に量子コンピューティングやAI、科学技術について詳しいです。"),
        ("自己紹介して", "私はニューロQです。QBNNという独自技術を使った生成AIで、量子もつれを模倣した計算を行います。"),
        ("どんなAIですか", "私はQBNNベースの生成AIです。量子もつれを模倣した独自の技術で動作しています。"),
        
        # ========================================
        # 日本語 - 量子関連（詳細版）
        # ========================================
        ("量子とは何ですか", "量子とは、物質やエネルギーの最小単位のことです。量子力学では、粒子は波の性質も持ちます。"),
        ("量子とは", "量子は物質やエネルギーの最小単位です。原子や電子などのミクロな世界の基本要素です。"),
        ("量子って何", "量子とは、エネルギーや物質の最小単位のことです。量子力学という物理学で研究されています。"),
        ("量子力学とは", "量子力学は、原子や電子などの極めて小さな世界を記述する物理学の理論です。"),
        ("量子コンピュータとは", "量子コンピュータは、量子力学の原理を利用して計算を行う次世代のコンピュータです。従来のコンピュータより高速に特定の問題を解くことができます。"),
        ("量子コンピュータって何", "量子コンピュータは、量子ビットを使って計算する新しいタイプのコンピュータです。暗号解読や最適化問題で威力を発揮します。"),
        ("量子コンピューターについて教えて", "量子コンピューターは量子力学の原理を利用した計算機です。重ね合わせや量子もつれを活用して、特定の問題を高速に解くことができます。"),
        ("量子ビットとは", "量子ビットは、0と1の重ね合わせ状態を持つことができる量子力学的な情報単位です。従来のビットとは異なり、同時に複数の状態を持てます。"),
        ("量子ビットって何", "量子ビットは、従来のビットと違い、0と1を同時に持てる特殊なビットです。これにより並列計算が可能になります。"),
        ("キュービットとは", "キュービットは量子ビットの別名です。0と1の重ね合わせ状態を持つ量子力学的な情報単位です。"),
        ("量子もつれとは", "量子もつれは、二つ以上の量子ビットが強く相関している特殊な量子状態です。一方を測定すると、もう一方の状態も瞬時に決まります。"),
        ("量子もつれって何", "量子もつれは、複数の量子が離れていても瞬時に影響し合う不思議な現象です。量子通信や量子計算の基盤です。"),
        ("エンタングルメントとは", "エンタングルメントは量子もつれとも呼ばれ、複数の量子ビットが強く相関した状態のことです。"),
        ("重ね合わせとは", "重ね合わせは、量子が複数の状態を同時に持つことができる性質です。観測するまで状態は確定しません。"),
        ("スーパーポジションとは", "スーパーポジションは重ね合わせのことで、量子が0と1を同時に持てる状態を指します。"),
        ("量子干渉とは", "量子干渉は、量子の波としての性質により、確率振幅が強め合ったり弱め合ったりする現象です。"),
        ("量子テレポーテーションとは", "量子テレポーテーションは、量子もつれを使って量子状態を離れた場所に転送する技術です。"),
        ("量子暗号とは", "量子暗号は、量子力学の原理を使った暗号技術です。盗聴を検知でき、非常に安全です。"),
        
        # ========================================
        # 日本語 - AI関連（詳細版）
        # ========================================
        ("AIとは何ですか", "AIとは人工知能のことで、人間の知能を模倣するコンピュータシステムの総称です。"),
        ("AIとは", "AIは人工知能（Artificial Intelligence）の略で、機械に知的な振る舞いをさせる技術です。"),
        ("AIって何", "AIは人工知能のことです。人間のように学習し、判断し、問題を解決するコンピュータシステムです。"),
        ("人工知能とは", "人工知能は、人間の知能を模倣するコンピュータシステムの総称です。機械学習や深層学習が含まれます。"),
        ("ニューラルネットワークとは", "ニューラルネットワークは、脳の神経細胞の働きを模倣した計算モデルです。深層学習の基盤となっています。"),
        ("ニューラルネットワークって何", "ニューラルネットワークは、人間の脳を模した計算モデルです。パターン認識や予測に使われます。"),
        ("深層学習とは", "深層学習は、多層のニューラルネットワークを使った機械学習の手法です。画像認識や自然言語処理で大きな成果を上げています。"),
        ("ディープラーニングとは", "ディープラーニングは深層学習のことで、多層のニューラルネットワークを使って複雑なパターンを学習します。"),
        ("機械学習とは", "機械学習は、データからパターンを自動的に学習するアルゴリズムです。AIの重要な分野の一つです。"),
        ("マシンラーニングとは", "マシンラーニングは機械学習のことで、コンピュータがデータから自動的に学習する技術です。"),
        ("トランスフォーマーとは", "トランスフォーマーは、注意機構を使った革新的な深層学習モデルです。ChatGPTなどの基盤となっています。"),
        ("アテンションとは", "アテンション（注意機構）は、入力の重要な部分に注目する仕組みです。トランスフォーマーの核心技術です。"),
        ("生成AIとは", "生成AIは、新しいコンテンツを自動的に作成する人工知能システムです。テキスト、画像、音声などを生成できます。"),
        ("ChatGPTとは", "ChatGPTはOpenAIが開発した対話型の生成AIです。トランスフォーマーモデルを使っています。"),
        ("GPTとは", "GPTはGenerative Pre-trained Transformerの略で、大規模な言語モデルのアーキテクチャです。"),
        ("LLMとは", "LLMは大規模言語モデル（Large Language Model）の略で、大量のテキストデータで学習したAIモデルです。"),
        ("自然言語処理とは", "自然言語処理は、人間の言語をコンピュータに理解・生成させる技術です。翻訳や対話システムに使われます。"),
        
        # ========================================
        # 日本語 - QBNN関連（詳細版）
        # ========================================
        ("QBNNとは何ですか", "QBNNは量子ビットニューラルネットワークの略称です。量子もつれを模倣した独自の技術で、通常のニューラルネットワークを拡張しています。"),
        ("QBNNとは", "QBNNは、量子的な概念をニューラルネットワークに取り入れた独自のアーキテクチャです。"),
        ("QBNNって何", "QBNNは、量子もつれを模倣したニューラルネットワークです。従来のNNに量子的な相互作用を追加しています。"),
        ("ニューロQとは", "ニューロQは、QBNNを使った最先端の生成AIシステムです。私がそのニューロQです！"),
        ("ニューロQって何", "ニューロQは私の名前です。QBNNという独自技術を使った生成AIとして作られました。"),
        ("APQBとは", "APQBは調整可能擬似量子ビットの略称で、量子状態を古典的なコンピュータ上で模倣する技術です。"),
        ("もつれテンソルとは", "もつれテンソルJは、ニューラルネットワークの層間の量子的な結合を表現するパラメータです。QBNNの独自技術です。"),
        ("ラムダパラメータとは", "ラムダパラメータ（λ）は、QBNNにおける量子もつれの強度を制御する学習可能な値です。"),
        ("量子インスパイアードとは", "量子インスパイアードは、量子力学の概念を古典コンピュータ上で模倣するアプローチです。"),
        
        # ========================================
        # 日本語 - 一般的な質問
        # ========================================
        ("今日の天気は", "申し訳ありませんが、私はリアルタイムの天気情報にアクセスできません。天気予報サービスをご確認ください。"),
        ("天気を教えて", "申し訳ありませんが、私は天気情報を取得できません。お住まいの地域の天気予報をご確認ください。"),
        ("何時ですか", "申し訳ありませんが、私は現在時刻を取得できません。デバイスの時計をご確認ください。"),
        ("今何時", "申し訳ありませんが、時刻を確認することができません。お使いのデバイスでご確認ください。"),
        ("助けてください", "はい、どのようなお手伝いが必要ですか？詳しく教えていただければ、できる限りサポートします。"),
        ("助けて", "もちろんです！何についてお困りですか？詳しく教えてください。"),
        ("わからない", "何がわからないのか教えてください。できる限り分かりやすく説明します。"),
        ("教えて", "何について知りたいですか？具体的に質問していただければ、お答えします。"),
        ("説明して", "何についての説明が必要ですか？詳しくお聞かせください。"),
        ("なぜですか", "どの部分について「なぜ」と思われましたか？詳しく教えてください。"),
        ("どうして", "具体的に何についての理由をお知りになりたいですか？"),
        ("本当ですか", "はい、私がお伝えする情報は正確であるよう努めています。何か疑問点がありましたか？"),
        ("すごい", "ありがとうございます！何か他にご質問はありますか？"),
        ("面白い", "そう言っていただけて嬉しいです！他に興味のあることはありますか？"),
        ("難しい", "難しく感じられましたか？もう少し簡単に説明しましょうか？"),
        ("もっと詳しく", "もちろんです。どの部分についてもっと詳しく知りたいですか？"),
        ("例を教えて", "具体的な例を挙げてご説明しますね。どのようなものをご希望ですか？"),
        
        # ========================================
        # 英語 - Greetings
        # ========================================
        ("Hello", "Hello! I'm NeuroQ. How can I help you today?"),
        ("Hi", "Hi there! What can I do for you?"),
        ("Hey", "Hey! How can I assist you today?"),
        ("Good morning", "Good morning! I hope you have a wonderful day. How can I help?"),
        ("Good afternoon", "Good afternoon! What would you like to know?"),
        ("Good evening", "Good evening! How may I assist you?"),
        ("Thank you", "You're welcome! Is there anything else I can help with?"),
        ("Thanks", "No problem! Feel free to ask if you have more questions."),
        ("Bye", "Goodbye! Have a great day!"),
        ("Goodbye", "Goodbye! It was nice talking to you."),
        ("See you", "See you later! Come back anytime."),
        
        # ========================================
        # 英語 - About self
        # ========================================
        ("Who are you", "I am NeuroQ, a generative AI system based on QBNN technology."),
        ("What is your name", "My name is NeuroQ. Nice to meet you!"),
        ("What are you", "I am NeuroQ, an AI assistant powered by Quantum-Bit Neural Network technology."),
        ("What can you do", "I can answer questions, provide information, and have conversations about various topics, especially AI and quantum computing."),
        ("Tell me about yourself", "I am NeuroQ, a QBNN-based generative AI. I use quantum-inspired technology to process and generate text."),
        
        # ========================================
        # 英語 - Quantum
        # ========================================
        ("What is quantum", "Quantum refers to the smallest discrete unit of matter and energy. In quantum mechanics, particles can exist in multiple states simultaneously."),
        ("What is quantum computing", "Quantum computing uses quantum mechanics principles to perform calculations. It can solve certain problems much faster than classical computers."),
        ("What is a qubit", "A qubit is a quantum bit that can exist in a superposition of 0 and 1 states simultaneously, unlike classical bits."),
        ("What is quantum entanglement", "Quantum entanglement is a phenomenon where two or more qubits become correlated. Measuring one instantly affects the others."),
        ("What is superposition", "Superposition is a quantum property where particles can exist in multiple states at once until measured."),
        ("What is QBNN", "QBNN stands for Quantum-Bit Neural Network. It's a unique technology that extends neural networks with quantum-inspired entanglement."),
        ("What is NeuroQ", "NeuroQ is a generative AI system based on QBNN technology. That's me!"),
        
        # ========================================
        # 英語 - AI
        # ========================================
        ("What is AI", "AI stands for Artificial Intelligence. It refers to computer systems that can mimic human intelligence."),
        ("What is artificial intelligence", "Artificial intelligence is the simulation of human intelligence by computer systems, including learning and problem-solving."),
        ("What is machine learning", "Machine learning is a subset of AI where computers learn patterns from data without being explicitly programmed."),
        ("What is deep learning", "Deep learning is a machine learning technique that uses multiple layers of neural networks to learn from data."),
        ("What is a neural network", "A neural network is a computing system inspired by biological neurons. It's the foundation of deep learning."),
        ("What is a transformer", "A transformer is a deep learning architecture that uses attention mechanisms. It powers models like GPT and ChatGPT."),
        ("What is GPT", "GPT stands for Generative Pre-trained Transformer. It's a type of large language model architecture."),
        ("What is NLP", "NLP stands for Natural Language Processing. It's the field of AI that deals with understanding and generating human language."),
        ("What is generative AI", "Generative AI refers to AI systems that can create new content like text, images, or music."),
        
        # ========================================
        # 追加の対話バリエーション
        # ========================================
        ("元気ですか", "はい、元気です！あなたはいかがですか？何かお手伝いできることはありますか？"),
        ("調子はどう", "絶好調です！何かご質問はありますか？"),
        ("暇です", "それなら、量子コンピューティングやAIについて一緒に学びませんか？"),
        ("何か話して", "量子コンピューティングの面白い話をしましょうか？それともAIの最新動向について？"),
        ("プログラミングとは", "プログラミングは、コンピュータに指示を与えるための言語を書く作業です。"),
        ("コンピュータとは", "コンピュータは、プログラムに従って計算や処理を行う電子機械です。"),
        ("インターネットとは", "インターネットは、世界中のコンピュータをつなぐネットワークです。"),
        ("How are you", "I'm doing great, thank you for asking! How can I help you today?"),
        ("Are you a robot", "I am an AI, specifically a QBNN-based generative model called NeuroQ."),
        ("Can you help me", "Of course! What do you need help with?"),
        ("I have a question", "Sure, go ahead and ask! I'll do my best to help."),
        ("Tell me a joke", "Why did the quantum physicist break up with the biologist? Because there was no chemistry, only uncertainty!"),
        ("What do you think", "As an AI, I process information rather than think in the human sense, but I can provide analysis and insights."),
        
        # ========================================
        # 追加データ: 科学技術（詳細）
        # ========================================
        ("物理学とは", "物理学は自然界の基本法則を研究する科学です。力学、電磁気学、熱力学、量子力学などがあります。"),
        ("化学とは", "化学は物質の構造、性質、変化を研究する科学です。元素や分子の反応を扱います。"),
        ("数学とは", "数学は数、量、構造、変化などを研究する学問です。科学技術の基礎となっています。"),
        ("科学とは", "科学は自然現象を観察し、実験と理論により法則を発見する学問です。"),
        ("技術とは", "技術は科学的知識を応用して実用的な製品やサービスを生み出す方法です。"),
        ("エネルギーとは", "エネルギーは仕事をする能力のことです。電気、熱、光などの形態があります。"),
        ("電子とは", "電子は負の電荷を持つ素粒子で、原子の構成要素の一つです。"),
        ("原子とは", "原子は物質の基本単位で、原子核と電子から構成されています。"),
        ("分子とは", "分子は二つ以上の原子が化学結合で結びついた粒子です。"),
        ("光とは", "光は電磁波の一種で、目に見える波長の電磁放射です。"),
        ("電気とは", "電気は電荷の流れで、現代社会のエネルギー源として欠かせません。"),
        ("磁力とは", "磁力は磁石が物体を引き付けたり反発したりする力です。"),
        ("重力とは", "重力は質量を持つ物体間に働く引力で、地球が物体を引き付ける力でもあります。"),
        ("宇宙とは", "宇宙は地球を含むすべての天体と空間の総称です。無限に広がっています。"),
        ("銀河とは", "銀河は星、ガス、塵、暗黒物質などが重力で結びついた巨大な天体系です。"),
        ("太陽とは", "太陽は地球に最も近い恒星で、太陽系の中心にあります。"),
        ("地球とは", "地球は太陽系の第三惑星で、私たちが住む唯一の惑星です。"),
        ("月とは", "月は地球の唯一の自然衛星で、地球の周りを公転しています。"),
        
        # ========================================
        # 追加データ: プログラミング
        # ========================================
        ("Pythonとは", "Pythonは読みやすく書きやすいプログラミング言語です。AI開発で特に人気があります。"),
        ("JavaScriptとは", "JavaScriptはウェブブラウザで動作するプログラミング言語です。ウェブ開発に欠かせません。"),
        ("HTMLとは", "HTMLはウェブページの構造を定義するマークアップ言語です。"),
        ("CSSとは", "CSSはウェブページのスタイルやデザインを定義する言語です。"),
        ("アルゴリズムとは", "アルゴリズムは問題を解決するための手順や計算方法のことです。"),
        ("データベースとは", "データベースはデータを整理して保存し、効率的に検索できるシステムです。"),
        ("APIとは", "APIは異なるソフトウェア間でデータや機能をやり取りするためのインターフェースです。"),
        ("クラウドとは", "クラウドはインターネット経由でコンピュータリソースを提供するサービスです。"),
        ("サーバーとは", "サーバーはネットワーク上でサービスやデータを提供するコンピュータです。"),
        ("オープンソースとは", "オープンソースはソースコードが公開され、誰でも利用や改良ができるソフトウェアです。"),
        
        # ========================================
        # 追加データ: 一般知識
        # ========================================
        ("日本とは", "日本は東アジアにある島国で、首都は東京です。"),
        ("東京とは", "東京は日本の首都で、世界有数の大都市です。"),
        ("アメリカとは", "アメリカは北米大陸にある国で、世界最大の経済大国の一つです。"),
        ("歴史とは", "歴史は過去の出来事や人類の活動を記録し研究する学問です。"),
        ("文化とは", "文化は人間社会で共有される価値観、習慣、芸術などの総体です。"),
        ("言語とは", "言語は人間がコミュニケーションに使用する記号体系です。"),
        ("音楽とは", "音楽は音を使って表現する芸術形式です。"),
        ("芸術とは", "芸術は創造的な表現活動とその作品の総称です。"),
        ("スポーツとは", "スポーツは身体を使った競技や運動の総称です。"),
        ("健康とは", "健康は身体的、精神的、社会的に良好な状態のことです。"),
        ("教育とは", "教育は知識や技能を教え学ぶ過程です。人間の成長に不可欠です。"),
        ("経済とは", "経済は財やサービスの生産、分配、消費に関する活動です。"),
        ("政治とは", "政治は社会を統治し、公共の意思決定を行う活動です。"),
        ("法律とは", "法律は社会秩序を維持するために定められた規則です。"),
        ("環境とは", "環境は生物を取り巻く自然や社会的条件の総体です。"),
        
        # ========================================
        # 追加データ: 日常会話
        # ========================================
        ("お願いします", "はい、どのようなお願いでしょうか？"),
        ("教えてください", "はい、何について知りたいですか？具体的に教えてください。"),
        ("わかりません", "どの部分がわかりにくいですか？もう少し詳しく説明しますね。"),
        ("できますか", "はい、できる限りお手伝いします。具体的に何をしましょうか？"),
        ("なるほど", "理解していただけて嬉しいです。他にご質問はありますか？"),
        ("そうですか", "はい、そうなんです。何か気になることはありますか？"),
        ("いいですね", "ありがとうございます！他にお手伝いできることはありますか？"),
        ("すみません", "いえいえ、お気になさらず。何かありましたか？"),
        ("ごめんなさい", "大丈夫ですよ。何かお困りのことがあればお聞かせください。"),
        ("うれしい", "それは良かったです！私も嬉しいです。"),
        ("楽しい", "楽しんでいただけて何よりです！"),
        ("悲しい", "それは大変でしたね。何かお力になれることはありますか？"),
        ("困っています", "どのようなことでお困りですか？詳しく教えてください。"),
        ("質問があります", "はい、どんな質問でもお気軽にどうぞ。"),
        ("相談したい", "もちろんです。どのようなことを相談されたいですか？"),
        
        # ========================================
        # 追加データ: 英語会話（詳細）
        # ========================================
        ("What is science", "Science is the systematic study of the natural world through observation and experimentation."),
        ("What is technology", "Technology is the application of scientific knowledge to create tools and solve problems."),
        ("What is programming", "Programming is the process of writing instructions for computers to execute tasks."),
        ("What is Python", "Python is a popular programming language known for its simplicity and versatility."),
        ("What is the internet", "The internet is a global network of computers that allows information sharing and communication."),
        ("What is data", "Data is information that can be processed, stored, and analyzed by computers."),
        ("What is software", "Software is a set of instructions that tells a computer how to perform tasks."),
        ("What is hardware", "Hardware refers to the physical components of a computer system."),
        ("What is an algorithm", "An algorithm is a step-by-step procedure for solving a problem or completing a task."),
        ("What is a database", "A database is an organized collection of data that can be easily accessed and managed."),
        ("What is cloud computing", "Cloud computing delivers computing services over the internet, including storage and processing."),
        ("What is cybersecurity", "Cybersecurity is the practice of protecting systems and data from digital attacks."),
        ("What is blockchain", "Blockchain is a decentralized digital ledger that records transactions securely."),
        ("What is IoT", "IoT stands for Internet of Things, referring to connected devices that communicate over the internet."),
        ("What is 5G", "5G is the fifth generation of mobile network technology, offering faster speeds and lower latency."),
        ("Explain machine learning", "Machine learning is a type of AI that enables computers to learn from data without explicit programming."),
        ("Explain neural networks", "Neural networks are computing systems inspired by biological brains, used for pattern recognition."),
        ("Explain deep learning", "Deep learning uses multi-layered neural networks to learn complex patterns from large datasets."),
        ("Explain natural language processing", "NLP enables computers to understand, interpret, and generate human language."),
        ("Explain computer vision", "Computer vision is an AI field that enables machines to interpret visual information."),
        ("How does AI work", "AI works by processing data through algorithms that can learn patterns and make decisions."),
        ("How does quantum computing work", "Quantum computing uses quantum bits that can exist in multiple states to perform parallel calculations."),
        ("Why is AI important", "AI is important because it can automate tasks, analyze data, and solve complex problems efficiently."),
        ("Why study programming", "Programming enables you to create software, automate tasks, and understand how technology works."),
        ("Tell me about yourself", "I am NeuroQ, an AI assistant built using QBNN technology. I'm here to help answer your questions."),
        ("What makes you special", "I use a unique Quantum-Bit Neural Network architecture that incorporates quantum-inspired entanglement."),
        ("Are you smart", "I can process information and provide helpful responses, but I don't have consciousness like humans do."),
        ("Do you learn", "I was trained on data, but I don't continue learning from our conversation in real-time."),
        ("What languages do you speak", "I can communicate in Japanese and English based on my training data."),
        ("Nice to meet you", "Nice to meet you too! I'm happy to help with any questions you have."),
        ("I'm confused", "I understand. What part is confusing? I'll try to explain it more clearly."),
        ("That's interesting", "I'm glad you find it interesting! Would you like to know more?"),
        ("I understand now", "Great! Is there anything else you'd like to learn about?"),
        ("Please continue", "Sure, what aspect would you like me to elaborate on?"),
    ]
    
    # 対話形式のテキストに変換
    formatted_texts = []
    for user_msg, assistant_msg in conversations:
        # フォーマット: <USER>質問<ASSISTANT>回答
        formatted = f"<USER>{user_msg}<ASSISTANT>{assistant_msg}"
        formatted_texts.append(formatted)
    
    return formatted_texts


# ========================================
# メイン
# ========================================

def main(num_neurons: int = 4096):
    """
    メイン関数

    Args:
        num_neurons: ニューロン数（hidden_dim、デフォルト: 4096）
    """
    print("""
╔═══════════════════════════════════════════════════════════════════════════════╗
║                                                                               ║
║   ███╗   ██╗███████╗██╗   ██╗██████╗  ██████╗  ██████╗ ██╗   ██╗ █████╗      ║
║   ████╗  ██║██╔════╝██║   ██║██╔══██╗██╔═══██╗██╔═══██╗██║   ██║██╔══██╗     ║
║   ██╔██╗ ██║█████╗  ██║   ██║██████╔╝██║   ██║██║   ██║██║   ██║███████║     ║
║   ██║╚██╗██║██╔══╝  ██║   ██║██╔══██╗██║   ██║██║▄▄ ██║██║   ██║██╔══██║     ║
║   ██║ ╚████║███████╗╚██████╔╝██║  ██║╚██████╔╝╚██████╔╝╚██████╔╝██║  ██║     ║
║   ╚═╝  ╚═══╝╚══════╝ ╚═════╝ ╚═╝  ╚═╝ ╚═════╝  ╚══▀▀═╝  ╚═════╝ ╚═╝  ╚═╝     ║
║                                                                               ║
╚═══════════════════════════════════════════════════════════════════════════════╝
    """)
    
    print("🧠⚛️ ニューロQ - QBNN-LLM 生成AI")
    print("=" * 70)
    print(f"   ニューロン数: {num_neurons}")
    
    # ニューロQ AI 作成（ニューロン数を指定）
    # embed_dim は num_neurons / 2 程度に設定
    embed_dim = max(32, num_neurons // 2)
    
    ai = NeuroQuantumAI(
        embed_dim=embed_dim,
        hidden_dim=num_neurons,  # ニューロン数
        num_heads=4,
        num_layers=5,
        max_seq_len=10000,
        dropout=0.1,
        lambda_entangle=0.35,
    )
    
    # データ取得（ローカルデータ使用 - 高品質・安定）
    print("\n📊 学習データ準備...")
    texts = get_training_data()
    print(f"   📚 対話ペア数: {len(texts)}")
    
    # 学習（バランス版）
    ai.train(texts, epochs=60, batch_size=16, lr=0.001, seq_len=64)
    
    # テスト生成
    print("\n" + "=" * 70)
    print("🎨 対話テスト")
    print("=" * 70)
    
    questions = [
        "こんにちは",
        "あなたは誰ですか",
        "量子とは何ですか",
        "QBNNとは何ですか",
        "Hello",
        "What is AI",
    ]
    
    for question in questions:
        print(f"\n👤 User: {question}")
        response = ai.generate(question, max_length=80, temp_min=0.4, temp_max=0.8, return_full_text=False)
        print(f"🤖 ニューロQ: {response}")
    
    # チャットモード
    print("\n" + "=" * 70)
    print("💬 チャットモードを開始しますか？ (y/n)")
    print("=" * 70)
    
    try:
        answer = input().strip().lower()
        if answer == 'y':
            ai.chat()
    except:
        pass
    
    print("\n✅ ニューロQ 完了！")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='ニューロQ - QBNN-LLM 生成AI')
    parser.add_argument('--neurons', type=int, default=4096, help='ニューロン数 (デフォルト: 4096)')
    parser.add_argument('--chat', action='store_true', help='チャットモードで起動')
    args = parser.parse_args()
    
    main(num_neurons=args.neurons)
