#!/usr/bin/env python3
"""估算模型的权重显存、KV cache、最低 GPU 数与 FLOPs。

读 data/models.yaml + data/raw/<slug>/config.json（Mistral Large 3 读 params.json）。
默认只打印，不写回 yaml。

公式（BF16 KV，batch=1；注意力二次项未计入 FLOPs）：

  权重 GB = 总参(B) × 每参字节
      BF16=2, FP8=1, FP4/MXFP4=0.5
      MoE「FP4 专家 + FP8 其余」按 0.55 B/参近似（专家占绝对大头）

  MHA/GQA 每 token 字节 = 2 × L_full × kv_heads × head_dim × 2
      2 = K 与 V；末尾 2 = BF16 字节

  滑窗层等效（给 128K 表）= 同上 × (window / 131072)
      full 层与 sliding 层分开计；Gemma 4 全局层用 global_kv_heads × global_head_dim

  MLA 每 token 字节 = L_mla × (kv_lora_rank + qk_rope_head_dim) × 2
      缓存潜向量 c^KV 与 RoPE 键，不再存全头 K/V

  线性注意力 / Mamba / KDA 层：状态固定，按 0 计入 per-token；
      固定状态另列 GB（不随序列增长）

  CSA/HCA（DeepSeek V4）：有 compress_ratios 时，按
      GQA 维(kv_heads×head_dim) × (1/r 压缩 + window/128K 近端滑窗)
      + CSA 层 indexer key：index_head_dim × 1 B（FP8，单 key 与 index_n_heads 无关）/token
      公式名 csa_hca+indexer

  128K KV GB = kv_bytes_per_token × 131072 / 1e9

  单并发最低 GPU = ceil( (权重GB + 128K KV GB + 已知固定状态 GB) / (卡显存 × 0.9) )
      H100=80GB, H200=141GB；标「估算」，不含激活与通信缓冲

  每 token 推理 FLOPs ≈ 2 × 激活参数（矩阵乘主项；注意力二次项忽略）

  训练 FLOPs ≈ 6 × 激活参数 × 预训练 token 数
      token 数读 yaml training.pretrain_tokens_t（万亿）；缺字段则「未核实」

用法：
    python3 tools/estimate.py --format md
    python3 tools/estimate.py --format yaml
    python3 tools/estimate.py --format md --dry-run
    python3 tools/estimate.py --write-yaml --dry-run   # 预览写回，不落盘
    python3 tools/estimate.py --write-yaml             # 写 data/models/<slug>.yaml 的 inference: 段
        # 字段：kv_bytes_per_token / kv_bytes_per_token_lower（仅 MiniMax）
        #       / kv_128k_gb / fixed_state_gb / min_gpus_* / weight_gb_native / kv_formula
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS_YAML = ROOT / "data" / "models.yaml"
RAW_DIR = ROOT / "data" / "raw"
PER_MODEL_DIR = ROOT / "data" / "models"

SEQ_128K = 131_072
BF16_BYTES = 2
FP8_BYTES = 1  # DSA indexer key 官方以 FP8 缓存
H100_GB = 80.0
H200_GB = 141.0
MARGIN = 0.90  # 留 10% 余量
UNVERIFIED = "未核实"
UNEST = "未估"

# PyYAML 会把 2026-08 这类标量收成 date；与 build_models_yaml.py 一样保成字符串。
yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)


def _get(doc: dict, *keys, default=None):
    cur: Any = doc
    for key in keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def load_models() -> list[dict]:
    with MODELS_YAML.open(encoding="utf-8") as f:
        blob = yaml.safe_load(f)
    models = blob.get("models") if isinstance(blob, dict) else blob
    if not isinstance(models, list) or not models:
        raise SystemExit(f"no models list in {MODELS_YAML}")
    return models


def load_config(slug: str) -> dict:
    raw = RAW_DIR / slug
    cfg_path = raw / "config.json"
    params_path = raw / "params.json"
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif params_path.exists():
        cfg = json.loads(params_path.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"no config.json or params.json under {raw}")
    return unwrap_config(cfg)


def unwrap_config(cfg: dict) -> dict:
    """text_config / params.json 别名收成一套扁平字段。"""
    tc = cfg.get("text_config")
    if isinstance(tc, dict):
        merged = dict(tc)
        for k, v in cfg.items():
            if k == "text_config":
                continue
            if k not in merged:
                merged[k] = v
        cfg = merged
    aliases = {
        "n_layers": "num_hidden_layers",
        "n_kv_heads": "num_key_value_heads",
        "n_heads": "num_attention_heads",
        "dim": "hidden_size",
    }
    out = dict(cfg)
    for src, dst in aliases.items():
        if src in out and dst not in out:
            out[dst] = out[src]
    return out


def head_dim_of(cfg: dict, yaml_hidden: int | None, yaml_heads: int | None) -> int:
    hd = cfg.get("head_dim")
    if isinstance(hd, int) and hd > 0:
        return hd
    hidden = cfg.get("hidden_size") or yaml_hidden
    heads = cfg.get("num_attention_heads") or yaml_heads
    if hidden and heads:
        return int(hidden) // int(heads)
    raise ValueError("cannot resolve head_dim")


def bytes_per_param(dtype: str | None) -> tuple[float, str]:
    """每参字节。混合精度按 yaml weights.dtype 描述取近似。"""
    s = (dtype or "").lower()
    # MXFP4 权重（即使同时写了 MXFP8 激活）
    if "mxfp4" in s:
        return 0.5, "MXFP4 0.5 B/参（含 scale 时 HF 体积会略高）"
    # 专家 FP4 + 其余 FP8
    if "fp4" in s and "fp8" in s:
        return 0.55, "混合近似 0.55 B/参（专家 FP4≈0.5，其余 FP8≈1）"
    if "fp4" in s:
        return 0.5, "FP4 0.5 B/参"
    if "fp8" in s:
        return 1.0, "FP8 1 B/参"
    if "bf16" in s or "bfloat16" in s:
        return 2.0, "BF16 2 B/参"
    return 2.0, "精度未识别，按 BF16 2 B/参"


def gqa_bpt(n_layers: int, kv_heads: int, head_dim: int) -> float:
    """2 × L × kv_heads × head_dim × 2 bytes。"""
    if n_layers <= 0:
        return 0.0
    return 2.0 * n_layers * kv_heads * head_dim * BF16_BYTES


def mla_bpt(n_layers: int, kv_lora_rank: int, qk_rope_head_dim: int) -> float:
    """L × (kv_lora_rank + qk_rope_head_dim) × 2 bytes。"""
    if n_layers <= 0:
        return 0.0
    return n_layers * (kv_lora_rank + qk_rope_head_dim) * BF16_BYTES


def sliding_scale(window: int | None) -> float:
    if not window or window <= 0:
        return 1.0
    return min(1.0, window / SEQ_128K)


def count_layer_types(types: list) -> dict[str, int]:
    out: dict[str, int] = {}
    for t in types:
        key = str(t)
        out[key] = out.get(key, 0) + 1
    return out


def full_attention_share(cfg: dict) -> dict:
    """全注意力层数 / 分母。分支顺序与 kv_estimate 一致。

    分母：
      - Nemotron hybrid：Mamba-2 + GQA（不含纯 MoE 槽），故 6/29
      - 其余：主干 num_hidden_layers，或 layer_types / 稀疏旗标长度
    全注意：full_attention、GQA 全层、MLA（无 DSA/CSA/HCA/线性/滑窗）。
    CSA/HCA/DSA/滑窗/线性/KDA/Mamba/MSA 不计全注意。
    """
    layers = int(cfg.get("num_hidden_layers") or 0)
    layer_types = cfg.get("layer_types")
    compress_ratios = cfg.get("compress_ratios")
    linear_cfg = cfg.get("linear_attn_config")
    hybrid = cfg.get("hybrid_override_pattern")
    kv_lora = cfg.get("kv_lora_rank")
    qk_rope = cfg.get("qk_rope_head_dim")
    sparse = cfg.get("sparse_attention_config")
    pattern = cfg.get("sliding_window_pattern")

    if any(cfg.get(k) for k in ('kv_source_layer_ids', 'dsa_config', 'indexer_budget', 'loop_cycles', 'dsa', 'indexer_types')):
        cache = kv_estimate({}, cfg)
        return {'n_full': 0, 'n_denom': layers, 'formula': cache['formula'], 'note': cache['notes'][0]}

    if isinstance(compress_ratios, list) and compress_ratios:
        ratios = [int(r) for r in compress_ratios[:layers]]
        n_slide = sum(1 for r in ratios if r <= 0)
        n_csa = sum(1 for r in ratios if 0 < r <= 8)
        n_hca = sum(1 for r in ratios if r > 8)
        return {
            "n_full": 0,
            "n_denom": layers or len(ratios),
            "formula": "csa_hca+indexer",
            "note": f"{n_csa} CSA + {n_hca} HCA + {n_slide} 滑窗；压缩/滑窗均非全注意",
        }

    if isinstance(linear_cfg, dict) and linear_cfg.get("kda_layers"):
        n_kda = len(linear_cfg.get("kda_layers") or [])
        n_mla = len(linear_cfg.get("full_attn_layers") or [])
        return {
            "n_full": n_mla,
            "n_denom": n_kda + n_mla,
            "formula": "kda_mla",
            "note": f"MLA {n_mla} 层；KDA {n_kda} 层",
        }

    if isinstance(hybrid, str) and hybrid:
        n_mamba = hybrid.count("M")
        n_attn = hybrid.count("*")
        return {
            "n_full": n_attn,
            "n_denom": n_mamba + n_attn,
            "formula": "mamba_gqa",
            "note": f"GQA {n_attn} 层，Mamba-2 {n_mamba} 层；分母为序列混合层不含纯 MoE 槽",
        }

    if isinstance(layer_types, list) and layer_types:
        counts = count_layer_types(layer_types)
        n_full = counts.get("full_attention", 0)
        n_slide = counts.get("sliding_attention", 0)
        n_linear = counts.get("linear_attention", 0)
        n_dsa = counts.get("deepseek_sparse_attention", 0)
        n_denom = len(layer_types)
        if n_linear:
            return {
                "n_full": n_full,
                "n_denom": n_denom,
                "formula": "gdn_gqa",
                "note": f"GQA 全注意 {n_full} 层；Gated DeltaNet {n_linear} 层",
            }
        if n_dsa:
            return {
                "n_full": n_full,
                "n_denom": n_denom,
                "formula": "mla_dsa",
                "note": f"Gated DSA / MLA-KV {n_dsa} 层；稀疏算力不计全注意",
            }
        if n_full or n_slide:
            return {
                "n_full": n_full,
                "n_denom": n_denom,
                "formula": "gqa_sliding",
                "note": f"全注意 {n_full} 层 + 滑窗 {n_slide} 层",
            }

    if isinstance(pattern, list) and pattern:
        n_full = sum(1 for p in pattern if str(p) in {"full", "full_attention", "1", "True"})
        n_denom = len(pattern)
        return {
            "n_full": n_full,
            "n_denom": n_denom,
            "formula": "sliding_window_pattern",
            "note": f"sliding_window_pattern 全注意 {n_full}/{n_denom}",
        }

    if isinstance(kv_lora, int) and isinstance(qk_rope, int):
        return {
            "n_full": layers,
            "n_denom": layers,
            "formula": "mla",
            "note": f"MLA {layers} 层，按全注意计",
        }

    if isinstance(sparse, dict) and sparse.get("use_sparse_attention"):
        flags = sparse.get("sparse_disable_index_value")
        if isinstance(flags, list) and flags:
            n_full = sum(1 for x in flags if int(x) == 0)
            n_msa = len(flags) - n_full
            return {
                "n_full": n_full,
                "n_denom": len(flags),
                "formula": "gqa_msa",
                "note": f"全注意 GQA {n_full} 层 + MSA {n_msa} 层",
            }
        return {
            "n_full": 0,
            "n_denom": layers,
            "formula": "gqa_msa",
            "note": f"MSA 稀疏，无逐层旗标，主干 {layers} 层按非全注意",
        }

    if layers:
        return {
            "n_full": layers,
            "n_denom": layers,
            "formula": "gqa",
            "note": f"全层 GQA/MHA {layers} 层",
        }

    return {
        "n_full": 0,
        "n_denom": 0,
        "formula": "unestimated",
        "note": "注意力字段不足以分类",
    }


def _state_dtype_bytes(cfg: dict, *keys: str) -> int:
    for key in keys:
        val = cfg.get(key)
        if isinstance(val, str) and "float32" in val.lower():
            return 4
        if isinstance(val, str) and ("bfloat16" in val.lower() or "float16" in val.lower()):
            return 2
    return 4


def estimate_gdn_state_bytes(n_linear: int, cfg: dict) -> int | None:
    """Gated DeltaNet 固定状态：S 矩阵 ≈ v_heads × v_dim × k_dim；conv 短卷积。

    mamba_ssm_dtype=float32 时按 4 字节。字段不全则 None。
    """
    k_heads = cfg.get("linear_num_key_heads")
    v_heads = cfg.get("linear_num_value_heads")
    k_dim = cfg.get("linear_key_head_dim")
    v_dim = cfg.get("linear_value_head_dim")
    conv_k = cfg.get("linear_conv_kernel_dim") or 4
    if not all(isinstance(x, int) and x > 0 for x in (n_linear, k_heads, v_heads, k_dim, v_dim)):
        return None
    el = _state_dtype_bytes(cfg, "mamba_ssm_dtype")
    s_bytes = n_linear * v_heads * v_dim * k_dim * el
    conv_bytes = n_linear * conv_k * (k_heads * k_dim + v_heads * v_dim) * el
    return int(s_bytes + conv_bytes)


def estimate_kda_state_bytes(n_kda: int, cfg: dict, linear_cfg: dict) -> tuple[int | None, list[str]]:
    """KDA 固定状态：复用 GDN 的 S + 短卷积。

    优先顶层 linear_*；否则用 linear_attn_config 的 num_heads / head_dim /
    short_conv_kernel_size。无独立 state 秩时按 head_dim 满秩（use_full_rank_gate）。
    """
    missing: list[str] = []
    k_heads = cfg.get("linear_num_key_heads")
    v_heads = cfg.get("linear_num_value_heads")
    k_dim = cfg.get("linear_key_head_dim")
    v_dim = cfg.get("linear_value_head_dim")
    conv_k = cfg.get("linear_conv_kernel_dim")
    if not all(isinstance(x, int) and x > 0 for x in (k_heads, v_heads, k_dim, v_dim)):
        heads = linear_cfg.get("num_heads")
        hd = linear_cfg.get("head_dim")
        if isinstance(heads, int) and heads > 0 and isinstance(hd, int) and hd > 0:
            k_heads = v_heads = heads
            k_dim = v_dim = hd
        else:
            if not isinstance(heads, int) or heads <= 0:
                missing.append("linear_attn_config.num_heads")
            if not isinstance(hd, int) or hd <= 0:
                missing.append("linear_attn_config.head_dim")
            if not isinstance(cfg.get("linear_num_key_heads"), int):
                missing.append("linear_num_key_heads")
            if not isinstance(cfg.get("linear_num_value_heads"), int):
                missing.append("linear_num_value_heads")
            if not isinstance(cfg.get("linear_key_head_dim"), int):
                missing.append("linear_key_head_dim")
            if not isinstance(cfg.get("linear_value_head_dim"), int):
                missing.append("linear_value_head_dim")
            return None, missing
    if not isinstance(conv_k, int) or conv_k <= 0:
        conv_k = linear_cfg.get("short_conv_kernel_size") or 4
    if not isinstance(n_kda, int) or n_kda <= 0:
        return None, ["kda_layers"]
    fake = {
        "linear_num_key_heads": k_heads,
        "linear_num_value_heads": v_heads,
        "linear_key_head_dim": k_dim,
        "linear_value_head_dim": v_dim,
        "linear_conv_kernel_dim": conv_k,
        "mamba_ssm_dtype": "float32",
    }
    state = estimate_gdn_state_bytes(n_kda, fake)
    return state, missing


def estimate_mamba2_state_bytes(n_mamba: int, cfg: dict) -> tuple[int | None, list[str]]:
    """Mamba-2：SSM 状态 n_heads × head_dim × d_state；conv 含 n_groups 通道。"""
    missing: list[str] = []
    heads = cfg.get("mamba_num_heads")
    hd = cfg.get("mamba_head_dim")
    d_state = cfg.get("ssm_state_size") or cfg.get("mamba_d_state") or cfg.get("d_state")
    conv_k = cfg.get("conv_kernel") or cfg.get("mamba_d_conv") or cfg.get("d_conv")
    n_groups = cfg.get("n_groups")
    if not isinstance(heads, int) or heads <= 0:
        missing.append("mamba_num_heads")
    if not isinstance(hd, int) or hd <= 0:
        missing.append("mamba_head_dim")
    if not isinstance(d_state, int) or d_state <= 0:
        missing.append("ssm_state_size|mamba_d_state")
    if not isinstance(n_mamba, int) or n_mamba <= 0:
        missing.append("hybrid_override_pattern M 计数")
    if missing:
        return None, missing
    el = _state_dtype_bytes(cfg, "mamba_ssm_cache_dtype", "mamba_ssm_dtype")
    ssm = n_mamba * heads * hd * d_state * el
    if not isinstance(conv_k, int) or conv_k <= 0:
        conv_k = 4
    conv_dim = heads * hd
    if isinstance(n_groups, int) and n_groups > 0:
        conv_dim += 2 * n_groups * d_state
    conv = n_mamba * conv_k * conv_dim * el
    return int(ssm + conv), missing


def indexer_bpt(n_layers: int, cfg: dict) -> tuple[float | None, list[str]]:
    """CSA 层 Lightning indexer 缓存。

    DSA（DeepSeek-V3.2 论文 §2.1）里 indexer 的 query 有 index_n_heads 个头，
    但每个 token 只存一条 key 向量 k^I ∈ R^{index_head_dim}，官方以 FP8 缓存。
    所以每层每 token = index_head_dim × 1 B，与 index_n_heads 无关。
    """
    missing: list[str] = []
    hd = cfg.get("index_head_dim")
    if not isinstance(hd, int) or hd <= 0:
        missing.append("index_head_dim")
    if missing or n_layers <= 0:
        return None, missing
    return float(n_layers * hd * FP8_BYTES), missing


def kv_estimate(model: dict, cfg: dict) -> dict:
    """按注意力类型分公式。读不出的字段标 未估。"""
    arch = model.get("arch") or {}
    yaml_layers = arch.get("layers")
    layers = int(cfg.get("num_hidden_layers") or yaml_layers or 0)
    kv_heads = int(cfg.get("num_key_value_heads") or arch.get("kv_heads") or 0)
    heads = int(cfg.get("num_attention_heads") or arch.get("attention_heads") or 0)
    hidden = int(cfg.get("hidden_size") or arch.get("hidden_size") or 0)
    head_dim = head_dim_of(cfg, hidden, heads)
    window = cfg.get("sliding_window")
    if window is None:
        window = 0
    layer_types = cfg.get("layer_types")
    compress_ratios = cfg.get("compress_ratios")
    kv_lora = cfg.get("kv_lora_rank")
    qk_rope = cfg.get("qk_rope_head_dim")
    linear_cfg = cfg.get("linear_attn_config")
    hybrid = cfg.get("hybrid_override_pattern")
    notes: list[str] = []
    state_note = None
    formula = "gqa"

    if cfg.get('loop_cycles'):
        return dict(kv_bytes_per_token=None, formula='loop_indexed', state_bytes=None,
                    state_note=UNEST, notes=['循环段使用索引注意力；跨轮 KV 保留策略未核实，不按物理层或展开层简单相乘。'])

    if cfg.get('kv_source_layer_ids'):
        sources = cfg['kv_source_layer_ids']
        slots = sum(1 / compress_ratios[i] for i in sources)
        global_bpt = slots * (head_dim + cfg['index_head_dim']) * BF16_BYTES
        local_bpt = layers * head_dim * BF16_BYTES * sliding_scale(window)
        return dict(kv_bytes_per_token=global_bpt + local_bpt, formula='csa2_shared', state_bytes=None,
                    state_note=None, notes=[f'CSA2 的 {len(sources)} 个源层保存全局潜向量与索引键，按 BF16 折算；另计各层近端滑窗。'])

    if cfg.get('dsa') and cfg.get('kv_sharing'):
        sources = set(cfg['kv_sharing']['source_layers_str'].split(','))
        indexers = cfg['dsa']['sharing'].split(',').count('full')
        bpt = mla_bpt(len(sources), kv_lora, qk_rope) + indexers * cfg['dsa']['head_dim'] * FP8_BYTES
        return dict(kv_bytes_per_token=bpt, formula='mla_dsa_shared', state_bytes=None, state_note=None,
                    notes=[f'{len(sources)} 组独立 MLA KV 按 BF16，{indexers} 个独立索引键按 FP8，忽略量化比例因子。'])

    # --- DeepSeek V4 CSA/HCA ---
    if isinstance(compress_ratios, list) and compress_ratios:
        formula = "csa_hca+indexer"
        # MTP 层有时多写一条 compress_ratio；KV 只计主干 num_hidden_layers。
        ratios = [int(r) for r in compress_ratios[:layers]]
        win = int(window or 128)
        layer_full = gqa_bpt(1, kv_heads or 1, head_dim)
        bpt = 0.0
        n_slide = n_csa = n_hca = 0
        for r in ratios:
            if r <= 0:
                n_slide += 1
                bpt += layer_full * sliding_scale(win)
            else:
                if r <= 8:
                    n_csa += 1
                else:
                    n_hca += 1
                bpt += layer_full / r
                bpt += layer_full * sliding_scale(win)
        idx_bpt, idx_missing = indexer_bpt(n_csa, cfg)
        topk = cfg.get("index_topk")
        topk_note = f"，index_topk={topk} 只影响算力" if isinstance(topk, int) else ""
        if idx_bpt is None:
            formula = "csa_hca_approx"
            notes.append(
                f"CSA/HCA 估算：{n_csa} CSA + {n_hca} HCA 按 1/compress_ratio 折算，"
                f"{n_slide} 滑窗 + 近端窗 {win}；indexer 缺字段 {', '.join(idx_missing) or '未知'}"
            )
        else:
            bpt += idx_bpt
            notes.append(
                f"CSA/HCA 估算：{n_csa} CSA + {n_hca} HCA 按 1/compress_ratio 折算，"
                f"{n_slide} 滑窗 + 近端窗 {win}；CSA indexer "
                f"{cfg.get('index_head_dim')}×1 B FP8×{n_csa} 层="
                f"{idx_bpt:.0f} B/token{topk_note}"
            )
        return {
            "kv_bytes_per_token": bpt,
            "formula": formula,
            "state_bytes": None,
            "state_note": None,
            "notes": notes,
        }

    # --- Kimi K3：KDA + Gated MLA ---
    if isinstance(linear_cfg, dict) and linear_cfg.get("kda_layers"):
        formula = "kda_mla"
        kda_layers = linear_cfg.get("kda_layers") or []
        mla_layers = linear_cfg.get("full_attn_layers") or []
        n_kda = len(kda_layers)
        n_mla = len(mla_layers)
        if not isinstance(kv_lora, int) or not isinstance(qk_rope, int):
            notes.append("KDA+MLA：kv_lora_rank / qk_rope_head_dim 读不出，MLA 段未估")
            return {
                "kv_bytes_per_token": None,
                "formula": formula,
                "state_bytes": None,
                "state_note": UNEST,
                "notes": notes,
            }
        bpt = mla_bpt(n_mla, kv_lora, qk_rope)  # KDA 层 per-token = 0
        state, miss = estimate_kda_state_bytes(n_kda, cfg, linear_cfg)
        if cfg.get('dsa_config'):
            dsa = cfg['dsa_config']
            bpt += len(dsa['dsa_layers']) * dsa['index_head_dim'] * FP8_BYTES
            formula = 'kda_dsa+indexer'
            notes.append(f'KDA {n_kda} 层；Gated DSA {n_mla} 层按 MLA 全长预留，每层另计 FP8 索引键。')
        else:
            notes.append(f"MLA {n_mla} 层；KDA {n_kda} 层 per-token=0")
        if state is None:
            notes.append(
                "KDA 固定状态未估，缺字段：" + ("、".join(miss) if miss else "未知")
            )
        else:
            lc = linear_cfg
            notes.append(
                f"KDA 状态按 GDN 公式：{n_kda}×num_heads×head_dim×head_dim×4 "
                f"+ conv（kernel={lc.get('short_conv_kernel_size') or 4}），"
                f"满秩（use_full_rank_gate={lc.get('use_full_rank_gate')}）"
            )
        return {
            "kv_bytes_per_token": bpt,
            "formula": formula,
            "state_bytes": state,
            "state_note": None if state is not None else UNEST,
            "notes": notes,
        }

    # --- Nemotron Mamba-2 + GQA ---
    if isinstance(hybrid, str) and hybrid:
        formula = "mamba_gqa"
        n_mamba = hybrid.count("M")
        n_attn = hybrid.count("*")
        bpt = gqa_bpt(n_attn, kv_heads, head_dim)
        state, miss = estimate_mamba2_state_bytes(n_mamba, cfg)
        notes.append(f"hybrid_override_pattern：GQA {n_attn} 层，Mamba-2 {n_mamba} 层 per-token=0")
        if state is None:
            notes.append(
                "Mamba-2 状态未估，缺字段：" + ("、".join(miss) if miss else "未知")
            )
        else:
            d_state = cfg.get("ssm_state_size") or cfg.get("mamba_d_state")
            conv_k = cfg.get("conv_kernel") or 4
            n_groups = cfg.get("n_groups")
            notes.append(
                f"Mamba-2 状态：{n_mamba}×mamba_num_heads×mamba_head_dim×ssm_state_size×4"
                f"（{cfg.get('mamba_num_heads')}×{cfg.get('mamba_head_dim')}×{d_state}）"
                f" + conv_kernel={conv_k}"
                + (f"、n_groups={n_groups}" if isinstance(n_groups, int) else "")
            )
        return {
            "kv_bytes_per_token": bpt,
            "formula": formula,
            "state_bytes": state,
            "state_note": None if state is not None else UNEST,
            "notes": notes,
        }

    # --- layer_types：滑窗 / 线性 / 稀疏 MLA ---
    if isinstance(layer_types, list) and layer_types:
        counts = count_layer_types(layer_types)
        n_full = counts.get("full_attention", 0)
        n_slide = counts.get("sliding_attention", 0)
        n_linear = counts.get("linear_attention", 0)
        n_dsa = counts.get("deepseek_sparse_attention", 0)

        if n_linear:
            formula = "gdn_gqa"
            bpt = gqa_bpt(n_full, kv_heads, head_dim)
            state = estimate_gdn_state_bytes(n_linear, cfg)
            if cfg.get('indexer_budget'):
                bpt += n_full * cfg['indexer_head_dim'] * cfg['indexer_kv_heads'] * BF16_BYTES / cfg['indexer_compress_ratio']
                formula = 'gdn_qsa+indexer'
                notes.append(f'QSA {n_full} 层按全长 GQA 和分块 BF16 索引键计算，Gated DeltaNet {n_linear} 层单列状态。')
            else:
                notes.append(f"GQA 全注意 {n_full} 层；Gated DeltaNet {n_linear} 层 per-token=0")
            if state is None:
                notes.append("线性层固定状态字段不全，状态未估")
            else:
                notes.append(f"线性状态估算 {state / 1e6:.1f} MB（fp32 S + 短卷积）")
            return {
                "kv_bytes_per_token": bpt,
                "formula": formula,
                "state_bytes": state,
                "state_note": None if state is not None else UNEST,
                "notes": notes,
            }

        if n_dsa and isinstance(kv_lora, int) and isinstance(qk_rope, int):
            formula = "mla_dsa"
            bpt = mla_bpt(n_dsa, kv_lora, qk_rope)
            notes.append(f"Gated DSA / MLA-KV {n_dsa} 层；稀疏是算力，KV 按 MLA 计")
            idx_bpt, _ = indexer_bpt(n_dsa, cfg)
            if idx_bpt:
                bpt += idx_bpt
                formula = "mla_dsa+indexer"
                notes.append(f"DSA indexer key {cfg.get('index_head_dim')}×1 B FP8×{n_dsa} 层={idx_bpt:.0f} B/token")
            return {
                "kv_bytes_per_token": bpt,
                "formula": formula,
                "state_bytes": None,
                "state_note": state_note,
                "notes": notes,
            }

        if n_full or n_slide:
            formula = "gqa_sliding"
            global_kv = cfg.get("num_global_key_value_heads")
            global_hd = cfg.get("global_head_dim")
            win = int(window or 0)
            if isinstance(global_kv, int) and isinstance(global_hd, int):
                # Gemma 4：局部头 / 全局头尺寸不同
                bpt = gqa_bpt(n_full, global_kv, global_hd)
                bpt += gqa_bpt(n_slide, kv_heads, head_dim) * sliding_scale(win)
                notes.append(
                    f"Gemma 式 unified-KV：全局 {n_full} 层 {global_kv}×{global_hd}，"
                    f"滑窗 {n_slide} 层 {kv_heads}×{head_dim} 窗 {win}"
                )
            else:
                bpt = gqa_bpt(n_full, kv_heads, head_dim)
                bpt += gqa_bpt(n_slide, kv_heads, head_dim) * sliding_scale(win)
                notes.append(f"全注意 {n_full} 层 + 滑窗 {n_slide} 层 窗 {win}")
            return {
                "kv_bytes_per_token": bpt,
                "formula": formula,
                "state_bytes": None,
                "state_note": state_note,
                "notes": notes,
            }

    # --- 全层 MLA（GLM-5.3 / Mistral Large 3 / Hy4 无 layer_types 时）---
    if isinstance(kv_lora, int) and isinstance(qk_rope, int):
        formula = "mla"
        bpt = mla_bpt(layers, kv_lora, qk_rope)
        notes.append(f"MLA {layers} 层 kv_lora_rank={kv_lora} qk_rope_head_dim={qk_rope}")
        # GLM-5.3 等：config 无 layer_types 但带 DSA indexer 字段，indexer key 同样要缓存
        idx_bpt, _ = indexer_bpt(layers, cfg)
        if idx_bpt:
            bpt += idx_bpt
            formula = "mla_dsa+indexer"
            notes.append(f"DSA indexer key {cfg.get('index_head_dim')}×1 B FP8×{layers} 层={idx_bpt:.0f} B/token")
        return {
            "kv_bytes_per_token": bpt,
            "formula": formula,
            "state_bytes": None,
            "state_note": state_note,
            "notes": notes,
        }

    # --- MiniMax M3：MSA 是块稀疏算力，config 仍是 GQA KV 维 ---
    sparse = cfg.get("sparse_attention_config")
    if isinstance(sparse, dict) and sparse.get("use_sparse_attention"):
        formula = "gqa_msa"
        bpt = gqa_bpt(layers, kv_heads, head_dim)
        topk_blocks = sparse.get("sparse_topk_blocks")
        block = sparse.get("sparse_block_size")
        flags = sparse.get("sparse_disable_index_value")
        n_full = n_msa = 0
        if isinstance(flags, list) and flags:
            n_full = sum(1 for x in flags if int(x) == 0)
            n_msa = len(flags) - n_full
        else:
            n_msa = layers
        selected_bytes = None
        if (
            isinstance(topk_blocks, int)
            and topk_blocks > 0
            and isinstance(block, int)
            and block > 0
        ):
            selected = min(SEQ_128K, topk_blocks * block)
            layer_bpt = gqa_bpt(1, kv_heads, head_dim)
            selected_bytes = layer_bpt * (n_full * SEQ_128K + n_msa * selected)
            notes.append(
                f"128K 单步选中的主 KV 约 {selected_bytes / 1e9:.3f} GB，未计局部块和索引。"
                f"全注意 {n_full} 层读取全部历史，MSA {n_msa} 层各选 {selected} 个位置；容量按全长保留。"
            )
        else:
            notes.append(
                f"MSA 稀疏算力（topk_blocks={topk_blocks} block={block}），"
                f"KV 按 {layers} 层 GQA 全长计；选块预算未知"
            )
        return {
            "kv_bytes_per_token": bpt,
            "selected_kv_bytes_128k": selected_bytes,
            "formula": formula,
            "state_bytes": None,
            "state_note": None,
            "notes": notes,
        }

    # --- 默认全层 GQA/MHA ---
    if layers and kv_heads and head_dim:
        formula = "gqa"
        bpt = gqa_bpt(layers, kv_heads, head_dim)
        notes.append(f"全层 GQA/MHA {layers} 层 {kv_heads} KV 头 × {head_dim}")
        return {
            "kv_bytes_per_token": bpt,
            "formula": formula,
            "state_bytes": None,
            "state_note": state_note,
            "notes": notes,
        }

    notes.append("注意力字段不足以套公式")
    return {
        "kv_bytes_per_token": None,
        "formula": "unestimated",
        "state_bytes": None,
        "state_note": UNEST,
        "notes": notes,
    }


def min_gpus(weight_gb: float, kv_gb: float | None, card_gb: float) -> int | None:
    if kv_gb is None:
        return None
    usable = card_gb * MARGIN
    need = weight_gb + kv_gb
    if usable <= 0:
        return None
    return max(1, math.ceil(need / usable))


def fmt_flops(n: float | None) -> str:
    if n is None:
        return UNVERIFIED
    if n >= 1e21:
        return f"{n / 1e21:.2f} ZFLOPs"
    if n >= 1e18:
        return f"{n / 1e18:.2f} EFLOPs"
    if n >= 1e12:
        return f"{n / 1e12:.2f} TFLOPs"
    if n >= 1e9:
        return f"{n / 1e9:.2f} GFLOPs"
    return f"{n:.3g}"


def fmt_num(x: float | None, digits: int = 2) -> str:
    if x is None:
        return UNEST
    if abs(x - round(x)) < 1e-9 and digits == 0:
        return str(int(round(x)))
    return f"{x:.{digits}f}"


def estimate_one(model: dict) -> dict:
    slug = model["slug"]
    name = model.get("name") or slug
    cfg = load_config(slug)
    total_b = float(_get(model, "params", "total_b") or 0)
    active_b = float(_get(model, "params", "active_b") or 0)
    dtype = _get(model, "weights", "dtype") or ""
    hf_gb = _get(model, "weights", "size_gb")
    bpp, bpp_note = bytes_per_param(str(dtype))
    weight_gb = total_b * bpp  # total_b 已是十亿；× 字节 = GB（1e9）
    if _get(model, 'weights', 'estimate_basis') == 'shards':
        weight_gb = float(hf_gb)
        bpp_note = '权重按全部分片大小近似，含量化元数据和附加模块。'

    kv = kv_estimate(model, cfg)
    bpt = kv["kv_bytes_per_token"]
    bpt_lower = kv.get("kv_bytes_per_token_lower")
    kv_gb = None if bpt is None else bpt * SEQ_128K / 1e9
    state_bytes = kv.get("state_bytes")
    fixed_state_gb = None if state_bytes is None else state_bytes / 1e9

    infer_flops = 2.0 * active_b * 1e9 if active_b and not cfg.get('loop_cycles') else None
    tokens_t = _get(model, "training", "pretrain_tokens_t")
    if tokens_t is None:
        train_flops = None
        train_note = UNVERIFIED
    else:
        train_flops = 6.0 * active_b * 1e9 * float(tokens_t) * 1e12
        train_note = f"6×{active_b}B×{tokens_t}T"

    cache_gb = None if kv_gb is None else kv_gb + (fixed_state_gb or 0.0)
    h100 = min_gpus(weight_gb, cache_gb, H100_GB)
    h200 = min_gpus(weight_gb, cache_gb, H200_GB)

    notes = [bpp_note] + list(kv.get("notes") or [])
    if kv.get("state_note") == UNEST and kv.get("formula") in {"gdn_gqa", "kda_mla", "mamba_gqa"}:
        notes.append("固定状态尚未估算，卡数仅是忽略该项时的容量下限。")

    return {
        "slug": slug,
        "name": name,
        "weight_gb_native": weight_gb,
        "weight_gb_hf": hf_gb,
        "bytes_per_param": bpp,
        "dtype": dtype,
        "kv_bytes_per_token": None if bpt is None else round(bpt, 1),
        "kv_bytes_per_token_lower": None if bpt_lower is None else round(bpt_lower, 1),
        "kv_128k_gb": None if kv_gb is None else kv_gb,
        "fixed_state_gb": None if fixed_state_gb is None else fixed_state_gb,
        "min_gpus_h100_128k": h100,
        "min_gpus_h200_128k": h200,
        "infer_flops": infer_flops,
        "train_flops": train_flops,
        "train_note": train_note,
        "formula": kv.get("formula"),
        "state_bytes": kv.get("state_bytes"),
        "state_note": kv.get("state_note"),
        "notes": notes,
        "kv_unestimated": bpt is None,
    }


def to_yaml_row(row: dict) -> dict:
    def nfloat(x, nd=4):
        if x is None:
            return None
        return round(float(x), nd)

    return {
        "slug": row["slug"],
        "name": row["name"],
        "weight_gb_native": nfloat(row["weight_gb_native"], 2),
        "weight_gb_hf": row["weight_gb_hf"],
        "kv_bytes_per_token": row["kv_bytes_per_token"],
        "kv_bytes_per_token_lower": row.get("kv_bytes_per_token_lower"),
        "kv_128k_gb": nfloat(row["kv_128k_gb"], 4),
        "fixed_state_gb": nfloat(row.get("fixed_state_gb"), 4),
        "min_gpus_h100_128k": row["min_gpus_h100_128k"],
        "min_gpus_h200_128k": row["min_gpus_h200_128k"],
        "infer_flops": row["infer_flops"],
        "train_flops": row["train_flops"] if row["train_flops"] is not None else UNVERIFIED,
        "formula": row["formula"],
        "linear_or_ssm_state": (
            f"{row['state_bytes'] / 1e6:.1f} MB"
            if row["state_bytes"] is not None
            else (UNEST if row["formula"] in {"gdn_gqa", "kda_mla", "mamba_gqa"} else "无")
        ),
        "notes": row["notes"],
    }


def render_md(rows: list[dict]) -> str:
    lines = [
        "估算。命令：`python3 tools/estimate.py --format md`。",
        "前提：batch=1，BF16 KV，128K=131072 token，权重按 `weights.dtype` 估算，`estimate_basis: shards` 时按分片合计，"
        "最低卡数 = ceil((权重+128K KV+已知固定状态)/(卡显存×0.9))。未计入激活与通信缓冲。",
        "128K 是对照长度。OLMo 3 32B 和 Phi-4 的原生上限分别为 64K 和 16K。",
        "每 token FLOPs ≈ 2×激活参数（注意力二次项忽略）。训练 FLOPs 缺 `training.pretrain_tokens_t` 时为未核实。",
        "固定状态 GB 是线性/KDA/Mamba 不随序列增长的部分。MiniMax 按完整历史计，单步选中量见备注。",
        "",
        "| 模型 | 权重估算 GB | HF 文件合计 GB | KV B/token | 固定状态 GB | 128K KV GB | H100 卡 | H200 卡 | token FLOPs | 训练 FLOPs | 公式 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for r in rows:
        bpt_u = r["kv_bytes_per_token"]
        bpt_l = r.get("kv_bytes_per_token_lower")
        if bpt_u is None:
            bpt = UNEST
        elif bpt_l is not None:
            bpt = f"{bpt_u:.0f} / {bpt_l:.0f}"
        else:
            bpt = f"{bpt_u:.0f}"
        kv_u = r["kv_128k_gb"]
        if kv_u is None:
            kv_gb = UNEST
        elif bpt_l is not None:
            kv_gb = f"{kv_u:.2f} / {bpt_l * SEQ_128K / 1e9:.2f}"
        else:
            kv_gb = f"{kv_u:.2f}"
        st = r.get("fixed_state_gb")
        if st is None:
            if r["formula"] in {"gdn_gqa", "kda_mla", "mamba_gqa"}:
                st_s = UNEST
            else:
                st_s = "—"
        else:
            st_s = f"{st:.4f}" if st < 0.01 else f"{st:.3f}"
        h100 = UNEST if r["min_gpus_h100_128k"] is None else str(r["min_gpus_h100_128k"])
        h200 = UNEST if r["min_gpus_h200_128k"] is None else str(r["min_gpus_h200_128k"])
        hf = "—" if r["weight_gb_hf"] is None else f"{float(r['weight_gb_hf']):.1f}"
        lines.append(
            "| {name} | {w:.1f} | {hf} | {bpt} | {st} | {kv} | {h100} | {h200} | {inf} | {tr} | {fm} |".format(
                name=r["name"],
                w=r["weight_gb_native"],
                hf=hf,
                bpt=bpt,
                st=st_s,
                kv=kv_gb,
                h100=h100,
                h200=h200,
                inf=fmt_flops(r["infer_flops"]),
                tr=UNVERIFIED if r["train_flops"] is None else fmt_flops(r["train_flops"]),
                fm=r["formula"],
            )
        )
    lines.append("")
    lines.append("备注：")
    for r in rows:
        extra = "；".join(note.rstrip('。') for note in r["notes"])
        lines.append(f"- **{r['name']}**（{r['slug']}）：{extra}")
    return "\n".join(lines) + "\n"


ESTIMATE_INFER_KEYS = (
    "kv_bytes_per_token",
    "kv_bytes_per_token_lower",
    "kv_128k_gb",
    "fixed_state_gb",
    "min_gpus_h100_128k",
    "min_gpus_h200_128k",
    "weight_gb_native",
    "kv_formula",
)


def _fmt_infer_val(key: str, value) -> str:
    if value is None:
        return "null"
    if key in {"min_gpus_h100_128k", "min_gpus_h200_128k"}:
        return str(int(value))
    if key == "kv_bytes_per_token" or key == "kv_bytes_per_token_lower":
        v = float(value)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.1f}"
    if key == "kv_128k_gb" or key == "fixed_state_gb":
        return f"{round(float(value), 4):.4f}"
    if key == "weight_gb_native":
        return f"{round(float(value), 2):.2f}"
    return str(value)


def write_yaml(rows: list[dict], dry_run: bool) -> None:
    """把六字段写回 data/models/<slug>.yaml 的 inference: 段，不重排原文件。"""
    for r in rows:
        path = PER_MODEL_DIR / f"{r['slug']}.yaml"
        if not path.exists():
            print(f"skip missing {path}", file=sys.stderr)
            continue
        patch = {
            "kv_bytes_per_token": r["kv_bytes_per_token"],
            "kv_bytes_per_token_lower": r.get("kv_bytes_per_token_lower"),
            "kv_128k_gb": None if r["kv_128k_gb"] is None else round(float(r["kv_128k_gb"]), 4),
            "fixed_state_gb": None if r.get("fixed_state_gb") is None else round(float(r["fixed_state_gb"]), 4),
            "min_gpus_h100_128k": r["min_gpus_h100_128k"],
            "min_gpus_h200_128k": r["min_gpus_h200_128k"],
            "weight_gb_native": round(float(r["weight_gb_native"]), 2),
            "kv_formula": r["formula"],
        }
        print(f"{r['slug']}: {patch}", file=sys.stderr)
        if dry_run:
            continue
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        out: list[str] = []
        inserted = False
        keys = list(ESTIMATE_INFER_KEYS)
        if patch.get("kv_bytes_per_token_lower") is None:
            keys = [k for k in keys if k != "kv_bytes_per_token_lower"]
        for line in lines:
            m = re.match(r"^  ([a-z0-9_]+):", line)
            if m and m.group(1) in ESTIMATE_INFER_KEYS:
                continue
            if not inserted and line.startswith("training:"):
                for k in keys:
                    out.append(f"  {k}: {_fmt_infer_val(k, patch[k])}\n")
                inserted = True
            out.append(line)
        if not inserted:
            raise SystemExit(f"{path.name}: no training: block to insert inference fields before")
        path.write_text("".join(out), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__,
    )
    parser.add_argument(
        "--format",
        choices=("md", "yaml"),
        default="md",
        help="stdout 格式：Markdown 表或 YAML",
    )
    parser.add_argument(
        "--write-yaml",
        action="store_true",
        help="把 kv_bytes_per_token / kv_bytes_per_token_lower / kv_128k_gb / fixed_state_gb / min_gpus_* / weight_gb_native / kv_formula 写回 data/models/<slug>.yaml",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="与 --write-yaml 联用时只打印将写入的字段，不改文件",
    )
    args = parser.parse_args()

    models = load_models()
    rows = [estimate_one(m) for m in models]

    if args.format == "md":
        sys.stdout.write(render_md(rows))
    else:
        yaml.safe_dump(
            [to_yaml_row(r) for r in rows],
            sys.stdout,
            allow_unicode=True,
            sort_keys=False,
        )

    if args.write_yaml:
        write_yaml(rows, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
