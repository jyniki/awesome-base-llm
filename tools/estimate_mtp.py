#!/usr/bin/env python3
"""估算 MTP（多 token 预测）层参数量。

读 data/raw/<slug>/config.json（或 params.json）与
model.safetensors.index.json.gz / consolidated.safetensors.index.json.gz
（兼容未压缩的 .json）。
只读 JSON 元数据，不下载权重。

识别规则（按 tensor 名）：
  1. 名字含 mtp / model.mtp / nextn / eh_proj / enorm / hnorm / shared_head
  2. model.layers.{i}.* 或 layers.{i}.*，且 i >= num_hidden_layers
     （主干是 0..L-1；超出的层当作 MTP 草稿层）

若 index 的 weight_map 只有文件名、没有逐张量字节数：
  - 某分片内全部是 MTP 张量时，用 api.json siblings.size 作该分片字节数
  - 否则按 config 推 shape（见下方公式），不计分片体积

公式（一层 MTP transformer，单位参数）：
  词嵌入（仅 mtp_use_dedicated_embeddings=true）
      vocab × hidden
  eh_proj / e_proj / h_proj
      hidden × hidden
  RMSNorm ×2（enorm + hnorm）
      2 × hidden
  GQA 注意力
      hidden × (heads + 2 × kv_heads) × head_dim + heads × head_dim × hidden
  MLA 注意力
      hidden×q_lora + q_lora×heads×qk_dim + hidden×(kv_lora+rope)
      + kv_lora×heads×(nope+v) + heads×v_dim×hidden
  MoE（SwiGLU 三矩阵；Nemotron relu2 两矩阵不在 MTP 候选里）
      (routed + shared) × 3 × hidden × moe_intermediate
  稠密 FFN（无 MoE 时）
      3 × hidden × dense_intermediate

  mtp_b ≈ n_mtp × (注意力 + 专家或 FFN) + eh_proj + 2×hidden + 可选嵌入
  n_mtp = num_nextn_predict_layers 或 mtp_num_hidden_layers，缺省 1

用法：
    python3 tools/estimate_mtp.py
    python3 tools/estimate_mtp.py --write-yaml
    python3 tools/estimate_mtp.py --write-yaml --dry-run
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import estimate  # noqa: E402

ROOT = TOOLS.parent
RAW = ROOT / "data" / "raw"
PER_MODEL = ROOT / "data" / "models"

yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)

INDEX_NAMES = (
    "model.safetensors.index.json.gz",
    "consolidated.safetensors.index.json.gz",
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
)

NAME_MTP_RE = re.compile(
    r"(?:^|[._])(mtp|mtp_layers|nextn|eh_proj|e_proj|h_proj|enorm|hnorm|shared_head)(?:[._]|$)",
    re.I,
)
LAYER_RE = re.compile(r"(?:^|[./])(?:language_model\.)?(?:model\.)?layers\.(\d+)\.")
VISION_MARKERS = ("vision_tower", "vision_model", "vision_encoder", "visual.", "patch_embed")


def _as_int(v, default=None):
    if isinstance(v, bool):
        return default
    if isinstance(v, (int, float)):
        return int(v)
    return default


def _read_index_text(path: Path) -> str:
    if path.suffix == ".gz" or path.name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
            return f.read()
    return path.read_text(encoding="utf-8", errors="replace")


def load_index(slug: str) -> tuple[dict | None, Path | None]:
    raw = RAW / slug
    for name in INDEX_NAMES:
        path = raw / name
        if not path.exists():
            continue
        text = _read_index_text(path)
        if text.lstrip().startswith("version https://git-lfs.github.com/"):
            continue
        try:
            return json.loads(text), path
        except json.JSONDecodeError:
            continue
    return None, None


def load_api_sizes(slug: str) -> dict[str, int]:
    path = RAW / slug / "api.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for s in meta.get("siblings") or []:
        name = s.get("rfilename")
        size = s.get("size")
        if name and size:
            out[name] = int(size)
    return out


def mtp_field(cfg: dict) -> dict:
    n = None
    for k in ("num_nextn_predict_layers", "mtp_num_hidden_layers", "num_mtp_layers"):
        if k in cfg and cfg[k] is not None:
            n = _as_int(cfg[k])
            break
    if n is None and isinstance(cfg.get('mtp'), dict):
        n = _as_int(cfg['mtp'].get('n_layers'))
    modules = _as_int(cfg.get("num_mtp_modules")) if "num_mtp_modules" in cfg else None
    dedicated = cfg.get("mtp_use_dedicated_embeddings")
    return {
        "n_mtp": n,
        "num_mtp_modules": modules,
        "dedicated_emb": bool(dedicated) if dedicated is not None else False,
        "has_field": n is not None or modules is not None or "mtp_use_dedicated_embeddings" in cfg,
    }


def is_mtp_tensor(name: str, n_layers: int) -> bool:
    if any(tok in name for tok in VISION_MARKERS):
        return False
    if NAME_MTP_RE.search(name):
        return True
    m = LAYER_RE.search(name)
    if m and n_layers:
        if int(m.group(1)) >= n_layers:
            return True
    return False


def gqa_attn_params(cfg: dict) -> int:
    hidden = _as_int(cfg.get("hidden_size"), 0) or 0
    heads = _as_int(cfg.get("num_attention_heads"), 0) or 0
    kv = _as_int(cfg.get("num_key_value_heads"), heads) or heads
    hd = _as_int(cfg.get("head_dim"))
    if not hd and hidden and heads:
        hd = hidden // heads
    if not (hidden and heads and hd):
        return 0
    return hidden * (heads + 2 * kv) * hd + heads * hd * hidden


def mla_attn_params(cfg: dict) -> int:
    hidden = _as_int(cfg.get("hidden_size"), 0) or 0
    heads = _as_int(cfg.get("num_attention_heads"), 0) or 0
    q_lora = _as_int(cfg.get("q_lora_rank"), 0) or 0
    kv_lora = _as_int(cfg.get("kv_lora_rank"), 0) or 0
    rope = _as_int(cfg.get("qk_rope_head_dim"), 0) or 0
    nope = _as_int(cfg.get("qk_nope_head_dim"), 0) or 0
    v_dim = _as_int(cfg.get("v_head_dim")) or nope or 0
    qk_dim = nope + rope
    if not (hidden and heads and kv_lora):
        return 0
    # 与模型卡 README MLA 短公式对齐；缺 q_lora 时退回无低秩 Q
    if q_lora:
        q = hidden * q_lora + q_lora * heads * qk_dim
    else:
        q = hidden * heads * qk_dim
    kv = hidden * (kv_lora + rope) + kv_lora * heads * (nope + v_dim)
    o = heads * v_dim * hidden
    return q + kv + o


def moe_params(cfg: dict) -> int:
    hidden = _as_int(cfg.get("hidden_size"), 0) or 0
    routed = (
        _as_int(cfg.get("n_routed_experts"))
        or _as_int(cfg.get("num_local_experts"))
        or _as_int(cfg.get("num_experts"))
        or 0
    )
    inter = (
        _as_int(cfg.get("moe_intermediate_size"))
        or _as_int(cfg.get("moe_intermediate"))
        or (_as_int(cfg.get("intermediate_size")) if routed else 0)
        or 0
    )
    shared = _as_int(cfg.get("n_shared_experts")) or _as_int(cfg.get("num_shared_experts")) or 0
    moe_cfg = cfg.get("moe")
    if isinstance(moe_cfg, dict):
        routed = routed or _as_int(moe_cfg.get("num_experts"), 0) or 0
        shared = shared or _as_int(moe_cfg.get("num_shared_experts"), 0) or 0
        inter = inter or _as_int(moe_cfg.get("expert_hidden_dim"), 0) or 0
    if not (hidden and inter and routed):
        return 0
    return (routed + shared) * 3 * hidden * inter


def dense_ffn_params(cfg: dict) -> int:
    hidden = _as_int(cfg.get("hidden_size"), 0) or 0
    inter = (
        _as_int(cfg.get("intermediate_size"))
        or _as_int(cfg.get("dense_intermediate_size"))
        or _as_int(cfg.get("hidden_dim"))
        or 0
    )
    if not (hidden and inter):
        return 0
    return 3 * hidden * inter


def shape_estimate(cfg: dict, n_mtp: int) -> tuple[float, list[str]]:
    notes = []
    n = n_mtp if n_mtp and n_mtp > 0 else 1
    kv_lora = cfg.get("kv_lora_rank")
    if isinstance(kv_lora, int) and kv_lora > 0:
        attn = mla_attn_params(cfg)
        notes.append(f"MLA 注意力 {attn / 1e9:.3f}B / 层")
    else:
        attn = gqa_attn_params(cfg)
        notes.append(f"GQA 注意力 {attn / 1e9:.3f}B / 层")
    moe = moe_params(cfg)
    if moe:
        ffn = moe
        notes.append(f"MoE (routed+shared)×3×h×inter {moe / 1e9:.3f}B / 层")
    else:
        ffn = dense_ffn_params(cfg)
        notes.append(f"稠密 FFN 3×h×inter {ffn / 1e9:.3f}B / 层")
    hidden = _as_int(cfg.get("hidden_size"), 0) or 0
    eh = hidden * hidden
    norms = 2 * hidden
    emb = 0
    if cfg.get("mtp_use_dedicated_embeddings"):
        vocab = _as_int(cfg.get("vocab_size"), 0) or 0
        emb = vocab * hidden
        notes.append(f"独立 MTP 嵌入 {emb / 1e9:.3f}B")
    total = n * (attn + ffn) + eh + norms + emb
    notes.append(
        f"公式：{n}×(attn+ffn) + hidden² + 2×hidden"
        + (" + vocab×hidden" if emb else "（嵌入共享，不计）")
    )
    return total / 1e9, notes


def classify_tensors(weight_map: dict, n_layers: int) -> tuple[list[str], list[str]]:
    mtp, other = [], []
    for name in weight_map:
        if is_mtp_tensor(name, n_layers):
            mtp.append(name)
        else:
            other.append(name)
    return mtp, other


def shard_bytes_if_pure(mtp_names: list[str], weight_map: dict, sizes: dict[str, int]) -> tuple[int | None, list[str]]:
    if not mtp_names or not sizes:
        return None, []
    mtp_files = {weight_map[n] for n in mtp_names if n in weight_map}
    notes = []
    total = 0
    for fn in sorted(mtp_files):
        file_tensors = [n for n, f in weight_map.items() if f == fn]
        mtp_in = [n for n in file_tensors if n in set(mtp_names)]
        if len(mtp_in) != len(file_tensors):
            notes.append(f"{fn} 混有非 MTP 张量 {len(file_tensors) - len(mtp_in)} 个，不用分片体积")
            return None, notes
        sz = sizes.get(fn)
        if sz is None:
            notes.append(f"{fn} 在 api.json 无 size")
            return None, notes
        total += sz
        notes.append(f"{fn} 整片 MTP，{sz / 1e9:.3f} GB")
    return total, notes


def estimate_one(model: dict) -> dict:
    slug = model["slug"]
    name = model.get("name") or slug
    cfg = estimate.load_config(slug)
    fields = mtp_field(cfg)
    n_layers = _as_int(cfg.get("num_hidden_layers")) or _as_int((model.get("arch") or {}).get("layers")) or 0
    index, index_path = load_index(slug)
    yaml_mtp = (model.get("params") or {}).get("mtp_b")
    yaml_official = yaml_mtp is not None and (model.get('params') or {}).get('mtp_method') == 'official'

    result = {
        "slug": slug,
        "name": name,
        "n_layers": n_layers,
        "n_mtp_field": fields["n_mtp"],
        "num_mtp_modules": fields["num_mtp_modules"],
        "has_mtp_field": fields["has_field"],
        "index": str(index_path.name) if index_path else None,
        "mtp_tensors": 0,
        "identified": False,
        "method": None,
        "mtp_b": None,
        "reason": None,
        "notes": [],
        "keep_yaml": None,
    }

    if yaml_official:
        result.update(identified=True, method='official', mtp_b=yaml_mtp, keep_yaml=yaml_mtp,
                      reason='采用官方模型卡公布的预测模块参数量')
        return result

    if cfg.get('dspark_block_size') or (cfg.get('mtp') or {}).get('dspark') or cfg.get('loop_cycles'):
        result['reason'] = '专用草稿头或循环结构缺少独立参数统计，不能按普通主干层推算'
        return result

    if fields["n_mtp"] == 0 and fields["has_field"]:
        result["identified"] = True
        result["method"] = "config_zero"
        result["mtp_b"] = 0.0
        result["reason"] = "config 写 num_nextn_predict_layers=0，无内置 MTP"
        result["keep_yaml"] = yaml_mtp
        return result

    if index is None:
        if not fields["has_field"] and yaml_mtp is None:
            result["reason"] = "无 MTP 字段且无 index，跳过"
            return result
        if not fields["has_field"]:
            result["reason"] = "无 MTP 字段、无 index，无法识别 MTP 张量"
            return result
        mtp_b, notes = shape_estimate(cfg, fields["n_mtp"] or 1)
        result["identified"] = True
        result["method"] = "shape"
        result["mtp_b"] = round(mtp_b, 2)
        result["notes"] = notes
        result["reason"] = "有 MTP 字段但缺少 safetensors index，按 shape 估算"
        return result

    weight_map = index.get("weight_map") or {}
    mtp_names, _other = classify_tensors(weight_map, n_layers)
    result["mtp_tensors"] = len(mtp_names)

    if not mtp_names:
        if fields["n_mtp"] == 0:
            result["identified"] = True
            result["method"] = "config_zero"
            result["mtp_b"] = 0.0
            result["reason"] = "index 无 MTP 张量，且 nextn=0"
            result["keep_yaml"] = yaml_mtp
            return result
        if not fields["has_field"]:
            result["reason"] = "index 无 MTP 前缀/超层号张量，config 也无 MTP 字段"
            return result
        mtp_b, notes = shape_estimate(cfg, fields["n_mtp"] or 1)
        result["method"] = "shape"
        result["identified"] = True
        result["tensors_missing"] = True
        result["mtp_b"] = round(mtp_b, 2)
        result["notes"] = notes
        extra = ""
        if fields["num_mtp_modules"] and fields["num_mtp_modules"] > 1:
            extra = f"；config 另有 num_mtp_modules={fields['num_mtp_modules']}，weight_map 未见对应张量，按 n_mtp={fields['n_mtp'] or 1} 层计"
        result["reason"] = "index 无法识别 MTP 张量，退回 shape 估算" + extra
        return result

    sizes = load_api_sizes(slug)
    shard_bytes, shard_notes = shard_bytes_if_pure(mtp_names, weight_map, sizes)
    result["notes"].extend(shard_notes)
    prefixes = sorted({re.split(r"\.\d+\.", n)[0] if re.search(r"\.\d+\.", n) else n.rsplit(".", 1)[0] for n in mtp_names[:20]})
    result["notes"].append(f"识别 {len(mtp_names)} 个张量；前缀样例 {prefixes[:8]}")

    if shard_bytes is not None:
        # 分片体积是存储字节，不是参数个数。BF16≈2 B/参，FP8≈1，MXFP4≈0.5
        dtype = str((model.get("weights") or {}).get("dtype") or "")
        bpp, bpp_note = estimate.bytes_per_param(dtype)
        params = shard_bytes / bpp
        result["identified"] = True
        result["method"] = "index_shard"
        result["mtp_b"] = round(params / 1e9, 2)
        result["notes"].append(f"分片 {shard_bytes / 1e9:.3f} GB / {bpp_note} → {result['mtp_b']}B")
        return result

    mtp_b, notes = shape_estimate(cfg, fields["n_mtp"] or 1)
    result["identified"] = True
    result["method"] = "shape"
    result["mtp_b"] = round(mtp_b, 2)
    result["notes"].extend(notes)
    result["reason"] = "已识别 MTP 张量名，index 无分层大小，按 shape 估算"
    return result


def render(rows: list[dict]) -> str:
    lines = [
        "命令：`python3 tools/estimate_mtp.py`。估算，不是官方拆分。",
        "",
        "| 模型 | 字段 n_mtp | 张量数 | 方法 | mtp_b | 说明 |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    ok, fail, skip, missing_t = [], [], [], []
    for r in rows:
        if r.get("tensors_missing"):
            missing_t.append(r)
            mb = f"{r['mtp_b']:g}B" if r["mtp_b"] is not None else "—"
        elif r["mtp_b"] is not None and r["identified"]:
            ok.append(r)
            mb = f"{r['mtp_b']:g}B"
        elif r["reason"] and "跳过" in (r["reason"] or ""):
            skip.append(r)
            mb = "—"
        else:
            fail.append(r)
            mb = "—"
        lines.append(
            "| {name} | {n} | {t} | {m} | {mb} | {why} |".format(
                name=r["name"],
                n="—" if r["n_mtp_field"] is None else r["n_mtp_field"],
                t=r["mtp_tensors"],
                m=r["method"] or "—",
                mb=mb,
                why=(r["reason"] or "；".join(r["notes"][:2]) or "—")[:80],
            )
        )
    lines += [
        "",
        f"算出：{len(ok)}；张量缺失仅 shape：{len(missing_t)}；无法识别：{len(fail)}；跳过无 MTP：{len(skip)}",
        "",
    ]
    if missing_t:
        lines.append("index 无法识别 MTP 张量、退回 shape：")
        for r in missing_t:
            lines.append(f"- **{r['name']}**（{r['slug']}）：{r['reason']}")
    if fail:
        lines.append("无法识别 MTP 张量：")
        for r in fail:
            lines.append(f"- **{r['name']}**（{r['slug']}）：{r['reason']}")
    lines.append("")
    lines.append("明细：")
    for r in rows:
        extra = "；".join(r["notes"][:6])
        lines.append(f"- **{r['name']}**：method={r['method']} mtp_b={r['mtp_b']} {extra}")
    return "\n".join(lines) + "\n"


def _fmt_mtp(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, float):
        s = f"{v:.2f}".rstrip("0").rstrip(".")
        return s
    return str(v)


def write_yaml(rows: list[dict], dry_run: bool) -> None:
    for r in rows:
        if not r["identified"] or r["mtp_b"] is None:
            continue
        path = PER_MODEL / f"{r['slug']}.yaml"
        if not path.exists():
            print(f"skip missing {path}", file=sys.stderr)
            continue
        value = r["keep_yaml"] if r["keep_yaml"] is not None else r["mtp_b"]
        print(f"{r['slug']}: mtp_b={value} (method={r['method']})", file=sys.stderr)
        if dry_run:
            continue
        text = path.read_text(encoding="utf-8")
        new, n = re.subn(r"^  mtp_b:.*$", f"  mtp_b: {_fmt_mtp(value)}", text, count=1, flags=re.M)
        if n != 1:
            raise SystemExit(f"{path.name}: failed to patch mtp_b")
        # 更新「mtp_b 未公开」类 notes
        if r["keep_yaml"] is None and r["mtp_b"]:
            note = f"mtp_b≈{r['mtp_b']}B 为估算，见 tools/estimate_mtp.py（{r['method']}）"
            new = re.sub(r'(mtp_b 未公开[^"]*)', note, new)
            new = re.sub(r'(MTP[^\n]{0,40}未公开[^\n]*)', note, new)
        path.write_text(new, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--write-yaml", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    models = estimate.load_models()
    rows = [estimate_one(m) for m in models]
    sys.stdout.write(render(rows))
    if args.write_yaml:
        write_yaml(rows, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
