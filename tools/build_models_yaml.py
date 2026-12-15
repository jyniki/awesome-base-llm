#!/usr/bin/env python3
"""合并 data/models/*.yaml 为 data/models.yaml。

用法：
    python3 tools/build_models_yaml.py
    python3 tools/build_models_yaml.py --markdown-table
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "data" / "models"
OUT = ROOT / "data" / "models.yaml"

REQUIRED = (
    ("slug", ("slug",)),
    ("name", ("name",)),
    ("vendor", ("vendor",)),
    ("hf_repo", ("hf_repo",)),
    ("license", ("license",)),
    ("params.total_b", ("params", "total_b")),
    ("arch.layers", ("arch", "layers")),
)


def _keep_timestamps_as_str(loader: yaml.SafeLoader, node: yaml.Node) -> str:
    return loader.construct_scalar(node)


yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    _keep_timestamps_as_str,
)


def _get(doc: dict, path: tuple[str, ...]):
    cur = doc
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def _empty(value) -> bool:
    return value is None or value == ""


def load_models() -> list[dict]:
    files = sorted(MODELS_DIR.glob("*.yaml"))
    if not files:
        raise SystemExit(f"no yaml under {MODELS_DIR}")
    models = []
    missing: list[str] = []
    for path in files:
        with path.open(encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        if not isinstance(doc, dict):
            missing.append(f"{path.name}: not a mapping")
            continue
        slug = doc.get("slug") or path.stem
        for label, path_keys in REQUIRED:
            if _empty(_get(doc, path_keys)):
                missing.append(f"{slug}: missing {label}")
        models.append(doc)
    if missing:
        print("required-field errors:", file=sys.stderr)
        for line in missing:
            print(f"  - {line}", file=sys.stderr)
        raise SystemExit(1)
    models.sort(key=lambda m: ((m.get("vendor") or ""), (m.get("slug") or "")))
    return models


def dump_models(models: list[dict]) -> None:
    payload = {"generated_from": "data/models/", "models": models}
    text = yaml.safe_dump(
        payload,
        allow_unicode=True,
        default_flow_style=False,
        sort_keys=False,
        width=120,
    )
    OUT.write_text(text, encoding="utf-8")


def _fmt_b(n) -> str:
    if n is None:
        return "—"
    if isinstance(n, (int, float)) and n >= 1000:
        t = n / 1000
        s = f"{t:.1f}".rstrip("0").rstrip(".")
        return f"{s}T"
    if isinstance(n, float) and n.is_integer():
        return f"{int(n)}B"
    return f"{n}B"


def _fmt_ctx(n) -> str:
    if n is None:
        return "—"
    if n % 1_048_576 == 0:
        return f"{n // 1_048_576}M"
    return f"{n:,}"


def _fmt_experts(arch: dict) -> str:
    if not arch.get("moe"):
        return "稠密"
    routed = arch.get("routed_experts")
    ept = arch.get("experts_per_token")
    if _empty(routed) or _empty(ept):
        return "—"
    return f"{routed} → {ept}"


def markdown_table(models: list[dict]) -> str:
    headers = [
        "模型",
        "厂商",
        "层数",
        "隐藏维",
        "注意力类型",
        "专家数 → 每 token 激活",
        "总参 → 激活",
        "上下文（原生）",
        "权重精度",
        "分片数·体积",
        "许可证",
        "gated",
        "详见",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for m in models:
        arch = m.get("arch") or {}
        params = m.get("params") or {}
        weights = m.get("weights") or {}
        shards = weights.get("shards")
        size = weights.get("size_gb")
        if _empty(shards) or _empty(size):
            shard_cell = "—"
        else:
            shard_cell = f"{shards} · {size} GB"
        gated = "是" if m.get("gated") else "否"
        slug = m["slug"]
        name = m["name"]
        row = [
            name,
            m.get("vendor") or "—",
            str(arch.get("layers") if not _empty(arch.get("layers")) else "—"),
            str(arch.get("hidden_size") if not _empty(arch.get("hidden_size")) else "—"),
            arch.get("attention_type") or "—",
            _fmt_experts(arch),
            f"{_fmt_b(params.get('total_b'))} → {_fmt_b(params.get('active_b'))}",
            _fmt_ctx(arch.get("context_native")),
            weights.get("dtype") or "—",
            shard_cell,
            m.get("license") or "—",
            gated,
            f"[{name}](./{slug}.md)",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--markdown-table",
        action="store_true",
        help="print the model-cards index table to stdout",
    )
    args = ap.parse_args()
    models = load_models()
    dump_models(models)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(models)} models)")
    if args.markdown_table:
        sys.stdout.write(markdown_table(models))


if __name__ == "__main__":
    main()
