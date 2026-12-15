#!/usr/bin/env python3
"""按 release_date 排出 18 个开源旗舰的代际序列，以及同厂商相邻两代差。

读 data/models.yaml + data/raw/<slug>/config.json。
全注意力层占比与 tools/estimate.py 的 full_attention_share / kv_estimate 同口径。
每 token FLOPs 与 KV bytes/token 来自 estimate.py（估算）。

用法：
    python3 tools/diff_models.py --format md
    python3 tools/diff_models.py --format csv
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import estimate  # noqa: E402

LICENSE_PERMISSIVE = {
    "mit",
    "apache 2.0",
    "apache-2.0",
    "apache2.0",
}
LICENSE_TERMS = (
    "glm-5.3",
    "kimi k3",
    "qwen3.8",
)
LICENSE_COMMUNITY = (
    "community",
    "nemotron",
)


def license_category(lic: str | None) -> str:
    s = (lic or "").strip().lower()
    if s in LICENSE_PERMISSIVE:
        return "宽松 Apache-MIT"
    if any(tok in s for tok in LICENSE_TERMS):
        return "带条款"
    if any(tok in s for tok in LICENSE_COMMUNITY):
        return "社区许可"
    if not s:
        return "专有"
    return "带条款"


def fmt_params(n) -> str:
    if n is None:
        return "—"
    n = float(n)
    if n >= 1000:
        t = n / 1000
        s = f"{t:.1f}".rstrip("0").rstrip(".")
        return f"{s}T"
    if abs(n - round(n)) < 1e-9:
        return f"{int(round(n))}B"
    return f"{n:g}B"


def fmt_ctx(n) -> str:
    if n is None:
        return "—"
    n = int(n)
    if n % 1_048_576 == 0:
        return f"{n // 1_048_576}M"
    if n % 1024 == 0 and n >= 1024:
        k = n // 1024
        return f"{k}K"
    return f"{n:,}"


def sparsity(total_b, active_b) -> tuple[float | None, str]:
    if not total_b or not active_b:
        return None, "—"
    ratio = float(total_b) / float(active_b)
    if abs(ratio - 1.0) < 1e-6:
        return 1.0, "1.0× 稠密"
    return ratio, f"{ratio:.1f}×"


def date_key(s: str | None) -> tuple[int, int, int]:
    raw = (s or "9999-99-99").strip()
    parts = raw.split("-")
    y = int(parts[0]) if parts and parts[0].isdigit() else 9999
    mo = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 1
    d = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 1
    return (y, mo, d)


def build_rows() -> list[dict]:
    models = estimate.load_models()
    rows = []
    for m in models:
        slug = m["slug"]
        cfg = estimate.load_config(slug)
        est = estimate.estimate_one(m)
        share = estimate.full_attention_share(cfg)
        n_full, n_denom = share["n_full"], share["n_denom"]
        if n_denom:
            frac = f"{n_full}/{n_denom}"
            pct = f"{100.0 * n_full / n_denom:.1f}%"
        else:
            frac, pct = "—", "—"
        total_b = (m.get("params") or {}).get("total_b")
        active_b = (m.get("params") or {}).get("active_b")
        spr, spr_s = sparsity(total_b, active_b)
        bpt = est.get("kv_bytes_per_token")
        rows.append(
            {
                "release_date": m.get("release_date") or "",
                "slug": slug,
                "name": m.get("name") or slug,
                "vendor": m.get("vendor") or "",
                "total_b": total_b,
                "active_b": active_b,
                "sparsity": spr,
                "sparsity_s": spr_s,
                "n_full": n_full,
                "n_denom": n_denom,
                "full_frac": frac,
                "full_pct": pct,
                "full_note": share.get("note") or "",
                "attention_type": (m.get("arch") or {}).get("attention_type") or "—",
                "context_native": (m.get("arch") or {}).get("context_native"),
                "kv_bytes_per_token": bpt,
                "infer_flops": est.get("infer_flops"),
                "infer_flops_s": estimate.fmt_flops(est.get("infer_flops")),
                "license": m.get("license") or "",
                "license_cat": license_category(m.get("license")),
                "kv_formula": est.get("formula"),
            }
        )
    rows.sort(key=lambda r: (date_key(r["release_date"]), float(r["total_b"] or 0), r["slug"]))
    return rows


def vendor_deltas(rows: list[dict]) -> list[dict]:
    by_v: dict[str, list[dict]] = {}
    for r in rows:
        by_v.setdefault(r["vendor"], []).append(r)
    out = []
    for vendor, items in by_v.items():
        if len(items) < 2:
            continue
        for a, b in zip(items, items[1:]):
            ta, tb = a["total_b"], b["total_b"]
            mult = None
            if ta and tb:
                mult = float(tb) / float(ta)
            kva, kvb = a["kv_bytes_per_token"], b["kv_bytes_per_token"]
            kv_delta = None
            if kva is not None and kvb is not None:
                kv_delta = float(kvb) - float(kva)
            ca, cb = a["context_native"], b["context_native"]
            ctx_mult = None
            if ca and cb:
                ctx_mult = float(cb) / float(ca)
            out.append(
                {
                    "vendor": vendor,
                    "from_name": a["name"],
                    "to_name": b["name"],
                    "from_date": a["release_date"],
                    "to_date": b["release_date"],
                    "from_total_b": ta,
                    "to_total_b": tb,
                    "param_mult": mult,
                    "from_kv": kva,
                    "to_kv": kvb,
                    "kv_delta": kv_delta,
                    "from_ctx": ca,
                    "to_ctx": cb,
                    "ctx_mult": ctx_mult,
                    "from_active_b": a["active_b"],
                    "to_active_b": b["active_b"],
                    "from_full": a["full_frac"],
                    "to_full": b["full_frac"],
                }
            )
    return out


def _fmt_mult(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x:.2f}×"


def _fmt_kv(x) -> str:
    if x is None:
        return estimate.UNEST
    v = float(x)
    if abs(v - round(v)) < 1e-6:
        return str(int(round(v)))
    return f"{v:.1f}"


def render_md(rows: list[dict], deltas: list[dict]) -> str:
    lines = [
        "命令：`python3 tools/diff_models.py --format md`。",
        "按 `release_date` 升序；同日按总参。全注意力占比与 `tools/estimate.py` 同口径。",
        "每 token FLOPs ≈ 2×激活参数，KV 为 BF16、batch=1，标估算。",
        "",
        "## 表 A 代际序列",
        "",
        "| 日期 | 模型 | 总参 | 激活 | 稀疏度 总/激活 | 全注意力层占比 | 注意力类型 | 原生上下文 | KV bytes/token | 每 token FLOPs | 许可证类别 |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for r in rows:
        lines.append(
            "| {date} | {name} | {tot} | {act} | {sp} | {ff} | {att} | {ctx} | {kv} | {fl} | {lic} |".format(
                date=r["release_date"],
                name=r["name"],
                tot=fmt_params(r["total_b"]),
                act=fmt_params(r["active_b"]),
                sp=r["sparsity_s"],
                ff=f"{r['full_frac']}（{r['full_pct']}）",
                att=r["attention_type"],
                ctx=fmt_ctx(r["context_native"]),
                kv=_fmt_kv(r["kv_bytes_per_token"]),
                fl=r["infer_flops_s"],
                lic=r["license_cat"],
            )
        )
    lines += [
        "",
        "全注意力口径备注：",
    ]
    for r in rows:
        lines.append(f"- **{r['name']}**：{r['full_note']}（公式 `{r.get('kv_formula')}`）")
    lines += [
        "",
        "## 表 B 按厂商的代际差",
        "",
        "同一 vendor 按表 A 顺序取相邻两代。参数倍数 = 后代总参 / 前代总参。KV 变化为 bytes/token 差值（估算）。",
        "",
        "| 厂商 | 前代 → 后代 | 日期 | 总参 | 参数倍数 | 激活 | KV 前 → 后 | KV 变化 | 上下文 前 → 后 | 上下文倍数 | 全注意 前 → 后 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for d in deltas:
        kv_s = f"{_fmt_kv(d['from_kv'])} → {_fmt_kv(d['to_kv'])}"
        kv_d = "—" if d["kv_delta"] is None else f"{d['kv_delta']:+.0f}"
        ctx_s = f"{fmt_ctx(d['from_ctx'])} → {fmt_ctx(d['to_ctx'])}"
        lines.append(
            "| {v} | {a} → {b} | {fd} → {td} | {pt} → {qt} | {pm} | {pa} → {qa} | {kv} | {kd} | {cx} | {cm} | {ff} |".format(
                v=d["vendor"],
                a=d["from_name"],
                b=d["to_name"],
                fd=d["from_date"],
                td=d["to_date"],
                pt=fmt_params(d["from_total_b"]),
                qt=fmt_params(d["to_total_b"]),
                pm=_fmt_mult(d["param_mult"]),
                pa=fmt_params(d["from_active_b"]),
                qa=fmt_params(d["to_active_b"]),
                kv=kv_s,
                kd=kv_d,
                cx=ctx_s,
                cm=_fmt_mult(d["ctx_mult"]),
                ff=f"{d['from_full']} → {d['to_full']}",
            )
        )
    lines.append("")
    return "\n".join(lines)


def render_csv(rows: list[dict], deltas: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(
        [
            "table",
            "release_date",
            "slug",
            "name",
            "vendor",
            "total_b",
            "active_b",
            "sparsity",
            "full_n",
            "full_denom",
            "full_frac",
            "full_pct",
            "attention_type",
            "context_native",
            "kv_bytes_per_token",
            "infer_flops",
            "license",
            "license_cat",
        ]
    )
    for r in rows:
        w.writerow(
            [
                "A",
                r["release_date"],
                r["slug"],
                r["name"],
                r["vendor"],
                r["total_b"],
                r["active_b"],
                "" if r["sparsity"] is None else f"{r['sparsity']:.6f}",
                r["n_full"],
                r["n_denom"],
                r["full_frac"],
                r["full_pct"],
                r["attention_type"],
                r["context_native"],
                r["kv_bytes_per_token"],
                r["infer_flops"],
                r["license"],
                r["license_cat"],
            ]
        )
    w.writerow([])
    w.writerow(
        [
            "table",
            "vendor",
            "from_name",
            "to_name",
            "from_date",
            "to_date",
            "from_total_b",
            "to_total_b",
            "param_mult",
            "from_active_b",
            "to_active_b",
            "from_kv",
            "to_kv",
            "kv_delta",
            "from_ctx",
            "to_ctx",
            "ctx_mult",
            "from_full",
            "to_full",
        ]
    )
    for d in deltas:
        w.writerow(
            [
                "B",
                d["vendor"],
                d["from_name"],
                d["to_name"],
                d["from_date"],
                d["to_date"],
                d["from_total_b"],
                d["to_total_b"],
                "" if d["param_mult"] is None else f"{d['param_mult']:.6f}",
                d["from_active_b"],
                d["to_active_b"],
                d["from_kv"],
                d["to_kv"],
                "" if d["kv_delta"] is None else f"{d['kv_delta']:.6f}",
                d["from_ctx"],
                d["to_ctx"],
                "" if d["ctx_mult"] is None else f"{d['ctx_mult']:.6f}",
                d["from_full"],
                d["to_full"],
            ]
        )
    return buf.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--format", choices=("md", "csv"), default="md")
    args = ap.parse_args()
    rows = build_rows()
    deltas = vendor_deltas(rows)
    if args.format == "md":
        sys.stdout.write(render_md(rows, deltas))
    else:
        sys.stdout.write(render_csv(rows, deltas))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
