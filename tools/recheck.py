#!/usr/bin/env python3
"""对照 Hugging Face 仓库 lastModified 与上次抓取记录。

读 data/models.yaml 的 hf_repo，请求
https://huggingface.co/api/models/<repo>（只元数据，不拉权重）。
与 data/raw/<slug>/_status.json 里的 last_modified 比较。
若没记录，本次写入 checked_at / last_modified。

用法：
    python3 tools/recheck.py
    HF_TOKEN=... python3 tools/recheck.py   # gated 仓库需要

gated 401/403 时打印提示，不中断其余仓库。
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODELS_YAML = ROOT / "data" / "models.yaml"
RAW = ROOT / "data" / "raw"

yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _get(url: str, timeout: int = 60) -> tuple[int, bytes]:
    req = urllib.request.Request(url, headers={"User-Agent": "base-llm-docs/0.1"})
    tok = os.environ.get("HF_TOKEN")
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read() if e.fp else b""
    except Exception as e:  # noqa: BLE001
        print(f"  ! {url}: {e}", file=sys.stderr)
        return 0, b""


def load_models() -> list[dict]:
    with MODELS_YAML.open(encoding="utf-8") as f:
        blob = yaml.safe_load(f)
    models = blob.get("models") if isinstance(blob, dict) else blob
    if not isinstance(models, list) or not models:
        raise SystemExit(f"no models list in {MODELS_YAML}")
    return models


def main() -> int:
    models = load_models()
    updated: list[str] = []
    first: list[str] = []
    gated: list[str] = []
    failed: list[str] = []
    unchanged = 0

    for m in models:
        slug = m.get("slug") or ""
        repo = m.get("hf_repo") or ""
        if not slug or not repo:
            continue
        url = f"https://huggingface.co/api/models/{repo}"
        code, body = _get(url)
        status_path = RAW / slug / "_status.json"
        prev: dict = {}
        if status_path.exists():
            try:
                prev = json.loads(status_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                prev = {}

        if code in {401, 403}:
            gated.append(f"{slug}\t{repo}\tHTTP {code}")
            hint = "gated，设 HF_TOKEN 后再查"
            print(f"{slug}: {repo} HTTP {code}（{hint}）")
            continue
        if code != 200:
            failed.append(f"{slug}\t{repo}\tHTTP {code}")
            print(f"{slug}: {repo} HTTP {code}")
            continue

        try:
            meta = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            failed.append(f"{slug}\t{repo}\tbad json")
            print(f"{slug}: {repo} 元数据不是 JSON")
            continue

        last = meta.get("lastModified")
        if not isinstance(last, str) or not last:
            failed.append(f"{slug}\t{repo}\tno lastModified")
            print(f"{slug}: {repo} 无 lastModified")
            continue

        recorded = prev.get("last_modified")
        prev["checked_at"] = _now()
        prev["last_modified"] = last
        if "repo" not in prev:
            prev["repo"] = repo
        if "slug" not in prev:
            prev["slug"] = slug
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(
            json.dumps(prev, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if not recorded:
            first.append(f"{slug}\t{repo}\t{last}")
            print(f"{slug}: 无上次记录，已写入 last_modified={last}")
        elif recorded != last:
            updated.append(f"{slug}\t{repo}\t{recorded} → {last}")
            print(f"{slug}: 有更新  {recorded} → {last}")
        else:
            unchanged += 1
            print(f"{slug}: 无更新  lastModified={last}")

    print()
    print(f"有更新：{len(updated)}")
    for line in updated:
        print(f"  {line}")
    print(f"首次记录：{len(first)}")
    for line in first:
        print(f"  {line}")
    print(f"无更新：{unchanged}")
    print(f"gated 401/403：{len(gated)}")
    for line in gated:
        print(f"  {line}")
    if gated:
        print("提示：gated 仓库需要环境变量 HF_TOKEN。")
    print(f"失败：{len(failed)}")
    for line in failed:
        print(f"  {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
