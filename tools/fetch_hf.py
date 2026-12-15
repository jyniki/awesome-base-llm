#!/usr/bin/env python3
"""拉取 Hugging Face 仓库的 config.json、README、文件清单与权重索引 JSON，落到 data/raw/<slug>/。

只拉元数据，不拉 .safetensors / .gguf / .bin 权重。
权重索引 JSON 直接写成 `*.safetensors.index.json.gz`。

用法：
    python3 tools/fetch_hf.py deepseek-ai/DeepSeek-V4-Pro [--slug deepseek-v4-pro]
    python3 tools/fetch_hf.py --from-yaml --mtp --only-index
    python3 tools/fetch_hf.py --from-yaml --slugs deepseek-v4-pro,qwen3.8-2.4t-a95b --only-index

gated 仓库（如 meta-llama/*）没有 token 会 401，改从对应 unsloth 镜像拉。
可选环境变量 HF_TOKEN。
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
MODELS_YAML = ROOT / "data" / "models.yaml"

yaml.SafeLoader.add_constructor(
    "tag:yaml.org,2002:timestamp",
    lambda loader, node: loader.construct_scalar(node),
)

META_FILES = (
    "config.json",
    "params.json",
    "README.md",
    "LICENSE",
    "generation_config.json",
    "tokenizer_config.json",
)
INDEX_FILES = (
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
)
WEIGHT_SUFFIXES = (".safetensors", ".gguf", ".bin")

UNSLOTH_OVERRIDE = {
    "meta-llama/Llama-4-Maverick-17B-128E-Instruct": "unsloth/Llama-4-Maverick-17B-128E-Instruct",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct": "unsloth/Llama-4-Scout-17B-16E-Instruct",
}


def _get(url: str, timeout: int = 120) -> tuple[int, bytes]:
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


def _unsloth_repo(repo: str) -> str:
    if repo in UNSLOTH_OVERRIDE:
        return UNSLOTH_OVERRIDE[repo]
    name = repo.split("/", 1)[-1]
    return f"unsloth/{name}"


def _save_if_json_or_text(path: Path, body: bytes) -> None:
    path.write_bytes(body)


def _is_lfs_pointer(body: bytes) -> bool:
    head = body[:80].lstrip()
    return head.startswith(b"version https://git-lfs.github.com/")


def _fetch_named(repo: str, name: str) -> tuple[int, bytes, str]:
    """返回 status, body, 实际使用的 repo。401/403 时改 unsloth。

    大 JSON 常走 Git LFS：`/raw/main/` 可能只给 pointer，改走 `/resolve/main/`。
    """
    used = repo
    urls = [
        f"https://huggingface.co/{repo}/resolve/main/{name}",
        f"https://huggingface.co/{repo}/raw/main/{name}",
    ]
    last_code, last_body = 0, b""
    for url in urls:
        code, body = _get(url)
        last_code, last_body = code, body
        if code == 200 and body and not _is_lfs_pointer(body):
            return code, body, used
    if last_code in {401, 403}:
        mirror = _unsloth_repo(repo)
        if mirror != repo:
            for url in (
                f"https://huggingface.co/{mirror}/resolve/main/{name}",
                f"https://huggingface.co/{mirror}/raw/main/{name}",
            ):
                mcode, mbody = _get(url)
                if mcode == 200 and mbody and not _is_lfs_pointer(mbody):
                    return mcode, mbody, mirror
    return last_code, last_body, used


def fetch(repo: str, slug: str, *, only_index: bool = False) -> dict:
    out = RAW / slug
    out.mkdir(parents=True, exist_ok=True)
    status: dict = {"repo": repo, "slug": slug, "mirrors": {}}

    names = INDEX_FILES if only_index else META_FILES + INDEX_FILES
    for name in names:
        if name.endswith(WEIGHT_SUFFIXES):
            raise SystemExit(f"refusing to download weight file {name}")
        code, body, used = _fetch_named(repo, name)
        status[name] = code
        if used != repo:
            status["mirrors"][name] = used
        if code == 200:
            if any(name.endswith(suf) for suf in WEIGHT_SUFFIXES):
                raise SystemExit(f"refusing to write weight file {name}")
            if _is_lfs_pointer(body):
                status[name] = "lfs-pointer"
                print(f"  ! {name}: LFS pointer, not the JSON", file=sys.stderr)
                continue
            if name in INDEX_FILES or name.endswith(".safetensors.index.json"):
                dest = out / f"{name}.gz"
                with gzip.open(dest, "wb") as f:
                    f.write(body)
                status[f"{name}.gz"] = 200
            else:
                _save_if_json_or_text(out / name, body)

    if not only_index:
        code, body = _get(f"https://huggingface.co/api/models/{repo}?blobs=true")
        status["api"] = code
        if code in {401, 403}:
            mirror = _unsloth_repo(repo)
            code, body = _get(f"https://huggingface.co/api/models/{mirror}?blobs=true")
            status["api"] = code
            status["mirrors"]["api"] = mirror
        if code == 200:
            (out / "api.json").write_bytes(body)
            meta = json.loads(body)
            sib = meta.get("siblings", [])
            st = [s for s in sib if s.get("rfilename", "").endswith(".safetensors")]
            total = sum(int(s.get("size") or 0) for s in st)
            status["safetensors_shards"] = len(st)
            status["safetensors_gb"] = round(total / 1e9, 1) if total else None
            status["files"] = len(sib)

    status_path = out / "_status.json"
    prev = {}
    if status_path.exists():
        try:
            prev = json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            prev = {}
    prev.update(status)
    status_path.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
    return status


def _cfg_has_mtp(raw_dir: Path, model: dict) -> bool:
    cfg_path = raw_dir / "config.json"
    params_path = raw_dir / "params.json"
    blob: dict = {}
    if cfg_path.exists():
        blob = json.loads(cfg_path.read_text(encoding="utf-8"))
    elif params_path.exists():
        blob = json.loads(params_path.read_text(encoding="utf-8"))
    tc = blob.get("text_config")
    if isinstance(tc, dict):
        merged = dict(blob)
        merged.update(tc)
        blob = merged
    keys = (
        "num_nextn_predict_layers",
        "mtp_num_hidden_layers",
        "num_mtp_modules",
        "num_mtp_layers",
    )
    for k in keys:
        v = blob.get(k)
        if isinstance(v, int):
            return True
    arch = model.get("arch") or {}
    params = model.get("params") or {}
    if arch.get("mtp_layers") is not None:
        return True
    if params.get("mtp_b") is not None:
        return True
    return False


def models_from_yaml() -> list[dict]:
    with MODELS_YAML.open(encoding="utf-8") as f:
        blob = yaml.safe_load(f)
    return list(blob.get("models") or [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", nargs="?")
    ap.add_argument("--slug")
    ap.add_argument("--from-yaml", action="store_true", help="按 data/models.yaml 批量拉")
    ap.add_argument("--slugs", help="逗号分隔 slug，配合 --from-yaml")
    ap.add_argument(
        "--mtp",
        action="store_true",
        help="只拉 config 里有 MTP 字段、或 yaml 已标 mtp 的模型",
    )
    ap.add_argument(
        "--only-index",
        action="store_true",
        help="只拉 model.safetensors.index.json / consolidated.safetensors.index.json，落盘为 .json.gz",
    )
    a = ap.parse_args()

    jobs: list[tuple[str, str]] = []
    if a.from_yaml:
        slugs = {s.strip() for s in (a.slugs or "").split(",") if s.strip()}
        for m in models_from_yaml():
            slug = m["slug"]
            if slugs and slug not in slugs:
                continue
            if a.mtp and not _cfg_has_mtp(RAW / slug, m):
                continue
            repo = m.get("hf_repo")
            if not repo:
                continue
            jobs.append((repo, slug))
    elif a.repo:
        jobs.append((a.repo, a.slug or a.repo.split("/")[-1].lower()))
    else:
        ap.error("需要 repo 或 --from-yaml")

    if not jobs:
        print("no repos to fetch", file=sys.stderr)
        raise SystemExit(1)

    for repo, slug in jobs:
        print(f"fetch {slug} <- {repo}", file=sys.stderr)
        s = fetch(repo, slug, only_index=a.only_index)
        print(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
