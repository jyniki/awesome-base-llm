#!/usr/bin/env python3
"""离线检查单模型 YAML、抓取快照、汇总表、模型卡和导航，不改文件。"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from build_models_yaml import ROOT, load_models, markdown_table
from estimate import ESTIMATE_INFER_KEYS, estimate_one, render_md, to_yaml_row

LICENSE_NAMES = {
    'apache-2.0': {'Apache 2.0', 'Apache-2.0'},
    'mit': {'MIT'},
    'llama4': {'Llama 4 Community License'},
    'minimax-community': {'MiniMax Community License'},
    'kimi-k3': {'Kimi K3 License'},
    'kimi-k3.1-pro': {'Kimi K3.1-Pro License'},
    'nvidia-nemotron-open-model-license': {'NVIDIA Nemotron Open Model License'},
    'qwen3.8-max': {'Qwen3.8-Max License'},
    'glm-5.3': {'GLM-5.3 License'},
}

FIELDS = {
    'layers': ('num_hidden_layers', 'n_layers'),
    'hidden_size': ('hidden_size', 'dim'),
    'attention_heads': ('num_attention_heads', 'n_heads'),
    'kv_heads': ('num_key_value_heads', 'n_kv_heads'),
    'vocab_size': ('vocab_size',),
    'context_native': ('max_position_embeddings',),
}
EXPERTS = {
    'routed_experts': ('num_experts', 'n_routed_experts', 'num_local_experts'),
    'experts_per_token': ('num_experts_per_tok', 'num_experts_per_token', 'top_k_experts'),
}
CARD_ROWS = {'层数': 'layers', '隐藏维': 'hidden_size', '上下文': 'context_native'}


def snapshot_values(raw: dict) -> dict:
    text = raw.get('text_config', raw)
    moe = text.get('moe') if isinstance(text.get('moe'), dict) else text
    values = {}
    for fields, source in [(FIELDS, text), (EXPERTS, moe)]:
        for field, keys in fields.items():
            values[field] = next((source[k] for k in keys if k in source), None)
    return values


def v4_layout(config: dict) -> str:
    """引导层、交错层、MTP 分段统计，避免把引导层重复计入交错段。"""
    ratios = config['compress_ratios']
    layers = config['num_hidden_layers']
    if len(ratios) != layers + config['num_nextn_predict_layers'] or ratios[layers:] != [0]:
        raise ValueError('主干或 MTP 槽数发生变化')
    bootstrap = {(128, 128): 'HCA', (0, 0): 'sliding'}.get(tuple(ratios[:2]))
    body = ratios[2:layers]
    if not bootstrap or not body or any(v != (4, 128)[i % 2] for i, v in enumerate(body)):
        raise ValueError('引导层或交错顺序发生变化')
    return f'2 {bootstrap} bootstrap + {body.count(4)} CSA / {body.count(128)} HCA interleave; MTP sliding'


def check_card(root: Path, model: dict, errors: list[str]) -> None:
    slug = model['slug']
    raw = root / 'data/raw' / slug
    api_path = raw / 'api.json'
    if not api_path.exists():
        errors.append(f'{slug} 缺少上游元数据快照')
    else:
        api = json.loads(api_path.read_text(encoding='utf-8'))
        if api.get('id') != model['hf_repo'] or bool(api.get('gated')) != model['gated']:
            errors.append(f'{slug} 上游仓库或访问状态不一致')
        card_data = api.get('cardData') or {}
        license_id = card_data.get('license')
        if license_id == 'other' and not card_data.get('license_name'):
            license_file = raw / 'LICENSE'
            valid_license = license_file.exists() and license_file.read_text().split('\n', 1)[0].strip() == model['license']
        else:
            if license_id == 'other':
                license_id = card_data.get('license_name')
            valid_license = model['license'] in LICENSE_NAMES.get(license_id, set())
        if not valid_license:
            errors.append(f'{slug} 请复核许可证名称与上游标识 {license_id}')
        if model['weights'].get('estimate_basis') == 'shards':
            shards = [s['size'] for s in api['siblings'] if s['rfilename'].endswith('.safetensors')]
            if not shards or len(shards) != model['weights']['shards'] or round(sum(shards) / 1e9, 1) != model['weights']['size_gb']:
                errors.append(f'{slug} 分片数量或体积与上游快照不符')
    config = raw / 'config.json'
    if not config.exists():
        config = raw / 'params.json'
    if not config.exists():
        errors.append(f'{slug} 缺少配置快照')
    else:
        arch = model['arch']
        snapshot = json.loads(config.read_text(encoding='utf-8'))
        values = snapshot_values(snapshot)
        if model['model_type'] == 'deepseek_v4':
            try:
                layout = v4_layout(snapshot)
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(f'{slug} 请复核注意力配置快照，{exc}')
            else:
                if layout != arch.get('attention_layout'):
                    errors.append(f'{slug} 按配置快照计算的 attention_layout 应为 {layout}')
        for field, value in values.items():
            if value is None and (field in FIELDS or arch['moe']):
                errors.append(f'{slug} 快照未识别 {field}，请检查厂商字段映射')
            elif value != arch.get(field):
                errors.append(f'{slug} {field} 快照为 {value}，YAML 为 {arch.get(field)}')
        if bool(values['routed_experts']) != arch['moe']:
            errors.append(f'{slug} MoE 标记不匹配')
    card = root / 'docs/30-model-cards' / f'{slug}.md'
    if not card.exists():
        errors.append(f'{slug} 缺少模型卡')
        return
    body = card.read_text(encoding='utf-8')
    for key in ('hf_repo', 'release_date'):
        if str(model[key]).lower() not in body.lower():
            errors.append(f'{slug} 模型卡未找到 {key}')
    for label, field in CARD_ROWS.items():
        matches = re.findall(rf'^\|\s*{label}\s*\|[^|]+\|([^|]+)\|', body, re.M)
        if len(matches) != 1 or matches[0].strip(' *`').replace(',', '') != str(model['arch'][field]):
            errors.append(f'{slug} 模型卡的{label}应为 {model["arch"][field]}')


def main() -> None:
    models = load_models()
    errors = []
    slugs = {m['slug'] for m in models}
    if len(slugs) != len(models) or slugs != {p.stem for p in (ROOT/'data/models').glob('*.yaml')}:
        errors.append('slug 重复或与文件名不符')
    cards = ROOT/'docs/30-model-cards'
    if slugs != {p.stem for p in cards.glob('*.md') if p.stem not in {'README', '_TEMPLATE'}}:
        errors.append('模型卡清单与 YAML 不一致')
    aggregate = yaml.safe_load((ROOT/'data/models.yaml').read_text(encoding='utf-8'))
    if aggregate != {'generated_from': 'data/models/', 'models': models}:
        errors.append('请运行 tools/build_models_yaml.py 重建汇总')
    if markdown_table(models) not in (cards/'README.md').read_text(encoding='utf-8'):
        errors.append('主表过期，请用 tools/build_models_yaml.py --markdown-table 核对')
    nav = (ROOT/'mkdocs.yml').read_text(encoding='utf-8')
    for model in models:
        slug = model['slug']
        if not re.search(rf'^[^#\n]*: +30-model-cards/{re.escape(slug)}\.md\s*$', nav, re.M):
            errors.append(f'{slug} 缺少导航入口')
        check_card(ROOT, model, errors)
    if not errors:
        rows = [estimate_one(model) for model in models]
        for model, row in zip(models, rows):
            expected = to_yaml_row(row)
            expected['kv_formula'] = expected['formula']
            saved = model['inference']
            for field in ESTIMATE_INFER_KEYS:
                if saved.get(field) != expected[field]:
                    errors.append(f"{model['slug']} {field} 估算为 {expected[field]}，YAML 为 {saved.get(field)}")
        table = render_md(rows).split('\n备注：', 1)[0].strip()
        guide = ROOT / 'docs/50-inference/memory-kv-cache.md'
        if table not in guide.read_text(encoding='utf-8'):
            errors.append('显存与 KV 对照表过期，请核对 tools/estimate.py --format md')
    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'{len(models)} 份模型的配置、许可标识、估算、模型卡与导航核对通过，汇总与两份生成表一致。')


if __name__ == '__main__':
    main()
