#!/usr/bin/env python3
"""Build matching Oktopus SDF / direct-UDF YAMLs from one editable adaptation YAML.

Usage, from the Oktopus repository root:
 python3 tools/build_split_manipulation.py --case devil_puffer --stage both
 python3 tools/build_split_manipulation.py --list
 python3 tools/build_split_manipulation.py --case devil_puffer --stage udf \
     --manifest inference/4M/RUN/devil_23_v1/root_leaves_ownership.json

The output YAMLs are full, ordinary flat Oktopus configs. No changes to the
SDF/UDF inference Python code are required.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import yaml

REPO = Path(__file__).resolve().parents[1]
MANIP = REPO / 'exp/train/manipulation'
COMMON_DIR = MANIP / 'common'
FIXED_DIR = MANIP / 'fixed'


def load_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f'File not found: {path}')
    obj = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(obj, dict):
        raise ValueError(f'Expected a YAML mapping: {path}')
    return obj


def list_common() -> dict[str, Path]:
    return {p.stem: p for p in sorted(COMMON_DIR.glob('*_adapt_*.yaml'))}


def resolve(case: str) -> tuple[str, Path]:
    cases = list_common()
    if case in cases:
        return case, cases[case]
    candidates = [(ident, p) for ident, p in cases.items()
                  if ident.split('_adapt_', 1)[1] == case]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError('Ambiguous case; specify dated full key: ' + ', '.join(i for i, _ in candidates))
    raise ValueError(f'Unknown CASE={case!r}; use --list to see available cases')


def fingerprint(adaptations: list) -> str:
    # Match src/app/root_leaf_combination.py (October implementation).
    normalized = [{k: v for k, v in item.items() if not str(k).startswith('_')}
                  for item in adaptations]
    payload = json.dumps(normalized, sort_keys=True, separators=(',', ':'),
                         default=str).encode('utf-8')
    return hashlib.sha256(payload).hexdigest()


def check_common(obj: dict) -> tuple[str, list[str], str]:
    if set(obj) - {'adaptations', 'root_leaves', 'blend_groups'}:
        raise ValueError('Common YAML must contain only adaptations, root_leaves, blend_groups. '
                         'Move stage-specific settings to fixed/sdf.yaml or fixed/udf.yaml. '
                         f'Unexpected: {sorted(set(obj)-{"adaptations","root_leaves","blend_groups"})}')
    adaptations = obj.get('adaptations')
    if not isinstance(adaptations, list) or not adaptations:
        raise ValueError('Common YAML requires a nonempty adaptations list')
    shapes = set()
    for i, a in enumerate(adaptations):
        if not isinstance(a, dict):
            raise ValueError(f'Adaptation {i} is not a map')
        key = a.get('target_key')
        if not isinstance(key, str) or '|' not in key:
            raise ValueError(f'Adaptation {i} has invalid target_key: {key!r}')
        shapes.add(key.split('|', 1)[0])
        if bool(a.get('wrap_radius')) == bool(a.get('rigid_radius')):
            raise ValueError(f'Adaptation {i} must select exactly one of wrap_radius or rigid_radius')
    if len(shapes) != 1:
        raise ValueError(f'Expected one target shape, got: {shapes}')
    root = obj.get('root_leaves')
    part_names: list[str] = []
    if root is not None:
        if not isinstance(root, dict):
            raise ValueError('root_leaves must be a mapping')
        if 'parts' in root:
            parts = root['parts']
            if not isinstance(parts, dict) or not parts:
                raise ValueError('root_leaves.parts must be a nonempty mapping')
            matched = set()
            for name, spec in parts.items():
                if isinstance(spec, str):
                    spec = {'target_key': spec}
                if not isinstance(spec, dict):
                    raise ValueError(f'Invalid selector for part {name}')
                keys = set(spec) & {'adaptation_indices', 'adaptation_name', 'target_key', 'blend_group'}
                if len(keys) != 1 or set(spec) - keys - {'attach_to'}:
                    raise ValueError(f'Part {name}: exactly one selector and optional attach_to required')
                key = next(iter(keys))
                val = spec[key]
                if key == 'adaptation_indices':
                    ids = val
                    if not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 or x >= len(adaptations) for x in ids) or len(ids) != len(set(ids)):
                        raise ValueError(f'Part {name}: invalid adaptation_indices {ids!r}')
                else:
                    actual_key = 'name' if key == 'adaptation_name' else key
                    ids = [i for i, a in enumerate(adaptations) if a.get(actual_key) == val]
                    if not ids:
                        raise ValueError(f'Part {name}: selector {key}:{val} matched no adaptations')
                if any(i in matched for i in ids):
                    raise ValueError(f'Part {name}: overlaps with other part')
                matched.update(ids)
                parent = spec.get('attach_to')
                if parent is not None and (parent == name or parent not in parts):
                    raise ValueError(f'Part {name}: unknown/invalid attach_to {parent}')
            if matched != set(range(len(adaptations))):
                raise ValueError(f'Unassigned adaptations: {sorted(set(range(len(adaptations)))-matched)}')
            part_names = list(parts)
        elif 'root' in root and 'leaves' in root:
            part_names = ['body', *root['leaves']]
        else:
            raise ValueError('Unsupported root_leaves shape: expected parts or root/leaves')
    return next(iter(shapes)), part_names, fingerprint(adaptations)


def make_stage(stage: str, key: str, common: dict) -> dict:
    fixed = load_yaml(FIXED_DIR / f'{stage}.yaml')
    defaults = fixed.get('defaults')
    case_overrides = fixed.get('case_overrides', {})
    if not isinstance(defaults, dict) or not isinstance(case_overrides, dict):
        raise ValueError(f'fixed/{stage}.yaml needs defaults and case_overrides maps')
    overrides = case_overrides.get(key, {})
    if not isinstance(overrides, dict):
        raise ValueError(f'Invalid fixed/{stage}.yaml overrides for {key}')
    stage_obj = {**copy.deepcopy(defaults), **copy.deepcopy(overrides)}
    collisions = set(stage_obj) & set(common)
    if collisions:
        raise ValueError(f'{stage} fixed settings must not override common keys: {collisions}')
    stage_obj.update(copy.deepcopy(common))
    return stage_obj


def ownership_from_common(common: dict) -> tuple[dict[str, str], dict[str, str]]:
    """Recreate manifest ownership for parts or legacy root/leaves selectors."""
    root = common.get('root_leaves')
    if root is None:
        return {}, {}
    adaptations = common['adaptations']
    mapping: dict[str, str] = {}
    attachments: dict[str, str] = {}

    def select(spec: dict) -> list[int]:
        if 'adaptation_indices' in spec:
            return list(spec['adaptation_indices'])
        for selector in ('adaptation_name', 'target_key', 'blend_group'):
            if selector in spec:
                k = 'name' if selector == 'adaptation_name' else selector
                return [i for i, a in enumerate(adaptations) if a.get(k) == spec[selector]]
        raise ValueError(f'No adaptation selector in {spec!r}')

    if 'parts' in root:
        for part, spec in root['parts'].items():
            spec = {'target_key': spec} if isinstance(spec, str) else spec
            for i in select(spec):
                mapping[str(i)] = part
            if spec.get('attach_to') is not None:
                attachments[part] = spec['attach_to']
    else:
        roots = [i for i, a in enumerate(adaptations) if a.get('name') == root['root']]
        if len(roots) != 1:
            raise ValueError('Legacy root/leaves root does not match exactly one adaptation')
        mapping[str(roots[0])] = 'body'
        for part, spec in root['leaves'].items():
            spec = {'target_key': spec} if isinstance(spec, str) else spec
            for i in select(spec):
                mapping[str(i)] = part
            attachments[part] = 'body'
    return mapping, attachments


def check_manifest(manifest_path: Path, fp: str, part_names: list[str], shape: str,
                   common: dict | None = None) -> None:
    if not manifest_path.is_file():
        raise ValueError(f'SDF manifest not found: {manifest_path}')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    old = manifest.get('adaptation_fingerprint')
    if old != fp:
        raise ValueError(f'SDF manifest fingerprint mismatch! saved={old} current={fp}. '
                         'Restore the exact common YAML used for SDF or regenerate SDF. '
                         'Do not change UDF-only settings to fix this.')
    recorded = manifest.get('part_names')
    if recorded is not None and part_names and list(recorded) != part_names:
        raise ValueError(f'SDF manifest part_names mismatch: saved={recorded} current={part_names}')
    if common is not None and common.get('root_leaves') is not None:
        owners, attachments = ownership_from_common(common)
        saved_owners = manifest.get('item_to_part')
        if saved_owners is not None and saved_owners != owners:
            raise ValueError(f'SDF manifest ownership mismatch: saved={saved_owners} current={owners}')
        saved_attachments = manifest.get('attachments')
        if saved_attachments is not None and saved_attachments != attachments:
            raise ValueError(f'SDF manifest attachments mismatch: saved={saved_attachments} current={attachments}')
    if manifest_path.parent.name != shape:
        print(f'WARNING: manifest directory is {manifest_path.parent.name}, expected shape={shape}', file=sys.stderr)


def output_path(key: str, stage: str) -> Path:
    name = f'{key}_{stage}_optimization.yaml'
    # test_dc.py looks under `sdf/`; udf_run_direct.py only accepts a top-level filename.
    return (MANIP / 'sdf' / name) if stage == 'sdf' else (MANIP / name)


def write_if_changed(path: Path, data: dict) -> None:
    payload = ('# AUTO-GENERATED by tools/build_split_manipulation.py; DO NOT EDIT.\n'
               '# Edit exp/train/manipulation/common/<case>.yaml instead.\n'
               + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110))
    if path.exists() and path.read_text(encoding='utf-8') == payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    # For versioned experiments the dated filename should correspond to one
    # particular adaptation state. Back up previous output instead of losing it.
    if path.exists():
        backup = path.with_suffix(path.suffix + '.previous')
        backup.write_bytes(path.read_bytes())
        print(f'Backed up previous generated file: {backup}', file=sys.stderr)
    path.write_text(payload, encoding='utf-8')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--case', help='Short case e.g. devil_puffer, or dated key e.g. dec02_adapt_devil_puffer')
    ap.add_argument('--stage', choices=['sdf', 'udf', 'both'], default='both')
    ap.add_argument('--manifest', type=Path, help='Existing SDF root_leaves_ownership.json; fail on mismatch')
    ap.add_argument('--list', action='store_true', help='Show available cases and exit')
    ap.add_argument('--print-info', action='store_true', help='Print KEY|SHAPE|FILENAME|FINGERPRINT for shell scripts')
    args = ap.parse_args()
    if args.list:
        for key in list_common():
            print(f'{key.split("_adapt_",1)[1]:34} {key}')
        return 0
    if not args.case:
        ap.error('--case required (or use --list)')
    try:
        key, src = resolve(args.case)
        common = load_yaml(src)
        shape, parts, fp = check_common(common)
        if args.manifest:
            check_manifest(args.manifest, fp, parts, shape, common=common)
        stages = ['sdf','udf'] if args.stage=='both' else [args.stage]
        outputs = {}
        for stage in stages:
            data = make_stage(stage, key, common)
            if fingerprint(data['adaptations']) != fp:
                raise ValueError(f'{stage} generated adaptations differ from common!')
            dst = output_path(key, stage)
            write_if_changed(dst, data)
            outputs[stage] = dst
        if args.print_info:
            stage = 'sdf' if 'sdf' in outputs else 'udf'
            print(f'{key}|{shape}|{outputs[stage].name}|{fp}')
        else:
            print(f'CASE: {key} | shape={shape} | adaptations={len(common["adaptations"])} | parts={parts}')
            for stage, dst in outputs.items():
                print(f'  {stage.upper()}: {dst.relative_to(REPO)}')
            print(f'  fingerprint: {fp}')
            if args.stage in ('udf', 'both') and not args.manifest:
                print('  NOTE: for an existing SDF run, pass --manifest to verify fingerprint before UDF')
        return 0
    except (ValueError, KeyError, yaml.YAMLError) as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
