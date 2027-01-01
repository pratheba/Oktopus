#!/usr/bin/env python3
"""Expand a preset YAML into separate stock test_dc.py shape_transform runs."""
import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('presets', type=Path)
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--model', help='Existing trained network config; never change its data list')
    p.add_argument('--checkpoint', default='final')
    p.add_argument('--extractor', choices=('mc', 'ours'), default='mc')
    p.add_argument('--resolution', type=int, default=256)
    p.add_argument('--grid-size', type=float, default=1.8, help='Half extent, identical for all variants')
    p.add_argument('--prefix', help='Output run name prefix (default: preset filename)')
    p.add_argument('--only', nargs='+', help='Run named variants only')
    p.add_argument('--scratch', default='logs')
    p.add_argument('--dcsdd-repo', default=os.environ.get('DCSDD_REPO') or 'third_party/dcsdd',
                   help='DCSDD path relative to repository root (or explicit absolute override)')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    root = a.repo.resolve()
    spec = yaml.safe_load(a.presets.read_text())
    if spec['operation'] != 'shape_transform':
        p.error('Only shape_transform is supported')
    model = a.model or spec['model']
    if not (root / model).is_file() or not (root / 'test_dc.py').is_file():
        p.error('Model config or test_dc.py not found in repository')
    # AgentSDFDC loads DCSDD even for its native MC comparison path.
    if not (root / a.dcsdd_repo).is_dir():
        p.error(f'DCSDD repository not found: {root / a.dcsdd_repo}; set --dcsdd-repo')
    if a.resolution < 2 or a.grid_size <= 0:
        p.error('Positive grid size and resolution >= 2 required')
    cfg = yaml.safe_load((root / model).read_text())
    variants = spec['variants']
    names = a.only or list(variants)
    if set(names) - set(variants):
        p.error('Unknown variant: ' + str(set(names) - set(variants)))
    prefix = a.prefix or a.presets.stem
    if not all(re.fullmatch(r'[A-Za-z0-9_-]+', x) for x in [prefix, *names]):
        p.error('Prefix and names must contain letters, digits, underscores or hyphens')
    for name in names:
        transform = dict(spec.get('base', {}))
        transform.update(variants[name])
        if 'radial_scaling' in transform and not (root / 'src/app/dress_radial_profile.py').is_file():
            p.error('Apply dress-radial-profile.patch first; otherwise radial_scaling would be ignored')
        run = f'{prefix}_{name}_{a.extractor}_r{a.resolution}'
        relative = Path('dress_variations_generated') / f'{run}.yaml'
        target = root / 'exp/train/manipulation' / relative
        out = root / 'inference' / str(cfg.get('num_samples', '4M')) / run
        if out.exists() and not a.dry_run:
            p.error(f'Output already exists: {out}; choose a new --prefix')
        cmd = [sys.executable, '-u', 'test_dc.py', '-a', 'sdf_dc', '-c', model,
               '-s', spec['shape'], '-o', run, '-y', str(relative), '-r', str(a.resolution),
               '-ckpt', a.checkpoint, '--operation', 'shape_transform',
               '--surface-extraction', a.extractor, '--grid-size', str(a.grid_size),
               '--dcsdd-repo', a.dcsdd_repo]
        if a.extractor == 'ours':
            cmd += ['--shape-transform-stream', '--sdf-grid-memmap-dir', a.scratch,
                    '--dcsdd-methods', 'ours',
                    '--dcsdd-outer-iters', '5', '--dcsdd-inner-iters', '3',
                    '--dcsdd-mu', '0.5', '--dcsdd-dc-weight', '0.4']
        else:
            cmd += ['--shape-transform-dense']
        print(shlex.join(cmd), flush=True)
        if a.dry_run:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(transform, sort_keys=False))
        env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONFAULTHANDLER='1')
        subprocess.run(cmd, cwd=root, env=env, check=True)
        result = out / spec['shape'] / f"adapt_{spec['shape']}.ply"
        if not result.is_file() or result.stat().st_size == 0:
            raise RuntimeError(f'Expected transformed mesh missing: {result}')
        print('Mesh:', result, flush=True)

if __name__ == '__main__':
    main()
