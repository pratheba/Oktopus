#!/usr/bin/env python3
"""Rebuild root/leaf meshes and exact fused Ours mesh from a COMPLETE journal."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in ('src', 'src/app', 'SDF', 'UDF'):
    sys.path.insert(0, str(ROOT / p))

from app.agent_3dvec_sdf_dc import AgentSDFDC
from app.root_leaf_combination import RootLeafPlan, export_root_leaf_scene
from app.sdf_checkpoint_0114 import FinishedFields
from shared_deformation_0117 import restore_for_resume
from app.sdf_puffer_sparse_groups import crop_final_piece
from app.sdf_fused_report_0087 import fused_surface_report
from utils.mc_utils import MCGrid
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('journal')
    p.add_argument('--output', required=True, help='New output directory (must not exist)')
    p.add_argument('--scratch', required=True, help='Large writable scratch directory')
    p.add_argument('--dcsdd-repo', default=None, help='Override stored DCSDD path')
    args = p.parse_args()
    journal = FinishedFields(args.journal)
    journal.require_complete()
    m = journal.manifest
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    deformation = (restore_for_resume(m['shared_deformation_0117'], output)
                   if m.get('shared_deformation_0117') else None)
    cfg = dict(m['config'], output_folder=str(output), dcsdd_crop_grid=False)
    if args.dcsdd_repo:
        cfg['dcsdd_repo'] = args.dcsdd_repo
    plan_args = dict(m['plan'])
    plan_args['item_to_part'] = {int(k): v for k, v in plan_args['item_to_part'].items()}
    plan_args['part_names'] = tuple(plan_args['part_names'])
    plan = RootLeafPlan(**plan_args)
    grid = MCGrid(dict(reso=m['reso'], size=m['size'], level=m['level'],
                       memmap_dir=args.scratch, geometry_only=True))
    grid.grid_config['origin'] = np.asarray(m['origin'], dtype=np.float64)
    grid.grid_config['step'] = m['step']
    agent = AgentSDFDC()
    band = agent._dcsdd_band(m['step'], cfg)
    meshes = {}
    for entry in m['fields']:
        part = entry['part']
        indices, values = journal.arrays(entry)
        crop, _, _ = crop_final_piece(grid, indices, values, band=band,
                                      bounds_fn=agent._crop_cube_bounds)
        part_cfg = dict(cfg, dcsdd_output_pattern=f'root_leaf_{part}_{{method}}.ply')
        mesh = agent.extract_surface_mesh(crop, part_cfg, context=f'root_leaf_{part}')
        if not len(mesh.faces):
            raise RuntimeError('Empty reconstructed part: ' + part)
        meshes[part] = mesh
        del crop, indices, values
    export_root_leaf_scene(meshes, output, m['out_name'], plan)
    del meshes
    crop, valid = journal.compose(grid, band=band, bounds_fn=agent._crop_cube_bounds)
    if not valid:
        raise RuntimeError('Empty fused field')
    cfg['dcsdd_output_pattern'] = 'combined_{method}_' + m['out_name'] + '.ply'
    mesh = agent.extract_surface_mesh(crop, cfg, context='combined')
    if not len(mesh.faces):
        raise RuntimeError('Empty fused mesh')
    path = output / 'riggable_fused_sdf_exterior.ply'
    mesh.export(path)
    report = fused_surface_report(mesh)
    report.update(mode='scalar_sdf_min_union', source_parts=list(plan.part_names),
                  udf_applied=False, fused_file=str(path))
    (output / 'riggable_fused_sdf_exterior_report.json').write_text(json.dumps(report, indent=2))
    if deformation is not None:
        deformation.finish(root_parts=True, fused=True)
    print('[sdf_checkpoint_0114] recovered', path, flush=True)


if __name__ == '__main__':
    main()
