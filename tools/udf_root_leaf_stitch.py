#!/usr/bin/env python3
"""Experimental attachment-local trimming/zipper for 0017 UDF multiband output.

Copy into Oktopus/tools. Uses the original adapted SDF meshes as signed-distance
proxies, not as output geometry. Never unions siblings or remeshes the assembly.
Requires numpy, scipy, trimesh, vtk. New output directory only.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from udf_stitch_0084 import boundary_loops, mesh_edges, edge_connected_count, zipper_strip


def load(path):
    m = trimesh.load(str(path), force='mesh', process=False)
    if not isinstance(m, trimesh.Trimesh) or not len(m.faces) or not np.isfinite(m.vertices).all():
        raise ValueError(f'Invalid mesh: {path}')
    m.remove_unreferenced_vertices()
    return m


class SignedProxy:
    def __init__(self, mesh, name, allow_open=False):
        try:
            import vtk
            from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        except ImportError as e:
            raise RuntimeError('Install vtk in the Oktopus environment (python -m pip install vtk)') from e
        m = mesh.copy()
        # Repair orientation on the classification proxy only; no output faces touched.
        trimesh.repair.fix_normals(m, multibody=True)
        self.closed = bool(m.is_volume)
        if not self.closed and not allow_open:
            raise ValueError(f'{name}: SDF reference is not an oriented closed volume. '
                             'Use a closed reference or explicitly try --allow-open-reference '
                             '(approximate local sign, inspect output).')
        p = vtk.vtkPoints(); p.SetData(numpy_to_vtk(np.asarray(m.vertices, dtype=np.float64), deep=True))
        f = np.asarray(m.faces, dtype=np.int64)
        cells = vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0, 3*(len(f)+1), 3, dtype=np.int64), deep=True),
                      numpy_to_vtkIdTypeArray(f.ravel(), deep=True))
        self.poly = vtk.vtkPolyData(); self.poly.SetPoints(p); self.poly.SetPolys(cells)
        self.impl = vtk.vtkImplicitPolyDataDistance(); self.impl.SetInput(self.poly)

    def __call__(self, pts):
        return np.fromiter((self.impl.EvaluateFunction(p) for p in np.asarray(pts)),
                           dtype=np.float64, count=len(pts))


def stats(m):
    _, counts = mesh_edges(m.faces)
    loops, rejected = boundary_loops(m)
    return dict(vertices=len(m.vertices), faces=len(m.faces),
                components=edge_connected_count(len(m.faces), m.faces),
                boundary_edges=int(np.sum(counts == 1)), nonmanifold_edges=int(np.sum(counts > 2)),
                simple_loops=len(loops), branched_boundary_edges=int(rejected),
                watertight=bool(m.is_watertight), winding_consistent=bool(m.is_winding_consistent))


def perimeter(p):
    return float(np.linalg.norm(p-np.roll(p, 1, axis=0), axis=1).sum())


def loop_data(m, proxy=None):
    loops, rejected = boundary_loops(m)
    rows = []
    for i, loop in enumerate(loops):
        p = np.asarray(m.vertices)[loop]
        row = dict(loop=i, center=p.mean(axis=0).tolist(), vertices=len(p), perimeter=perimeter(p),
                   radius=float(np.max(np.linalg.norm(p-p.mean(axis=0), axis=1))))
        if proxy is not None:
            d = proxy(p)
            row.update(parent_median_abs_distance=float(np.median(np.abs(d))),
                       parent_median_signed_distance=float(np.median(d)),
                       inside_fraction=float(np.mean(d < 0)))
        rows.append(row)
    return rows, rejected


def choose_anchor(rows, name, gap):
    # Prefer a ring close to or buried in the parent, but do not guess between
    # multiple plausible rings (a cuff may touch the body too).
    candidates = [r for r in rows if r['inside_fraction'] >= .5 or
                  r['parent_median_abs_distance'] <= gap]
    if len(candidates) != 1:
        raise ValueError(f'{name}: {len(candidates)} plausible attachment loops; '
                         'inspect report and pass --anchor NAME X Y Z (and optionally --radius NAME R).')
    r = candidates[0]
    return np.asarray(r['center']), r['radius'], r['loop']


def clip_local(mesh, labels, opposite, anchor, radius, clearance=0.0, root_id=None):
    """Keep max(signed distance + clearance, distance to anchor - radius)>=0.

    Edge-interpolated clipping: split crossing triangles using one cached vertex
    per original edge. Outside ROI, retain the original triangles/coordinates.
    Sign is sampled at vertices; features below the triangle scale may be missed.
    """
    v = np.asarray(mesh.vertices, dtype=np.float64); f = np.asarray(mesh.faces, dtype=np.int64)
    radial = np.linalg.norm(v-anchor, axis=1)-radius
    field = radial.copy()
    roi = radial < 0
    field[roi] = np.maximum(radial[roi], opposite(v[roi])+clearance)
    # Query an outside endpoint too if its edge may cross the clip boundary.
    touching = np.any(roi[f], axis=1)
    adjacent = np.unique(f[touching])
    outside = adjacent[~roi[adjacent]]
    if len(outside):
        field[outside] = np.maximum(radial[outside], opposite(v[outside])+clearance)
    bad = field < -1e-12
    if root_id is not None:
        protected = np.unique(f[labels != root_id])
        # Never cut an already stitched seam or previously joined leaf. A cut
        # through a root/strip shared vertex is ambiguous, so refuse it.
        shared = np.intersect1d(protected, np.unique(f[labels == root_id]))
        if np.any(bad[shared]):
            raise ValueError("New attachment cut intersects an existing seam; reduce radius or resolve collision")
        bad[protected] = False
    cut = np.any(bad[f], axis=1)
    if not cut.any():
        return mesh.copy(), labels.copy(), dict(affected_faces=0, fully_removed_faces=0, split_faces=0, inserted_vertices=0)
    verts = list(v); faces = list(f[~cut]); owners = list(labels[~cut]); cache = {}
    def edge_vertex(a,b):
        if abs(field[a]) <= 1e-12: return int(a)
        if abs(field[b]) <= 1e-12: return int(b)
        key = tuple(sorted((int(a),int(b))))
        if key not in cache:
            t = float(np.clip(field[a]/(field[a]-field[b]),0,1))
            cache[key] = len(verts); verts.append(v[a]+t*(v[b]-v[a]))
        return cache[key]
    fully = split = 0
    for fi in np.flatnonzero(cut):
        face = f[fi]; poly = []
        for a,b in zip(face,np.roll(face,-1)):
            if not bad[a]: poly.append(int(a))
            if bad[a] != bad[b]: poly.append(edge_vertex(a,b))
        poly = list(dict.fromkeys(poly))
        if len(poly)<3:
            fully += 1; continue
        split += 1
        for i in range(1,len(poly)-1):
            faces.append([poly[0],poly[i],poly[i+1]]); owners.append(labels[fi])
    if not faces: raise ValueError('Local trim would remove entire mesh')
    out = trimesh.Trimesh(vertices=np.asarray(verts), faces=np.asarray(faces), process=False)
    out.remove_unreferenced_vertices()
    return out, np.asarray(owners, dtype=np.int32), dict(affected_faces=int(cut.sum()),
        fully_removed_faces=fully, split_faces=split, inserted_vertices=len(cache))


def match_loops(a,b,anchor,radius,gap,ratio,allowed_parent=None):
    al,_ = boundary_loops(a); bl,_ = boundary_loops(b)
    candidates=[]
    for i, ai in enumerate(al):
        if allowed_parent is not None and not np.all(allowed_parent[ai]): continue
        pa=np.asarray(a.vertices)[ai]
        if np.max(np.linalg.norm(pa-anchor,axis=1)) > radius+gap: continue
        for j,bj in enumerate(bl):
            pb=np.asarray(b.vertices)[bj]
            if np.max(np.linalg.norm(pb-anchor,axis=1)) > radius+gap: continue
            la,lb=perimeter(pa),perimeter(pb)
            if min(la,lb)<=0 or max(la,lb)/min(la,lb)>ratio: continue
            da=cKDTree(pb).query(pa)[0]; db=cKDTree(pa).query(pb)[0]
            median=max(np.median(da),np.median(db)); p95=max(np.percentile(da,95),np.percentile(db,95))
            if median<=gap and p95<=2*gap:
                candidates.append((float(median+.2*p95),i,j,float(median),float(p95)))
    candidates.sort()
    if not candidates: raise ValueError('No compatible local boundary pair after trimming')
    if len(candidates)>1 and candidates[1][0]<=1.25*candidates[0][0]+1e-10:
        raise ValueError('Ambiguous local boundary pair after trimming; use a tighter anchor/radius')
    _,i,j,median,p95=candidates[0]
    return al[i],bl[j],dict(parent_loop=i,leaf_loop=j,median_gap=median,p95_gap=p95)


def stitch_one(a,alabel,b,blabel,anchor,radius,gap,bridge,ratio, seam_id,root_id):
    allowed=np.ones(len(a.vertices),dtype=bool)
    allowed[np.unique(np.asarray(a.faces)[alabel!=root_id])]=False
    la,lb,info=match_loops(a,b,anchor,radius,gap,ratio,allowed_parent=allowed)
    va=np.asarray(a.vertices); vb=np.asarray(b.vertices); v=np.concatenate([va,vb]); off=len(va)
    strip, metrics=zipper_strip(v,la,lb+off,max_bridge_edge=bridge)
    f=np.concatenate([a.faces,b.faces+off,strip]); labels=np.concatenate([alabel,blabel,np.full(len(strip),seam_id,dtype=np.int32)])
    out=trimesh.Trimesh(vertices=v,faces=f,process=False)
    # Zipper has arbitrary loop direction; orient the connected mesh consistently.
    trimesh.repair.fix_winding(out)
    before_a=stats(a); before_b=stats(b); after=stats(out)
    if after['nonmanifold_edges']>before_a['nonmanifold_edges']+before_b['nonmanifold_edges']:
        raise ValueError('Stitch introduced nonmanifold edges')
    if after['boundary_edges']!=before_a['boundary_edges']+before_b['boundary_edges']-len(la)-len(lb):
        raise ValueError('Stitch did not consume exactly the two intended loops')
    if after['components'] != before_a['components']+before_b['components']-1:
        raise ValueError('Stitch failed to join exactly two components')
    return out,labels,{**info,**metrics}


def resolve_source(report, override):
    if override is not None: return Path(override)
    src=Path(report['source_shape'])
    if not src.is_dir(): raise FileNotFoundError(f'SDF source {src} missing; pass --sdf-shape')
    return src


def run(assembly, out, *, sdf_shape=None, anchors=None, radii=None, gap=.025, bridge=.06,
        ratio=2., radius_scale=2., clearance=0., allow_open=False, inspect=False):
    assembly=Path(assembly).resolve(); out=Path(out).resolve()
    if out.exists() or out==assembly or out in assembly.parents:
        raise ValueError('Use a new output directory; never overwrite input')
    if min(gap,bridge,radius_scale)<=0 or ratio<1 or clearance<0:
        raise ValueError('Invalid tolerances')
    rep=json.loads((assembly/'report.json').read_text()); names=rep['part_names']; attachments=rep['attachments']
    if rep.get('mode')!='root_leaf_multiband_unstitched' or len(names)!=len(set(names)):
        raise ValueError('Expected original root_leaf_multiband_unstitched report')
    if any(Path(n).name!=n or n in ('.','..') for n in names): raise ValueError('Invalid part name')
    roots=[n for n in names if n not in attachments]
    if len(roots)!=1 or any(n not in names or p not in names or n==p for n,p in attachments.items()):
        raise ValueError('Expected one rooted attachment tree')
    root=roots[0]
    # Bottom-up recursion is not needed for this first version: explicit star only.
    if any(p!=root for p in attachments.values()):
        raise ValueError('This first version supports root + direct leaves only')
    anchors=anchors or {}; radii=radii or {}
    if (set(anchors)|set(radii))-set(attachments): raise ValueError('Unknown leaf in anchor/radius')
    if any(r<=0 for r in radii.values()): raise ValueError('Radius must be positive')
    src=resolve_source(rep,sdf_shape).resolve()
    if out==src or out in src.parents or src in out.parents:
        raise ValueError('Output must not overlap original SDF source')
    manifest_path=src/'root_leaves_ownership.json'
    manifest=json.loads(manifest_path.read_text())
    if (manifest.get('adaptation_fingerprint')!=rep.get('adaptation_fingerprint') or
            manifest.get('part_names')!=names or manifest.get('attachments')!=attachments):
        raise ValueError('Original SDF ownership manifest does not match multiband report')
    meshes={n:load(assembly/'riggable_parts'/f'{n}.ply') for n in names}
    references={n:SignedProxy(load(src/'riggable_parts'/f'{n}.ply'),n,allow_open) for n in names}
    report=dict(mode='attachment_local_trim_zipper_experimental', source=str(assembly),sdf_shape=str(src),
                part_names=names, attachments=attachments, input={n:stats(m) for n,m in meshes.items()},
                closed_references={n:p.closed for n,p in references.items()},
                settings=dict(gap=gap,bridge=bridge,ratio=ratio,radius_scale=radius_scale,clearance=clearance),
                loops={}, seams=[], warnings=['Vertex-sampled local signed-distance clipping is approximate.',
                'No global union, no sibling collision resolution, no exhaustive self-intersection check.'])
    for n in attachments:
        report['loops'][n]=loop_data(meshes[n], references[root])[0]
    report['loops'][root]=loop_data(meshes[root])[0]
    out.mkdir(parents=True,exist_ok=False)
    def save(): (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    if inspect:
        report['status']='inspect_only'; save(); print(out/'report.json'); return report
    current=meshes[root].copy(); labels=np.full(len(current.faces),names.index(root),dtype=np.int32)
    regions=[]
    try:
        for n in attachments:
            if n in anchors:
                center=np.asarray(anchors[n],dtype=float); nearest=min(report['loops'][n],key=lambda r:np.linalg.norm(np.asarray(r['center'])-center),default=None)
                base=nearest['radius'] if nearest else 0.; loop=None
            else:
                center,base,loop=choose_anchor(report['loops'][n],n,gap)
            radius=radii.get(n,max(radius_scale*base,2*gap))
            if not np.isfinite(center).all() or not np.isfinite(radius): raise ValueError('Nonfinite anchor/radius')
            # Restrict the cut to root faces. Spatially overlapping ROIs are OK
            # unless the new cut crosses an already stitched root boundary.
            root_id=names.index(root)
            leaf=meshes[n]; leaflabel=np.full(len(leaf.faces),names.index(n),dtype=np.int32)
            a,al,ra=clip_local(current,labels,references[n],center,radius,clearance,root_id=root_id)
            b,bl,rb=clip_local(leaf,leaflabel,references[root],center,radius,clearance)
            a.export(out/f'{n}_parent_trimmed.ply'); b.export(out/f'{n}_leaf_trimmed.ply')
            seam=dict(leaf=n,parent=root,anchor=center.tolist(),radius=float(radius),anchor_loop=loop,
                      parent_trim=ra,leaf_trim=rb)
            report['seams'].append(seam); save()
            current,labels,metrics=stitch_one(a,al,b,bl,center,radius,gap,bridge,ratio,len(names)+len(regions),root_id)
            seam.update(metrics); regions.append((center,radius)); save()
            print(f'[udf stitch] {n} trim={ra["affected_faces"]}/{rb["affected_faces"]} bridge={metrics["bridge_faces"]}',flush=True)
        report['output']=stats(current)
        if report['output']['components']!=1:
            raise ValueError('Result not one edge-connected surface (input fragments may remain)')
        if report['output']['nonmanifold_edges']:
            raise ValueError('Result has nonmanifold edges; inspect preview')
        if not report['output']['winding_consistent']:
            raise ValueError('Result has inconsistent face winding; inspect preview')
        report['status']='stitched_topology_valid_not_collision_certified'
        current.export(out/'riggable_STITCHED_multiband_kept.ply')
        np.savez_compressed(out/'face_ownership.npz',face_owner=labels,
                            owner_names=np.asarray(names+['seam:'+s['leaf'] for s in report['seams']]))
        save(); print(out/'riggable_STITCHED_multiband_kept.ply',flush=True)
    except Exception as e:
        report.update(status='failed',error=str(e),partial_output=stats(current)); save()
        current.export(out/'PARTIAL_NOT_FINAL.ply')
        raise
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assembly',type=Path,required=True,help='Folder containing report.json and riggable_parts/')
    p.add_argument('--out',type=Path,required=True); p.add_argument('--sdf-shape',type=Path)
    p.add_argument('--anchor',nargs=4,action='append',default=[],metavar=('LEAF','X','Y','Z'))
    p.add_argument('--radius',nargs=2,action='append',default=[],metavar=('LEAF','R'))
    p.add_argument('--max-seam-gap',type=float,default=.025); p.add_argument('--max-bridge-edge',type=float,default=.06)
    p.add_argument('--max-perimeter-ratio',type=float,default=2.); p.add_argument('--radius-scale',type=float,default=2.)
    p.add_argument('--clearance',type=float,default=0.,help='Positive value retains extra material near reference boundary')
    p.add_argument('--allow-open-reference',action='store_true'); p.add_argument('--inspect-only',action='store_true')
    a=p.parse_args()
    run(a.assembly,a.out,sdf_shape=a.sdf_shape,anchors={x[0]:list(map(float,x[1:])) for x in a.anchor},
        radii={x[0]:float(x[1]) for x in a.radius},gap=a.max_seam_gap,bridge=a.max_bridge_edge,
        ratio=a.max_perimeter_ratio,radius_scale=a.radius_scale,clearance=a.clearance,
        allow_open=a.allow_open_reference,inspect=a.inspect_only)

if __name__=='__main__': main()
