"""Opt-in durable finished-part fields and slab-wise exact scalar min union.

The journal contains only *final corrected* fields, after existing group blending.
No network inputs or geometry settings are altered. A complete journal can be
recontoured without a checkpoint/model. Incomplete journals are rejected.
"""
import json
import os
import tempfile
from pathlib import Path
from dataclasses import asdict
from time import perf_counter

import numpy as np

from app.dcsdd_stream_crop import NegativeVoxelBounds, make_crop_grid


def _atomic_json(path, data):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    # Persist the directory entry as well as the file, on POSIX filesystems.
    fd = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class FinishedFields:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest_path = self.directory / 'manifest.json'
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest['version'] != 1:
            raise ValueError('Unsupported finished-field journal version')

    @classmethod
    def create(cls, output_folder, grid, plan, config, out_name, *, deformation_manifest=None):
        directory = Path(tempfile.mkdtemp(prefix='sdf_fields_0114-', dir=output_folder))
        # Only extraction options, not model/handle objects from arg.
        opts = {k: v for k, v in config.items() if k.startswith('dcsdd_') or k == 'level'}
        opts.update(surface_extraction='ours', dcsdd_methods=['ours'],
                    sdf_fused_exterior_0087=True,
                    output_folder=str(Path(output_folder).resolve()))
        if opts.get('dcsdd_repo'):
            opts['dcsdd_repo'] = str(Path(opts['dcsdd_repo']).expanduser().resolve())
        manifest = dict(version=1, reso=int(grid.reso), size=float(grid.size),
                        step=float(grid.grid_config['step']),
                        origin=np.asarray(grid.grid_config['origin']).tolist(),
                        level=float(grid.grid_config['level']),
                        plan=asdict(plan), config=opts, out_name=out_name, fields=[])
        if deformation_manifest is not None:
            manifest['shared_deformation_0117'] = str(Path(deformation_manifest).resolve())
        _atomic_json(directory / 'manifest.json', manifest)
        print('[sdf_checkpoint_0114] journal=', directory.resolve(), flush=True)
        return cls(directory)

    def record(self, part, indices, values, *, batch_size=1048576):
        """Commit a field only after both files are completely written and synced."""
        if part not in self.manifest['plan']['part_names']:
            raise ValueError('Unexpected logical part: ' + part)
        if any(f['part'] == part for f in self.manifest['fields']):
            raise ValueError('Duplicate finished field: ' + part)
        idx = np.asarray(indices).reshape(-1)
        val = np.asarray(values).reshape(-1)
        if len(idx) != len(val) or not len(idx) or batch_size <= 0:
            raise ValueError('Empty/mismatched field or invalid batch size')
        if not np.issubdtype(idx.dtype, np.integer):
            raise ValueError('Field indices must be integers')
        n = self.manifest['reso'] + 1
        bounds = NegativeVoxelBounds(n, self.manifest['level'])
        stem = f"part_{len(self.manifest['fields']):03d}"
        ip = self.directory / (stem + '.i64')
        vp = self.directory / (stem + '.f64')
        started = perf_counter()
        prev = -1
        with ip.open('xb') as fi, vp.open('xb') as fv:
            for i in range(0, len(idx), batch_size):
                x = np.asarray(idx[i:i+batch_size], dtype=np.int64)
                y = np.asarray(val[i:i+batch_size], dtype=np.float64)
                if (x[0] <= prev or x[-1] >= n**3 or
                        np.any(x[1:] <= x[:-1]) or not np.all(np.isfinite(y))):
                    raise ValueError('Invalid sorted indices or nonfinite SDF')
                bounds.add(x, y)
                x.tofile(fi)
                y.tofile(fv)
                prev = int(x[-1])
            for f in (fi, fv):
                f.flush()
                os.fsync(f.fileno())
                if os.fstat(f.fileno()).st_size != len(idx) * 8:
                    raise IOError('Incomplete checkpoint write')
        entry = dict(part=part, indices=ip.name, values=vp.name, count=len(idx),
                     neg_lo=bounds.lo.tolist() if bounds.count else None,
                     neg_hi=bounds.hi.tolist() if bounds.count else None)
        self.manifest['fields'].append(entry)
        _atomic_json(self.manifest_path, self.manifest)
        print('[sdf_checkpoint_0114] committed part=', part, 'samples=', len(idx),
              'seconds=', f'{perf_counter()-started:.3f}', flush=True)
        return len(idx)

    def require_complete(self):
        expected = set(self.manifest['plan']['part_names'])
        actual = [f['part'] for f in self.manifest['fields']]
        if set(actual) != expected or len(actual) != len(expected):
            raise RuntimeError(f'Incomplete journal; missing parts: {sorted(expected-set(actual))}')
        for entry in self.manifest['fields']:
            for key in ('indices', 'values'):
                if (self.directory / entry[key]).stat().st_size != entry['count'] * 8:
                    raise IOError('Truncated checkpoint field: ' + entry[key])

    def arrays(self, entry):
        return tuple(np.memmap(self.directory / entry[k], dtype=t, mode='r',
                               shape=(entry['count'],))
                     for k, t in [('indices', np.int64), ('values', np.float64)])

    def compose(self, global_grid, *, band, bounds_fn, batch_size=1048576,
                slab_samples=16_777_216, max_ram_samples=100_000_000):
        """Replay in global z order into contiguous crop slabs, preserving mask.

        Each slab is composed in ordinary RAM. Each output slab is written once.
        All positive support samples inside the legacy crop are retained, even
        >10 values. Unknown samples alone retain +10 and empty=True.
        """
        self.require_complete()
        m = self.manifest
        if (global_grid.reso != m['reso'] or global_grid.grid_config['step'] != m['step']
                or not np.array_equal(global_grid.grid_config['origin'], m['origin'])
                or global_grid.grid_config['level'] != m['level']):
            raise ValueError('Checkpoint/grid geometry mismatch')
        if batch_size <= 0 or slab_samples <= 0:
            raise ValueError('Batch and slab sizes must be positive')
        n = m['reso'] + 1
        entries = m['fields']
        neg = [f for f in entries if f['neg_lo'] is not None]
        if not neg:
            raise RuntimeError('No evaluated negative SDF samples')
        lo = np.min([f['neg_lo'] for f in neg], axis=0)
        hi = np.max([f['neg_hi'] for f in neg], axis=0)
        pad = int(np.ceil(float(band) / m['step'])) + 2
        starts, side = bounds_fn(lo, hi, n, pad)
        starts = np.asarray(starts, dtype=np.int64)
        side = int(side)
        crop = make_crop_grid(global_grid, starts, side,
                              max_ram_samples=max_ram_samples, defer_disk_fill=True)
        sources = [self.arrays(f) for f in entries]
        plane = side * side
        z_batch = max(1, slab_samples // plane)
        valid_count = 0
        started = perf_counter()
        print('[sdf_checkpoint_0114] composing crop=', side, 'start=', starts.tolist(),
              'slab_z=', z_batch, 'samples=', side**3, flush=True)
        for z0 in range(0, side, z_batch):
            z1 = min(z0 + z_batch, side)
            field = np.full((z1-z0)*plane, 10., dtype=np.float64)
            empty = np.ones(len(field), dtype=bool)
            lower = int(starts[2]+z0)*n*n
            upper = int(starts[2]+z1)*n*n
            for indices, values in sources:
                a = int(np.searchsorted(indices, lower, side='left'))
                b = int(np.searchsorted(indices, upper, side='left'))
                for i in range(a, b, batch_size):
                    ids = indices[i:min(i+batch_size,b)]
                    x = ids % n - starts[0]
                    y = (ids // n) % n - starts[1]
                    keep = (x >= 0) & (x < side) & (y >= 0) & (y < side)
                    if not np.any(keep):
                        continue
                    z = ids[keep] // (n*n) - starts[2] - z0
                    local = x[keep] + side*y[keep] + plane*z
                    candidate = values[i:min(i+batch_size,b)][keep]
                    field[local] = np.where(empty[local], candidate,
                                            np.minimum(field[local], candidate))
                    empty[local] = False
            crop.val_grid[z0*plane:z1*plane] = field
            crop.empty_marks[z0*plane:z1*plane] = empty
            valid_count += len(empty) - int(np.count_nonzero(empty))
        crop._deferred_initialization = False
        for arr in (crop.val_grid, crop.empty_marks):
            if isinstance(arr, np.memmap):
                arr.flush()
        print('[sdf_checkpoint_0114] composed valid=', valid_count,
              'seconds=', f'{perf_counter()-started:.3f}', flush=True)
        return crop, valid_count
