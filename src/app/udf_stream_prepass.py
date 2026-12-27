"""Bounded UDF support-cloud writer; no dense scalar field is required."""
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np


def settings():
    enabled = os.environ.get('UDF_STREAM_PREPASS_0115', '0')
    if enabled not in ('0', '1'):
        raise ValueError('UDF_STREAM_PREPASS_0115 must be 0 or 1')
    override = os.environ.get('UDF_PREPASS_RESOLUTION', '')
    if override and (int(override) < 2 or enabled != '1'):
        raise ValueError('UDF_PREPASS_RESOLUTION requires streaming and resolution >= 2')
    batch = int(os.environ.get('UDF_PREPASS_BATCH_SIZE', '32768'))
    if batch < 1:
        raise ValueError('UDF_PREPASS_BATCH_SIZE must be positive')
    return enabled == '1', int(override) if override else None, batch


class SupportClouds:
    """Keep exact finite/near bounds in float64; stream PLY payloads as float32.

    All points satisfying each original strict band are retained, in iterator
    order. Only diagnostic percentiles are omitted (they require all values).
    """
    def __init__(self, folder, prefix, config):
        self.folder = Path(folder)
        self.prefix = prefix
        self.config = config
        self.bands = tuple(float(b) for b in config.get('udf_debug_bands', [0.01, 0.02, 0.03, 0.05])) if config.get('udf_export_near_points', True) else ()
        if len(set(f'{b:.3f}' for b in self.bands)) != len(self.bands):
            raise ValueError('Duplicate UDF debug band filenames')
        self.domain_band = float(config.get('udf_domain_band', 0.05))
        self.counts = {b: 0 for b in self.bands}
        self.count = self.near_count = 0
        self.lo = np.full(3, np.inf); self.hi = np.full(3, -np.inf)
        self.near_lo = self.lo.copy(); self.near_hi = self.hi.copy()
        self.vmin = np.inf; self.vmax = -np.inf

    def __enter__(self):
        self.folder.mkdir(parents=True, exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(prefix='.udf-prepass-', dir=self.folder)
        return self

    def __exit__(self, *exc):
        self.tmp.cleanup()

    def _raw(self, b):
        return Path(self.tmp.name) / f'{b:.3f}.xyz'

    def add(self, points, values):
        p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        v = np.maximum(np.asarray(values, dtype=np.float64).reshape(-1), 0.0)
        if len(p) != len(v):
            raise ValueError('UDF streamed prepass point/value mismatch')
        finite = np.isfinite(v)
        if not finite.any():
            return
        self.count += int(finite.sum())
        self.lo = np.minimum(self.lo, p[finite].min(axis=0))
        self.hi = np.maximum(self.hi, p[finite].max(axis=0))
        self.vmin = min(self.vmin, float(v[finite].min()))
        self.vmax = max(self.vmax, float(v[finite].max()))
        near = finite & (v < self.domain_band)
        if near.any():
            self.near_count += int(near.sum())
            self.near_lo = np.minimum(self.near_lo, p[near].min(axis=0))
            self.near_hi = np.maximum(self.near_hi, p[near].max(axis=0))
        for b in self.bands:
            mask = finite & (v < b)
            n = int(mask.sum())
            if n:
                with self._raw(b).open('ab') as f:
                    np.asarray(p[mask], dtype='<f4').tofile(f)
                self.counts[b] += n

    def finish(self):
        if not self.count:
            raise RuntimeError('No finite model UDF values in streamed prepass')
        if self.near_count >= int(self.config.get('udf_domain_min_points', 128)) and self.near_count:
            lower, upper = self.near_lo, self.near_hi
            source, count = f'UDF<{self.domain_band:g}', self.near_count
        else:
            lower, upper = self.lo, self.hi
            source, count = 'full localized support', self.count
        center = 0.5 * (lower + upper)
        half = max(0.5 * float(np.max(upper-lower)) * (1.0+float(self.config.get('udf_domain_padding', 0.15))),
                   float(self.config.get('udf_domain_min_half', 1e-4)))
        for b, n in self.counts.items():
            dest = self.folder / f'{self.prefix}_near_{b:.3f}.ply'
            print(f'[udf near] band={b:.6g} count={n}', flush=True)
            if not n:
                if dest.exists(): dest.unlink()
                continue
            raw = self._raw(b)
            if raw.stat().st_size != n*12:
                raise RuntimeError('Incomplete UDF support cloud')
            temp = Path(self.tmp.name) / f'{b:.3f}.ply'
            with temp.open('wb') as out, raw.open('rb') as src:
                out.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {n}\nproperty float x\nproperty float y\nproperty float z\nend_header\n').encode('ascii'))
                shutil.copyfileobj(src, out, length=4*1024*1024)
            os.replace(temp, dest)
            raw.unlink()
        print('[udf prepass 0115] finite=', self.count, 'range=', (self.vmin,self.vmax), flush=True)
        print('[udf domain]', f'source={source}', f'n={count}', f'center={center}', f'half={half:.6g}', flush=True)
        return center, half
