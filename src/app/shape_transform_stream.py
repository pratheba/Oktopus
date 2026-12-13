"""Bounded shape-transform inference and one-pass prediction replay.

This path deliberately reuses the same cylinder box union, localizer, detail
mapping and SDF inference as the dense transform. Only storage and chunking
change. DCSDD receives the existing padded *cubic* crop, not a resampled grid.
"""
import os
import shutil
import tempfile
from time import perf_counter

import numpy as np

from dcsdd_stream_crop import (
    NegativeVoxelBounds, make_crop_grid, write_global_chunk_to_crop,
)

_RECORD = np.dtype([('index', '<i8'), ('value', '<f8')])


def stream_compatible(surface, methods):
    """Only native-coordinate DCSDD methods; no legacy native MC axis flip."""
    surface = str(surface).lower()
    if surface in {'ours', 'dc', 'mc_ref'}:
        return True
    if surface not in {'run_ours', 'dcsdd', 'dc_sdd', 'all', 'dcsdd_all', 'bench'}:
        return False
    if isinstance(methods, str):
        methods = [m.strip() for m in methods.split(',') if m.strip()]
    return bool(methods) and set(methods) <= {'ours', 'dc', 'mc_ref'}


def iter_localized_curve(curve, grid, batch_size):
    # Match CurveHandle.filter_grid's update order and default localizer.
    curve.core.update_coords()
    curve.core.update_frame()
    for idx in curve.cyl_mesh.iter_filter_grid_indices(grid, batch_size=batch_size):
        data, inside = curve.core.localize_samples(grid.idx2pts(idx))
        accepted = idx[inside]
        if len(accepted):
            yield data, accepted


def compose_transform_crop(global_grid, chunks, *, crop_bounds, band, level,
                           replay_batch_size=262144, max_crop_gib=64.0):
    """Consume (indices, SDF) chunks once; compose their minimum in a crop.

    Since the transform combines curves by minimum with +10 background, the
    final negative support is precisely the union of each curve's negatives
    (finite values, level < 10). Reject nonfinite predictions rather than
    silently violate that invariant. Store positives too: they are needed
    for identical field values in the crop and safe-field preparation.
    """
    if not global_grid.geometry_only or not global_grid.memmap_dir:
        raise ValueError('Streaming transform needs a geometry-only grid and scratch directory')
    if not np.isfinite(level) or level >= 10:
        raise ValueError('Streaming transform requires finite level < +10 background')
    if replay_batch_size < 1 or not np.isfinite(max_crop_gib) or max_crop_gib <= 0:
        raise ValueError('Invalid transform replay batch size or crop memory budget')
    n1 = int(global_grid.reso) + 1
    step = float(global_grid.grid_config['step'])
    bounds = NegativeVoxelBounds(n1, level)
    scratch = global_grid.memmap_dir
    os.makedirs(scratch, exist_ok=True)
    count = 0
    started = perf_counter()
    pad = int(np.ceil(band / step)) + 2

    def checked_crop():
        neg_lo, neg_hi = bounds.bounds()
        starts, side = crop_bounds(neg_lo, neg_hi, n1, pad)
        # Heuristic budget for Python/NumPy input + safe field + masks + EDT
        # temporaries. Not an upper bound on the external C++ contourer.
        samples = int(side) ** 3
        estimated_gib = 64 * samples / 2**30
        if estimated_gib > max_crop_gib:
            raise MemoryError(f'Shape-transform DCSDD crop {side}^3 exceeds the '
                              f'configured {max_crop_gib:g} GiB estimated Python budget '
                              f'({estimated_gib:.2f} GiB). Use a larger RAM job and '
                              '--shape-transform-max-crop-gib, or lower resolution. '
                              'Native DCSDD requires additional memory.')
        return starts, side, samples, estimated_gib

    # TemporaryFile is removed on close, including ordinary Python errors.
    # Use one sequential file, not thousands of per-batch files.
    with tempfile.TemporaryFile(dir=scratch) as replay:
        for number, (idx, val) in enumerate(chunks, 1):
            idx = np.asarray(idx, dtype=np.int64).reshape(-1)
            val = np.asarray(val, dtype=np.float64).reshape(-1)
            if len(idx) != len(val) or not np.all(np.isfinite(val)):
                raise ValueError('Invalid or nonfinite shape-transform SDF predictions')
            bounds.add(idx, val)
            # Negative bounds can only grow under minimum composition. Fail
            # early if the final cubic crop is already too big.
            if bounds.count:
                checked_crop()
            if len(idx) == 0:
                continue
            if shutil.disk_usage(scratch).free < len(idx) * _RECORD.itemsize:
                raise RuntimeError('Insufficient scratch space for shape-transform replay')
            records = np.empty(len(idx), dtype=_RECORD)
            records['index'], records['value'] = idx, val
            records.tofile(replay)
            count += len(records)
            if number % 128 == 0:
                print(f'[shape stream] chunks={number} accepted={count} '
                      f'replay_gib={count * _RECORD.itemsize / 2**30:.2f} '
                      f'elapsed_s={perf_counter()-started:.1f}', flush=True)
        neg_lo, neg_hi = bounds.bounds()
        starts, side, samples, estimated_gib = checked_crop()
        coord_gib = 24 * samples / 2**30
        print(f'[shape stream crop] global={n1}^3 crop={side}^3 '
              f'start={starts.tolist()} negative_bbox={neg_lo.tolist()}..{neg_hi.tolist()} '
              f'pad={pad} predictions={count} coords_gib={coord_gib:.2f} '
              f'python_working_estimate_gib={estimated_gib:.2f}', flush=True)
        if samples > 100_000_000 and shutil.disk_usage(scratch).free < 9 * samples:
            raise RuntimeError('Insufficient scratch space for cropped SDF and marks')
        crop = make_crop_grid(global_grid, starts, side)
        replay.seek(0)
        written = read = 0
        while read < count:
            rec = np.fromfile(replay, dtype=_RECORD, count=min(replay_batch_size, count-read))
            if len(rec) == 0:
                raise IOError('Unexpected EOF in shape-transform replay')
            read += len(rec)
            # Across curves and within a replay batch indices may repeat.
            # The existing overwrite helper gains an explicit minimum mode.
            written += write_global_chunk_to_crop(
                crop, rec['index'], rec['value'], n1=n1, starts=starts,
                mode='minimum')
        if read != count:
            raise IOError('Shape-transform replay count mismatch')
        print(f'[shape stream crop] replayed={read} in_crop={written} '
              f'elapsed_s={perf_counter()-started:.1f}', flush=True)
        return crop
