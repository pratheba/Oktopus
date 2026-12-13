#!/usr/bin/env python3
"""CPU regression checks; no trained checkpoint or DCSDD extension required.

Uses the actual CurveHandle localizer, stretch/material mapping, MCGrid and
DCSDD safe-field preparation. An analytic predictor stands in for the trained
neural network; use real boot checkpoint runs to check final mesh parity.
"""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT/'src', ROOT/'src/app', ROOT/'src/ngc'):
    sys.path.insert(0, str(p))

import numpy as np
from curve_handle import CurveHandle
from utils.mc_utils import MCGrid
from agent_3dvec_sdf import AgentSDF
from agent_3dvec_sdf_dc import AgentSDFDC
from shape_transform_stream import compose_transform_crop, iter_localized_curve, stream_compatible


def make_curve(name, offset, scale):
    n = 7
    points = np.stack([np.linspace(-.24, .24, n),
                       np.linspace(.10, .14, n),
                       np.linspace(-.20, -.18, n)], axis=1) + offset
    curve = CurveHandle(dict(
        name=name, idx=0, keypoints=points,
        radius_train=np.full((n, 2), .08),
        radius_cylinder=np.full((n, 2), .12),
        frames=np.repeat(np.eye(3)[None], n, axis=0),
        key_wrap_radius=np.full((n, 24), .08),
        wrap_s_bins=np.linspace(0, 1, n),
        wrap_theta_bins=np.linspace(-np.pi, np.pi, 24, endpoint=False),
        inference_cylinder_radius_scale=1,
        inference_cylinder_radius_add=0,
    ))
    spec = dict(coords=[0, .2, .5, .8, 1], scales=[1, 1, scale, 1, 1],
                detail_tile_region='auto', detail_tiles='auto',
                inverse_stretch_base=True, detail_seam_match=True)
    curve.stretch(spec['scales'], spec['coords'])
    curve.update()
    return curve, spec


def mapped(curve, spec, data):
    with contextlib.redirect_stdout(io.StringIO()):
        return AgentSDF._transform_tile_detail(data, spec, curve.transform_length_ratio, curve)


def analytic(data):
    # Use all of the actual seam/base mapping outputs in a deterministic
    # per-point test function. This is not a neural checkpoint or its output.
    base = .08 * (data['rho_n'] - .7) + .002 * np.sin(7 * data['coords_base'])
    detail = lambda s: .004 * np.sin(19*s + data['angles'])
    p = data['detail_seam_primary_weight']
    w = data['detail_tile_weight']
    tile = p*detail(data['coords_detail']) + (1-p)*detail(data['coords_detail_alt'])
    return base + (1-w)*detail(data['coords_base']) + w*tile


class TestShapeTransformStream(unittest.TestCase):
    def run_parity(self, resolution):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = dict(reso=resolution, size=1.2, level=0.)
            dense = MCGrid(cfg)
            geo = MCGrid(dict(cfg, geometry_only=True, memmap_dir=tmp))
            self.assertIsNone(geo.val_grid)
            curves = [make_curve('stretch', [0., 0., 0.], 1.8),
                      make_curve('shrink', [.05, .06, .01], .55)]
            accepted = []
            for curve, spec in curves:
                data, idx = curve.filter_grid(dense)
                data = mapped(curve, spec, data)
                dense.update_grid(analytic(data), idx, mode='minimum', mark=True)
                accepted.append((data, idx))

            def chunks():
                for (curve, spec), (baseline, idx) in zip(curves, accepted):
                    offset = 0
                    # Deliberately tiny batch to stress boundary conditions.
                    for data, indices in iter_localized_curve(curve, geo, 4096):
                        data = mapped(curve, spec, data)
                        end = offset + len(indices)
                        np.testing.assert_array_equal(indices, idx[offset:end])
                        for k in baseline:
                            np.testing.assert_allclose(data[k], baseline[k][offset:end],
                                                       atol=2e-11, rtol=2e-11, err_msg=k)
                        offset = end
                        yield indices, analytic(data)
                    self.assertEqual(offset, len(idx))

            step = geo.grid_config['step']
            band = AgentSDFDC._dcsdd_band(step, {})
            crop = compose_transform_crop(geo, chunks(),
                       crop_bounds=AgentSDFDC._crop_cube_bounds, band=band,
                       level=0., replay_batch_size=3333)
            n1, side = resolution+1, crop.reso+1
            self.assertLess(side, n1)
            expected_lo, expected_hi = AgentSDFDC._negative_bbox(
                dense.val_grid, dense.empty_marks, n1, 0.)
            expected_start, expected_side = AgentSDFDC._crop_cube_bounds(
                expected_lo, expected_hi, n1, int(np.ceil(band/step))+2)
            self.assertEqual(side, expected_side)
            np.testing.assert_array_equal(crop.crop_start_global, expected_start)
            sl = tuple(slice(int(x), int(x)+side) for x in expected_start)
            def expected(values):
                return values.reshape((n1,)*3, order='F')[sl].ravel(order='F')
            np.testing.assert_allclose(crop.val_grid, expected(dense.val_grid),
                                       atol=2e-11, rtol=2e-11)
            np.testing.assert_array_equal(crop.empty_marks, expected(dense.empty_marks))
            # Compare actual DCSDD safe-field preparation, including EDT fill.
            safe_dense = AgentSDFDC._prepare_dcsdd_field(
                dense.val_grid, dense.empty_marks, n1, step, 0., {})
            safe_crop = AgentSDFDC._prepare_dcsdd_field(
                crop.val_grid, crop.empty_marks, side, step, 0., {})
            np.testing.assert_allclose(safe_crop, expected(safe_dense), atol=2e-11, rtol=2e-11)
            # Compare physical coordinates including asymmetric crop origin.
            indices = np.array([0, side-1, side**3-1], dtype=np.int64)
            x, y, z = indices % side, (indices//side)%side, indices//side**2
            x, y, z = np.array([x,y,z]) + expected_start[:, None]
            np.testing.assert_allclose(crop.idx2pts(indices),
                dense.idx2pts(x+n1*(y+n1*z)), atol=1e-14, rtol=0.)
            print(f'PASS r{resolution}: real localized coordinates, seam mapping, '
                  f'crop field, masks, EDT safe field and world coordinates')

    def test_r128(self):
        self.run_parity(128)

    def test_r256(self):
        self.run_parity(256)

    def test_2048_sparse_indices_and_guard(self):
        # No full-size allocation: only geometry, a few replay records and a
        # tiny crop, including global indices too large for 32-bit integers.
        with tempfile.TemporaryDirectory() as tmp:
            g = MCGrid(dict(reso=2048, size=1.2, level=0.,
                            geometry_only=True, memmap_dir=tmp))
            n1 = g.reso+1
            def ix(x, y, z):
                return x + n1*(y + n1*z)
            idx = np.array([ix(1500, 1300, 1400), ix(1501, 1300, 1400)], dtype=np.int64)
            self.assertGreater(idx[0], 2**32)
            kwargs = dict(crop_bounds=AgentSDFDC._crop_cube_bounds,
                          band=AgentSDFDC._dcsdd_band(g.grid_config['step'], {}),
                          level=0.)
            crop = compose_transform_crop(g, [(idx, np.array([-.02, .02]))], **kwargs)
            self.assertLess(crop.reso, 32)
            self.assertEqual((~crop.empty_marks).sum(), 2)
            self.assertEqual(crop.val_grid.min(), -.02)
            local_idx = np.flatnonzero(~crop.empty_marks)
            np.testing.assert_allclose(crop.idx2pts(local_idx), g.idx2pts(idx), atol=1e-14)
            with self.assertRaises(MemoryError):
                compose_transform_crop(g, [(np.array([0, ix(2048,2048,2048)]),
                                            np.array([-.1,-.1]))], **kwargs)
            print('PASS r2048: 64-bit indices, small sparse crop, oversized-crop rejection')

    def test_overlap_and_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            geo = MCGrid(dict(reso=16, size=1., level=0., geometry_only=True, memmap_dir=tmp))
            idx = np.array([8 + 17*(8+17*8)])
            # Repeated index across records and within the same replay batch.
            def chunks():
                yield idx, np.array([-.8])
                yield idx, np.array([.1])
                yield idx, np.array([-.5])
            kwargs = dict(crop_bounds=AgentSDFDC._crop_cube_bounds,
                          band=.3, level=0., replay_batch_size=3)
            crop = compose_transform_crop(geo, chunks(), **kwargs)
            self.assertEqual(crop.val_grid.min(), -.8)
            self.assertEqual((~crop.empty_marks).sum(), 1)
            with self.assertRaises(MemoryError):
                compose_transform_crop(geo, chunks(), max_crop_gib=1e-9, **kwargs)
            with self.assertRaises(ValueError):
                compose_transform_crop(geo, [(idx, np.array([np.nan]))], **kwargs)
            with self.assertRaises(RuntimeError):
                compose_transform_crop(geo, [(idx, np.array([.1]))], **kwargs)
            self.assertTrue(stream_compatible('ours', 'mc,dc'))
            self.assertTrue(stream_compatible('run_ours', 'ours,dc'))
            self.assertFalse(stream_compatible('run_ours', 'mc,ours'))
            self.assertFalse(stream_compatible('mc', 'ours'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
