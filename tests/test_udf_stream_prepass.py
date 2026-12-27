import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import trimesh

spec = importlib.util.spec_from_file_location('udf_stream_prepass', Path(__file__).resolve().parents[1] / 'src/app/udf_stream_prepass.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)

class StreamPrepassTests(unittest.TestCase):
    def test_exact_bounds_and_clouds(self):
        rng = np.random.default_rng(42)
        p = rng.normal(size=(500, 3)); v = rng.uniform(-0.02, .10, len(p))
        v[:6] = [np.nan, np.inf, .01, .02, .03, .05]
        vals = np.maximum(v, 0); finite = np.isfinite(vals)
        for min_points in (1, 1000):
            with tempfile.TemporaryDirectory() as d:
                cfg = {'udf_domain_min_points': min_points}
                with mod.SupportClouds(d, '0_test', cfg) as w:
                    for i in range(0,len(p),17): w.add(p[i:i+17],v[i:i+17])
                    center, half = w.finish()
                near = finite & (vals < .05)
                points = p[near] if near.sum() >= min_points else p[finite]
                lo, hi = points.min(0), points.max(0)
                np.testing.assert_array_equal(center,(lo+hi)*.5)
                self.assertEqual(half, .5*float(np.max(hi-lo))*1.15)
                for b in (.01,.02,.03,.05):
                    actual = trimesh.load(str(Path(d)/f'0_test_near_{b:.3f}.ply'), process=False).vertices
                    np.testing.assert_array_equal(actual,p[finite & (vals<b)].astype(np.float32))
                self.assertFalse(list(Path(d).glob('.udf-prepass-*')))
    def test_no_finite(self):
        with tempfile.TemporaryDirectory() as d:
            with mod.SupportClouds(d,'0_test',{}) as w:
                w.add(np.zeros((2,3)),[np.nan,np.inf])
                with self.assertRaises(RuntimeError): w.finish()
    def test_settings(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(mod.settings(),(False,None,32768))
        with patch.dict(os.environ,{'UDF_STREAM_PREPASS_0115':'1','UDF_PREPASS_RESOLUTION':'512'},clear=True):
            self.assertEqual(mod.settings(),(True,512,32768))
        with patch.dict(os.environ,{'UDF_PREPASS_RESOLUTION':'512'},clear=True):
            with self.assertRaises(ValueError): mod.settings()
    def test_wrap_stream_callback_parity(self):
        import contextlib, io
        from test_puffer_bounded_wrap_0050a import PufferWrapStagingTests
        from test_sdf_wrap_after_gate_0042 import wrap_radius_stub
        import ngc.pwla_curve._localize as localize_module
        from utils.mc_utils import MCGrid
        fixture = PufferWrapStagingTests(); fixture.setUp()
        for wrap in (True, False):
            args = dict(fixture.args, wrap_radius=wrap, rigid_radius=not wrap)
            with tempfile.TemporaryDirectory() as d:
                grid = MCGrid(dict(reso=fixture.grid.reso,size=fixture.grid.size,level=0.,geometry_only=True,memmap_dir=d))
                seen = []
                def callback(acc, idx, av): seen.append((acc, idx.copy(), av))
                with patch.object(localize_module, 'interpolate_wrap_radius1', wrap_radius_stub), contextlib.redirect_stdout(io.StringIO()):
                    ref = fixture.curve.filter_grid_adapt(fixture.grid,args)
                    fixture.curve.filter_grid_adapt(grid,dict(args,dcsdd_bounded_filtering=True,sdf_stream_combined_wrap=True,dcsdd_filter_batch_size=43,_dcsdd_stream_callback=callback))
                np.testing.assert_array_equal(np.concatenate([t[1] for t in seen]),ref[2])
                for ref_data, slot in ((ref[0],0),(ref[1],2)):
                    for k,v in ref_data.items():
                        if isinstance(v,np.ndarray):
                            np.testing.assert_array_equal(np.concatenate([t[slot][k] for t in seen]),v,err_msg=k)
                self.assertIsNone(grid.val_grid)
                self.assertIsNone(grid.empty_marks)
                self.assertFalse(hasattr(grid,'_bounded_scratch'))

if __name__ == '__main__': unittest.main()
