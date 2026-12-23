"""Chunked support calibration and clamp must match the original full pass."""
import contextlib
import io
import tempfile
import unittest
import numpy as np
from app.agent_3dvec_base import AgentBase

class SupportChunked0113(unittest.TestCase):
    def test_exact_parity_boundaries_nonfinite_and_fallback(self):
        rng = np.random.default_rng(113)
        n = 16003
        agent = AgentBase()
        for dtype in (np.float32, np.float64):
            sl = rng.normal(size=(n, 3)).astype(dtype)
            coords = rng.uniform(-.01, 1.01, n).astype(np.float64)
            coords[:49] = np.linspace(0, 1, 49)
            coords[49:52] = [np.nan, np.inf, -np.inf]
            sl[53:55, 1] = [np.nan, np.inf]
            pred = rng.uniform(-.09, .09, n).astype(dtype)
            pred[:49] = 0
            pred[55:58] = [np.nan, np.inf, -np.inf]
            for vals in (pred, pred + dtype(.017), np.ones(n, dtype=dtype)):
                for chunk in (127, 4096, n+1):
                    with self.subTest(dtype=dtype, chunk=chunk), np.errstate(invalid='ignore'), contextlib.redirect_stdout(io.StringIO()):
                        data = dict(samples_local=sl, coords=coords)
                        before = vals.copy()
                        ref = agent.clamp_pred_sdf_by_support(vals, data, rho_limit=.92, positive_value=.8, verbose=True)
                        got = agent.clamp_pred_sdf_by_support(vals, data, rho_limit=.92, positive_value=.8, verbose=True, chunk_size=chunk)
                        for a,b in zip(ref, got):
                            self.assertEqual(a.dtype, b.dtype)
                            np.testing.assert_array_equal(a,b)
                        np.testing.assert_array_equal(vals, before)

    def test_memmap_inputs_and_single_row(self):
        agent = AgentBase()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            rng = np.random.default_rng(22)
            sl = np.memmap(tmp+'/sl', dtype='float64', mode='w+', shape=(3000,3))
            sl[:] = rng.normal(size=sl.shape)
            pred = np.memmap(tmp+'/pred', dtype='float32', mode='w+', shape=(3000,))
            pred[:] = rng.normal(0,.01,3000)
            coords = np.linspace(0,1,3000)
            for n in (1, 3000):
                data = dict(samples_local=sl[:n], coords=coords[:n])
                ref = agent.clamp_pred_sdf_by_support(pred[:n], data)
                got = agent.clamp_pred_sdf_by_support(pred[:n], data, chunk_size=19)
                for a,b in zip(ref,got):
                    np.testing.assert_array_equal(a,b)

    def test_float32_coordinate_fallback(self):
        agent = AgentBase()
        coords = np.linspace(0, 1, 49, dtype=np.float32)
        data = dict(coords=coords, samples_local=np.ones((49,3), dtype=np.float32))
        pred = np.zeros(49, dtype=np.float32)
        with contextlib.redirect_stdout(io.StringIO()) as log:
            ref = agent.clamp_pred_sdf_by_support(pred, data)
            got = agent.clamp_pred_sdf_by_support(pred, data, chunk_size=7)
        self.assertNotIn('sdf_support_chunked_0113', log.getvalue())
        for a,b in zip(ref,got):
            np.testing.assert_array_equal(a,b)
