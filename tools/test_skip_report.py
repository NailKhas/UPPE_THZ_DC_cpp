"""Reduced log fixture only; no propagation or checkpoint resume."""
from pathlib import Path
import math
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from test_ab_nl_ftz import bc, fixture


class SkipReport(unittest.TestCase):
    def test_axes_from_solver_text(self):
        with tempfile.TemporaryDirectory() as td:
            res = Path(td)
            h = np.zeros(1, bc.HEADERS[10])[0]
            h["nR_active"], h["nR_THz"] = 3, 4
            run = SimpleNamespace(res=res, h=h)
            for name, length in (("krO1", 2), ("krO_g001", 2), ("krT", 3)):
                np.savetxt(res / (name + ".dat"), np.arange(1, length + 1), header="kr(1/a0)", comments="")
            for name, dw in (("wO2", 4.), ("wT2", 0.5)):
                np.savetxt(res / (name + ".dat"), [[1, -8], [2, -8 + dw]], header="it Frequency", comments="")
            for gen in (0, 1):
                h["radial_generation"] = gen
                for band, length, dw in (("E_O", 2, 4.), ("E_T", 3, 0.5)):
                    k, step = bc.spectral_axes(run, band)
                    np.testing.assert_array_equal(k, np.arange(1, length + 1))
                    self.assertEqual(step, dw)

    def test_spectral_quadrature_and_wrapped_phase(self):
        kr = np.array([1., 3., 5.])
        a = np.array([-1-1j, 0., 1e-20, 2., 0., 1.])
        b = np.array([-1+1j, 0., -1e-20, 2., 0., 0.])
        def metrics():
            return bc.cylindrical_metrics(a, b, kr, 3., bc.field_diff(a, b).ref, 1e-6)
        err, rel, phase, count, lost = metrics()
        self.assertAlmostEqual(err, math.sqrt(54))
        self.assertAlmostEqual(rel, math.sqrt(54 / 114))
        self.assertAlmostEqual(phase, math.pi / 2)
        self.assertEqual((count, lost), (2, 1))
        a[:] = 0.
        self.assertEqual(metrics()[1:], (None, None, 0, 0))
        a[0], b[:] = 1e-310, 0
        self.assertAlmostEqual(metrics()[1], 1.)

    def test_workloads_and_counts(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            fixture(path, 3)
            log = path / "log.txt"
            original = log.read_text()
            for profile in (False, True):
                text = original
                for i, flags in enumerate(("0 kw_THz=0", "1 kw_THz=1", "0 kw_THz=1"), 1):
                    extra = f"THz outputs: full_snapshot={flags}"
                    if profile:
                        for rk, calls in ((1, 24), (2, 28)):
                            extra += f"\nNL diagnostics: rk={rk} fft_calls={calls} skip_zero_plasma=1"
                    text = text.replace(f"Step {i}\n", f"Step {i}\n{extra}\n")
                log.write_text(text)
                run = bc.Run(path, server=True)
                lines = []
                bc.timings(lines, "on", run, run)
                del run  # close the checkpoint memmaps before TemporaryDirectory cleanup on Windows
                result = "\n".join(lines)
                self.assertIn("| first: ordinary | 1 | 999 |", result)
                self.assertIn("| full snapshot + kw | 1 | 8 |", result)
                # Final step: 8 s, 0.05 cm; NL=4 s for 2*10 stage-rows.
                self.assertIn("| kw only | 1 | 8 | 8 | 4 | 4 | 160 | 200 | "
                              + ("52" if profile else "n/a") + " |", result)


if __name__ == "__main__":
    unittest.main()
