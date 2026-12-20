import unittest

import numpy as np
import pandas as pd

from hc.experiments import observations_from_state
from hc.figure_data import geometry_data
from hc.io import ROOT, configuration

REF = ROOT / "reference"
KEYS = ["h0", "h1", "tc", "d_ccm"]


class ObservationSymmetry(unittest.TestCase):
    def test_reflection(self):
        state = np.array([[1, 2, 3, 5, 6, 7], [1, 2, 3, -5, -6, 7]], dtype=float)
        for a in (1, 30, 100):
            xy = observations_from_state(state, a)
            np.testing.assert_array_equal(xy[:, 0], state[:, 0])
            np.testing.assert_allclose(xy[:, 1], [7 + 5 / a, 7 - 5 / a])
        for a in (0, 0.03, np.nan, np.inf):
            with self.assertRaises(ValueError):
                observations_from_state(state, a)

    def test_stationary_grid_and_direction(self):
        cfg = configuration()["stationary"]
        self.assertEqual(cfg["a"], list(range(1, 101)))
        runs = pd.read_csv(REF / "fig3_symmetry.csv").set_index(["a", "seed"])
        grid = pd.MultiIndex.from_product([cfg["a"], cfg["seeds"]], names=["a", "seed"])
        pd.testing.assert_index_equal(runs.sort_index().index, grid)
        self.assertTrue(np.isfinite(runs[KEYS]).all().all())
        means = runs.groupby("a")[KEYS].mean()
        self.assertTrue((means[["h0", "h1"]] > 0).all().all())
        np.testing.assert_array_equal(means.tc < 0, means.index >= 9)
        np.testing.assert_array_equal(means.d_ccm < 0, means.index >= 3)

    def test_strong_symmetry_and_embedding_means(self):
        config = configuration()
        cfg = config["embedding"]
        self.assertEqual(cfg["cases"]["symmetry"], {"g": 24, "q": 1, "a": 100})
        own, induced, info = geometry_data(REF, "symmetry", 100)
        self.assertEqual(info["physical_sample"], 16425)
        for cloud in own + induced:
            self.assertEqual(cloud.shape, (40, 6))
        idx = ["case", "m", "tau"]
        runs = pd.read_csv(REF / "fig5_scores.csv")
        grid = pd.MultiIndex.from_product(
            [sorted(cfg["cases"]), cfg["m"], cfg["tau"], config["stationary"]["seeds"]],
            names=idx + ["seed"],
        )
        pd.testing.assert_index_equal(
            runs.set_index(idx + ["seed"]).sort_index().index, grid
        )
        self.assertTrue(np.isfinite(runs[KEYS]).all().all())
        means = pd.read_csv(REF / "fig5_mean_scores.csv").set_index(idx).sort_index()
        pd.testing.assert_frame_equal(
            runs.groupby(idx)[KEYS].mean(), means[KEYS], atol=1e-12, rtol=0
        )
        symmetry = means.loc["symmetry"]
        self.assertTrue((symmetry[["h0", "h1"]] > 0).all().all())
        self.assertTrue((symmetry[["tc", "d_ccm"]] < 0).all().all())
