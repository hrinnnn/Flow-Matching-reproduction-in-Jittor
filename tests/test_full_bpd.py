"""Tests for shared image coverage and log-domain likelihood aggregation."""
import math
import unittest
from types import SimpleNamespace

import numpy as np

from benchmarks.collect_bpd import estimates, summarize
from scripts.likelihood_shards import DIM, blocks


class FullBPD(unittest.TestCase):
    def test_fifty_draws_obey_logmeanexp_and_per_image_standard_errors(self):
        logp = np.full((50, 2), -DIM * math.log(2))
        logp[1:, 1] += math.log(3)
        summary = estimates(logp)
        for k in (1, 20, 50):
            delta = math.log2((1 + (k - 1) * 3) / k) / DIM
            self.assertAlmostEqual(summary[str(k)]["mean_bpd"], 8 - delta / 2)
            self.assertAlmostEqual(summary[str(k)]["stderr_images"], delta / 2)
        with self.assertRaises(ValueError):
            estimates(logp[:-1])
        logp[-1, 1] = np.inf
        with self.assertRaises(ValueError):
            estimates(logp)

    def test_subsets_and_new_work_cover_the_full_grid_once(self):
        def jobs(n, first, draws):
            return set(blocks(SimpleNamespace(n=n, first_draw=first, draws=draws, batch=64)))

        previous = jobs(10000, 0, 1) | jobs(512, 0, 50)
        added = {item for item in jobs(10000, 1, 50) if item[1] >= 512}
        self.assertFalse(previous & added)
        self.assertEqual(previous | added, jobs(10000, 0, 50))
        self.assertEqual(sum(b - a for _, a, b in added), 464912)
        self.assertEqual(sum(b - a for _, a, b in previous), 35088)
        self.assertEqual(sum(b - a == 16 for _, a, b in added), 49)

    def test_incomplete_data_cannot_be_reported_as_full(self):
        for images, draws in ((512, 50), (10000, 1), (10000, 50)):
            with self.assertRaises(ValueError):
                summarize(dict(method="fm_ot", images=images, draws=draws, rows=[]), "fm_ot")


if __name__ == "__main__":
    unittest.main()
