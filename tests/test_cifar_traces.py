"""Offline integrity checks for released CIFAR-10 traces (no Jittor required)."""
import csv
import math
from pathlib import Path
import unittest

from scripts.paired_shards import GRAPH, GRID, METHODS, PARTS, WEIGHTS, aggregate, load

ROOT = Path(__file__).resolve().parents[1] / "benchmarks/evidence"


class TraceTests(unittest.TestCase):
    def test_training_history(self):
        m = load(ROOT / "training_30000.json")
        self.assertEqual(m["checkpoints_sha256"], WEIGHTS)
        self.assertEqual(m["source_steps"], {"fm_dif": 35000, "fm_ot": 50000})
        with (ROOT / m["history"]).open(encoding="ascii") as f:
            h = list(csv.DictReader(f))
        self.assertEqual(len(h), 302)
        self.assertEqual(int(h[-1]["step"]), 30000)
        self.assertTrue(all(x["lr_ot"] == x["lr_dif"] for x in h))
        self.assertEqual([int(r["step"]) for r in h], [1, 8] + list(range(100, 30001, 100)))
        with (ROOT / "training_391000.csv").open(encoding="ascii") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual((int(rows[0]["step"]), int(rows[-1]["step"])), (20001, 391000))
        self.assertTrue(all(math.isfinite(float(x["loss"])) for x in rows))

    def test_time_traces(self):
        s = load(ROOT / "time_391000.json")
        self.assertEqual(s["diagnostic_only"]["batches"], 8)
        for row in s["rows"]:
            self.assertEqual([x["seed"] for x in row["parts"]], list(range(1000, 1008)))
            self.assertEqual(row["fid"], row["score"]["fid"])
            self.assertEqual(row["score"]["inception_sha256"], GRAPH)
            self.assertEqual(row["score"]["num_generated"], 50000)
            self.assertEqual(row["score"]["num_real"], 50000)
            keys = {"nfe_by_batch": "nfe"}
            if row["coordinate"] == "log_remaining":
                keys["nfe_at_or_after_0p99_by_batch"] = "tail_nfe"
            else:
                self.assertNotIn("tail_nfe", row)
            for k, name in keys.items():
                counts = [n for p in row["parts"] for n in p[k]]
                self.assertEqual(len(counts), 392)
                sizes = ([128] * 48 + [106]) * 8
                self.assertAlmostEqual(sum(n * m for n, m in zip(counts, sizes)) / 50000, row[name])

    def test_grid_coverage_and_noise(self):
        records = load(ROOT / "paired_30000.json")["rows"]
        self.assertEqual(len(records), 20)
        self.assertEqual({(r["method"], r["solver"], r["budget"]) for r in records},
                         {(m, s, b) for m in METHODS for s, b in GRID})
        hashes = [p["noise_sha256"] for p in records[0]["parts"]]
        for r in records:
            score = r["score"]
            self.assertEqual((score["num_real"], score["num_generated"]), (50000, 50000))
            self.assertTrue(math.isfinite(score["fid"]) and score["fid"] == r["fid"])
            self.assertEqual(score["inception_sha256"], GRAPH)
            self.assertEqual(r["checkpoint_sha256"], WEIGHTS[r["method"]])
            self.assertEqual([p["noise_sha256"] for p in r["parts"]], hashes)
            computed = aggregate(r["parts"], r["method"], r["solver"], r["budget"])
            for k, v in computed.items():
                self.assertEqual(v, r[k], k)

    def test_invalid_shards(self):
        r = load(ROOT / "paired_30000.json")["rows"][0]
        parts = r["parts"]
        self.assertEqual(len(parts), len(PARTS))
        for broken in [parts[:-1], [parts[0]] + parts[:-1],
                       [dict(parts[0], mean_nfe=0)] + parts[1:],
                       [dict(parts[0], ema_updates=50000)] + parts[1:],
                       [dict(parts[0], noise_sha256=parts[1]["noise_sha256"])] + parts[1:]]:
            with self.assertRaises(ValueError):
                aggregate(broken, r["method"], r["solver"], r["budget"])


if __name__ == "__main__":
    unittest.main()
