"""CPU-only checks for public evidence and the matched evaluation driver."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.paired_cifar10 import GRAPH, cases, load, verify_models, verify_result

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks/evidence"


class EvidenceTests(unittest.TestCase):
    def test_public_cifar_nfe(self):
        rows = load(DATA / "cifar10.json")
        self.assertEqual({(x["method"], x["step"]) for x in rows},
                         {(m, n) for m in ("fm_dif", "fm_ot") for n in (30000, 50000)})
        for x in rows:
            n, k, b = x["num_samples"], x["samples_per_shard"], x["batch_size"]
            sizes = [min(k - i, b) for i in range(0, k, b)] * len(x["sampling_seeds"])
            self.assertEqual(sum(sizes), n)
            self.assertEqual(len(sizes), len(x["nfe_by_batch"]))
            self.assertAlmostEqual(sum(v*w for v, w in zip(x["nfe_by_batch"], sizes))/n,
                                   x["mean_nfe"], places=7)
            self.assertEqual(x["score"]["num_generated"], n)
            self.assertEqual(x["score"]["num_real"], 50000)
            self.assertEqual(x["score"]["inception_sha256"], GRAPH)
            self.assertEqual((x["atol"], x["rtol"]), (1e-5, 1e-5))

    def test_weights(self):
        w = ROOT / "pretrained/checkerboard"
        entries = (w / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(entries), 3)
        for line in entries:
            digest, fname = line.split()
            self.assertEqual(hashlib.sha256((w / fname).read_bytes()).hexdigest(), digest)

    def test_same_input_latency(self):
        a, b = load(DATA / "mlp_latency.json")["results"]
        self.assertEqual(a["weights_inputs_sha256"], b["weights_inputs_sha256"])
        self.assertEqual(a["batch"], b["batch"])
        self.assertLess(b["euler16_rel_l2_vs_jittor"], 1e-4)
        for run in (a, b):
            for k in ("forward", "euler16"):
                self.assertEqual(len(run[k]["trial_ms"]), 7)
                self.assertEqual(sorted(run[k]["trial_ms"])[3], run[k]["median_ms"])

    def test_solver_grid_evidence(self):
        study = load(DATA / "solver_study.json")
        rows = study["rows"]
        self.assertEqual(len(rows), 144)
        for model, digest in study["weights_sha256"].items():
            weights = ROOT / "pretrained/checkerboard" / (model + "_mlp.pkl")
            self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(), digest)
        for seed in (101, 102, 103):
            block = [r for r in rows if r["seed"] == seed]
            self.assertEqual(len({r["noise_sha256"] for r in block}), 1)
            for model in ("sm_dif", "fm_dif", "fm_ot"):
                group = [r for r in block if r["model"] == model]
                self.assertEqual(len(group), 16)
                fixed = {(r["solver"], r["nfe"]) for r in group if "trajectory_mse" in r}
                self.assertEqual(fixed, {(s, n) for s in ("euler", "midpoint", "rk4")
                                         for n in (8, 16, 32, 64, 128)})
                self.assertEqual(sum(r["solver"] == "dopri5" for r in group), 1)

    def test_grid(self):
        self.assertEqual(len(cases([16, 32, 64, 128])), 13)
        for bad in ([0], [11], [8, 8]):
            with self.assertRaises(ValueError):
                cases(bad)

    def test_paired_validation(self):
        score = dict(num_generated=5, num_real=50000, inception_sha256=GRAPH, fid=7.2)
        log = dict(method="fm_ot", solver="dopri5", batch_size=4, num_samples=5,
                   noise_sha256="b" * 64, dopri5_backend="torchdiffeq", dopri5_time_coordinate="physical",
                   nfe_by_batch=[80, 110], mean_nfe=86, atol=1e-5, rtol=1e-5, sampling_seconds=0.4)
        def check(**changes):
            return verify_result({**log, **changes}, score, "fm_ot", "dopri5", None, 5, 4)
        self.assertEqual(check()["nfe"], 86)
        for bad in (dict(mean_nfe=95), dict(dopri5_time_coordinate="log_remaining"), dict(rtol=1e-4),
                    dict(noise_sha256=None), dict(nfe_by_batch=[80])):
            with self.assertRaises(ValueError):
                check(**bad)
        with self.assertRaises(ValueError):
            verify_result(dict(log, solver="rk4"), score, "fm_ot", "rk4", 80, 5, 4)

    def test_training_mismatch(self):
        with TemporaryDirectory() as d:
            base = Path(d)
            for method in ("fm_ot", "fm_dif"):
                sub = base / method
                sub.mkdir()
                (sub / "ema-step-030000.pkl").write_text(method)
                cfg = dict(method=method, data={}, train=dict(lr=5e-4), model=dict(preset="cifar10_paper"))
                (sub / "train_log.json").write_text(json.dumps(dict(config=cfg, checkpoint_step=30000)))
            verify_models(base, 30000)
            cfg["train"]["lr"] = 2.5e-4
            (sub / "train_log.json").write_text(json.dumps(dict(config=cfg, checkpoint_step=30000)))
            with self.assertRaises(ValueError):
                verify_models(base, 30000)

    def test_adaptive_and_fixed_are_distinct(self):
        rows = load(DATA / "samplers_50000.json")["rows"]
        self.assertEqual(len(rows), 6)
        self.assertEqual([r["solver"] for r in rows if r["nfe"] == 183], ["VP exp. / fixed"])
        full = load(DATA / "time_391000.json")
        self.assertEqual(full["generated"], 50000)
        a, b = full["rows"]
        self.assertAlmostEqual(100 * (1 - b["nfe"] / a["nfe"]), 41.68, places=2)


if __name__ == "__main__":
    unittest.main()
