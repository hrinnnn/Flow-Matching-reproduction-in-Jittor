"""Tests for the 30k extension experiment and likelihood protocol."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jfm.paths.minibatch_ot import squared_cost
from scripts.class_probe import fit, measure, predict
from scripts.extension_shards import (CASES, config, snapshot)
from scripts.extension_queue import tasks
from scripts.likelihood_shards import DIM, blocks, checkpoint_name, draw_batch, to_bpd, updates
from tools.convert_unet_weights import pytorch_from_jittor


def test_parity_conversion_rejects_mistakes():
    key = "input_blocks.3.1.in_layers.2.weight"
    source = {"input_blocks.m3.layers.m1.in_conv.weight": np.ones((5, 7))}
    assert pytorch_from_jittor(source, {key: (5, 7, 1)})[key].shape == (5, 7, 1)
    with pytest.raises(ValueError):
        pytorch_from_jittor(source, {key: (7, 5)})
    with pytest.raises(ValueError):
        pytorch_from_jittor(source, {})
    with pytest.raises(ValueError):
        pytorch_from_jittor({}, {key: (5, 7)})


def test_mbot_pairwise_distance_and_matched_config():
    r = np.random.default_rng(1)
    x, y = r.normal(size=(2, 7, 3, 8, 8))
    expected = ((x[:, None] - y[None, :])**2).sum(axis=(2, 3, 4))
    np.testing.assert_allclose(squared_cost(x, y), expected, rtol=1e-12)
    a, b = [yaml.safe_load(config(key).read_text()) for key in ("control", "mbot")]
    assert a["path"].pop("coupling") == "independent"
    assert b["path"].pop("coupling") == "minibatch"
    assert a == b
    for key, method, _, _, scale in CASES.values():
        cfg = yaml.safe_load(config(key).read_text())
        assert cfg["method"] == method
        assert (cfg["model"]["num_classes"] == 10) == (scale is not None)
        assert cfg["train"]["batch_size"] * cfg["train"]["accum_steps"] == 256


def test_dequantization_is_partition_invariant():
    pixels = np.zeros((5, 3, 32, 32), np.uint8)
    x, z = draw_batch(pixels, 7, 2)
    xx, zz = draw_batch(pixels[2:], 9, 2)
    assert (x >= -1).all() and (x <= -1+1/128).all()
    assert set(np.unique(z)) == {-1., 1.}
    np.testing.assert_array_equal(xx, x[2:])
    np.testing.assert_array_equal(zz, z[2:])
    assert not np.array_equal(draw_batch(pixels, 7, 3)[0], x)


def test_bpd_is_log_of_mean_density_and_includes_bin_width():
    # Uniform density on [-1,1]^D gives exactly eight discrete bits per pixel-channel.
    base = -math.log(2.) * DIM
    x = np.array([[base-1000, base+math.log(.25)], [base, base+math.log(1.75)]])
    np.testing.assert_allclose(to_bpd(x), [8+1/DIM, 8], atol=1e-10)
    with pytest.raises(ValueError):
        to_bpd([[np.nan]])
    assert updates("fm_dif_391k") == 391000
    assert checkpoint_name("fm_dif_391k") == "fm_dif-ema-step-391000.pkl"
    assert checkpoint_name("fm_dif") == "fm_dif-ema-step-030000.pkl"


def test_likelihood_tail_and_draw_sharding():
    jobs = list(blocks(SimpleNamespace(first_draw=0, draws=1, n=10000, batch=64)))
    assert jobs[-1] == (0, 9984, 10000) and len(jobs) == 157
    jobs = list(blocks(SimpleNamespace(first_draw=1, draws=50, n=512, batch=64)))
    assert len(jobs) == 8*49 and len(set(jobs)) == len(jobs)
    assert all(i == 0 for _, i, _ in jobs[::8])


def test_queue_does_not_start_before_pilot(tmp_path):
    opt = SimpleNamespace(root=tmp_path, weights=tmp_path, cases=["sm"], require_manifest=True, visuals=None)
    f = snapshot(tmp_path, "sm")
    f.touch()
    assert list(tasks(opt)) == []
    f.with_suffix(".pkl.sha256").touch()
    assert list(tasks(opt)) == [("sm", "pilot", None)]
    for name in ["pilot", *[f"shard-{i:02d}" for i in range(16)]]:
        p = tmp_path / "sm" / name
        p.mkdir(parents=True)
        (p / "record.json").touch()
        if name == "pilot":
            assert list(tasks(opt)) == [("sm", "worker", i) for i in range(16)]
    assert list(tasks(opt)) == [("sm", "score", None)]


def test_probe_direction_and_balance():
    y = np.tile(np.arange(10), 4)
    x = np.eye(10)[y]
    pred = predict(x, *fit(x, y))
    assert measure(y, pred)["accuracy"] == 1
    pred[7] = 3
    assert measure(y, pred)["confusion"][7][3] == 1
    with pytest.raises(ValueError):
        measure(y[1:], pred[1:])


def test_guidance_cost_matches_two_real_forwards():
    pytest.importorskip("torchdiffeq")
    import jittor as jt
    from jfm.solvers.torch_dopri5 import TorchDopri5
    from jfm.utils.model_wrapper import CFGScaledModel

    class Field(jt.nn.Module):
        def execute(self, x, t, y=None):
            return jt.ones_like(x) * (2. if y is not None else 1.)

    net = CFGScaledModel(Field(), 1.)
    ode = TorchDopri5(net)
    y = ode.sample(jt.zeros((2, 3)), method="dopri5", step_size=None, atol=1e-5, rtol=1e-5,
                   time_grid=[0., .5, 1.], label=jt.array([1, 4]), return_trajectory=True)
    np.testing.assert_allclose(y.numpy()[:, 0, 0], [0., 1.5, 3.], atol=1e-5)
    assert ode.last_nfe % 2 == 0
    assert ode.last_nfe_at_or_after_0p99 > 0 and ode.last_nfe_at_or_after_0p99 % 2 == 0


def test_analytic_density_sign():
    pytest.importorskip("torchdiffeq")
    from scripts.likelihood_shards import self_test
    self_test()


def test_pilot_cubic_mmd_removes_self_pairs():
    from scripts.pilot_kid import kernel, within
    a = np.array([[1., 0.], [0., 1.], [0., 2.]])
    expected = (1. + 1. + 8.)/3.
    assert within(a) == expected
    assert kernel(a, a)[1, 2] == 8.
    with pytest.raises(ValueError):
        within(a[:1])


def test_vp_stationary_normal_has_zero_probability_flow():
    import jittor as jt
    from jfm.objectives.losses import build_objective

    # If both endpoints are N(0,I), the conditional means for the negative
    # score and epsilon are x and sigma(t)*x. Both drifts must vanish.
    x = jt.array(np.random.default_rng(5).normal(size=(4, 3, 2, 2)).astype(np.float32))
    t = jt.array([.02, .41, .8, .99999])
    for key in ("ddpm", "sm_dif"):
        bundle = build_objective(key)

        class Oracle(jt.nn.Module):
            def execute(self, values, times):
                if key == "sm_dif":
                    return values
                sigma = bundle.path.scheduler(times).sigma_t.reshape((-1, 1, 1, 1))
                return sigma * values

        flow = bundle.wrap_velocity(Oracle())
        np.testing.assert_allclose(flow(x=x, t=t).numpy(), 0., atol=5e-6)
        assert flow.get_nfe() == 1
