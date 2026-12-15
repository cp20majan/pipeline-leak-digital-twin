import copy

import numpy as np

from leaksim.plant import Plant
from leaksim.scenario import Leak, Scenario, random_scenario
from leaksim.simulator import SPLIT_OFFSETS, generate_split, simulate


def small(cfg, dur=120):
    c = copy.deepcopy(cfg)
    c["sim"]["run_duration_s"] = dur
    return c


def test_deterministic_per_seed(cfg):
    sc, rng = random_scenario(cfg, 3, 42)
    a = simulate(cfg, sc, rng)
    sc, rng = random_scenario(cfg, 3, 42)
    b = simulate(cfg, sc, rng)
    assert a.equals(b)


def test_leak_flags_and_effect(cfg):
    c = small(cfg, 200)
    sc = Scenario(0, 200, [(0, 0), (2, 1)], [(0, 60.0)], Leak(100, 2.0, 25, 0.0))
    df = simulate(c, sc, np.random.default_rng(0))
    assert df.leak_active[df.t < 100].sum() == 0
    assert df.leak_active[df.t >= 100.05].all()
    before = df[(df.t > 60) & (df.t < 100)]
    after = df[df.t > 140]
    assert after.FT_lpm.mean() > before.FT_lpm.mean() + 1.0
    assert after.PT2_psi.mean() < before.PT2_psi.mean() - 1.0
    assert after.true_Qleak_lpm.min() > 2.0


def test_pump_start_stop(cfg):
    c = small(cfg, 100)
    sc = Scenario(0, 100, [(0, 0), (5, 1), (60, 0)], [(0, 60.0)], None)
    df = simulate(c, sc, np.random.default_rng(0))
    assert df.pump_running[df.t < 5].sum() == 0
    assert df.pump_running[(df.t > 10) & (df.t < 60)].all()
    assert df.true_P1_psi[df.t > 90].max() < 0.5
    assert df.FT_lpm[df.t > 90].max() == 0


def test_config_drives_physics(cfg):
    c = copy.deepcopy(cfg)
    c["pipe"]["length_m"] = 100.0
    q = [Plant(x, np.random.default_rng(0), nominal=True).step_chunk(np.ones(200), 60, 0, 0)["true_Qin_lpm"][-1]
         for x in (cfg, c)]
    assert q[1] < q[0]


def test_realtime_chunks_match_batch_statistically(cfg):
    a = Plant(cfg, np.random.default_rng(0))
    b = Plant(cfg, np.random.default_rng(0))
    batch = a.step_chunk(np.ones(300), 60.0, 0, 0)
    single = [b.step_chunk([1], 60.0, 0, 0) for _ in range(300)]
    # identical deterministic parts
    assert np.allclose(batch["true_Qin_lpm"], [s["true_Qin_lpm"][0] for s in single])
    # measured values agree in distribution (RNG draw order differs)
    m = np.mean([s["PT1_psi"][0] for s in single[100:]])
    assert abs(batch["PT1_psi"][100:].mean() - m) < 0.5


def test_splits_disjoint(cfg):
    c = small(cfg, 30)
    ids = {s: set(generate_split(c, s, n_runs=3).run_id) for s in ("train", "val", "test")}
    assert not (ids["train"] & ids["val"]) and not (ids["train"] & ids["test"]) and not (ids["val"] & ids["test"])
    assert min(ids["test"]) == SPLIT_OFFSETS["test"]


def test_scenario_bounds(cfg):
    s = cfg["scenarios"]
    for rid in range(50):
        sc, _ = random_scenario(cfg, rid, 1)
        if sc.leak:
            assert s["leak_onset_s"][0] <= sc.leak.onset_s <= s["leak_onset_s"][1]
            assert s["leak_diameter_mm"][0] <= sc.leak.diameter_mm <= s["leak_diameter_mm"][1]
            assert 0 < sc.leak.position_m < cfg["pipe"]["length_m"]
