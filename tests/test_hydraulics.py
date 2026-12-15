import numpy as np
import pytest

from leaksim.hydraulics import LPM, PSI, HydraulicParams, friction_factor, solve_steady


@pytest.fixture(scope="module")
def hp(cfg):
    return HydraulicParams.from_config(cfg)


def leak_area(d_mm):
    return np.pi * (d_mm / 1000) ** 2 / 4


def test_nominal_operating_point_matches_pump_rating(hp, cfg):
    # pump curve passes through the rated point by construction
    q = cfg["pump"]["rated_flow_lpm"] * LPM
    p = hp.pump_shutoff - hp.pump_b * q * q
    assert p / PSI == pytest.approx(cfg["pump"]["rated_pressure_psi"])
    sol = solve_steady(1.0, 0.6, 0.0, 0.0, hp)
    assert 20 < sol["q_in"] / LPM < 40
    assert 0 < sol["p2"] < sol["p1"] < hp.pump_shutoff


@pytest.mark.parametrize("d_mm,x", [(0.5, 5), (1.0, 25), (3.0, 45)])
def test_mass_balance_and_pressure_ordering(hp, d_mm, x):
    s = solve_steady(1.0, 0.6, leak_area(d_mm), x, hp)
    assert s["q_in"] == pytest.approx(s["q_leak"] + s["q_out"], rel=1e-9)
    assert s["p1"] >= s["px"] >= s["p2"] > 0
    # valve equation holds at the solution
    from leaksim.hydraulics import valve_kv
    assert s["p2"] == pytest.approx((s["q_out"] / valve_kv(0.6, hp)) ** 2, rel=1e-6)


def test_leak_signature(hp):
    base = solve_steady(1.0, 0.6, 0.0, 0.0, hp)
    leaks = [solve_steady(1.0, 0.6, leak_area(d), 25, hp) for d in (0.5, 1, 2, 3)]
    for a, b in zip([base] + leaks[:-1], leaks):
        assert b["q_in"] > a["q_in"]      # more inflow
        assert b["p1"] < a["p1"]          # pump moves down its curve
        assert b["p2"] < a["p2"]          # outlet pressure falls
        assert b["q_leak"] > a["q_leak"]


def test_pump_off_and_closed_valve(hp):
    off = solve_steady(0.0, 0.6, leak_area(2), 25, hp)
    assert all(float(v) == 0.0 for v in off.values())
    closed = solve_steady(1.0, 0.0, leak_area(1), 25, hp)
    assert abs(closed["q_out"]) < 1e-7
    assert closed["q_in"] == pytest.approx(closed["q_leak"], rel=1e-4)


def test_vectorised_equals_scalar(hp):
    v = np.array([0.4, 0.6, 0.8])
    vec = solve_steady(1.0, v, leak_area(1), 20, hp)
    for i, o in enumerate(v):
        s = solve_steady(1.0, o, leak_area(1), 20, hp)
        assert vec["q_in"][i] == pytest.approx(float(s["q_in"]))


def test_friction_factor_regimes():
    assert friction_factor(1000, 1e-4) == pytest.approx(64 / 1000)
    f = friction_factor(1e5, 1e-5)
    assert 0.015 < f < 0.02  # smooth-pipe turbulent range
