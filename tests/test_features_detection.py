import numpy as np
import pandas as pd
import pytest

from leaksim.detectors import ThresholdDetector, persist
from leaksim.evaluate import event_metrics, per_run_events, smallest_detectable, summarize, wilson
from leaksim.features import FEATURES, run_features
from leaksim.scenario import Leak, Scenario, random_scenario
from leaksim.simulator import simulate
from leaksim.streaming import StreamingFeatures


@pytest.fixture(scope="module")
def run(cfg):
    sc = Scenario(0, 300, [(0, 0), (3, 1), (200, 0), (220, 1)],
                  [(0, 55.0), (90, 70.0)], Leak(150, 1.5, 30, 2.0))
    return simulate(cfg, sc, np.random.default_rng(4))


def test_features_are_causal(cfg, run):
    full = run_features(run, cfg)
    cut = 1500
    tampered = run.copy()
    tampered.loc[tampered.index[cut:], ["PT1_psi", "PT2_psi", "FT_lpm"]] += 7.0
    part = run_features(tampered, cfg)
    pd.testing.assert_frame_equal(full.iloc[:cut], part.iloc[:cut])


def test_no_ground_truth_used(cfg, run):
    a = run_features(run, cfg)
    b = run_features(run.drop(columns=[c for c in run.columns if c.startswith("true_") or c.startswith("leak_")]), cfg)
    pd.testing.assert_frame_equal(a, b)


def test_streaming_equals_batch(cfg, run):
    batch = run_features(run, cfg)
    sf = StreamingFeatures(cfg)
    rows, ready = [], []
    for r in run.itertuples():
        o = sf.update({"pump_cmd": r.pump_cmd, "pump_running": r.pump_running, "valve_cmd_pct": r.valve_cmd_pct,
                       "PT1_psi": r.PT1_psi, "PT2_psi": r.PT2_psi, "FT_lpm": r.FT_lpm})
        rows.append([o["f"][n] for n in FEATURES]); ready.append(o["ready"])
    batch_vals = np.column_stack([batch[n] if n in batch else run[n] for n in FEATURES])
    assert np.max(np.abs(np.array(rows) - batch_vals)) < 1e-9
    assert np.array_equal(ready, batch.ready.to_numpy())


def test_reference_deviation_sees_leak(cfg, run):
    f = run_features(run, cfg)
    armed_before = f[(run.t > 120) & (run.t < 150) & (f.ref_valid == 1)]
    armed_after = f[(run.t > 160) & (run.t < 200) & (f.ref_valid == 1)]
    assert armed_after.dQ_rel.mean() > armed_before.dQ_rel.mean() + 0.02
    assert armed_after.dP2.mean() < armed_before.dP2.mean() - 0.5


def test_persist():
    cond = np.array([1, 1, 0, 1, 1, 1, 1, 0], bool)
    rid = np.zeros(8, int)
    assert persist(cond, rid, 3).tolist() == [0, 0, 0, 0, 0, 1, 1, 0]
    rid2 = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # runs do not carry over
    assert persist(np.ones(8, bool), rid2, 3).tolist() == [0, 0, 1, 1, 0, 0, 1, 1]


def _events_df(alarm, leak, dt=0.1):
    n = len(alarm)
    return pd.DataFrame({"run_id": 0, "t": dt * np.arange(1, n + 1), "leak_active": leak,
                         "pump_running": 1, "leak_diameter_mm": 1.0, "leak_position_m": 10.0,
                         "true_leak_frac": 0.02 * np.array(leak), "true_Qleak_lpm": 0.5 * np.array(leak)}), np.array(alarm, bool)


def test_event_metrics_detection_and_false_alarm(cfg):
    leak = [0] * 10 + [1] * 10
    alarm = [0, 1, 1, 0, 0, 0, 0, 0, 0, 0] + [0, 0, 0, 1, 1, 1, 1, 1, 1, 1]
    df, a = _events_df(alarm, leak)
    ev = per_run_events(df, a, cfg)
    assert ev.detected[0] and ev.false_alarms[0] == 1
    assert ev.delay_s[0] == pytest.approx(0.3)
    m = summarize(ev)
    assert m["precision"] == 0.5 and m["recall"] == 1.0


def test_alarm_already_on_is_not_a_detection(cfg):
    leak = [0] * 5 + [1] * 5
    alarm = [0, 0, 1, 1, 1, 1, 1, 1, 1, 1]
    df, a = _events_df(alarm, leak)
    ev = per_run_events(df, a, cfg)
    assert not ev.detected[0] and ev.false_alarms[0] == 1


def test_wilson_and_smallest_detectable():
    lo, hi = wilson(18, 20)
    assert 0.65 < lo < 0.9 < hi <= 1.0
    tab = pd.DataFrame({"leak_diameter_mm": [0.5, 1, 2, 3], "recall": [0.95, 0.6, 0.9, 1.0]})
    assert smallest_detectable(tab, 0.9) == 2  # must hold for all larger sizes too


def test_threshold_detector_end_to_end(cfg):
    sc, rng = random_scenario(cfg, 5, 123, force_leak_mm=3.0)
    df = simulate(cfg, sc, rng)
    f = df.join(run_features(df, cfg))
    det = ThresholdDetector(q_rel=0.02, p2_psi=1.0)
    m = event_metrics(f, det.alarms(f, cfg), cfg)
    assert m["leak_runs"] == 1
