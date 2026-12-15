import numpy as np
import pytest

from leaksim.hydraulics import PSI
from leaksim.sensors import ADS1115, PressureTransducer, PulseFlowMeter


def test_ads1115_resolution(cfg):
    adc = ADS1115(cfg, np.random.default_rng(0))
    assert adc.lsb == pytest.approx(187.5e-6)
    adc.noise_lsb = 0
    assert adc.convert(np.array([1.0]))[0] == round(1.0 / 187.5e-6)
    assert adc.convert(np.array([100.0]))[0] == 32767  # saturates


def test_pressure_quantised_and_clamped(cfg):
    rng = np.random.default_rng(1)
    pt = PressureTransducer(cfg, rng, ADS1115(cfg, rng))
    p = np.full(2000, 50 * PSI)
    psi, raw = pt.sample(p, np.zeros(2000), np.ones(2000))
    lsb_psi = 187.5e-6 / 4.0 * 150
    steps = np.diff(np.unique(psi))
    assert np.allclose(steps / lsb_psi, np.round(steps / lsb_psi))
    assert abs(psi.mean() - 50) < 1.0          # within calibration error
    assert 0.05 < psi.std() < 0.5              # noise present but small
    over, _ = pt.sample(np.full(10, 500 * PSI), np.zeros(10), np.zeros(10))
    lsb_psi = 187.5e-6 / 4.0 * 150
    assert over.max() <= (5.0 - 0.5) / 4.0 * 150 + 3 * lsb_psi  # rail clamp (+ ADC noise)


def test_flowmeter_quantisation_and_cutoff(cfg):
    rng = np.random.default_rng(2)
    fm = PulseFlowMeter(cfg, rng, 0.1)
    q = np.full(3000, 30.0 / 60000)
    lpm, _ = fm.sample(q)
    steady = lpm[20:]
    res = 60.0 / cfg["sensors"]["flow"]["k_factor_pulses_per_l"]  # 1 pulse/s
    assert np.allclose(steady / res, np.round(steady / res))
    assert steady.mean() == pytest.approx(30 * fm.gain, rel=0.01)
    low, _ = PulseFlowMeter(cfg, rng, 0.1).sample(np.full(50, 0.5 / 60000))
    assert np.all(low == 0)


def test_flowmeter_chunking_is_consistent(cfg):
    q = np.linspace(0, 40, 400) / 60000
    a = PulseFlowMeter(cfg, np.random.default_rng(5), 0.1)
    b = PulseFlowMeter(cfg, np.random.default_rng(5), 0.1)
    a.rep = b.rep = 0.0
    whole, _ = a.sample(q)
    parts = np.concatenate([b.sample(q[i:i + 7])[0] for i in range(0, 400, 7)])
    assert np.allclose(whole, parts)
