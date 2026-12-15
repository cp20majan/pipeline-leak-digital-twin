"""Plot one simulated run with a leak (SIMULATED DATA) -> results/example_run.png"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from leaksim import load_config  # noqa: E402
from leaksim.scenario import Leak, Scenario  # noqa: E402
from leaksim.simulator import simulate  # noqa: E402
import numpy as np  # noqa: E402


def main(out="results/example_run.png"):
    cfg = load_config()
    sc = Scenario(run_id=-1, duration_s=600,
                  pump_events=[(0, 0), (5, 1), (420, 0), (450, 1)],
                  valve_events=[(0, 60.0), (150, 45.0)],
                  leak=Leak(onset_s=300, diameter_mm=1.5, position_m=30.0, ramp_s=3.0))
    df = simulate(cfg, sc, np.random.default_rng(1))
    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    ax[0].plot(df.t, df.PT1_psi, lw=0.6, label="PT1 (measured)")
    ax[0].plot(df.t, df.PT2_psi, lw=0.6, label="PT2 (measured)")
    ax[0].plot(df.t, df.true_P1_psi, "k--", lw=0.8, label="true")
    ax[0].plot(df.t, df.true_P2_psi, "k--", lw=0.8)
    ax[0].set_ylabel("psi"); ax[0].legend(loc="lower left", fontsize=8)
    ax[1].plot(df.t, df.FT_lpm, lw=0.6, label="FT (measured)")
    ax[1].plot(df.t, df.true_Qin_lpm, "k--", lw=0.8, label="true inflow")
    ax[1].plot(df.t, df.true_Qleak_lpm, "r", lw=0.8, label="true leak flow")
    ax[1].set_ylabel("L/min"); ax[1].legend(loc="center left", fontsize=8)
    ax[2].plot(df.t, df.valve_cmd_pct, label="valve cmd %")
    ax[2].plot(df.t, df.pump_running * 100, label="pump running x100")
    ax[2].set_xlabel("time (s)"); ax[2].legend(fontsize=8)
    for a in ax:
        a.axvline(300, color="r", alpha=0.3)
    fig.suptitle("SIMULATED run: 1.5 mm leak at 30 m from t=300 s, valve step at 150 s, pump trip at 420 s")
    fig.tight_layout()
    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    main()
