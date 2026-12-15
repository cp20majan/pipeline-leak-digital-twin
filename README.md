# Pipeline leak detection simulator — small water test rig

> **All data in this repository is simulated.** No measurement from physical hardware
> was used anywhere: not for the physics, not for training, not for the results.
> The numbers below describe how detectors behave on a *model* of a rig. They are
> not evidence of field performance, and a real rig would perform differently.

A physics-based simulator of a bench-scale water loop (one pump, one flowmeter, two
0–150 psi pressure transmitters read through an ADS1115 ADC). On top of it sit:

1. **Simulator.** Quasi-steady hydraulics, actuator dynamics, sensor and ADC models, leaks of
   varying size and location, and per-run calibration and as-built errors. All parameters live in
   [`config.yaml`](config.yaml).
2. **Detection.** A threshold baseline and a gradient-boosting model, evaluated with
   run-wise train/val/test splits. Results are in [`results/RESULTS.md`](results/RESULTS.md).
3. **Dashboard.** A static SCADA-style page that runs the simulator and both detectors in
   the browser, with an *inject leak* button. It lives in [`docs/`](docs/) and is served by GitHub Pages.
4. **Modbus TCP server.** Publishes the live simulated rig for Ignition or any Modbus client.
   The tag map is in [`docs/modbus_tag_map.md`](docs/modbus_tag_map.md).
5. **Tests.** 34 pytest tests, including Python↔JavaScript parity and a live Modbus round-trip.

![dashboard](results/dashboard.png)

---

## Architecture

```mermaid
flowchart LR
  CFG[config.yaml<br/>single source of parameters]

  subgraph PY[Python package: leaksim]
    SC[scenario.py<br/>random operation + leaks] --> PL
    PL[plant.py<br/>pump/valve dynamics + lag] --> HY[hydraulics.py<br/>Darcy-Weisbach + orifice leak<br/>vectorised bisection]
    PL --> SE[sensors.py<br/>0.5-4.5 V PT -> ADS1115<br/>pulse flowmeter]
    SE --> FE[features.py<br/>causal, measured tags only]
    FE --> DET[detectors.py<br/>threshold / calibrated residual / GBM]
    DET --> EV[evaluate.py<br/>event metrics + Wilson CIs]
    PL --> RT[streaming.py<br/>10 Hz real-time runtime]
    RT --> MB[modbus_server.py + modbus_tcp.py]
  end

  CFG --> PY
  CFG -->|scripts/export_web.py| WEBCFG[docs/config.json]
  DET -->|trained trees| MODEL[docs/model.json]

  subgraph WEB[Static site: docs/ on GitHub Pages]
    SIMJS[js/sim.js<br/>port of plant + sensors] --> DETJS[js/detect.js<br/>port of features + detectors]
    DETJS --> APP[js/app.js<br/>HMI: mimic, trends, alarms, inject leak]
  end
  WEBCFG --> WEB
  MODEL --> WEB

  MB -->|Modbus TCP :5020| IGN[Ignition / any Modbus client]
```

The browser and the Python runtime use the same equations. The JS feature engine and tree
evaluator reproduce the Python features and probabilities to within about 1e-14 on recorded
runs, and `tests/test_ml_export_and_parity.py` checks this.

## The simulated rig

```
tank -> P-101 pump -> [PT1, FT] ---- 50 m of 3/4" pipe ---- [PT2] -> XV-201 valve -> tank
                                       ^ leak at x (orifice to atmosphere)
```

| Element | Model |
|---|---|
| Pump | Quadratic curve: 70 psi shutoff, 55 psi at 30 L/min; head ∝ speed². First-order spin-up of 0.8 s and coast-down of 2 s. |
| Pipe | Darcy–Weisbach with Swamee–Jain friction (laminar and transition blended), split into two segments at the leak. |
| Valve | Equal-percentage (rangeability 30), slew-limited at 10 %/s. Setpoint 35–90 %. |
| Leak | Sharp-edged orifice, Cd 0.61, 0.3–3 mm (log-uniform), anywhere from 5 % to 95 % of the length. Opens over 0–10 s. |
| Dynamics | Quasi-steady solve each sample, plus a 0.2 s first-order lag on flow and pressures. |
| PT1/PT2 | Ratiometric 0.5–4.5 V for 0–150 psi. Per-run offset (σ 0.125 % FS), span error and drift. White noise plus pump pulsation. Clamped to the 5 V rail. |
| ADC | ADS1115 at ±6.144 V PGA: 187.5 µV/LSB (0.0070 psi), ±1 LSB noise, 16-bit signed saturation. |
| FT | Hall-effect pulse meter (450 pulses/L) counted over a sliding 1 s gate, so readings are quantised in 0.133 L/min steps. Per-run ±1 % factor error, 0.5 % repeatability, stalls below 1 L/min. |
| As-built uncertainty | Per run: pump shutoff ±2 %, roughness ×e^N(0,0.3), valve Kv ±3 %, rangeability ±10 %, position offset ±1 %, and a new ±0.5 % position error on every valve move. |
| Scan rate | 10 Hz |

At the nominal operating point (60 % valve) the rig runs at about 30 L/min, with PT1 ≈ 55 psi and
PT2 ≈ 46 psi. A 1 mm leak takes about 2 % of inflow and moves PT2 by about 0.6 psi. A 0.3 mm leak
takes about 0.2 %.

Each run lasts 600 s. The pump starts at 2–10 s, with a 30 % chance of one stop and restart.
There are a Poisson(2) number of valve setpoint moves, and a 60 % chance of a leak starting at
60–540 s.

## Detection

Both detectors see **only measured tags** (PT1, PT2, FT, pump command and run feedback, valve
setpoint), never ground truth. Every feature is causal, depending only on past samples. Tests
check both properties.

- **Reference capture.** After any operating change (pump start or stop, valve move), wait
  15 s for the line to settle, then average 10 s of data as a reference. Until that is done,
  the detector is blind.
- **Threshold baseline.** Alarm if smoothed flow is more than *q_rel* above the reference, or
  PT2 is more than *p2* psi below it, for 3 s continuously. The thresholds were grid-searched
  on train+val for best event-level F1, giving 0.5 % and 0.2 psi.
- **ML (gradient boosting).** `HistGradientBoostingClassifier` on 16 features:
  - reference deviations;
  - residuals against the nominal hydraulic model;
  - pipe-friction and valve-equation residuals at the measured flow;
  - the same residuals after a commissioning calibration, which assumes the first steady state
    of each run is leak-free.

  Trained on train runs only. The probability threshold (0.98) and 3 s persistence were chosen
  on validation runs.
- **Calibrated-residual threshold (ablation).** A plain threshold on the commissioning-calibrated
  residuals. It is included so the value of the physics features can be separated from the
  value of the ML.

**Leakage control:**

- Splits are by simulation run: 140 train, 40 val, 100 test, with disjoint run IDs that the
  scripts assert.
- The smallest-detectable-leak study uses 160 more runs from a different seed, 20 per fixed size.
- The test split and the sweep are used once, for reporting only.
- Per-run sensor offsets and as-built errors mean a model cannot memorise absolute values.

**Event-level metrics:**

- **Detection:** an alarm episode that *starts* while a leak is active. An alarm already on
  when the leak begins is counted as a false alarm, not a detection.
- **False alarm:** any alarm episode that starts with no leak present.
- **Precision:** detections / (detections + false alarms).
- **Recall:** detections / leak runs.
- **Delay:** first detecting alarm minus leak onset.

## Results (simulated)

Full tables are in [`results/RESULTS.md`](results/RESULTS.md); raw numbers are in
[`results/metrics.json`](results/metrics.json).

**Test split (100 unseen runs, 72 with leaks)**

| | Threshold baseline | Calibrated-residual threshold | ML (GBM) |
|---|---|---|---|
| Recall (95 % CI) | 0.76 (0.65–0.85) | 0.63 (0.51–0.73) | 0.81 (0.70–0.88) |
| Precision | 1.00 | 0.58 | 1.00 |
| False alarms (16 pump-hours) | 0 | 33 | 0 |
| Median / p90 detection delay | 4.8 s / 10.1 s | 7.0 s / 136 s | 4.9 s / 10.7 s |

**Sensitivity sweep (20 unseen runs per size)**

| Orifice | % of inflow | Baseline recall | ML recall |
|---|---|---|---|
| 0.3 mm | 0.2 % | 0.05 | 0.05 |
| 0.5 mm | 0.7 % | 0.65 | 0.70 |
| 0.75 mm | 1.4 % | 0.85 | 0.90 |
| 1 mm | 2.1 % | 0.95 | 0.95 |
| 2 mm | 10.5 % | 0.90 | 1.00 |
| 3 mm | 20.7 % | 0.90 | 1.00 |

Smallest detectable leak, defined as recall ≥ 90 % at that size and every larger size:

- **ML:** about 0.75 mm, roughly 1.4 % of inflow or 0.4 L/min.
- **Baseline:** 2 mm.

That gap rests on one or two runs per size and should not be read as "the ML model is 2.7×
more sensitive". The baseline is at 0.85–0.95 from 0.75 mm upward.

![recall vs size](results/recall_vs_size.png)

**What the results support:**

- On this simulated rig, a well-tuned reference-deviation threshold is already a strong
  baseline. With per-run references, sensor offsets cancel, and both detectors had zero false
  alarms on the test split. The ML model's overall recall advantage (0.81 vs 0.76) is inside
  the confidence intervals.
- The ML model's clearest edge is on leaks of 1 mm and larger that start inside the blind
  window after a valve move or pump restart, where the baseline absorbs the leak into its new
  reference. It caught the baseline's 3 misses of this kind on the test split and all 2–3 mm
  sweep leaks, while the baseline missed 2 of 20 at each of those sizes. The commissioning-calibrated residuals carry this.
  The numbers are small, so treat this as suggestive.
- The ML model is not free of false alarms. It raised 7 in the 160-run sweep (0.27 per
  pump-hour); the baseline raised none.
- The calibrated residuals alone make a poor detector (33 false alarms). The valve's
  rangeability and repeatability errors leave about 2 psi of operating-point-dependent bias.
  The ML model uses them only together with the other features.
- With this sensor set (one inlet flowmeter, two pressure transmitters), leaks under about
  0.5 mm (under 1 % of flow) are mostly undetectable by either method.

## Running it

```bash
pip install -r requirements.txt
python scripts/generate_dataset.py       # ~1.5 min, writes data/ (git-ignored)
python scripts/train_evaluate.py         # ~1 min, writes results/ and models/detectors.joblib
python scripts/export_web.py             # refresh docs/config.json + docs/model.json
python scripts/plot_example_run.py       # results/example_run.png
python -m pytest -q                      # 34 tests (~7 s; JS parity tests need Node)
```

**Dashboard (local):** `cd docs && python -m http.server 8000`, then open
http://localhost:8000. Opening the file directly will not work, because the page fetches JSON.

**Dashboard (GitHub Pages):** in the repo settings, go to Pages, choose *Deploy from a branch*,
then branch `main`, folder `/docs`. The site is fully static, with no external libraries or
CDNs. Once enabled, the URL will be `https://cp20majan.github.io/pipeline-leak-digital-twin/`.

**Modbus TCP:** `python -m leaksim.modbus_server --port 5020`. It runs the simulated rig in
real time at 10 Hz. The register map, Ignition addresses and setup steps are in
[`docs/modbus_tag_map.md`](docs/modbus_tag_map.md). Through Modbus you can:

- start and stop the pump;
- change the valve setpoint;
- inject and repair leaks.

**Changing parameters:** edit `config.yaml`, then regenerate data, retrain and re-export.
`tests/test_ml_export_and_parity.py` fails if `docs/config.json` is stale.

## Repository layout

```
config.yaml              all simulator / detector / Modbus parameters
leaksim/                 Python package (hydraulics, sensors, plant, scenario, simulator,
                         features, detectors, evaluate, streaming, modbus_tcp, modbus_server)
scripts/                 dataset generation, training/evaluation, web export, example plot
models/detectors.joblib  trained model + tuned thresholds
results/                 RESULTS.md, metrics.json, per-run test events, figures
docs/                    static dashboard (GitHub Pages) + Modbus tag map
tests/                   pytest suite (+ Node runner for JS parity)
```

## Limitations

**Simulation fidelity**

- **Everything is simulated.** The physics model was not calibrated against a physical rig.
  Noise levels, error magnitudes and the plant uncertainty come from typical datasheet-style
  values, not measurements.
- **Quasi-steady hydraulics.** There is no water hammer, pressure-wave propagation, air
  entrainment, temperature effect, pump cavitation or elevation change. Transient-based methods
  (negative pressure waves, which need fast sampling) cannot be studied with this model.
- **Idealised leaks.** Each leak is a fixed orifice to atmosphere. Real leaks grow, are
  pressure-dependent in other ways, can be intermittent, and can clog.
- **Simplified sensor errors.** Noise is white Gaussian. Real transmitters show correlated
  noise, hysteresis, temperature drift and occasional faults (stuck values, spikes, dropouts),
  none of which are modelled. A sensor fault would likely produce false leak alarms.
- **Hidden structural advantage.** The detectors know the model's structure, because the
  features use the same equations the simulator uses. Even with the extra valve
  rangeability and repeatability errors, that is a favourable assumption. On a real rig,
  model-form error would be larger and residual-based detection would degrade.

**Evaluation**

- **Labels exist only because the data is simulated.** The ML model is supervised, so a
  real rig would need labelled leak tests (for example, controlled bleed valves) or an
  unsupervised approach.
- **Commissioning assumption.** The calibrated features assume the first steady state after
  power-up is leak-free. If a leak already exists then, these features are biased.
- **Blind windows.** After every operating change, the reference-based detection is blind for
  25 s. A leak starting there is the dominant failure mode for the baseline.
- **Statistical power.** 100 test runs (16 pump-hours) and 20 sweep runs per size give wide
  confidence intervals. Zero false alarms in 16 hours does not mean the false-alarm rate is
  zero; the 95 % upper bound is about 0.19 per hour.
- **Scope of the ML tuning.** Hyperparameters were set once, not searched. Thresholds were
  chosen for F1, and a real deployment might trade recall for fewer false alarms.

**Integration**

- **Ignition not tested.** The Modbus server was tested with pymodbus as an independent
  client, but not against a live Ignition gateway. The addressing notes follow Ignition's
  documented defaults.
- **Not production-grade Modbus.** The server is a small custom implementation
  (function codes 1/2/3/4/5/6/15/16). pymodbus' own server datastore API is being reworked
  and did not support live updates cleanly in 3.16. The server has no authentication: run it
  only on a trusted network.
- **Indicative leak position.** The dashboard's leak position only places the marker and
  feeds the physics. The detectors do not localise leaks; with only two pressure points,
  localisation would be poorly conditioned.

## Development notes

The stages were built and pushed in order. Nothing failed outright, but these adjustments were
made along the way and are kept in the history:

- **Stage 2.** The first evaluation showed most missed leaks started inside the post-change
  blind window. I added commissioning-calibrated residual features. Because a purely
  multiplicative valve error would have flattered that calibration, I also added
  non-multiplicative valve errors (rangeability and repeatability) to the simulator, and a
  calibrated-residual-only detector as an ablation.
- **Stage 2.** A leak-size statistic was briefly wrong: during pump coast-down nearly all of
  the remaining flow goes out of the leak, which inflated "% of flow". Leak size is now
  measured only while the pump runs.
- **Stage 3.** The first JS port disagreed with Python on about 0.5 % of probabilities.
  Quantised ADC values sat exactly on tree split thresholds, and the two languages' summation
  orders differed at the 1e-10 level. Both now sum the smoothing window in the same order, and
  the model was retrained.
- **Stage 4.** pymodbus' server datastore could not be updated live in 3.16, so I replaced it
  with a small asyncio Modbus TCP server. pymodbus is still used as the test client.
