# Pipeline leak detection simulator (simulated water test rig)

> **All data in this repository is simulated.** No measurements from physical
> hardware are included. Results describe the behaviour of detectors on a
> model of a rig, not on a real pipeline.

Work in progress. Stage 1 (simulator) is complete:

```bash
pip install -r requirements.txt
python scripts/plot_example_run.py        # results/example_run.png
python scripts/generate_dataset.py        # data/{train,val,test,sweep}
```

All parameters are in [`config.yaml`](config.yaml).

Stage 2 (detection) is complete:

```bash
python scripts/generate_dataset.py
python scripts/train_evaluate.py          # results/RESULTS.md, results/metrics.json
```

See [`results/RESULTS.md`](results/RESULTS.md). On simulated data, the ML model and
the threshold baseline are statistically indistinguishable on the test split. Leaks that
begin during the blind window after an operating change are the main failure mode for both.
