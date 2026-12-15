"""Generate the simulated dataset (train/val/test + sensitivity sweep).

Usage: python scripts/generate_dataset.py [--out data/]
Output is Parquet if pyarrow is installed, else compressed CSV.
ALL DATA IS SIMULATED.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from leaksim import load_config  # noqa: E402
from leaksim.simulator import generate_split, generate_sweep  # noqa: E402


def save(df, path: Path):
    try:
        df.to_parquet(path.with_suffix(".parquet"))
        return path.with_suffix(".parquet")
    except Exception:
        df.to_csv(path.with_suffix(".csv.gz"), index=False)
        return path.with_suffix(".csv.gz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        t0 = time.time()
        df = generate_split(cfg, split)
        p = save(df, out / split)
        print(f"{split}: {df.run_id.nunique()} runs, {len(df)} rows -> {p} ({time.time()-t0:.1f}s)")
    t0 = time.time()
    df = generate_sweep(cfg)
    p = save(df, out / "sweep")
    print(f"sweep: {df.run_id.nunique()} runs, {len(df)} rows -> {p} ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
