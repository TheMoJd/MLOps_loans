"""Generate the synthetic demo datasets shipped with the repository.

The Home Credit (Kaggle) licence forbids redistributing the data, so the
repository does not contain any real client row. Instead, the app, the tests
and the CI drift report use synthetic data with the exact schema the model
expects:

- ``data/sample_clients.csv``: clients served by the Gradio demo (with ``SK_ID_CURR``)
- ``data/reference_data.csv``: drift baseline (same features, without ``SK_ID_CURR``)

Each column is drawn independently from per-feature marginal statistics stored
in ``data/feature_stats.json`` (Bernoulli rate for boolean flags, 21 quantiles
for numeric features). Only these aggregates are committed; correlations
between features are not preserved, so the data is good for demos and tests,
not for training.

Usage:
    python scripts/make_synthetic_data.py                 # regenerate the CSVs
    python scripts/make_synthetic_data.py stats REAL.csv  # rebuild the stats from
                                                          # your own Kaggle-derived sample
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
STATS_PATH = DATA_DIR / "feature_stats.json"
CONFIG_PATH = ROOT / "model" / "config.json"

QUANTILES = np.linspace(0, 1, 21)
SEED = 42
N_CLIENTS = 200
N_REFERENCE = 1000


def compute_stats(real: pd.DataFrame) -> dict:
    """Summarise each column with marginal statistics only (no row is kept)."""
    stats = {}
    for col in real.columns:
        s = real[col].dropna()
        if s.dtype == bool or set(s.unique()) <= {0, 1}:
            stats[col] = {"kind": "bool", "p": round(float(s.astype(float).mean()), 4)}
            if s.dtype != bool:  # 0/1 integer flag: keep the integer dtype
                stats[col]["int"] = True
        else:
            is_int = pd.api.types.is_integer_dtype(s)
            q = np.quantile(s.astype(float), QUANTILES)
            stats[col] = {
                "kind": "int" if is_int else "float",
                "quantiles": [round(float(v), 6) for v in q],
            }
    return stats


def sample_column(spec: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` values from a column spec (inverse-CDF on the quantiles)."""
    if spec["kind"] == "bool":
        flags = rng.random(n) < spec["p"]
        return flags.astype(np.int64) if spec.get("int") else flags
    values = np.interp(rng.random(n), QUANTILES, spec["quantiles"])
    return np.round(values).astype(np.int64) if spec["kind"] == "int" else values


def generate(stats: dict, features: list[str], n: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame({col: sample_column(stats[col], n, rng) for col in features})


def main() -> None:
    if len(sys.argv) == 3 and sys.argv[1] == "stats":
        real = pd.read_csv(sys.argv[2])
        STATS_PATH.write_text(json.dumps(compute_stats(real), indent=1) + "\n")
        print(f"Wrote {STATS_PATH.relative_to(ROOT)} ({real.shape[1]} columns)")
        return

    stats = json.loads(STATS_PATH.read_text())
    features = json.loads(CONFIG_PATH.read_text())["feature_names"]
    rng = np.random.default_rng(SEED)

    clients = generate(stats, features, N_CLIENTS, rng)
    # Unique, clearly synthetic client ids (real Home Credit ids stop at 456255).
    clients["SK_ID_CURR"] = np.arange(900_001, 900_001 + N_CLIENTS)
    clients.to_csv(DATA_DIR / "sample_clients.csv", index=False, float_format="%.6g")

    reference = generate(stats, [f for f in features if f != "SK_ID_CURR"], N_REFERENCE, rng)
    reference.to_csv(DATA_DIR / "reference_data.csv", index=False, float_format="%.6g")

    print(f"sample_clients.csv: {clients.shape}, reference_data.csv: {reference.shape}")


if __name__ == "__main__":
    main()
