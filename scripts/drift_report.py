"""Build the Evidently data-drift reports published as a CI artifact.

Compares the reference sample (``data/reference_data.csv``) with the demo
clients (``data/sample_clients.csv``), then with a copy of them where key
features are shifted on purpose, to show that the drift detection fires.
HTML reports are written to ``reports/`` (git-ignored: they weigh several MB).

Usage:
    python scripts/drift_report.py
"""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT / "reports"

# Most important features according to SHAP (notebook 05).
TOP_FEATURES = [
    "EXT_SOURCE_3", "EXT_SOURCE_2", "EXT_SOURCE_1", "AMT_CREDIT", "DAYS_EMPLOYED",
    "AMT_ANNUITY", "AMT_GOODS_PRICE", "AMT_INCOME_TOTAL", "DAYS_BIRTH",
    "DAYS_REGISTRATION", "DAYS_ID_PUBLISH", "REGION_POPULATION_RELATIVE",
]  # fmt: skip


def simulate_drift(df: pd.DataFrame) -> pd.DataFrame:
    """Shift a few key features the way a changing population would."""
    drifted = df.copy()
    drifted["AMT_INCOME_TOTAL"] *= 1.5  # wage inflation
    drifted["DAYS_BIRTH"] += 2000  # younger applicants
    for col in ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]:
        drifted[col] = (drifted[col] - 0.2).clip(0, 1)  # degraded external scores
    return drifted


def main() -> None:
    reference = pd.read_csv(ROOT / "data" / "reference_data.csv")
    current = pd.read_csv(ROOT / "data" / "sample_clients.csv")[reference.columns]
    features = [f for f in TOP_FEATURES if f in reference.columns]
    REPORTS_DIR.mkdir(exist_ok=True)

    for name, data in [("no_drift", current), ("with_drift", simulate_drift(current))]:
        report = Report([DataDriftPreset(columns=features, num_method="ks")])
        snapshot = report.run(reference_data=reference, current_data=data)
        path = REPORTS_DIR / f"data_drift_report_{name}.html"
        snapshot.save_html(str(path))
        drifted = next(
            m["value"]
            for m in snapshot.dict()["metrics"]
            if "DriftedColumnsCount" in m["metric_name"]
        )
        print(f"{path.relative_to(ROOT)}: {int(drifted['count'])}/{len(features)} drifted features")


if __name__ == "__main__":
    main()
