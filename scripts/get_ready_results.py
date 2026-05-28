#!/usr/bin/env python3
"""Collect filtered results from ``results/*.csv`` into
``scripts/ready_results.csv``. Idempotent: re-running picks up any new
result files. Filter knobs (``FILTER_CONFIGS`` / ``SEED_MIN`` /
``SEED_MAX``) are at the top of the file."""

from __future__ import annotations

import csv
import re
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
OUT_CSV = PROJECT_ROOT / "scripts" / "ready_results.csv"

# ── Filter configuration ────────────────────────────────────────────────────

SEED_MIN: int = 1
SEED_MAX: int = 10

FILTER_CONFIGS: list[dict] = [
    {"loss": "mse",        "tre": 1.0, "sea": 1.0, "shap": 1.0},
    {"loss": "mse",        "tre": 1.0, "sea": 1.0, "shap": 0.0},
    {"loss": "mssad_plus", "tre": 1.0, "sea": 1.0, "shap": 1.0},
    {"loss": "mssad_plus", "tre": 1.0, "sea": 1.0, "shap": 0.0},
]

_LAMBDA_TOL = 1e-6


def _approx(a: float, b: float) -> bool:
    return abs(a - b) < _LAMBDA_TOL


def passes_filter(
    train_loss: str,
    test_loss: str,
    tre: float,
    sea: float,
    shap: float,
    seed: int,
) -> bool:
    if train_loss != test_loss:
        return False
    if not (SEED_MIN <= seed <= SEED_MAX):
        return False
    loss = train_loss
    for cfg in FILTER_CONFIGS:
        if cfg["loss"] != loss:
            continue
        if (
            _approx(tre, cfg["tre"])
            and _approx(sea, cfg["sea"])
            and _approx(shap, cfg["shap"])
        ):
            return True
    return False


# ── Filename helpers ─────────────────────────────────────────────────────────


def parse_timestamp(stem: str) -> datetime | None:
    """Pull ``YYYYMMDD_HHMMSS`` from
    ``{MODEL}_{train_loss}_{test_loss}_{seed}_{YYYYMMDD}_{HHMMSS}_{8hex}``."""
    parts = stem.split("_")
    if len(parts) < 3:
        return None
    date_str = parts[-3]
    time_str = parts[-2]
    try:
        return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def model_from_stem(stem: str) -> str:
    return stem.split("_")[0]


# ── CSV parsing ──────────────────────────────────────────────────────────────


def parse_result_csv(path: Path) -> dict | None:
    """Parse one per-experiment result CSV, or return None on failure."""
    try:
        import pandas as pd
    except ImportError:
        sys.exit(
            "pandas is required: pip install pandas"
        )

    try:
        df = pd.read_csv(path, index_col=0, header=0)
    except Exception:
        return None

    def get(name: str):
        try:
            return df.loc[name].iloc[0]
        except (KeyError, IndexError):
            return None

    # Dataset is only present in the multi-line Hyper-parameter blob.
    hyp = get("Hyper-parameter")
    if hyp is None:
        return None
    m = re.search(r"dataset:(\S+)", str(hyp))
    if not m:
        return None
    dataset = m.group(1)

    train_loss = get("Train Loss")
    test_loss = get("Test Loss")
    if train_loss is None or test_loss is None:
        return None

    try:
        tre = float(get("trend lambda"))
        sea = float(get("seasonality lambda"))
        shap = float(get("shape lambda"))
        seed = int(float(get("seed")))
    except (TypeError, ValueError):
        return None

    rpa_raw = get("RPA F1")
    pa_raw = get("PA F1")

    return {
        "dataset": dataset,
        "model": model_from_stem(path.stem),
        "seed": seed,
        "train_loss": str(train_loss).strip(),
        "test_loss": str(test_loss).strip(),
        "tre_lambda": tre,
        "sea_lambda": sea,
        "shap_lambda": shap,
        "rpa_f1": None if rpa_raw is None else float(rpa_raw),
        "pa_f1": None if pa_raw is None else float(pa_raw),
        "_timestamp": parse_timestamp(path.stem),
    }


# ── Deduplication key ────────────────────────────────────────────────────────


def record_key(rec: dict) -> tuple:
    return (
        rec["dataset"],
        rec["model"],
        rec["train_loss"],
        rec["test_loss"],
        round(rec["tre_lambda"], 6),
        round(rec["sea_lambda"], 6),
        round(rec["shap_lambda"], 6),
        rec["seed"],
    )


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    if not RESULTS_DIR.exists():
        print(f"[get_ready_results] results/ dir not found: {RESULTS_DIR}")
        return

    csv_files = sorted(RESULTS_DIR.glob("*.csv"))
    print(
        f"[get_ready_results] {datetime.now():%Y-%m-%d %H:%M:%S} "
        f"scanning {len(csv_files)} file(s) in {RESULTS_DIR}"
    )

    # key -> (record, timestamp); keep the latest-timestamp duplicate.
    best: dict[tuple, tuple] = {}
    skipped_parse = 0
    skipped_filter = 0
    accepted = 0

    for path in csv_files:
        rec = parse_result_csv(path)
        if rec is None:
            skipped_parse += 1
            continue

        if not passes_filter(
            rec["train_loss"],
            rec["test_loss"],
            rec["tre_lambda"],
            rec["sea_lambda"],
            rec["shap_lambda"],
            rec["seed"],
        ):
            skipped_filter += 1
            continue

        key = record_key(rec)
        ts = rec.get("_timestamp")
        prev = best.get(key)
        if prev is None or (ts is not None and (prev[1] is None or ts > prev[1])):
            best[key] = (rec, ts)
            accepted += 1

    print(
        f"[get_ready_results] parsed={len(csv_files) - skipped_parse}  "
        f"filter_skip={skipped_filter}  kept={len(best)} unique combo(s)"
    )

    rows = []
    for rec, _ in best.values():
        rows.append(
            {
                "dataset": rec["dataset"],
                "model": rec["model"],
                "seed": rec["seed"],
                "train_loss": rec["train_loss"],
                "test_loss": rec["test_loss"],
                "tre_lambda": rec["tre_lambda"],
                "sea_lambda": rec["sea_lambda"],
                "shap_lambda": rec["shap_lambda"],
                "rpa_f1": rec["rpa_f1"],
                "pa_f1": rec["pa_f1"],
            }
        )

    rows.sort(
        key=lambda r: (
            r["model"],
            r["seed"],
            r["dataset"],
            r["train_loss"],
            round(r["shap_lambda"], 6),
        )
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "seed",
        "dataset",
        "train_loss",
        "test_loss",
        "tre_lambda",
        "sea_lambda",
        "shap_lambda",
        "rpa_f1",
        "pa_f1",
    ]
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[get_ready_results] wrote {len(rows)} row(s) → {OUT_CSV}")


if __name__ == "__main__":
    main()
