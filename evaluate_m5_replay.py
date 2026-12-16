"""Replay inventory policies on actual M5 unit sales with simulated supplier calendars."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from demand_scenarios import Item, Scenario
from evaluate_replenishment import (
    CALIBRATION_START,
    DAYS,
    TEST_START,
    fit_buffers,
    opening_stock,
    simulate_scenario,
)
from replenishment import Costs, forecast_errors

SOURCE = "https://doi.org/10.5281/zenodo.10203108"
SOURCE_SHA256 = "f368e66ed1dbecb48b2cc8fc589bf68b3deddbbb36bf5c88b4d6d0a09b9b6724"
STRATA = ("frequent", "mixed", "intermittent")
END_DAY = 1913


def stratum(prehistory: np.ndarray) -> str:
    zeros = np.mean(prehistory == 0)
    return "frequent" if zeros <= 0.25 else "mixed" if zeros < 0.70 else "intermittent"


def sample_sales(
    path: Path, store: str, seed: int, per_stratum: int
) -> tuple[Scenario, dict[str, int]]:
    if per_stratum < 1 or seed < 0:
        raise ValueError("Use a positive sample size and a nonnegative seed.")
    groups: dict[str, list[tuple[str, np.ndarray]]] = {name: [] for name in STRATA}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = csv.reader(stream)
        header = next(rows, [])
        required = [
            "id",
            "store_id",
            *(f"d_{day}" for day in range(END_DAY - DAYS + 1, END_DAY + 1)),
        ]
        if len(set(header)) != len(header) or not set(required) <= set(header):
            raise ValueError("Input needs unique ID, store, and consecutive M5 day columns.")
        sku_col, store_col, *day_cols = [header.index(name) for name in required]
        seen = set()
        for row in rows:
            if len(row) != len(header):
                raise ValueError(f"Wrong number of fields on line {rows.line_num}.")
            if row[store_col] != store:
                continue
            sku = row[sku_col]
            if not sku or sku in seen:
                raise ValueError(f"Missing or duplicate item-store ID on line {rows.line_num}.")
            seen.add(sku)
            units = np.fromiter((int(row[i]) for i in day_cols), dtype=np.int64, count=DAYS)
            if np.any(units < 0):
                raise ValueError(f"Negative unit sales on line {rows.line_num}.")
            history = units[:CALIBRATION_START]
            if np.count_nonzero(history) >= 8:
                groups[stratum(history)].append((sku, units))

    rng = np.random.default_rng(seed)
    items, demand, delivery = [], [], []
    for name, values in groups.items():
        if len(values) < per_stratum:
            raise ValueError(f"Store {store} has only {len(values)} eligible {name} items.")
        values.sort(key=lambda row: row[0])
        for index in sorted(rng.choice(len(values), size=per_stratum, replace=False)):
            sku, units = values[index]
            lead = int(rng.integers(3, 8))
            items.append(Item(sku, name, lead))
            demand.append(units)
            delivery.append(lead + (rng.random(DAYS) < 0.13).astype(int))
    return Scenario(tuple(items), np.stack(demand), np.stack(delivery)), {
        name: len(values) for name, values in groups.items()
    }


def evaluate(path: Path, store: str, seed: int, per_stratum: int) -> dict:
    with path.open("rb") as source:
        sha = hashlib.file_digest(source, "sha256").hexdigest()
    if sha != SOURCE_SHA256:
        raise ValueError("The CSV SHA-256 does not match the pinned M5 validation file.")
    normal, counts = sample_sales(path, store, seed, per_stratum)
    late = (np.arange(DAYS) >= TEST_START + 14) & (np.arange(DAYS) < TEST_START + 86)
    delayed = Scenario(normal.items, normal.demand, normal.realized_leads + 2 * late)
    costs = Costs()
    buffers, opening = fit_buffers(normal, 0.9), opening_stock(normal)
    models = {}
    for model in ("last", "mean28", "weekday", "sba"):
        errors = np.concatenate(
            [
                forecast_errors(units, model, item.nominal_lead + 1, TEST_START, DAYS)
                for item, units in zip(normal.items, normal.demand, strict=True)
            ]
        )
        models[model] = {"lead_horizon_mae": float(np.abs(errors).mean()), "windows": len(errors)}
    return {
        "source": SOURCE,
        "sha256": sha,
        "input_units": "recorded sales used as a request proxy",
        "supplier_delays": "simulated",
        "store": store,
        "seed": seed,
        "eligible_skus_by_stratum": counts,
        "sampled_skus": len(normal.items),
        "first_m5_day": END_DAY - DAYS + 1,
        "calibration_start_m5_day": END_DAY - DAYS + 1 + CALIBRATION_START,
        "test_start_m5_day": END_DAY - DAYS + 1 + TEST_START,
        "last_m5_day": END_DAY,
        "hypothetical_costs": {
            "holding_per_unit_day": costs.holding,
            "shortage_per_unit": costs.shortage,
            "per_order": costs.order,
        },
        "forecasting": models,
        "scenarios": {
            label: {
                observation: simulate_scenario(scenario, buffers, opening, costs, observation, seed)
                for observation in ("demand", "sales")
            }
            for label, scenario in (("ordinary_delivery", normal), ("supplier_delay", delayed))
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("m5_csv", type=Path)
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-stratum", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("artifacts/m5-replay.json"))
    args = parser.parse_args()
    result = evaluate(args.m5_csv, args.store, args.seed, args.per_stratum)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
