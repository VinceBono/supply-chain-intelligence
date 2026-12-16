"""Compare forecast-based purchasing decisions on paired synthetic scenarios."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np

from demand_scenarios import Scenario, scenarios
from replenishment import (
    Costs,
    Forecast,
    Observation,
    forecast_errors,
    forecast_total,
    simulate_policy,
    summarize,
)

DAYS = 400
CALIBRATION_START = 112
TEST_START = 238
POLICIES: dict[str, tuple[Forecast, bool]] = {
    "rolling_mean_no_buffer": ("mean28", False),
    "rolling_mean": ("mean28", True),
    "seasonal_weekday": ("weekday", True),
    "croston_sba": ("sba", True),
}
OBSERVATIONS: tuple[Observation, ...] = ("demand", "sales")


def fit_buffers(control: Scenario, quantile: float) -> dict[str, np.ndarray]:
    """Calibrate once, with every target window ending before the test starts."""
    result = {}
    for name, (method, buffered) in POLICIES.items():
        result[name] = np.zeros(len(control.items))
        if buffered:
            for i, item in enumerate(control.items):
                errors = forecast_errors(
                    control.demand[i],
                    method,
                    item.nominal_lead + 1,
                    CALIBRATION_START,
                    TEST_START,
                )
                result[name][i] = max(0.0, float(np.quantile(errors, quantile, method="higher")))
    return result


def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Aggregate counts before deriving service rates, and keep the cost units explicit."""
    add = (
        "demand",
        "sold",
        "lost",
        "orders",
        "stockout_days",
        "stock_days",
        "ending_on_hand",
        "ending_pipeline",
        "total_cost",
    )
    totals = {k: sum(row[k] for row in rows) for k in add}
    sku_days = len(rows) * (DAYS - TEST_START)
    return {
        **totals,
        "sku_days": sku_days,
        "unit_fill_rate": totals["sold"] / totals["demand"] if totals["demand"] else None,
        "stockout_day_rate": totals["stockout_days"] / sku_days,
        "mean_ending_stock": totals["stock_days"] / sku_days,
    }


def paired_cost_delta(
    rows: list[dict[str, Any]], reference: list[dict[str, Any]], seed: int
) -> dict[str, Any]:
    """Bootstrap SKU-level paired cost differences within each demand regime."""
    reference_cost = {row["sku"]: row["total_cost"] for row in reference}
    rng = np.random.default_rng(seed)
    point = 0.0
    replicate = np.zeros(1000)
    for regime in dict.fromkeys(row["regime"] for row in rows):
        delta = np.asarray(
            [
                row["total_cost"] - reference_cost[row["sku"]]
                for row in rows
                if row["regime"] == regime
            ]
        )
        point += float(delta.sum())
        replicate += delta[rng.integers(len(delta), size=(len(replicate), len(delta)))].sum(axis=1)
    denominator = len(rows)
    return {
        "mean_cost_delta_per_sku": point / denominator,
        "percentile_95": (np.quantile(replicate, [0.025, 0.975]) / denominator).tolist(),
    }


def simulate_scenario(
    scenario: Scenario,
    buffers: dict[str, np.ndarray],
    opening: np.ndarray,
    costs: Costs,
    observation: Observation,
    seed: int,
) -> dict[str, Any]:
    comparison = {}
    for name, (method, _) in POLICIES.items():
        rows = []
        for i, item in enumerate(scenario.items):
            ledger = simulate_policy(
                scenario.demand[i],
                scenario.realized_leads[i],
                test_start=TEST_START,
                nominal_lead=item.nominal_lead,
                opening_stock=int(opening[i]),
                method=method,
                safety_stock=buffers[name][i],
                observe=observation,
            )
            rows.append(
                {
                    "sku": item.sku,
                    "regime": item.regime,
                    "safety_stock": buffers[name][i],
                    **summarize(ledger, costs),
                }
            )
        comparison[name] = {
            "portfolio": aggregate(rows),
            "regimes": {
                regime: aggregate([r for r in rows if r["regime"] == regime])
                for regime in dict.fromkeys(item.regime for item in scenario.items)
            },
            "items": rows,
        }
    reference = comparison["rolling_mean"]["items"]
    for result in comparison.values():
        result["vs_buffered_rolling_mean"] = paired_cost_delta(result["items"], reference, seed)
    return comparison


def opening_stock(control: Scenario) -> np.ndarray:
    return np.asarray(
        [
            int(np.ceil(forecast_total(units[:TEST_START], item.nominal_lead + 1, "mean28")))
            for item, units in zip(control.items, control.demand, strict=True)
        ]
    )


def evaluate(
    *,
    seed: int = 42,
    items_per_regime: int = 6,
    buffer_quantile: float = 0.9,
    costs: Costs = Costs(),
) -> dict[str, Any]:
    if not 0 < buffer_quantile < 1 or any(
        not np.isfinite(c) or c < 0 for c in (costs.holding, costs.shortage, costs.order)
    ):
        raise ValueError("Expected an interior quantile and nonnegative finite unit costs.")
    paired = scenarios(
        seed=seed, days=DAYS, test_start=TEST_START, items_per_regime=items_per_regime
    )
    control = paired["control"]
    buffers = fit_buffers(control, buffer_quantile)
    opening = opening_stock(control)
    evaluations = {}
    for name, scenario in paired.items():
        comparison = {}
        for method in ("last", "mean28", "weekday", "sba"):
            errors = np.concatenate(
                [
                    forecast_errors(
                        scenario.demand[i], method, item.nominal_lead + 1, TEST_START, DAYS
                    )
                    for i, item in enumerate(scenario.items)
                ]
            )
            comparison[method] = {
                "horizon_mae": float(np.abs(errors).mean()),
                "windows": len(errors),
            }
        evaluations[name] = {
            "demand_visible_forecast_comparison": comparison,
            "decisions": {
                observation: simulate_scenario(scenario, buffers, opening, costs, observation, seed)
                for observation in OBSERVATIONS
            },
        }
    return {
        "provenance": "synthetic",
        "seed": seed,
        "items_per_regime": items_per_regime,
        "days": DAYS,
        "calibration_start": CALIBRATION_START,
        "test_start": TEST_START,
        "buffer_quantile": buffer_quantile,
        "hypothetical_costs": {
            "holding_per_unit_day": costs.holding,
            "shortage_per_unit": costs.shortage,
            "per_order": costs.order,
        },
        "versions": {"numpy": version("numpy"), "scipy": version("scipy")},
        "scenarios": evaluations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--items-per-regime", type=int, default=6)
    parser.add_argument("--buffer-quantile", type=float, default=0.9)
    parser.add_argument("--holding-cost", type=float, default=0.1)
    parser.add_argument("--shortage-cost", type=float, default=5.0)
    parser.add_argument("--order-cost", type=float, default=2.0)
    parser.add_argument("--output", type=Path, default=Path("artifacts/replenishment"))
    args = parser.parse_args()
    report = evaluate(
        seed=args.seed,
        items_per_regime=args.items_per_regime,
        buffer_quantile=args.buffer_quantile,
        costs=Costs(args.holding_cost, args.shortage_cost, args.order_cost),
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(report, allow_nan=False).replace("<", r"\u003c")
    (args.output / "dashboard.html").write_text(
        template.replace("{{REPORT_DATA}}", payload), encoding="utf-8"
    )
    print(args.output)


if __name__ == "__main__":
    main()
