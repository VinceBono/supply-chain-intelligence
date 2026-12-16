import json

import numpy as np

from demand_scenarios import scenarios
from evaluate_replenishment import evaluate, fit_buffers
from replenishment import Costs, forecast_errors, forecast_total, simulate_policy, summarize


def test_weekday_prediction_cycles_from_the_next_day():
    history = np.tile(np.arange(1, 8), 4)
    assert forecast_total(history, 9, "weekday") == 31
    assert forecast_total(np.zeros(12), 3, "sba") == 0


def test_forecast_windows_do_not_cross_the_partition_boundary():
    demand = np.arange(10)
    errors = forecast_errors(demand, "last", 3, 4, 7)
    np.testing.assert_array_equal(errors, [6])
    demand[7:] = 999
    np.testing.assert_array_equal(forecast_errors(demand, "last", 3, 4, 7), errors)


def test_order_arrival_uses_the_lead_at_placement_and_conserves_inventory():
    demand = np.array([3, 2, 5, 0, 0])
    realized_leads = np.array([1, 2, 1, 1, 1])
    ledger = simulate_policy(
        demand,
        realized_leads,
        test_start=1,
        opening_stock=0,
        nominal_lead=1,
        method="last",
        safety_stock=0,
        observe="demand",
    )
    np.testing.assert_array_equal(ledger.orders, [6, 0, 4, 0])
    np.testing.assert_array_equal(ledger.receipts, [0, 0, 6, 4])
    np.testing.assert_array_equal(ledger.lost, [2, 5, 0, 0])
    assert ledger.orders.sum() == ledger.receipts.sum() + ledger.outstanding
    assert ledger.receipts.sum() == ledger.sales.sum() + ledger.closing_stock[-1]
    assert summarize(ledger, Costs(holding=1, shortage=2, order=3))["total_cost"] == 36


def test_sales_visibility_censors_the_observation_following_a_stockout():
    demand = np.array([1, 5, 5, 5])
    leads = np.ones(len(demand), dtype=int)
    kwargs = dict(test_start=1, opening_stock=0, nominal_lead=1, method="last", safety_stock=0)
    aware = simulate_policy(demand, leads, observe="demand", **kwargs)
    censored = simulate_policy(demand, leads, observe="sales", **kwargs)
    assert aware.orders[0] == censored.orders[0] == 2
    assert aware.orders[1] == 8
    assert censored.orders[1] == 0


def test_calibration_buffers_do_not_use_disrupted_test_observations():
    study = scenarios(seed=42, days=400, test_start=238, items_per_regime=2)
    control, disrupted = study.values()
    np.testing.assert_array_equal(control.demand[:, :238], disrupted.demand[:, :238])
    np.testing.assert_array_equal(
        control.realized_leads[:, :238], disrupted.realized_leads[:, :238]
    )
    assert np.any(control.demand[:, 238:] != disrupted.demand[:, 238:])
    for a, b in zip(fit_buffers(control, 0.9).values(), fit_buffers(disrupted, 0.9).values()):
        np.testing.assert_array_equal(a, b)


def test_every_policy_faces_identical_demands_within_a_scenario():
    report = evaluate(items_per_regime=1)
    json.dumps(report, allow_nan=False)
    for case in report["scenarios"].values():
        totals = [
            summary["portfolio"]
            for decision in case["decisions"].values()
            for summary in decision.values()
        ]
        assert len({row["demand"] for row in totals}) == 1
        assert all(row["sold"] + row["lost"] == row["demand"] for row in totals)
        assert all(0 <= row["unit_fill_rate"] <= 1 for row in totals)
