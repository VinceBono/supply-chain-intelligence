"""Rolling forecasts and a lost-sales order-up-to simulation."""

from dataclasses import dataclass
from typing import Literal

import numpy as np

Forecast = Literal["last", "mean28", "weekday", "sba"]
Observation = Literal["demand", "sales"]


def forecast_total(history: np.ndarray, horizon: int, method: Forecast) -> float:
    """Predict total units over a future horizon from completed days only."""
    if len(history) == 0 or horizon < 1 or method not in ("last", "mean28", "weekday", "sba"):
        raise ValueError("A forecast requires observations and a positive horizon.")
    if method == "last":
        return float(history[-1] * horizon)
    if method == "weekday":
        complete_weeks = min(len(history) // 7, 4)
        if complete_weeks:
            weekdays = history[-7 * complete_weeks :].reshape(complete_weeks, 7).mean(axis=0)
            return float(weekdays[np.arange(horizon) % 7].sum())
    if method == "sba":
        positions = np.flatnonzero(history > 0)
        if not positions.size:
            return 0.0
        alpha = 0.10
        amount = float(history[positions[0]])
        gap = float(positions[0] + 1)
        for prev, curr in zip(positions, positions[1:]):
            amount += alpha * (history[curr] - amount)
            gap += alpha * (curr - prev - gap)
        return float((1 - alpha / 2) * amount * horizon / gap)
    return float(history[-28:].mean() * horizon)


def forecast_errors(
    demand: np.ndarray, method: Forecast, horizon: int, first: int, stop: int
) -> np.ndarray:
    """Return realized minus forecast units for windows entirely inside a split."""
    return np.array(
        [
            demand[day : day + horizon].sum() - forecast_total(demand[:day], horizon, method)
            for day in range(first, stop - horizon + 1)
        ]
    )


@dataclass(frozen=True)
class Costs:
    holding: float = 0.10
    shortage: float = 5.0
    order: float = 2.0


@dataclass(frozen=True)
class Ledger:
    sales: np.ndarray
    lost: np.ndarray
    orders: np.ndarray
    receipts: np.ndarray
    closing_stock: np.ndarray
    outstanding: int


def simulate_policy(
    demand: np.ndarray,
    realized_leads: np.ndarray,
    *,
    test_start: int,
    nominal_lead: int,
    opening_stock: int,
    method: Forecast,
    safety_stock: float,
    observe: Observation,
) -> Ledger:
    """Place orders before today's demand, using nominal lead time to calculate the target."""
    if (
        demand.ndim != 1
        or demand.shape != realized_leads.shape
        or demand.dtype.kind not in "iu"
        or realized_leads.dtype.kind not in "iu"
        or np.any(demand < 0)
        or np.any(realized_leads < 1)
        or not 0 < test_start < len(demand)
        or nominal_lead < 1
        or opening_stock < 0
        or not np.isfinite(safety_stock)
        or safety_stock < 0
        or observe not in ("demand", "sales")
    ):
        raise ValueError("Invalid demand, replenishment calendar or opening conditions.")
    history = demand.copy()
    queue = np.zeros(len(demand) + int(realized_leads.max()), dtype=int)
    batches = len(demand) - test_start
    sales, lost, orders, receipts, closing = (np.zeros(batches, dtype=int) for _ in range(5))
    on_hand = opening_stock
    on_order = 0
    for t in range(test_start, len(demand)):
        i = t - test_start
        receipts[i] = queue[t]
        on_hand += receipts[i]
        on_order -= receipts[i]
        target = int(np.ceil(forecast_total(history[:t], nominal_lead + 1, method) + safety_stock))
        orders[i] = max(0, target - (on_hand + on_order))
        # The realized delay affects receipt timing after placement, never the forecast horizon.
        if orders[i]:
            queue[t + realized_leads[t]] += orders[i]
            on_order += orders[i]
        sales[i] = min(on_hand, demand[t])
        lost[i] = demand[t] - sales[i]
        on_hand -= sales[i]
        closing[i] = on_hand
        history[t] = sales[i] if observe == "sales" else demand[t]
    return Ledger(sales, lost, orders, receipts, closing, int(on_order))


def summarize(ledger: Ledger, costs: Costs) -> dict[str, int | float]:
    sales, lost = int(ledger.sales.sum()), int(ledger.lost.sum())
    orders = int(np.count_nonzero(ledger.orders))
    stock_days = int(ledger.closing_stock.sum())
    return {
        "demand": sales + lost,
        "sold": sales,
        "lost": lost,
        "orders": orders,
        "stockout_days": int(np.count_nonzero(ledger.lost)),
        "stock_days": stock_days,
        "ending_on_hand": int(ledger.closing_stock[-1]),
        "ending_pipeline": ledger.outstanding,
        "total_cost": stock_days * costs.holding + lost * costs.shortage + orders * costs.order,
    }
