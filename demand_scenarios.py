"""Fictional daily demand and supplier calendars for a replenishment experiment."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import poisson

Regime = Literal["steady", "weekly", "intermittent"]
REGIMES: tuple[Regime, ...] = ("steady", "weekly", "intermittent")


@dataclass(frozen=True)
class Item:
    sku: str
    regime: Regime
    nominal_lead: int


@dataclass(frozen=True)
class Scenario:
    items: tuple[Item, ...]
    demand: np.ndarray
    realized_leads: np.ndarray


def scenarios(
    *, seed: int, days: int, test_start: int, items_per_regime: int = 6
) -> dict[str, Scenario]:
    """Pair a control and disruption using common demand and supplier draws."""
    if not 0 < test_start < days or items_per_regime < 1:
        raise ValueError("The test boundary and item count must allow a nonempty simulation.")
    dates = np.arange(days)
    surge = (dates >= test_start + 14) & (dates < test_start + 70)
    supplier_delay = (dates >= test_start + 14) & (dates < test_start + 86)
    weekdays = np.array([1.38, 1.30, 1.17, 1.03, 0.97, 0.61, 0.54])
    items, steady_demands, surge_demands, steady_leads, delayed_leads = [], [], [], [], []

    for regime_index, regime in enumerate(REGIMES):
        for k in range(items_per_regime):
            rng = np.random.default_rng([seed, regime_index, k])
            nominal = int(rng.integers(2, 8))
            magnitude = rng.uniform(3, 14)
            intensity = magnitude * (weekdays[dates % 7] if regime == "weekly" else np.ones(days))
            arrival_probability = rng.uniform(0.13, 0.32) if regime == "intermittent" else 1.0
            draws = np.maximum(rng.random(days), np.finfo(float).tiny)
            arrivals = rng.random(days)
            lead_draws = rng.random(days)
            control_demand = poisson.ppf(draws, intensity)
            stressed_demand = poisson.ppf(draws, intensity * np.where(surge, 1.48, 1.0))
            if regime == "intermittent":
                control_demand *= arrivals < arrival_probability
                stressed_demand *= arrivals < arrival_probability * np.where(surge, 1.25, 1.0)
            control_lead = nominal + (lead_draws < 0.13).astype(int)
            extra_delay = np.where(supplier_delay, 2 + (lead_draws < 0.45), 0)

            items.append(Item(f"{regime}-{k + 1:02}", regime, nominal))
            steady_demands.append(control_demand.astype(int))
            surge_demands.append(stressed_demand.astype(int))
            steady_leads.append(control_lead)
            delayed_leads.append(control_lead + extra_delay)

    return {
        "control": Scenario(tuple(items), np.asarray(steady_demands), np.asarray(steady_leads)),
        "disruption": Scenario(tuple(items), np.asarray(surge_demands), np.asarray(delayed_leads)),
    }
