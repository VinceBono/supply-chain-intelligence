"""Compare causal rolling forecasts on synthetic daily demand."""

import numpy as np


def backtest(demand: np.ndarray, window: int = 7) -> dict[str, float]:
    """Return mean absolute errors in units of daily demand."""
    demand = np.asarray(demand, dtype=float)
    if demand.ndim != 1 or window < 1 or len(demand) <= window:
        raise ValueError("Expected a one-dimensional series longer than the positive window.")
    if not np.isfinite(demand).all() or (demand < 0).any():
        raise ValueError("Demand must be finite and nonnegative.")
    # Forecast day i using only observations strictly before i.
    actual = demand[window:]
    naive = demand[window - 1 : -1]
    moving = np.array([demand[i - window : i].mean() for i in range(window, len(demand))])
    return {
        "naive_mae": float(np.abs(actual - naive).mean()),
        "moving_average_mae": float(np.abs(actual - moving).mean()),
    }


if __name__ == "__main__":
    print(backtest(np.random.default_rng(42).poisson(100, 180)))
