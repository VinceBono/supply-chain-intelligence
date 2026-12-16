import numpy as np
import pytest

from demo import backtest


def test_constant():
    assert backtest(np.ones(20)) == {"naive_mae": 0, "moving_average_mae": 0}


def test_known_values():
    assert backtest(np.array([1, 2, 3, 4]), 2) == {"naive_mae": 1, "moving_average_mae": 1.5}


@pytest.mark.parametrize("series", [[1, 2], [1] * 8 + [float("nan")], [1] * 8 + [-1]])
def test_invalid(series):
    with pytest.raises(ValueError):
        backtest(np.array(series))
