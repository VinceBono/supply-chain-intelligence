import csv

import numpy as np

from evaluate_m5_replay import DAYS, END_DAY, sample_sales


def test_m5_sampling_uses_only_precalibration_history(tmp_path):
    path = tmp_path / "sales.csv"
    header = ["id", "store_id", *(f"d_{d}" for d in range(END_DAY - DAYS + 1, END_DAY + 1))]

    def write(last):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            for stride in (1, 2, 5):
                for index in (1, 2):
                    sales = [int(pos % stride == 0) for pos in range(DAYS - 1)]
                    writer.writerow([f"{stride}-{index}", "CA_1", *sales, last])

    write(0)
    before, counts = sample_sales(path, "CA_1", 42, 1)
    write(27)
    after, _ = sample_sales(path, "CA_1", 42, 1)
    assert counts == {"frequent": 2, "mixed": 2, "intermittent": 2}
    assert before.items == after.items
    np.testing.assert_array_equal(before.realized_leads, after.realized_leads)
    np.testing.assert_array_equal(before.demand[:, :-1], after.demand[:, :-1])
    assert after.demand[:, -1].tolist() == [27, 27, 27]
