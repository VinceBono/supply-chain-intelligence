# Supply Chain Intelligence

Simulate daily inventory replenishment with delayed receipts, disruptions, and lost sales. Compare rolling-average, day-of-week, and Croston SBA replenishment policies with the same demand, supplier calendar, and opening inventory.

In the seed 42 control, adding a safety buffer to the rolling mean raised fill rate from **84.1% to 95.4%**. Mean on-hand inventory rose from 6.6 to 14.4 units per SKU. With disrupted supply and sales-only visibility, the buffered Croston policy had lower modeled cost than the buffered rolling mean across the three reference seeds.

## Run

```bash
python -m pip install -r requirements.txt -c constraints-py312-linux.txt
python -m pytest -q
python evaluate_replenishment.py
```

Use Python 3.12 on Linux for the pinned reference run. Open `artifacts/replenishment/dashboard.html` to filter outcomes by disruption, demand visibility, and SKU pattern. The accompanying `report.json` includes paired cost intervals and per-SKU outcomes. Set `--seed 7` or `--seed 99` to repeat the sensitivity runs. `python demo.py` runs the original forecasting example.

[Experiment design, results, and assumptions](docs/replenishment-benchmark.md)

The [M5 sales replay](docs/m5-replay.md) uses actual recorded retail sales as request
proxies while simulating supplier arrivals, censored feedback, and inventory costs.
