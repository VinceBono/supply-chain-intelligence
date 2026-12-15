# Supply Chain Intelligence

Compare naive and moving-average demand forecasts using rolling-origin evaluation on synthetic daily demand. Each forecast uses only prior observations. MAE is reported in demand units.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q
python demo.py
```

This baseline uses stationary synthetic demand, not actual supply-chain data. Inventory optimization, seasonal forecasting and supplier risk are planned. CI results are not yet verified.
