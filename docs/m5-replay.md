# Replay policies using recorded retail sales

This run uses 24 item-store series from Walmart store CA_1 in the University of Nicosia's M5 archive. Days 1514–1913 supply 400 daily observations per item. The first 112 days determine eligibility and group selection. The next 126 days fit safety buffers. The last 162 days are held out. Selection uses the number of observed sales days and three zero-sales-rate bands, with eight items sampled per band at seed 42.

```bash
mkdir -p artifacts/m5-input
curl -fL 'https://zenodo.org/records/10203108/files/sales_train_validation.csv?download=1' -o artifacts/m5-input/sales_train_validation.csv
python evaluate_m5_replay.py artifacts/m5-input/sales_train_validation.csv
```

The CLI verifies the source SHA-256. The replay treats observed sales as a proxy for requests. It uses simulated supplier lead times and the synthetic benchmark cost assumptions. In the delayed scenario it adds two days to lead times for a fixed portion of the test. The sales-feedback condition supplies only fulfilled proxy units to the next forecast. Raw data is downloaded from the [M5 source record](https://doi.org/10.5281/zenodo.10203108).

## Reference comparison

| Delivery and feedback | Policy | Proxy units missed / 5,216 | Simulated fill rate |
| --- | --- | ---: | ---: |
| Ordinary delivery, full proxy visibility | Rolling mean without buffer | 1,195 | 77.1% |
| Ordinary delivery, full proxy visibility | Buffered rolling mean | 255 | 95.1% |
| Supplier delay, full proxy visibility | Buffered rolling mean | 472 | 91.0% |
| Supplier delay, fulfilled units only | Buffered rolling mean | 632 | 87.9% |

In CA_1, the rolling mean had the lowest lead-horizon forecast MAE, 2.77. Croston SBA had the lowest hypothetical cost in each CA_1 replay condition. Repeating the same sampling protocol in TX_1 and WI_1 also increased fill when the rolling mean used a buffer.

| Store | Ordinary delivery without buffer | Ordinary delivery with buffer | Delayed delivery with buffer and fulfilled-unit feedback |
| --- | ---: | ---: | ---: |
| CA_1 | 77.1% | 95.1% | 87.9% |
| TX_1 | 77.2% | 95.2% | 88.2% |
| WI_1 | 73.9% | 92.4% | 84.0% |

The lowest hypothetical cost in the delayed, fulfilled-unit scenario came from Croston SBA in CA_1, the buffered mean in TX_1, and the buffered weekday model in WI_1. For operational inventory validation, use requested quantities including unmet demand, actual receipt times, and the site's inventory costs.
