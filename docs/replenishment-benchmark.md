# Replenishment benchmark

The experiment simulates 18 fictional SKUs over 400 daily periods. Each seed produces six steady, six weekly, and six intermittent series. The control and disruption reuse the same random draws. During disruption, average demand rises 48% on test days 14–69 (zero-based), and the intermittent arrival probability rises 25%. New purchase orders placed on test days 14–85 take 2–3 additional days to arrive. Nominal supplier lead time is 2–7 days, with occasional one-day delays in both scenarios.

## Metering the decision

- **Before day 112** supplies initial demand history. **Days 112–237** calibrate a per-SKU safety buffer from the 90th percentile of realized-minus-forecast units over the lead horizon, with a floor of zero. Each calibration target window ends before the test.
- **Days 238–399** start with identical inventory for each policy. Each day starts with due receipts, then a purchase decision, then demand. Order quantity is the positive difference between the rounded-up `nominal lead + 1` day forecast plus the buffer and inventory position (on hand plus open orders). The extra day covers the interval to the next daily review. Each placed order uses the supplier delay at placement to determine its receipt date.
- **Demand visibility** supplies true requested units after each day. **Sales visibility** gives the forecaster only fulfilled units after the test starts, so shortages can depress later forecasts. The earlier buffer calibration assumes reliable demand-request history in both cases.
- **Costs** add 0.10 per unit of end-of-day inventory, 5 per lost unit, and 2 per order. The simulator treats unmet demand as lost sales. It excludes purchase price, backorders, minimum order sizes, warehouse capacity, and terminal inventory or pipeline value. Changing cost flags re-scores the same policy decisions.
- **Forecast MAE** averages absolute errors over all complete nominal lead-plus-review windows on a common history with all demand visible. **Fill rate** divides total fulfilled units by total requested units. **Mean on hand** averages end-of-day units across SKU-days. The 95% intervals in the JSON resample SKU-level cost differences against the buffered rolling mean within each regime. They quantify variation across the sampled synthetic SKUs with the scenario and seed fixed.

## Seed 42 results

| Scenario and information | Policy | Lost units | Fill rate | Mean on hand | Cost units |
| --- | --- | ---: | ---: | ---: | ---: |
| Control, all demand | Rolling mean without buffer | 3,364 | 84.1% | 6.6 | 22,846.1 |
| Control, all demand | Buffered rolling mean | 972 | 95.4% | 14.4 | 13,344.2 |
| Disruption, all demand | Buffered rolling mean | 4,295 | 82.7% | 12.9 | 29,449.2 |
| Disruption, sales only | Buffered rolling mean | 8,668 | 65.1% | 8.5 | 49,285.6 |
| Disruption, sales only | Buffered Croston SBA | 8,273 | 66.7% | 9.0 | 47,298.0 |

In the control, the weekday method had the lowest horizon MAE (7.29 units), and the buffered rolling mean incurred the lowest cost. During disruption, Croston SBA had the lowest horizon MAE (10.37 units). With all demand visible, the buffered rolling mean saved 530.8 cost units over buffered Croston SBA. With only sales visible, Croston SBA saved 1,987.6 cost units against the buffered rolling mean. That sales-only savings ranged from 1,987.6 to 2,605.3 cost units across seeds 42, 7, and 99. These are outcomes under the selected demand mechanism, lead times, and cost assumptions.

Croston SBA applies the Syntetos–Boylan bias adjustment to a smoothed nonzero-demand size and inter-arrival interval. [Syntetos and Boylan, 2005](https://doi.org/10.1016/j.ijforecast.2004.10.001)
