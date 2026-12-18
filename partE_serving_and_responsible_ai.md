# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. API & Training-Serving Parity (Task 1)

- FastAPI app in `app/main.py` loads `models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, and `models/cancel_threshold.json` once at start-up via `lifespan`.
- Both pipelines embed `src/features.py:build_features` via `FunctionTransformer` with frozen training-set `freq_counts`, eliminating training-serving skew.
- `tests/api_checks.py` verified: `GET /`, `GET /health`, `GET /info` return `200`; invalid inputs (`items=0`, `weather="snow"`) return `422`; 5 complete rows from `data/test.csv` match offline pipeline predictions within `<= 1e-9`; prompt injection to `/support/ask` is refused.

## 2. Packaging & Containerisation (Task 2)

- Created pinned `requirements.txt` (with CPU PyTorch index URL), `.gitignore`, `.dockerignore`, and `Dockerfile` (`python:3.13-slim`, cached `pip install`, Uvicorn on `0.0.0.0:8000`).
- **Docker availability note**: Docker Desktop / Engine is not installed on this Windows machine, so `docker build` could not be executed; the API was started and verified locally with Uvicorn (results in `docs/verification_log.md`), and `Dockerfile` is committed for inspection.

## 3. Release Gates (Task 3)

- `mlops/pipeline_gates.py` enforces three gates: data quality (`0` missing after imputation, exact `19` features, binary `cancelled`, no constant columns, minority share `>= 5%`), model quality (`ETA RMSE <= 70%` of baseline, `cancel PR-AUC >= 2x` positive rate, `0` NaNs), and output validity (`cancel` labels in `{0, 1}`, `ETA > 0`).
- Passing run exited `0`; `--simulate-fail` (constant `distance_km`) exited `1` with explicit failure reasons (logged in `docs/verification_log.md`).
- **Why the 5% minority-share threshold is configurable**: For naturally rarer events (e.g., 1–2% fraud or severe delays), a hard-coded 5% floor would reject valid production snapshots, so the threshold is parameterised and relaxed when domain base rates are lower.

## 4. Structured Logging & Latency Distribution (Task 4)

- Every prediction writes a single sanitised JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` (no PII or raw request bodies).
- `mlops/monitoring.py:MonitoringTracker` maintains counters (`total_predictions=200`, `total_errors=0`), last-100 cancel-flag gauge (`0.1625`), and latency quantiles over 200 simulated `TestClient` requests:
  - **P50**: **`43.04 ms`** | **P95**: **`190.37 ms`** | **P99**: **`227.57 ms`**.
- **Why P99 matters more than the average**: Mean latency hides tail spikes that violate checkout SLA budgets for the slowest 1% of high-traffic orders, whereas P99 directly measures worst-case user experience under load.

## 5. Drift Detection (Task 5)

### 5a. Unshifted Comparison (`data/train.csv` vs `data/test.csv`)

| feature | model_feature | bins_or_categories | ks_stat | ks_pvalue | psi | status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 |  |  | 0.0007 | no drift |

- Weather missing counts: `193` / `9568` in train reference, `46` / `2392` in test. No feature exceeds `PSI = 0.2`.

### 5b. Shifted Comparison (`data/train.csv` vs Shifted Test: `distance_km + 4`, `heavy_rain = 25%` / `598` of `2392` rows)

| feature | model_feature | bins_or_categories | ks_stat | ks_pvalue | psi | status |
| --- | --- | --- | --- | --- | --- | --- |
| items | model feature | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | model feature | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | model feature | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | model feature | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | model feature | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | model feature | 4 |  |  | 0.2326 | significant drift |

- **Retraining rule**: Trigger an automated model retraining and calibration review whenever any `model feature` shows `significant drift` (`PSI > 0.2`) across a rolling 24-hour window, or when two or more features remain in `monitor` (`0.1 <= PSI <= 0.2`) alongside a drop in rolling PR-AUC/RMSE. If only a `"not a model feature"` input (`prep_time_min`) drifts, investigate upstream kitchen-logging changes before retraining.

## 6. Responsible AI (Task 6)

### 6a. Fairness Audit by City (Cancel-Risk Threshold = `0.60`)

| city | n_orders | positives | selection_rate | tpr | fpr | precision |
| --- | --- | --- | --- | --- | --- | --- |
| Bengaluru | 518 | 33 | 0.1699 | 0.5152 | 0.1464 | 0.1932 |
| Delhi | 450 | 25 | 0.1378 | 0.5600 | 0.1129 | 0.2258 |
| Hyderabad | 426 | 29 | 0.1573 | 0.6552 | 0.1209 | 0.2836 |
| Mumbai | 525 | 29 | 0.2076 | 0.6552 | 0.1815 | 0.1743 |
| Pune | 473 | 41 | 0.1628 | 0.5122 | 0.1296 | 0.2727 |

- **Demographic parity difference**: **`0.0698`**
- **Equal opportunity difference**: **`0.1430`**
- **Selection ratio (`min / max`)**: **`0.6636`** (**`FLAGGED (< 0.80)`**)
- **Interpretation & mitigation**: Across cities, test positive counts are small (`24` to `41` cancelled orders per city), so single-order fluctuations shift TPR and selection rates noticeably; still, checking whether `selection_ratio` drops below `0.80` ensures no city is disproportionately burdened with confirmation calls. One mitigation is **city-calibrated thresholds (post-processing equalised opportunity)**, which equalises TPR or selection rates across cities at the trade-off of slightly higher overall INR cost (`120*FN + 15*FP`) when deviating from the global Bayes-optimal threshold.

### 6b. Privacy Classification & Logging Policy

| file | column_or_key | classification | rationale |
| --- | --- | --- | --- |
| restaurants.csv | restaurant_id | Quasi-identifier | Merchant key; combined with city/orders can narrow restaurant identity. |
| restaurants.csv | cuisine | Non-identifying | Coarse culinary category shared across dozens of merchants. |
| restaurants.csv | rating | Non-identifying | Public aggregate store rating. |
| restaurants.csv | avg_prep_min | Non-identifying | Operational kitchen average preparation time. |
| restaurants.csv | price_tier | Non-identifying | Coarse 1-3 pricing tier. |
| customers.csv | customer_id | Direct identifier | Uniquely identifies a customer account in platform tables. |
| customers.csv | city | Quasi-identifier | Geographic attribute that narrows identity when combined with order stats. |
| customers.csv | monthly_orders | Quasi-identifier | Behavioural frequency metric. |
| customers.csv | avg_order_value_inr | Quasi-identifier | Spending signature that can help re-identify outliers. |
| customers.csv | promo_share | Non-identifying | Aggregate behavioural ratio. |
| customers.csv | late_night_share | Quasi-identifier | Time-of-day behavioural pattern. |
| orders.csv | order_id | Direct identifier | Unique transaction primary key. |
| orders.csv | customer_id | Direct identifier | Links order directly to a customer account. |
| orders.csv | restaurant_id | Quasi-identifier | Merchant key; narrows location and timing context. |
| orders.csv | order_ts | Quasi-identifier | Minute-level timestamp enabling linkage attacks. |
| orders.csv | city | Quasi-identifier | Geographic attribute. |
| orders.csv | items | Non-identifying | Basket item count. |
| orders.csv | order_value_inr | Quasi-identifier | Exact rupee amount; high values are uniquely identifying. |
| orders.csv | distance_km | Quasi-identifier | Distance from merchant narrows customer residential area. |
| orders.csv | prep_time_min | Non-identifying | Operational kitchen prep duration. |
| orders.csv | rider_load | Non-identifying | Concurrent rider dispatch count. |
| orders.csv | weather | Non-identifying | Macro weather bucket. |
| orders.csv | payment_mode | Quasi-identifier | Payment preference attribute. |
| orders.csv | promo_used | Non-identifying | Binary promotion flag. |
| orders.csv | delivery_time_min | Non-identifying | Operational delivery duration. |
| orders.csv | cancelled | Non-identifying | Order outcome flag. |
| orders.csv | refund_issued | Non-identifying | Post-order refund status flag. |
| anomaly_truth.csv | order_id | Direct identifier | Unique transaction ID linking directly to orders.csv. |
| interactions.csv | user_id | Direct identifier | Unique panel user identifier. |
| interactions.csv | restaurant_id | Quasi-identifier | Rated merchant identifier. |
| interactions.csv | rating | Non-identifying | 1-5 star preference score. |
| tickets.csv | ticket_id | Direct identifier | Unique support ticket primary key. |
| tickets.csv | text | Quasi-identifier | Free-text message that may contain order/personal details. |
| tickets.csv | category | Non-identifying | Support triage category label. |
| help_center.json | doc_id | Non-identifying | Public policy document identifier. |
| help_center.json | text | Non-identifying | Public platform policy text. |
| golden_set.json | question | Quasi-identifier | Sample customer query text; could reveal query details if real user input. |
| golden_set.json | expected_doc_id | Non-identifying | Reference policy document identifier. |

- **Pseudonymisation vs Anonymisation**: *Pseudonymisation* replaces direct identifiers with reversible tokens or keyed hashes so records can still be linked back using a separate secret key, whereas *anonymisation* irreversibly strips or generalises identifying attributes so re-identification is no longer reasonably possible.
- **Prediction-log policy**: Production prediction logs (`logs/predictions.jsonl`) store **no customer, order, or restaurant identifiers at all** (not even pseudonymised IDs), recording only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` to eliminate re-identification risk while keeping latency/drift observability intact.

### 6c. Human Oversight Policy (3 Cancel-Risk Bands)

| risk_band | action | orders_per_1000 | cost_implication |
| --- | --- | --- | --- |
| Low risk (p < 0.35) | No action (standard dispatch) | 580.3000 | INR 0 intervention cost; 31 missed cancellations in test (1555 INR/1,000 FN exposure). |
| Medium risk (0.35 <= p < 0.60) | Automated proactive confirmation message (in-app/SMS) | 251.3000 | Near-zero messaging cost; nudges 36 likely cancellations in test before escalating to human agents. |
| High risk (p >= 0.60) | Human support confirmation call | 168.5000 | INR 15/call (2527 INR/1,000 call spend) to save INR 120 wasted rider dispatches on 90 true positives. |
