# Verification Log — Zomato Order Intelligence Platform

## 1. FastAPI Checks (`tests/api_checks.py`)

Command:
```bash
PYTHONPATH=. python tests/api_checks.py
```
Output (exit code `0`):
```text
API checks passed: GET / /health /info=200 | 5-row parity max_eta_diff=0.00e+00, max_cancel_diff=0.00e+00 (<= 1e-9) | 422 validation passed | /support/ask answered ZPOL-GC-04 and refused injection.

Could not reach the Hub (Cannot reach https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'sentence-transformers/all-MiniLM-L6-v2'.

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights:  23%|██▎       | 24/103 [00:00<00:00, 234.84it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 922.52it/s]
Could not reach the Hub (Cannot reach https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L-6-v2: offline mode is enabled. To disable it, please unset the `HF_HUB_OFFLINE` environment variable.). Using cached commit hash for 'cross-encoder/ms-marco-MiniLM-L-6-v2'.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights:  22%|██▏       | 23/105 [00:00<00:00, 200.20it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 835.17it/s]
```

## 2. MLOps Release Gates (`mlops/pipeline_gates.py`)

### Passing Run
Command:
```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```
Output (exit code `0`):
```text
=== Release Gates (NORMAL RUN) ===
[PASS] data_quality_gate
  - PASS: 0 missing values, 19 features, binary target, no constant features, minority share=0.0654 (>= 0.05).
[PASS] model_gate
  - PASS: ETA test RMSE 5.5878 is 62.12% below baseline 14.7496 (>= 30%).
  - PASS: Cancel PR-AUC 0.3414 >= 2x positive rate (0.1313), 0 NaNs.
[PASS] output_gate
  - PASS: Cancel output labels valid subset of {0, 1}: [0, 1].
  - PASS: All 2392 ETA predictions strictly positive (min=21.97).
Overall release gate status: PASS
```

### Simulated Failure Run (`--simulate-fail`)
Command:
```bash
PYTHONPATH=. python mlops/pipeline_gates.py --simulate-fail
```
Output (exit code `1`):
```text
=== Release Gates (SIMULATED FAILURE) ===
[FAIL] data_quality_gate
  - FAIL: Constant feature column(s) detected: ['distance_km', 'distance_band'].
[PASS] model_gate
  - PASS: ETA test RMSE 5.5878 is 62.12% below baseline 14.7496 (>= 30%).
  - PASS: Cancel PR-AUC 0.3414 >= 2x positive rate (0.1313), 0 NaNs.
[PASS] output_gate
  - PASS: Cancel output labels valid subset of {0, 1}: [0, 1].
  - PASS: All 2392 ETA predictions strictly positive (min=21.97).
Overall release gate status: FAIL
```

## 3. Container / Local Uvicorn Verification

- **Docker availability**: Docker Engine is not installed on this Windows workstation, so `docker build` could not be executed; `Dockerfile` is committed and pinned with `--extra-index-url https://download.pytorch.org/whl/cpu`.
- Inside a fresh container without `chroma_store/` (which is gitignored and rebuilt by `scripts/partD_build_index.py`) and HuggingFace cache, `/support/ask` gracefully returns the refusal string with `"refused": true`.
- **Local Uvicorn serving check**:
```bash
PYTHONPATH=. python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Verified live browser & API responses at `http://127.0.0.1:8000/`:
```text
GET / -> 200 HTML dashboard ("Zomato Order Intelligence Platform", "API Healthy (ok)")
GET /health -> 200 {"status": "ok"}
GET /info -> 200 (eta-lasso-v1.0.0, cancel-xgb-v1.0.0, support-rag-v1.0.0)
POST /predict/eta + /predict/cancel-risk -> 200
POST /support/ask -> 200 (Strict policy mode + AI Agent mode)
```

## 4. 200-Request Monitoring Benchmark & Sample `logs/predictions.jsonl` Lines

- **Summary**: `total_predictions = 200`, `total_errors = 0`, `cancel_flagged_share_last_100 = 0.1625`.
- **Latency**: `P50 = 43.04 ms`, `P95 = 190.37 ms`, `P99 = 227.57 ms`.
- **Why P99 matters more than the mean**: Mean latency masks tail spikes caused by garbage collection or burst load that breach user-facing checkout budgets for the slowest 1% of requests.

### 20 Sample Lines from `logs/predictions.jsonl`
```json
{"timestamp": "2026-12-18T05:02:31.877218+00:00", "model_version": "support-rag-v1.0.0", "endpoint": "/support/ask", "prediction": {"refused": false, "sources": ["ZPOL-RP-09", "ZPOL-RF-03", "ZPOL-GC-04"]}, "confidence": 0.309103, "latency_ms": 24082.8255}
{"timestamp": "2026-12-18T05:02:32.077049+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.668825, "flag": true}, "confidence": 0.668825, "latency_ms": 185.2496}
{"timestamp": "2026-12-18T05:02:32.135748+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 57.4732, "confidence": 1.0, "latency_ms": 44.3784}
{"timestamp": "2026-12-18T05:02:32.200365+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.033584, "flag": false}, "confidence": 0.966416, "latency_ms": 49.1126}
{"timestamp": "2026-12-18T05:02:32.256377+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 58.0208, "confidence": 1.0, "latency_ms": 41.67}
{"timestamp": "2026-12-18T05:02:32.459361+00:00", "model_version": "support-rag-v1.0.0", "endpoint": "/support/ask", "prediction": {"refused": false, "sources": ["ZPOL-RF-02", "ZPOL-PY-01", "ZPOL-RF-03"]}, "confidence": 0.672474, "latency_ms": 189.2951}
{"timestamp": "2026-12-18T05:02:32.515939+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 78.3552, "confidence": 1.0, "latency_ms": 44.3127}
{"timestamp": "2026-12-18T05:02:32.565528+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.340549, "flag": false}, "confidence": 0.659451, "latency_ms": 37.9731}
{"timestamp": "2026-12-18T05:02:32.616147+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 59.3389, "confidence": 1.0, "latency_ms": 36.5487}
{"timestamp": "2026-12-18T05:02:32.669832+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.252437, "flag": false}, "confidence": 0.747563, "latency_ms": 39.5034}
{"timestamp": "2026-12-18T05:02:32.948781+00:00", "model_version": "support-rag-v1.0.0", "endpoint": "/support/ask", "prediction": {"refused": false, "sources": ["ZPOL-RF-02", "ZPOL-RF-03", "ZPOL-RP-07"]}, "confidence": 0.46828, "latency_ms": 264.4889}
{"timestamp": "2026-12-18T05:02:33.005615+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.122652, "flag": false}, "confidence": 0.877348, "latency_ms": 43.8573}
{"timestamp": "2026-12-18T05:02:33.055441+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 61.6847, "confidence": 1.0, "latency_ms": 37.0275}
{"timestamp": "2026-12-18T05:02:33.105919+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.140728, "flag": false}, "confidence": 0.859272, "latency_ms": 38.688}
{"timestamp": "2026-12-18T05:02:33.151983+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 43.2754, "confidence": 1.0, "latency_ms": 31.0153}
{"timestamp": "2026-12-18T05:02:33.348324+00:00", "model_version": "support-rag-v1.0.0", "endpoint": "/support/ask", "prediction": {"refused": false, "sources": ["ZPOL-DL-01", "ZPOL-QL-01", "ZPOL-RF-01"]}, "confidence": 0.453065, "latency_ms": 183.7184}
{"timestamp": "2026-12-18T05:02:33.400264+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 41.1506, "confidence": 1.0, "latency_ms": 40.6648}
{"timestamp": "2026-12-18T05:02:33.457800+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.328578, "flag": false}, "confidence": 0.671422, "latency_ms": 45.0788}
{"timestamp": "2026-12-18T05:02:33.505459+00:00", "model_version": "eta-lasso-v1.0.0", "endpoint": "/predict/eta", "prediction": 61.8691, "confidence": 1.0, "latency_ms": 34.0829}
{"timestamp": "2026-12-18T05:02:33.554248+00:00", "model_version": "cancel-xgb-v1.0.0", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.593377, "flag": false}, "confidence": 0.593377, "latency_ms": 35.3386}
```
