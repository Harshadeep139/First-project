# Zomato Order Intelligence Platform

End-to-end, reproducible machine-learning and LLM support system for food-delivery operations (synthetic 20-day sprint capstone). The repository implements data cleaning and statistical auditing (Part A), delivery-time regression, cancellation-risk classification with cost-optimal thresholding, and a PyTorch neural challenger (Part B), customer segmentation, anomaly detection, and item-based collaborative filtering (Part C), a retrieval-augmented support assistant with input/output guardrails and judge evaluation (Part D), and FastAPI serving, release gates, structured logging, drift detection, and Responsible AI documentation (Part E).

---

## Repository Layout

```text
zomato-order-intelligence/
├── README.md
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
├── app/
│   ├── __init__.py
│   ├── assistant.py
│   ├── main.py
│   ├── rag_config.json
│   └── ui.py
├── data/
│   ├── generate_data.py
│   ├── restaurants.csv
│   ├── customers.csv
│   ├── orders.csv
│   ├── anomaly_truth.csv
│   ├── interactions.csv
│   ├── tickets.csv
│   ├── help_center.json
│   ├── golden_set.json
│   ├── oos_questions.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
├── src/
│   ├── __init__.py
│   ├── cleaning.py
│   ├── features.py
│   └── reporting.py
├── scripts/
│   ├── partA_clean_and_audit.py
│   ├── partB_eta.py
│   ├── partB_cancel.py
│   ├── partB_neural.py
│   ├── partC_customer_intelligence.py
│   ├── partD_build_index.py
│   ├── partD_support_assistant.py
│   └── partE_serving_and_mlops.py
├── reports/
│   ├── partA_data_audit.md
│   ├── partB_eta_model.md
│   ├── partB_cancel_risk.md
│   ├── partB_neural_challenger.md
│   ├── partC_customer_intelligence.md
│   ├── partD_support_assistant.md
│   └── partE_serving_and_responsible_ai.md
├── experiments/
│   └── experiment_log.csv
├── models/
│   ├── eta_pipeline.joblib
│   ├── cancel_pipeline.joblib
│   ├── cancel_threshold.json
│   └── cancel_mlp.pt
├── prompts/
│   ├── triage_zero_shot.txt
│   ├── triage_few_shot.txt
│   ├── rag_answer.txt
│   └── judge_rubric.txt
├── guardrails/
│   ├── __init__.py
│   ├── input_guard.py
│   └── output_guard.py
├── mlops/
│   ├── __init__.py
│   ├── pipeline_gates.py
│   ├── monitoring.py
│   └── drift.py
├── tests/
│   └── api_checks.py
├── docs/
│   ├── verification_log.md
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   └── decisions.md
├── logs/                  # gitignored runtime directory (predictions.jsonl)
└── chroma_store/          # gitignored persisted ChromaDB store (rebuilt by scripts/partD_build_index.py)
```

---

## Data Dictionary

| File | Columns and meaning |
| --- | --- |
| `orders.csv` (raw, deliberately dirty) | `order_id` identifier; `customer_id` joins to `customers.csv`; `restaurant_id` joins to `restaurants.csv`; `order_ts` order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`); `city` with inconsistent case, stray spaces and the spelling `"Bangalore"`; `items` number of items; `order_value_inr` basket value in Indian Rupees, some rows stored as text such as `INR 1,240`; `distance_km` restaurant-to-customer distance; `prep_time_min` kitchen preparation time; `rider_load` orders already assigned to the rider; `weather` (`clear`, `rain`, `heavy_rain`, or the text `NA`); `payment_mode`; `promo_used` (`0`/`1`); `delivery_time_min` target of Part B Stage 1 (ETA); `cancelled` (`0`/`1`) target of Part B Stage 2 (cancellation risk); `refund_issued` (`0`/`1`) recorded after the order outcome. |
| `restaurants.csv` | `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (`1` to `3`). |
| `customers.csv` | `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C). |
| `interactions.csv` | `user_id`, `restaurant_id`, `rating` (`1` to `5`). A separate rating panel (`3,000` users x `80` restaurants, ~91.8% sparse); `user_id` is not `customers.csv`'s `customer_id`. |
| `tickets.csv` | `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`). |
| `help_center.json`, `golden_set.json` | 18 policy documents (`doc_id`, `text`) and 16 questions with `expected_doc_id` that answers each. |
| `anomaly_truth.csv` | `order_id` of the 120 orders into which an abnormal basket (`25` to `39` items, `INR 14,000` to `40,000`) was injected; used only to score anomaly detectors in Part C. |
| `train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv` | Part A 80/20 stratified split (`seed 42`) with `is_value_outlier` flag (`train.csv`/`test.csv` retain missing values for pipeline CV; `*_imputed.csv` carry train-only median/mode imputation). |
| `oos_questions.json` | 8 out-of-scope questions (4 near-domain, 4 far-domain) used in Part D threshold sweep. |

---

## Stack & Free-Path Choices

- **Python stack**: Python `3.13.3` on Windows (`numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `imbalanced-learn==0.14.2`, `xgboost==3.4.1`, `shap==0.54.1`, `torch==2.15.0+cpu`, `joblib==1.6.0`, `fastapi==0.165.1`, `uvicorn==0.55.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `httpx2==2.17.1`, `chromadb==1.5.9`, `rank-bm25==0.2.2`, `langchain-text-splitters==1.2.0`, `transformers==5.26.0`, `sentence-transformers==6.3.0`). Exact pins are in `requirements.txt`.
- **Embedding & re-ranker models (Part D)**: Local Hugging Face CPU models `all-MiniLM-L6-v2` (384-d unit-normalised embeddings) stored in persisted `chroma_store/` (cosine distance), paired with BM25 (`rank-bm25`), Reciprocal Rank Fusion (`k=60`), and `cross-encoder/ms-marco-MiniLM-L-6-v2` re-ranking.
- **LLM triage, grounded QA, Level-2 guard & judge (Part D)**: Because the development machine has `< 4 GB` free RAM, `app/assistant.py` (`classify_ticket`, `answer`, `judge_answer`) and `guardrails/input_guard.py` (`level2_security_classifier`) use the explicitly permitted deterministic stubs with identical function signatures and strict JSON/label validation.
- **Containerisation (Part E)**: `Dockerfile` is written and committed (`python:3.13-slim`, CPU PyTorch wheel index, Uvicorn on `0.0.0.0:8000`). Docker Engine is not installed on this Windows workstation, so image build was not executed locally; the same FastAPI app was served and verified directly via Uvicorn.

---

## End-to-End Reproduction Commands

Run every command from the repository root (`zomato-order-intelligence/`) with `PYTHONPATH=.` (PowerShell: `$env:PYTHONPATH="."`):

| Order | Command | Key printed result |
| --- | --- | --- |
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400 \| cancel rate (clean): 0.0653` |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11960 \| max abs diff (NumPy vs pandas): 1.07e-13 \| saved reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | `FINAL Lasso test RMSE=5.5878 min (62.12% reduction vs baseline 14.7496), MAE=4.1556, R2=0.8565` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | `Best CV PR-AUC: XGBoost 0.2704 +/- 0.0334 \| Chosen threshold=0.60 \| Test cost=INR 5324.00/1,000` |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | `CancelMLP params=4609 \| Early stop epoch 15 (best 7, val PR-AUC=0.2850) \| Test PR-AUC=0.3100` |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `K=3 chosen \| IsolationForest F1=0.975 \| CF RMSE=1.0055 vs Global Mean 1.1751 (sparsity=0.9179)` |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Built ChromaDB collection: count=18, dim=384, max_policy_chars=130, max_indexed_chars=142` |
| 8 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | `Triage Zero-shot=0.950, Few-shot=1.000 \| Rerank MRR=0.8620, Hit@3=0.8750 \| Threshold=0.25` |
| 9 | `PYTHONPATH=. python tests/api_checks.py` | `API checks passed: GET=200 \| 5-row parity <= 1e-9 (0.00e+00) \| 422 passed \| injection refused` |
| 10 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `Overall release gate status: PASS (exit 0); --simulate-fail exits 1 on constant distance_km` |
| 11 | `PYTHONPATH=. python scripts/partE_serving_and_mlops.py` | `200 reqs P50=25.65ms P95=111.42ms P99=116.41ms \| Shifted distance_km PSI=4.8945 \| Reports & cards saved` |

---

## Running the API Locally

1. Create/activate a Python 3.11–3.13 virtual environment and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Build the gitignored ChromaDB vector store (first run downloads `all-MiniLM-L6-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` once):
   ```bash
   PYTHONPATH=. python scripts/partD_build_index.py
   ```
3. Start the FastAPI server:
   ```bash
   PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
4. Verify endpoints:
   ```bash
   PYTHONPATH=. python tests/api_checks.py
   ```
   Available endpoints: `GET /` (interactive HTML welcome dashboard), `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk`, `POST /support/ask`.
