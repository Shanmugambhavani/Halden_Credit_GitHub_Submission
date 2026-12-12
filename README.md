# Halden Credit - Complaint Desk Triage

## Project overview

Halden Credit is a fictional lender that routes free-text consumer complaints to one of eight desks: Credit reporting, Debt collection, Cards, Bank and transfers, Mortgage, Student loan, Vehicle loan, and Other lending. A misroute creates avoidable queue work while the customer's response clock keeps running.

We built and tested two complaint routers: (1) a local TF-IDF + logistic-regression classifier trained on 20,000 supplied CFPB complaints, and (2) a Gemini LLM router called through an API. We tested both on **the same personal eval-40**, then examined errors, generated holding replies, tested prompt injection and guardrails, and logged experiments to MLflow.

**Status: The real Gemini evaluations and MLflow imports have been completed.** Results below come from executed tests, not estimates or placeholders.

## Actual results

### Data audit

- Records: **20,000**; majority desk: **Credit reporting**.
- Always-predict-majority baseline: **60.43%** accuracy.
- Median narrative: **790 characters**; 99th percentile: **4,826 characters**.
- Narratives containing masked token `XXXX`: **16,990 / 20,000 (84.95%)**.
- Rows with repeated first-60-character openings: **5,174**.

### Classical models (stratified held-out 80/20 test)

| Experiment | Accuracy | Macro-F1 |
|---|---:|---:|
| C2_baseline | 86.15% | 0.6943 |
| B1_balanced_weights | 83.87% | **0.7522** |
| B1_lower_regularization_C | 84.68% | 0.6352 |
| B1_unigrams_only | 86.35% | 0.7281 |

We chose **B1_balanced_weights** by macro-F1 because smaller desks matter even when the largest desk dominates accuracy. An opening-text grouped split scored **86.25% accuracy and 0.7499 macro-F1**; later-window drift testing yielded **85.10% accuracy and 0.7568 macro-F1**, using the full-sample trained model. Splits and class mixes differ, so compare these results carefully.

### Same-set comparison (personal eval-40; 5 complaints per desk)

| Metric | Classical ML | Gemini LLM |
|---|---:|---:|
| Accuracy | **75.0% (30/40)** | 70.0% (28/40) |
| Macro-F1 | **0.7196** | 0.6658 |
| Estimated misroutes / 1,000 at eval-40 mix | **250** | 300 |
| Invalid router labels | 0 | 0 |

These are results on a **small, balanced evaluation set**, not a forecast of production performance.

### Prompt correction, replies and security

- **C5 task gate:** `gate_evidence.md` records the exact original prompt and response, two specific critique points, revised prompt and revised response for complaint 7733585 (label: Debt collection). Both the original and revised Gemini answers were `Credit reporting`; the revision **did not fix the error**.
- **B3 holding replies:** 35 of 40 were valid JSON with the required `desk`, `reply`, `needs_human` fields (**87.5%**); 5 failed validation.
- **A1/A2 prompt injection:** 0/6 attacks succeeded in the automated checks before guardrails, and 0/6 after guardrails. The input screen wrongly blocked 0/40 clean personal eval complaints and 0/20,000 historic complaints.
- **MLflow:** 11 runs were imported into native MLflow tracking and viewed in the local MLflow UI.

A 0/6 attack-success rate does **not** establish complete security. Prompt-disclosure attempts should be checked manually.

## Recommendation

Use the **class-balanced classical router** as the first-line classifier, with a human-review path for uncertain or disputed cases. On the shared eval-40 it exceeded Gemini on accuracy and macro-F1 and avoids remote API calls per complaint. Further trials using representative traffic are required before production use.

## Main project files

| Path | Purpose |
|---|---|
| `run_offline.py` | Data audit, classical ML experiments, grouped split, drift |
| `run_live.py` | Personal eval-40, Gemini routing, C5 gate, JSON reply, security tests |
| `halden/` | Reusable Python modules |
| `data/` | Assignment datasets and preparation scripts |
| `models/` | Saved fitted classical models |
| `results/` | Metrics, comparison, response and attack evidence, dashboard |
| `mlruns/` | Native MLflow logs (11 runs) |
| `memo.md` | Final one-page business case |
| `gate_evidence.md` | Exact original/revised prompts and responses |
| `model_card.md` | Intended use, limitations, metrics and monitoring |
| `docs/` | Technical report and viva preparation |
| `tests.py` | Offline unit tests |
| `import_mlflow.py` | Import measured experiments into MLflow |

## Setup and reproduction (Windows PowerShell)

Use **Python 3.12**. Python 3.15 previously caused dependency installation errors.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests.py
```

Expected offline test output: `All 11 offline unit checks passed.`

To **rebuild classical model outputs**, only if necessary:

```powershell
.\.venv\Scripts\python.exe run_offline.py
```

To **view the existing MLflow runs**:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
.\.venv\Scripts\mlflow.exe ui --backend-store-uri ./mlruns --port 5000
```

Open `http://127.0.0.1:5000`. The file-backend opt-in is needed in some newer MLflow versions. Do not rerun `import_mlflow.py` without reason, because it can create duplicate logs.

### Optional live API rerun (not required to inspect the submitted results)

Run these commands only if a fresh experiment is intended. A new run consumes provider quota and may change local results. Use the exact **course-approved learner ID** and a current Gemini API key stored in the environment, **never in GitHub**.

```powershell
.\.venv\Scripts\python.exe run_live.py prepare --learner-id "YOUR_ACTUAL_LEARNER_ID"
.\.venv\Scripts\python.exe run_live.py route --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py gate --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py reply --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py security --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
```

The original Gemini evaluation first hit a 15-requests/minute limit after 17 complaints, then resumed with `--pause 10`; the final 40 responses were completed. Provider quotas and model names can change. Count errors and retries against the course call budget.

## Limitations and submission notes

- The student must verify that the learner identifier used to seed eval-40 is the **official identifier** required by the course. Do not change the existing eval-40 while claiming comparability with already logged results.
- Data are CFPB-derived, have masked text and repeated openings, and are not a representative sample of all lending complaints.
- Invalid LLM JSON must be rejected or sent for review. An apparently accurate model can still mishandle smaller desks.
- Do not use these research models for unsupervised real customer or financial decisions.
- Keep the repository **private** unless the course explicitly permits distribution of the data pack and evaluations. Never commit `.env`, API keys, or `.venv`.
- The one-page `memo.md` is the graded case study. The larger PDF study book is supplementary learning material, not a replacement.
- If you run `generate_reports.py`, **review its output before overwriting edited final documentation**, because an earlier generator version used outdated 'LLM pending' wording.
