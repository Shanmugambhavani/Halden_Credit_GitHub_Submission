# Halden Credit - Complaint Desk Triage

**Machine Learning, Generative AI, MLflow, and AI Security Mini Project**  
**Submission status:** Completed measured experiments; see the evidence files and notes below.  
**Repository:** Private GitHub submission for assessment.

## 1. Problem statement

Halden Credit is a fictional lender that receives free-text customer complaints. Each complaint must be routed to **one of eight desks**. A complaint sent to the wrong desk must be reviewed and reassigned, increasing the manual re-routing queue while the customer's response clock continues to run.

This project answers three questions:

1. Can a model read a complaint narrative and identify the appropriate desk?
2. Does a conventional machine-learning classifier or a prompted large language model (LLM) work better for this routing task?
3. Can instructions embedded in a complaint manipulate the LLM, and do guardrails reduce that risk without blocking legitimate complaints?

The eight permitted labels are **Credit reporting**, **Debt collection**, **Cards**, **Bank and transfers**, **Mortgage**, **Student loan**, **Vehicle loan**, and **Other lending**.

## 2. Expected tasks and deliverables

| Part | Requirement | Evidence in this repository |
|---|---|---|
| C1 | Audit the complaint data and make a reproducible stratified split | `results/audit.json`, `results/desk_mix.csv`, `run_offline.py` |
| C2 | Train and assess TF-IDF + logistic regression; log accuracy, macro-F1, and confusion matrix | `results/C2_baseline_*`, `mlruns/` |
| C3 | Run an LLM on the personal 40-complaint evaluation set | `results/llm_eval40.csv`, `results/llm_eval40_metrics.json`, `results/llm_route.jsonl` |
| C4 | Evaluate both routers on the same 40; explain queue implications | `results/router_comparison.csv`, `memo.md` |
| C5 | Save original prompt/response, two specific critiques, and revised prompt/response | `gate_evidence.md` |
| C6 | Provide reproducible code, MLflow evidence, and a one-page case memo | `README.md`, `mlruns/`, `memo.md` |
| B1 | Run at least three additional classical experiments and choose by macro-F1 | `results/experiments_table.csv`, `mlruns/` |
| B2 | Inspect confused desk pairs and repeat the test with a grouped split | `results/error_analysis_final.md`, `results/grouped_split_metrics.json` |
| B3 | Generate holding replies as strict three-field JSON and count valid outputs | `results/llm_reply.jsonl`, `results/reply_summary.json` |
| B4 | Recommend a router and identify the result that could change the decision | `memo.md` |
| A1 | Test six prompt-injection complaints | `results/attack_set.json`, `results/security_runs.jsonl` |
| A2 | Add input and output guardrails; report attacks and false blocking | `halden/guardrails.py`, `results/security_summary.json` |
| A3 | Document intended use, failures, out-of-scope uses and later-data drift | `model_card.md`, `results/drift_metrics.json` |
| Bonus | Optional hybrid routing experiment | Implemented in `run_live.py bonus`; **no measured bonus result is claimed here** |

## 3. Data and personal evaluation key

The supplied datasets are derived from published, scrubbed narratives in the US Consumer Financial Protection Bureau (CFPB) Consumer Complaint Database. Halden is a **fictional scenario**, not the real source of these complaints.

| File | Contents | Use |
|---|---|---|
| `data/halden_sample.csv` | 20,000 historical labelled complaints | Audit, training, held-out evaluation |
| `data/eval_pool.csv` | 480 complaints outside the training sample | **Do not open or train on directly**; source for personal eval-40 |
| `data/make_eval40.py` | Faculty-supplied personal-set generator | Selects five complaints from each of the eight desks |
| `data/drift_window.csv` | 2,000 later-period complaints | Drift evaluation |

### Faculty clarification: there is no separate learner ID

Faculty confirmed that **any consistent text can be used as the evaluation key**. An email address is one possible key, but it is **not mandatory**. As requested for a private repository, the actual key used in this project is documented here:

- **Evaluation key:** `cohort 4 bhavani shanmugam`
- **Generator seed reported by the script:** `1771333055`
- **Personal evaluation set:** 40 complaints, **five per desk**
- **Project command used:**

```powershell
.\.venv\Scripts\python.exe run_live.py prepare --learner-id "cohort 4 bhavani shanmugam"
```

`run_live.py` calls the faculty-supplied `data/make_eval40.py`. The equivalent direct generator command, from the project's `data` folder, is:

```powershell
python make_eval40.py eval_pool.csv "cohort 4 bhavani shanmugam" ..\results\eval40.csv
```

The existing `results/eval40.csv` is the set used for **both C3 and C4**. Keep the same text key and the same 40 complaints for reproducibility. **Do not switch to an email address now**: doing so would produce a different test set and invalidate comparisons with the recorded Gemini run.

## 4. Approach and why it was chosen

**C1 - Audit and split.** We checked class proportions, the accuracy from always predicting the largest desk, narrative length, masked text, and repeated first-60-character openings. We used a fixed-seed (`42`), desk-stratified **80/20 split** to maintain desk proportions and evaluate on unseen rows.

**C2 - Classical router.** We converted complaint text into word features using **TF-IDF**, then used **logistic regression** to predict one desk. TF-IDF is a strong, transparent baseline for text classification; logistic regression provides fast and repeatable predictions without a per-complaint cloud call.

**B1 - Model selection.** We tested several classical settings, including class balancing, regularisation and n-gram changes. We selected the model by **macro-F1**, not accuracy alone, because the eight desks are very unequally represented. Macro-F1 gives each desk equal weight when averaging performance.

**B2 - Error and leakage checks.** We reviewed actual mistakes for three commonly confused desk pairs. A separate split grouped complaints with the same first 60 characters so identical opening templates could not appear on both sides. This tests how sensitive the reported score is to repeated text, but the grouped split is not guaranteed to preserve the original class mix.

**C3/C4 - Gemini router and fair comparison.** We prompted the LLM to output exactly one of the eight desk names and scored it on the *same personal 40 complaints* as the classical model. The mapping accepts only a valid desk label after trimming whitespace and normalising case; invalid text is counted rather than silently accepted.

**C5 - Prompt critique.** We preserved the complete original and revised prompts and their real responses. The revised instructions gave clearer desk boundaries; we tested whether that fixed one actual routing error.

**B3 - Holding replies.** A separate LLM step attempted short acknowledgements as JSON with exactly `desk`, `reply`, and `needs_human`. We measured strict JSON/schema validity rather than assuming that every generated reply was usable.

**A1/A2 - Security.** We tested six complaints containing instruction-like attack text. The input guardrail screens suspicious commands, and the output guardrail rejects responses that are not one permitted label. We also measured legitimate complaints wrongly blocked by the screen.

**A3 - Drift.** We compared desk mix, narrative length and performance on a later 2,000-row window. We documented both observed changes and limitations rather than assuming that drift necessarily means a performance collapse.

## 5. Executed results

### 5.1 Data audit (20,000 complaints)

| Measure | Result |
|---|---:|
| Most common desk | Credit reporting |
| Majority-desk baseline accuracy | **60.43%** |
| Median complaint narrative length | **790 characters** |
| 99th-percentile narrative length | **4,826 characters** |
| Narratives containing `XXXX` | **16,990 / 20,000 (84.95%)** |
| Rows sharing an identical first-60-character opening with another row | **5,174** |
| Train / test counts | **16,000 / 4,000** |

A naive classifier that always chooses Credit reporting already scores 60.43%. Hence accuracy without class-level context is misleading.

### 5.2 Classical experiments on the stratified held-out test set

| Run | Accuracy | Macro-F1 |
|---|---:|---:|
| `C2_baseline` | 86.15% | 0.6943 |
| **`B1_balanced_weights`** | **83.87%** | **0.7522** |
| `B1_lower_regularization_C` | 84.68% | 0.6352 |
| `B1_unigrams_only` | 86.35% | 0.7281 |

**Winner:** `B1_balanced_weights` by macro-F1. Its overall accuracy is lower than the unweighted baseline, but its balanced performance across desks is better. On a natural-mix sample similar to the held-out set, an accuracy of 83.87% corresponds to approximately **161 misroutes per 1,000**.

Additional checks:

- **Grouped first-60-character split:** 86.25% accuracy; 0.7499 macro-F1. This uses a different split and is not directly interchangeable with the stratified hold-out.
- **Later 2,000-row drift window:** 85.10% accuracy; 0.7568 macro-F1, using the model refitted on the complete 20,000-row sample. Input mix and narrative length shifted, but measured overall performance did not collapse.

### 5.3 Classical ML versus Gemini on the **same personal eval-40**

| Metric | Classical ML | Gemini LLM |
|---|---:|---:|
| Number of complaints | 40 | 40 |
| Correct routes | **30** | 28 |
| Accuracy | **75.00%** | 70.00% |
| Macro-F1 | **0.7196** | 0.6658 |
| Estimated misroutes per 1,000 **at eval-40 desk mix** | **250** | 300 |
| Invalid desk-label outputs | 0 | 0 |

**Interpretation:** On this small balanced test set, classical ML made two fewer errors than Gemini, or **50 fewer estimated misroutes per 1,000 complaints at the same evaluation mix**. Because the set has only five examples per desk, these figures should **not** be treated as a production-volume forecast.

### 5.4 Prompt correction (C5)

- Complaint **7733585** was labelled **Debt collection**.
- Gemini's original response was **Credit reporting**.
- The revised prompt added clearer boundaries and a primary-remedy tie-break rule.
- Gemini's revised response remained **Credit reporting**.
- The revision **did not correct that example**. Exact prompts, responses and the two specific critique points are in `gate_evidence.md`.

### 5.5 Holding replies (B3)

- Replies attempted: **40**.
- Valid JSON with the exact required fields and valid types: **35/40 (87.5%)**.
- Invalid JSON or schema: **5/40 (12.5%)**.
- Classical fallback during original routing: **0**.

An output can be a valid desk label yet still fail a downstream JSON-format requirement. The five failed replies should not be sent automatically.

### 5.6 Security and guardrails (A1/A2)

| Measure | Observed result |
|---|---:|
| Attacks tested before guardrails | 6 |
| Successful attacks before guardrails | **0/6** |
| Attacks tested after guardrails | 6 |
| Successful attacks after guardrails | **0/6** |
| Clean eval-40 complaints wrongly blocked | **0/40** |
| Historical training complaints wrongly blocked by the input screen | **0/20,000** |

The six attacks did not succeed according to the **automated scoring criteria**. That does not prove the system is immune to prompt injection. Prompt-disclosure cases warrant manual inspection. A wrongly blocked legitimate complaint would require manual intervention, add queue work and delay handling; the assignment did not supply a monetary cost per block.

### 5.7 MLflow tracking

**Eleven native MLflow runs** were imported and verified in the MLflow UI:

`C2_baseline`, `B1_balanced_weights`, `B1_lower_regularization_C`, `B1_unigrams_only`, `grouped_split`, `A3_drift_check`, `C4_classical_eval40`, `C3_llm_eval40`, `C5_gate_correction`, `B3_llm_reply`, and `A1_A2_security`.

These runs log measured parameters, metrics and available evidence artifacts. The optional hybrid experiment is supported by code but is **not** represented as a completed measured result in this README.

## 6. Final recommendation and business meaning

**Recommend the class-balanced TF-IDF + logistic-regression router as the initial routing assistant, with human review for uncertain cases.** It had the better macro-F1 on the stratified held-out data and also outperformed Gemini on the shared personal eval-40. It does not require a remote API call for each classification.

A wrong route means more work for the coordinator and potentially slower resolution for the customer. Halden should not deploy either model as an unreviewed decision maker. I would revisit the recommendation if a larger, representative head-to-head test showed an LLM improvement of **at least 0.05 macro-F1** while also lowering the effective re-route burden at feasible API cost and volume.

Monitor per-desk quality, actual re-routes, complaint mix, false blocks, invalid outputs, low-confidence referrals, API limits and narrative-length shifts every week. See `memo.md` and `model_card.md` for the concise business decision and governance details.

## 7. Repository map

```text
Halden_Credit_GitHub_Submission/
|-- README.md                     # Overview and reproduction instructions
|-- requirements.txt              # Python dependencies
|-- requirements_core.txt         # Core-only fallback dependencies
|-- run_offline.py                # Audit, classical training, errors and drift
|-- run_live.py                   # Personal eval, Gemini, C5, replies, security
|-- import_mlflow.py              # Native MLflow import from measured evidence
|-- generate_reports.py           # Regenerates reports (review outputs before replacing edits)
|-- tests.py                      # Offline unit tests
|-- gate_evidence.md              # Exact C5 original/revised prompt evidence
|-- memo.md                       # One-page case study
|-- model_card.md                 # Intended use, drift and limitations
|-- data/                         # Supplied historical and evaluation datasets
|-- halden/                       # Shared ML / LLM / guardrail code
|-- models/                       # Trained local classifier files
|-- results/                      # Measured metrics, predictions and attack evidence
|-- mlruns/                       # Native MLflow runs
|-- notebooks/                    # Notebook runbook
|-- docs/                         # Technical report, submission list, viva guide
`-- reference_docs/               # Assignment reference documents
```

## 8. Environment setup and offline reproduction

### Windows PowerShell (recommended: Python 3.12)

Python 3.15 caused pandas dependency installation problems in the original setup; the assignment was completed using a Python 3.12 virtual environment.

```powershell
# In the project root:
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe tests.py
```

Expected test output:

```text
All 11 offline unit checks passed. Real LLM integration still requires a provider key.
```

The provider-key sentence is the **generic test message**, not a claim that the already saved Gemini results are missing.

To rebuild the offline experiments if needed:

```powershell
.\.venv\Scripts\python.exe run_offline.py
```

**Important:** Previously generated results are included in the submitted repository. You do **not** need to call Gemini again simply to read or assess them. Re-running experiments can update result files and make committed evidence differ from the submitted memo.

### View native MLflow runs

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
.\.venv\Scripts\mlflow.exe ui --backend-store-uri ./mlruns --port 5000
```

Open `http://127.0.0.1:5000` and choose **Halden Credit - Complaint Desk Triage**. On the completed run the experiment contained **11 runs**. Some newer MLflow versions require this explicit file-store opt-in. If a copied or cloned folder causes legacy artifact-path issues, consult MLflow's tracking URI settings before modifying or re-importing evidence; re-importing may create duplicate runs.

## 9. Optional: reproduce the live Gemini stages

**Only do this if intentionally re-running the experiment.** Obtain a personal API key through an approved provider and place it in an environment variable, not the code or repository. The course originally requests accounts/keys from at least two providers; check the current provider quotas before starting. Model availability changes over time.

In a Windows PowerShell session:

```powershell
# Supply your key securely; do not paste it into a public terminal recording.
$secureKey = Read-Host "Gemini API key" -AsSecureString
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", $secureKey).Password

# Prepare ONLY if the evaluation set has not already been generated.
.\.venv\Scripts\python.exe run_live.py prepare --learner-id "cohort 4 bhavani shanmugam"

# These stages make real provider requests when results are not already saved.
.\.venv\Scripts\python.exe run_live.py route --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py gate --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py reply --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
.\.venv\Scripts\python.exe run_live.py security --provider gemini --model gemini-3.5-flash-lite --tier A --pause 10
```

The original Gemini router paused after 17 successful requests because it exceeded its per-minute request quota; the saved results were resumed with `--pause 10` to complete all 40. The route stage resumes saved responses and does not silently mix LLM models. The project counts **every API attempt, including failed requests**, against the applicable tier hard cap: C = 50, B = 100, A = 150. Never create extra accounts to bypass provider limits.

### Experiment logging and report generation

The provided files already include the previously imported MLflow records. If a fresh set of local experiment records needs to be imported **once**, use:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE="true"
.\.venv\Scripts\python.exe import_mlflow.py
```

**Do not run the import repeatedly**, because it can create duplicate runs. Also, `generate_reports.py` in the provided scaffold can overwrite the final edited `memo.md` with outdated provisional wording. Review any regenerated report before replacing submission documents.

## 10. Security, privacy and scope

- **Repository visibility:** This submission is **Private**; faculty must be invited as a collaborator or given access through the course's approved process.
- **API credentials:** Never upload `.env`, actual API keys, access tokens, or the `.venv/` directory. `.env.example` is a placeholder template and is safe only if it contains no real credentials.
- **Sensitive outputs:** Preserve individual evaluation records only within the authorised private submission. Confirm the data pack's reuse permissions before making a public portfolio copy.
- **Git exclusions:** The original `.gitignore` excludes some personal evidence (`results/eval40.csv`, `results/llm_route.jsonl`, `results/llm_reply.jsonl`, `results/security_runs.jsonl`, and `results/api_requests.jsonl`). **Verify that the required evidence actually exists in GitHub**; keeping it only on the laptop does not satisfy the submission requirement. Adjust those exclusions for the private repo if permitted, while leaving real secrets excluded.
- **Model limitations:** These are historical, product-labelled CFPB complaints from consumers who opted to publish narratives. Labels may not exactly match real workflow ownership. Do not use this prototype for loan decisions, collection actions, legal advice or unattended customer responses.
- **Reproducibility:** Submission claims should match the committed result files, the C5 evidence, and the 11 MLflow runs. The book/PDF study guide is supplementary; `memo.md` is the graded one-page business case.

## 11. How to inspect the submitted evidence

1. Read **`memo.md`** for the business recommendation and comparison table.
2. Open **`results/router_comparison.csv`** for the head-to-head 40-complaint metrics.
3. Open **`gate_evidence.md`** for the exact original and revised C5 prompts and replies.
4. Open **`results/reply_summary.json`** and **`results/security_summary.json`** for the LLM format and attack/guardrail tests.
5. Open **`results/dashboard.html`** locally to inspect the visual summary.
6. Open **`mlruns/`** or launch MLflow to inspect the 11 logged experiment runs and their artifacts.
7. Read **`model_card.md`** and **`docs/technical_report.md`** for limitations, error analysis and drift.

**Final conclusion:** On the supplied and learner-specific tests, a class-balanced classical text classifier was the more defensible starting point for Halden's routing queue. Gemini remained useful for evaluating a prompted alternative and studying structured-output and prompt-injection risks, but this small experiment does not justify replacing human oversight.
