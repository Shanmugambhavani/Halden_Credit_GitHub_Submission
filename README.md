# Halden Credit - Complaint Desk Triage

This repository contains a reproducible project solution scaffold plus **genuine classical ML experiment results** from the supplied CFPB sample. It also contains working code for the LLM router, reply step, attack/guardrail evaluation and a hybrid bonus, but **LLM results are not generated without your own API key and learner ID**.

## 1. Requirements

- Python 3.11+ and internet access for installing Python packages and for LLM APIs.
- Personal learner ID (determines your individual eval-40).
- At least two personal free provider accounts/keys, among Google AI Studio, Groq and OpenRouter. Check the real daily limits screen and follow the stricter of its cap and the assignment cap.
- Copy `.env.example` as a guide. Never commit API keys. You can use terminal environment variables.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_OWN_KEY"
```

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GEMINI_API_KEY="YOUR_OWN_KEY"
```

The bundled code was offline-tested with scikit-learn 1.8.0. Versions and model IDs may vary; check the provider documentation/console. `requirements_core.txt` can be used if MLflow cannot be installed immediately, but **the final submission requires native MLflow runs**.

## 2. Reproduce the classical work (no LLM calls)

```bash
python tests.py
python run_offline.py
python generate_reports.py
```

This runs C1/C2, B1/B2, plus the A3 drift comparison and preliminary guardrail testing. Verified evidence is in `results/`, trained `joblib` models in `models/`. The run records in `results/experiments.json` are not themselves native MLflow data.

## 3. Generate your personal eval-40

**Do not read `data/eval_pool.csv` manually or train on it.** Use the supplied, original generator:

```bash
python run_live.py prepare --learner-id YOUR_ACTUAL_LEARNER_ID
```

This runs `data/make_eval40.py`, writes `results/eval40.csv` and scores the classical model on these 40. It will not overwrite an existing set once LLM evidence exists. Your learner ID, not a generic example ID, must be used for submission.

## 4. Live LLM experiments with a real key

Gemini example (model can be updated in the config/CLI as needed):

```bash
python run_live.py route --provider gemini --model gemini-2.5-flash-lite --tier A
python run_live.py reply --provider gemini --model gemini-2.5-flash-lite --tier A
python run_live.py gate --provider gemini --model gemini-2.5-flash-lite --tier A
python run_live.py security --provider gemini --model gemini-2.5-flash-lite --tier A
python run_live.py bonus
python generate_reports.py
```

Or perform all LLM stages at once after setup:

```bash
python run_live.py all --learner-id YOUR_ACTUAL_LEARNER_ID --provider gemini --model gemini-2.5-flash-lite --tier A
python generate_reports.py
```

Other supported providers: `--provider groq --model openai/gpt-oss-20b` (set `GROQ_API_KEY`) or `--provider openrouter --model YOUR_MODEL_ID:free` (set `OPENROUTER_API_KEY`). Free models, availability and quota change. The assignment specifically limits OpenRouter free calls. Tier C hard cap 50, B hard cap 100, A hard cap 150 across attempted calls, including errors; `results/api_requests.jsonl` tracks every attempt. Calls can be resumed, but provider daily limits may be more restrictive.

**Important:** Data sent to free APIs must come only from the assignment pack, including the attack cases derived from its narratives. Never transmit your own personal details or outside client data. Keep learner outputs in a private repository if they include complaint content.

## 5. Native MLflow (compulsory)

MLflow was not installable in the package-generation environment (network restricted). The verified metrics/artifacts are preserved. Install the dependencies on your machine, then run:

```bash
python import_mlflow.py
mlflow ui --backend-store-uri ./mlruns --port 5000
```

Open http://127.0.0.1:5000 and verify every run described is shown. The tracking directory must match the path passed to `import_mlflow.py`. Submit the entire `mlruns/` directory containing the real native runs. This command produces the runs; an empty mlruns directory is not sufficient.

## 6. Read and inspect deliverables

- `memo.md`: one-page business case (rerun generator after live calls).
- `model_card.md`: full model card, limitations and drift.
- `gate_evidence.md`: created ONLY after a real revised LLM call. Review both specific critique points against the complaint text.
- `docs/technical_report.md`: analysis with measured scores and evidence references.
- `docs/viva_prep.md`: five-minute oral defense guide.
- `docs/submit_checklist.md`: every required deliverable.
- `results/dashboard.html`: local visual research dashboard.
- `results/router_comparison.csv`: created when both routers are scored on personal eval40.

## 7. Quick QA / common issues

- If API returns 429, check the provider's actual limits and local `api_requests.jsonl`; stop at the hard cap. Do not open extra accounts to bypass it.
- If LLM returns a sentence, that is `__INVALID__` rather than a successful routing label; the mapping rule accepts only exact desk names after trimming and case-folding.
- A staged run resumes from successful, saved output rows; failed requests are still in the call budget.
- The grouped split groups exact first-60-character openings. It is not guaranteed stratified; interpret class-mix differences with care.
- Real CFPB product-derived labels and masked text are imperfect. Do not use the model for automated complaint decisions in production without validation and review.

## 8. End-of-project check

The official learner brief requires README instructions, scripts/notebook, **real MLflow runs**, compulsory LLM task gate evidence and `memo.md`. Grade only evidence you can reproduce, not estimates. The user must review any auto-generated wording to ensure it describes their actual results and is explainable in the viva.

Original API docs: https://ai.google.dev/gemini-api/docs ; https://console.groq.com/docs/openai ; https://openrouter.ai/docs
