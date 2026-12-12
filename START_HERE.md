# START HERE - Halden Credit Assignment

## What is already in this ZIP?

The source dataset and original utility scripts; trained classical ML models; measured C1/C2/B1/B2/A3 evidence; confusion matrices; an error-analysis case review; a drift report; a one-page case study memo; a model card; a standalone HTML dashboard; a runnable notebook; and code for all remaining API-dependent tasks. No LLM predictions have been fabricated.

## Five commands to finish your own required submission

1. Unzip into a folder and open a terminal **in that folder**.
2. Create a Python environment and run `pip install -r requirements.txt`.
3. Run `python run_live.py prepare --learner-id YOUR_ACTUAL_LEARNER_ID`.
4. Set your provider API key as an environment variable, then run `python run_live.py all --learner-id YOUR_ACTUAL_LEARNER_ID --provider gemini --model gemini-2.5-flash-lite --tier A`.
5. Run `python import_mlflow.py` and `python generate_reports.py`; review the exact gate critique, memo, and status. Push the folder to a **private** GitHub repo only after all deliverables are present.

On Windows PowerShell, set the key like:

```powershell
$env:GEMINI_API_KEY="YOUR_OWN_KEY"
```

On Mac/Linux, set it like:

```bash
export GEMINI_API_KEY="YOUR_OWN_KEY"
```

**Never paste your key into ChatGPT, commit it into the repo, or put it in the notebook.** Check provider quotas before calling. Your assignment also expects access keys on two providers.

If you cannot obtain a key or install MLflow, tell the course TA/faculty. Do not claim the LLM task gate is complete or invent scores. See `README.md` and `PROJECT_STATUS.md` for details.
