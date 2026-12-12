# PROJECT_STATUS - what is completed and what remains

## Measured and created in this package
- [x] Original training and drift data and supplied sample scripts included.
- [x] C1 audit (all five measures) and fixed-seed stratified 80/20 split.
- [x] C2 TF-IDF + logistic regression on held-out data, confusion matrix and metrics.
- [x] B1 four real classical experimental configurations, winner selected by macro-F1.
- [x] B2 top three confused pairs with five real cases each, plus exact-first-60-character grouped re-split.
- [x] A3 model card and later-window drift evaluation using a full-data trained model.
- [x] Six A1 attack narratives prepared and input/output guardrail code implemented.
- [x] Natural-mix training-data guardrail screen preview measured (0 blocked / 20,000).
- [x] Core unit tests, runnable scripts, report, case study memo, and visual dashboard.
- [x] Script to import recorded real experiment evidence into native MLflow runs.

## Still required before claiming a fully completed scored submission
- [x] Enter your REAL learner ID and run `python run_live.py prepare --learner-id YOUR_ID`.
- [x] Set YOUR personal provider API key, then run `python run_live.py route ...` for 40 genuine answers.
- [x] C4: compare both routers on personal eval-40 (same set).
- [x] C5: run gate for exact prompt/response, specific critique, revised prompt and response.
- [x] B3: run 40 JSON holding replies and count valid outputs.
- [x] A1/A2: run 6 injected attacks before/after guardrails; count false blocks on *your* clean eval40.
- [ ] Bonus: measure hybrid on personal eval40 (optional).
- [ ] Native MLflow run directory. Install MLflow and run `python import_mlflow.py` in your environment.
- [ ] Review the one-page memo and gate critique in your own words; confirm business conclusion against final live results.
- [ ] Push the final repo privately to GitHub and check `README.md` steps from a fresh environment.

**Do not represent pending work as executed.** No learner ID, provider API key or native MLflow environment was available when this package was built. Offline evidence is real.
