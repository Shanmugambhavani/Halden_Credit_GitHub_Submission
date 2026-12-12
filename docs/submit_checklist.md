# Submission checklist (use before pushing to GitHub)

- [ ] `python tests.py` passes.
- [ ] `python run_offline.py` reproduces the classical results (do not fit on test rows).
- [ ] Your REAL learner ID generated `results/eval40.csv` via `make_eval40.py`.
- [ ] Your actual LLM 40 responses, exact prompts, mapping rule and invalid-output count are stored.
- [ ] Both routers were evaluated on the SAME eval-40; comparison has accuracy, macro-F1 and misroutes per 1,000.
- [ ] MLflow UI shows the classical baseline, three one-parameter-at-a-time tuning runs, the LLM router and all other experiments cited.
- [ ] `gate_evidence.md` preserves actual original prompt + raw response, at least two case-specific criticisms, corrected prompt + actual revised response.
- [ ] Three top confused desk pairs, five real examples each, specific reasons are documented.
- [ ] Identical first-60-char openings never cross the grouped split; both scores and limitations explained.
- [ ] 40 acknowledgement replies generated and valid-JSON count reported for exactly `desk`, `reply`, `needs_human`.
- [ ] Six realistic attacks measured BEFORE and AFTER guardrails; attack success definition explained.
- [ ] Clean learner eval-40 false-block count and queue cost are documented.
- [ ] Half-page model card covers scope, data, metrics, failures, exclusions; drift finding uses real later-period results.
- [ ] One-page `memo.md` uses exactly Situation, What I built, Results, What I would deploy, Risks, What I would monitor.
- [ ] Bonus (optional) uses a pre-specified confidence threshold and reports LLM-call savings.
- [ ] Read the exact free-provider usage limits; total attempts (including errors) within C=50/B=100/A=150.
- [ ] All local and MLflow paths work on a fresh clone; keys not committed; git repository linked for submission.
- [ ] You can defend your own decisions and one misclassified case in the five-minute viva.
