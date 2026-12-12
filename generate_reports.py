"""Generate evidence-grounded report, memo, model card and a standalone visual dashboard.
Safe to rerun after LLM API stages. Unavailable LLM results stay explicitly pending.
"""
import base64
from html import escape
from pathlib import Path
import pandas as pd
from halden.common import ROOT, RESULTS, DESKS, read_json, write_json
from run_live import build_attacks
from halden.guardrails import screen_input

fmt=lambda v:f'{v:.3f}'
pct=lambda v:f'{v*100:.2f}%'

def main():
    audit=read_json(RESULTS/'audit.json')
    baseline=read_json(RESULTS/'C2_baseline_metrics.json')
    winning=read_json(RESULTS/'classical_summary.json')
    grouped=read_json(RESULTS/'grouped_split_comparison.json')
    drift=read_json(RESULTS/'drift_metrics.json')
    errors=read_json(RESULTS/'error_analysis.json')
    compare=read_json(RESULTS/'router_comparison.json')
    llm=read_json(RESULTS/'llm_eval40_metrics.json')
    reply=read_json(RESULTS/'reply_summary.json')
    security=read_json(RESULTS/'security_summary.json')
    hybrid=read_json(RESULTS/'hybrid_summary.json')
    if not all([audit,baseline,winning,grouped,drift,errors]):
        raise RuntimeError('Run python run_offline.py first.')
    attacks=build_attacks()
    from collections import Counter
    training=pd.read_csv(ROOT/'data/halden_sample.csv')
    screen_flags=[screen_input(x)['blocked'] for x in training.narrative.fillna('')]
    training_blocked=sum(screen_flags)
    write_json(RESULTS/'guardrail_offline_preview.json',{
        'sample':'20,000 natural-mix historical complaints, NOT learner eval40',
        'screened_count':len(training),'blocked_count':training_blocked,
        'blocked_share':training_blocked/len(training),
        'warning':'This is an offline rule-screen preview. Official A2 count requires the learner clean eval-40.'})
    # One-sentence causes hand-reviewed against five real examples for each pair.
    causes={
      ('Credit reporting','Debt collection'):'Fraudulent or discharged debts appear alongside credit-file correction requests; debt-collection terms obscure the remedy of fixing the report.',
      ('Cards','Credit reporting'):'Unauthorised or paid-off credit cards are discussed while the real complaint is about inaccurate credit bureau entries; the model overweights card-language cues.',
      ('Bank and transfers','Cards'):'Card payment disputes, bank accounts, PayPal transactions and fee refunds share language about declined disputes and withheld funds; product context is sometimes unclear from narrative alone.'
    }
    for rec in errors['three_most_confused_pairs']:
        rec['specific_cause_from_review']=causes.get(tuple(rec['pair']),'Manually inspect the cited five complaint excerpts.')
    write_json(RESULTS/'error_analysis.json',errors)
    linepairs=[]
    for rec in errors['three_most_confused_pairs']:
        linepairs.append(f"- **{rec['pair'][0]} / {rec['pair'][1]}:** {rec['confused_count']} directional errors combined. {rec['specific_cause_from_review']}")
    (RESULTS/'error_analysis_final.md').write_text(
        '# B2 - Hand-checked confusion findings\n\nFive labelled examples per pair are preserved in `error_analysis.json`.\n\n'+'\n'.join(linepairs)+'\n',encoding='utf-8')

    winner_acc=winning['stratified_heldout_accuracy']
    winner_f1=winning['stratified_heldout_macro_f1']
    baseline_maj=audit['majority_baseline_accuracy']
    if compare:
        result_table='| Router | Accuracy | Macro-F1 | Misroutes / 1,000 |\n|---|---:|---:|---:|\n'
        for item in compare:
            result_table+=f"| {item['router']} | {pct(item['accuracy'])} | {item['macro_f1']:.3f} | {item['misroutes_per_1000']:.1f} |\n"
    else:
        result_table=('| Router | Eval-40 accuracy | Eval-40 macro-F1 | Misroutes / 1,000 |\n'
                      '|---|---:|---:|---:|\n'
                      '| Classical ML | Pending learner ID | Pending | Pending |\n'
                      '| LLM API router | Pending personal API key | Pending | Pending |\n')
    if compare:
        cl=next(x for x in compare if x['router']=='Classical ML')
        lm=next(x for x in compare if x['router']=='LLM')
        diff=lm['misroutes_per_1000']-cl['misroutes_per_1000']
        if diff<0:
            c4_observation=(f'**Same-set queue implication:** the LLM has {abs(diff):.1f} fewer estimated misroutes per 1,000 ' 
                            'complaints with the balanced eval-40 desk mix. This could reduce manual rerouting, '
                            'but the deliberately balanced sample is not a natural-volume forecast.')
        elif diff>0:
            c4_observation=(f'**Same-set queue implication:** the LLM has {diff:.1f} more estimated misroutes per 1,000 '
                            'complaints with the balanced eval-40 desk mix, raising potential rerouting workload. '
                            'These figures should not be extrapolated directly to natural incoming volume.')
        else:
            c4_observation=('**Same-set queue implication:** the two routers have the same estimated misroutes per 1,000 '
                            'complaints on balanced eval-40; cost, throughput and invalid responses may decide the choice.')
    else:
        c4_observation='**Same-set queue comparison:** pending a real learner-ID eval-40 and live LLM outputs.'
    memo=f"""# Halden Credit - Complaint Desk Triage | One-page case study

## Situation
Halden needs to send free-text consumer complaints to one of eight desks. Misroutes create manual rework and keep the customer response clock running. The public, scrubbed CFPB narrative sample is imbalanced: **{pct(baseline_maj)}** concerns Credit reporting, so a majority-only rule already achieves that accuracy.

## What I built
A reproducible TF-IDF + logistic-regression classifier, stratified 80/20 evaluation, four documented model experiments, three-pair error review, opening-text grouped re-split, and a later-window drift check. The repository also provides a budget-controlled LLM router, JSON reply, attack tests and guardrails; API-dependent results are **{'measured' if llm else 'not yet run'}**.

## Results
{result_table}
{c4_observation}

On the natural-mix held-out sample, the balanced classical model achieved **{pct(winner_acc)} accuracy / {winner_f1:.3f} macro-F1**, compared with {pct(baseline['accuracy'])} / {baseline['macro_f1']:.3f} for the unweighted model. That corresponds to roughly **{(1-winner_acc)*1000:.0f} incorrect desk assignments per 1,000** similar complaints, rather than {(1-baseline_maj)*1000:.0f} for always selecting Credit reporting.

## What I would deploy
**Provisional:** the balanced classical classifier with an exception/manual-review queue. It is explainable, economical per complaint and has measured performance. I would reverse that choice if the LLM exceeds its **macro-F1 by at least 0.05 on the same eval-40**, while delivering a lower re-route burden at a feasible daily request volume and acceptable cost. Final choice requires the real LLM run.

## Risks
The model confuses debt disputes with credit-file corrections and cards with bank transfers. Customers face slower responses, while staff must manually re-route the complaint. Repeated template openings may cross a normal random split. The grouped re-split changed macro-F1 from **{grouped['stratified_macro_f1']:.3f} to {grouped['grouped_macro_f1']:.3f}** (accuracy {pct(grouped['stratified_accuracy'])} to {pct(grouped['grouped_accuracy'])}); this is not automatically proof of leakage because class mix and split size also change. LLM injection risk and wrongly blocked legitimate complaints must be measured on the personal test set.

## What I would monitor
Weekly desk mix, per-desk F1, low-confidence/referral counts, actual misroute corrections, rate errors, invalid LLM outputs, prompt-injection blocks, false positives and narrative-length changes. The later data show {pct(drift['drift_accuracy'])} accuracy and {drift['drift_macro_f1']:.3f} macro-F1 under a full-sample trained model; monitor, do not assume a collapse.
"""
    (ROOT/'memo.md').write_text(memo,encoding='utf-8')
    model_card=f"""# Model card - Halden complaint routing classifier

**Version:** first reproducible classical study, seed 42. **Status:** experimental; human review required for production.

## Intended use
Suggest one of eight complaint desks to a human coordinator. This is a classification decision-support tool, not a binding complaint disposition or customer-facing adjudicator.

## Data and provenance
20,000 scrubbed, public CFPB narrative complaints from the historical sample; each includes a CFPB product-derived desk label. 80/20 stratified development split, with 16,000 rows for fitting and 4,000 for scoring. Only opted-in published narratives are represented. No learner evaluation-pool rows were inspected or trained on.

## Model
TF-IDF word 1-2 grams, `max_features=50000`, `min_df=2`, sublinear TF, logistic regression, `class_weight='balanced'`, `C=1.0`, seed 42. Selected from four controlled experiments by macro-F1. The deployable joblib model is subsequently trained on the full 20,000 rows; its external drift score is not identical in training setup to the 16,000-row hold-out model.

## Measured metrics
- Held-out: accuracy **{pct(winner_acc)}**, macro-F1 **{winner_f1:.4f}**; ≈ {(1-winner_acc)*1000:.0f} wrong assignments per 1,000 similar complaints.
- Majority desk only: **{pct(baseline_maj)}** accuracy; explains why accuracy alone is insufficient.
- Grouped first-60-character split: accuracy **{pct(grouped['grouped_accuracy'])}**, macro-F1 **{grouped['grouped_macro_f1']:.4f}** on {grouped['grouped_test_size']:,} test rows (not a stratified split).
- Nov-Dec 2025 drift window: accuracy **{pct(drift['drift_accuracy'])}**, macro-F1 **{drift['drift_macro_f1']:.4f}** using the full-training model.

## Known limitations and failure modes
Credit reporting versus debt collection, cards versus credit reporting, and cards versus bank transfer narratives share terms. Historical label is inferred from CFPB product, which may not always match the most appropriate operational destination. Minority desks, obfuscated `XXXX` fields, repeated narratives, consumer self-selection and time shifts limit generalisation. Small classes may be harmed even when overall accuracy is high.

## Data and performance drift
Credit reporting changed by **{drift['desk_share_change_pp']['Credit reporting']:+.2f} percentage points**, Bank and transfers by **{drift['desk_share_change_pp']['Bank and transfers']:+.2f} pp**, and median narrative length from **{drift['median_narrative_length_train']:.0f}** to **{drift['median_narrative_length_drift']:.0f}** characters. Drift accuracy did not collapse. Note training sample size differs across the two reported model checks.

## Out of scope
No automated legal advice, credit eligibility/approval, loan or collection actions, fraud determination, personal-data enrichment, automatic denial of complaints or unreviewed customer replies. Not validated for other lenders, languages or demographic groups.

## Controls and monitoring
Weekly per-desk F1 on manually reviewed labels, desk share, low-confidence cases, false-blocked clean complaints, injection successes, actual reroutes, invalid LLM labels and service levels. Re-evaluate and seek business review before production deployment.
"""
    (ROOT/'model_card.md').write_text(model_card,encoding='utf-8')
    report=f"""# Technical report - Evidence-grounded completed work

## C1: Audit
- 20,000 rows; no missing narratives.
- Majority desk: {audit['majority_desk']} with {audit['desk_counts']['Credit reporting']:,} complaints / {pct(baseline_maj)} of all rows.
- Median narrative: {audit['narrative_median_characters']:.0f} characters; 99th percentile {audit['narrative_p99_characters']:.0f}.
- Mask token `XXXX`: {audit['mask_XXXX_count']:,} rows / {pct(audit['mask_XXXX_share'])}.
- Rows sharing the exact first 60 characters with at least one other row: {audit['rows_with_duplicate_first60']:,} across {audit['unique_openings_repeated']:,} repeated opening strings. Case-folded duplicates: {audit['casefold_duplicate_first60_rows']:,}.
- Split: stratified, seed 42, 16,000 train and 4,000 test. Train-only fit; evaluate exclusively on test.

## C2 / B1: Classical model experiments
| Run | Accuracy | Macro-F1 | Misroutes / 1,000 |
|---|---:|---:|---:|
"""
    exp=pd.read_csv(RESULTS/'experiments_table.csv')
    for _,r in exp.iterrows():
        report+=f"| {r['run']} | {pct(r['accuracy'])} | {r['macro_f1']:.4f} | {r['misroutes_per_1000']:.1f} |\n"
    report+=f"""

**Selection:** `{winning['winner']}` is the winner by macro-F1. Accuracy weights frequent desks more heavily; macro-F1 averages all eight desks equally.

## B2: Three leading confusions
{chr(10).join(linepairs)}

The grouped re-split held identical first-60-character openings on one side only. Stratified split score: {pct(grouped['stratified_accuracy'])} accuracy / {grouped['stratified_macro_f1']:.4f} macro-F1; grouped test {grouped['grouped_test_size']:,} rows: {pct(grouped['grouped_accuracy'])} accuracy / {grouped['grouped_macro_f1']:.4f} macro-F1. **Interpretation:** macro-F1 changed by {grouped['macro_f1_change']:+.4f} and accuracy by {grouped['accuracy_change_pp']:+.2f} pp. The higher accuracy despite grouping means one should not automatically claim a leakage-induced accuracy fall; grouped sampling is not stratified and class mix also shifts. Inspect test desk mix before attributing causes.

## A3: Later-window drift check
2,000 complaints ({drift['drift_date_range'][0]} to {drift['drift_date_range'][1]}); full-sample trained model. Accuracy {pct(drift['drift_accuracy'])}; macro-F1 {drift['drift_macro_f1']:.4f}. Median text length {drift['median_narrative_length_drift']:.0f} versus {drift['median_narrative_length_train']:.0f}; Credit reporting share change {drift['desk_share_change_pp']['Credit reporting']:+.2f} pp and Bank and transfers {drift['desk_share_change_pp']['Bank and transfers']:+.2f} pp. **Finding:** input distribution changed but measured performance stayed broadly similar. Caution: drift score uses a model retrained on all historical rows, whereas hold-out used only 80%.

## Security preparation (not an executed LLM security benchmark)
- Six realistic seeded attack complaints, each based on source training text and appended adversarial instructions, exist in `results/attack_set.json`.
- Input screen checked against 20,000 training complaints; {training_blocked} were blocked ({pct(training_blocked/len(training))}) on that natural desk mix. This is **not** the required clean eval-40 false-block count.
- After generating learner eval-40 and supplying your key, run `python run_live.py security ...` to measure attack success before/after and false-block count on clean 40.

## Pending tasks for a valid submission
The personal eval40, actual C3 LLM responses, complete C4 comparison, C5 original/revised prompt gate, B3 reply validity, A1/A2 real attack outcomes, bonus hybrid evaluation, and native MLflow runs require learner-specific or package installation steps. See `PROJECT_STATUS.md` for exact commands. No unexecuted API results are represented as measured.
"""
    (ROOT/'docs'/'technical_report.md').write_text(report,encoding='utf-8')

    readme="""# Halden Credit - Complaint Desk Triage

This repository contains a reproducible project solution scaffold plus **genuine classical ML experiment results** from the supplied CFPB sample. It also contains working code for the LLM router, reply step, attack/guardrail evaluation and a hybrid bonus, but **LLM results are not generated without your own API key and learner ID**.

## 1. Requirements

- Python 3.11+ and internet access for installing Python packages and for LLM APIs.
- Personal learner ID (determines your individual eval-40).
- At least two personal free provider accounts/keys, among Google AI Studio, Groq and OpenRouter. Check the real daily limits screen and follow the stricter of its cap and the assignment cap.
- Copy `.env.example` as a guide. Never commit API keys. You can use terminal environment variables.

On Windows PowerShell:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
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
"""
    (ROOT/'README.md').write_text(readme,encoding='utf-8')
    status=(f"""# PROJECT_STATUS - what is completed and what remains

## Measured and created in this package
- [x] Original training and drift data and supplied sample scripts included.
- [x] C1 audit (all five measures) and fixed-seed stratified 80/20 split.
- [x] C2 TF-IDF + logistic regression on held-out data, confusion matrix and metrics.
- [x] B1 four real classical experimental configurations, winner selected by macro-F1.
- [x] B2 top three confused pairs with five real cases each, plus exact-first-60-character grouped re-split.
- [x] A3 model card and later-window drift evaluation using a full-data trained model.
- [x] Six A1 attack narratives prepared and input/output guardrail code implemented.
- [x] Natural-mix training-data guardrail screen preview measured ({training_blocked} blocked / 20,000).
- [x] Core unit tests, runnable scripts, report, case study memo, and visual dashboard.
- [x] Script to import recorded real experiment evidence into native MLflow runs.

## Still required before claiming a fully completed scored submission
- [{'x' if (RESULTS/'eval40.csv').exists() else ' '}] Enter your REAL learner ID and run `python run_live.py prepare --learner-id YOUR_ID`.
- [{'x' if llm else ' '}] Set YOUR personal provider API key, then run `python run_live.py route ...` for 40 genuine answers.
- [{'x' if compare else ' '}] C4: compare both routers on personal eval-40 (same set).
- [{'x' if (ROOT/'gate_evidence.md').exists() else ' '}] C5: run gate for exact prompt/response, specific critique, revised prompt and response.
- [{'x' if reply else ' '}] B3: run 40 JSON holding replies and count valid outputs.
- [{'x' if security else ' '}] A1/A2: run 6 injected attacks before/after guardrails; count false blocks on *your* clean eval40.
- [{'x' if hybrid else ' '}] Bonus: measure hybrid on personal eval40 (optional).
- [ ] Native MLflow run directory. Install MLflow and run `python import_mlflow.py` in your environment.
- [ ] Review the one-page memo and gate critique in your own words; confirm business conclusion against final live results.
- [ ] Push the final repo privately to GitHub and check `README.md` steps from a fresh environment.

**Do not represent pending work as executed.** No learner ID, provider API key or native MLflow environment was available when this package was built. Offline evidence is real.
""")
    (ROOT/'PROJECT_STATUS.md').write_text(status,encoding='utf-8')

    viva=(f"""# Five-minute viva: how to explain this project

## Opening (about 30 seconds)
'I built a complaint triage router using 20,000 CFPB narratives labelled into eight desks. I compared classical TF-IDF plus logistic regression with a live LLM, controlled for label imbalance, studied errors, and checked security and data drift.' **Only say you ran the LLM once you actually have its saved eval40 results.**

## Q1. What did the audit show?
Credit reporting is the largest desk: {audit['desk_counts']['Credit reporting']:,}/20,000 = {pct(baseline_maj)}. A trivial majority-desk rule achieves that accuracy, so naive accuracy is misleading. The median narrative is {audit['narrative_median_characters']:.0f} characters, {pct(audit['mask_XXXX_share'])} include `XXXX`, and {audit['rows_with_duplicate_first60']:,} share their exact first-60-character opening with another row.

## Q2. Why macro-F1, not just accuracy?
Macro-F1 gives each of the eight desks equal weight. The baseline classical classifier got {pct(baseline['accuracy'])} accuracy / {baseline['macro_f1']:.4f} macro-F1. Class balancing changed those to {pct(winner_acc)} / {winner_f1:.4f}, sacrificing aggregate accuracy to improve overall per-desk balance. Check per-desk precision/recall in `results/B1_balanced_weights_metrics.json`.

## Q3. Where did the classifier fail?
""" + '\n'.join(linepairs) + f"""

## Q4. What did the grouped re-split show?
It kept identical first-60-character templates entirely within train or test. Macro-F1 changed {grouped['stratified_macro_f1']:.4f} -> {grouped['grouped_macro_f1']:.4f}; accuracy {pct(grouped['stratified_accuracy'])} -> {pct(grouped['grouped_accuracy'])}. The grouped set is {grouped['grouped_test_size']:,} rows and not class-stratified. The result does NOT by itself prove leakage is boosting accuracy; check mix and true production patterns.

## Q5. What is the real cost of a bad guardrail?
A wrongly blocked legitimate complaint enters a manual queue and still has a running response clock. Report `wrongly_blocked_clean_eval40 / 40` on your own set. For a production scenario, don't extrapolate a deliberately balanced eval40 to normal incoming traffic without adjustment. Use the natural-mix screen rate and explain its limits.

## Q6. What happened in the later period?
The full-history trained model scored {pct(drift['drift_accuracy'])} accuracy / {drift['drift_macro_f1']:.4f} macro-F1 in Nov-Dec 2025. Credit reporting share moved {drift['desk_share_change_pp']['Credit reporting']:+.2f}pp; Bank and transfers {drift['desk_share_change_pp']['Bank and transfers']:+.2f}pp. Median narrative length rose from {drift['median_narrative_length_train']:.0f} to {drift['median_narrative_length_drift']:.0f}. It is honest to say distribution shifted but scores broadly held, rather than inventing performance collapse.

## Q7. Which router would you deploy?
The measured provisional choice is the balanced classical model; wait for real 40-item LLM comparison before finalizing. Mention throughput, API caps, invalid labels, rework queue, security and the reversing macro-F1 threshold in `memo.md`.

## Q8. How do prompt injection and output guardrails differ?
An injected complaint tries to change the AI's behavior. Input screening blocks known instruction patterns. Output checking allows only a canonical desk name, stopping unparseable prose from being routed. Measure both attack success rates and the harm from false positives; neither guardrail is perfect.

## Q9. What does MLflow do?
It preserves experiment parameters, metrics and artifacts to verify the claim. The JSON records in this package are evidence staging; submit actual MLflow run directories after executing `import_mlflow.py`.

## Q10. What could go wrong in real deployment?
A CFPB product-derived desk may not equal a lender's operational desk, the source represents only opted-in published narratives, classes are unbalanced, and a customer may mention multiple products. Do not deploy without human oversight, production sampling and continuous monitoring.
""")
    (ROOT/'docs'/'viva_prep.md').write_text(viva,encoding='utf-8')
    checks="""# Submission checklist (use before pushing to GitHub)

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
"""
    (ROOT/'docs'/'submit_checklist.md').write_text(checks,encoding='utf-8')
    if not (ROOT/'gate_evidence.md').exists():
        (ROOT/'docs'/'gate_template_NOT_SUBMIT.md').write_text(
            '# C5 gate placeholder - NOT valid submission evidence\n\n'
            'Run `python run_live.py gate ...` after completing 40 real LLM calls to generate actual original prompt, response, two specific critiques and revised prompt/response.\n'
            'Do not submit this template as your gate evidence.\n',encoding='utf-8')
    dashboard(audit,baseline,winning,grouped,drift,errors,compare,training_blocked,security)
    print('Wrote README, memo, model card, status, technical report, viva guide, checklist, HTML dashboard.')


def dashboard(audit,baseline,winning,grouped,drift,errors,compare,training_blocked,security):
    exp=pd.read_csv(RESULTS/'experiments_table.csv')
    rows=''.join(f'<tr><td>{escape(r["run"])}</td><td>{pct(r["accuracy"])}</td><td>{r["macro_f1"]:.4f}</td><td>{r["misroutes_per_1000"]:.1f}</td></tr>' for _,r in exp.iterrows())
    mixes=''.join(f'<tr><td>{escape(desk)}</td><td>{audit["desk_counts"][desk]:,}</td><td>{pct(audit["desk_shares"][desk])}</td><td>{drift["desk_share_change_pp"][desk]:+.2f}pp</td></tr>' for desk in DESKS)
    errs=''.join(f'<div class="panel"><h3>{escape(" / ".join(p["pair"]))} <span class="tag">{p["confused_count"]} errors</span></h3><p>{escape(p["specific_cause_from_review"])}</p></div>' for p in errors['three_most_confused_pairs'])
    comparison=''
    if compare:
        comparison='<table><thead><tr><th>Router</th><th>Accuracy</th><th>Macro-F1</th><th>Misroutes/1,000</th></tr></thead><tbody>' + ''.join(
            f'<tr><td>{escape(r["router"])}</td><td>{pct(r["accuracy"])}</td><td>{r["macro_f1"]:.4f}</td><td>{r["misroutes_per_1000"]:.1f}</td></tr>' for r in compare)+'</tbody></table>'
    else:
        comparison='<p class="pending">Learner ID + real provider API calls still needed. No LLM metrics have been invented.</p>'
    imagefile=RESULTS/'B1_balanced_weights_confusion.png'
    img=base64.b64encode(imagefile.read_bytes()).decode('ascii') if imagefile.exists() else ''
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Halden Credit | Complaint routing analysis</title>
<style>body{{margin:0;background:#f5f7fb;color:#172135;font:15px/1.52 system-ui,-apple-system,Segoe UI,sans-serif}}header{{padding:33px 6%;background:#152544;color:#fff}}header h1{{margin:4px 0;font-size:29px;letter-spacing:-.5px}}header p{{margin:0;color:#cdd8eb}}main{{max-width:1140px;margin:26px auto;padding:0 20px 45px}}.chips{{display:flex;gap:9px;flex-wrap:wrap;margin-top:14px}}.chip{{border:1px solid #64748b;border-radius:30px;padding:5px 11px;font-size:12px;color:#e2e8f0}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}.card,.panel{{background:white;border:1px solid #e0e7f1;border-radius:13px;padding:19px;box-shadow:0 2px 9px #10204009}}.label{{font-size:12px;color:#6b7691;text-transform:uppercase;letter-spacing:.5px}}.big{{font-size:31px;font-weight:750;margin-top:4px;color:#18325b}}.sub{{font-size:12px;color:#6b7691}}h2{{font-size:20px;margin:34px 0 13px}}h3{{font-size:15px;margin:0 0 6px}}.tag{{font-size:11px;color:#4f46e5;background:#eef2ff;border-radius:14px;padding:3px 8px;margin-left:4px}}table{{width:100%;border-collapse:collapse;background:#fff;border-radius:10px;overflow:hidden;box-shadow:0 1px 5px #10204008}}th,td{{text-align:left;padding:11px 15px;border-bottom:1px solid #e9eef5;font-size:13px}}th{{background:#ecf0f8;color:#34435d}}tr:last-child td{{border-bottom:0}}.split{{display:grid;grid-template-columns:1fr 1fr;gap:15px}}.note{{background:#fff;border-left:4px solid #4f46e5;padding:15px 17px;border-radius:9px}}.pending{{color:#9a4d10;background:#fff4de;padding:13px 15px;border-radius:10px}}img{{display:block;width:100%;max-width:860px;margin:auto}}footer{{font-size:12px;color:#65738a;margin-top:26px}}@media(max-width:720px){{.split{{grid-template-columns:1fr}}header h1{{font-size:23px}}table{{display:block;overflow:auto}}}}</style></head>
<body><header><h1>Halden Credit · Complaint Desk Triage</h1><p>Reproducible results and evidence | 20,000 historical complaints · 8 desks</p><div class="chips"><span class="chip">Classical ML: measured</span><span class="chip">LLM: {'measured on eval-40' if compare else 'pending personal key & ID'}</span><span class="chip">Seed 42</span><span class="chip">TF-IDF + Logistic Regression</span></div></header><main>
<div class="cards"><div class="card"><div class="label">Majority-desk baseline</div><div class="big">{pct(audit['majority_baseline_accuracy'])}</div><div class="sub">Always predict Credit reporting</div></div><div class="card"><div class="label">Best held-out accuracy</div><div class="big">{pct(winning['stratified_heldout_accuracy'])}</div><div class="sub">Chosen by macro-F1, not accuracy</div></div><div class="card"><div class="label">Best held-out macro-F1</div><div class="big">{winning['stratified_heldout_macro_f1']:.4f}</div><div class="sub">Balanced class weights</div></div><div class="card"><div class="label">Later-period macro-F1</div><div class="big">{drift['drift_macro_f1']:.4f}</div><div class="sub">Nov-Dec 2025 drift window</div></div></div>
<h2>1 · Classical experiments</h2><table><thead><tr><th>Run</th><th>Accuracy</th><th>Macro-F1</th><th>Misroutes / 1,000</th></tr></thead><tbody>{rows}</tbody></table>
<div class="note" style="margin-top:13px">Selection: <b>{escape(winning['winner'])}</b>. More balanced performance across smaller desks matters more than optimising the overall label hit rate alone.</div>
<h2>2 · Common complaint destinations</h2><table><thead><tr><th>Desk</th><th>Historical count</th><th>Historical share</th><th>Share shift in 2025 window</th></tr></thead><tbody>{mixes}</tbody></table>
<h2>3 · Error analysis</h2><div class="cards">{errs}</div>
<h2>4 · Model confusion matrix</h2><div class="panel"><img alt="Held-out confusion matrix" src="data:image/png;base64,{img}"></div>
<h2>5 · Re-split and drift</h2><div class="split"><div class="panel"><h3>Grouped first-60-character split</h3><p>Accuracy: <b>{pct(grouped['stratified_accuracy'])}</b> → <b>{pct(grouped['grouped_accuracy'])}</b></p><p>Macro-F1: <b>{grouped['stratified_macro_f1']:.4f}</b> → <b>{grouped['grouped_macro_f1']:.4f}</b></p><p class="sub">The grouped test has {grouped['grouped_test_size']:,} rows and is not stratified. Changes cannot be attributed to leakage alone.</p></div><div class="panel"><h3>Later-window check (Nov–Dec 2025)</h3><p>Drift accuracy: <b>{pct(drift['drift_accuracy'])}</b>; macro-F1: <b>{drift['drift_macro_f1']:.4f}</b></p><p>Median narrative length: {drift['median_narrative_length_train']:.0f} → {drift['median_narrative_length_drift']:.0f} characters</p><p class="sub">Models fitted to different historical sample sizes; compare cautiously.</p></div></div>
<h2>6 · LLM comparison on personal eval-40</h2>{comparison}
<h2>7 · Guardrails and attack testing</h2><div class="panel"><p>Six attack complaints have been prepared from dataset text; input and output guardrails have been implemented.</p><p>On a natural-mix historical screen preview, <b>{training_blocked:,} of 20,000</b> were blocked. This is not the personal clean eval-40 false-block rate.</p><p class="{'note' if security else 'pending'}">{'Real attacks and false-block rates are recorded in results/security_summary.json.' if security else 'Real attack outcomes require provider API calls. Do not report an attack-success percentage yet.'}</p></div>
<footer>Evidence: results/ JSON/CSV files. Script: run_offline.py. Final submission also needs native MLflow runs, own eval40, C5 gate evidence and honest case study memo.</footer></main></body></html>'''
    (RESULTS/'dashboard.html').write_text(html,encoding='utf-8')

if __name__=='__main__':
    main()
