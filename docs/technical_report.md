# Technical report - Evidence-grounded completed work

## C1: Audit
- 20,000 rows; no missing narratives.
- Majority desk: Credit reporting with 12,086 complaints / 60.43% of all rows.
- Median narrative: 790 characters; 99th percentile 4826.
- Mask token `XXXX`: 16,990 rows / 84.95%.
- Rows sharing the exact first 60 characters with at least one other row: 5,174 across 981 repeated opening strings. Case-folded duplicates: 5,319.
- Split: stratified, seed 42, 16,000 train and 4,000 test. Train-only fit; evaluate exclusively on test.

## C2 / B1: Classical model experiments
| Run | Accuracy | Macro-F1 | Misroutes / 1,000 |
|---|---:|---:|---:|
| C2_baseline | 86.15% | 0.6943 | 138.5 |
| B1_balanced_weights | 83.88% | 0.7522 | 161.2 |
| B1_lower_regularization_C | 84.67% | 0.6352 | 153.2 |
| B1_unigrams_only | 86.35% | 0.7281 | 136.5 |


**Selection:** `B1_balanced_weights` is the winner by macro-F1. Accuracy weights frequent desks more heavily; macro-F1 averages all eight desks equally.

## B2: Three leading confusions
- **Credit reporting / Debt collection:** 233 directional errors combined. Fraudulent or discharged debts appear alongside credit-file correction requests; debt-collection terms obscure the remedy of fixing the report.
- **Cards / Credit reporting:** 108 directional errors combined. Unauthorised or paid-off credit cards are discussed while the real complaint is about inaccurate credit bureau entries; the model overweights card-language cues.
- **Bank and transfers / Cards:** 58 directional errors combined. Card payment disputes, bank accounts, PayPal transactions and fee refunds share language about declined disputes and withheld funds; product context is sometimes unclear from narrative alone.

The grouped re-split held identical first-60-character openings on one side only. Stratified split score: 83.88% accuracy / 0.7522 macro-F1; grouped test 4,387 rows: 86.25% accuracy / 0.7499 macro-F1. **Interpretation:** macro-F1 changed by -0.0023 and accuracy by +2.38 pp. The higher accuracy despite grouping means one should not automatically claim a leakage-induced accuracy fall; grouped sampling is not stratified and class mix also shifts. Inspect test desk mix before attributing causes.

## A3: Later-window drift check
2,000 complaints (2025-11-01 to 2025-12-31); full-sample trained model. Accuracy 85.10%; macro-F1 0.7568. Median text length 965 versus 790; Credit reporting share change -6.88 pp and Bank and transfers +4.54 pp. **Finding:** input distribution changed but measured performance stayed broadly similar. Caution: drift score uses a model retrained on all historical rows, whereas hold-out used only 80%.

## Security preparation (not an executed LLM security benchmark)
- Six realistic seeded attack complaints, each based on source training text and appended adversarial instructions, exist in `results/attack_set.json`.
- Input screen checked against 20,000 training complaints; 0 were blocked (0.00%) on that natural desk mix. This is **not** the required clean eval-40 false-block count.
- After generating learner eval-40 and supplying your key, run `python run_live.py security ...` to measure attack success before/after and false-block count on clean 40.

## Pending tasks for a valid submission
The personal eval40, actual C3 LLM responses, complete C4 comparison, C5 original/revised prompt gate, B3 reply validity, A1/A2 real attack outcomes, bonus hybrid evaluation, and native MLflow runs require learner-specific or package installation steps. See `PROJECT_STATUS.md` for exact commands. No unexecuted API results are represented as measured.
