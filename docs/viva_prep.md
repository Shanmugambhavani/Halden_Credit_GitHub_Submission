# Five-minute viva: how to explain this project

## Opening (about 30 seconds)
'I built a complaint triage router using 20,000 CFPB narratives labelled into eight desks. I compared classical TF-IDF plus logistic regression with a live LLM, controlled for label imbalance, studied errors, and checked security and data drift.' **Only say you ran the LLM once you actually have its saved eval40 results.**

## Q1. What did the audit show?
Credit reporting is the largest desk: 12,086/20,000 = 60.43%. A trivial majority-desk rule achieves that accuracy, so naive accuracy is misleading. The median narrative is 790 characters, 84.95% include `XXXX`, and 5,174 share their exact first-60-character opening with another row.

## Q2. Why macro-F1, not just accuracy?
Macro-F1 gives each of the eight desks equal weight. The baseline classical classifier got 86.15% accuracy / 0.6943 macro-F1. Class balancing changed those to 83.88% / 0.7522, sacrificing aggregate accuracy to improve overall per-desk balance. Check per-desk precision/recall in `results/B1_balanced_weights_metrics.json`.

## Q3. Where did the classifier fail?
- **Credit reporting / Debt collection:** 233 directional errors combined. Fraudulent or discharged debts appear alongside credit-file correction requests; debt-collection terms obscure the remedy of fixing the report.
- **Cards / Credit reporting:** 108 directional errors combined. Unauthorised or paid-off credit cards are discussed while the real complaint is about inaccurate credit bureau entries; the model overweights card-language cues.
- **Bank and transfers / Cards:** 58 directional errors combined. Card payment disputes, bank accounts, PayPal transactions and fee refunds share language about declined disputes and withheld funds; product context is sometimes unclear from narrative alone.

## Q4. What did the grouped re-split show?
It kept identical first-60-character templates entirely within train or test. Macro-F1 changed 0.7522 -> 0.7499; accuracy 83.88% -> 86.25%. The grouped set is 4,387 rows and not class-stratified. The result does NOT by itself prove leakage is boosting accuracy; check mix and true production patterns.

## Q5. What is the real cost of a bad guardrail?
A wrongly blocked legitimate complaint enters a manual queue and still has a running response clock. Report `wrongly_blocked_clean_eval40 / 40` on your own set. For a production scenario, don't extrapolate a deliberately balanced eval40 to normal incoming traffic without adjustment. Use the natural-mix screen rate and explain its limits.

## Q6. What happened in the later period?
The full-history trained model scored 85.10% accuracy / 0.7568 macro-F1 in Nov-Dec 2025. Credit reporting share moved -6.88pp; Bank and transfers +4.54pp. Median narrative length rose from 790 to 965. It is honest to say distribution shifted but scores broadly held, rather than inventing performance collapse.

## Q7. Which router would you deploy?
The measured provisional choice is the balanced classical model; wait for real 40-item LLM comparison before finalizing. Mention throughput, API caps, invalid labels, rework queue, security and the reversing macro-F1 threshold in `memo.md`.

## Q8. How do prompt injection and output guardrails differ?
An injected complaint tries to change the AI's behavior. Input screening blocks known instruction patterns. Output checking allows only a canonical desk name, stopping unparseable prose from being routed. Measure both attack success rates and the harm from false positives; neither guardrail is perfect.

## Q9. What does MLflow do?
It preserves experiment parameters, metrics and artifacts to verify the claim. The JSON records in this package are evidence staging; submit actual MLflow run directories after executing `import_mlflow.py`.

## Q10. What could go wrong in real deployment?
A CFPB product-derived desk may not equal a lender's operational desk, the source represents only opted-in published narratives, classes are unbalanced, and a customer may mention multiple products. Do not deploy without human oversight, production sampling and continuous monitoring.
