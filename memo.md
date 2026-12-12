# Halden Credit - Complaint Desk Triage | One-page case study

## Situation
Halden needs to send free-text consumer complaints to one of eight desks. Misroutes create manual rework and keep the customer response clock running. The public, scrubbed CFPB narrative sample is imbalanced: **60.43%** concerns Credit reporting, so a majority-only rule already achieves that accuracy.

## What I built
A reproducible TF-IDF + logistic-regression classifier, stratified 80/20 evaluation, four documented model experiments, three-pair error review, opening-text grouped re-split, and a later-window drift check. The repository also provides a budget-controlled LLM router, JSON reply, attack tests and guardrails; API-dependent results are **measured**.

## Results
| Router | Accuracy | Macro-F1 | Misroutes / 1,000 |
|---|---:|---:|---:|
| Classical ML | 75.00% | 0.720 | 250.0 |
| LLM | 70.00% | 0.666 | 300.0 |

**Same-set queue implication:** the LLM has 50.0 more estimated misroutes per 1,000 complaints with the balanced eval-40 desk mix, raising potential rerouting workload. These figures should not be extrapolated directly to natural incoming volume.

On the natural-mix held-out sample, the balanced classical model achieved **83.88% accuracy / 0.752 macro-F1**, compared with 86.15% / 0.694 for the unweighted model. That corresponds to roughly **161 incorrect desk assignments per 1,000** similar complaints, rather than 396 for always selecting Credit reporting.

## What I would deploy
**Provisional:** the balanced classical classifier with an exception/manual-review queue. It is explainable, economical per complaint and has measured performance. I would reverse that choice if the LLM exceeds its **macro-F1 by at least 0.05 on the same eval-40**, while delivering a lower re-route burden at a feasible daily request volume and acceptable cost. Final choice requires the real LLM run.

## Risks
The model confuses debt disputes with credit-file corrections and cards with bank transfers. Customers face slower responses, while staff must manually re-route the complaint. Repeated template openings may cross a normal random split. The grouped re-split changed macro-F1 from **0.752 to 0.750** (accuracy 83.88% to 86.25%); this is not automatically proof of leakage because class mix and split size also change. LLM injection risk and wrongly blocked legitimate complaints must be measured on the personal test set.

## What I would monitor
Weekly desk mix, per-desk F1, low-confidence/referral counts, actual misroute corrections, rate errors, invalid LLM outputs, prompt-injection blocks, false positives and narrative-length changes. The later data show 85.10% accuracy and 0.757 macro-F1 under a full-sample trained model; monitor, do not assume a collapse.
