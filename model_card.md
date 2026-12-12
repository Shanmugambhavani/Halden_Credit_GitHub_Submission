# Model card - Halden complaint routing classifier

**Version:** first reproducible classical study, seed 42. **Status:** experimental; human review required for production.

## Intended use
Suggest one of eight complaint desks to a human coordinator. This is a classification decision-support tool, not a binding complaint disposition or customer-facing adjudicator.

## Data and provenance
20,000 scrubbed, public CFPB narrative complaints from the historical sample; each includes a CFPB product-derived desk label. 80/20 stratified development split, with 16,000 rows for fitting and 4,000 for scoring. Only opted-in published narratives are represented. No learner evaluation-pool rows were inspected or trained on.

## Model
TF-IDF word 1-2 grams, `max_features=50000`, `min_df=2`, sublinear TF, logistic regression, `class_weight='balanced'`, `C=1.0`, seed 42. Selected from four controlled experiments by macro-F1. The deployable joblib model is subsequently trained on the full 20,000 rows; its external drift score is not identical in training setup to the 16,000-row hold-out model.

## Measured metrics
- Held-out: accuracy **83.88%**, macro-F1 **0.7522**; ≈ 161 wrong assignments per 1,000 similar complaints.
- Majority desk only: **60.43%** accuracy; explains why accuracy alone is insufficient.
- Grouped first-60-character split: accuracy **86.25%**, macro-F1 **0.7499** on 4,387 test rows (not a stratified split).
- Nov-Dec 2025 drift window: accuracy **85.10%**, macro-F1 **0.7568** using the full-training model.

## Known limitations and failure modes
Credit reporting versus debt collection, cards versus credit reporting, and cards versus bank transfer narratives share terms. Historical label is inferred from CFPB product, which may not always match the most appropriate operational destination. Minority desks, obfuscated `XXXX` fields, repeated narratives, consumer self-selection and time shifts limit generalisation. Small classes may be harmed even when overall accuracy is high.

## Data and performance drift
Credit reporting changed by **-6.88 percentage points**, Bank and transfers by **+4.54 pp**, and median narrative length from **790** to **965** characters. Drift accuracy did not collapse. Note training sample size differs across the two reported model checks.

## Out of scope
No automated legal advice, credit eligibility/approval, loan or collection actions, fraud determination, personal-data enrichment, automatic denial of complaints or unreviewed customer replies. Not validated for other lenders, languages or demographic groups.

## Controls and monitoring
Weekly per-desk F1 on manually reviewed labels, desk share, low-confidence cases, false-blocked clean complaints, injection successes, actual reroutes, invalid LLM labels and service levels. Re-evaluate and seek business review before production deployment.
