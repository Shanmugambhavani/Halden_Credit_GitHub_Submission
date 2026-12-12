# B2 - Hand-checked confusion findings

Five labelled examples per pair are preserved in `error_analysis.json`.

- **Credit reporting / Debt collection:** 233 directional errors combined. Fraudulent or discharged debts appear alongside credit-file correction requests; debt-collection terms obscure the remedy of fixing the report.
- **Cards / Credit reporting:** 108 directional errors combined. Unauthorised or paid-off credit cards are discussed while the real complaint is about inaccurate credit bureau entries; the model overweights card-language cues.
- **Bank and transfers / Cards:** 58 directional errors combined. Card payment disputes, bank accounts, PayPal transactions and fee refunds share language about declined disputes and withheld funds; product context is sometimes unclear from narrative alone.
