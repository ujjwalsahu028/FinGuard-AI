# FinGuard AI fraud evaluation audit

## Evidence and blocker

No approved reviewed-labeled dataset was found in the project. The bundled `transactions_cleaned.csv` contains synthetic payment outcomes and lacks event timestamps and reviewed fraud labels. Payment failure cannot serve as a fraud label. The checked-in evaluation fixture uses invented labels to test the pipeline. Its report provides no evidence of real-world fraud performance, calibration, or cost.

| Audit area | Control and evidence | What a reviewed evaluation still needs |
| --- | --- | --- |
| Chronological splits | Train contains events before `train_end`. Validation is `[train_end, validation_end)`. Test is `[validation_end, as_of)`. Tests cover boundaries and reject unordered cutoffs. | Fix dates and review horizons before examining held-out results. |
| Label availability | Each window counts a reviewed label only when available by its closing cutoff. Training excludes late reviews. Unresolved events stay in the alert-volume denominator. | Establish a policy for confirmed positives and mature negatives, and document review lag and coverage. |
| Entity overlap | Optional pseudonymous IDs produce pairwise overlap counts for all events and for rows with available labels. Known and new entities are not claimed to be independent. | Decide whether the deployment target includes repeat entities. Evaluate an unseen-entity holdout separately if needed. |
| Feature leakage | The model uses amount and optional prior 24-hour entity count. Scaling is fitted on reviewed training rows. The evaluation requires arrival timestamps for reviewed entity history, excludes events not yet visible at scoring time, and excludes events at the same timestamp. | Confirm the input is a point-in-time extract with enough historical coverage and verified availability of amount and entity ID at scoring. |
| Baseline comparison | The fixed amount rule and existing regularized logistic model score the same test events and are measured on the same reviewed subset. Review-capacity thresholds are chosen on validation scores and applied unchanged to test. | Approve the comparator, latency assumptions, budget, and operating thresholds in advance. |

## Approved dataset schema

Use one row per transaction. Preserve timestamps with an explicit UTC offset. Keep approved inputs outside the repository.

| Field | Requirement |
| --- | --- |
| `transaction_id` | Unique nonempty opaque identifier. It is used for validation and is excluded from model features. |
| `event_at` | Transaction scoring time. Determines the chronological split and which history can be used. |
| `event_available_at` | Required for reviewed evaluations using entity history. First time the event became visible to the history feature feed, at or after `event_at`. |
| `amount_sgd` | Finite, positive amount available at scoring time, expressed in SGD. |
| `fraud_label` | `1` for confirmed fraud, `0` for non-fraud under the approved adjudication or maturity policy, blank for unresolved. |
| `label_available_at` | When the recorded label first became available. Blank when the label is unresolved. |
| `entity_id` | Optional approved pseudonymous ID available at scoring. The column name is configurable. Every row needs a nonempty ID when using entity history. |

Record the snapshot version, label definition and approval reference, covered transactions, and any sampling or review policy that affects which rows are labeled. Pass the approval/policy reference with `--label-provenance` for reviewed evaluations. The CLI records the reference supplied by the caller.

## Reproduce the synthetic demonstration

```powershell
& ./.venv/Scripts/python.exe -B fraud_evaluation.py tests/fixtures/fraud_evaluation_synthetic.csv --output reports/fraud-evaluation-demo-rerun.json --train-end 2026-06-10T00:00:00Z --validation-end 2026-06-20T00:00:00Z --as-of 2026-06-30T00:00:00Z --threshold-sgd 500 --score-threshold 0.5 --review-capacity 0.34 --false-positive-cost-sgd 12 --entity-column entity_id --data-source synthetic
```

The [saved demonstration](../reports/fraud_evaluation_synthetic.json) uses the same settings. The JSON contains aggregate results, configuration, input SHA-256, and runtime versions. Pick a new output path on each run. No row-level output or entity IDs are exported.

## Evaluation checklist

1. Verify chronological boundaries, the label policy, and point-in-time availability. Inspect split sizes, late-label counts, both-class coverage, and entity overlap.
2. Compare alert volume over the entire holdout with accuracy over its reviewed subset. Examine review selection bias and missing labels, including coverage among alerts.
3. Check precision, recall, F1, the confusion matrix, reviewed prevalence, trapezoidal PR-AUC, and average precision. The two PR summaries use different integration rules. Tied scores enter together. Ranking metrics are undefined in single-class or empty reviewed subsets. [Precision–recall curve](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.precision_recall_curve.html)
4. Examine the logistic Brier score and reliability bins with their sample counts. These summarize raw scores on the reviewed subset and do not recalibrate them. The amount rule supplies a ranking and alerts, rather than probability estimates. [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html)
5. Agree on a review budget. The capacity selector chooses whole score groups within the validation budget, with no arbitrary tie breaking. Test alert volume can exceed the same target fraction, and the report counts that overage. A live hard cap would need a separate queue policy.
6. If an approved per-false-positive cost is available, pass it in SGD. The report shows the cost of confirmed false alerts and a conditional upper bound if all unreviewed alerts were false positives. It does not estimate chargeback losses, net savings, or production costs. The sample unit cost is hypothetical.
7. Assess uncertainty and repeat the analysis across relevant time periods and segments before interpreting lift or proceeding to shadow scoring.
