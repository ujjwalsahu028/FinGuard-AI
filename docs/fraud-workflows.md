# Fraud prototype workflows

The bundled synthetic payment fixture has no event timestamps or reviewed fraud labels. For a future fraud baseline, supply one row per transaction with these fields:

| Field | Definition |
| --- | --- |
| `transaction_id` | Unique, nonempty identifier for the transaction |
| `event_at` | Transaction event time with an explicit UTC offset |
| `fraud_label` | `1` for confirmed fraud, `0` for confirmed non-fraud under the label policy, or blank while unresolved |
| `label_available_at` | When the label became available, with an explicit UTC offset. Blank for unresolved rows. |

Run the validator against an approved CSV using an explicit label cutoff:

```powershell
& ./.venv/Scripts/python.exe -B fraud_data.py path/to/reviewed_transactions.csv --as-of 2026-06-30T00:00:00Z
```

The validator reports aggregate counts available at that cutoff. Payment success and failure describe processing outcomes. Labels require independent review or a documented adjudication policy. Before training, define the scoring time and approved features, then check label coverage, class counts, and entity overlap across chronological splits.

To audit the train, validation, and test windows, add both split boundaries:

```powershell
& ./.venv/Scripts/python.exe -B fraud_data.py path/to/reviewed_transactions.csv --train-end 2026-04-01T00:00:00Z --validation-end 2026-05-01T00:00:00Z --as-of 2026-06-30T00:00:00Z
```

Events exactly on a boundary enter the next window. Events at or after `--as-of` are outside the three windows. A reviewed label counts in its window if it was available by that window's cutoff, including the cutoff itself. Review the missing-label count and whether each window has both classes.

For an entity-overlap check, add `--entity-column account_id` to that command, replacing `account_id` with an approved pseudonymous field in the input. The audit reports shared entity counts for each pair of windows, both across all events and across events with labels available at their cutoffs. Blank IDs are counted separately. The audit keeps the chronological assignments and reports overlap without exposing identifiers or training a model.

### Fixed amount benchmark

The benchmark requires a positive `amount_sgd` field available at the time of scoring. Choose and document the threshold before evaluating the test window:

```powershell
& ./.venv/Scripts/python.exe -B fraud_benchmark.py path/to/reviewed_transactions.csv --threshold-sgd 500 --train-end 2026-04-01T00:00:00Z --validation-end 2026-05-01T00:00:00Z --as-of 2026-06-30T00:00:00Z --data-source reviewed
```

Use `--data-source synthetic` for synthetic fixtures. An amount at or above the threshold generates an alert. Alert rate covers every test event. Precision, recall, and the confusion matrix cover only the test events with labels available by the cutoff. Check label coverage for both the full test window and its alerts before interpreting those metrics.

### Logistic baseline

The logistic baseline compares two predeclared thresholds on the same held-out window. It trains on confirmed labels available by `--train-end` and standardizes log transaction amount with statistics from those training rows.

```powershell
& ./.venv/Scripts/python.exe -B fraud_model.py path/to/reviewed_transactions.csv --threshold-sgd 500 --score-threshold 0.5 --train-end 2026-04-01T00:00:00Z --validation-end 2026-05-01T00:00:00Z --as-of 2026-06-30T00:00:00Z --data-source reviewed
```

Use `--data-source synthetic` to exercise the workflow on synthetic examples. Thresholds are supplied by the caller. The command neither tunes them on the test window nor saves a deployable model.

To include a transaction-history feature, add `--entity-column account_id`, substituting an approved pseudonymous ID available at scoring time. The feature counts transactions for that ID in the preceding 24 hours, including the 24-hour boundary and excluding the current timestamp. It uses transaction history independently of review labels. Use an input with sufficient prior history and events available by their recorded times. If events arrive late, build the historical counts from a point-in-time event feed before relying on the result. All model features are scaled using reviewed training rows, and features constant in training are reported and dropped. Real-world model lift requires a reviewed holdout.

### SHAP explanations

Open **Fraud Explainability** in Streamlit and select a synthetic transaction. The demo fits the existing regularized logistic pipeline on a small hand-authored training set and explains a separate held-out transaction. It uses the same scoring features as the CLI: transaction amount and, when enabled, the prior 24-hour transaction count for the specified entity. To explain a row from your own evaluation file, add `--explain-transaction-id <id>` to the logistic command. The ID must belong to the held-out test window.

For the fitted linear log-odds model, exact interventional SHAP attributes each feature its coefficient times its difference from the reviewed training reference in standardized feature units. The log-odds at that reference are the intercept because training centering maps each feature mean to zero. The intercept plus the contributions equals the example log-odds. Applying the logistic sigmoid gives the displayed model score. The baseline score applies the same sigmoid to the intercept. It can differ from the mean of the training predictions. Features discarded because they were constant in training have no contribution.

The closed-form calculation matches the interventional linear method without requiring an additional Python package. Contributions are measured in log-odds. Their magnitudes are neither probability-point changes nor causal effects. The choice of training reference matters, and interventional values can differ from explanations that account for correlations between features. The synthetic scores illustrate model behavior and are uncalibrated for real-world fraud. [SHAP LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html)

### Offline evaluation report

See the [fraud evaluation audit and checklist](fraud-evaluation.md) for the approved input schema, reproducible command, and interpretation of the metrics. The [example report](../reports/fraud_evaluation_synthetic.json) uses invented labels to demonstrate the pipeline.
