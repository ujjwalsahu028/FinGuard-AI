# FinGuard AI architecture

FinGuard is a local Python app. The payment and fraud workflows use separate synthetic fixtures and serve different purposes.

```mermaid
flowchart LR
    Pay["Synthetic payment CSV"] --> KPI["Shared payment KPI functions"]
    Pay --> SQL["Constrained SQLite snapshot"]
    KPI --> Build["Headless report build"]
    SQL --> Build
    AB["Seeded A/B simulation"] --> Build
    Build --> Reports["Reports and checksum manifest"]
    KPI --> Dash["Streamlit dashboard"]
    Reports --> Dash
    KPI --> Assist["Read-only analytics assistant"]
    Reports --> Assist
    Assist --> Dash
    Fraud["Separate synthetic fraud fixture"] --> Validate["Time, label, and entity controls"]
    Validate --> Model["Amount rule and logistic baseline"]
    Model --> Eval["Offline evaluation JSON"]
    Model --> SHAP["Exact linear SHAP"]
    SHAP --> Dash
```

| Component | Files | Responsibility |
| --- | --- | --- |
| Payment fixtures and KPIs | transactions.csv, transactions_cleaned.csv, payment_kpis.py | Provide the synthetic payment inputs. Calculate attempts, success and failure rates, transaction value, and estimated commission. |
| Synthetic data exercises | generate_dataset.py, data_cleaning.py, main.py | Generate fixtures, demonstrate cleaning, and run the legacy interactive example. |
| SQLite and reports | payment_database.py, advanced_sql.py, eda_analysis.py, statistical_analysis.py, ab_testing.py, build_reports.py | Validate and atomically refresh the SQL snapshot, then produce reports with a checksum manifest. |
| Presentation and questions | app.py, analytics_assistant.py, fraud_demo.py | Present synthetic KPIs, the A/B simulation, the grounded analytics assistant, and SHAP explanations. |
| Fraud validation and modeling | fraud_data.py, fraud_benchmark.py, fraud_model.py, fraud_evaluation.py | Audit time windows and label availability, compare offline baselines, and generate aggregate evaluation reports. |

## Boundaries and configuration

- FINGUARD_REPORT_ROOT selects a generated snapshot. The app and report integration tests resolve both report phases relative to that directory. The default is the project’s reports directory.
- Phase 1 contains Python analysis and simulated A/B artifacts. Phase 2 contains SQLite and SQL-generated reports. The build records the source fixture and output hashes.
- Payment amounts represent demo SGD. Payment outcome and reviewed fraud outcome have separate definitions and datasets.
- The fraud pipeline uses labels available by the relevant cutoff. Reviewed evaluations with entity history require observed event arrival times.
- The analytics assistant routes to allowlisted aggregate questions and reuses shared calculations. Optional Ollama runs on loopback and receives question text and allowed dimensions. FinGuard computes the displayed figures.

The [README](../README.md) gives the clean setup command. The [fraud evaluation audit](fraud-evaluation.md) documents the schema and study limitations.
