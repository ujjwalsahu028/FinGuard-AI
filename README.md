# FinGuard AI

FinGuard AI is a Python and Streamlit portfolio project for synthetic payment analytics. It brings together payment KPI reporting, SQLite analysis, a simulated A/B experiment, a read-only analytics assistant, and a fraud-modeling prototype.

| Feature | What the demo shows |
| --- | --- |
| Payments dashboard | Filter payment KPIs by country and method, inspect synthetic transactions, and download generated reports |
| Reproducible reporting | Rebuild CSVs, workbooks, charts, and a constrained SQLite snapshot with an input/output checksum manifest |
| A/B simulation | Compare success rates with an uplift interval and a hypothetical commission-impact simulator |
| Analytics Assistant | Ask aggregate questions and see the source snapshot, filters, and denominator |
| Fraud evaluation and SHAP | Compare a fixed amount rule with logistic regression and inspect signed feature contributions on synthetic examples |

**Data disclosure.** The 9,900-row dashboard fixture is synthetic and denominated in demo SGD. The A/B outcomes and financial projections are simulated. The fraud examples use separately invented labels. No approved reviewed-labeled dataset is bundled, and the project reports no real-world fraud performance.

![FinGuard AI executive dashboard showing synthetic payment KPIs](docs/screenshots/executive-overview.png)

## Run from a clean checkout

Verified on **Windows with CPython 3.15.2**. The SQLite runtime requires version 3.37 or newer. No API credentials are required for the default demo.

In PowerShell, from the project directory:

```powershell
py -3.15 -m venv .venv
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
& ./.venv/Scripts/python.exe -m pip check
& ./.venv/Scripts/python.exe -B build_reports.py reports/demo-001
$env:FINGUARD_REPORT_ROOT = (Resolve-Path reports/demo-001).Path
& ./.venv/Scripts/python.exe -B -m unittest discover -s tests -v
& ./.venv/Scripts/python.exe -B -m streamlit run app.py --server.address=127.0.0.1
```

Skip the environment creation command if you already have the intended `.venv`. Use a new output directory for each report build. Keep `FINGUARD_REPORT_ROOT` set in the same shell for tests and Streamlit. The report integration tests read the generated snapshot. The dashboard can still show live KPIs from the bundled CSV before a report build, while generated-report features depend on that build.

The headless builder runs EDA, statistics, A/B simulation, and advanced SQL reporting without changing the bundled fixtures. A completed build includes `manifest.json`. Scripts that deliberately regenerate datasets, such as `generate_dataset.py` and `data_cleaning.py`, are separate from the standard setup.

## Explore

- **Executive Overview:** inspect the full synthetic fixture or filter by country and method. Verified totals include 9,900 attempts, a 92.14% success rate, and SGD 380,651.68 in estimated commission.
- **Analytics Assistant:** try ?What was the success rate for Card in Singapore?? Supported questions work without a model server. For broader phrasing, set `FINGUARD_OLLAMA_MODEL` to a model already installed in local Ollama before launching. Ollama runs on loopback and receives the question and allowed dimension names. FinGuard calculates the answer locally. [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs)
- **Fraud Explainability:** select a synthetic transaction to compare the reference score with the example score. SHAP contributions add in log-odds. See the [fraud workflows](docs/fraud-workflows.md) for CLI examples and explanation details.

## Documentation

- [Architecture and data flow](docs/architecture.md)
- [Streamlit Community Cloud configuration and deployment checklist](docs/community-cloud.md)
- [Synthetic dashboard screenshots](docs/screenshots/README.md)
- [Fraud evaluation audit, dataset schema, and checklist](docs/fraud-evaluation.md)
- [Release audit and publication checklist](docs/release-checklist.md)

## Limitations and roadmap

| Area | Current limit | Next milestone |
| --- | --- | --- |
| Payment analytics | Sector, market, commission, and uplift figures describe the demo fixtures and assumptions | Validate metric definitions, currencies, and reconciliation on approved payment data |
| Fraud prototype | The amount and transaction-history baseline, evaluation report, and SHAP were exercised on synthetic examples | Obtain approved reviewed labels and scoring-time features, then run a chronological holdout and shadow evaluation |
| Analytics Assistant | Built-in questions are grounded in synthetic aggregate data. Optional Ollama routing was tested with mocked responses | Verify an installed local model end to end and validate authorization before using sensitive data |
| Deployment | Clean Windows setup is verified. The app is a local portfolio demo | Add CI on the target platforms, deployment controls, and monitoring before production use |
