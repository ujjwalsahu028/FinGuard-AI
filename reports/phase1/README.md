# FinGuard AI Phase 1 reports

These reports use synthetic SGD transactions or a separate simulated A/B experiment. Country identifies the synthetic market. The currency in the country lookup is descriptive. Transaction amounts already use SGD.

| KPI | Definition |
| --- | --- |
| Success rate | Successful attempts divided by all attempts in scope |
| Failure rate | Failed attempts divided by all attempts in scope |
| Total transaction value | Sum of amounts across all attempts, including failures |
| Estimated commission revenue | Sum of successful amounts multiplied by their method rate. Wallet 1.5%, Card 2.5%, Bank 1.0%. |

Rates are undefined when there are zero attempts. Currency values are rounded for presentation after aggregation. The A/B simulator uses a configurable rate to project hypothetical financial impact.

Use the [clean build instructions](../../README.md#run-from-a-clean-checkout) to generate a new report snapshot. This phase contains the EDA and management reports, statistical tests, and simulated A/B results. The [SQLite reports](../phase2/README.md) are generated in the next phase.
