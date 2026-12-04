# Phase 2 SQLite outputs

The SQL scripts read the existing synthetic CSV fixtures. They write constrained SQLite databases and refreshed SQL reports here. The dashboard's Report Center uses the executive workbook and revenue contribution CSV from this directory when available, with a fallback to the corresponding Phase 1 files. The other downloads still use Phase 1.

Use the [clean build instructions](../../README.md#run-from-a-clean-checkout) to generate an isolated snapshot. The builder runs `advanced_sql.py` to create the 9,900-row cleaned fixture database and SQL reports. The separate interactive `main.py` demo prompts for hypothetical inputs and produces a 10-row database when run manually.

The loader requires SQLite 3.37 or newer for strict tables. Its write connection enables foreign-key enforcement. Each refresh replaces rows within one transaction and rolls back on failure. The schema rejects duplicate or missing IDs, unmapped countries and payment methods, invalid amounts, and statuses outside Success, Failed, and Pending. Existing unversioned databases are left at their original paths.
