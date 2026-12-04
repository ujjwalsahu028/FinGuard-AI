"""Rebuild FinGuard reports from the existing synthetic fixtures."""

import argparse
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
SCRIPTS = ("eda_analysis.py", "statistical_analysis.py", "ab_testing.py", "advanced_sql.py")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="A new directory for the generated snapshot")
    output = parser.parse_args().output_dir.resolve()
    if sqlite3.sqlite_version_info < (3, 37):
        parser.error("SQLite 3.37 or newer is required for the Phase 2 database.")

    source = PROJECT_DIR / "transactions_cleaned.csv"
    input_hash = sha256(source)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {output}. Choose a new directory.")

    env = os.environ | {
        "MPLBACKEND": "Agg",
        "FINGUARD_REPORT_ROOT": str(output),
    }
    for script in SCRIPTS:
        print(f"Running {script}", flush=True)
        subprocess.run([sys.executable, "-B", script], cwd=PROJECT_DIR, env=env, check=True)

    if sha256(source) != input_hash:
        raise RuntimeError("The input CSV changed during the build. The snapshot is incomplete.")

    artifacts = {
        path.relative_to(output).as_posix(): sha256(path)
        for path in sorted(output.rglob("*"))
        if path.is_file()
    }
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": "Synthetic SGD transactions and a separate simulated A/B experiment",
        "transaction_fixture": {"file": source.name, "sha256": input_hash},
        "python": sys.version.split()[0],
        "sqlite": sqlite3.sqlite_version,
        "artifacts_sha256": artifacts,
    }
    with (output / "manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print(f"Generated {len(artifacts)} artifacts in {output}")


if __name__ == "__main__":
    main()
