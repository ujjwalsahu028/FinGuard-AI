"""Load only the explicitly reviewed synthetic files for the public demo."""

from hashlib import sha256
import json
from pathlib import Path


ASSET_ROOT = Path("cloud/assets")
PHASE_ONE = ASSET_ROOT / "phase1"
PHASE_TWO = ASSET_ROOT / "phase2"
DEMO_FILES = frozenset({
    "transactions_cleaned.csv",
    *((PHASE_ONE / name).as_posix() for name in (
        "ab_statistical_report.csv",
        "FinGuard_Management_Report.xlsx",
        "FinGuard_AB_Testing_Report.xlsx",
        "hypothesis_testing_report.csv",
        "chi_square_report.csv",
        "business_recommendations.txt",
    )),
    (PHASE_TWO / "FinGuard_Executive_Report.xlsx").as_posix(),
    (PHASE_TWO / "revenue_contribution_report.csv").as_posix(),
})


def read_demo_assets(root: Path) -> dict[str, bytes]:
    """Fail closed if paths or bytes differ from the review manifest."""
    root = root.resolve()
    manifest_path = root / ASSET_ROOT / "manifest.json"
    if manifest_path.resolve() != manifest_path or manifest_path.stat().st_size > 4096:
        raise ValueError("Unexpected public demo manifest path or size.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("data_source") != "synthetic":
        raise ValueError("Invalid public demo manifest.")
    files = manifest.get("files")
    if not isinstance(files, dict) or set(files) != DEMO_FILES:
        raise ValueError("Unexpected public demo file list.")

    assets = {}
    for relative in sorted(DEMO_FILES):
        path = root / relative
        if path.resolve() != path or path.stat().st_size > 500_000:
            raise ValueError("Unexpected public demo asset path or size.")
        data = path.read_bytes()
        if sha256(data).hexdigest() != files[relative]:
            raise ValueError("Public demo asset hash mismatch.")
        assets[relative] = data
    return assets
