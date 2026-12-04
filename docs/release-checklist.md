# Publication checklist

This checklist describes a local release candidate awaiting owner approval.

## Local review

- [x] Scan project text for common secret patterns, email-shaped text, and local paths. No likely credential literals or credential or environment files were found in the scanned workspace outside the virtual environment. This was a pattern-based filesystem scan.
- [x] Inspect SQLite schemas and run integrity checks. The six local database files contained demo transaction or lookup tables and passed integrity checks. Database files are excluded from the release.
- [x] Review the three retained CSV fixtures. They contain synthetic transaction attributes or invented fraud labels and pseudonymous synthetic IDs. The example evaluation contains aggregate synthetic results.
- [x] Exclude the virtual environment, IDE metadata, Python caches, generated spreadsheets and databases, intermediate CSVs, backup archives, and report runs. The pre-existing report tree held about 12.7 MB and the backup archive about 1.4 MB. These remain in the local workspace.
- [x] Document a clean build and the limitations of synthetic data, fraud evaluation, and the assistant.
- [x] Verify the local candidate in a fresh Windows Python 3.15.2 environment. Dependency checks passed, the isolated build generated 39 artifacts, all 40 tests passed, and Streamlit rendered the expected KPIs and nine report downloads.
- [x] Capture and review screenshots of the synthetic executive overview and fraud explainability demo.

## Owner and final staging review

- [ ] Confirm the intended public author attribution. The dashboard source has an author credit. IDE files and absolute local paths should remain private.
- [ ] Confirm the license and any third-party asset rights. License selection is pending.
- [ ] In the intended Git repository, preview the staged file list and full staged diff. Confirm the ignore rules and explicit fixture and report exceptions. Files already tracked require a separate review.
- [ ] Run a secret scan against the actual staged tree and Git history. The local workspace had no .git directory to audit for historical content.
- [ ] Review synthetic screenshots and linked assets, and repeat the clean build and test suite on the exact publication candidate.
- [ ] Approve the destination, visibility, license, and exact contents before any commit, push, or public release.
