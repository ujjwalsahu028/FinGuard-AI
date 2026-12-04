# Streamlit Community Cloud deployment checklist

The candidate is prepared locally and awaiting approval. The Cloud entrypoint serves synthetic SGD transactions, a simulated A/B test, and an explainability prototype. No real-world fraud claims are made.

## Configuration to approve

| Setting | Value |
| --- | --- |
| Repository and branch | Owner-approved GitHub repository, branch, and exact commit |
| Main file path | `cloud/streamlit_app.py` |
| Python | 3.12 |
| Dependency manifest | `cloud/requirements.txt` beside the entrypoint |
| Streamlit configuration | Root `.streamlit/config.toml` |
| Secrets | Leave empty |
| Public assets | `transactions_cleaned.csv` and the exact files in `cloud/assets/manifest.json` |

Community Cloud runs the app from the repository root on Linux. Use the subdirectory entrypoint above and preserve the case of the file paths. The root dependency manifest remains available for local report generation and testing. [File organization](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization) · [Deploy settings](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

## Startup, data, and permissions audit

| Area | Release behavior |
| --- | --- |
| Dependencies | The viewer pins Streamlit, Plotly, pandas, NumPy, SciPy, and statsmodels. Workbook files are served as bytes. Batch-only Matplotlib, Seaborn, and openpyxl are in the root requirements and are outside the viewer environment. No system package is declared. |
| Data paths | The entrypoint resolves paths from its file location and loads only the hardcoded synthetic allowlist. It checks its manifest and content hashes before rendering. Missing, altered, unexpected, or redirected asset paths cause a generic startup error. |
| Local settings | Public mode ignores the local report root and bypasses Ollama, including when local-model environment variables are present. The assistant uses the built-in aggregate question parser. |
| Secrets and permissions | The viewer requires no API keys, database credentials, filesystem write access for reports, or Ollama service. Report links serve allowlisted synthetic files; filtered transaction exports are computed from the bundled synthetic CSV. Review the entire staged repository because Community Cloud copies the repository, including files the app does not use. |
| Reports | Rebuild reports offline with `build_reports.py`. Review the generated reports and workbook metadata, then refresh only the allowlisted assets and their hashes before approving a new release. Startup reads the packaged snapshot. It does not generate reports, consult a local database, or fall back to a private report folder. |
| Resource budget | The startup bundle contains nine files totaling about 390 KB and the transaction fixture has 9,900 rows. CSV parsing and synthetic SHAP examples use bounded caches. There is no LLM, batch report subprocess, or persistent database at runtime. Managed memory, multi-session behavior, and wake-from-sleep still need a Cloud smoke test. |
| Platform settings | Local configuration hides client error details and disables static file serving. Community Cloud overrides some settings, including XSRF and telemetry. The app's data restriction is enforced in the entrypoint rather than relying on those settings. |

The hash manifest detects mismatches against the reviewed bundle. Approve the commit containing the manifest and files together. The platform may change resources and put idle apps to sleep. [Community Cloud limitations](https://docs.streamlit.io/deploy/streamlit-community-cloud/status) · [Cloud resources and hibernation](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app#app-resources-and-limits)

## Local smoke test

Use Python 3.12 in a separate environment. From the repository root:

```powershell
py -3.12 -m venv .venv-cloud
& ./.venv-cloud/Scripts/python.exe -m pip install -r cloud/requirements.txt
& ./.venv-cloud/Scripts/python.exe -m pip check
& ./.venv-cloud/Scripts/python.exe -B -m streamlit run cloud/streamlit_app.py --server.address=127.0.0.1
```

Expect the public-demo banner, 9,900 transactions, a 92.14% synthetic payment success rate, the A/B simulation, the fraud SHAP section, and nine download controls. Try a supported question and a request for raw records in the Analytics Assistant.

## Verification evidence

- A clean Windows CPython 3.12.10 environment installed only the viewer requirements and passed `pip check`. A fresh staged copy started without a local reports directory or an Ollama service. The smoke test checked the KPI, A/B and SHAP sections, all nine download controls, and the contents of two bundled workbook downloads.
- A local single-session cold start and first render took about 18 seconds on the verification machine. The process-tree working set after rendering was about 226 MiB. These observations describe the local run.
- A binary-only dependency dry run resolved 41 packages for Linux x86-64 CPython 3.12 with manylinux tags compatible with glibc 2.31. Linux execution and the managed launch still need verification.
- The full workspace suite passed 43 tests, including asset tamper rejection, a generic error for missing assets, and disabling Ollama in public mode.

## Before going public

- [ ] Select the exact GitHub repository, branch, commit, entrypoint, and approved file list. Complete the [publication checklist](release-checklist.md) for that staged tree and its history.
- [ ] Confirm that the publishing account has the repository permissions required by Community Cloud. Review the requested GitHub access when connecting the repository. [GitHub access requirements](https://docs.streamlit.io/deploy/streamlit-community-cloud/status#github-oauth-scope)
- [ ] Confirm the intended name, visibility, and author attribution. Obtain explicit approval before creating the public app.
- [ ] After approval, verify the real Cloud build logs, unauthenticated viewer access, synthetic downloads, assistant behavior, and memory usage under concurrent sessions. Check wake-from-sleep behavior.

**Current blockers.** The repository and file list have not been approved for publication. No managed Cloud runtime or public URL has been exercised. A local startup and Linux wheel resolution check cannot establish managed Cloud runtime behavior.
