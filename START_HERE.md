[← Back to README](README.md) | [Start Milestone 0 →](docs/00_prerequisites_and_git_setup.md)

# START HERE — Two-Stage E-Commerce Recommender & Business Tradeoff Audit

> **Project Category:** Recommender Systems · Applied ML · Commercial Tradeoff Analytics  
> **Target Audience:** TensorOps Portfolio Reviewers · Applied AI / ML Systems Hiring Managers  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware Baseline:** Windows 11 Pro · Intel Core i7-10510U (4C/8T, CPU-only) · 15.8 GB (15.79 GiB) RAM (~1–4.5 GB typical free)  
> **Shell & Toolchain:** Windows PowerShell `5.1.26100.9818` · Python `3.12.10` · `uv` `0.12.13`

---

## 1. Documentation Navigation Map

Follow the guides strictly in order from **M0** through **M5**. Every guide includes exact prerequisites, complete runnable code/SQL, verification checks, and side-by-side GitHub commit commands.

| Milestone | Guide | Focus | Key Deliverables |
|---|---|---|---|
| **Overview** | [`README.md`](README.md) | Portfolio landing page & 1-page Client Recommendation Memo | Executive memo + direct links to all phases |
| **Orientation** | [`START_HERE.md`](START_HERE.md) | Windows PowerShell 5.1 rules, RAM budget, repo tree & milestone gates | This orientation & master checklist |
| **M0** | [`docs/00_prerequisites_and_git_setup.md`](docs/00_prerequisites_and_git_setup.md) | `Git`, `gh`, PS 5.1 rules, `uv sync --group dev`, `.env`, `git init` & GitHub repo | Working `.venv`, `.env`, empty packages, `main` pushed |
| **M1** | [`docs/01_data_acquisition_and_schema.md`](docs/01_data_acquisition_and_schema.md) | Kaggle auth, RetailRocket CSV download, DuckDB streaming -> Parquet | `events.parquet`, `items_enriched.parquet`, `category_tree.parquet` |
| **M2** | [`docs/02_funnel_and_cohort_analytics.md`](docs/02_funnel_and_cohort_analytics.md) | DuckDB SQL + Pandas funnel drop-off, long-tail SKU Pareto & cold-start share | `sql/funnel_and_cohorts.sql`, summary CSVs, 2 diagnostic figures |
| **M3** | [`docs/03_two_stage_recommender_mlflow.md`](docs/03_two_stage_recommender_mlflow.md) | Temporal split, Stage 1 co-visitation + BM25 `TruncatedSVD`, Stage 2 `LGBMRanker` + MLflow | `test_predictions.parquet`, `recommender_metrics.json`, `mlflow.db` |
| **M4** | [`docs/04_business_tradeoff_audit.md`](docs/04_business_tradeoff_audit.md) | 3 executive Matplotlib/Seaborn audits: Popularity/Discovery, Cold/Returning, CTR/Margin | `tradeoff_audit_summary.csv` + 3 executive audit PNGs |
| **M5** | [`docs/05_client_memo_and_portfolio_polish.md`](docs/05_client_memo_and_portfolio_polish.md) | Populate `README.md` memo with verified numbers, run `pytest`/`ruff`, final tag & push | Verified test suite, clean `ruff` pass, final tagged GitHub release |

---

## 2. Windows 11 PowerShell 5.1 Orientation (Read Before Running Any Command)

This machine runs **Windows PowerShell `5.1.26100.9818`** (`pwsh` / PowerShell 7 is not installed). Four PowerShell 5.1 behaviors cause silent failures if ignored:

1. **No `&&` command chaining:** Windows PowerShell 5.1 rejects `&&` with `The token '&&' is not a valid statement separator in this version.` Always put commands on separate lines, separate them with `;`, or guard with `if ($LASTEXITCODE -eq 0)`.

```powershell
# Invalid in PS 5.1:
# uv sync --group dev && uv run ruff check .

# Valid in PS 5.1:
uv sync --group dev
if ($LASTEXITCODE -eq 0) { uv run ruff check . }
```

2. **ExecutionPolicy is `Restricted`:** Running `.\.venv\Scripts\Activate.ps1` fails with `PSSecurityException`. Always run tools via **`uv run <command>`** (which invokes `.venv\Scripts\python.exe` directly without executing `.ps1` scripts). Only run `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned` if you explicitly want manual venv activation.
3. **`curl` is an alias for `Invoke-WebRequest`:** Calling `curl -L -o file.zip <url>` fails because GNU flags are rejected by `Invoke-WebRequest`. Always call **`curl.exe`** explicitly or use `Invoke-WebRequest -UseBasicParsing`.
4. **UTF-8 without BOM + `.NET` Working Directory Trap:** PowerShell 5.1's built-in UTF-8 file cmdlets prepend a 3-byte UTF-8 BOM (`EF BB BF`) that breaks line 1 of `.gitignore`, `.env`, and strict TOML/CSV parsers. Furthermore, `[System.Environment]::CurrentDirectory` does **not** follow `Set-Location` (`cd`). Always pass `(Join-Path $PWD "<relative_path>")` to `[System.IO.File]::WriteAllText` with `[System.Text.UTF8Encoding]::new($false)`:

```powershell
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[System.IO.File]::WriteAllText((Join-Path $PWD "src\__init__.py"), "", $utf8NoBom)
```

---

## 3. Hardware & CPU/RAM Memory Budget Breakdown

All stages are engineered for CPU-only execution inside a strict **`<= 2.5 GB` peak RSS** budget so the pipeline stays stable even when Windows desktop applications leave only ~1–4.5 GB of free RAM:

| Resource | Verified Machine Baseline | Pipeline Enforcement |
|---|---|---|
| **CPU** | Intel Core i7-10510U (4 Cores / 8 Threads @ 1.80 GHz, CPU-only) | `N_THREADS=4` in `.env` for LightGBM, DuckDB, and OpenMP/BLAS |
| **Total RAM** | `15.8 GB` (`15.79 GiB` physical memory) | Peak RSS target **`<= 2.5 GB`** per stage |
| **Typical Free RAM** | `~1.0–4.5 GB` under normal desktop workload | Close heavy browser tabs before M1/M3; stream via DuckDB & Parquet |
| **Disk Free (`C:`)** | `~128–135 GB` free | Raw RetailRocket CSVs (~1.5 GB uncompressed) + Parquet (<150 MB) |

### Stage-by-Stage Memory Guardrails

| Milestone | Heavy Operation | Why It Fits `<= 2.5 GB` Peak RSS |
|---|---|---|
| **M1 (Prepare)** | 20.28M rows in `item_properties_part1/2.csv` | DuckDB streams CSVs out-of-core (`SET threads=4; SET memory_limit='2GB';`), filtering only `categoryid`, `available`, and `790` before writing Parquet |
| **M2 (Analytics)** | `2.76M` events funnel + Pareto + cold-start SQL | DuckDB aggregates directly over compressed `events.parquet` without loading full string tables into Pandas |
| **M3 (Recommender)** | Stage 1 co-visitation + SVD; Stage 2 `LGBMRanker` | `scipy.sparse` CSR matrices (`float32`), `TruncatedSVD` (`n_components=64`), `int8`/`float32` feature downcasting, contiguous query `group` arrays |
| **M4 (Audit)** | 3 executive Matplotlib/Seaborn charts | Operates on `test_predictions.parquet` using headless `Agg` backend (`matplotlib.use("Agg")`) and explicit figure closing |

---

## 4. Complete Repository Directory Tree

Blueprint and scaffold files are pre-populated in the repository root and `docs/`. You will create the `src/`, `sql/`, `tests/`, `data/`, `models/`, and `reports/` directories incrementally as you follow `docs/00` through `docs/05`.

```text
C:\Users\clain\Desktop\ECommerce-Recommender-Audit\
├── README.md                                  # [Blueprint] Portfolio index + 1-Page Client Recommendation Memo
├── START_HERE.md                              # [Blueprint] This orientation guide, RAM budget & milestone checklist
├── pyproject.toml                             # [Scaffold] Python >=3.12,<3.13, core + dev deps, ruff & pytest config
├── .gitignore                                 # [Scaffold] Excludes data/, *.csv, *.parquet, mlflow.db*, mlruns/, models/, .venv/
├── .env.example                               # [Scaffold] Safe environment variable template (copied to .env in M0)
├── docs\
│   ├── 00_prerequisites_and_git_setup.md      # [Blueprint] M0: Git, gh, PS 5.1 rules, uv sync, .env, GitHub init/push
│   ├── 01_data_acquisition_and_schema.md      # [Blueprint] M1: Kaggle auth, RetailRocket extract, DuckDB Parquet & price proxy
│   ├── 02_funnel_and_cohort_analytics.md      # [Blueprint] M2: DuckDB SQL + Pandas funnel, SKU skew, cold-start cohorts
│   ├── 03_two_stage_recommender_mlflow.md     # [Blueprint] M3: Temporal split, sparse co-visitation + SVD, LGBMRanker + MLflow
│   ├── 04_business_tradeoff_audit.md          # [Blueprint] M4: 3 Matplotlib/Seaborn executive tradeoff audit charts
│   └── 05_client_memo_and_portfolio_polish.md # [Blueprint] M5: Populating README memo, pytest/ruff verification, final push
│
│   # --- User-Created Directories & Artifacts (built across M0–M5) ---
├── .env                                       # [M0, gitignored] Local environment config copied from .env.example
├── .venv\                                     # [M0, gitignored] uv-managed Python 3.12.10 virtual environment
├── data\
│   ├── raw\                                   # [M1, gitignored] events.csv, item_properties_part1/2.csv, category_tree.csv
│   └── processed\                             # [M1/M3, gitignored] events.parquet, items_enriched.parquet, category_tree.parquet, test_predictions.parquet
├── sql\
│   └── funnel_and_cohorts.sql                 # [M2, tracked] Parameterized DuckDB analytics SQL
├── src\
│   ├── __init__.py                            # [M0, tracked]
│   ├── data\
│   │   ├── __init__.py                        # [M0, tracked]
│   │   ├── acquire.py                         # [M1, tracked] Kaggle download + schema check
│   │   └── prepare.py                         # [M1, tracked] DuckDB ETL -> Parquet + price/margin proxy
│   ├── analytics\
│   │   ├── __init__.py                        # [M0, tracked]
│   │   └── funnel_cohorts.py                  # [M2, tracked] Funnel, Pareto & cold-start analytics + plots
│   ├── recommender\
│   │   ├── __init__.py                        # [M0, tracked]
│   │   ├── split.py                           # [M3, tracked] Leakage-free temporal split
│   │   ├── candidates.py                      # [M3, tracked] Stage 1 sparse co-visitation + BM25 TruncatedSVD
│   │   ├── features.py                        # [M3, tracked] float32/int8 user-item-context features
│   │   └── ranker.py                          # [M3, tracked] Stage 2 LGBMRanker + MLflow tracking
│   └── audit\
│       ├── __init__.py                        # [M0, tracked]
│       └── tradeoff_audit.py                  # [M4, tracked] Popularity/Discovery, Cold/Returning & CTR/Margin audits
├── tests\
│   ├── __init__.py                            # [M0, tracked]
│   └── test_pipeline_smoke.py                 # [M3/M5, tracked] Synthetic end-to-end smoke tests
├── models\                                    # [M3, gitignored binaries] lgbm_lambdarank.txt / lgbm_lambdarank.pkl
├── reports\                                   # [M2–M4, tracked]
│   ├── funnel_summary.csv                     # [M2, tracked]
│   ├── sku_pareto_summary.csv                 # [M2, tracked]
│   ├── cohort_cold_start_summary.csv          # [M2, tracked]
│   ├── recommender_metrics.json               # [M3, tracked]
│   ├── tradeoff_audit_summary.csv             # [M4, tracked]
│   └── figures\                               # [M2–M4, tracked]
│       ├── funnel_conversion_dropoff.png      # [M2, tracked]
│       ├── sku_long_tail_pareto.png           # [M2, tracked]
│       ├── audit_1_popularity_vs_discovery.png # [M4, tracked]
│       ├── audit_2_cold_start_vs_returning.png # [M4, tracked]
│       └── audit_3_ctr_vs_margin_pareto.png   # [M4, tracked]
├── mlflow.db                                  # [M3, gitignored] SQLite MLflow tracking database
└── mlruns\                                    # [M3, gitignored] MLflow artifact store
```

---

## 5. Master Milestone Checklist (M0–M5)

Work strictly milestone-by-milestone. **Never proceed to Milestone N+1 until every Definition of Done (DoD) item and verification command in Milestone N passes cleanly.**

### Milestone 0 — Prerequisites, Environment Bootstrap & GitHub Setup
Guide: [`docs/00_prerequisites_and_git_setup.md`](docs/00_prerequisites_and_git_setup.md)  
**Goal:** Install/verify `Git` and `gh`, configure Git identity (`Kabeer Ali`), sync `.venv` with `uv`, create `.env` and empty package directories, and push the initial commit to `github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`.

#### Checklist
- [ ] Verify OS (`Windows 11`), PowerShell (`5.1`), `Python 3.12.10`, `uv 0.12.13`, and `winget`
- [ ] Refresh `PATH` and install `Git.Git` + `GitHub.cli` if missing
- [ ] Configure `git config --global` (`Kabeer Ali`, `kabeerali04@outlook.com`, `main`) and authenticate `gh auth login`
- [ ] Run `uv sync --group dev` and verify all 12 core package imports + `kaggle --version` + `ruff check .`
- [ ] Create `.env` from `.env.example` and scaffold empty `src/`, `sql/`, `tests/`, `data/`, `models/`, `reports/figures/`
- [ ] Initialize `git init -b main`, verify `.gitignore` with `git check-ignore`, commit, and push to GitHub

#### Milestone 0 Definition of Done
```powershell
git --version
gh auth status
uv run ruff check .
uv run python -c "import duckdb, pandas, numpy, scipy, pyarrow, sklearn, lightgbm, mlflow, matplotlib, seaborn, kaggle, dotenv; print('ALL_12_IMPORTS_OK')"
git log -1 --stat
```
Git Checkpoint: `chore(m0): initialize repository scaffold and uv environment`

---

### Milestone 1 — Data Acquisition & DuckDB Parquet Schema
Guide: [`docs/01_data_acquisition_and_schema.md`](docs/01_data_acquisition_and_schema.md)  
**Goal:** Configure Kaggle credentials, download RetailRocket (`retailrocket/ecommerce-dataset`), verify raw CSV row counts, and extract typed Parquet tables (`events.parquet`, `category_tree.parquet`, `items_enriched.parquet`) with transparent `property == '790'` price/margin proxy modeling inside `<= 2.5 GB` RSS.

#### Checklist
- [ ] Configure Kaggle authentication (`%USERPROFILE%\.kaggle\kaggle.json` or `KAGGLE_API_TOKEN`)
- [ ] Write and run `src/data/acquire.py` to download and verify raw CSVs in `data/raw/`
- [ ] Write and run `src/data/prepare.py` to build `events.parquet`, `category_tree.parquet`, and `items_enriched.parquet`
- [ ] Verify exact Parquet schemas and zero leaks in `git status`

#### Milestone 1 Definition of Done
```powershell
uv run python -m src.data.acquire --verify-only
uv run python -m src.data.prepare
uv run ruff check src/data
git status
```
Git Checkpoint: `feat(m1): add RetailRocket acquisition and DuckDB Parquet ETL`

---

### Milestone 2 — Funnel & Cohort Analytics (DuckDB SQL + Pandas)
Guide: [`docs/02_funnel_and_cohort_analytics.md`](docs/02_funnel_and_cohort_analytics.md)  
**Goal:** Compute `view -> addtocart -> transaction` conversion drop-off, SKU long-tail Pareto/Gini skew, and visitor cold-start share via `sql/funnel_and_cohorts.sql` + `src/analytics/funnel_cohorts.py`, exporting tracked CSVs and 2 diagnostic plots.

#### Checklist
- [ ] Create `sql/funnel_and_cohorts.sql` with funnel, Pareto, and visitor-frequency cohort queries
- [ ] Write and run `src/analytics/funnel_cohorts.py` to export `reports/funnel_summary.csv`, `reports/sku_pareto_summary.csv`, `reports/cohort_cold_start_summary.csv`
- [ ] Generate `reports/figures/funnel_conversion_dropoff.png` and `reports/figures/sku_long_tail_pareto.png`
- [ ] Stage, commit, and push tracked `sql/` and `reports/` artifacts

#### Milestone 2 Definition of Done
```powershell
uv run python -m src.analytics.funnel_cohorts
Test-Path "reports\funnel_summary.csv"
Test-Path "reports\figures\sku_long_tail_pareto.png"
uv run ruff check src/analytics
```
Git Checkpoint: `feat(m2): implement DuckDB funnel, SKU Pareto, and cold-start cohort analytics`

---

### Milestone 3 — Two-Stage Recommender & MLflow Tracking
Guide: [`docs/03_two_stage_recommender_mlflow.md`](docs/03_two_stage_recommender_mlflow.md)  
**Goal:** Build a leakage-free temporal split, Stage 1 sparse time-decayed co-visitation + BM25 `TruncatedSVD` candidate generator, `float32`/`int8` ranking features, and Stage 2 `LGBMRanker` (`lambdarank`) tracked in `sqlite:///mlflow.db`.

#### Checklist
- [ ] Implement `src/recommender/split.py` (strict chronological split)
- [ ] Implement `src/recommender/candidates.py` (co-visitation + BM25 `TruncatedSVD` candidate recall)
- [ ] Implement `src/recommender/features.py` (strict `float32`/`int8` downcasting, zero future leakage)
- [ ] Implement `src/recommender/ranker.py` (`LGBMRanker` + `mlflow.lightgbm.log_model` -> `sqlite:///mlflow.db`)
- [ ] Export `data/processed/test_predictions.parquet` and `reports/recommender_metrics.json`

#### Milestone 3 Definition of Done
```powershell
uv run python -m src.recommender.ranker
Test-Path "data\processed\test_predictions.parquet"
Test-Path "reports\recommender_metrics.json"
uv run ruff check src/recommender
```
Git Checkpoint: `feat(m3): build two-stage recommender (co-visitation + SVD -> LGBMRanker) with MLflow`

---

### Milestone 4 — Executive Business Tradeoff Audit (3 Charts)
Guide: [`docs/04_business_tradeoff_audit.md`](docs/04_business_tradeoff_audit.md)  
**Goal:** Quantify commercial recommender tradeoffs across three executive Matplotlib/Seaborn audits (`Agg` backend): (1) Popularity Bias vs. Catalog Discovery, (2) Cold-Start vs. Returning User Performance, and (3) CTR vs. Expected Gross Margin Pareto Frontier (`alpha` sweep).

#### Checklist
- [ ] Implement `src/audit/tradeoff_audit.py` reading `data/processed/test_predictions.parquet`
- [ ] Generate `reports/tradeoff_audit_summary.csv`
- [ ] Generate `audit_1_popularity_vs_discovery.png`, `audit_2_cold_start_vs_returning.png`, and `audit_3_ctr_vs_margin_pareto.png`
- [ ] Inspect all 3 PNGs visually and commit `src/audit/` + `reports/`

#### Milestone 4 Definition of Done
```powershell
uv run python -m src.audit.tradeoff_audit
Test-Path "reports\tradeoff_audit_summary.csv"
Test-Path "reports\figures\audit_3_ctr_vs_margin_pareto.png"
uv run ruff check src/audit
```
Git Checkpoint: `feat(m4): add three-part executive business tradeoff audit and visualizations`

---

### Milestone 5 — Client Recommendation Memo, Tests & Portfolio Polish
Guide: [`docs/05_client_memo_and_portfolio_polish.md`](docs/05_client_memo_and_portfolio_polish.md)  
**Goal:** Replace `[FILL AFTER RUNNING MILESTONE X]` placeholders in `README.md` with your actual observed metrics from `reports/`, run the full `pytest` smoke suite and `ruff` lint checks, verify clean `.gitignore` hygiene, and push the final tagged portfolio release.

#### Checklist
- [ ] Add `tests/test_pipeline_smoke.py` covering temporal leakage, candidate generation, ranker, and audit metrics
- [ ] Run `uv run pytest -v` and `uv run ruff check .` until zero failures remain
- [ ] Populate the 1-Page Client Recommendation Memo in `README.md` from `reports/*.csv` and `reports/recommender_metrics.json`
- [ ] Confirm zero `[FILL AFTER RUNNING MILESTONE X]` tokens remain in `README.md`, commit, tag `v1.0.0`, and push

#### Milestone 5 Definition of Done
```powershell
uv run ruff check .
uv run pytest -v
git status
git log -5 --oneline
```
Git Checkpoint: `docs(m5): populate TensorOps client memo with verified metrics and finalize tests`

---

## 6. Zero-Fabrication & Engineering Rules

1. **Never fabricate metrics:** Never invent NDCG@10, Recall@50, CTR, margin lift, or runtime latency numbers. Before running Milestones 1–4, unexecuted result cells in `README.md` or reports use explicit **`[FILL AFTER RUNNING MILESTONE X]`** markers (never informal placeholder acronyms or dummy numbers).
2. **Only cite verified dataset baselines beforehand:** The raw RetailRocket dataset baseline counts are `2,756,101` events (`2,664,312` `view`, `69,332` `addtocart`, `22,457` `transaction`), `1,407,580` unique visitors, `20,275,902` item-property rows across `417,053` items, and `1,669` category-tree rows.
3. **Transparent price & margin proxy disclosure:** RetailRocket anonymizes item properties. `property == '790'` encodes numeric prices prefixed with `'n'` (e.g., `n1234.00`) and is parsed as `price_proxy`. Because RetailRocket contains no true COGS or wholesale cost column, `margin_rate` (`0.18`–`0.42` by `price_tier` / `root_categoryid`) is an explicit, deterministic commercial scenario assumption—always label it clearly as a proxy assumption in stakeholder memos.
4. **Never commit raw data, secrets, or large binaries:** `.env`, `kaggle.json`, `data/`, `mlflow.db*`, `mlruns/`, `models/`, and `.venv/` remain strictly local and gitignored.
