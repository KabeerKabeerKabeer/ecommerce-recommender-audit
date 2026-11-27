[Start Here (Environment & Checklist)](START_HERE.md) · [M0 Prerequisites](docs/00_prerequisites_and_git_setup.md) · [M1 Data & Schema](docs/01_data_acquisition_and_schema.md) · [M2 Funnel & Cohorts](docs/02_funnel_and_cohort_analytics.md) · [M3 Recommender + MLflow](docs/03_two_stage_recommender_mlflow.md) · [M4 Tradeoff Audit](docs/04_business_tradeoff_audit.md) · [M5 Verification & Polish](docs/05_client_memo_and_portfolio_polish.md)

# ECommerce-Recommender-Audit — Two-Stage RetailRocket Recommender & Business Tradeoff Audit

> **Project Category:** Production Recommender Systems & Commercial ML Auditing (`ECommerce-Recommender-Audit`)  
> **Portfolio Target:** Applied ML / Data Science Portfolio (TensorOps Showcase)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware Baseline:** Windows 11 · Intel Core i7-10510U (4C/8T) · 15.8 GB RAM (~4.5 GB free · <= 2.5 GB peak RSS) · CPU-only  
> **Tech Stack:** Python 3.12 · `uv` · DuckDB · Pandas · SciPy Sparse · Scikit-Learn (`TruncatedSVD`) · LightGBM (`LGBMRanker`) · MLflow (`sqlite:///mlflow.db`) · Matplotlib / Seaborn (`Agg`) · Pytest · Ruff

---

## Architecture & Pipeline Overview

This project transforms the **RetailRocket E-Commerce Dataset** (`2,756,101` behavioral events across `1,407,580` unique visitors and `~417,053` catalog items) into a reproducible, CPU-bounded (`<= 2.5 GB` peak RSS) two-stage recommendation system and executive commercial tradeoff audit:

```text
+-----------------------------------+     +----------------------------------------+
| M1: DuckDB Ingestion & Proxy Prep | --> | M2: DuckDB SQL + Pandas Funnel & Skew  |
| - events.parquet (2.76M events)   |     | - view -> addtocart -> transaction     |
| - cycle-safe category_tree.parquet|     | - Long-tail SKU Pareto / Gini          |
| - items_enriched (prop 790 proxy) |     | - Visitor frequency & cold-start share |
+-----------------------------------+     +----------------------------------------+
                                                            |
                                                            v
+-----------------------------------+     +----------------------------------------+
| M4: 3-Part Business Tradeoff Audit| <-- | M3: Two-Stage Recommender + MLflow     |
| 1. Popularity vs Catalog Discovery|     | - 4-window chronological split         |
| 2. Cold-Start vs Returning Users  |     | - Stage 1: Co-visitation + BM25 SVD    |
| 3. CTR vs Margin (alpha sweep)    |     | - Stage 2: LGBMRanker + sqlite MLflow  |
+-----------------------------------+     +----------------------------------------+
```

---

## Modular Blueprint Index

Follow each milestone strictly in order. All generated code (`src/`, `tests/`), reports (`reports/*.csv`, `reports/recommender_metrics.json`), and charts (`reports/figures/*.png`) are produced incrementally as you complete Milestones 0-5.

| File | Milestone | Purpose |
|---|---|---|
| [START_HERE.md](START_HERE.md) | Orientation | Windows 11 PowerShell 5.1 orientation, RAM budget, and milestone tracker |
| [pyproject.toml](pyproject.toml) | Scaffold | Pinned Python 3.12 dependencies, Ruff lint rules, and Pytest config |
| [.gitignore](.gitignore) | Scaffold | Excludes `data/`, `*.parquet`, `mlflow.db*`, `mlruns/`, `models/`, `.venv/` while tracking `reports/` |
| [.env.example](.env.example) | Scaffold | Environment defaults (`MLFLOW_TRACKING_URI=sqlite:///mlflow.db`, `RANDOM_SEED=42`) |
| [docs/00_prerequisites_and_git_setup.md](docs/00_prerequisites_and_git_setup.md) | M0 | `git` / `gh` install, PowerShell 5.1 setup, `uv` environment, GitHub repo init + M0 commit |
| [docs/01_data_acquisition_and_schema.md](docs/01_data_acquisition_and_schema.md) | M1 | Kaggle auth/download, RetailRocket CSV schemas, DuckDB Parquet & price/margin proxy + M1 commit |
| [docs/02_funnel_and_cohort_analytics.md](docs/02_funnel_and_cohort_analytics.md) | M2 | DuckDB SQL + Pandas funnel drop-off, SKU Pareto/Gini, cold-start cohorts + M2 commit |
| [docs/03_two_stage_recommender_mlflow.md](docs/03_two_stage_recommender_mlflow.md) | M3 | 4-window temporal split, Stage 1 Co-Visitation + BM25 `TruncatedSVD`, `LGBMRanker`, MLflow + M3 commit |
| [docs/04_business_tradeoff_audit.md](docs/04_business_tradeoff_audit.md) | M4 | Three Matplotlib/Seaborn (`Agg`) executive tradeoff audits and CSV summary + M4 commit |
| [docs/05_client_memo_and_portfolio_polish.md](docs/05_client_memo_and_portfolio_polish.md) | M5 | `< 5s` synthetic Pytest smoke suite, Ruff gate, `README.md` metric population, `v1.0.0` tag/push |

### Windows 11 PowerShell 5.1 Quickstart

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv sync --group dev
uv run ruff check .
uv run pytest -v
```

---

## 1-Page Client Recommendation Memo (TensorOps Portfolio Showcase)

**To:** Head of Product, Merchandising & Growth Engineering  
**From:** Kabeer Ali — Applied ML & Recommender Systems Engineer  
**Subject:** Balancing Click Engagement, Long-Tail Catalog Discovery, and Expected Gross Margin on E-Commerce Traffic

### 1. Executive Framing

Most first-generation e-commerce recommenders optimize solely for raw click-through rate (CTR) or global item popularity. On real marketplace traffic, that single-objective design creates three costly failure modes: (1) **catalog concentration** where the top few popular SKUs monopolize impressions while `80%+` of the long-tail catalog receives zero discovery, (2) **cold-start degradation** on one-time or newly arriving visitors who dominate session volume, and (3) **margin erosion** when high-click, low-margin clearance items crowd out profitable items with comparable conversion likelihood.

This audit pairs a leakage-free **two-stage recommender** (`scipy.sparse` time-decayed co-visitation + BM25 `TruncatedSVD` -> `LightGBM` `LGBMRanker`) with a three-part commercial tradeoff evaluation designed to run end-to-end within `<= 2.5 GB` peak RAM on standard CPU hardware.

### 2. Verified RetailRocket Baseline & Funnel Diagnostics

Across the complete RetailRocket behavioral dataset (`2,756,101` events over `4.5` months across `1,407,580` unique visitors, `20,275,902` item property records over `~417,053` SKUs, and `1,669` category tree nodes), baseline event volume breaks down into `2,664,312` `view` (`96.67%`), `69,332` `addtocart` (`2.52%`), and `22,457` `transaction` (`0.81%`) events. Post-execution funnel, SKU skew, and cold-start cohort measurements populated from Milestone 2 reports:

#### Funnel Conversion Summary (`reports/funnel_summary.csv`)

<!-- METRICS:M2_FUNNEL_START -->
| Stage | Events / Visitors | Conversion Rate | Source |
| --- | --- | --- | --- |
| `view -> addtocart -> transaction` | `[FILL AFTER RUNNING MILESTONE 2]` | `[POPULATE FROM reports/funnel_summary.csv AFTER RUNNING]` | `reports/funnel_summary.csv` |
<!-- METRICS:M2_FUNNEL_END -->

#### Long-Tail SKU Concentration (`reports/sku_pareto_summary.csv`)

<!-- METRICS:M2_PARETO_START -->
| Cohort / Slice | Share of Events | Gini / Concentration | Source |
| --- | --- | --- | --- |
| Top SKUs vs. Long Tail | `[FILL AFTER RUNNING MILESTONE 2]` | `[POPULATE FROM reports/sku_pareto_summary.csv AFTER RUNNING]` | `reports/sku_pareto_summary.csv` |
<!-- METRICS:M2_PARETO_END -->

#### Visitor Frequency & Cold-Start Share (`reports/cohort_cold_start_summary.csv`)

<!-- METRICS:M2_COHORT_START -->
| Visitor Cohort | Share of Visitors | Activity Summary | Source |
| --- | --- | --- | --- |
| Cold-Start (`<= 1` event) vs. Returning | `[FILL AFTER RUNNING MILESTONE 2]` | `[POPULATE FROM reports/cohort_cold_start_summary.csv AFTER RUNNING]` | `reports/cohort_cold_start_summary.csv` |
<!-- METRICS:M2_COHORT_END -->

### 3. Two-Stage Recommender Performance (`reports/recommender_metrics.json`)

- **Why Two Stages:** Computing a full `417K x 417K` dense item matrix requires ~`696 GB` RAM. Stage 1 avoids this via chunked `float32` CSR co-visitation (`top 50` neighbors/item) and BM25-weighted `TruncatedSVD(n_components=64)`, bounding candidate pools to `60` items/visitor via Reciprocal Rank Fusion. Stage 2 trains `LGBMRanker(objective="lambdarank", label_gain=[0, 1, 3, 7])` on a 4-window chronological split with 21 leakage-free behavioral, category-affinity, and commercial features, tracked in MLflow (`sqlite:///mlflow.db`).

<!-- METRICS:M3_RECOMMENDER_START -->
| Model | NDCG@5 | NDCG@10 | Recall@10 | MRR@10 |
| --- | --- | --- | --- | --- |
| `popularity_baseline` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` |
| `covisitation_only` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` |
| `svd_bm25_only` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` |
| `lgbm_lambdarank` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` | `[FILL AFTER RUNNING MILESTONE 3]` |
<!-- METRICS:M3_RECOMMENDER_END -->

### 4. Business Tradeoff Audit Summary & Deployment Recommendations (`reports/tradeoff_audit_summary.csv`)

<!-- METRICS:M4_TRADEOFF_START -->
| Audit Section | Segment | Model / Alpha | Metric | Value |
| --- | --- | --- | --- | --- |
| `audit_1_popularity_vs_discovery` | `all` | `pop_score` / `covis_score` / `lgbm_score` | `gini_at_10`, `catalog_coverage_at_10`, `tail_item_share_at_10` | `[POPULATE FROM reports/tradeoff_audit_summary.csv AFTER RUNNING]` |
| `audit_2_cold_start_vs_returning` | `cold_start` / `returning` | `pop_score`..`lgbm_score` | `ndcg_at_10`, `recall_at_10`, `hit_rate_at_10` | `[POPULATE FROM reports/tradeoff_audit_summary.csv AFTER RUNNING]` |
| `audit_3_ctr_vs_margin_pareto` | `alpha_sweep` | `alpha=0.0`..`alpha=1.0` | `expected_ctr_at_10`, `expected_gross_margin_at_10` | `[POPULATE FROM reports/tradeoff_audit_summary.csv AFTER RUNNING]` |
<!-- METRICS:M4_TRADEOFF_END -->

1. **Enforce Popularity-Bias Dampening & Tail Exposure Guardrails** (`reports/figures/audit_1_popularity_vs_discovery.png`): Replace pure popularity carousels with the Stage 2 `LGBMRanker` hybrid and monitor `gini_at_10` plus bottom-80% `tail_item_share_at_10` as release gates so long-tail inventory receives consistent exposure.
2. **Route Cold-Start Traffic (`is_cold_start_user == 1`) Explicitly** (`reports/figures/audit_2_cold_start_vs_returning.png`): Route returning visitors (`>= 2` events) through full collaborative co-visitation + BM25-SVD + `LGBMRanker`, while serving cold-start visitors availability-filtered popularity + category-diverse fallbacks rather than noisy zero-history embeddings.
3. **Adopt Margin-Aware `alpha`-Blended Reranking** (`reports/figures/audit_3_ctr_vs_margin_pareto.png`): Deploy $\text{score}(\alpha) = \alpha \cdot p_{\text{click\_proxy}} + (1 - \alpha) \cdot \text{norm}(p_{\text{click\_proxy}} \cdot \text{expected\_unit\_margin})$ at an operating point on the Pareto knee (e.g., $\alpha \in [0.4, 0.6]$) where expected unit margin improves substantially with minimal CTR proxy sacrifice.

### 5. Transparent Price/Margin Proxy Disclosure & Online Validation Plan

- **Proxy Disclosure:** RetailRocket anonymizes item metadata outside `categoryid` and `available` and provides no wholesale COGS. Consequently, `price_proxy` is parsed from reverse-engineered numeric `property == '790'` (stripping the `'n'` prefix, with category-median then global-median fallback), and `margin_rate` (`0.18`-`0.42`) is an explicit deterministic scenario assumption yielding `expected_unit_margin = price_proxy * margin_rate`.
- **Production Validation Plan:** Before full rollout, substitute `margin_rate` with live ERP unit gross margin, log shadow scores alongside current production rankings, and run a visitor-stratified online A/B test (`cold_start` vs. `returning`) tracking click-through rate, add-to-cart rate, gross margin per session, and catalog Gini over a 14-day window.

---

[Start Here](START_HERE.md) · [M0](docs/00_prerequisites_and_git_setup.md) · [M1](docs/01_data_acquisition_and_schema.md) · [M2](docs/02_funnel_and_cohort_analytics.md) · [M3](docs/03_two_stage_recommender_mlflow.md) · [M4](docs/04_business_tradeoff_audit.md) · [M5](docs/05_client_memo_and_portfolio_polish.md)
