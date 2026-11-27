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
| Slice | Views | Add-to-Cart | Transactions | Event View→Cart | Event Cart→Buy | Visitor View→Buy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`all`)** | 2,664,312 | 69,332 | 22,457 | 2.60% | 32.39% | 0.83% |
| Root Category `140` | 696,282 | 21,023 | 7,563 | 3.02% | 35.97% | 1.18% |
| Root Category `1600` | 327,274 | 9,625 | 2,742 | 2.94% | 28.49% | 1.05% |
| Root Category `1532` | 324,378 | 8,296 | 2,823 | 2.56% | 34.03% | 0.80% |
| Root Category `1482` | 271,113 | 8,940 | 2,174 | 3.30% | 24.32% | 0.90% |
| Root Category `-1` | 254,277 | 833 | 475 | 0.33% | 57.02% | 0.11% |

*Showing overall + top 5 root categories from `185` total slices (overall, daily, weekly, root_category) in [`reports/funnel_summary.csv`](reports/funnel_summary.csv).*

![Funnel Conversion Drop-Off](reports/figures/funnel_conversion_dropoff.png)
<!-- METRICS:M2_FUNNEL_END -->

#### Long-Tail SKU Concentration (`reports/sku_pareto_summary.csv`)

<!-- METRICS:M2_PARETO_START -->
| Universe | Metric | Total SKUs | Zero-Activity Share | Exact Gini | SKUs for 80% Vol | Top 1% Vol Share | Top 20% Vol Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `full_catalog` | `total_events` | 466,868 | 49.65% | 0.8688 | 10.75% | 32.55% | 90.74% |
| `active_event_skus` | `total_events` | 235,061 | 0.00% | 0.7394 | 21.35% | 22.95% | 78.71% |
| `full_catalog` | `view_count` | 466,868 | 49.70% | 0.8668 | 10.96% | 32.25% | 90.49% |
| `active_event_skus` | `view_count` | 235,061 | 0.09% | 0.7354 | 21.78% | 22.72% | 78.32% |
| `full_catalog` | `addtocart_count` | 466,868 | 94.88% | 0.9740 | 2.41% | 56.27% | 100.00% |
| `active_event_skus` | `addtocart_count` | 235,061 | 89.83% | 0.9484 | 4.79% | 40.70% | 100.00% |
| `full_catalog` | `transaction_count` | 466,868 | 97.42% | 0.9838 | 1.61% | 67.24% | 100.00% |
| `active_event_skus` | `transaction_count` | 235,061 | 94.88% | 0.9679 | 3.21% | 48.19% | 100.00% |
| `available_catalog` | `total_events` | 103,825 | 11.84% | 0.7812 | 17.67% | 23.67% | 82.49% |
| `available_catalog` | `transaction_count` | 103,825 | 92.81% | 0.9555 | 4.44% | 41.08% | 100.00% |

![SKU Long-Tail Pareto & Visitor Cohorts](reports/figures/sku_long_tail_pareto.png)
<!-- METRICS:M2_PARETO_END -->

#### Visitor Frequency & Cold-Start Share (`reports/cohort_cold_start_summary.csv`)

<!-- METRICS:M2_COHORT_START -->
| Breakdown | Cohort | Visitors | Visitor Share | Event Share | Transactions | Visitor Conv. Rate | Avg Events/Visitor |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_start_split` | `cold_start (<=1)` | 1,001,560 | 71.15% | 36.34% | 70 | 0.01% | 1.00 |
| `cold_start_split` | `returning (2+)` | 406,020 | 28.85% | 63.66% | 22,387 | 2.87% | 4.32 |
| `frequency_cohort` | `1` | 1,001,560 | 71.15% | 36.34% | 70 | 0.01% | 1.00 |
| `frequency_cohort` | `2-5` | 347,367 | 24.68% | 33.41% | 5,356 | 1.49% | 2.65 |
| `frequency_cohort` | `6-20` | 52,596 | 3.74% | 17.31% | 6,960 | 9.42% | 9.07 |
| `frequency_cohort` | `21+` | 6,057 | 0.43% | 12.94% | 10,071 | 25.18% | 58.87 |
| `session_cohort` | `single_session (1)` | 1,225,947 | 87.10% | 61.13% | 6,472 | 0.43% | 1.37 |
| `session_cohort` | `repeat_session (2+)` | 181,633 | 12.90% | 38.87% | 15,985 | 3.52% | 5.90 |
<!-- METRICS:M2_COHORT_END -->

### 3. Two-Stage Recommender Performance (`reports/recommender_metrics.json`)

- **Why Two Stages:** Computing a full `417K x 417K` dense item matrix requires ~`696 GB` RAM. Stage 1 avoids this via chunked `float32` CSR co-visitation (`top 50` neighbors/item) and BM25-weighted `TruncatedSVD(n_components=64)`, bounding candidate pools to `60` items/visitor via Reciprocal Rank Fusion. Stage 2 trains `LGBMRanker(objective="lambdarank", label_gain=[0, 1, 3, 7])` on a 4-window chronological split with 21 leakage-free behavioral, category-affinity, and commercial features, tracked in MLflow (`sqlite:///mlflow.db`).

<!-- METRICS:M3_RECOMMENDER_START -->
| Model | NDCG@5 | NDCG@10 | Recall@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| `popularity_baseline` | 0.0027 | 0.0035 | 0.0063 | 0.0032 |
| `covisitation_only` | 0.0035 | 0.0047 | 0.0085 | 0.0044 |
| `svd_bm25_only` | 0.0020 | 0.0026 | 0.0045 | 0.0025 |
| `lgbm_lambdarank` | 0.0070 | 0.0081 | 0.0114 | 0.0084 |

*Run Date: `2026-11-27` | Peak RSS: `1875.51 MB` (`<= 2,560 MB` budget) | Chronological Split: `1,929,270` train / `413,415` val / `413,416` test events (`30,000` test queries) | Stage 1 Recall: Co-Visitation@50 = `0.77%`, BM25+SVD@50 = `0.24%`, Union@100 = `2.78%` | LGBMRanker by Segment (Full-Truth NDCG@10): Cold-Start = `0.0035`, Returning = `0.1010`.*
<!-- METRICS:M3_RECOMMENDER_END -->

### 4. Business Tradeoff Audit Summary & Deployment Recommendations (`reports/tradeoff_audit_summary.csv`)

<!-- METRICS:M4_TRADEOFF_START -->
#### Audit 1 — Popularity Bias vs. Catalog Discovery (@10)

| Ranker | Gini@10 | Catalog Coverage@10 | Bottom-80% Tail Share@10 | Mean Item Train Views@10 |
| --- | ---: | ---: | ---: | ---: |
| `pop_score` | 1.0000 | 0.021% | 0.000000 | 1,032.9 |
| `covis_score` | 0.9983 | 3.114% | 0.000003 | 733.5 |
| `lgbm_score` | 0.9987 | 2.694% | 0.000000 | 771.3 |

![Audit 1: Popularity Bias vs. Catalog Discovery](reports/figures/audit_1_popularity_vs_discovery.png)

#### Audit 2 — Cold-Start vs. Returning Visitor Performance (@10)

| Segment | Users | Ranker | NDCG@10 | Recall@10 | HitRate@10 |
| --- | ---: | --- | ---: | ---: | ---: |
| `cold_start` | 28,593 | `pop_score` | 0.0040 | 0.0080 | 0.0086 |
| `cold_start` | 28,593 | `covis_score` | 0.0028 | 0.0057 | 0.0060 |
| `cold_start` | 28,593 | `svd_score` | 0.0023 | 0.0048 | 0.0051 |
| `cold_start` | 28,593 | `lgbm_score` | 0.0042 | 0.0077 | 0.0081 |
| `returning` | 1,407 | `pop_score` | 0.0096 | 0.0200 | 0.0270 |
| `returning` | 1,407 | `covis_score` | 0.0666 | 0.1228 | 0.1336 |
| `returning` | 1,407 | `svd_score` | 0.0191 | 0.0239 | 0.0284 |
| `returning` | 1,407 | `lgbm_score` | 0.1188 | 0.1574 | 0.1656 |

![Audit 2: Cold-Start vs. Returning Visitor Ranking Performance](reports/figures/audit_2_cold_start_vs_returning.png)

#### Audit 3 — CTR Optimization vs. Expected Gross Margin Pareto Sweep (@10)

| Weight (`alpha`) | Expected CTR Proxy@10 | Expected Gross Margin@10 (Proxy Units) | NDCG@10 | Margin Delta vs `alpha=1.0` | CTR Delta vs `alpha=1.0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `alpha=0.0` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.2` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.4` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.5` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.6` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.8` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=1.0` | 0.000818 | 73.71 | 0.0096 | +0.00% | +0.00% |

![Audit 3: CTR Optimization vs. Expected Gross Margin Tradeoff](reports/figures/audit_3_ctr_vs_margin_pareto.png)
<!-- METRICS:M4_TRADEOFF_END -->

1. **Enforce Popularity-Bias Dampening & Tail Exposure Guardrails** (`reports/figures/audit_1_popularity_vs_discovery.png`): Replace pure popularity carousels with the Stage 2 `LGBMRanker` hybrid and monitor `gini_at_10` plus bottom-80% `tail_item_share_at_10` as release gates so long-tail inventory receives consistent exposure.
2. **Route Cold-Start Traffic (`is_cold_start_user == 1`) Explicitly** (`reports/figures/audit_2_cold_start_vs_returning.png`): Route returning visitors (`>= 2` events) through full collaborative co-visitation + BM25-SVD + `LGBMRanker`, while serving cold-start visitors availability-filtered popularity + category-diverse fallbacks rather than noisy zero-history embeddings.
3. **Adopt Scale-Normalized Margin-Aware Reranking** (`reports/figures/audit_3_ctr_vs_margin_pareto.png`): Under $\text{score}(\alpha) = \alpha \cdot p_{\text{click\_proxy}} + (1 - \alpha) \cdot \text{norm}(p_{\text{click\_proxy}} \cdot \text{expected\_unit\_margin})$, shifting from pure CTR (`alpha=1.0`) to margin-weighted reranking (`alpha=0.0`–`0.8`) lifts expected gross margin proxy by `+16.94%` (`73.71` → `86.19`) at an `-11.00%` CTR proxy tradeoff (`0.000818` → `0.000728`). Crucially, our audit exposes a practical production calibration pitfall: because calibrated `p_click_proxy` sits near `~8e-4` while `norm(EV)` spans `[0, 1]`, the normalized margin term dominates for all `alpha <= 0.8`. In production, normalize **both** `p_click_proxy` and expected margin per visitor (or sweep fine-grained `alpha` around the calibrated CTR scale) to expose a smooth interior Pareto knee.

### 5. Transparent Price/Margin Proxy Disclosure & Online Validation Plan

- **Proxy Disclosure:** RetailRocket anonymizes item metadata outside `categoryid` and `available` and provides no wholesale COGS. Consequently, `price_proxy` is parsed from reverse-engineered numeric `property == '790'` (stripping the `'n'` prefix, with category-median then global-median fallback), and `margin_rate` (`0.18`-`0.42`) is an explicit deterministic scenario assumption yielding `expected_unit_margin = price_proxy * margin_rate`.
- **Production Validation Plan:** Before full rollout, substitute `margin_rate` with live ERP unit gross margin, log shadow scores alongside current production rankings, and run a visitor-stratified online A/B test (`cold_start` vs. `returning`) tracking click-through rate, add-to-cart rate, gross margin per session, and catalog Gini over a 14-day window.

---

[Start Here](START_HERE.md) · [M0](docs/00_prerequisites_and_git_setup.md) · [M1](docs/01_data_acquisition_and_schema.md) · [M2](docs/02_funnel_and_cohort_analytics.md) · [M3](docs/03_two_stage_recommender_mlflow.md) · [M4](docs/04_business_tradeoff_audit.md) · [M5](docs/05_client_memo_and_portfolio_polish.md)
