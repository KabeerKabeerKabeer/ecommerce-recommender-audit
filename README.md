# ECommerce-Recommender-Audit

[![CI](https://github.com/KabeerKabeerKabeer/ecommerce-recommender-audit/actions/workflows/ci.yml/badge.svg)](https://github.com/KabeerKabeerKabeer/ecommerce-recommender-audit/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Ruff](https://img.shields.io/badge/linter-ruff-261230.svg)
![Peak RSS](https://img.shields.io/badge/peak%20RSS-1.86%20GB%20CPU-brightgreen.svg)

Production-style **two-stage e-commerce recommender** (chunked sparse time-decayed co-visitation + BM25 `TruncatedSVD` -> LightGBM `LambdaRank`, tracked in MLflow) paired with an **executive business tradeoff audit** over the RetailRocket dataset (`2.76M` behavioral events, `20.28M` item-property rows, `466,868` catalog SKUs).

Designed to run end-to-end on a 4-core CPU laptop inside a strict **`<= 2.5 GB` peak RSS** budget via out-of-core DuckDB streaming, compressed Parquet schemas, sparse CSR matrix operations, and `float32`/`int8` downcasting.

**Documentation:** [System Architecture](docs/architecture.md) · [Methodology & Proxy Assumptions](docs/methodology_and_assumptions.md)

---

## Architecture Overview

```text
+-----------------------------------+     +----------------------------------------+
| DuckDB Out-of-Core Parquet ETL    | --> | DuckDB SQL Funnel, Pareto & Cohorts    |
| - 2.76M events -> UTC Parquet     |     | - view -> addtocart -> transaction     |
| - 20.28M props -> 466K SKUs       |     | - Exact SKU Gini & dead-stock audit    |
| - Cycle-safe category roots       |     | - 30-min session & cold-start cohorts  |
+-----------------------------------+     +----------------------------------------+
                                                            |
                                                            v
+-----------------------------------+     +----------------------------------------+
| Three-Part Commercial Audit       | <-- | Two-Stage Recommender + MLflow         |
| 1. Popularity vs Active Discovery |     | - 4-window anti-leakage temporal split |
| 2. Cold-Start vs Returning Users  |     | - Stage 1: Co-visitation + BM25 SVD    |
| 3. Scale-Normalized CTR vs Margin |     | - Stage 2: LGBMRanker + latency bench  |
+-----------------------------------+     +----------------------------------------+
```

### Repository Layout

```text
├── .github/workflows/ci.yml            # Automated Ruff lint + Pytest CI on push/PR
├── docs/
│   ├── architecture.md                 # System architecture, 4-window split & RAM budget
│   └── methodology_and_assumptions.md  # Price/margin proxy disclosures & A/B rollout plan
├── sql/funnel_and_cohorts.sql          # Parameterized DuckDB analytical SQL & sessionization
├── src/
│   ├── data/{acquire,prepare}.py       # Kaggle acquisition + DuckDB streaming Parquet ETL
│   ├── analytics/funnel_cohorts.py     # Funnel, SKU Gini/Pareto, and cohort analytics
│   ├── recommender/                    # Temporal split, Stage 1 retrievers, features, LGBMRanker
│   └── audit/tradeoff_audit.py         # Popularity/Discovery, Cold/Returning & CTR/Margin audits
├── tests/test_pipeline_smoke.py        # 7 end-to-end synthetic tests (ETL, SQL, ML, audits)
└── reports/                            # Tracked summary CSVs, metrics JSON & 6 figures
```

### Quickstart

```bash
uv sync --group dev
uv run ruff check .
uv run pytest -v
```

To reproduce the full RetailRocket run (requires Kaggle credentials in `~/.kaggle/`):

```bash
cp .env.example .env
uv run python -m src.data.acquire --download --strict-counts
uv run python -m src.data.prepare
uv run python -m src.analytics.funnel_cohorts
uv run python -m src.recommender.ranker
uv run python -m src.audit.tradeoff_audit
uv run mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

---

## Executive Client Recommendation Memo

**To:** Head of Product, Merchandising & Growth Engineering  
**From:** Kabeer Ali — Applied ML & Recommender Systems Engineer  
**Subject:** Balancing Click Engagement, Long-Tail Catalog Discovery, and Expected Gross Margin on E-Commerce Traffic

### 1. Executive Framing

Single-objective e-commerce recommenders optimized solely for raw CTR or global popularity fail commercially in three ways: (1) **catalog concentration**, where head SKUs monopolize impressions while long-tail inventory stagnates; (2) **cold-start collapse** across the `71.2%` of visitors who arrive with `<= 1` prior interaction; and (3) **margin erosion** when high-click, low-margin items crowd out profitable alternatives with comparable engagement probability.

This evaluation pairs a leakage-free two-stage recommender with three quantitative commercial audits to give product and merchandising teams an actionable operating policy.

### 2. Baseline Funnel, Long-Tail Skew & Cold-Start Diagnostics

Across the complete 4.5-month RetailRocket behavioral log (`2,756,101` events across `1,407,580` unique visitors and `466,868` catalog/event SKUs), `96.67%` of events are views (`2,664,312`), `2.52%` add-to-cart (`69,332`), and `0.81%` transactions (`22,457`).

#### Funnel Conversion Summary

| Slice | Views | Add-to-Cart | Transactions | Event View->Cart | Event Cart->Buy | Visitor View->Buy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Overall (`all`)** | 2,664,312 | 69,332 | 22,457 | 2.60% | 32.39% | 0.83% |
| Root Category `140` | 696,282 | 21,023 | 7,563 | 3.02% | 35.97% | 1.18% |
| Root Category `1600` | 327,274 | 9,625 | 2,742 | 2.94% | 28.49% | 1.05% |
| Root Category `1532` | 324,378 | 8,296 | 2,823 | 2.56% | 34.03% | 0.80% |
| Root Category `1482` | 271,113 | 8,940 | 2,174 | 3.30% | 24.32% | 0.90% |
| Root Category `-1` | 254,277 | 833 | 475 | 0.33% | 57.02% | 0.11% |

*Full `185`-row daily, weekly, and category-level breakdown in [`reports/funnel_summary.csv`](reports/funnel_summary.csv).*

![Funnel Conversion Drop-Off](reports/figures/funnel_conversion_dropoff.png)

#### Long-Tail SKU Concentration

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

#### Visitor Frequency & Cold-Start Share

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

### 3. Two-Stage Recommender Benchmark, Interpretability & Latency

Stage 1 avoids a `~696 GB` dense `417K x 417K` item-similarity matrix by combining chunked `float32` CSR time-decayed co-visitation (`top 50` neighbors/item), BM25-weighted `TruncatedSVD(64)`, and availability-filtered popularity via Reciprocal Rank Fusion (`60` candidates/visitor). Stage 2 trains `LGBMRanker(objective="lambdarank", label_gain=[0, 1, 3, 7])` over `21` leakage-free features on a 4-window chronological split (`1,929,270` train / `413,415` val / `413,416` test events), with all 4 benchmark models logged side-by-side in MLflow (`sqlite:///mlflow.db`).

| Model | NDCG@5 | NDCG@10 | Recall@10 | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| `popularity_baseline` | 0.0027 | 0.0035 | 0.0063 | 0.0032 |
| `covisitation_only` | 0.0035 | 0.0047 | 0.0085 | 0.0044 |
| `svd_bm25_only` | 0.0020 | 0.0026 | 0.0045 | 0.0025 |
| `lgbm_lambdarank` | 0.0070 | 0.0081 | 0.0114 | 0.0084 |

- **Stage 1 Retrieval Recall (Validation):** Co-Visitation@50 = `0.77%` · BM25+SVD@50 = `0.24%` · Union@100 = `2.78%`
- **Segment Lift (`LGBMRanker` Full-Truth NDCG@10):** Cold-Start (`<=1` event) = `0.0035` · Returning (`>=2` events) = `0.1010` (`+132%` overall NDCG@10 lift over popularity)
- **Resource & Serving Profile (Intel i7-10510U, 4 threads, CPU-only):** Peak RSS = **`1908.17 MB`** (`<= 2,560 MB` cap) · Stage 2 single-query scoring latency (`60` candidates, `500`-query benchmark): **`p50 = 0.152 ms`**, **`p95 = 0.230 ms`**, **`p99 = 0.375 ms`**

![Stage 2 LGBMRanker Feature Importance](reports/figures/feature_importance.png)

### 4. Business Tradeoff Audits & Deployment Recommendations

#### Audit 1 — Popularity Bias vs. Active-Catalog Discovery (@10)

| Ranker | Gini@10 (Full Catalog) | Catalog Coverage@10 | Active-Catalog Bottom-80% Tail Share@10 | Mean Item Train Views@10 |
| --- | ---: | ---: | ---: | ---: |
| `pop_score` | 1.0000 | 0.021% | 0.00% | 1,032.9 |
| `covis_score` | 0.9983 | 3.114% | 4.06% | 733.5 |
| `lgbm_score` | 0.9987 | 2.694% | 3.30% | 771.3 |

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

#### Audit 3 — Scale-Normalized CTR vs. Expected Gross Margin Pareto Frontier (@10)

| Weight (`alpha`) | Expected CTR Proxy@10 | Expected Gross Margin@10 (Proxy Units) | NDCG@10 | Margin Delta vs `alpha=1.0` | CTR Delta vs `alpha=1.0` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `alpha=0.0` | 0.000728 | 86.19 | 0.0066 | +16.94% | -11.00% |
| `alpha=0.2` | 0.000735 | 86.13 | 0.0073 | +16.85% | -10.15% |
| `alpha=0.4` | 0.000806 | 80.59 | 0.0087 | +9.33% | -1.47% |
| `alpha=0.5` | 0.000813 | 79.58 | 0.0091 | +7.96% | -0.61% |
| `alpha=0.6` | 0.000815 | 79.47 | 0.0093 | +7.81% | -0.37% |
| `alpha=0.8` | 0.000817 | 79.21 | 0.0095 | +7.47% | -0.12% |
| `alpha=1.0` | 0.000818 | 73.71 | 0.0096 | +0.00% | +0.00% |

![Audit 3: CTR Optimization vs. Expected Gross Margin Tradeoff](reports/figures/audit_3_ctr_vs_margin_pareto.png)

#### Recommended Production Policy

1. **Replace Popularity Carousels with Stage 2 `LGBMRanker`:** Expanding `Catalog Coverage@10` by **128x** (`0.021%` -> `2.694%`), lifting active-catalog tail discovery from `0.00%` to `3.30%`, and reducing head-item over-exposure by `25.3%` (`1,032.9` -> `771.3` mean train views) while more than doubling overall `NDCG@10`.
2. **Route Cold-Start Traffic Explicitly (`is_cold_start_user == 1`):** On returning visitors (`>=2` events), `LGBMRanker` reaches `NDCG@10 = 0.1188` and `HitRate@10 = 0.1656` (**12.4x** popularity NDCG@10). On cold-start visitors (`<=1` event), collaborative retrievers underperform popularity (`0.0023`–`0.0028` vs. `0.0040`), so cold-start traffic should route to availability-filtered popularity + category-diverse fallbacks until a second in-session event arrives.
3. **Operate on the Margin-Aware Pareto Knee (`alpha = 0.5–0.6`):** Using per-visitor scale-normalized reranking (`alpha * norm(p_click) + (1 - alpha) * norm(p_click * expected_unit_margin)`), operating at **`alpha = 0.5`** captures **`+7.96%` expected gross margin** (`73.71` -> `79.58` proxy units) for only a **`-0.61%` CTR proxy cost** (`0.000818` -> `0.000813`) while preserving `95.3%` of pure-CTR `NDCG@10` (`0.0091` vs. `0.0096`).

### 5. Proxy Disclosure & Online Validation Plan

- **Price & Margin Proxy:** RetailRocket omits wholesale COGS; `price_proxy` is extracted from numeric `property == '790'` with hierarchical median fallback, and `margin_rate` (`0.18`–`0.42`) is an explicit scenario assumption (see [docs/methodology_and_assumptions.md](docs/methodology_and_assumptions.md)).
- **Online Rollout:** Swap `margin_rate` with ERP contribution margin, validate real-time latency in 7-day shadow mode, and run a 14-day visitor-stratified A/B test (`cold_start` vs. `returning`) tracking CTR, add-to-cart rate, gross margin per session, and catalog Gini@10.
