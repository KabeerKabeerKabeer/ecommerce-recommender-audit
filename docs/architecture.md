# System Architecture & Engineering Design

## 1. End-to-End Pipeline

```text
RetailRocket Raw CSVs (1.0 GB)
  ├─ events.csv (2.76M rows)
  ├─ item_properties_part1/2.csv (20.28M rows)
  └─ category_tree.csv (1,669 rows)
          │
          ▼  [src/data/prepare.py — DuckDB out-of-core ETL, 1400MB cap]
Compressed Parquet Store (47.1 MB zstd)
  ├─ events.parquet          (timestamp[ms, tz=UTC], visitorid, event, itemid)
  ├─ category_tree.parquet   (cycle-safe deterministic root_categoryid)
  └─ items_enriched.parquet  (466,868 SKUs; price_proxy, price_tier, margin_rate)
          │
          ├──▶ [sql/funnel_and_cohorts.sql + src/analytics/funnel_cohorts.py]
          │      Funnel drop-off, exact SKU Gini/Pareto, 30-min session cohorts
          │
          ▼  [src/recommender/split.py — 4-window chronological split]
Stage 1 Candidate Generation [src/recommender/candidates.py]
  ├─ Popularity fallback (availability-prioritized, log-decayed)
  ├─ Chunked sparse time-decayed co-visitation (C = R^T R, top-50 neighbors/item)
  └─ BM25-weighted TruncatedSVD (64 latent factors, 250-user scoring batches)
  └─ Reciprocal Rank Fusion → bounded 60-item candidate pool per visitor
          │
          ▼  [src/recommender/features.py — 21 leakage-free float32/int8 features]
Stage 2 Learning-to-Rank [src/recommender/ranker.py]
  ├─ LightGBM LGBMRanker (objective="lambdarank", label_gain=[0, 1, 3, 7])
  ├─ Platt logistic calibration (validation → test p_click_proxy)
  ├─ Multi-run MLflow comparison (sqlite:///mlflow.db) + latency benchmark
  └─ data/processed/test_predictions.parquet (13-column audit contract)
          │
          ▼  [src/audit/tradeoff_audit.py]
Three-Part Executive Tradeoff Audit
  1. Popularity Bias vs. Active-Catalog Discovery (Gini, Coverage, Tail Share)
  2. Cold-Start (<=1 event) vs. Returning (>=2 events) Stratified Ranking
  3. Scale-Normalized CTR vs. Expected Gross Margin Pareto Frontier
```

## 2. Leakage-Free 4-Window Temporal Split

Training Stage 1 retrievers and Stage 2 `LGBMRanker` on the same historical slice causes severe target leakage (the ranker overfits to Stage 1 scores memorized on training targets). We partition chronological events at timestamp quantiles `[0.56, 0.70, 0.85]`:

| Window | History Cut | Target Labels | Role |
|---|---|---|---|
| **Ranker Train** | `[0%, 56%)` | `[56%, 70%)` | Fit Stage 1 on history; score targets to train `LGBMRanker` |
| **Validation** | `[0%, 70%)` | `[70%, 85%)` | Measure Stage 1 Recall@50/100; early-stop `LGBMRanker`; fit Platt calibrator |
| **Test** | `[0%, 85%)` | `[85%, 100%]` | Final out-of-time evaluation, latency benchmark, and commercial audit |

## 3. CPU-Only Memory Engineering (`<= 2.5 GB` Peak RSS)

A naive dense item-item similarity matrix over `~417K` items requires ~`696 GB` of RAM (`float32`). Every stage enforces strict memory ceilings so the full pipeline runs reproducibly on a 4-core CPU laptop:

- **ETL (`src/data/prepare.py`):** DuckDB executes `SET memory_limit='1400MB'; SET threads=4; SET preserve_insertion_order=false;` and streams `events.csv` in `250,000`-row PyArrow batches while filtering `20.28M` property rows down to `('categoryid', 'available', '790')` inside SQL.
- **Sparse Co-Visitation (`src/recommender/candidates.py`):** Caps per-user history to top `50` weighted items, computes `R[:, start:end].T @ R` in `20,000`-item chunks, and prunes each row to top `50` neighbors immediately.
- **Batched SVD Scoring:** Projects `250` visitors at a time against `float32` `TruncatedSVD(n_components=64)` item factors using `np.argpartition` instead of full sorts.
- **Downcast Features & Explicit GC:** Feature matrices use `float32`/`int32`/`int8`, contiguous `visitorid` groups are validated prior to `LGBMRanker.fit()`, and intermediate retrievers are freed between temporal windows (`gc.collect()`). Observed end-to-end peak RSS is `< 1.9 GB`.

## 4. Processed Data Contracts

| Artifact | Schema Highlights | Storage |
|---|---|---|
| `data/processed/events.parquet` | `timestamp_ms` (`int64`), `event_ts` (`timestamp[ms, tz=UTC]`), `visitorid` (`int64`), `event` (`string`), `itemid` (`int64`), `transactionid` (`int64?`) | Gitignored (zstd) |
| `data/processed/category_tree.parquet` | `categoryid` (`int64`), `parentid` (`int64?`), `root_categoryid` (`int64`, cycle-safe) | Gitignored (zstd) |
| `data/processed/items_enriched.parquet` | `itemid`, `categoryid`, `root_categoryid`, `available` (`int8`), `price_proxy` (`float32`), `price_tier` (`string`), `margin_rate` (`float32`), `expected_unit_margin` (`float32`) | Gitignored (zstd) |
| `data/processed/test_predictions.parquet` | 13-column audit table (`visitorid`, `itemid`, `label`, `is_cold_start_user`, 4 model scores, `p_click_proxy`, commercial fields, `item_train_views`) | Gitignored (snappy) |
