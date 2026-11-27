[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 01 Data Acquisition & Schema](01_data_acquisition_and_schema.md) | [03 Two-Stage Recommender & MLflow →](03_two_stage_recommender_mlflow.md)

# Milestone 2 — Funnel & Cohort Analytics (DuckDB SQL + Pandas)

> **Project:** Two-Stage E-Commerce Recommender & Business Tradeoff Audit (`ECommerce-Recommender-Audit`)  
> **Milestone:** M2 (DuckDB Analytical SQL, SKU Pareto/Gini Skew, Visitor Cold-Start Cohorts & 300 DPI Figures)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware/RAM Budget:** Windows 11 · Intel Core i7-10510U (4C/8T, CPU-only) · 15.8 GB RAM (`1400MB` DuckDB cap + `<= 600 MB` Python RSS)  
> **Outputs:** `sql/funnel_and_cohorts.sql`, `src/analytics/{__init__,funnel_cohorts}.py`, `reports/{funnel_summary,sku_pareto_summary,cohort_cold_start_summary}.csv`, `reports/figures/{funnel_conversion_dropoff,sku_long_tail_pareto}.png`

---

## Goal & Milestone 2 Checklist

**Goal:** Quantify RetailRocket's commercial funnel (`view -> addtocart -> transaction`), long-tail SKU concentration (Pareto 80/20, exact Gini, dead-stock share), and visitor frequency/sessionization cohorts (`1`, `2-5`, `6-20`, `21+` events and cold-start share) directly over the Milestone 1 Parquet tables using in-process DuckDB SQL and Pandas, exporting three tracked summary CSVs and two 300 DPI publication-grade Matplotlib/Seaborn figures.

- [ ] Verify Milestone 1 Parquet outputs (`events.parquet`, `items_enriched.parquet`, `category_tree.parquet`) exist and are non-empty.
- [ ] Create `sql/funnel_and_cohorts.sql` containing all parameterized DuckDB CTE and window-function analytics queries.
- [ ] Create `src/analytics/__init__.py` and `src/analytics/funnel_cohorts.py` in UTF-8 without BOM.
- [ ] Run `uv run python -m src.analytics.funnel_cohorts` and confirm all 3 CSVs and 2 PNGs pass schema, bounds, and file-size assertions.
- [ ] Run `uv run ruff check src/analytics` with zero lint violations.
- [ ] Verify `.gitignore` tracks `sql/`, `src/`, `reports/*.csv`, and `reports/figures/*.png` while ignoring `data/`, then commit and push Milestone 2 to GitHub (`origin/main`).

---

## Prerequisites & Engine Rationale (Complete Before Any Execution)

### 1. Verify Milestone 1 Parquet Outputs on Disk

Confirm all three Milestone 1 Parquet artifacts exist before running Milestone 2 analytics, and ensure the `sql`, `src\analytics`, and `reports\figures` directories exist:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
foreach ($p in @("data\processed\events.parquet", "data\processed\items_enriched.parquet", "data\processed\category_tree.parquet")) {
    if (-not (Test-Path $p)) { throw "Missing Milestone 1 Parquet file: $p. Run docs/01 first." }
}
New-Item -ItemType Directory -Force -Path "sql", "src\analytics", "reports\figures" | Out-Null
Get-ChildItem "data\processed\*.parquet" | Select-Object Name, @{Name="SizeMB";Expression={[math]::Round($_.Length / 1MB, 2)}}
```

### 2. Why DuckDB Instead of PostgreSQL on This Windows 11 Host

Both **`psql` (PostgreSQL)** and **Docker** are **not preinstalled** on this Windows 11 laptop. Installing and administering a standalone PostgreSQL server requires running a background Windows service, configuring port `5432` and `pg_hba.conf`, and importing millions of CSV/Parquet rows into heap tables before running a single query.

**DuckDB** solves this cleanly inside the existing `uv` virtual environment (`duckdb>=1.2.0`) with zero external services:
- **Direct Parquet pushdown:** Queries `data/processed/*.parquet` directly via `read_parquet('data/processed/*.parquet')` with projection and filter pushdown.
- **Explicit RAM control:** `SET memory_limit = '1400MB'; SET threads = 4;` keeps peak SQL memory well below the `<= 1.5 GB` cap on an Intel Core i7-10510U (4C/8T, 15.8 GB RAM).
- **Full analytical SQL:** Supports ANSI Common Table Expressions (CTEs), `LAG(timestamp_ms) OVER (PARTITION BY visitorid ORDER BY timestamp_ms, itemid, event)` sessionization windows, `FILTER (WHERE condition)`, `FULL OUTER JOIN`, and `NULLIF(denominator, 0)` zero-division guards.
- **Seamless Python integration:** Returns compact aggregated DataFrames directly to Pandas, PyArrow, NumPy, Matplotlib (`Agg` headless backend), and Seaborn.

---

## Output Specifications & Analytical Definitions

1. **Funnel Conversion Drop-Off (`reports/funnel_summary.csv`):**
   - Slices: `overall`, `daily` (UTC calendar date), `weekly` (UTC week start), and `root_category` (`root_categoryid`).
   - Metrics: both **event-level** (`addtocarts / views`, `transactions / addtocarts`, `transactions / views`) and **visitor-level** (`cart_visitors / view_visitors`, `buyer_visitors / cart_visitors`, `buyer_visitors / view_visitors`) rates with `NULLIF(denominator, 0)` guards.
   - *Capture-window boundary note:* RetailRocket spans ~4.5 months, so a small fraction of `addtocart` or `transaction` events occur on items/days whose prior `view` happened before the capture window; sparse daily or long-tail category slices can therefore exhibit `transactions > addtocarts` or `visitor_view_to_cart_rate > 1.0`.
2. **Long-Tail SKU Skew & Dead-Stock Accounting (`reports/sku_pareto_summary.csv`):**
   - Evaluates three explicit SKU universes via `FULL OUTER JOIN` between `items_enriched.parquet` and aggregated `events.parquet`: `full_catalog`, `available_catalog`, and `active_event_skus`.
   - Exports `total_skus`, `nonzero_skus`, `zero_skus`, `zero_sku_share` (dead-stock / zero-purchase / zero-event share), `exact_gini` (`gini_coefficient` in `[0, 1]`), `sku_share_for_80pct_volume` (Pareto 80/20 concentration), and `top_1pct_sku_volume_share`, `top_5pct_sku_volume_share`, `top_20pct_sku_volume_share`.
3. **Visitor Frequency & Cold-Start Cohorts (`reports/cohort_cold_start_summary.csv`):**
   - Groups visitors along three breakdowns: `frequency_cohort` (`1`, `2-5`, `6-20`, `21+` events), `cold_start_split` (`cold_start (<=1)` vs `returning (2+)`), and `session_cohort` (`single_session (1)` vs `repeat_session (2+)` using a 30-minute / `1,800,000 ms` inactivity timeout via `LAG(timestamp_ms)`).
4. **300 DPI Diagnostic Figures (`reports/figures/`):**
   - `reports/figures/funnel_conversion_dropoff.png` (overall log-scale funnel + weekly UTC visitor conversion trend)
   - `reports/figures/sku_long_tail_pareto.png` (active-SKU Pareto Lorenz curve + frequency cohort conversion rates)

---

## Step-by-Step Implementation (UTF-8 Without BOM)

### Step 1 — Create `sql/funnel_and_cohorts.sql`

Storing all analytical SQL inside `sql/funnel_and_cohorts.sql` delimited by `-- === SETUP ===` and `-- === QUERY: <name> ===` keeps the SQL independently auditable while allowing `src/analytics/funnel_cohorts.py` to rebind `TEMP VIEW`s dynamically to any `--processed-dir`.

**Target file:** `sql/funnel_and_cohorts.sql`

```sql
-- === SETUP ===
SET memory_limit = '1400MB';
SET threads = 4;

CREATE OR REPLACE TEMP VIEW events AS
SELECT * FROM read_parquet('data/processed/events.parquet');

CREATE OR REPLACE TEMP VIEW items_enriched AS
SELECT * FROM read_parquet('data/processed/items_enriched.parquet');

CREATE OR REPLACE TEMP VIEW category_tree AS
SELECT * FROM read_parquet('data/processed/category_tree.parquet');

-- === QUERY: funnel_overall ===
SELECT
    'overall' AS slice_type,
    'all' AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events;

-- === QUERY: funnel_daily ===
SELECT
    'daily' AS slice_type,
    STRFTIME(DATE_TRUNC('day', event_ts AT TIME ZONE 'UTC'), '%Y-%m-%d') AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events
GROUP BY 2
ORDER BY 2 ASC;

-- === QUERY: funnel_weekly ===
SELECT
    'weekly' AS slice_type,
    STRFTIME(DATE_TRUNC('week', event_ts AT TIME ZONE 'UTC'), '%Y-%m-%d') AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events
GROUP BY 2
ORDER BY 2 ASC;

-- === QUERY: funnel_by_root_category ===
SELECT
    'root_category' AS slice_type,
    CAST(COALESCE(i.root_categoryid, -1) AS VARCHAR) AS slice_value,
    COUNT(*) FILTER (WHERE e.event = 'view') AS views,
    COUNT(*) FILTER (WHERE e.event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE e.event = 'transaction') AS transactions,
    COUNT(DISTINCT e.visitorid) AS unique_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view') AS view_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE e.event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events e
LEFT JOIN items_enriched i
    ON e.itemid = i.itemid
GROUP BY 2
ORDER BY views DESC, transactions DESC;

-- === QUERY: sku_distribution ===
WITH item_events AS (
    SELECT
        itemid,
        COUNT(*) AS total_events,
        COUNT(*) FILTER (WHERE event = 'view') AS view_count,
        COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocart_count,
        COUNT(*) FILTER (WHERE event = 'transaction') AS transaction_count
    FROM events
    GROUP BY itemid
)
SELECT
    COALESCE(i.itemid, e.itemid) AS itemid,
    CASE WHEN i.itemid IS NOT NULL THEN 1 ELSE 0 END AS in_items_enriched,
    COALESCE(i.available, CAST(-1 AS TINYINT)) AS available,
    COALESCE(i.root_categoryid, -1) AS root_categoryid,
    COALESCE(e.total_events, 0) AS total_events,
    COALESCE(e.view_count, 0) AS view_count,
    COALESCE(e.addtocart_count, 0) AS addtocart_count,
    COALESCE(e.transaction_count, 0) AS transaction_count
FROM items_enriched i
FULL OUTER JOIN item_events e
    ON i.itemid = e.itemid;

-- === QUERY: visitor_cohorts ===
WITH ordered_events AS (
    SELECT
        visitorid,
        timestamp_ms,
        event,
        LAG(timestamp_ms) OVER (
            PARTITION BY visitorid
            ORDER BY timestamp_ms, itemid, event
        ) AS prev_timestamp_ms
    FROM events
),
sessionized AS (
    SELECT
        visitorid,
        event,
        CASE
            WHEN prev_timestamp_ms IS NULL THEN 1
            WHEN (timestamp_ms - prev_timestamp_ms) > 1800000 THEN 1
            ELSE 0
        END AS is_new_session
    FROM ordered_events
),
visitor_stats AS (
    SELECT
        visitorid,
        COUNT(*) AS total_events,
        CAST(SUM(is_new_session) AS BIGINT) AS session_count,
        COUNT(*) FILTER (WHERE event = 'view') AS view_count,
        COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocart_count,
        COUNT(*) FILTER (WHERE event = 'transaction') AS transaction_count,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'view') > 0 THEN 1 ELSE 0 END AS has_view,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'addtocart') > 0 THEN 1 ELSE 0 END AS has_cart,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'transaction') > 0 THEN 1 ELSE 0 END
            AS has_transaction
    FROM sessionized
    GROUP BY visitorid
),
frequency_cohorts AS (
    SELECT
        'frequency_cohort' AS cohort_type,
        CASE
            WHEN total_events = 1 THEN '1'
            WHEN total_events BETWEEN 2 AND 5 THEN '2-5'
            WHEN total_events BETWEEN 6 AND 20 THEN '6-20'
            ELSE '21+'
        END AS cohort_label,
        CASE
            WHEN total_events = 1 THEN 1
            WHEN total_events BETWEEN 2 AND 5 THEN 2
            WHEN total_events BETWEEN 6 AND 20 THEN 3
            ELSE 4
        END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
cold_start_split AS (
    SELECT
        'cold_start_split' AS cohort_type,
        CASE
            WHEN total_events <= 1 THEN 'cold_start (<=1)'
            ELSE 'returning (2+)'
        END AS cohort_label,
        CASE WHEN total_events <= 1 THEN 1 ELSE 2 END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
session_cohorts AS (
    SELECT
        'session_cohort' AS cohort_type,
        CASE
            WHEN session_count = 1 THEN 'single_session (1)'
            ELSE 'repeat_session (2+)'
        END AS cohort_label,
        CASE WHEN session_count = 1 THEN 1 ELSE 2 END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
combined AS (
    SELECT * FROM frequency_cohorts
    UNION ALL
    SELECT * FROM cold_start_split
    UNION ALL
    SELECT * FROM session_cohorts
)
SELECT
    cohort_type,
    cohort_label,
    visitor_count,
    CAST(visitor_count AS DOUBLE)
        / NULLIF(SUM(visitor_count) OVER (PARTITION BY cohort_type), 0) AS visitor_share,
    total_events,
    CAST(total_events AS DOUBLE)
        / NULLIF(SUM(total_events) OVER (PARTITION BY cohort_type), 0) AS event_share,
    views,
    addtocarts,
    transactions,
    view_visitors,
    cart_visitors,
    converting_visitors,
    CAST(converting_visitors AS DOUBLE) / NULLIF(visitor_count, 0) AS visitor_conversion_rate,
    CAST(cart_visitors AS DOUBLE) / NULLIF(view_visitors, 0) AS visitor_view_to_cart_rate,
    CAST(converting_visitors AS DOUBLE) / NULLIF(view_visitors, 0) AS visitor_view_to_buy_rate,
    CAST(transactions AS DOUBLE) / NULLIF(views, 0) AS event_view_to_buy_rate,
    avg_events_per_visitor,
    avg_sessions_per_visitor
FROM combined
ORDER BY cohort_type, sort_order;
```

Write `sql/funnel_and_cohorts.sql` in UTF-8 without BOM via Windows PowerShell 5.1:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "sql\funnel_and_cohorts.sql"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
$sqlCode = @'
-- === SETUP ===
SET memory_limit = '1400MB';
SET threads = 4;

CREATE OR REPLACE TEMP VIEW events AS
SELECT * FROM read_parquet('data/processed/events.parquet');

CREATE OR REPLACE TEMP VIEW items_enriched AS
SELECT * FROM read_parquet('data/processed/items_enriched.parquet');

CREATE OR REPLACE TEMP VIEW category_tree AS
SELECT * FROM read_parquet('data/processed/category_tree.parquet');

-- === QUERY: funnel_overall ===
SELECT
    'overall' AS slice_type,
    'all' AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events;

-- === QUERY: funnel_daily ===
SELECT
    'daily' AS slice_type,
    STRFTIME(DATE_TRUNC('day', event_ts AT TIME ZONE 'UTC'), '%Y-%m-%d') AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events
GROUP BY 2
ORDER BY 2 ASC;

-- === QUERY: funnel_weekly ===
SELECT
    'weekly' AS slice_type,
    STRFTIME(DATE_TRUNC('week', event_ts AT TIME ZONE 'UTC'), '%Y-%m-%d') AS slice_value,
    COUNT(*) FILTER (WHERE event = 'view') AS views,
    COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE event = 'transaction') AS transactions,
    COUNT(DISTINCT visitorid) AS unique_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view') AS view_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT visitorid) FILTER (WHERE event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events
GROUP BY 2
ORDER BY 2 ASC;

-- === QUERY: funnel_by_root_category ===
SELECT
    'root_category' AS slice_type,
    CAST(COALESCE(i.root_categoryid, -1) AS VARCHAR) AS slice_value,
    COUNT(*) FILTER (WHERE e.event = 'view') AS views,
    COUNT(*) FILTER (WHERE e.event = 'addtocart') AS addtocarts,
    COUNT(*) FILTER (WHERE e.event = 'transaction') AS transactions,
    COUNT(DISTINCT e.visitorid) AS unique_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view') AS view_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart') AS cart_visitors,
    COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS buyer_visitors,
    CAST(COUNT(*) FILTER (WHERE e.event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'view'), 0) AS event_view_to_cart_rate,
    CAST(COUNT(*) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'addtocart'), 0) AS event_cart_to_buy_rate,
    CAST(COUNT(*) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(*) FILTER (WHERE e.event = 'view'), 0) AS event_view_to_buy_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view'), 0)
        AS visitor_view_to_cart_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'addtocart'), 0)
        AS visitor_cart_to_buy_rate,
    CAST(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'transaction') AS DOUBLE)
        / NULLIF(COUNT(DISTINCT e.visitorid) FILTER (WHERE e.event = 'view'), 0)
        AS visitor_view_to_buy_rate
FROM events e
LEFT JOIN items_enriched i
    ON e.itemid = i.itemid
GROUP BY 2
ORDER BY views DESC, transactions DESC;

-- === QUERY: sku_distribution ===
WITH item_events AS (
    SELECT
        itemid,
        COUNT(*) AS total_events,
        COUNT(*) FILTER (WHERE event = 'view') AS view_count,
        COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocart_count,
        COUNT(*) FILTER (WHERE event = 'transaction') AS transaction_count
    FROM events
    GROUP BY itemid
)
SELECT
    COALESCE(i.itemid, e.itemid) AS itemid,
    CASE WHEN i.itemid IS NOT NULL THEN 1 ELSE 0 END AS in_items_enriched,
    COALESCE(i.available, CAST(-1 AS TINYINT)) AS available,
    COALESCE(i.root_categoryid, -1) AS root_categoryid,
    COALESCE(e.total_events, 0) AS total_events,
    COALESCE(e.view_count, 0) AS view_count,
    COALESCE(e.addtocart_count, 0) AS addtocart_count,
    COALESCE(e.transaction_count, 0) AS transaction_count
FROM items_enriched i
FULL OUTER JOIN item_events e
    ON i.itemid = e.itemid;

-- === QUERY: visitor_cohorts ===
WITH ordered_events AS (
    SELECT
        visitorid,
        timestamp_ms,
        event,
        LAG(timestamp_ms) OVER (
            PARTITION BY visitorid
            ORDER BY timestamp_ms, itemid, event
        ) AS prev_timestamp_ms
    FROM events
),
sessionized AS (
    SELECT
        visitorid,
        event,
        CASE
            WHEN prev_timestamp_ms IS NULL THEN 1
            WHEN (timestamp_ms - prev_timestamp_ms) > 1800000 THEN 1
            ELSE 0
        END AS is_new_session
    FROM ordered_events
),
visitor_stats AS (
    SELECT
        visitorid,
        COUNT(*) AS total_events,
        CAST(SUM(is_new_session) AS BIGINT) AS session_count,
        COUNT(*) FILTER (WHERE event = 'view') AS view_count,
        COUNT(*) FILTER (WHERE event = 'addtocart') AS addtocart_count,
        COUNT(*) FILTER (WHERE event = 'transaction') AS transaction_count,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'view') > 0 THEN 1 ELSE 0 END AS has_view,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'addtocart') > 0 THEN 1 ELSE 0 END AS has_cart,
        CASE WHEN COUNT(*) FILTER (WHERE event = 'transaction') > 0 THEN 1 ELSE 0 END
            AS has_transaction
    FROM sessionized
    GROUP BY visitorid
),
frequency_cohorts AS (
    SELECT
        'frequency_cohort' AS cohort_type,
        CASE
            WHEN total_events = 1 THEN '1'
            WHEN total_events BETWEEN 2 AND 5 THEN '2-5'
            WHEN total_events BETWEEN 6 AND 20 THEN '6-20'
            ELSE '21+'
        END AS cohort_label,
        CASE
            WHEN total_events = 1 THEN 1
            WHEN total_events BETWEEN 2 AND 5 THEN 2
            WHEN total_events BETWEEN 6 AND 20 THEN 3
            ELSE 4
        END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
cold_start_split AS (
    SELECT
        'cold_start_split' AS cohort_type,
        CASE
            WHEN total_events <= 1 THEN 'cold_start (<=1)'
            ELSE 'returning (2+)'
        END AS cohort_label,
        CASE WHEN total_events <= 1 THEN 1 ELSE 2 END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
session_cohorts AS (
    SELECT
        'session_cohort' AS cohort_type,
        CASE
            WHEN session_count = 1 THEN 'single_session (1)'
            ELSE 'repeat_session (2+)'
        END AS cohort_label,
        CASE WHEN session_count = 1 THEN 1 ELSE 2 END AS sort_order,
        COUNT(*) AS visitor_count,
        CAST(SUM(total_events) AS BIGINT) AS total_events,
        CAST(SUM(view_count) AS BIGINT) AS views,
        CAST(SUM(addtocart_count) AS BIGINT) AS addtocarts,
        CAST(SUM(transaction_count) AS BIGINT) AS transactions,
        CAST(SUM(has_view) AS BIGINT) AS view_visitors,
        CAST(SUM(has_cart) AS BIGINT) AS cart_visitors,
        CAST(SUM(has_transaction) AS BIGINT) AS converting_visitors,
        AVG(CAST(total_events AS DOUBLE)) AS avg_events_per_visitor,
        AVG(CAST(session_count AS DOUBLE)) AS avg_sessions_per_visitor
    FROM visitor_stats
    GROUP BY 2, 3
),
combined AS (
    SELECT * FROM frequency_cohorts
    UNION ALL
    SELECT * FROM cold_start_split
    UNION ALL
    SELECT * FROM session_cohorts
)
SELECT
    cohort_type,
    cohort_label,
    visitor_count,
    CAST(visitor_count AS DOUBLE)
        / NULLIF(SUM(visitor_count) OVER (PARTITION BY cohort_type), 0) AS visitor_share,
    total_events,
    CAST(total_events AS DOUBLE)
        / NULLIF(SUM(total_events) OVER (PARTITION BY cohort_type), 0) AS event_share,
    views,
    addtocarts,
    transactions,
    view_visitors,
    cart_visitors,
    converting_visitors,
    CAST(converting_visitors AS DOUBLE) / NULLIF(visitor_count, 0) AS visitor_conversion_rate,
    CAST(cart_visitors AS DOUBLE) / NULLIF(view_visitors, 0) AS visitor_view_to_cart_rate,
    CAST(converting_visitors AS DOUBLE) / NULLIF(view_visitors, 0) AS visitor_view_to_buy_rate,
    CAST(transactions AS DOUBLE) / NULLIF(views, 0) AS event_view_to_buy_rate,
    avg_events_per_visitor,
    avg_sessions_per_visitor
FROM combined
ORDER BY cohort_type, sort_order;
'@
[System.IO.File]::WriteAllText($outPath, $sqlCode + "`n", [System.Text.UTF8Encoding]::new($false))
```

### Step 2 — Create `src/analytics/__init__.py` and `src/analytics/funnel_cohorts.py`

#### `src/analytics/__init__.py`

**Target file:** `src/analytics/__init__.py`

```python
"""Funnel, SKU long-tail Pareto, and visitor cohort analytics package."""

__all__ = ["funnel_cohorts"]
```

Write `src/analytics/__init__.py` in UTF-8 without BOM:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\analytics\__init__.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
$code = @'
"""Funnel, SKU long-tail Pareto, and visitor cohort analytics package."""

__all__ = ["funnel_cohorts"]
'@
[System.IO.File]::WriteAllText($outPath, $code + "`n", [System.Text.UTF8Encoding]::new($false))
```

#### `src/analytics/funnel_cohorts.py`

`src/analytics/funnel_cohorts.py` loads `.env` via `load_dotenv()` (`PROCESSED_DATA_DIR`, `REPORTS_DIR`, `N_THREADS`), executes all named DuckDB queries from `sql/funnel_and_cohorts.sql`, computes exact Gini and Pareto 80/20 concentration across all three SKU universes, exports the three CSVs, and renders both 300 DPI PNGs headlessly (`matplotlib.use("Agg")`).

**Target file:** `src/analytics/funnel_cohorts.py`

```python
"""Execute DuckDB funnel/cohort SQL, compute SKU Pareto/Gini metrics, and plot PNGs."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import seaborn as sns  # noqa: E402

QUERY_HEADER_RE = re.compile(r"^--\s*===\s*QUERY:\s*([A-Za-z0-9_]+)\s*===\s*$")
SETUP_HEADER_RE = re.compile(r"^--\s*===\s*SETUP\s*===\s*$")


def parse_named_queries(sql_path: Path) -> dict[str, str]:
    """Parse `-- === QUERY: <name> ===` blocks from a multi-query SQL file."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL specification not found: {sql_path}")

    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_path.read_text(encoding="utf-8").splitlines():
        if SETUP_HEADER_RE.match(line):
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = None
            buffer = []
            continue
        match = QUERY_HEADER_RE.match(line)
        if match:
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = match.group(1)
            buffer = []
            continue
        if current_name is not None:
            buffer.append(line)

    if current_name is not None:
        queries[current_name] = "\n".join(buffer).strip()

    if not queries:
        raise ValueError(f"No named queries found in {sql_path}")
    return queries


def exact_gini(values: np.ndarray) -> float:
    """Compute the exact Gini coefficient for non-negative values in O(n log n)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0):
        raise ValueError("Gini coefficient requires non-negative values.")
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(idx * arr_sorted))) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def compute_pareto_row(universe: str, metric: str, values: np.ndarray) -> dict[str, object]:
    """Compute Gini, Pareto 80/20 concentration, top-k% shares, and zero-activity share."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "universe": universe,
            "metric": metric,
            "total_skus": 0,
            "nonzero_skus": 0,
            "zero_skus": 0,
            "zero_sku_share": 0.0,
            "total_volume": 0,
            "gini_coefficient": 0.0,
            "sku_share_for_80pct_volume": 0.0,
            "top_1pct_sku_volume_share": 0.0,
            "top_5pct_sku_volume_share": 0.0,
            "top_20pct_sku_volume_share": 0.0,
        }

    nonzero_skus = int(np.count_nonzero(arr > 0))
    zero_skus = n - nonzero_skus
    total_volume = float(arr.sum())
    if total_volume <= 0.0:
        return {
            "universe": universe,
            "metric": metric,
            "total_skus": n,
            "nonzero_skus": nonzero_skus,
            "zero_skus": zero_skus,
            "zero_sku_share": float(zero_skus / n),
            "total_volume": 0,
            "gini_coefficient": 0.0,
            "sku_share_for_80pct_volume": 0.0,
            "top_1pct_sku_volume_share": 0.0,
            "top_5pct_sku_volume_share": 0.0,
            "top_20pct_sku_volume_share": 0.0,
        }

    desc = np.sort(arr)[::-1]
    cum_share = np.cumsum(desc) / total_volume
    k_80 = int(np.searchsorted(cum_share, 0.80, side="left")) + 1
    top_1_n = max(1, int(np.ceil(0.01 * n)))
    top_5_n = max(1, int(np.ceil(0.05 * n)))
    top_20_n = max(1, int(np.ceil(0.20 * n)))

    return {
        "universe": universe,
        "metric": metric,
        "total_skus": n,
        "nonzero_skus": nonzero_skus,
        "zero_skus": zero_skus,
        "zero_sku_share": float(zero_skus / n),
        "total_volume": int(round(total_volume)),
        "gini_coefficient": exact_gini(arr),
        "sku_share_for_80pct_volume": float(k_80 / n),
        "top_1pct_sku_volume_share": float(desc[:top_1_n].sum() / total_volume),
        "top_5pct_sku_volume_share": float(desc[:top_5_n].sum() / total_volume),
        "top_20pct_sku_volume_share": float(desc[:top_20_n].sum() / total_volume),
    }


def pareto_curve_points(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return downsampled (cum_sku_pct, cum_volume_pct) preserving the steep head."""
    arr = np.asarray(values, dtype=np.float64)
    total = float(arr.sum())
    if arr.size == 0 or total <= 0.0:
        return np.array([0.0, 100.0]), np.array([0.0, 100.0])

    desc = np.sort(arr)[::-1]
    n = desc.size
    cum_sku = np.concatenate(([0.0], np.arange(1, n + 1, dtype=np.float64) / n * 100.0))
    cum_vol = np.concatenate(([0.0], np.cumsum(desc) / total * 100.0))
    idx = np.unique(
        np.concatenate(
            [
                np.arange(0, min(n + 1, 100)),
                np.linspace(0, n, min(n + 1, 400), dtype=int),
            ]
        )
    )
    return cum_sku[idx], cum_vol[idx]


def plot_funnel_figure(funnel_df: pd.DataFrame, out_path: Path) -> None:
    """Save 2-panel funnel drop-off and weekly trend PNG at 300 DPI."""
    sns.set_theme(style="whitegrid", context="notebook")
    overall = funnel_df.loc[funnel_df["slice_type"] == "overall"].iloc[0]
    weekly = funnel_df.loc[funnel_df["slice_type"] == "weekly"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)

    stages = ["Views", "Add-to-Cart", "Transactions"]
    counts = [
        int(overall["views"]),
        int(overall["addtocarts"]),
        int(overall["transactions"]),
    ]
    colors = ["#2b5c8f", "#3a86a8", "#2a9d8f"]
    bars = ax1.bar(stages, counts, color=colors, width=0.55, edgecolor="#1d3557", linewidth=0.8)
    ax1.set_yscale("log")
    positive_counts = [c for c in counts if c > 0]
    min_c = min(positive_counts) if positive_counts else 1
    max_c = max(counts) if max(counts) > 0 else 1
    ax1.set_ylim(max(0.5, min_c * 0.4), max_c * 6.0)
    ax1.set_title("Overall Event Funnel & Stage Conversion", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Event Count (log scale)", fontsize=10.5)
    ax1.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}" if x >= 1 else "")
    )

    v2c = float(overall["event_view_to_cart_rate"] or 0.0) * 100.0
    c2b = float(overall["event_cart_to_buy_rate"] or 0.0) * 100.0
    v2b = float(overall["event_view_to_buy_rate"] or 0.0) * 100.0
    sub_labels = [
        f"{counts[0]:,}\n(100.0% baseline)",
        f"{counts[1]:,}\n({v2c:.2f}% of views)",
        f"{counts[2]:,}\n({c2b:.1f}% of carts\n{v2b:.2f}% of views)",
    ]
    for bar, lbl in zip(bars, sub_labels):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 1.0) * 1.22,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#1f2933",
        )

    ax2.set_title(
        "Weekly Visitor Funnel Conversion Trend (UTC)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Visitor Conversion Rate (%)", fontsize=10.5)
    ax2.set_xlabel("Week Start (UTC)", fontsize=10.5)

    if not weekly.empty:
        weekly["week_dt"] = pd.to_datetime(weekly["slice_value"])
        weekly = weekly.sort_values("week_dt")
        ax2.plot(
            weekly["week_dt"],
            weekly["visitor_view_to_cart_rate"].fillna(0.0) * 100.0,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color="#3a86a8",
            label="Visitor View -> Add-to-Cart (%)",
        )
        ax2.plot(
            weekly["week_dt"],
            weekly["visitor_view_to_buy_rate"].fillna(0.0) * 100.0,
            marker="s",
            linewidth=2.0,
            markersize=4.5,
            color="#2a9d8f",
            label="Visitor View -> Transaction (%)",
        )
        max_rate = max(
            float((weekly["visitor_view_to_cart_rate"].fillna(0.0) * 100.0).max()),
            float((weekly["visitor_view_to_buy_rate"].fillna(0.0) * 100.0).max()),
            0.5,
        )
        ax2.set_ylim(0.0, max_rate * 1.32)
        ax2.xaxis.set_major_locator(mticker.MaxNLocator(7))
        ax2.tick_params(axis="x", rotation=25)
        ax2.legend(loc="upper right", frameon=True, fontsize=9.2)
    else:
        ax2.text(
            0.5,
            0.5,
            "No weekly slices available",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#475569",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_and_cohort_figure(
    sku_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 2-panel SKU Pareto curve and visitor cohort conversion PNG at 300 DPI."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), constrained_layout=True)

    active = sku_df.loc[sku_df["total_events"] > 0]
    x_v, y_v = pareto_curve_points(active["view_count"].to_numpy())
    x_t, y_t = pareto_curve_points(active["transaction_count"].to_numpy())

    ax1.plot(x_v, y_v, linewidth=2.3, color="#2b5c8f", label="Active-SKU Views")
    ax1.plot(x_t, y_t, linewidth=2.3, color="#e76f51", label="Active-SKU Transactions")
    ax1.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        linewidth=1.2,
        color="#7f8c8d",
        label="Uniform Equality",
    )
    ax1.axhline(80.0, linestyle=":", linewidth=1.2, color="#264653", alpha=0.8)

    v_row = pareto_df.loc[
        (pareto_df["universe"] == "active_event_skus")
        & (pareto_df["metric"] == "view_count")
    ].iloc[0]
    t_row = pareto_df.loc[
        (pareto_df["universe"] == "active_event_skus")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]
    cat_dead = pareto_df.loc[
        (pareto_df["universe"] == "full_catalog")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]

    v80 = float(v_row["sku_share_for_80pct_volume"]) * 100.0
    ax1.axvline(v80, linestyle=":", linewidth=1.2, color="#2b5c8f", alpha=0.8)
    ax1.scatter([v80], [80.0], color="#2b5c8f", zorder=5, s=40)

    summary_box = (
        f"Active-SKU Gini (Views): {v_row['gini_coefficient']:.3f}\n"
        f"Active-SKU Gini (Txns):  {t_row['gini_coefficient']:.3f}\n"
        f"SKUs for 80% Views:      {v80:.1f}%\n"
        f"Catalog 0-Purchase SKUs: {cat_dead['zero_sku_share'] * 100.0:.1f}%"
    )
    ax1.text(
        0.97,
        0.04,
        summary_box,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.0,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8f9fa", "edgecolor": "#cbd5e1"},
    )
    ax1.set_title("SKU Long-Tail Pareto Concentration", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Cumulative Share of Active SKUs (Ranked High -> Low, %)", fontsize=10.5)
    ax1.set_ylabel("Cumulative Share of Volume (%)", fontsize=10.5)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 103)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.97, 0.30), frameon=True, fontsize=9.0)

    freq = cohort_df.loc[cohort_df["cohort_type"] == "frequency_cohort"].copy()
    order = ["1", "2-5", "6-20", "21+"]
    freq["cohort_label"] = pd.Categorical(freq["cohort_label"], categories=order, ordered=True)
    freq = freq.sort_values("cohort_label")

    x_pos = np.arange(len(freq))
    pop_pct = freq["visitor_share"].to_numpy() * 100.0
    conv_pct = freq["visitor_conversion_rate"].to_numpy() * 100.0
    bar_colors = ["#e76f51" if str(lbl) == "1" else "#457b9d" for lbl in freq["cohort_label"]]

    bars = ax2.bar(
        x_pos,
        pop_pct,
        width=0.52,
        color=bar_colors,
        alpha=0.88,
        label="Visitor Share (%)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        [
            "1 event\n(Cold-Start)" if str(lbl) == "1" else f"{lbl} events"
            for lbl in freq["cohort_label"]
        ]
    )
    ax2.set_ylabel("Share of Unique Visitors (%)", fontsize=10.5, color="#1d3557")
    ax2.set_ylim(0, max(float(pop_pct.max()) * 1.28, 10.0))
    ax2.set_title(
        "Visitor Frequency Cohorts & Conversion Rate",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    for bar, pct in zip(bars, pop_pct):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#1f2933",
        )

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(
        x_pos,
        conv_pct,
        color="#1b4332",
        marker="D",
        linewidth=2.2,
        markersize=6.5,
        label="Visitor Conversion Rate (%)",
    )
    ax2_r.set_ylabel("Visitor Conversion Rate (%)", fontsize=10.5, color="#1b4332")
    max_conv = max(float(conv_pct.max()), 1.0)
    ax2_r.set_ylim(0, max_conv * 1.38)

    for xp, cp in zip(x_pos, conv_pct):
        ax2_r.annotate(
            f"{cp:.2f}%",
            xy=(xp, cp),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1b4332",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "#95d5b2",
                "alpha": 0.9,
            },
        )

    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines_l + lines_r,
        labels_l + labels_r,
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=8.8,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analytics(
    processed_dir: Path = Path("data/processed"),
    reports_dir: Path = Path("reports"),
    sql_path: Path = Path("sql/funnel_and_cohorts.sql"),
    threads: int = 4,
) -> dict[str, Path]:
    """Execute DuckDB SQL queries, compute Pareto/Gini concentration, and save CSV/PNGs."""
    for name in ("events.parquet", "items_enriched.parquet", "category_tree.parquet"):
        req = processed_dir / name
        if not req.exists():
            raise FileNotFoundError(
                f"Missing required Parquet input: {req}. Run Milestone 1 first."
            )

    queries = parse_named_queries(sql_path)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET memory_limit = '1400MB';")
        con.execute(f"SET threads = {int(threads)};")
        for table_name in ("events", "items_enriched", "category_tree"):
            parquet_uri = (processed_dir / f"{table_name}.parquet").as_posix().replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {table_name} AS "
                f"SELECT * FROM read_parquet('{parquet_uri}');"
            )

        funnel_df = pd.concat(
            [
                con.execute(queries["funnel_overall"]).df(),
                con.execute(queries["funnel_daily"]).df(),
                con.execute(queries["funnel_weekly"]).df(),
                con.execute(queries["funnel_by_root_category"]).df(),
            ],
            ignore_index=True,
        )
        sku_df = con.execute(queries["sku_distribution"]).df()
        cohort_df = con.execute(queries["visitor_cohorts"]).df()
    finally:
        con.close()

    pareto_rows: list[dict[str, object]] = []
    full_cat = sku_df.loc[sku_df["in_items_enriched"] == 1]
    avail_cat = sku_df.loc[
        (sku_df["in_items_enriched"] == 1) & (sku_df["available"] == 1)
    ]
    active_skus = sku_df.loc[sku_df["total_events"] > 0]

    for metric in ("total_events", "view_count", "addtocart_count", "transaction_count"):
        pareto_rows.append(
            compute_pareto_row("full_catalog", metric, full_cat[metric].to_numpy())
        )
        pareto_rows.append(
            compute_pareto_row("active_event_skus", metric, active_skus[metric].to_numpy())
        )
    for metric in ("total_events", "transaction_count"):
        pareto_rows.append(
            compute_pareto_row("available_catalog", metric, avail_cat[metric].to_numpy())
        )
    pareto_df = pd.DataFrame(pareto_rows)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    funnel_csv = reports_dir / "funnel_summary.csv"
    pareto_csv = reports_dir / "sku_pareto_summary.csv"
    cohort_csv = reports_dir / "cohort_cold_start_summary.csv"
    funnel_png = figures_dir / "funnel_conversion_dropoff.png"
    pareto_png = figures_dir / "sku_long_tail_pareto.png"

    funnel_df.to_csv(funnel_csv, index=False)
    pareto_df.to_csv(pareto_csv, index=False)
    cohort_df.to_csv(cohort_csv, index=False)

    plot_funnel_figure(funnel_df, funnel_png)
    plot_pareto_and_cohort_figure(sku_df, pareto_df, cohort_df, pareto_png)

    overall = funnel_df.loc[funnel_df["slice_type"] == "overall"].iloc[0]
    cold = cohort_df.loc[
        (cohort_df["cohort_type"] == "cold_start_split")
        & (cohort_df["cohort_label"] == "cold_start (<=1)")
    ].iloc[0]
    cat_dead = pareto_df.loc[
        (pareto_df["universe"] == "full_catalog")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]
    print(
        f"[OK] Funnel overall: views={int(overall['views']):,}, "
        f"addtocarts={int(overall['addtocarts']):,}, "
        f"transactions={int(overall['transactions']):,}"
    )
    print(
        f"[OK] Cold-start share (<=1 event): {float(cold['visitor_share']) * 100.0:.2f}% "
        f"({int(cold['visitor_count']):,} visitors)"
    )
    print(
        f"[OK] Full-catalog 0-purchase SKUs: {float(cat_dead['zero_sku_share']) * 100.0:.2f}% "
        f"({int(cat_dead['zero_skus']):,} / {int(cat_dead['total_skus']):,})"
    )

    return {
        "funnel_csv": funnel_csv,
        "pareto_csv": pareto_csv,
        "cohort_csv": cohort_csv,
        "funnel_png": funnel_png,
        "pareto_png": pareto_png,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RetailRocket funnel and cohort analytics.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
        help="Directory holding Milestone 1 Parquet files (default: PROCESSED_DATA_DIR).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path(os.getenv("REPORTS_DIR", "reports")),
        help="Output directory for CSV reports and PNG figures (default: REPORTS_DIR).",
    )
    parser.add_argument(
        "--sql-path",
        type=Path,
        default=Path("sql/funnel_and_cohorts.sql"),
        help="Path to named DuckDB analytics SQL file.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.getenv("N_THREADS", "4")),
        help="DuckDB worker threads (default: N_THREADS or 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    run_analytics(
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        sql_path=args.sql_path,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Write `src/analytics/funnel_cohorts.py` in UTF-8 without BOM via Windows PowerShell 5.1:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\analytics\funnel_cohorts.py"
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outPath) | Out-Null
$code = @'
"""Execute DuckDB funnel/cohort SQL, compute SKU Pareto/Gini metrics, and plot PNGs."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import duckdb
import matplotlib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import seaborn as sns  # noqa: E402

QUERY_HEADER_RE = re.compile(r"^--\s*===\s*QUERY:\s*([A-Za-z0-9_]+)\s*===\s*$")
SETUP_HEADER_RE = re.compile(r"^--\s*===\s*SETUP\s*===\s*$")


def parse_named_queries(sql_path: Path) -> dict[str, str]:
    """Parse `-- === QUERY: <name> ===` blocks from a multi-query SQL file."""
    if not sql_path.exists():
        raise FileNotFoundError(f"SQL specification not found: {sql_path}")

    queries: dict[str, str] = {}
    current_name: str | None = None
    buffer: list[str] = []

    for line in sql_path.read_text(encoding="utf-8").splitlines():
        if SETUP_HEADER_RE.match(line):
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = None
            buffer = []
            continue
        match = QUERY_HEADER_RE.match(line)
        if match:
            if current_name is not None:
                queries[current_name] = "\n".join(buffer).strip()
            current_name = match.group(1)
            buffer = []
            continue
        if current_name is not None:
            buffer.append(line)

    if current_name is not None:
        queries[current_name] = "\n".join(buffer).strip()

    if not queries:
        raise ValueError(f"No named queries found in {sql_path}")
    return queries


def exact_gini(values: np.ndarray) -> float:
    """Compute the exact Gini coefficient for non-negative values in O(n log n)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0):
        raise ValueError("Gini coefficient requires non-negative values.")
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    gini = (2.0 * float(np.sum(idx * arr_sorted))) / (n * total) - (n + 1.0) / n
    return float(max(0.0, min(1.0, gini)))


def compute_pareto_row(universe: str, metric: str, values: np.ndarray) -> dict[str, object]:
    """Compute Gini, Pareto 80/20 concentration, top-k% shares, and zero-activity share."""
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        return {
            "universe": universe,
            "metric": metric,
            "total_skus": 0,
            "nonzero_skus": 0,
            "zero_skus": 0,
            "zero_sku_share": 0.0,
            "total_volume": 0,
            "gini_coefficient": 0.0,
            "sku_share_for_80pct_volume": 0.0,
            "top_1pct_sku_volume_share": 0.0,
            "top_5pct_sku_volume_share": 0.0,
            "top_20pct_sku_volume_share": 0.0,
        }

    nonzero_skus = int(np.count_nonzero(arr > 0))
    zero_skus = n - nonzero_skus
    total_volume = float(arr.sum())
    if total_volume <= 0.0:
        return {
            "universe": universe,
            "metric": metric,
            "total_skus": n,
            "nonzero_skus": nonzero_skus,
            "zero_skus": zero_skus,
            "zero_sku_share": float(zero_skus / n),
            "total_volume": 0,
            "gini_coefficient": 0.0,
            "sku_share_for_80pct_volume": 0.0,
            "top_1pct_sku_volume_share": 0.0,
            "top_5pct_sku_volume_share": 0.0,
            "top_20pct_sku_volume_share": 0.0,
        }

    desc = np.sort(arr)[::-1]
    cum_share = np.cumsum(desc) / total_volume
    k_80 = int(np.searchsorted(cum_share, 0.80, side="left")) + 1
    top_1_n = max(1, int(np.ceil(0.01 * n)))
    top_5_n = max(1, int(np.ceil(0.05 * n)))
    top_20_n = max(1, int(np.ceil(0.20 * n)))

    return {
        "universe": universe,
        "metric": metric,
        "total_skus": n,
        "nonzero_skus": nonzero_skus,
        "zero_skus": zero_skus,
        "zero_sku_share": float(zero_skus / n),
        "total_volume": int(round(total_volume)),
        "gini_coefficient": exact_gini(arr),
        "sku_share_for_80pct_volume": float(k_80 / n),
        "top_1pct_sku_volume_share": float(desc[:top_1_n].sum() / total_volume),
        "top_5pct_sku_volume_share": float(desc[:top_5_n].sum() / total_volume),
        "top_20pct_sku_volume_share": float(desc[:top_20_n].sum() / total_volume),
    }


def pareto_curve_points(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return downsampled (cum_sku_pct, cum_volume_pct) preserving the steep head."""
    arr = np.asarray(values, dtype=np.float64)
    total = float(arr.sum())
    if arr.size == 0 or total <= 0.0:
        return np.array([0.0, 100.0]), np.array([0.0, 100.0])

    desc = np.sort(arr)[::-1]
    n = desc.size
    cum_sku = np.concatenate(([0.0], np.arange(1, n + 1, dtype=np.float64) / n * 100.0))
    cum_vol = np.concatenate(([0.0], np.cumsum(desc) / total * 100.0))
    idx = np.unique(
        np.concatenate(
            [
                np.arange(0, min(n + 1, 100)),
                np.linspace(0, n, min(n + 1, 400), dtype=int),
            ]
        )
    )
    return cum_sku[idx], cum_vol[idx]


def plot_funnel_figure(funnel_df: pd.DataFrame, out_path: Path) -> None:
    """Save 2-panel funnel drop-off and weekly trend PNG at 300 DPI."""
    sns.set_theme(style="whitegrid", context="notebook")
    overall = funnel_df.loc[funnel_df["slice_type"] == "overall"].iloc[0]
    weekly = funnel_df.loc[funnel_df["slice_type"] == "weekly"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8), constrained_layout=True)

    stages = ["Views", "Add-to-Cart", "Transactions"]
    counts = [
        int(overall["views"]),
        int(overall["addtocarts"]),
        int(overall["transactions"]),
    ]
    colors = ["#2b5c8f", "#3a86a8", "#2a9d8f"]
    bars = ax1.bar(stages, counts, color=colors, width=0.55, edgecolor="#1d3557", linewidth=0.8)
    ax1.set_yscale("log")
    positive_counts = [c for c in counts if c > 0]
    min_c = min(positive_counts) if positive_counts else 1
    max_c = max(counts) if max(counts) > 0 else 1
    ax1.set_ylim(max(0.5, min_c * 0.4), max_c * 6.0)
    ax1.set_title("Overall Event Funnel & Stage Conversion", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Event Count (log scale)", fontsize=10.5)
    ax1.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda x, _: f"{int(x):,}" if x >= 1 else "")
    )

    v2c = float(overall["event_view_to_cart_rate"] or 0.0) * 100.0
    c2b = float(overall["event_cart_to_buy_rate"] or 0.0) * 100.0
    v2b = float(overall["event_view_to_buy_rate"] or 0.0) * 100.0
    sub_labels = [
        f"{counts[0]:,}\n(100.0% baseline)",
        f"{counts[1]:,}\n({v2c:.2f}% of views)",
        f"{counts[2]:,}\n({c2b:.1f}% of carts\n{v2b:.2f}% of views)",
    ]
    for bar, lbl in zip(bars, sub_labels):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(h, 1.0) * 1.22,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color="#1f2933",
        )

    ax2.set_title(
        "Weekly Visitor Funnel Conversion Trend (UTC)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_ylabel("Visitor Conversion Rate (%)", fontsize=10.5)
    ax2.set_xlabel("Week Start (UTC)", fontsize=10.5)

    if not weekly.empty:
        weekly["week_dt"] = pd.to_datetime(weekly["slice_value"])
        weekly = weekly.sort_values("week_dt")
        ax2.plot(
            weekly["week_dt"],
            weekly["visitor_view_to_cart_rate"].fillna(0.0) * 100.0,
            marker="o",
            linewidth=2.0,
            markersize=4.5,
            color="#3a86a8",
            label="Visitor View -> Add-to-Cart (%)",
        )
        ax2.plot(
            weekly["week_dt"],
            weekly["visitor_view_to_buy_rate"].fillna(0.0) * 100.0,
            marker="s",
            linewidth=2.0,
            markersize=4.5,
            color="#2a9d8f",
            label="Visitor View -> Transaction (%)",
        )
        max_rate = max(
            float((weekly["visitor_view_to_cart_rate"].fillna(0.0) * 100.0).max()),
            float((weekly["visitor_view_to_buy_rate"].fillna(0.0) * 100.0).max()),
            0.5,
        )
        ax2.set_ylim(0.0, max_rate * 1.32)
        ax2.xaxis.set_major_locator(mticker.MaxNLocator(7))
        ax2.tick_params(axis="x", rotation=25)
        ax2.legend(loc="upper right", frameon=True, fontsize=9.2)
    else:
        ax2.text(
            0.5,
            0.5,
            "No weekly slices available",
            transform=ax2.transAxes,
            ha="center",
            va="center",
            fontsize=10.0,
            color="#475569",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_pareto_and_cohort_figure(
    sku_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    cohort_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Save 2-panel SKU Pareto curve and visitor cohort conversion PNG at 300 DPI."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.8, 5.8), constrained_layout=True)

    active = sku_df.loc[sku_df["total_events"] > 0]
    x_v, y_v = pareto_curve_points(active["view_count"].to_numpy())
    x_t, y_t = pareto_curve_points(active["transaction_count"].to_numpy())

    ax1.plot(x_v, y_v, linewidth=2.3, color="#2b5c8f", label="Active-SKU Views")
    ax1.plot(x_t, y_t, linewidth=2.3, color="#e76f51", label="Active-SKU Transactions")
    ax1.plot(
        [0, 100],
        [0, 100],
        linestyle="--",
        linewidth=1.2,
        color="#7f8c8d",
        label="Uniform Equality",
    )
    ax1.axhline(80.0, linestyle=":", linewidth=1.2, color="#264653", alpha=0.8)

    v_row = pareto_df.loc[
        (pareto_df["universe"] == "active_event_skus")
        & (pareto_df["metric"] == "view_count")
    ].iloc[0]
    t_row = pareto_df.loc[
        (pareto_df["universe"] == "active_event_skus")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]
    cat_dead = pareto_df.loc[
        (pareto_df["universe"] == "full_catalog")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]

    v80 = float(v_row["sku_share_for_80pct_volume"]) * 100.0
    ax1.axvline(v80, linestyle=":", linewidth=1.2, color="#2b5c8f", alpha=0.8)
    ax1.scatter([v80], [80.0], color="#2b5c8f", zorder=5, s=40)

    summary_box = (
        f"Active-SKU Gini (Views): {v_row['gini_coefficient']:.3f}\n"
        f"Active-SKU Gini (Txns):  {t_row['gini_coefficient']:.3f}\n"
        f"SKUs for 80% Views:      {v80:.1f}%\n"
        f"Catalog 0-Purchase SKUs: {cat_dead['zero_sku_share'] * 100.0:.1f}%"
    )
    ax1.text(
        0.97,
        0.04,
        summary_box,
        transform=ax1.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.0,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f8f9fa", "edgecolor": "#cbd5e1"},
    )
    ax1.set_title("SKU Long-Tail Pareto Concentration", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Cumulative Share of Active SKUs (Ranked High -> Low, %)", fontsize=10.5)
    ax1.set_ylabel("Cumulative Share of Volume (%)", fontsize=10.5)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 103)
    ax1.legend(loc="lower right", bbox_to_anchor=(0.97, 0.30), frameon=True, fontsize=9.0)

    freq = cohort_df.loc[cohort_df["cohort_type"] == "frequency_cohort"].copy()
    order = ["1", "2-5", "6-20", "21+"]
    freq["cohort_label"] = pd.Categorical(freq["cohort_label"], categories=order, ordered=True)
    freq = freq.sort_values("cohort_label")

    x_pos = np.arange(len(freq))
    pop_pct = freq["visitor_share"].to_numpy() * 100.0
    conv_pct = freq["visitor_conversion_rate"].to_numpy() * 100.0
    bar_colors = ["#e76f51" if str(lbl) == "1" else "#457b9d" for lbl in freq["cohort_label"]]

    bars = ax2.bar(
        x_pos,
        pop_pct,
        width=0.52,
        color=bar_colors,
        alpha=0.88,
        label="Visitor Share (%)",
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(
        [
            "1 event\n(Cold-Start)" if str(lbl) == "1" else f"{lbl} events"
            for lbl in freq["cohort_label"]
        ]
    )
    ax2.set_ylabel("Share of Unique Visitors (%)", fontsize=10.5, color="#1d3557")
    ax2.set_ylim(0, max(float(pop_pct.max()) * 1.28, 10.0))
    ax2.set_title(
        "Visitor Frequency Cohorts & Conversion Rate",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )

    for bar, pct in zip(bars, pop_pct):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{pct:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color="#1f2933",
        )

    ax2_r = ax2.twinx()
    ax2_r.grid(False)
    ax2_r.plot(
        x_pos,
        conv_pct,
        color="#1b4332",
        marker="D",
        linewidth=2.2,
        markersize=6.5,
        label="Visitor Conversion Rate (%)",
    )
    ax2_r.set_ylabel("Visitor Conversion Rate (%)", fontsize=10.5, color="#1b4332")
    max_conv = max(float(conv_pct.max()), 1.0)
    ax2_r.set_ylim(0, max_conv * 1.38)

    for xp, cp in zip(x_pos, conv_pct):
        ax2_r.annotate(
            f"{cp:.2f}%",
            xy=(xp, cp),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color="#1b4332",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "#95d5b2",
                "alpha": 0.9,
            },
        )

    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(
        lines_l + lines_r,
        labels_l + labels_r,
        loc="upper center",
        ncol=2,
        frameon=True,
        fontsize=8.8,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_analytics(
    processed_dir: Path = Path("data/processed"),
    reports_dir: Path = Path("reports"),
    sql_path: Path = Path("sql/funnel_and_cohorts.sql"),
    threads: int = 4,
) -> dict[str, Path]:
    """Execute DuckDB SQL queries, compute Pareto/Gini concentration, and save CSV/PNGs."""
    for name in ("events.parquet", "items_enriched.parquet", "category_tree.parquet"):
        req = processed_dir / name
        if not req.exists():
            raise FileNotFoundError(
                f"Missing required Parquet input: {req}. Run Milestone 1 first."
            )

    queries = parse_named_queries(sql_path)
    con = duckdb.connect(database=":memory:")
    try:
        con.execute("SET memory_limit = '1400MB';")
        con.execute(f"SET threads = {int(threads)};")
        for table_name in ("events", "items_enriched", "category_tree"):
            parquet_uri = (processed_dir / f"{table_name}.parquet").as_posix().replace("'", "''")
            con.execute(
                f"CREATE OR REPLACE TEMP VIEW {table_name} AS "
                f"SELECT * FROM read_parquet('{parquet_uri}');"
            )

        funnel_df = pd.concat(
            [
                con.execute(queries["funnel_overall"]).df(),
                con.execute(queries["funnel_daily"]).df(),
                con.execute(queries["funnel_weekly"]).df(),
                con.execute(queries["funnel_by_root_category"]).df(),
            ],
            ignore_index=True,
        )
        sku_df = con.execute(queries["sku_distribution"]).df()
        cohort_df = con.execute(queries["visitor_cohorts"]).df()
    finally:
        con.close()

    pareto_rows: list[dict[str, object]] = []
    full_cat = sku_df.loc[sku_df["in_items_enriched"] == 1]
    avail_cat = sku_df.loc[
        (sku_df["in_items_enriched"] == 1) & (sku_df["available"] == 1)
    ]
    active_skus = sku_df.loc[sku_df["total_events"] > 0]

    for metric in ("total_events", "view_count", "addtocart_count", "transaction_count"):
        pareto_rows.append(
            compute_pareto_row("full_catalog", metric, full_cat[metric].to_numpy())
        )
        pareto_rows.append(
            compute_pareto_row("active_event_skus", metric, active_skus[metric].to_numpy())
        )
    for metric in ("total_events", "transaction_count"):
        pareto_rows.append(
            compute_pareto_row("available_catalog", metric, avail_cat[metric].to_numpy())
        )
    pareto_df = pd.DataFrame(pareto_rows)

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    funnel_csv = reports_dir / "funnel_summary.csv"
    pareto_csv = reports_dir / "sku_pareto_summary.csv"
    cohort_csv = reports_dir / "cohort_cold_start_summary.csv"
    funnel_png = figures_dir / "funnel_conversion_dropoff.png"
    pareto_png = figures_dir / "sku_long_tail_pareto.png"

    funnel_df.to_csv(funnel_csv, index=False)
    pareto_df.to_csv(pareto_csv, index=False)
    cohort_df.to_csv(cohort_csv, index=False)

    plot_funnel_figure(funnel_df, funnel_png)
    plot_pareto_and_cohort_figure(sku_df, pareto_df, cohort_df, pareto_png)

    overall = funnel_df.loc[funnel_df["slice_type"] == "overall"].iloc[0]
    cold = cohort_df.loc[
        (cohort_df["cohort_type"] == "cold_start_split")
        & (cohort_df["cohort_label"] == "cold_start (<=1)")
    ].iloc[0]
    cat_dead = pareto_df.loc[
        (pareto_df["universe"] == "full_catalog")
        & (pareto_df["metric"] == "transaction_count")
    ].iloc[0]
    print(
        f"[OK] Funnel overall: views={int(overall['views']):,}, "
        f"addtocarts={int(overall['addtocarts']):,}, "
        f"transactions={int(overall['transactions']):,}"
    )
    print(
        f"[OK] Cold-start share (<=1 event): {float(cold['visitor_share']) * 100.0:.2f}% "
        f"({int(cold['visitor_count']):,} visitors)"
    )
    print(
        f"[OK] Full-catalog 0-purchase SKUs: {float(cat_dead['zero_sku_share']) * 100.0:.2f}% "
        f"({int(cat_dead['zero_skus']):,} / {int(cat_dead['total_skus']):,})"
    )

    return {
        "funnel_csv": funnel_csv,
        "pareto_csv": pareto_csv,
        "cohort_csv": cohort_csv,
        "funnel_png": funnel_png,
        "pareto_png": pareto_png,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RetailRocket funnel and cohort analytics.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
        help="Directory holding Milestone 1 Parquet files (default: PROCESSED_DATA_DIR).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path(os.getenv("REPORTS_DIR", "reports")),
        help="Output directory for CSV reports and PNG figures (default: REPORTS_DIR).",
    )
    parser.add_argument(
        "--sql-path",
        type=Path,
        default=Path("sql/funnel_and_cohorts.sql"),
        help="Path to named DuckDB analytics SQL file.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=int(os.getenv("N_THREADS", "4")),
        help="DuckDB worker threads (default: N_THREADS or 4).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)
    run_analytics(
        processed_dir=args.processed_dir,
        reports_dir=args.reports_dir,
        sql_path=args.sql_path,
        threads=args.threads,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'@
[System.IO.File]::WriteAllText($outPath, $code + "`n", [System.Text.UTF8Encoding]::new($false))
```

### Step 3 — Execute Analytics & Run PowerShell 5.1 Verification Checks

Run `funnel_cohorts.py`, assert CSV row counts and Gini/share invariants, verify both 300 DPI PNGs exceed 50 KB, and check `ruff`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.analytics.funnel_cohorts
if ($LASTEXITCODE -ne 0) { throw "src.analytics.funnel_cohorts failed" }

uv run python -c "import pathlib, pandas as pd; f = pd.read_csv('reports/funnel_summary.csv'); p = pd.read_csv('reports/sku_pareto_summary.csv'); c = pd.read_csv('reports/cohort_cold_start_summary.csv'); assert len(f) >= 4 and len(p) == 10 and len(c) == 8; assert p['gini_coefficient'].between(0.0, 1.0).all(); assert p['zero_sku_share'].between(0.0, 1.0).all(); assert c.groupby('cohort_type')['visitor_share'].sum().sub(1.0).abs().max() < 1e-6; assert pathlib.Path('reports/figures/funnel_conversion_dropoff.png').stat().st_size > 50000; assert pathlib.Path('reports/figures/sku_long_tail_pareto.png').stat().st_size > 50000; print('ANALYTICS_VERIFIED:', len(f), len(p), len(c))"
if ($LASTEXITCODE -ne 0) { throw "Analytics output assertions failed" }

uv run ruff check src/analytics
if ($LASTEXITCODE -ne 0) { throw "ruff check src/analytics failed" }
```

---

## Expected Outputs & Zero-Fabrication Results Table

Only verified RetailRocket raw baseline totals are listed beforehand; computed Milestone 2 analytics remain `[FILL AFTER RUNNING MILESTONE 2]` until local execution completes:

| Metric / Output Artifact | Reference / Expected Contract | Observed Run Value |
|---|---|---|
| Raw baseline funnel events | `2,756,101` events (`2,664,312` view, `69,332` addtocart, `22,457` transaction) across `1,407,580` unique visitors | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/funnel_summary.csv` (overall view -> cart / view -> buy) | Event-level & visitor-level conversion rates across `overall`, `daily`, `weekly`, `root_category` | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/sku_pareto_summary.csv` (active-SKU Gini & Pareto 80/20) | `10` rows (`full_catalog`, `active_event_skus`, `available_catalog`); `gini_coefficient` in `[0, 1]` | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/sku_pareto_summary.csv` (catalog zero-purchase share) | `zero_sku_share` across `~417,053` catalog items | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/cohort_cold_start_summary.csv` (cold-start `<= 1` event share) | `8` rows across `frequency_cohort` (`1`, `2-5`, `6-20`, `21+`), `cold_start_split`, `session_cohort` | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/figures/funnel_conversion_dropoff.png` | 300 DPI PNG (`> 50 KB`) | `[FILL AFTER RUNNING MILESTONE 2]` |
| `reports/figures/sku_long_tail_pareto.png` | 300 DPI PNG (`> 50 KB`) | `[FILL AFTER RUNNING MILESTONE 2]` |

---

## Milestone 2 Definition of Done (DoD)

Run this final Milestone 2 gate before committing:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.analytics.funnel_cohorts
if ($LASTEXITCODE -ne 0) { throw "Analytics execution failed" }
Test-Path "sql\funnel_and_cohorts.sql"
Test-Path "reports\funnel_summary.csv"
Test-Path "reports\sku_pareto_summary.csv"
Test-Path "reports\cohort_cold_start_summary.csv"
Test-Path "reports\figures\funnel_conversion_dropoff.png"
Test-Path "reports\figures\sku_long_tail_pareto.png"
uv run ruff check src/analytics
```

- [ ] `sql/funnel_and_cohorts.sql` and `src/analytics/funnel_cohorts.py` execute cleanly with exit code `0`.
- [ ] All 3 summary CSVs and 2 PNGs exist and pass schema, Gini bounds, cohort-share sum, and size checks.
- [ ] `uv run ruff check src/analytics` prints `All checks passed!`.

---

## Milestone 2 Git & GitHub Commit & Push (Side-by-Side Workflow)

Confirm that `.gitignore` keeps `data/` and `*.parquet` ignored while allowing `reports/*.csv` and `reports/figures/*.png` to be tracked, then commit and push Milestone 2 to `origin/main`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"

# 1. Verify reports CSVs and PNGs are NOT ignored by .gitignore (exit 1 expected = not ignored)
git check-ignore -v reports\funnel_summary.csv reports\sku_pareto_summary.csv reports\cohort_cold_start_summary.csv reports\figures\funnel_conversion_dropoff.png reports\figures\sku_long_tail_pareto.png
if ($LASTEXITCODE -eq 0) { throw "reports/ files are unexpectedly ignored; check .gitignore negation order after *.csv" }

# 2. Verify data/ stays ignored (exit 0 expected = ignored)
git check-ignore -v data\processed\events.parquet
if ($LASTEXITCODE -ne 0) { throw "data/processed/events.parquet is unexpectedly NOT ignored" }

# 3. Inspect workspace status and stage Milestone 2 artifacts
git status --short
git add sql\funnel_and_cohorts.sql src\analytics\__init__.py src\analytics\funnel_cohorts.py reports\funnel_summary.csv reports\sku_pareto_summary.csv reports\cohort_cold_start_summary.csv reports\figures\funnel_conversion_dropoff.png reports\figures\sku_long_tail_pareto.png docs\02_funnel_and_cohort_analytics.md
git status --short

# 4. Commit and push to origin/main
git commit -m "feat(m2): add DuckDB funnel, SKU Pareto/Gini, and cold-start cohort analytics"
git push -u origin main
git log -1 --stat
```

*(Troubleshooting note: If `git add` rejects `reports\*.csv`, inspect `.gitignore` to confirm `!reports/*.csv` appears **after** `*.csv` and that `reports/` itself is not listed as an ignored directory.)*

---

[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 01 Data Acquisition & Schema](01_data_acquisition_and_schema.md) | [03 Two-Stage Recommender & MLflow →](03_two_stage_recommender_mlflow.md)
