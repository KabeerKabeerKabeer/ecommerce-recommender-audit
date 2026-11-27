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
