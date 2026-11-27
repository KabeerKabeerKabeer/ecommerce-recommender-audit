"""DuckDB streaming extraction and Parquet preparation for RetailRocket."""

from __future__ import annotations

import argparse
import gc
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from dotenv import load_dotenv

EVENTS_SCHEMA = pa.schema(
    [
        pa.field("timestamp_ms", pa.int64(), nullable=False),
        pa.field("event_ts", pa.timestamp("ms", tz="UTC"), nullable=False),
        pa.field("visitorid", pa.int64(), nullable=False),
        pa.field("event", pa.string(), nullable=False),
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("transactionid", pa.int64(), nullable=True),
    ]
)

CATEGORY_TREE_SCHEMA = pa.schema(
    [
        pa.field("categoryid", pa.int64(), nullable=False),
        pa.field("parentid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
    ]
)

ITEMS_ENRICHED_SCHEMA = pa.schema(
    [
        pa.field("itemid", pa.int64(), nullable=False),
        pa.field("categoryid", pa.int64(), nullable=True),
        pa.field("root_categoryid", pa.int64(), nullable=False),
        pa.field("available", pa.int8(), nullable=False),
        pa.field("price_proxy", pa.float32(), nullable=False),
        pa.field("price_tier", pa.string(), nullable=False),
        pa.field("margin_rate", pa.float32(), nullable=False),
        pa.field("expected_unit_margin", pa.float32(), nullable=False),
    ]
)

# Explicit scenario proxy assumption (RetailRocket omits wholesale COGS/margins).
TIER_BASE_MARGIN: dict[str, float] = {
    "budget": 0.20,
    "mid": 0.27,
    "premium": 0.34,
    "luxury": 0.40,
}


def create_connection(
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> duckdb.DuckDBPyConnection:
    """Create an in-memory DuckDB connection capped below 1.5 GB RAM."""
    con = duckdb.connect(":memory:")
    con.execute(f"SET memory_limit='{memory_limit}';")
    con.execute(f"SET threads={int(threads)};")
    con.execute("SET TimeZone='UTC';")
    con.execute("SET preserve_insertion_order=false;")
    return con


def build_events_parquet(
    con: duckdb.DuckDBPyConnection,
    events_csv: Path,
    out_path: Path,
    batch_size: int = 250_000,
) -> int:
    """Stream events.csv through DuckDB into events.parquet with timestamp[ms, tz=UTC]."""
    sql = f"""
    SELECT
        CAST(timestamp AS BIGINT) AS timestamp_ms,
        CAST(epoch_ms(CAST(timestamp AS BIGINT)) AS TIMESTAMPTZ) AS event_ts,
        CAST(visitorid AS BIGINT) AS visitorid,
        CAST(event AS VARCHAR) AS event,
        CAST(itemid AS BIGINT) AS itemid,
        TRY_CAST(NULLIF(TRIM(transactionid), '') AS BIGINT) AS transactionid
    FROM read_csv(
        '{events_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{
            'timestamp': 'BIGINT',
            'visitorid': 'BIGINT',
            'event': 'VARCHAR',
            'itemid': 'BIGINT',
            'transactionid': 'VARCHAR'
        }}
    )
    WHERE event IN ('view', 'addtocart', 'transaction')
    """
    rel = con.sql(sql)
    reader = (
        rel.to_arrow_reader(batch_size=batch_size)
        if hasattr(rel, "to_arrow_reader")
        else rel.fetch_arrow_reader(batch_size=batch_size)
    )
    total_rows = 0
    with pq.ParquetWriter(out_path, schema=EVENTS_SCHEMA, compression="zstd") as writer:
        for batch in reader:
            out_batch = pa.RecordBatch.from_arrays(
                [
                    pc.cast(batch.column("timestamp_ms"), pa.int64()),
                    pc.cast(batch.column("event_ts"), pa.timestamp("ms", tz="UTC")),
                    pc.cast(batch.column("visitorid"), pa.int64()),
                    pc.cast(batch.column("event"), pa.string()),
                    pc.cast(batch.column("itemid"), pa.int64()),
                    pc.cast(batch.column("transactionid"), pa.int64()),
                ],
                schema=EVENTS_SCHEMA,
            )
            writer.write_batch(out_batch)
            total_rows += out_batch.num_rows
    return total_rows


def resolve_root_categories(cat_df: pd.DataFrame) -> pd.DataFrame:
    """Resolve root_categoryid for each categoryid in a cycle-safe, deterministic manner."""
    parent_map: dict[int, int | None] = {
        int(cid): (None if pd.isna(pid) else int(pid))
        for cid, pid in zip(cat_df["categoryid"], cat_df["parentid"])
    }

    def _resolve(cat_id: int) -> int:
        curr = cat_id
        path: list[int] = [curr]
        seen: set[int] = {curr}
        while True:
            parent = parent_map.get(curr)
            if parent is None or parent == curr:
                return curr
            if parent in seen:
                cycle_start = path.index(parent)
                return min(path[cycle_start:])
            if parent not in parent_map:
                return parent
            seen.add(parent)
            path.append(parent)
            curr = parent

    out = cat_df.copy()
    out["categoryid"] = out["categoryid"].astype("int64")
    out["parentid"] = out["parentid"].astype("Int64")
    out["root_categoryid"] = pd.Series(
        [_resolve(int(cid)) for cid in out["categoryid"]],
        dtype="int64",
    )
    return out


def build_category_tree_parquet(
    con: duckdb.DuckDBPyConnection,
    category_csv: Path,
    out_path: Path,
) -> pd.DataFrame:
    """Load category_tree.csv, resolve root categories safely, and write Parquet."""
    sql = f"""
    SELECT
        CAST(categoryid AS BIGINT) AS categoryid,
        TRY_CAST(NULLIF(TRIM(parentid), '') AS BIGINT) AS parentid
    FROM read_csv(
        '{category_csv.as_posix()}',
        header=true,
        delim=',',
        columns={{'categoryid': 'BIGINT', 'parentid': 'VARCHAR'}}
    )
    """
    raw_df = con.sql(sql).df()
    cat_df = resolve_root_categories(raw_df)
    table = pa.Table.from_pandas(cat_df, schema=CATEGORY_TREE_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return cat_df


def build_items_enriched_parquet(
    con: duckdb.DuckDBPyConnection,
    part1_csv: Path,
    part2_csv: Path,
    events_csv: Path,
    cat_df: pd.DataFrame,
    out_path: Path,
) -> int:
    """Stream 20.28M item_properties rows via DuckDB and enrich with price/margin proxies."""
    p1 = part1_csv.as_posix()
    p2 = part2_csv.as_posix()
    ev = events_csv.as_posix()

    sql = f"""
    WITH all_items AS (
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        UNION
        SELECT DISTINCT CAST(itemid AS BIGINT) AS itemid
        FROM read_csv(
            '{ev}',
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'visitorid': 'BIGINT',
                'event': 'VARCHAR',
                'itemid': 'BIGINT',
                'transactionid': 'VARCHAR'
            }}
        )
    ),
    filtered_props AS (
        SELECT
            CAST(timestamp AS BIGINT) AS timestamp,
            CAST(itemid AS BIGINT) AS itemid,
            CAST(property AS VARCHAR) AS property,
            CAST(value AS VARCHAR) AS value
        FROM read_csv(
            ['{p1}', '{p2}'],
            header=true,
            delim=',',
            columns={{
                'timestamp': 'BIGINT',
                'itemid': 'BIGINT',
                'property': 'VARCHAR',
                'value': 'VARCHAR'
            }}
        )
        WHERE property IN ('categoryid', 'available', '790')
    ),
    latest_props AS (
        SELECT
            itemid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT), timestamp)
                FILTER (
                    WHERE property = 'categoryid'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS BIGINT) IS NOT NULL
                ) AS raw_categoryid,
            arg_max(TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT), timestamp)
                FILTER (
                    WHERE property = 'available'
                    AND TRY_CAST(NULLIF(TRIM(value), '') AS TINYINT) IN (0, 1)
                ) AS raw_available,
            arg_max(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE), timestamp)
                FILTER (
                    WHERE property = '790'
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) IS NOT NULL
                    AND isfinite(TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE))
                    AND TRY_CAST(REPLACE(TRIM(value), 'n', '') AS DOUBLE) > 0
                ) AS raw_price
        FROM filtered_props
        GROUP BY itemid
    )
    SELECT
        a.itemid,
        COALESCE(lp.raw_categoryid, -1)::BIGINT AS categoryid,
        COALESCE(lp.raw_available, 1)::TINYINT AS available,
        lp.raw_price::DOUBLE AS raw_price
    FROM all_items a
    LEFT JOIN latest_props lp ON a.itemid = lp.itemid
    """

    items_df = con.sql(sql).df()
    root_lookup = dict(
        zip(cat_df["categoryid"].astype(int), cat_df["root_categoryid"].astype(int))
    )

    items_df["itemid"] = items_df["itemid"].astype("int64")
    items_df["categoryid"] = items_df["categoryid"].astype("Int64")
    items_df["root_categoryid"] = (
        items_df["categoryid"]
        .map(lambda c: root_lookup.get(int(c), -1) if pd.notna(c) and int(c) != -1 else -1)
        .astype("int64")
    )
    items_df["available"] = items_df["available"].astype("int8")

    valid_prices = items_df["raw_price"].where(
        np.isfinite(items_df["raw_price"]) & (items_df["raw_price"] > 0)
    )
    cat_medians = valid_prices.groupby(items_df["categoryid"]).transform("median")
    root_medians = valid_prices.groupby(items_df["root_categoryid"]).transform("median")
    global_median = float(valid_prices.median()) if valid_prices.notna().any() else 1000.0
    if not np.isfinite(global_median) or global_median <= 0.01:
        global_median = 1000.0

    filled = valid_prices.copy()
    mask_cat = filled.isna() & (items_df["categoryid"] != -1) & cat_medians.notna()
    filled = filled.where(~mask_cat, cat_medians)
    mask_root = filled.isna() & (items_df["root_categoryid"] != -1) & root_medians.notna()
    filled = filled.where(~mask_root, root_medians)
    filled = filled.fillna(global_median)

    items_df["price_proxy"] = np.maximum(filled.to_numpy(dtype=np.float64), 0.02).astype(
        np.float32
    )

    pct_rank = items_df["price_proxy"].rank(method="first", pct=True)
    items_df["price_tier"] = pd.cut(
        pct_rank,
        bins=[0.0, 0.25, 0.50, 0.75, 1.0],
        labels=["budget", "mid", "premium", "luxury"],
        include_lowest=True,
    ).astype("string")

    # Deterministic scenario margin assumption in [0.18, 0.42]
    base_margin = items_df["price_tier"].map(TIER_BASE_MARGIN).astype(np.float64)
    root_arr = items_df["root_categoryid"].to_numpy()
    cat_adj = np.where(root_arr >= 0, ((np.abs(root_arr) % 5) - 2) * 0.01, 0.0)
    items_df["margin_rate"] = np.clip(base_margin + cat_adj, 0.18, 0.42).astype(np.float32)
    items_df["expected_unit_margin"] = (
        items_df["price_proxy"] * items_df["margin_rate"]
    ).astype(np.float32)

    items_df = (
        items_df.drop(columns=["raw_price"])
        .sort_values("itemid")
        .reset_index(drop=True)
    )
    table = pa.Table.from_pandas(items_df, schema=ITEMS_ENRICHED_SCHEMA, preserve_index=False)
    pq.write_table(table, out_path, compression="zstd")
    return len(items_df)


def prepare_all(
    raw_dir: Path,
    processed_dir: Path,
    memory_limit: str = "1400MB",
    threads: int = 4,
) -> dict[str, int]:
    """Run all three DuckDB extraction steps and return output row counts."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    events_csv = raw_dir / "events.csv"
    part1_csv = raw_dir / "item_properties_part1.csv"
    part2_csv = raw_dir / "item_properties_part2.csv"
    category_csv = raw_dir / "category_tree.csv"

    con = create_connection(memory_limit=memory_limit, threads=threads)
    try:
        n_events = build_events_parquet(con, events_csv, processed_dir / "events.parquet")
        gc.collect()

        cat_df = build_category_tree_parquet(
            con, category_csv, processed_dir / "category_tree.parquet"
        )
        n_cats = len(cat_df)
        gc.collect()

        n_items = build_items_enriched_parquet(
            con,
            part1_csv,
            part2_csv,
            events_csv,
            cat_df,
            processed_dir / "items_enriched.parquet",
        )
        gc.collect()
    finally:
        con.close()

    return {
        "events": n_events,
        "categories": n_cats,
        "items": n_items,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare compressed Parquet datasets from raw RetailRocket CSVs."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path(os.getenv("RETAILROCKET_DATA_DIR", "data/raw")),
        help="Input directory with raw RetailRocket CSVs.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
        help="Output directory for processed Parquet files.",
    )
    parser.add_argument(
        "--memory-limit",
        default="1400MB",
        help="DuckDB memory_limit setting (default: 1400MB).",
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
    counts = prepare_all(
        raw_dir=args.raw_dir,
        processed_dir=args.processed_dir,
        memory_limit=args.memory_limit,
        threads=args.threads,
    )
    print(
        f"Prepared Parquet outputs in {args.processed_dir}: "
        f"events={counts['events']:,}, categories={counts['categories']:,}, "
        f"items={counts['items']:,}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
