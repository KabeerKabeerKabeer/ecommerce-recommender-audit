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
