"""Three-part business tradeoff audit and executive chart generator."""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Sequence
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from dotenv import load_dotenv

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

DEFAULT_ALPHAS: tuple[float, float, float, float, float, float, float] = (
    0.0,
    0.2,
    0.4,
    0.5,
    0.6,
    0.8,
    1.0,
)
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "pop_score": "Popularity",
    "covis_score": "Co-Visitation",
    "svd_score": "BM25-SVD",
    "lgbm_score": "LGBMRanker",
}


def compute_gini(values: np.ndarray | list[float]) -> float:
    """Compute non-negative Gini inequality coefficient in [0.0, 1.0]."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    if np.any(arr < 0.0):
        raise ValueError("Gini input values must be non-negative.")
    total = float(arr.sum())
    if total <= 0.0:
        return 0.0
    sorted_arr = np.sort(arr)
    n = float(sorted_arr.size)
    idx = np.arange(1, sorted_arr.size + 1, dtype=np.float64)
    gini = float(np.sum((2.0 * idx - n - 1.0) * sorted_arr) / (n * total))
    return float(np.clip(gini, 0.0, 1.0))


def select_top_k(
    preds_df: pd.DataFrame,
    score_col: str,
    k: int = 10,
    extra_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Deterministically select top-k items per visitor using minimal columns."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    cols = ["visitorid", "itemid", score_col, *(extra_cols or [])]
    unique_cols = list(dict.fromkeys(cols))
    sliced = preds_df[unique_cols]
    if len(sliced) == 0:
        return sliced.copy()
    ordered = sliced.sort_values(
        by=["visitorid", score_col, "itemid"],
        ascending=[True, False, True],
        kind="mergesort",
    )
    return ordered.groupby("visitorid", sort=False).head(k).reset_index(drop=True)


def _compute_visitor_idcg_and_rel(
    preds_df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Compute per-visitor IDCG@k and total relevant count from label > 0 rows."""
    pos = preds_df.loc[preds_df["label"] > 0, ["visitorid", "label"]].copy()
    if len(pos) == 0:
        return pd.DataFrame(
            {
                "idcg": pd.Series(dtype=np.float64),
                "total_rel": pd.Series(dtype=np.int64),
            }
        )
    total_rel = pos.groupby("visitorid", sort=False).size().rename("total_rel")
    pos_sorted = pos.sort_values(
        by=["visitorid", "label"],
        ascending=[True, False],
        kind="mergesort",
    )
    pos_top = pos_sorted.groupby("visitorid", sort=False).head(k).copy()
    pos_top["rank"] = pos_top.groupby("visitorid", sort=False).cumcount()
    pos_top["disc_gain"] = (
        (2.0 ** pos_top["label"].to_numpy(dtype=np.float64)) - 1.0
    ) / np.log2(pos_top["rank"].to_numpy(dtype=np.float64) + 2.0)
    idcg = pos_top.groupby("visitorid", sort=False)["disc_gain"].sum().rename("idcg")
    return pd.concat([idcg, total_rel], axis=1).fillna(0.0)


def _score_ranking_metrics(
    preds_df: pd.DataFrame,
    top_k: pd.DataFrame,
    truth_df: pd.DataFrame,
) -> tuple[float, float, float, int]:
    """Evaluate mean NDCG@k, Recall@k, HitRate@k across visitors in preds_df."""
    visitors = preds_df["visitorid"].unique()
    n_users = int(len(visitors))
    if n_users == 0:
        return 0.0, 0.0, 0.0, 0

    base = pd.DataFrame(index=pd.Index(visitors, name="visitorid"))
    if len(truth_df) > 0:
        base = base.join(truth_df, how="left")
    else:
        base["idcg"] = 0.0
        base["total_rel"] = 0.0
    base["idcg"] = base["idcg"].fillna(0.0).to_numpy(dtype=np.float64)
    base["total_rel"] = base["total_rel"].fillna(0.0).to_numpy(dtype=np.float64)

    work = top_k[["visitorid", "label"]].copy()
    work["rank"] = work.groupby("visitorid", sort=False).cumcount()
    lbl = work["label"].to_numpy(dtype=np.float64)
    work["dcg_term"] = np.where(
        lbl > 0.0,
        ((2.0**lbl) - 1.0) / np.log2(work["rank"].to_numpy(dtype=np.float64) + 2.0),
        0.0,
    )
    work["is_hit"] = (lbl > 0.0).astype(np.float64)
    per_user = work.groupby("visitorid", sort=False).agg(
        dcg=("dcg_term", "sum"),
        hits=("is_hit", "sum"),
    )
    joined = base.join(per_user, how="left").fillna(0.0)

    idcg_arr = joined["idcg"].to_numpy(dtype=np.float64)
    rel_arr = joined["total_rel"].to_numpy(dtype=np.float64)
    dcg_arr = joined["dcg"].to_numpy(dtype=np.float64)
    hits_arr = joined["hits"].to_numpy(dtype=np.float64)

    ndcg_arr = np.divide(
        dcg_arr, idcg_arr, out=np.zeros_like(dcg_arr), where=idcg_arr > 0.0
    )
    recall_arr = np.divide(
        hits_arr, rel_arr, out=np.zeros_like(hits_arr), where=rel_arr > 0.0
    )
    ndcg = float(np.mean(ndcg_arr))
    recall = float(np.mean(recall_arr))
    hit_rate = float(np.mean((hits_arr > 0.0).astype(np.float64)))
    return ndcg, recall, hit_rate, n_users


def run_audit_1_popularity_vs_discovery(
    preds_df: pd.DataFrame,
    items_df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Audit 1: Popularity concentration vs catalog coverage and active-tail discovery."""
    catalog_ids = items_df["itemid"].drop_duplicates().astype(np.int64)
    pred_views = (
        preds_df.groupby("itemid", as_index=False)["item_train_views"]
        .max()
        .astype({"itemid": np.int64})
    )
    catalog_df = pd.DataFrame({"itemid": catalog_ids}).merge(
        pred_views, on="itemid", how="left"
    )
    if len(pred_views) > 0:
        extra_items = pred_views[~pred_views["itemid"].isin(catalog_ids)]
        if len(extra_items) > 0:
            catalog_df = pd.concat([catalog_df, extra_items], ignore_index=True)

    catalog_df["item_train_views"] = (
        catalog_df["item_train_views"].fillna(0).astype(np.int32)
    )
    catalog_df = catalog_df.sort_values(
        by=["item_train_views", "itemid"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)

    n_catalog = len(catalog_df)
    catalog_set = set(catalog_df["itemid"].tolist())

    # Define Head (top 20%) vs Tail (bottom 80%) over active catalog items (views > 0)
    # so zero-event dead stock does not inflate the head threshold and mask discovery.
    active_df = catalog_df[catalog_df["item_train_views"] > 0].reset_index(drop=True)
    tail_universe = active_df if len(active_df) > 0 else catalog_df
    n_head_active = (
        max(1, math.ceil(0.20 * len(tail_universe))) if len(tail_universe) > 0 else 0
    )
    active_head_items = set(tail_universe.iloc[:n_head_active]["itemid"].tolist())

    rows: list[dict[str, object]] = []
    for model_col in ("pop_score", "covis_score", "lgbm_score"):
        top_k = select_top_k(
            preds_df, model_col, k=k, extra_cols=["item_train_views"]
        )
        counts_series = top_k["itemid"].value_counts()
        n_eff = max(n_catalog, int(counts_series.size))
        if n_eff > 0:
            full_counts = np.zeros(n_eff, dtype=np.float64)
            known_counts = counts_series.reindex(
                list(catalog_set), fill_value=0
            ).to_numpy(dtype=np.float64)
            full_counts[: len(known_counts)] = known_counts
            gini_val = compute_gini(full_counts)
            coverage = float(counts_series.size / n_eff)
        else:
            gini_val = 0.0
            coverage = 0.0

        tail_share = (
            float((~top_k["itemid"].isin(active_head_items)).mean())
            if len(top_k) > 0
            else 0.0
        )
        mean_pop = (
            float(top_k["item_train_views"].mean()) if len(top_k) > 0 else 0.0
        )

        for metric_name, metric_val in (
            ("gini_at_10", gini_val),
            ("catalog_coverage_at_10", coverage),
            ("tail_item_share_at_10", tail_share),
            ("mean_item_train_views_at_10", mean_pop),
        ):
            rows.append(
                {
                    "audit_name": "audit_1_popularity_vs_discovery",
                    "segment": "all",
                    "model_or_alpha": model_col,
                    "metric_name": metric_name,
                    "metric_value": round(float(metric_val), 6),
                }
            )

    return pd.DataFrame(rows)


def run_audit_2_cold_start_vs_returning(
    preds_df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Audit 2: Stratified NDCG@10, Recall@10, and HitRate@10 by cold-start status."""
    rows: list[dict[str, object]] = []
    strata = ((1, "cold_start"), (0, "returning"))
    models = ("pop_score", "covis_score", "svd_score", "lgbm_score")

    for flag_val, seg_name in strata:
        seg_df = preds_df[preds_df["is_cold_start_user"] == flag_val]
        truth_df = _compute_visitor_idcg_and_rel(seg_df, k=k)
        for model_col in models:
            if len(seg_df) == 0:
                ndcg, recall, hit_rate, n_users = 0.0, 0.0, 0.0, 0
            else:
                top_k = select_top_k(seg_df, model_col, k=k, extra_cols=["label"])
                ndcg, recall, hit_rate, n_users = _score_ranking_metrics(
                    seg_df, top_k, truth_df
                )
            for metric_name, metric_val in (
                ("ndcg_at_10", ndcg),
                ("recall_at_10", recall),
                ("hit_rate_at_10", hit_rate),
                ("n_users", float(n_users)),
            ):
                rows.append(
                    {
                        "audit_name": "audit_2_cold_start_vs_returning",
                        "segment": seg_name,
                        "model_or_alpha": model_col,
                        "metric_name": metric_name,
                        "metric_value": round(float(metric_val), 6),
                    }
                )

    return pd.DataFrame(rows)


def compute_alpha_rerank_scores(
    preds_df: pd.DataFrame,
    alpha: float,
) -> pd.Series:
    """Compute scale-normalized alpha-blended CTR vs expected margin score per visitor.

    Normalizing both p_click_proxy and expected gross margin into [0, 1] per visitor
    prevents sparse click probabilities (~1e-3) from being swamped by normalized margin.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    p_click = np.clip(
        preds_df["p_click_proxy"].to_numpy(dtype=np.float64), 0.0, 1.0
    )
    raw_ev = p_click * preds_df["expected_unit_margin"].to_numpy(dtype=np.float64)

    pc_series = pd.Series(p_click, index=preds_df.index)
    pc_min = pc_series.groupby(preds_df["visitorid"], sort=False).transform("min")
    pc_max = pc_series.groupby(preds_df["visitorid"], sort=False).transform("max")
    pc_range = pc_max - pc_min
    norm_pc = np.where(pc_range > 1e-12, (pc_series - pc_min) / pc_range, 0.0)

    ev_series = pd.Series(raw_ev, index=preds_df.index)
    ev_min = ev_series.groupby(preds_df["visitorid"], sort=False).transform("min")
    ev_max = ev_series.groupby(preds_df["visitorid"], sort=False).transform("max")
    ev_range = ev_max - ev_min
    norm_ev = np.where(ev_range > 1e-12, (ev_series - ev_min) / ev_range, 0.0)

    blended = alpha * norm_pc + (1.0 - alpha) * norm_ev
    return pd.Series(blended.astype(np.float32), index=preds_df.index)


def run_audit_3_ctr_vs_margin(
    preds_df: pd.DataFrame,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    k: int = 10,
) -> pd.DataFrame:
    """Audit 3: Sweep alpha in [0, 1] to trace CTR vs expected gross margin Pareto."""
    work = preds_df[
        [
            "visitorid",
            "itemid",
            "label",
            "p_click_proxy",
            "expected_unit_margin",
        ]
    ].copy()
    p_click = np.clip(work["p_click_proxy"].to_numpy(dtype=np.float64), 0.0, 1.0)
    work["raw_ev"] = p_click * work["expected_unit_margin"].to_numpy(dtype=np.float64)
    truth_df = _compute_visitor_idcg_and_rel(work, k=k)

    rows: list[dict[str, object]] = []
    for alpha in alphas:
        work["blend_score"] = compute_alpha_rerank_scores(work, alpha=alpha)
        top_k = select_top_k(
            work,
            "blend_score",
            k=k,
            extra_cols=["label", "p_click_proxy", "raw_ev"],
        )
        ndcg, _, _, _ = _score_ranking_metrics(work, top_k, truth_df)
        if len(top_k) > 0:
            per_user = top_k.groupby("visitorid", sort=False).agg(
                ctr=("p_click_proxy", "mean"),
                margin=("raw_ev", "mean"),
            )
            mean_ctr = float(per_user["ctr"].mean())
            mean_margin = float(per_user["margin"].mean())
        else:
            mean_ctr = 0.0
            mean_margin = 0.0

        tag = f"alpha={alpha:.1f}"
        for metric_name, metric_val in (
            ("expected_ctr_at_10", mean_ctr),
            ("expected_gross_margin_at_10", mean_margin),
            ("ndcg_at_10", ndcg),
        ):
            rows.append(
                {
                    "audit_name": "audit_3_ctr_vs_margin_pareto",
                    "segment": "alpha_sweep",
                    "model_or_alpha": tag,
                    "metric_name": metric_name,
                    "metric_value": round(float(metric_val), 6),
                }
            )

    return pd.DataFrame(rows)


def plot_audit_1(audit1_df: pd.DataFrame, out_path: Path) -> None:
    """Save 2x2 executive chart for Popularity Bias vs Catalog Discovery."""
    sns.set_theme(style="whitegrid", context="talk")
    piv = audit1_df.pivot(
        index="model_or_alpha", columns="metric_name", values="metric_value"
    )
    order = ["pop_score", "covis_score", "lgbm_score"]
    piv = piv.reindex(order)
    labels = [MODEL_DISPLAY_NAMES[m] for m in order]
    colors = ["#7f8c8d", "#2980b9", "#27ae60"]

    panels = [
        ("gini_at_10", "Gini Inequality@10 (Lower = Less Bias)"),
        ("catalog_coverage_at_10", "Catalog Coverage@10 (Higher = Broader)"),
        (
            "tail_item_share_at_10",
            "Active-Catalog Bottom-80% Tail Share@10",
        ),
        ("mean_item_train_views_at_10", "Mean Item Train Views@10"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.ravel(), panels, strict=True):
        vals = piv[col].to_numpy(dtype=np.float64)
        bars = ax.bar(labels, vals, color=colors, edgecolor="#1f2937", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
        ax.tick_params(axis="x", labelsize=10)
        y_max = float(np.max(vals)) if len(vals) > 0 else 0.0
        if y_max > 0.0:
            ax.set_ylim(0.0, y_max * 1.16)
        for bar, val in zip(bars, vals, strict=True):
            if 0.0 < val < 0.01:
                fmt = f"{val:.4f}"
            elif val < 10.0:
                fmt = f"{val:.3f}"
            else:
                fmt = f"{val:,.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.suptitle(
        "Audit 1: Popularity Bias vs. Long-Tail Catalog Discovery (@10)",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_audit_2(audit2_df: pd.DataFrame, out_path: Path) -> None:
    """Save 1x3 grouped bar chart for Cold-Start vs Returning performance."""
    sns.set_theme(style="whitegrid", context="talk")
    work = audit2_df.copy()
    work["Model"] = work["model_or_alpha"].map(MODEL_DISPLAY_NAMES)
    work["Segment"] = work["segment"].map(
        {
            "cold_start": "Cold-Start (<=1 event)",
            "returning": "Returning (>=2 events)",
        }
    )
    metrics = [
        ("ndcg_at_10", "NDCG@10"),
        ("recall_at_10", "Recall@10"),
        ("hit_rate_at_10", "HitRate@10"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    model_order = ["Popularity", "Co-Visitation", "BM25-SVD", "LGBMRanker"]
    palette = {
        "Cold-Start (<=1 event)": "#e67e22",
        "Returning (>=2 events)": "#2c3e50",
    }

    for ax, (m_col, title) in zip(axes, metrics, strict=True):
        sub = work[work["metric_name"] == m_col]
        sns.barplot(
            data=sub,
            x="Model",
            y="metric_value",
            hue="Segment",
            order=model_order,
            palette=palette,
            ax=ax,
        )
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel(title, fontsize=10)
        ax.tick_params(axis="x", rotation=18, labelsize=9)
        if ax is not axes[0] and ax.get_legend() is not None:
            ax.get_legend().remove()

    fig.suptitle(
        "Audit 2: Cold-Start vs. Returning Visitor Ranking Performance",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_audit_3(audit3_df: pd.DataFrame, out_path: Path) -> None:
    """Save 1x2 Pareto frontier & relative delta chart for CTR vs Gross Margin."""
    sns.set_theme(style="whitegrid", context="talk")
    piv = audit3_df.pivot(
        index="model_or_alpha", columns="metric_name", values="metric_value"
    ).reset_index()
    piv["alpha"] = (
        piv["model_or_alpha"].str.replace("alpha=", "", regex=False).astype(float)
    )
    piv = piv.sort_values("alpha").reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.8))
    ax1.plot(
        piv["expected_ctr_at_10"],
        piv["expected_gross_margin_at_10"],
        marker="o",
        linewidth=2.3,
        markersize=7,
        color="#1f77b4",
    )

    # Smart offsets to prevent overlapping annotations along steep/knee regions
    offsets: dict[float, tuple[int, int, str]] = {
        0.0: (6, -15, "left"),
        0.2: (8, 7, "left"),
        0.4: (8, 8, "left"),
        0.5: (-12, -16, "right"),
        0.6: (10, 12, "left"),
        0.8: (10, -2, "left"),
        1.0: (-10, 2, "right"),
    }
    for _, row in piv.iterrows():
        a_val = round(float(row["alpha"]), 1)
        dx, dy, ha = offsets.get(a_val, (6, 5, "left"))
        arrow = (
            {"arrowstyle": "-", "color": "#64748b", "lw": 0.7}
            if a_val in (0.5, 0.6)
            else None
        )
        ax1.annotate(
            f"a={a_val:.1f}",
            (row["expected_ctr_at_10"], row["expected_gross_margin_at_10"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            arrowprops=arrow,
        )
    ax1.set_title(
        "Scale-Normalized CTR vs. Margin Pareto Frontier",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("Expected CTR Proxy @10", fontsize=10)
    ax1.set_ylabel("Expected Gross Margin @10 (Proxy Units)", fontsize=10)
    ax1.margins(x=0.14, y=0.14)

    base_row = piv.loc[piv["alpha"] == piv["alpha"].max()].iloc[0]
    base_ctr = max(1e-9, float(base_row["expected_ctr_at_10"]))
    base_margin = max(1e-9, float(base_row["expected_gross_margin_at_10"]))
    ctr_delta = 100.0 * (piv["expected_ctr_at_10"] - base_ctr) / base_ctr
    margin_delta = (
        100.0 * (piv["expected_gross_margin_at_10"] - base_margin) / base_margin
    )

    ax2.plot(
        piv["alpha"],
        ctr_delta,
        marker="s",
        linewidth=2.2,
        label="CTR Proxy % vs a=1.0",
        color="#d95f02",
    )
    ax2.plot(
        piv["alpha"],
        margin_delta,
        marker="^",
        linewidth=2.2,
        label="Expected Margin % vs a=1.0",
        color="#1b9e77",
    )
    ax2.axvspan(0.5, 0.8, color="#d1fae5", alpha=0.45, label="Operating Knee (a=0.5-0.8)")
    ax2.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax2.set_title(
        "Relative Impact Across Alpha Weight", fontsize=12, fontweight="bold"
    )
    ax2.set_xlabel("Alpha (1.0 = Pure CTR, 0.0 = Pure Margin)", fontsize=10)
    ax2.set_ylabel("% Change vs. Pure CTR (alpha=1.0)", fontsize=10)
    ax2.legend(fontsize=8.5, loc="center left", framealpha=0.95)

    fig.suptitle(
        "Audit 3: CTR Optimization vs. Expected Gross Margin Tradeoff",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_all_audits(
    predictions_path: Path,
    items_path: Path,
    reports_dir: Path,
    top_k: int = 10,
) -> pd.DataFrame:
    """Execute Audits 1-3, generate PNG figures, and write tradeoff_audit_summary.csv."""
    preds_df = pd.read_parquet(predictions_path)
    items_df = pd.read_parquet(items_path)

    a1 = run_audit_1_popularity_vs_discovery(preds_df, items_df, k=top_k)
    a2 = run_audit_2_cold_start_vs_returning(preds_df, k=top_k)
    a3 = run_audit_3_ctr_vs_margin(preds_df, alphas=DEFAULT_ALPHAS, k=top_k)

    figures_dir = reports_dir / "figures"
    plot_audit_1(a1, figures_dir / "audit_1_popularity_vs_discovery.png")
    plot_audit_2(a2, figures_dir / "audit_2_cold_start_vs_returning.png")
    plot_audit_3(a3, figures_dir / "audit_3_ctr_vs_margin_pareto.png")

    summary_df = pd.concat([a1, a2, a3], ignore_index=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(reports_dir / "tradeoff_audit_summary.csv", index=False)
    return summary_df


def main() -> None:
    """CLI entrypoint for the three-part business tradeoff audit."""
    load_dotenv()
    processed_dir = Path(os.getenv("PROCESSED_DATA_DIR", "data/processed"))
    reports_dir = Path(os.getenv("REPORTS_DIR", "reports"))
    parser = argparse.ArgumentParser(
        description="Run 3-part recommender tradeoff audit."
    )
    parser.add_argument(
        "--predictions-path",
        type=Path,
        default=processed_dir / "test_predictions.parquet",
    )
    parser.add_argument(
        "--items-path",
        type=Path,
        default=processed_dir / "items_enriched.parquet",
    )
    parser.add_argument("--reports-dir", type=Path, default=reports_dir)
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    summary = run_all_audits(
        predictions_path=args.predictions_path,
        items_path=args.items_path,
        reports_dir=args.reports_dir,
        top_k=args.top_k,
    )
    print(f"Saved tradeoff audit summary ({len(summary)} rows) and 3 PNG charts.")


if __name__ == "__main__":
    main()
