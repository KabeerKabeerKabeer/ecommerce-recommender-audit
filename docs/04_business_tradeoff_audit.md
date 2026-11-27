[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 03 Two-Stage Recommender & MLflow](03_two_stage_recommender_mlflow.md) | [05 Client Memo & Portfolio Polish →](05_client_memo_and_portfolio_polish.md)

# Milestone 4 — Executive Business Tradeoff Audit & Visualization

> **Project:** Two-Stage E-Commerce Recommender & Business Tradeoff Audit (`ECommerce-Recommender-Audit`)  
> **Milestone:** M4 (3 Matplotlib/Seaborn `Agg` Audits: Popularity vs. Discovery, Cold-Start vs. Returning, CTR vs. Gross Margin)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware Baseline:** Windows 11 · Intel Core i7-10510U (4C/8T) · 15.8 GB RAM (~4.5 GB free · <= 1.2 GB peak RSS) · CPU-only  
> **Shell & Toolchain:** Windows PowerShell 5.1 · Python 3.12.10 · `uv` 0.12.13

---

## Goal & Milestone 4 Checklist

**Goal:** Audit the Milestone 3 two-stage recommender across three commercial and behavioral tradeoffs using Matplotlib/Seaborn (`Agg` headless backend) and export executive-ready figures plus a tidy machine-readable summary (`reports/tradeoff_audit_summary.csv`).

- [ ] Verify Milestone 3 `data/processed/test_predictions.parquet` and Milestone 1 `data/processed/items_enriched.parquet` exist and match exact schemas.
- [ ] Implement `src/audit/__init__.py` and `src/audit/tradeoff_audit.py` with vectorized low-memory top-K selection and edge-case guards.
- [ ] Generate `reports/figures/audit_1_popularity_vs_discovery.png` (Gini, Catalog Coverage@10, Tail-Item Share@10, Mean Item Popularity@10).
- [ ] Generate `reports/figures/audit_2_cold_start_vs_returning.png` (Stratified `NDCG@10`, `Recall@10`, `HitRate@10` for `is_cold_start_user == 1` vs `0`).
- [ ] Generate `reports/figures/audit_3_ctr_vs_margin_pareto.png` (CTR vs. Expected Gross Margin Pareto frontier across `alpha` in `[0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]`).
- [ ] Export `reports/tradeoff_audit_summary.csv` and commit/push Milestone 4 artifacts to GitHub.

---

## Prerequisites (Complete Before Running Any Step)

### 1. Verify Milestone 3 Inputs on Disk

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$requiredInputs = @(
    "data\processed\test_predictions.parquet",
    "data\processed\items_enriched.parquet"
)
foreach ($rel in $requiredInputs) {
    $full = Join-Path $PWD $rel
    if (-not (Test-Path $full)) { throw "Missing prerequisite artifact: $rel" }
    if ((Get-Item $full).Length -eq 0) { throw "Empty prerequisite artifact: $rel" }
}
uv run python -c "import matplotlib, seaborn, pyarrow; print('Matplotlib:', matplotlib.__version__, 'Seaborn:', seaborn.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Visualization packages failed to import" }
```

### 2. Transparent Price & Margin Proxy Disclosure

RetailRocket anonymizes item attributes apart from `categoryid` and `available`, encoding numeric properties with an `'n'` prefix (`n15360.000`). In Milestone 1, `property == '790'` was extracted as a numeric `price_proxy` (`float32`, clamped `> 0.01` with category-median and global-median fallback), and paired with an explicit deterministic scenario `margin_rate` (`0.18`-`0.42`) to compute `expected_unit_margin = price_proxy * margin_rate`. Audit 3 evaluates relative ranking tradeoffs under this documented scenario assumption; production deployment replaces `margin_rate` with ERP unit gross margin.

---

## Exact Audit Formulas & Output Contract

### 1. Three Business Tradeoff Audits

1. **Audit 1 — Popularity Bias vs. Catalog Discovery (`reports/figures/audit_1_popularity_vs_discovery.png`):**
   - Compares `pop_score` (Popularity), `covis_score` (Co-Visitation), and `lgbm_score` (`LGBMRanker`) at `K=10` over the catalog of size $N_{\text{eff}} = \max(|I_{\text{catalog}}|, |I_{\text{rec}}|)$:
     - **Gini Coefficient@10:** $G(x) = \frac{\sum_{i=1}^{n} (2i - n - 1) x_{(i)}}{n \sum_{i=1}^{n} x_{(i)}}$ over sorted per-item recommendation counts across all $N_{\text{eff}}$ items (unrecommended items contribute $0$; guarded to `0.0` when empty or zero total).
     - **Catalog Coverage@10:** $|\text{unique recommended items}| / \max(1, N_{\text{eff}})$.
     - **Tail-Item Share@10 (Tie-Safe Rank Definition):** Merge `max(item_train_views)` onto unique `items_enriched["itemid"]` (missing items default to `0`), sort deterministically by `(item_train_views DESC, itemid ASC)`, designate the top `ceil(0.20 * N_catalog)` SKUs as **Head (Top 20%)** and the remaining **Bottom 80%** as **Tail**, then measure the fraction of top-10 recommendation slots occupied by Tail SKUs.
     - **Mean Item Popularity@10:** Mean `item_train_views` across all top-10 recommended pairs.

2. **Audit 2 — Cold-Start vs. Returning User Performance (`reports/figures/audit_2_cold_start_vs_returning.png`):**
   - Stratifies visitors by `is_cold_start_user == 1` (`cold_start`, `<= 1` train event) vs. `is_cold_start_user == 0` (`returning`, `>= 2` train events) across all four rankers (`pop_score`, `covis_score`, `svd_score`, `lgbm_score`), computing `ndcg_at_10`, `recall_at_10`, `hit_rate_at_10`, and `n_users` with empty-stratum and zero-relevant guards.

3. **Audit 3 — CTR Optimization vs. Expected Gross Margin (`reports/figures/audit_3_ctr_vs_margin_pareto.png`):**
   - Evaluates $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ under the reranking score:
     $$\text{score}(\alpha) = \alpha \cdot p_{\text{click\_proxy}} + (1 - \alpha) \cdot \text{norm}\!\left(p_{\text{click\_proxy}} \cdot \text{expected\_unit\_margin}\right)$$
   - Within each `visitorid`, `norm(x)` applies min-max scaling with an explicit zero-range guard (`0.0` whenever `max - min <= 1e-12`). Reports `expected_ctr_at_10`, `expected_gross_margin_at_10`, and `ndcg_at_10`.

### 2. Tidy CSV Schema: `reports/tradeoff_audit_summary.csv`

Exact 5-column long format:

```text
audit_name,segment,model_or_alpha,metric_name,metric_value
```

- `audit_name`: `audit_1_popularity_vs_discovery`, `audit_2_cold_start_vs_returning`, `audit_3_ctr_vs_margin_pareto`
- `segment`: `all`, `cold_start`, `returning`, `alpha_sweep`
- `model_or_alpha`: `pop_score`, `covis_score`, `svd_score`, `lgbm_score`, `alpha=0.0` .. `alpha=1.0`
- `metric_name`: `gini_at_10`, `catalog_coverage_at_10`, `tail_item_share_at_10`, `mean_item_train_views_at_10`, `ndcg_at_10`, `recall_at_10`, `hit_rate_at_10`, `n_users`, `expected_ctr_at_10`, `expected_gross_margin_at_10`

---

## Step-by-Step Implementation & Per-Step Verification

### Step 4.1 — Create `src/audit/__init__.py`

Canonical Python module:

```python
"""Executive business tradeoff audit package."""

from __future__ import annotations

from src.audit.tradeoff_audit import (
    compute_alpha_rerank_scores,
    compute_gini,
    run_all_audits,
    run_audit_1_popularity_vs_discovery,
    run_audit_2_cold_start_vs_returning,
    run_audit_3_ctr_vs_margin,
)

__all__ = [
    "compute_alpha_rerank_scores",
    "compute_gini",
    "run_all_audits",
    "run_audit_1_popularity_vs_discovery",
    "run_audit_2_cold_start_vs_returning",
    "run_audit_3_ctr_vs_margin",
]
```

Write `src/audit/__init__.py` in Windows PowerShell 5.1 (UTF-8 without BOM):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\audit\__init__.py"
$parentDir = Split-Path -Parent $outPath
if (-not (Test-Path $parentDir)) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }
$content = @'
"""Executive business tradeoff audit package."""

from __future__ import annotations

from src.audit.tradeoff_audit import (
    compute_alpha_rerank_scores,
    compute_gini,
    run_all_audits,
    run_audit_1_popularity_vs_discovery,
    run_audit_2_cold_start_vs_returning,
    run_audit_3_ctr_vs_margin,
)

__all__ = [
    "compute_alpha_rerank_scores",
    "compute_gini",
    "run_all_audits",
    "run_audit_1_popularity_vs_discovery",
    "run_audit_2_cold_start_vs_returning",
    "run_audit_3_ctr_vs_margin",
]
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
```

---

### Step 4.2 — Create `src/audit/tradeoff_audit.py`

Canonical Python module (`Agg` backend with `# noqa: E402` on `matplotlib.pyplot` and `seaborn` imports so `uv run ruff check .` exits cleanly):

```python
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

    ndcg = float(np.mean(np.where(idcg_arr > 0.0, dcg_arr / idcg_arr, 0.0)))
    recall = float(np.mean(np.where(rel_arr > 0.0, hits_arr / rel_arr, 0.0)))
    hit_rate = float(np.mean((hits_arr > 0.0).astype(np.float64)))
    return ndcg, recall, hit_rate, n_users


def run_audit_1_popularity_vs_discovery(
    preds_df: pd.DataFrame,
    items_df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Audit 1: Popularity concentration vs catalog coverage and tail discovery."""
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
    n_head = max(1, math.ceil(0.20 * n_catalog)) if n_catalog > 0 else 0
    tail_items = set(catalog_df.iloc[n_head:]["itemid"].tolist())
    catalog_set = set(catalog_df["itemid"].tolist())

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
            float(top_k["itemid"].isin(tail_items).mean()) if len(top_k) > 0 else 0.0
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
    """Compute alpha-blended CTR vs min-max normalized expected margin score."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    p_click = np.clip(
        preds_df["p_click_proxy"].to_numpy(dtype=np.float64), 0.0, 1.0
    )
    raw_ev = p_click * preds_df["expected_unit_margin"].to_numpy(dtype=np.float64)
    ev_series = pd.Series(raw_ev, index=preds_df.index)
    grp_min = ev_series.groupby(preds_df["visitorid"], sort=False).transform("min")
    grp_max = ev_series.groupby(preds_df["visitorid"], sort=False).transform("max")
    ev_range = grp_max - grp_min
    norm_ev = np.where(ev_range > 1e-12, (ev_series - grp_min) / ev_range, 0.0)
    blended = alpha * p_click + (1.0 - alpha) * norm_ev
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
        ("tail_item_share_at_10", "Bottom-80% Tail Share@10 (Higher = More Discovery)"),
        ("mean_item_train_views_at_10", "Mean Item Train Views@10"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.ravel(), panels, strict=True):
        vals = piv[col].to_numpy(dtype=np.float64)
        bars = ax.bar(labels, vals, color=colors, edgecolor="#1f2937", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", labelsize=10)
        for bar, val in zip(bars, vals, strict=True):
            fmt = f"{val:.3f}" if val < 10.0 else f"{val:,.1f}"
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
        {"cold_start": "Cold-Start (<=1 event)", "returning": "Returning (>=2 events)"}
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
    piv["alpha"] = piv["model_or_alpha"].str.replace("alpha=", "", regex=False).astype(
        float
    )
    piv = piv.sort_values("alpha").reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.plot(
        piv["expected_ctr_at_10"],
        piv["expected_gross_margin_at_10"],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
    )
    for _, row in piv.iterrows():
        ax1.annotate(
            f"a={row['alpha']:.1f}",
            (row["expected_ctr_at_10"], row["expected_gross_margin_at_10"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=9,
        )
    ax1.set_title("CTR vs. Expected Gross Margin Pareto Frontier", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Expected CTR Proxy @10", fontsize=10)
    ax1.set_ylabel("Expected Gross Margin @10 (Proxy Units)", fontsize=10)

    base_row = piv.loc[piv["alpha"] == piv["alpha"].max()].iloc[0]
    base_ctr = max(1e-9, float(base_row["expected_ctr_at_10"]))
    base_margin = max(1e-9, float(base_row["expected_gross_margin_at_10"]))
    ctr_delta = 100.0 * (piv["expected_ctr_at_10"] - base_ctr) / base_ctr
    margin_delta = 100.0 * (piv["expected_gross_margin_at_10"] - base_margin) / base_margin

    ax2.plot(piv["alpha"], ctr_delta, marker="s", label="CTR Proxy % vs a=1.0", color="#d95f02")
    ax2.plot(
        piv["alpha"],
        margin_delta,
        marker="^",
        label="Expected Margin % vs a=1.0",
        color="#1b9e77",
    )
    ax2.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax2.set_title("Relative Impact Across Alpha Weight", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Alpha (1.0 = Pure CTR, 0.0 = Pure Margin)", fontsize=10)
    ax2.set_ylabel("% Change vs. Pure CTR (alpha=1.0)", fontsize=10)
    ax2.legend(fontsize=9)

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
    parser = argparse.ArgumentParser(description="Run 3-part recommender tradeoff audit.")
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
```

Write `src/audit/tradeoff_audit.py` in Windows PowerShell 5.1 (UTF-8 without BOM) and verify syntax + Ruff:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\audit\tradeoff_audit.py"
$content = @'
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

    ndcg = float(np.mean(np.where(idcg_arr > 0.0, dcg_arr / idcg_arr, 0.0)))
    recall = float(np.mean(np.where(rel_arr > 0.0, hits_arr / rel_arr, 0.0)))
    hit_rate = float(np.mean((hits_arr > 0.0).astype(np.float64)))
    return ndcg, recall, hit_rate, n_users


def run_audit_1_popularity_vs_discovery(
    preds_df: pd.DataFrame,
    items_df: pd.DataFrame,
    k: int = 10,
) -> pd.DataFrame:
    """Audit 1: Popularity concentration vs catalog coverage and tail discovery."""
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
    n_head = max(1, math.ceil(0.20 * n_catalog)) if n_catalog > 0 else 0
    tail_items = set(catalog_df.iloc[n_head:]["itemid"].tolist())
    catalog_set = set(catalog_df["itemid"].tolist())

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
            float(top_k["itemid"].isin(tail_items).mean()) if len(top_k) > 0 else 0.0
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
    """Compute alpha-blended CTR vs min-max normalized expected margin score."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}.")
    p_click = np.clip(
        preds_df["p_click_proxy"].to_numpy(dtype=np.float64), 0.0, 1.0
    )
    raw_ev = p_click * preds_df["expected_unit_margin"].to_numpy(dtype=np.float64)
    ev_series = pd.Series(raw_ev, index=preds_df.index)
    grp_min = ev_series.groupby(preds_df["visitorid"], sort=False).transform("min")
    grp_max = ev_series.groupby(preds_df["visitorid"], sort=False).transform("max")
    ev_range = grp_max - grp_min
    norm_ev = np.where(ev_range > 1e-12, (ev_series - grp_min) / ev_range, 0.0)
    blended = alpha * p_click + (1.0 - alpha) * norm_ev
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
        ("tail_item_share_at_10", "Bottom-80% Tail Share@10 (Higher = More Discovery)"),
        ("mean_item_train_views_at_10", "Mean Item Train Views@10"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (col, title) in zip(axes.ravel(), panels, strict=True):
        vals = piv[col].to_numpy(dtype=np.float64)
        bars = ax.bar(labels, vals, color=colors, edgecolor="#1f2937", linewidth=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", labelsize=10)
        for bar, val in zip(bars, vals, strict=True):
            fmt = f"{val:.3f}" if val < 10.0 else f"{val:,.1f}"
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    ax1.plot(
        piv["expected_ctr_at_10"],
        piv["expected_gross_margin_at_10"],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
    )
    for _, row in piv.iterrows():
        ax1.annotate(
            f"a={row['alpha']:.1f}",
            (row["expected_ctr_at_10"], row["expected_gross_margin_at_10"]),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=9,
        )
    ax1.set_title(
        "CTR vs. Expected Gross Margin Pareto Frontier",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("Expected CTR Proxy @10", fontsize=10)
    ax1.set_ylabel("Expected Gross Margin @10 (Proxy Units)", fontsize=10)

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
        label="CTR Proxy % vs a=1.0",
        color="#d95f02",
    )
    ax2.plot(
        piv["alpha"],
        margin_delta,
        marker="^",
        label="Expected Margin % vs a=1.0",
        color="#1b9e77",
    )
    ax2.axhline(0.0, color="#6b7280", linestyle="--", linewidth=1.0)
    ax2.set_title(
        "Relative Impact Across Alpha Weight", fontsize=12, fontweight="bold"
    )
    ax2.set_xlabel("Alpha (1.0 = Pure CTR, 0.0 = Pure Margin)", fontsize=10)
    ax2.set_ylabel("% Change vs. Pure CTR (alpha=1.0)", fontsize=10)
    ax2.legend(fontsize=9)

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
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check src\audit
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for src\audit" }
```

---

### Step 4.3 — Execute Tradeoff Audit & Verify Figures + CSV

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.audit.tradeoff_audit
if ($LASTEXITCODE -ne 0) { throw "Tradeoff audit execution failed" }

$expectedFiles = @(
    "reports\tradeoff_audit_summary.csv",
    "reports\figures\audit_1_popularity_vs_discovery.png",
    "reports\figures\audit_2_cold_start_vs_returning.png",
    "reports\figures\audit_3_ctr_vs_margin_pareto.png"
)
foreach ($rel in $expectedFiles) {
    $full = Join-Path $PWD $rel
    if (-not (Test-Path $full)) { throw "Missing audit output: $rel" }
    if ((Get-Item $full).Length -eq 0) { throw "Empty audit output: $rel" }
}
Import-Csv (Join-Path $PWD "reports\tradeoff_audit_summary.csv") | Format-Table -AutoSize
```

---

## Expected Outputs & Zero-Fabrication Results Table

Record your observed outputs from `reports/tradeoff_audit_summary.csv` after running Step 4.3:

| Audit & Segment | Model / Alpha | Key Metrics (`@10`) | Observed Value |
|---|---|---|---|
| Audit 1 — Popularity vs. Discovery | `pop_score` vs `covis_score` vs `lgbm_score` | `gini_at_10` / `catalog_coverage_at_10` / `tail_item_share_at_10` | `[FILL AFTER RUNNING MILESTONE 4]` |
| Audit 2 — Cold-Start (`<= 1` event) | `pop_score` vs `lgbm_score` | `ndcg_at_10` / `recall_at_10` / `hit_rate_at_10` | `[FILL AFTER RUNNING MILESTONE 4]` |
| Audit 2 — Returning (`>= 2` events) | `pop_score` vs `lgbm_score` | `ndcg_at_10` / `recall_at_10` / `hit_rate_at_10` | `[FILL AFTER RUNNING MILESTONE 4]` |
| Audit 3 — CTR vs. Margin Pareto | `alpha=1.0` vs `alpha=0.5` vs `alpha=0.0` | `expected_ctr_at_10` / `expected_gross_margin_at_10` | `[FILL AFTER RUNNING MILESTONE 4]` |

---

## Milestone 4 Definition of Done (DoD)

- [ ] `uv run ruff check src\audit` exits `0`.
- [ ] `uv run python -m src.audit.tradeoff_audit` exits `0`.
- [ ] `reports/tradeoff_audit_summary.csv` exists with exact 5-column header `audit_name,segment,model_or_alpha,metric_name,metric_value` and zero `NaN` values.
- [ ] All three PNG charts (`audit_1_popularity_vs_discovery.png`, `audit_2_cold_start_vs_returning.png`, `audit_3_ctr_vs_margin_pareto.png`) exist in `reports/figures/` and render cleanly.

---

## Milestone 4 Git & GitHub Commit & Push (Side-by-Side Workflow)

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run ruff check src\audit
if ($LASTEXITCODE -ne 0) { throw "Ruff check failed on src\audit" }
git check-ignore -v data\processed\test_predictions.parquet
if ($LASTEXITCODE -ne 0) { throw "test_predictions.parquet is not ignored by .gitignore" }
git check-ignore -v reports\tradeoff_audit_summary.csv reports\figures\audit_1_popularity_vs_discovery.png reports\figures\audit_2_cold_start_vs_returning.png reports\figures\audit_3_ctr_vs_margin_pareto.png
if ($LASTEXITCODE -eq 0) { throw "reports/ audit outputs are unexpectedly ignored by .gitignore" }
git status --short
git add src\audit\__init__.py src\audit\tradeoff_audit.py reports\tradeoff_audit_summary.csv reports\figures\audit_1_popularity_vs_discovery.png reports\figures\audit_2_cold_start_vs_returning.png reports\figures\audit_3_ctr_vs_margin_pareto.png docs\04_business_tradeoff_audit.md
git status --short
git commit -m "feat(audit): add three executive business tradeoff audits and charts (M4)"
if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw "git push failed" }
git log -1 --stat
```

[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 03 Two-Stage Recommender & MLflow](03_two_stage_recommender_mlflow.md) | [05 Client Memo & Portfolio Polish →](05_client_memo_and_portfolio_polish.md)
