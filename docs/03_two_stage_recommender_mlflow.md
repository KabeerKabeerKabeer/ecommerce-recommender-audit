[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 02 Funnel & Cohort Analytics](02_funnel_and_cohort_analytics.md) | [04 Business Tradeoff Audit →](04_business_tradeoff_audit.md)

# Milestone 3 — Two-Stage Recommender & MLflow Tracking

> **Project:** Two-Stage E-Commerce Recommender & Business Tradeoff Audit (`ECommerce-Recommender-Audit`)  
> **Milestone:** M3 (Temporal Split, Stage 1 Co-Visitation + BM25 TruncatedSVD, Stage 2 `LGBMRanker`, MLflow `sqlite:///mlflow.db`)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware Baseline:** Windows 11 · Intel Core i7-10510U (4C/8T) · 15.8 GB RAM (~4.5 GB free · <= 2.5 GB peak RSS) · CPU-only  
> **Shell & Toolchain:** Windows PowerShell 5.1 · Python 3.12.10 · `uv` 0.12.13

---

## Goal & Milestone 3 Checklist

**Goal:** Build a leakage-free, memory-bounded two-stage recommender over RetailRocket (`2,756,101` events across `1,407,580` unique visitors and `~417,053` items): Stage 1 fast candidate generation (popularity fallback + chunked sparse time-decayed co-visitation + BM25 `TruncatedSVD`), followed by a `float32` feature engineering pipeline and Stage 2 `LGBMRanker` (`lambdarank`) tracked in MLflow (`sqlite:///mlflow.db`).

- [ ] Verify Milestone 2 Parquet artifacts (`events.parquet`, `items_enriched.parquet`, `category_tree.parquet`) exist and are non-empty.
- [ ] Implement `src/recommender/__init__.py` and `src/recommender/split.py` (4-window chronological split + stratified query sampling + `is_cold_start_user` flag).
- [ ] Implement `src/recommender/candidates.py` (chunked sparse co-visitation + BM25 `TruncatedSVD` + Stage 1 Recall@50/100 + optional `implicit` ALS helper).
- [ ] Implement `src/recommender/features.py` (21-feature `float32` matrix + graded relevance labels `0..3` without target leakage).
- [ ] Implement `src/recommender/ranker.py` (`LGBMRanker`, contiguous `visitorid` groups, Platt-calibrated `p_click_proxy`, MLflow 3.x tracking, 13-column `test_predictions.parquet`).
- [ ] Run `uv run python -m src.recommender.ranker`, inspect MLflow UI (`sqlite:///mlflow.db`), verify <= 2.5 GB peak RSS, and commit/push Milestone 3 to GitHub.

---

## Prerequisites (Complete Before Running Any Step)

### 1. Verify Milestone 2 Outputs on Disk

Run this Windows PowerShell 5.1 check before writing any recommender code:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$requiredInputs = @(
    "data\processed\events.parquet",
    "data\processed\items_enriched.parquet",
    "data\processed\category_tree.parquet",
    ".env.example"
)
foreach ($rel in $requiredInputs) {
    $full = Join-Path $PWD $rel
    if (-not (Test-Path $full)) { throw "Missing prerequisite from M1/M2: $rel" }
    if ((Get-Item $full).Length -eq 0) { throw "Empty prerequisite file: $rel" }
}
if (-not (Test-Path (Join-Path $PWD ".env"))) {
    Copy-Item (Join-Path $PWD ".env.example") (Join-Path $PWD ".env")
    Write-Output "Created .env from .env.example"
}
uv run python -c "import lightgbm, mlflow, scipy, sklearn; print('LGBM:', lightgbm.__version__, 'MLflow:', mlflow.__version__)"
if ($LASTEXITCODE -ne 0) { throw "Required ML dependencies failed to import via uv run" }
```

### 2. Memory Budget (`<= 2.5 GB` Peak RSS on 15.8 GB Laptop)

Under typical Windows 11 desktop usage (~4.5 GB free RAM), naive dense item-item matrices (`417K x 417K` `float32` = `696 GB`) or unbounded candidate explosions will crash with `MemoryError`. This pipeline enforces strict memory ceilings:

| Pipeline Stage | Memory Control Mechanism | Peak RAM Estimate |
|---|---|---|
| Event loading (`split.py`) | Read only `timestamp_ms, visitorid, itemid, event`; map `event` to `int8` immediately and drop string column | ~69 MB (`2.76M x 25 B`) |
| Sparse `R` user-item CSR | `float32` time-decayed weights, `int32` CSR indices | ~25 MB (`nnz <= 2.3M`) |
| Co-visitation `C = R^T R` | Cap each user to top `50` highest-weight items; multiply in `20,000`-item column chunks; prune rows to top `50` neighbors immediately | ~140 MB final CSR (~220 MB transient) |
| BM25 + `TruncatedSVD(64)` | In-place `float32` CSR scaling; query batches of `250` visitors (`250 x n_items` dot product + `np.argpartition`) | ~417 MB transient dot-product + ~90 MB factors |
| Candidate pool & Features | Cap `max_candidates=60` per visitor; stratified query caps (`40K` train, `15K` val, `30K` test); `float32` / `int32` / `int8` dtypes | ~126 MB (`1.5M x 84 B`) |
| `LGBMRanker` + Parquet output | `n_jobs=4`; explicit `del` + `gc.collect()` between windows; `test_predictions.parquet` (`<= 1.8M x 54 B`) | ~1.4–1.8 GB total process peak RSS |

### 3. Critical API Rules (MLflow 3.x, LightGBM 4.5+, Optional `implicit` ALS)

1. **MLflow 3.x on Windows:**
   - Use `sqlite:///mlflow.db` as tracking URI (never `file://` URIs, which trigger Windows path issues and MLflow 3.x filesystem tracking deprecation warnings).
   - Use `mlflow.lightgbm.log_model(lgb_model=ranker, name="lgbm_lambdarank", signature=signature, input_example=x_sample)` (`name=` replaces deprecated `artifact_path=`).
2. **LightGBM 4.5+ `LGBMRanker`:**
   - Rows MUST be sorted contiguously by `visitorid` ascending, and `group` MUST be an integer array of per-visitor candidate counts whose sum equals `len(X)`.
   - Use `objective="lambdarank"`, `metric="ndcg"`, `eval_at=[5, 10]`, `label_gain=[0, 1, 3, 7]` (matching graded labels `0, 1, 2, 3`), and `n_jobs=4`.
3. **Optional `implicit` 0.7.3 ALS Note:**
   - The primary Stage 1 pipeline uses pure `scipy.sparse` co-visitation + `sklearn.decomposition.TruncatedSVD` so zero native C++/OpenMP runtime installation is required.
   - If you optionally wish to benchmark `implicit.als.AlternatingLeastSquares` (`implicit==0.7.3`), its Windows wheel uses OpenMP and requires `vcomp140.dll` from Microsoft Visual C++ 2015-2022 Redistributable:
     ```powershell
     # Optional only (NOT required for primary Stage 1 pipeline):
     winget install --id Microsoft.VCRedist.2015+.x64 -e
     uv pip install implicit==0.7.3
     ```
     The `fit_optional_implicit_als` helper in `src/recommender/candidates.py` expects `(n_users, n_items)` CSR and raises an actionable message if `implicit` or `vcomp140.dll` is absent.

---

## Exact Schemas & Contracts

### 1. Output Parquet Contract: `data/processed/test_predictions.parquet` (13 Columns)

Consumed directly by Milestone 4 (`src/audit/tradeoff_audit.py`):

| Column | PyArrow / Pandas Dtype | Definition |
|---|---|---|
| `visitorid` | `int64` | Sampled test visitor ID (contiguously sorted ascending) |
| `itemid` | `int64` | Candidate item ID |
| `label` | `int8` | Graded relevance in test window (`0`=none, `1`=view, `2`=addtocart, `3`=transaction) |
| `is_cold_start_user` | `int8` | `1` if visitor had `<= 1` event in `test_history`, else `0` |
| `pop_score` | `float32` | Normalized log-decayed popularity score in `[0, 1]` |
| `covis_score` | `float32` | Stage 1 sparse time-decayed co-visitation score |
| `svd_score` | `float32` | Stage 1 BM25 + `TruncatedSVD` dot-product score |
| `lgbm_score` | `float32` | Stage 2 `LGBMRanker` raw predicted relevance score |
| `p_click_proxy` | `float32` | Platt-calibrated click/engagement probability proxy in `[1e-6, 1 - 1e-6]` |
| `price_proxy` | `float32` | From `items_enriched.parquet` (`property == '790'` numeric index) |
| `margin_rate` | `float32` | Deterministic scenario margin rate (`0.18`-`0.42`) from `items_enriched.parquet` |
| `expected_unit_margin` | `float32` | `price_proxy * margin_rate` |
| `item_train_views` | `int32` | Count of `view` events for the item in `test_history` |

### 2. Model & Metrics Artifacts

- `models/lgbm_lambdarank.txt` — LightGBM booster text dump (`ranker.booster_.save_model(str(model_txt_path))`), excluded from Git.
- `reports/recommender_metrics.json` — Tracked JSON summary containing `run_date`, `peak_rss_mb`, `split`, `stage1_recall`, `stage2_ranking` (`popularity_baseline`, `covisitation_only`, `svd_bm25_only`, `lgbm_lambdarank`), and `by_segment` (`cold_start` vs `returning`).

---

## Step-by-Step Implementation & Per-Step Verification

### Step 3.1 — Create `src/recommender/__init__.py`

Canonical Python module:

```python
"""Two-stage e-commerce recommender package for RetailRocket."""

from __future__ import annotations

EVENT_TO_CODE: dict[str, int] = {
    "view": 1,
    "addtocart": 2,
    "transaction": 3,
}

EVENT_WEIGHTS: dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 5.0,
}

LABEL_GAIN: list[int] = [0, 1, 3, 7]

__all__ = ["EVENT_TO_CODE", "EVENT_WEIGHTS", "LABEL_GAIN"]
```

Write the file in Windows PowerShell 5.1 (UTF-8 without BOM) and verify syntax + lint:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\recommender\__init__.py"
$parentDir = Split-Path -Parent $outPath
if (-not (Test-Path $parentDir)) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }
$content = @'
"""Two-stage e-commerce recommender package for RetailRocket."""

from __future__ import annotations

EVENT_TO_CODE: dict[str, int] = {
    "view": 1,
    "addtocart": 2,
    "transaction": 3,
}

EVENT_WEIGHTS: dict[int, float] = {
    1: 1.0,
    2: 3.0,
    3: 5.0,
}

LABEL_GAIN: list[int] = [0, 1, 3, 7]

__all__ = ["EVENT_TO_CODE", "EVENT_WEIGHTS", "LABEL_GAIN"]
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check $outPath
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for $outPath" }
```

---

### Step 3.2 — Create `src/recommender/split.py`

Implements the 4-window chronological split (`ranker_history`, `ranker_target`, `val_target`, `test_target`) so Stage 1 retrievers never memorize Stage 2 `LGBMRanker` training labels, plus stratified query sampling and `is_cold_start_user` labeling:

```python
"""Leakage-free 4-window chronological splitting and query sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommender import EVENT_TO_CODE


@dataclass(slots=True)
class TemporalSplits:
    """Four-window chronological splits for two-stage recommender training."""

    ranker_history: pd.DataFrame
    ranker_target: pd.DataFrame
    val_history: pd.DataFrame
    val_target: pd.DataFrame
    test_history: pd.DataFrame
    test_target: pd.DataFrame
    cutoffs: dict[str, int]


def load_and_split_events(events_path: Path) -> TemporalSplits:
    """Load events.parquet and construct a 4-window chronological split.

    Windows by timestamp quantiles [0.56, 0.70, 0.85]:
      - ranker_history: [t_min, t_ranker_split)
      - ranker_target:  [t_ranker_split, t_val_start)
      - val_history:    [t_min, t_val_start)
      - val_target:     [t_val_start, t_test_start)
      - test_history:   [t_min, t_test_start)
      - test_target:    [t_test_start, t_max]

    Falls back to sorted row-index boundaries when timestamp ties collapse slices.
    """
    df = pd.read_parquet(
        events_path,
        columns=["timestamp_ms", "visitorid", "itemid", "event"],
    )
    df["event_code"] = (
        df["event"].map(EVENT_TO_CODE).fillna(1).astype(np.int8)
    )
    df = df.drop(columns=["event"])
    df["timestamp_ms"] = df["timestamp_ms"].astype(np.int64)
    df["visitorid"] = df["visitorid"].astype(np.int64)
    df["itemid"] = df["itemid"].astype(np.int64)
    df = df.sort_values(
        ["timestamp_ms", "visitorid", "itemid"],
        kind="mergesort",
    ).reset_index(drop=True)

    n_rows = len(df)
    if n_rows < 4:
        raise ValueError(f"Expected at least 4 events to split, got {n_rows}.")

    ts = df["timestamp_ms"].to_numpy(dtype=np.int64)
    q1, q2, q3 = (int(x) for x in np.quantile(ts, [0.56, 0.70, 0.85]))

    valid_ts_split = ts[0] < q1 < q2 < q3 <= ts[-1]
    if valid_ts_split:
        m_hist = ts < q1
        m_rtgt = (ts >= q1) & (ts < q2)
        m_vtgt = (ts >= q2) & (ts < q3)
        m_ttgt = ts >= q3
        valid_ts_split = bool(
            m_hist.any() and m_rtgt.any() and m_vtgt.any() and m_ttgt.any()
        )

    if valid_ts_split:
        ranker_history = df.loc[m_hist].reset_index(drop=True)
        ranker_target = df.loc[m_rtgt].reset_index(drop=True)
        val_history = df.loc[ts < q2].reset_index(drop=True)
        val_target = df.loc[m_vtgt].reset_index(drop=True)
        test_history = df.loc[ts < q3].reset_index(drop=True)
        test_target = df.loc[m_ttgt].reset_index(drop=True)
        cutoffs = {
            "t_min": int(ts[0]),
            "t_ranker_split": q1,
            "t_val_start": q2,
            "t_test_start": q3,
            "t_max": int(ts[-1]),
        }
    else:
        i1 = max(1, min(n_rows - 3, int(0.56 * n_rows)))
        i2 = max(i1 + 1, min(n_rows - 2, int(0.70 * n_rows)))
        i3 = max(i2 + 1, min(n_rows - 1, int(0.85 * n_rows)))
        ranker_history = df.iloc[:i1].reset_index(drop=True)
        ranker_target = df.iloc[i1:i2].reset_index(drop=True)
        val_history = df.iloc[:i2].reset_index(drop=True)
        val_target = df.iloc[i2:i3].reset_index(drop=True)
        test_history = df.iloc[:i3].reset_index(drop=True)
        test_target = df.iloc[i3:].reset_index(drop=True)
        cutoffs = {
            "t_min": int(ts[0]),
            "t_ranker_split": int(ts[i1]),
            "t_val_start": int(ts[i2]),
            "t_test_start": int(ts[i3]),
            "t_max": int(ts[-1]),
        }

    return TemporalSplits(
        ranker_history=ranker_history,
        ranker_target=ranker_target,
        val_history=val_history,
        val_target=val_target,
        test_history=test_history,
        test_target=test_target,
        cutoffs=cutoffs,
    )


def sample_query_visitors(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    max_queries: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample target visitors with stratified cold-start vs returning balance.

    is_cold_start_user == 1 when visitor has <= 1 event in history_df, else 0.
    """
    unique_visitors = np.sort(target_df["visitorid"].unique().astype(np.int64))
    hist_counts = history_df.groupby("visitorid", sort=False).size()
    user_hist_events = hist_counts.reindex(unique_visitors, fill_value=0).to_numpy(
        dtype=np.int32
    )
    is_cold = (user_hist_events <= 1).astype(np.int8)

    if len(unique_visitors) > max_queries > 0:
        rng = np.random.default_rng(seed)
        cold_mask = is_cold == 1
        cold_idx = np.flatnonzero(cold_mask)
        ret_idx = np.flatnonzero(~cold_mask)
        total = len(unique_visitors)

        if len(cold_idx) > 0 and len(ret_idx) > 0:
            min_stratum = max(1, int(0.10 * max_queries))
            prop_cold = int(round(max_queries * (len(cold_idx) / total)))
            n_cold = min(len(cold_idx), max(min_stratum, prop_cold))
            n_ret = min(len(ret_idx), max_queries - n_cold)
            if n_cold + n_ret < max_queries:
                extra_cold = min(len(cold_idx) - n_cold, max_queries - n_cold - n_ret)
                n_cold += extra_cold
            sel_cold = rng.choice(cold_idx, size=n_cold, replace=False)
            sel_ret = rng.choice(ret_idx, size=n_ret, replace=False)
            selected_idx = np.sort(np.concatenate([sel_cold, sel_ret]))
        else:
            selected_idx = np.sort(
                rng.choice(np.arange(total), size=max_queries, replace=False)
            )

        unique_visitors = unique_visitors[selected_idx]
        user_hist_events = user_hist_events[selected_idx]
        is_cold = is_cold[selected_idx]

    return pd.DataFrame(
        {
            "visitorid": unique_visitors,
            "is_cold_start_user": is_cold,
            "user_hist_events": user_hist_events,
        }
    )
```

Write `src/recommender/split.py` and verify:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\recommender\split.py"
$content = @'
"""Leakage-free 4-window chronological splitting and query sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.recommender import EVENT_TO_CODE


@dataclass(slots=True)
class TemporalSplits:
    """Four-window chronological splits for two-stage recommender training."""

    ranker_history: pd.DataFrame
    ranker_target: pd.DataFrame
    val_history: pd.DataFrame
    val_target: pd.DataFrame
    test_history: pd.DataFrame
    test_target: pd.DataFrame
    cutoffs: dict[str, int]


def load_and_split_events(events_path: Path) -> TemporalSplits:
    """Load events.parquet and construct a 4-window chronological split.

    Windows by timestamp quantiles [0.56, 0.70, 0.85]:
      - ranker_history: [t_min, t_ranker_split)
      - ranker_target:  [t_ranker_split, t_val_start)
      - val_history:    [t_min, t_val_start)
      - val_target:     [t_val_start, t_test_start)
      - test_history:   [t_min, t_test_start)
      - test_target:    [t_test_start, t_max]

    Falls back to sorted row-index boundaries when timestamp ties collapse slices.
    """
    df = pd.read_parquet(
        events_path,
        columns=["timestamp_ms", "visitorid", "itemid", "event"],
    )
    df["event_code"] = (
        df["event"].map(EVENT_TO_CODE).fillna(1).astype(np.int8)
    )
    df = df.drop(columns=["event"])
    df["timestamp_ms"] = df["timestamp_ms"].astype(np.int64)
    df["visitorid"] = df["visitorid"].astype(np.int64)
    df["itemid"] = df["itemid"].astype(np.int64)
    df = df.sort_values(
        ["timestamp_ms", "visitorid", "itemid"],
        kind="mergesort",
    ).reset_index(drop=True)

    n_rows = len(df)
    if n_rows < 4:
        raise ValueError(f"Expected at least 4 events to split, got {n_rows}.")

    ts = df["timestamp_ms"].to_numpy(dtype=np.int64)
    q1, q2, q3 = (int(x) for x in np.quantile(ts, [0.56, 0.70, 0.85]))

    valid_ts_split = ts[0] < q1 < q2 < q3 <= ts[-1]
    if valid_ts_split:
        m_hist = ts < q1
        m_rtgt = (ts >= q1) & (ts < q2)
        m_vtgt = (ts >= q2) & (ts < q3)
        m_ttgt = ts >= q3
        valid_ts_split = bool(
            m_hist.any() and m_rtgt.any() and m_vtgt.any() and m_ttgt.any()
        )

    if valid_ts_split:
        ranker_history = df.loc[m_hist].reset_index(drop=True)
        ranker_target = df.loc[m_rtgt].reset_index(drop=True)
        val_history = df.loc[ts < q2].reset_index(drop=True)
        val_target = df.loc[m_vtgt].reset_index(drop=True)
        test_history = df.loc[ts < q3].reset_index(drop=True)
        test_target = df.loc[m_ttgt].reset_index(drop=True)
        cutoffs = {
            "t_min": int(ts[0]),
            "t_ranker_split": q1,
            "t_val_start": q2,
            "t_test_start": q3,
            "t_max": int(ts[-1]),
        }
    else:
        i1 = max(1, min(n_rows - 3, int(0.56 * n_rows)))
        i2 = max(i1 + 1, min(n_rows - 2, int(0.70 * n_rows)))
        i3 = max(i2 + 1, min(n_rows - 1, int(0.85 * n_rows)))
        ranker_history = df.iloc[:i1].reset_index(drop=True)
        ranker_target = df.iloc[i1:i2].reset_index(drop=True)
        val_history = df.iloc[:i2].reset_index(drop=True)
        val_target = df.iloc[i2:i3].reset_index(drop=True)
        test_history = df.iloc[:i3].reset_index(drop=True)
        test_target = df.iloc[i3:].reset_index(drop=True)
        cutoffs = {
            "t_min": int(ts[0]),
            "t_ranker_split": int(ts[i1]),
            "t_val_start": int(ts[i2]),
            "t_test_start": int(ts[i3]),
            "t_max": int(ts[-1]),
        }

    return TemporalSplits(
        ranker_history=ranker_history,
        ranker_target=ranker_target,
        val_history=val_history,
        val_target=val_target,
        test_history=test_history,
        test_target=test_target,
        cutoffs=cutoffs,
    )


def sample_query_visitors(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    max_queries: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample target visitors with stratified cold-start vs returning balance.

    is_cold_start_user == 1 when visitor has <= 1 event in history_df, else 0.
    """
    unique_visitors = np.sort(target_df["visitorid"].unique().astype(np.int64))
    hist_counts = history_df.groupby("visitorid", sort=False).size()
    user_hist_events = hist_counts.reindex(unique_visitors, fill_value=0).to_numpy(
        dtype=np.int32
    )
    is_cold = (user_hist_events <= 1).astype(np.int8)

    if len(unique_visitors) > max_queries > 0:
        rng = np.random.default_rng(seed)
        cold_mask = is_cold == 1
        cold_idx = np.flatnonzero(cold_mask)
        ret_idx = np.flatnonzero(~cold_mask)
        total = len(unique_visitors)

        if len(cold_idx) > 0 and len(ret_idx) > 0:
            min_stratum = max(1, int(0.10 * max_queries))
            prop_cold = int(round(max_queries * (len(cold_idx) / total)))
            n_cold = min(len(cold_idx), max(min_stratum, prop_cold))
            n_ret = min(len(ret_idx), max_queries - n_cold)
            if n_cold + n_ret < max_queries:
                extra_cold = min(len(cold_idx) - n_cold, max_queries - n_cold - n_ret)
                n_cold += extra_cold
            sel_cold = rng.choice(cold_idx, size=n_cold, replace=False)
            sel_ret = rng.choice(ret_idx, size=n_ret, replace=False)
            selected_idx = np.sort(np.concatenate([sel_cold, sel_ret]))
        else:
            selected_idx = np.sort(
                rng.choice(np.arange(total), size=max_queries, replace=False)
            )

        unique_visitors = unique_visitors[selected_idx]
        user_hist_events = user_hist_events[selected_idx]
        is_cold = is_cold[selected_idx]

    return pd.DataFrame(
        {
            "visitorid": unique_visitors,
            "is_cold_start_user": is_cold,
            "user_hist_events": user_hist_events,
        }
    )
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check $outPath
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for $outPath" }
```

---

### Step 3.3 — Create `src/recommender/candidates.py`

Implements `Stage1Retriever` (popularity baseline + chunked sparse time-decayed co-visitation + BM25-weighted `TruncatedSVD` with dynamic `n_components` clamping for small datasets), Stage 1 `Recall@50`/`Recall@100`, and the optional `implicit` ALS helper:

```python
"""Stage 1 candidate generation: popularity, sparse co-visitation, and BM25 SVD."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.recommender import EVENT_WEIGHTS


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k indices sorted by descending score without full sort."""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int32)
    eff_k = min(k, n)
    if eff_k == n:
        return np.argsort(-scores, kind="mergesort").astype(np.int32)
    part = np.argpartition(-scores, eff_k - 1)[:eff_k]
    order = np.argsort(-scores[part], kind="mergesort")
    return part[order].astype(np.int32)


def _prune_csr_rows_topk(
    mat: sparse.csr_matrix,
    k: int,
    zero_diag_offset: int = -1,
) -> sparse.csr_matrix:
    """Keep at most top-k nonzero entries per row in a CSR matrix."""
    n_rows, n_cols = mat.shape
    indptr = np.zeros(n_rows + 1, dtype=np.int32)
    indices_list: list[np.ndarray] = []
    data_list: list[np.ndarray] = []

    for row in range(n_rows):
        start = mat.indptr[row]
        end = mat.indptr[row + 1]
        cols = mat.indices[start:end]
        vals = mat.data[start:end]
        if zero_diag_offset >= 0:
            diag_col = zero_diag_offset + row
            mask = cols != diag_col
            cols = cols[mask]
            vals = vals[mask]
        if len(vals) > k:
            top_local = np.argpartition(-vals, k - 1)[:k]
            order = np.argsort(cols[top_local])
            cols = cols[top_local][order]
            vals = vals[top_local][order]
        indices_list.append(cols.astype(np.int32, copy=False))
        data_list.append(vals.astype(np.float32, copy=False))
        indptr[row + 1] = indptr[row] + len(cols)

    all_indices = (
        np.concatenate(indices_list) if indices_list else np.empty(0, dtype=np.int32)
    )
    all_data = (
        np.concatenate(data_list) if data_list else np.empty(0, dtype=np.float32)
    )
    return sparse.csr_matrix((all_data, all_indices, indptr), shape=(n_rows, n_cols))


def _apply_bm25_weights(
    mat: sparse.csr_matrix,
    k1: float = 1.2,
    b: float = 0.75,
) -> sparse.csr_matrix:
    """Compute BM25-scaled float32 CSR matrix without dense allocations."""
    n_users, n_items = mat.shape
    if mat.nnz == 0:
        return mat.copy()

    coo = mat.tocoo()
    df = np.bincount(coo.col, minlength=n_items).astype(np.float32)
    idf = (np.log((n_users + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)

    row_len = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    avg_len = max(1e-6, float(row_len.mean()))
    norm_len = (1.0 - b) + b * (row_len[coo.row] / avg_len)

    tf = coo.data.astype(np.float32)
    scaled = idf[coo.col] * (tf * (k1 + 1.0)) / (tf + k1 * norm_len + 1e-6)
    return sparse.csr_matrix(
        (scaled.astype(np.float32), (coo.row, coo.col)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


class Stage1Retriever:
    """Memory-bounded Stage 1 candidate generator and scorer."""

    def __init__(self) -> None:
        self.user_vocab: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_vocab: np.ndarray = np.empty(0, dtype=np.int64)
        self.r_csr: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.r_bm25: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.covis_csr: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.pop_score_vec: np.ndarray = np.empty(0, dtype=np.float32)
        self.top_pop_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.svd: TruncatedSVD | None = None
        self.item_factors: np.ndarray | None = None

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        cutoff_ms: int,
        half_life_days: float = 14.0,
        n_svd_components: int = 64,
        covis_top_neighbors: int = 50,
        max_user_items_covis: int = 50,
        chunk_size: int = 20_000,
        seed: int = 42,
    ) -> Stage1Retriever:
        """Fit popularity, chunked sparse co-visitation, and BM25 TruncatedSVD."""
        self.user_vocab = np.sort(history_df["visitorid"].unique().astype(np.int64))
        self.item_vocab = np.sort(history_df["itemid"].unique().astype(np.int64))
        n_users = len(self.user_vocab)
        n_items = len(self.item_vocab)
        if n_users == 0 or n_items == 0:
            raise ValueError("Cannot fit Stage1Retriever on empty history_df.")

        u_idx = np.searchsorted(
            self.user_vocab, history_df["visitorid"].to_numpy(dtype=np.int64)
        ).astype(np.int32)
        i_idx = np.searchsorted(
            self.item_vocab, history_df["itemid"].to_numpy(dtype=np.int64)
        ).astype(np.int32)

        codes = history_df["event_code"].to_numpy(dtype=np.int8)
        base_w = np.where(
            codes == 3,
            EVENT_WEIGHTS[3],
            np.where(codes == 2, EVENT_WEIGHTS[2], EVENT_WEIGHTS[1]),
        ).astype(np.float32)
        age_days = np.clip(
            (cutoff_ms - history_df["timestamp_ms"].to_numpy(dtype=np.int64))
            / 86_400_000.0,
            0.0,
            365.0,
        ).astype(np.float32)
        decay = np.power(0.5, age_days / float(half_life_days)).astype(np.float32)
        weights = (base_w * decay).astype(np.float32)

        self.r_csr = sparse.csr_matrix(
            (weights, (u_idx, i_idx)),
            shape=(n_users, n_items),
            dtype=np.float32,
        )
        self.r_csr.sum_duplicates()

        pop_raw = np.asarray(self.r_csr.sum(axis=0)).ravel().astype(np.float32)
        pop_log = np.log1p(np.maximum(pop_raw, 0.0))
        max_pop = max(1e-6, float(pop_log.max()))
        self.pop_score_vec = (pop_log / max_pop).astype(np.float32)

        avail_map = (
            items_df.drop_duplicates("itemid")
            .set_index("itemid")["available"]
            .reindex(self.item_vocab, fill_value=1)
            .to_numpy(dtype=np.int8)
        )
        pop_rank_scores = self.pop_score_vec.copy()
        if np.any(avail_map == 1):
            pop_rank_scores = np.where(
                avail_map == 1,
                pop_rank_scores + 1.0,
                pop_rank_scores,
            ).astype(np.float32)
        self.top_pop_idx = _top_k_indices(pop_rank_scores, min(100, n_items))

        r_capped = _prune_csr_rows_topk(self.r_csr, k=max_user_items_covis)
        row_norms = np.sqrt(
            np.asarray(r_capped.power(2).sum(axis=1)).ravel() + 1e-8
        ).astype(np.float32)
        r_norm = sparse.diags(1.0 / row_norms, format="csr", dtype=np.float32) @ r_capped

        covis_chunks: list[sparse.csr_matrix] = []
        for start in range(0, n_items, chunk_size):
            end = min(n_items, start + chunk_size)
            raw_chunk = (r_norm[:, start:end].T @ r_norm).tocsr()
            pruned = _prune_csr_rows_topk(
                raw_chunk,
                k=covis_top_neighbors,
                zero_diag_offset=start,
            )
            covis_chunks.append(pruned)
        self.covis_csr = sparse.vstack(covis_chunks, format="csr").astype(np.float32)

        self.r_bm25 = _apply_bm25_weights(self.r_csr)
        eff_k = min(n_svd_components, max(1, min(n_users, n_items) - 1))
        if min(n_users, n_items) <= 1:
            self.svd = None
            self.item_factors = None
        else:
            self.svd = TruncatedSVD(n_components=eff_k, random_state=seed)
            self.svd.fit(self.r_bm25)
            self.item_factors = self.svd.components_.T.astype(np.float32)

        return self

    def _lookup_user_positions(self, visitor_ids: np.ndarray) -> np.ndarray:
        """Map visitor IDs to row index in user_vocab, or -1 if unseen."""
        pos = np.searchsorted(self.user_vocab, visitor_ids)
        valid = (pos < len(self.user_vocab)) & (
            self.user_vocab[np.minimum(pos, len(self.user_vocab) - 1)] == visitor_ids
        )
        return np.where(valid, pos, -1).astype(np.int32)

    def retrieve_candidates(
        self,
        query_visitors_df: pd.DataFrame,
        max_candidates: int = 60,
        top_k_per_channel: int = 50,
        batch_size: int = 250,
    ) -> pd.DataFrame:
        """Generate bounded multi-channel candidates with 3-channel scores and ranks."""
        visitors = np.sort(query_visitors_df["visitorid"].unique().astype(np.int64))
        u_pos = self._lookup_user_positions(visitors)

        pop_pool = self.top_pop_idx[: min(30, len(self.top_pop_idx))]
        pop_cold_pool = self.top_pop_idx[: min(max_candidates, len(self.top_pop_idx))]
        pop_rank_lookup = {int(idx): float(r + 1) for r, idx in enumerate(self.top_pop_idx)}

        out_visitors: list[np.ndarray] = []
        out_items: list[np.ndarray] = []
        out_pop_s: list[np.ndarray] = []
        out_covis_s: list[np.ndarray] = []
        out_svd_s: list[np.ndarray] = []
        out_pop_r: list[np.ndarray] = []
        out_covis_r: list[np.ndarray] = []
        out_svd_r: list[np.ndarray] = []

        unseen_mask = u_pos < 0
        if np.any(unseen_mask):
            cold_visitors = visitors[unseen_mask]
            k_c = len(pop_cold_pool)
            cold_items = self.item_vocab[pop_cold_pool]
            cold_pop_s = self.pop_score_vec[pop_cold_pool]
            cold_ranks = np.arange(1, k_c + 1, dtype=np.float32)

            out_visitors.append(np.repeat(cold_visitors, k_c))
            out_items.append(np.tile(cold_items, len(cold_visitors)))
            out_pop_s.append(np.tile(cold_pop_s, len(cold_visitors)))
            out_covis_s.append(np.zeros(len(cold_visitors) * k_c, dtype=np.float32))
            out_svd_s.append(np.zeros(len(cold_visitors) * k_c, dtype=np.float32))
            out_pop_r.append(np.tile(cold_ranks, len(cold_visitors)))
            out_covis_r.append(np.full(len(cold_visitors) * k_c, 999.0, dtype=np.float32))
            out_svd_r.append(np.full(len(cold_visitors) * k_c, 999.0, dtype=np.float32))

        seen_visitors = visitors[~unseen_mask]
        seen_pos = u_pos[~unseen_mask]
        for start in range(0, len(seen_visitors), batch_size):
            end = min(len(seen_visitors), start + batch_size)
            v_batch = seen_visitors[start:end]
            p_batch = seen_pos[start:end]

            r_batch = self.r_csr[p_batch]
            covis_batch = (r_batch @ self.covis_csr).tocsr()

            if self.svd is not None and self.item_factors is not None:
                u_emb = self.svd.transform(self.r_bm25[p_batch]).astype(np.float32)
                svd_dense = (u_emb @ self.item_factors.T).astype(np.float32)
            else:
                u_emb = None
                svd_dense = None

            for row_i, vid in enumerate(v_batch):
                c_start = covis_batch.indptr[row_i]
                c_end = covis_batch.indptr[row_i + 1]
                c_cols = covis_batch.indices[c_start:c_end]
                c_vals = covis_batch.data[c_start:c_end]
                c_top_local = _top_k_indices(c_vals, top_k_per_channel)
                c_top_idx = c_cols[c_top_local]
                covis_map = {
                    int(col): (float(val), float(rk + 1))
                    for rk, (col, val) in enumerate(
                        zip(c_top_idx, c_vals[c_top_local], strict=True)
                    )
                }

                if svd_dense is not None:
                    s_row = svd_dense[row_i]
                    s_top_idx = _top_k_indices(s_row, top_k_per_channel)
                    svd_rank_map = {
                        int(idx): float(rk + 1) for rk, idx in enumerate(s_top_idx)
                    }
                else:
                    s_row = None
                    s_top_idx = np.empty(0, dtype=np.int32)
                    svd_rank_map = {}

                union_idx = np.unique(
                    np.concatenate(
                        [
                            pop_pool,
                            c_top_idx[: min(40, len(c_top_idx))],
                            s_top_idx[: min(40, len(s_top_idx))],
                        ]
                    )
                ).astype(np.int32)

                rrf_scores = np.empty(len(union_idx), dtype=np.float32)
                for j, idx in enumerate(union_idx):
                    key = int(idx)
                    r_cov = covis_map.get(key, (0.0, 999.0))[1]
                    r_svd = svd_rank_map.get(key, 999.0)
                    r_pop = pop_rank_lookup.get(key, 999.0)
                    rrf_scores[j] = (
                        1.0 / (60.0 + r_cov)
                        + 1.0 / (60.0 + r_svd)
                        + 0.5 / (60.0 + r_pop)
                    )

                keep_pos = _top_k_indices(rrf_scores, max_candidates)
                chosen = union_idx[keep_pos]
                k_u = len(chosen)

                cov_scores = np.array(
                    [covis_map.get(int(idx), (0.0, 999.0))[0] for idx in chosen],
                    dtype=np.float32,
                )
                cov_ranks = np.array(
                    [covis_map.get(int(idx), (0.0, 999.0))[1] for idx in chosen],
                    dtype=np.float32,
                )
                if u_emb is not None and self.item_factors is not None:
                    svd_scores = (self.item_factors[chosen] @ u_emb[row_i]).astype(
                        np.float32
                    )
                else:
                    svd_scores = np.zeros(k_u, dtype=np.float32)
                svd_ranks = np.array(
                    [svd_rank_map.get(int(idx), 999.0) for idx in chosen],
                    dtype=np.float32,
                )
                pop_ranks = np.array(
                    [pop_rank_lookup.get(int(idx), 999.0) for idx in chosen],
                    dtype=np.float32,
                )

                out_visitors.append(np.full(k_u, vid, dtype=np.int64))
                out_items.append(self.item_vocab[chosen])
                out_pop_s.append(self.pop_score_vec[chosen])
                out_covis_s.append(cov_scores)
                out_svd_s.append(svd_scores)
                out_pop_r.append(pop_ranks)
                out_covis_r.append(cov_ranks)
                out_svd_r.append(svd_ranks)

        df = pd.DataFrame(
            {
                "visitorid": np.concatenate(out_visitors),
                "itemid": np.concatenate(out_items),
                "pop_score": np.concatenate(out_pop_s),
                "covis_score": np.concatenate(out_covis_s),
                "svd_score": np.concatenate(out_svd_s),
                "pop_rank": np.concatenate(out_pop_r),
                "covis_rank": np.concatenate(out_covis_r),
                "svd_rank": np.concatenate(out_svd_r),
            }
        )
        return df.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
            drop=True
        )

    def evaluate_stage1_recall(
        self,
        query_visitors_df: pd.DataFrame,
        target_df: pd.DataFrame,
        max_eval_queries: int = 5_000,
        batch_size: int = 250,
    ) -> dict[str, float]:
        """Compute Stage 1 Recall@50 per channel and Union Recall@100."""
        visitors = np.sort(query_visitors_df["visitorid"].unique().astype(np.int64))
        if len(visitors) > max_eval_queries > 0:
            visitors = visitors[:max_eval_queries]

        truth = (
            target_df[target_df["visitorid"].isin(visitors)]
            .groupby("visitorid")["itemid"]
            .apply(lambda s: set(s.astype(np.int64)))
            .to_dict()
        )
        if not truth:
            return {
                "covis_recall_at_50": 0.0,
                "svd_recall_at_50": 0.0,
                "union_recall_at_100": 0.0,
            }

        u_pos = self._lookup_user_positions(visitors)
        pop_100 = set(self.item_vocab[self.top_pop_idx[:100]].tolist())

        cov_hits: list[float] = []
        svd_hits: list[float] = []
        union_hits: list[float] = []

        for start in range(0, len(visitors), batch_size):
            end = min(len(visitors), start + batch_size)
            v_batch = visitors[start:end]
            p_batch = u_pos[start:end]

            known_mask = p_batch >= 0
            known_pos = p_batch[known_mask]
            if len(known_pos) > 0:
                covis_batch = (self.r_csr[known_pos] @ self.covis_csr).tocsr()
                if self.svd is not None and self.item_factors is not None:
                    u_emb = self.svd.transform(self.r_bm25[known_pos]).astype(
                        np.float32
                    )
                    svd_dense = (u_emb @ self.item_factors.T).astype(np.float32)
                else:
                    svd_dense = None
            else:
                covis_batch = None
                svd_dense = None

            known_row = 0
            for idx_in_batch, vid in enumerate(v_batch):
                rel = truth.get(int(vid), set())
                if not known_mask[idx_in_batch]:
                    if rel:
                        cov_hits.append(0.0)
                        svd_hits.append(0.0)
                        union_hits.append(len(rel & pop_100) / len(rel))
                    continue

                assert covis_batch is not None
                c_s = covis_batch.indptr[known_row]
                c_e = covis_batch.indptr[known_row + 1]
                c_cols = covis_batch.indices[c_s:c_e]
                c_vals = covis_batch.data[c_s:c_e]
                c50 = set(
                    self.item_vocab[c_cols[_top_k_indices(c_vals, 50)]].tolist()
                )
                if svd_dense is not None:
                    s50 = set(
                        self.item_vocab[
                            _top_k_indices(svd_dense[known_row], 50)
                        ].tolist()
                    )
                else:
                    s50 = set()
                known_row += 1

                if rel:
                    cov_hits.append(len(rel & c50) / len(rel))
                    svd_hits.append(len(rel & s50) / len(rel))
                    union_set = c50 | s50 | pop_100
                    if len(union_set) > 100:
                        union_set = set(list(c50)[:45]) | set(list(s50)[:45]) | set(
                            list(pop_100)[:10]
                        )
                    union_hits.append(len(rel & union_set) / len(rel))

        return {
            "covis_recall_at_50": float(np.mean(cov_hits)) if cov_hits else 0.0,
            "svd_recall_at_50": float(np.mean(svd_hits)) if svd_hits else 0.0,
            "union_recall_at_100": float(np.mean(union_hits)) if union_hits else 0.0,
        }


def fit_optional_implicit_als(
    user_items_csr: sparse.csr_matrix,
    factors: int = 64,
    iterations: int = 15,
    seed: int = 42,
) -> object:
    """Optional implicit ALS helper requiring Visual C++ Redistributable (vcomp140.dll)."""
    try:
        from implicit.als import AlternatingLeastSquares
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Optional implicit ALS unavailable. On Windows 11, install "
            "Microsoft.VCRedist.2015+.x64 (vcomp140.dll) and `uv pip install implicit==0.7.3`."
        ) from exc

    model = AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        random_state=seed,
    )
    model.fit(user_items_csr)
    return model
```

Write `src/recommender/candidates.py` and verify:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\recommender\candidates.py"
$content = @'
"""Stage 1 candidate generation: popularity, sparse co-visitation, and BM25 SVD."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD

from src.recommender import EVENT_WEIGHTS


def _top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Return top-k indices sorted by descending score without full sort."""
    n = len(scores)
    if n == 0 or k <= 0:
        return np.empty(0, dtype=np.int32)
    eff_k = min(k, n)
    if eff_k == n:
        return np.argsort(-scores, kind="mergesort").astype(np.int32)
    part = np.argpartition(-scores, eff_k - 1)[:eff_k]
    order = np.argsort(-scores[part], kind="mergesort")
    return part[order].astype(np.int32)


def _prune_csr_rows_topk(
    mat: sparse.csr_matrix,
    k: int,
    zero_diag_offset: int = -1,
) -> sparse.csr_matrix:
    """Keep at most top-k nonzero entries per row in a CSR matrix."""
    n_rows, n_cols = mat.shape
    indptr = np.zeros(n_rows + 1, dtype=np.int32)
    indices_list: list[np.ndarray] = []
    data_list: list[np.ndarray] = []

    for row in range(n_rows):
        start = mat.indptr[row]
        end = mat.indptr[row + 1]
        cols = mat.indices[start:end]
        vals = mat.data[start:end]
        if zero_diag_offset >= 0:
            diag_col = zero_diag_offset + row
            mask = cols != diag_col
            cols = cols[mask]
            vals = vals[mask]
        if len(vals) > k:
            top_local = np.argpartition(-vals, k - 1)[:k]
            order = np.argsort(cols[top_local])
            cols = cols[top_local][order]
            vals = vals[top_local][order]
        indices_list.append(cols.astype(np.int32, copy=False))
        data_list.append(vals.astype(np.float32, copy=False))
        indptr[row + 1] = indptr[row] + len(cols)

    all_indices = (
        np.concatenate(indices_list) if indices_list else np.empty(0, dtype=np.int32)
    )
    all_data = (
        np.concatenate(data_list) if data_list else np.empty(0, dtype=np.float32)
    )
    return sparse.csr_matrix((all_data, all_indices, indptr), shape=(n_rows, n_cols))


def _apply_bm25_weights(
    mat: sparse.csr_matrix,
    k1: float = 1.2,
    b: float = 0.75,
) -> sparse.csr_matrix:
    """Compute BM25-scaled float32 CSR matrix without dense allocations."""
    n_users, n_items = mat.shape
    if mat.nnz == 0:
        return mat.copy()

    coo = mat.tocoo()
    df = np.bincount(coo.col, minlength=n_items).astype(np.float32)
    idf = (np.log((n_users + 1.0) / (df + 1.0)) + 1.0).astype(np.float32)

    row_len = np.asarray(mat.sum(axis=1)).ravel().astype(np.float32)
    avg_len = max(1e-6, float(row_len.mean()))
    norm_len = (1.0 - b) + b * (row_len[coo.row] / avg_len)

    tf = coo.data.astype(np.float32)
    scaled = idf[coo.col] * (tf * (k1 + 1.0)) / (tf + k1 * norm_len + 1e-6)
    return sparse.csr_matrix(
        (scaled.astype(np.float32), (coo.row, coo.col)),
        shape=(n_users, n_items),
        dtype=np.float32,
    )


class Stage1Retriever:
    """Memory-bounded Stage 1 candidate generator and scorer."""

    def __init__(self) -> None:
        self.user_vocab: np.ndarray = np.empty(0, dtype=np.int64)
        self.item_vocab: np.ndarray = np.empty(0, dtype=np.int64)
        self.r_csr: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.r_bm25: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.covis_csr: sparse.csr_matrix = sparse.csr_matrix((0, 0), dtype=np.float32)
        self.pop_score_vec: np.ndarray = np.empty(0, dtype=np.float32)
        self.top_pop_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.svd: TruncatedSVD | None = None
        self.item_factors: np.ndarray | None = None

    def fit(
        self,
        history_df: pd.DataFrame,
        items_df: pd.DataFrame,
        cutoff_ms: int,
        half_life_days: float = 14.0,
        n_svd_components: int = 64,
        covis_top_neighbors: int = 50,
        max_user_items_covis: int = 50,
        chunk_size: int = 20_000,
        seed: int = 42,
    ) -> Stage1Retriever:
        """Fit popularity, chunked sparse co-visitation, and BM25 TruncatedSVD."""
        self.user_vocab = np.sort(history_df["visitorid"].unique().astype(np.int64))
        self.item_vocab = np.sort(history_df["itemid"].unique().astype(np.int64))
        n_users = len(self.user_vocab)
        n_items = len(self.item_vocab)
        if n_users == 0 or n_items == 0:
            raise ValueError("Cannot fit Stage1Retriever on empty history_df.")

        u_idx = np.searchsorted(
            self.user_vocab, history_df["visitorid"].to_numpy(dtype=np.int64)
        ).astype(np.int32)
        i_idx = np.searchsorted(
            self.item_vocab, history_df["itemid"].to_numpy(dtype=np.int64)
        ).astype(np.int32)

        codes = history_df["event_code"].to_numpy(dtype=np.int8)
        base_w = np.where(
            codes == 3,
            EVENT_WEIGHTS[3],
            np.where(codes == 2, EVENT_WEIGHTS[2], EVENT_WEIGHTS[1]),
        ).astype(np.float32)
        age_days = np.clip(
            (cutoff_ms - history_df["timestamp_ms"].to_numpy(dtype=np.int64))
            / 86_400_000.0,
            0.0,
            365.0,
        ).astype(np.float32)
        decay = np.power(0.5, age_days / float(half_life_days)).astype(np.float32)
        weights = (base_w * decay).astype(np.float32)

        self.r_csr = sparse.csr_matrix(
            (weights, (u_idx, i_idx)),
            shape=(n_users, n_items),
            dtype=np.float32,
        )
        self.r_csr.sum_duplicates()

        pop_raw = np.asarray(self.r_csr.sum(axis=0)).ravel().astype(np.float32)
        pop_log = np.log1p(np.maximum(pop_raw, 0.0))
        max_pop = max(1e-6, float(pop_log.max()))
        self.pop_score_vec = (pop_log / max_pop).astype(np.float32)

        avail_map = (
            items_df.drop_duplicates("itemid")
            .set_index("itemid")["available"]
            .reindex(self.item_vocab, fill_value=1)
            .to_numpy(dtype=np.int8)
        )
        pop_rank_scores = self.pop_score_vec.copy()
        if np.any(avail_map == 1):
            pop_rank_scores = np.where(
                avail_map == 1,
                pop_rank_scores + 1.0,
                pop_rank_scores,
            ).astype(np.float32)
        self.top_pop_idx = _top_k_indices(pop_rank_scores, min(100, n_items))

        r_capped = _prune_csr_rows_topk(self.r_csr, k=max_user_items_covis)
        row_norms = np.sqrt(
            np.asarray(r_capped.power(2).sum(axis=1)).ravel() + 1e-8
        ).astype(np.float32)
        r_norm = sparse.diags(1.0 / row_norms, format="csr", dtype=np.float32) @ r_capped

        covis_chunks: list[sparse.csr_matrix] = []
        for start in range(0, n_items, chunk_size):
            end = min(n_items, start + chunk_size)
            raw_chunk = (r_norm[:, start:end].T @ r_norm).tocsr()
            pruned = _prune_csr_rows_topk(
                raw_chunk,
                k=covis_top_neighbors,
                zero_diag_offset=start,
            )
            covis_chunks.append(pruned)
        self.covis_csr = sparse.vstack(covis_chunks, format="csr").astype(np.float32)

        self.r_bm25 = _apply_bm25_weights(self.r_csr)
        eff_k = min(n_svd_components, max(1, min(n_users, n_items) - 1))
        if min(n_users, n_items) <= 1:
            self.svd = None
            self.item_factors = None
        else:
            self.svd = TruncatedSVD(n_components=eff_k, random_state=seed)
            self.svd.fit(self.r_bm25)
            self.item_factors = self.svd.components_.T.astype(np.float32)

        return self

    def _lookup_user_positions(self, visitor_ids: np.ndarray) -> np.ndarray:
        """Map visitor IDs to row index in user_vocab, or -1 if unseen."""
        pos = np.searchsorted(self.user_vocab, visitor_ids)
        valid = (pos < len(self.user_vocab)) & (
            self.user_vocab[np.minimum(pos, len(self.user_vocab) - 1)] == visitor_ids
        )
        return np.where(valid, pos, -1).astype(np.int32)

    def retrieve_candidates(
        self,
        query_visitors_df: pd.DataFrame,
        max_candidates: int = 60,
        top_k_per_channel: int = 50,
        batch_size: int = 250,
    ) -> pd.DataFrame:
        """Generate bounded multi-channel candidates with 3-channel scores and ranks."""
        visitors = np.sort(query_visitors_df["visitorid"].unique().astype(np.int64))
        u_pos = self._lookup_user_positions(visitors)

        pop_pool = self.top_pop_idx[: min(30, len(self.top_pop_idx))]
        pop_cold_pool = self.top_pop_idx[: min(max_candidates, len(self.top_pop_idx))]
        pop_rank_lookup = {
            int(idx): float(r + 1) for r, idx in enumerate(self.top_pop_idx)
        }

        out_visitors: list[np.ndarray] = []
        out_items: list[np.ndarray] = []
        out_pop_s: list[np.ndarray] = []
        out_covis_s: list[np.ndarray] = []
        out_svd_s: list[np.ndarray] = []
        out_pop_r: list[np.ndarray] = []
        out_covis_r: list[np.ndarray] = []
        out_svd_r: list[np.ndarray] = []

        unseen_mask = u_pos < 0
        if np.any(unseen_mask):
            cold_visitors = visitors[unseen_mask]
            k_c = len(pop_cold_pool)
            cold_items = self.item_vocab[pop_cold_pool]
            cold_pop_s = self.pop_score_vec[pop_cold_pool]
            cold_ranks = np.arange(1, k_c + 1, dtype=np.float32)

            out_visitors.append(np.repeat(cold_visitors, k_c))
            out_items.append(np.tile(cold_items, len(cold_visitors)))
            out_pop_s.append(np.tile(cold_pop_s, len(cold_visitors)))
            out_covis_s.append(np.zeros(len(cold_visitors) * k_c, dtype=np.float32))
            out_svd_s.append(np.zeros(len(cold_visitors) * k_c, dtype=np.float32))
            out_pop_r.append(np.tile(cold_ranks, len(cold_visitors)))
            out_covis_r.append(np.full(len(cold_visitors) * k_c, 999.0, dtype=np.float32))
            out_svd_r.append(np.full(len(cold_visitors) * k_c, 999.0, dtype=np.float32))

        seen_visitors = visitors[~unseen_mask]
        seen_pos = u_pos[~unseen_mask]
        for start in range(0, len(seen_visitors), batch_size):
            end = min(len(seen_visitors), start + batch_size)
            v_batch = seen_visitors[start:end]
            p_batch = seen_pos[start:end]

            r_batch = self.r_csr[p_batch]
            covis_batch = (r_batch @ self.covis_csr).tocsr()

            if self.svd is not None and self.item_factors is not None:
                u_emb = self.svd.transform(self.r_bm25[p_batch]).astype(np.float32)
                svd_dense = (u_emb @ self.item_factors.T).astype(np.float32)
            else:
                u_emb = None
                svd_dense = None

            for row_i, vid in enumerate(v_batch):
                c_start = covis_batch.indptr[row_i]
                c_end = covis_batch.indptr[row_i + 1]
                c_cols = covis_batch.indices[c_start:c_end]
                c_vals = covis_batch.data[c_start:c_end]
                c_top_local = _top_k_indices(c_vals, top_k_per_channel)
                c_top_idx = c_cols[c_top_local]
                covis_map = {
                    int(col): (float(val), float(rk + 1))
                    for rk, (col, val) in enumerate(
                        zip(c_top_idx, c_vals[c_top_local], strict=True)
                    )
                }

                if svd_dense is not None:
                    s_row = svd_dense[row_i]
                    s_top_idx = _top_k_indices(s_row, top_k_per_channel)
                    svd_rank_map = {
                        int(idx): float(rk + 1) for rk, idx in enumerate(s_top_idx)
                    }
                else:
                    s_top_idx = np.empty(0, dtype=np.int32)
                    svd_rank_map = {}

                union_idx = np.unique(
                    np.concatenate(
                        [
                            pop_pool,
                            c_top_idx[: min(40, len(c_top_idx))],
                            s_top_idx[: min(40, len(s_top_idx))],
                        ]
                    )
                ).astype(np.int32)

                rrf_scores = np.empty(len(union_idx), dtype=np.float32)
                for j, idx in enumerate(union_idx):
                    key = int(idx)
                    r_cov = covis_map.get(key, (0.0, 999.0))[1]
                    r_svd = svd_rank_map.get(key, 999.0)
                    r_pop = pop_rank_lookup.get(key, 999.0)
                    rrf_scores[j] = (
                        1.0 / (60.0 + r_cov)
                        + 1.0 / (60.0 + r_svd)
                        + 0.5 / (60.0 + r_pop)
                    )

                keep_pos = _top_k_indices(rrf_scores, max_candidates)
                chosen = union_idx[keep_pos]
                k_u = len(chosen)

                cov_scores = np.array(
                    [covis_map.get(int(idx), (0.0, 999.0))[0] for idx in chosen],
                    dtype=np.float32,
                )
                cov_ranks = np.array(
                    [covis_map.get(int(idx), (0.0, 999.0))[1] for idx in chosen],
                    dtype=np.float32,
                )
                if u_emb is not None and self.item_factors is not None:
                    svd_scores = (self.item_factors[chosen] @ u_emb[row_i]).astype(
                        np.float32
                    )
                else:
                    svd_scores = np.zeros(k_u, dtype=np.float32)
                svd_ranks = np.array(
                    [svd_rank_map.get(int(idx), 999.0) for idx in chosen],
                    dtype=np.float32,
                )
                pop_ranks = np.array(
                    [pop_rank_lookup.get(int(idx), 999.0) for idx in chosen],
                    dtype=np.float32,
                )

                out_visitors.append(np.full(k_u, vid, dtype=np.int64))
                out_items.append(self.item_vocab[chosen])
                out_pop_s.append(self.pop_score_vec[chosen])
                out_covis_s.append(cov_scores)
                out_svd_s.append(svd_scores)
                out_pop_r.append(pop_ranks)
                out_covis_r.append(cov_ranks)
                out_svd_r.append(svd_ranks)

        df = pd.DataFrame(
            {
                "visitorid": np.concatenate(out_visitors),
                "itemid": np.concatenate(out_items),
                "pop_score": np.concatenate(out_pop_s),
                "covis_score": np.concatenate(out_covis_s),
                "svd_score": np.concatenate(out_svd_s),
                "pop_rank": np.concatenate(out_pop_r),
                "covis_rank": np.concatenate(out_covis_r),
                "svd_rank": np.concatenate(out_svd_r),
            }
        )
        return df.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
            drop=True
        )

    def evaluate_stage1_recall(
        self,
        query_visitors_df: pd.DataFrame,
        target_df: pd.DataFrame,
        max_eval_queries: int = 5_000,
        batch_size: int = 250,
    ) -> dict[str, float]:
        """Compute Stage 1 Recall@50 per channel and Union Recall@100."""
        visitors = np.sort(query_visitors_df["visitorid"].unique().astype(np.int64))
        if len(visitors) > max_eval_queries > 0:
            visitors = visitors[:max_eval_queries]

        truth = (
            target_df[target_df["visitorid"].isin(visitors)]
            .groupby("visitorid")["itemid"]
            .apply(lambda s: set(s.astype(np.int64)))
            .to_dict()
        )
        if not truth:
            return {
                "covis_recall_at_50": 0.0,
                "svd_recall_at_50": 0.0,
                "union_recall_at_100": 0.0,
            }

        u_pos = self._lookup_user_positions(visitors)
        pop_100 = set(self.item_vocab[self.top_pop_idx[:100]].tolist())

        cov_hits: list[float] = []
        svd_hits: list[float] = []
        union_hits: list[float] = []

        for start in range(0, len(visitors), batch_size):
            end = min(len(visitors), start + batch_size)
            v_batch = visitors[start:end]
            p_batch = u_pos[start:end]

            known_mask = p_batch >= 0
            known_pos = p_batch[known_mask]
            if len(known_pos) > 0:
                covis_batch = (self.r_csr[known_pos] @ self.covis_csr).tocsr()
                if self.svd is not None and self.item_factors is not None:
                    u_emb = self.svd.transform(self.r_bm25[known_pos]).astype(
                        np.float32
                    )
                    svd_dense = (u_emb @ self.item_factors.T).astype(np.float32)
                else:
                    svd_dense = None
            else:
                covis_batch = None
                svd_dense = None

            known_row = 0
            for idx_in_batch, vid in enumerate(v_batch):
                rel = truth.get(int(vid), set())
                if not known_mask[idx_in_batch]:
                    if rel:
                        cov_hits.append(0.0)
                        svd_hits.append(0.0)
                        union_hits.append(len(rel & pop_100) / len(rel))
                    continue

                assert covis_batch is not None
                c_s = covis_batch.indptr[known_row]
                c_e = covis_batch.indptr[known_row + 1]
                c_cols = covis_batch.indices[c_s:c_e]
                c_vals = covis_batch.data[c_s:c_e]
                c50 = set(
                    self.item_vocab[c_cols[_top_k_indices(c_vals, 50)]].tolist()
                )
                if svd_dense is not None:
                    s50 = set(
                        self.item_vocab[
                            _top_k_indices(svd_dense[known_row], 50)
                        ].tolist()
                    )
                else:
                    s50 = set()
                known_row += 1

                if rel:
                    cov_hits.append(len(rel & c50) / len(rel))
                    svd_hits.append(len(rel & s50) / len(rel))
                    union_set = c50 | s50 | pop_100
                    if len(union_set) > 100:
                        union_set = (
                            set(list(c50)[:45])
                            | set(list(s50)[:45])
                            | set(list(pop_100)[:10])
                        )
                    union_hits.append(len(rel & union_set) / len(rel))

        return {
            "covis_recall_at_50": float(np.mean(cov_hits)) if cov_hits else 0.0,
            "svd_recall_at_50": float(np.mean(svd_hits)) if svd_hits else 0.0,
            "union_recall_at_100": float(np.mean(union_hits)) if union_hits else 0.0,
        }


def fit_optional_implicit_als(
    user_items_csr: sparse.csr_matrix,
    factors: int = 64,
    iterations: int = 15,
    seed: int = 42,
) -> object:
    """Optional implicit ALS helper requiring Visual C++ Redistributable (vcomp140.dll)."""
    try:
        from implicit.als import AlternatingLeastSquares
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Optional implicit ALS unavailable. On Windows 11, install "
            "Microsoft.VCRedist.2015+.x64 (vcomp140.dll) and `uv pip install implicit==0.7.3`."
        ) from exc

    model = AlternatingLeastSquares(
        factors=factors,
        iterations=iterations,
        random_state=seed,
    )
    model.fit(user_items_csr)
    return model
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check $outPath
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for $outPath" }
```

---

### Step 3.4 — Create `src/recommender/features.py`

Constructs the 21-feature matrix strictly from `history_df` + `items_df` and attaches graded relevance `label` (`0..3`) strictly from `target_df`:

```python
"""Leakage-free Stage 2 feature matrix builder for LGBMRanker."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "pop_score",
    "covis_score",
    "svd_score",
    "pop_rank",
    "covis_rank",
    "svd_rank",
    "item_train_views",
    "item_views_7d",
    "item_views_30d",
    "item_pop_7d_ratio",
    "item_cart_to_view_rate",
    "item_conv_rate",
    "user_event_count",
    "user_unique_items",
    "is_cold_start_user",
    "user_cat_affinity",
    "user_item_prior_events",
    "available",
    "price_proxy",
    "margin_rate",
    "expected_unit_margin",
]


def build_feature_matrix(
    candidates_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    items_df: pd.DataFrame,
    query_visitors_df: pd.DataFrame,
    cutoff_ms: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Enrich Stage 1 candidates with historical features and graded target labels."""
    df = candidates_df.copy()

    # 1. Item historical counts & smoothed conversion rates (strictly from history_df)
    hist_items = history_df[history_df["itemid"].isin(df["itemid"].unique())].copy()
    hist_items["is_view"] = (hist_items["event_code"] == 1).astype(np.int32)
    hist_items["is_cart"] = (hist_items["event_code"] == 2).astype(np.int32)
    hist_items["is_txn"] = (hist_items["event_code"] == 3).astype(np.int32)
    hist_items["is_view_7d"] = (
        (hist_items["event_code"] == 1)
        & (hist_items["timestamp_ms"] >= cutoff_ms - 7 * 86_400_000)
    ).astype(np.int32)
    hist_items["is_view_30d"] = (
        (hist_items["event_code"] == 1)
        & (hist_items["timestamp_ms"] >= cutoff_ms - 30 * 86_400_000)
    ).astype(np.int32)

    item_stats = (
        hist_items.groupby("itemid", as_index=False)
        .agg(
            item_train_views=("is_view", "sum"),
            item_carts=("is_cart", "sum"),
            item_txns=("is_txn", "sum"),
            item_views_7d=("is_view_7d", "sum"),
            item_views_30d=("is_view_30d", "sum"),
        )
    )
    item_stats["item_pop_7d_ratio"] = (
        (item_stats["item_views_7d"] + 1.0) / (item_stats["item_views_30d"] + 1.0)
    ).astype(np.float32)
    item_stats["item_cart_to_view_rate"] = (
        (item_stats["item_carts"] + 1.0) / (item_stats["item_train_views"] + 20.0)
    ).astype(np.float32)
    item_stats["item_conv_rate"] = (
        (item_stats["item_txns"] + 0.5) / (item_stats["item_train_views"] + 50.0)
    ).astype(np.float32)
    item_stats = item_stats.drop(columns=["item_carts", "item_txns"])
    df = df.merge(item_stats, on="itemid", how="left")

    df["item_train_views"] = df["item_train_views"].fillna(0).astype(np.int32)
    for col in ("item_views_7d", "item_views_30d"):
        df[col] = df[col].fillna(0.0).astype(np.float32)
    df["item_pop_7d_ratio"] = df["item_pop_7d_ratio"].fillna(1.0).astype(np.float32)
    df["item_cart_to_view_rate"] = (
        df["item_cart_to_view_rate"].fillna(0.05).astype(np.float32)
    )
    df["item_conv_rate"] = df["item_conv_rate"].fillna(0.01).astype(np.float32)

    # 2. Item metadata (price_proxy, margin_rate, expected_unit_margin, root_categoryid)
    item_meta = items_df.drop_duplicates("itemid")[
        [
            "itemid",
            "root_categoryid",
            "available",
            "price_proxy",
            "margin_rate",
            "expected_unit_margin",
        ]
    ].copy()
    global_price = float(item_meta["price_proxy"].median()) if len(item_meta) > 0 else 1.0
    df = df.merge(item_meta, on="itemid", how="left")
    df["root_categoryid"] = df["root_categoryid"].fillna(-1).astype(np.int64)
    df["available"] = df["available"].fillna(1.0).astype(np.float32)
    df["price_proxy"] = df["price_proxy"].fillna(global_price).astype(np.float32)
    df["margin_rate"] = df["margin_rate"].fillna(0.25).astype(np.float32)
    df["expected_unit_margin"] = (
        df["expected_unit_margin"]
        .fillna(df["price_proxy"] * df["margin_rate"])
        .astype(np.float32)
    )

    # 3. User historical activity & category affinity (filter history_df to queries first)
    q_meta = query_visitors_df[["visitorid", "is_cold_start_user"]].copy()
    df = df.merge(q_meta, on="visitorid", how="left")
    df["is_cold_start_user"] = df["is_cold_start_user"].fillna(1).astype(np.int8)

    hist_users = history_df[
        history_df["visitorid"].isin(query_visitors_df["visitorid"].unique())
    ][["visitorid", "itemid"]].copy()

    if len(hist_users) > 0:
        user_stats = hist_users.groupby("visitorid", as_index=False).agg(
            user_event_count=("itemid", "size"),
            user_unique_items=("itemid", "nunique"),
        )
        ui_counts = (
            hist_users.groupby(["visitorid", "itemid"], as_index=False)
            .size()
            .rename(columns={"size": "user_item_prior_events"})
        )
        hist_cat = hist_users.merge(
            item_meta[["itemid", "root_categoryid"]],
            on="itemid",
            how="left",
        )
        hist_cat["root_categoryid"] = hist_cat["root_categoryid"].fillna(-1).astype(
            np.int64
        )
        cat_counts = (
            hist_cat.groupby(["visitorid", "root_categoryid"], as_index=False)
            .size()
            .rename(columns={"size": "cat_cnt"})
            .merge(user_stats[["visitorid", "user_event_count"]], on="visitorid")
        )
        cat_counts["user_cat_affinity"] = (
            cat_counts["cat_cnt"] / np.maximum(1, cat_counts["user_event_count"])
        ).astype(np.float32)
        cat_counts = cat_counts[["visitorid", "root_categoryid", "user_cat_affinity"]]

        df = df.merge(user_stats, on="visitorid", how="left")
        df = df.merge(ui_counts, on=["visitorid", "itemid"], how="left")
        df = df.merge(cat_counts, on=["visitorid", "root_categoryid"], how="left")
    else:
        df["user_event_count"] = np.float32(0.0)
        df["user_unique_items"] = np.float32(0.0)
        df["user_item_prior_events"] = np.float32(0.0)
        df["user_cat_affinity"] = np.float32(0.0)

    for col in (
        "user_event_count",
        "user_unique_items",
        "user_item_prior_events",
        "user_cat_affinity",
    ):
        df[col] = df[col].fillna(0.0).astype(np.float32)

    # 4. Graded relevance label strictly from target_df
    target_labels = (
        target_df.groupby(["visitorid", "itemid"], as_index=False)["event_code"]
        .max()
        .rename(columns={"event_code": "label"})
    )
    df = df.merge(target_labels, on=["visitorid", "itemid"], how="left")
    df["label"] = df["label"].fillna(0).astype(np.int8)

    df = df.drop(columns=["root_categoryid"])
    df = df.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
        drop=True
    )
    return df, FEATURE_COLS
```

Write `src/recommender/features.py` and verify:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\recommender\features.py"
$content = @'
"""Leakage-free Stage 2 feature matrix builder for LGBMRanker."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLS: list[str] = [
    "pop_score",
    "covis_score",
    "svd_score",
    "pop_rank",
    "covis_rank",
    "svd_rank",
    "item_train_views",
    "item_views_7d",
    "item_views_30d",
    "item_pop_7d_ratio",
    "item_cart_to_view_rate",
    "item_conv_rate",
    "user_event_count",
    "user_unique_items",
    "is_cold_start_user",
    "user_cat_affinity",
    "user_item_prior_events",
    "available",
    "price_proxy",
    "margin_rate",
    "expected_unit_margin",
]


def build_feature_matrix(
    candidates_df: pd.DataFrame,
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    items_df: pd.DataFrame,
    query_visitors_df: pd.DataFrame,
    cutoff_ms: int,
) -> tuple[pd.DataFrame, list[str]]:
    """Enrich Stage 1 candidates with historical features and graded target labels."""
    df = candidates_df.copy()

    hist_items = history_df[history_df["itemid"].isin(df["itemid"].unique())].copy()
    hist_items["is_view"] = (hist_items["event_code"] == 1).astype(np.int32)
    hist_items["is_cart"] = (hist_items["event_code"] == 2).astype(np.int32)
    hist_items["is_txn"] = (hist_items["event_code"] == 3).astype(np.int32)
    hist_items["is_view_7d"] = (
        (hist_items["event_code"] == 1)
        & (hist_items["timestamp_ms"] >= cutoff_ms - 7 * 86_400_000)
    ).astype(np.int32)
    hist_items["is_view_30d"] = (
        (hist_items["event_code"] == 1)
        & (hist_items["timestamp_ms"] >= cutoff_ms - 30 * 86_400_000)
    ).astype(np.int32)

    item_stats = (
        hist_items.groupby("itemid", as_index=False)
        .agg(
            item_train_views=("is_view", "sum"),
            item_carts=("is_cart", "sum"),
            item_txns=("is_txn", "sum"),
            item_views_7d=("is_view_7d", "sum"),
            item_views_30d=("is_view_30d", "sum"),
        )
    )
    item_stats["item_pop_7d_ratio"] = (
        (item_stats["item_views_7d"] + 1.0) / (item_stats["item_views_30d"] + 1.0)
    ).astype(np.float32)
    item_stats["item_cart_to_view_rate"] = (
        (item_stats["item_carts"] + 1.0) / (item_stats["item_train_views"] + 20.0)
    ).astype(np.float32)
    item_stats["item_conv_rate"] = (
        (item_stats["item_txns"] + 0.5) / (item_stats["item_train_views"] + 50.0)
    ).astype(np.float32)
    item_stats = item_stats.drop(columns=["item_carts", "item_txns"])
    df = df.merge(item_stats, on="itemid", how="left")

    df["item_train_views"] = df["item_train_views"].fillna(0).astype(np.int32)
    for col in ("item_views_7d", "item_views_30d"):
        df[col] = df[col].fillna(0.0).astype(np.float32)
    df["item_pop_7d_ratio"] = df["item_pop_7d_ratio"].fillna(1.0).astype(np.float32)
    df["item_cart_to_view_rate"] = (
        df["item_cart_to_view_rate"].fillna(0.05).astype(np.float32)
    )
    df["item_conv_rate"] = df["item_conv_rate"].fillna(0.01).astype(np.float32)

    item_meta = items_df.drop_duplicates("itemid")[
        [
            "itemid",
            "root_categoryid",
            "available",
            "price_proxy",
            "margin_rate",
            "expected_unit_margin",
        ]
    ].copy()
    global_price = float(item_meta["price_proxy"].median()) if len(item_meta) > 0 else 1.0
    df = df.merge(item_meta, on="itemid", how="left")
    df["root_categoryid"] = df["root_categoryid"].fillna(-1).astype(np.int64)
    df["available"] = df["available"].fillna(1.0).astype(np.float32)
    df["price_proxy"] = df["price_proxy"].fillna(global_price).astype(np.float32)
    df["margin_rate"] = df["margin_rate"].fillna(0.25).astype(np.float32)
    df["expected_unit_margin"] = (
        df["expected_unit_margin"]
        .fillna(df["price_proxy"] * df["margin_rate"])
        .astype(np.float32)
    )

    q_meta = query_visitors_df[["visitorid", "is_cold_start_user"]].copy()
    df = df.merge(q_meta, on="visitorid", how="left")
    df["is_cold_start_user"] = df["is_cold_start_user"].fillna(1).astype(np.int8)

    hist_users = history_df[
        history_df["visitorid"].isin(query_visitors_df["visitorid"].unique())
    ][["visitorid", "itemid"]].copy()

    if len(hist_users) > 0:
        user_stats = hist_users.groupby("visitorid", as_index=False).agg(
            user_event_count=("itemid", "size"),
            user_unique_items=("itemid", "nunique"),
        )
        ui_counts = (
            hist_users.groupby(["visitorid", "itemid"], as_index=False)
            .size()
            .rename(columns={"size": "user_item_prior_events"})
        )
        hist_cat = hist_users.merge(
            item_meta[["itemid", "root_categoryid"]],
            on="itemid",
            how="left",
        )
        hist_cat["root_categoryid"] = hist_cat["root_categoryid"].fillna(-1).astype(
            np.int64
        )
        cat_counts = (
            hist_cat.groupby(["visitorid", "root_categoryid"], as_index=False)
            .size()
            .rename(columns={"size": "cat_cnt"})
            .merge(user_stats[["visitorid", "user_event_count"]], on="visitorid")
        )
        cat_counts["user_cat_affinity"] = (
            cat_counts["cat_cnt"] / np.maximum(1, cat_counts["user_event_count"])
        ).astype(np.float32)
        cat_counts = cat_counts[["visitorid", "root_categoryid", "user_cat_affinity"]]

        df = df.merge(user_stats, on="visitorid", how="left")
        df = df.merge(ui_counts, on=["visitorid", "itemid"], how="left")
        df = df.merge(cat_counts, on=["visitorid", "root_categoryid"], how="left")
    else:
        df["user_event_count"] = np.float32(0.0)
        df["user_unique_items"] = np.float32(0.0)
        df["user_item_prior_events"] = np.float32(0.0)
        df["user_cat_affinity"] = np.float32(0.0)

    for col in (
        "user_event_count",
        "user_unique_items",
        "user_item_prior_events",
        "user_cat_affinity",
    ):
        df[col] = df[col].fillna(0.0).astype(np.float32)

    target_labels = (
        target_df.groupby(["visitorid", "itemid"], as_index=False)["event_code"]
        .max()
        .rename(columns={"event_code": "label"})
    )
    df = df.merge(target_labels, on=["visitorid", "itemid"], how="left")
    df["label"] = df["label"].fillna(0).astype(np.int8)

    df = df.drop(columns=["root_categoryid"])
    df = df.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
        drop=True
    )
    return df, FEATURE_COLS
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check $outPath
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for $outPath" }
```

---

### Step 3.5 — Create `src/recommender/ranker.py`

Implements contiguous `LGBMRanker` grouping, training with validation early stopping, full-truth ranking metrics (`NDCG@5`, `NDCG@10`, `Recall@10`, `MRR@10`), Platt-calibrated `p_click_proxy` with single-class fallback, MLflow 3.x tracking (`sqlite:///mlflow.db`, `name=`), peak RSS measurement, and writing the exact 13-column `test_predictions.parquet`, `models/lgbm_lambdarank.txt`, and `reports/recommender_metrics.json`:

```python
"""Stage 2 LightGBM LambdaRank training, calibration, evaluation, and MLflow logging."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

from src.recommender import LABEL_GAIN
from src.recommender.candidates import Stage1Retriever
from src.recommender.features import build_feature_matrix
from src.recommender.split import load_and_split_events, sample_query_visitors

TEST_PREDICTIONS_SCHEMA: dict[str, str] = {
    "visitorid": "int64",
    "itemid": "int64",
    "label": "int8",
    "is_cold_start_user": "int8",
    "pop_score": "float32",
    "covis_score": "float32",
    "svd_score": "float32",
    "lgbm_score": "float32",
    "p_click_proxy": "float32",
    "price_proxy": "float32",
    "margin_rate": "float32",
    "expected_unit_margin": "float32",
    "item_train_views": "int32",
}


def get_peak_rss_mb() -> float:
    """Measure process peak RSS in MiB on Windows 11 via Win32 API."""
    if os.name == "nt":
        class _Pmc(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _Pmc()
        pmc.cb = ctypes.sizeof(_Pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(_Pmc),
            wt.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        if k32.K32GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
        ):
            return float(pmc.PeakWorkingSetSize / (1024.0 * 1024.0))
    return 0.0


def make_lgb_groups(df: pd.DataFrame) -> np.ndarray:
    """Validate contiguous visitorid ordering and return integer group counts."""
    if len(df) == 0:
        raise ValueError("Cannot build LGBMRanker groups from an empty DataFrame.")
    visitors = df["visitorid"].to_numpy()
    if not df["visitorid"].is_monotonic_increasing:
        _, first_idx = np.unique(visitors, return_index=True)
        n_groups = len(first_idx)
        changes = 1 + int(np.sum(visitors[1:] != visitors[:-1]))
        if changes != n_groups:
            raise ValueError(
                "DataFrame rows are not grouped contiguously by visitorid."
            )
    return df.groupby("visitorid", sort=False).size().to_numpy(dtype=np.int32)


def filter_positive_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Retain visitor groups with at least one positive label for ranker training."""
    pos_visitors = df.loc[df["label"] > 0, "visitorid"].unique()
    filtered = df[df["visitorid"].isin(pos_visitors)].copy()
    if len(filtered) == 0:
        return df.copy()
    return filtered.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
        drop=True
    )


def train_lambdarank(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    n_threads: int = 4,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Train LightGBM LambdaRank with contiguous visitorid groups and early stopping."""
    train_pos = filter_positive_groups(train_df)
    val_pos = filter_positive_groups(val_df)

    x_train = train_pos[feature_cols].astype(np.float32)
    y_train = train_pos["label"].to_numpy(dtype=np.int32)
    g_train = make_lgb_groups(train_pos)

    eff_min_child = min(50, max(1, len(x_train) // 10))
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[5, 10],
        label_gain=LABEL_GAIN,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=eff_min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=n_threads,
        random_state=seed,
        verbose=-1,
    )

    if len(val_pos) > 0 and int(val_pos["label"].max()) > 0:
        x_val = val_pos[feature_cols].astype(np.float32)
        y_val = val_pos["label"].to_numpy(dtype=np.int32)
        g_val = make_lgb_groups(val_pos)
        ranker.fit(
            x_train,
            y_train,
            group=g_train,
            eval_set=[(x_val, y_val)],
            eval_group=[g_val],
            eval_at=[5, 10],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    else:
        ranker.fit(x_train, y_train, group=g_train)

    return ranker


def calibrate_p_click_proxy(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
) -> np.ndarray:
    """Fit Platt logistic calibration on validation scores with single-class fallback."""
    y_bin = (val_labels >= 1).astype(np.int8)
    if len(np.unique(y_bin)) >= 2:
        clf = LogisticRegression(solver="lbfgs", max_iter=500)
        clf.fit(val_scores.reshape(-1, 1), y_bin)
        probs = clf.predict_proba(test_scores.reshape(-1, 1))[:, 1]
    else:
        clipped = np.clip(test_scores.astype(np.float64), -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))
    return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float32)


def evaluate_ranking_metrics(
    preds_df: pd.DataFrame,
    target_df: pd.DataFrame,
    score_col: str,
) -> dict[str, float]:
    """Compute NDCG@5, NDCG@10, Recall@10, and MRR@10 against full target truth."""
    if len(preds_df) == 0:
        return {
            "ndcg_at_5": 0.0,
            "ndcg_at_10": 0.0,
            "recall_at_10": 0.0,
            "mrr_at_10": 0.0,
        }

    visitors = preds_df["visitorid"].unique()
    truth_df = target_df[target_df["visitorid"].isin(visitors)]
    truth_agg = truth_df.groupby(["visitorid", "itemid"], as_index=False)[
        "event_code"
    ].max()

    total_rel_map = truth_agg.groupby("visitorid")["itemid"].nunique().to_dict()
    truth_sorted = truth_agg.sort_values(
        ["visitorid", "event_code"], ascending=[True, False], kind="mergesort"
    )
    idcg5_map: dict[int, float] = {}
    idcg10_map: dict[int, float] = {}
    for vid, grp in truth_sorted.groupby("visitorid", sort=False):
        gains = (2.0 ** grp["event_code"].to_numpy(dtype=np.float64)) - 1.0
        g5 = gains[:5]
        g10 = gains[:10]
        idcg5_map[int(vid)] = float(np.sum(g5 / np.log2(np.arange(len(g5)) + 2.0)))
        idcg10_map[int(vid)] = float(np.sum(g10 / np.log2(np.arange(len(g10)) + 2.0)))

    ranked = (
        preds_df[["visitorid", "itemid", score_col, "label"]]
        .sort_values(
            ["visitorid", score_col, "itemid"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .groupby("visitorid", sort=False)
        .head(10)
    )

    ndcg5_list: list[float] = []
    ndcg10_list: list[float] = []
    rec10_list: list[float] = []
    mrr10_list: list[float] = []

    for vid, grp in ranked.groupby("visitorid", sort=False):
        vid_int = int(vid)
        labels = grp["label"].to_numpy(dtype=np.float64)
        gains = np.where(labels > 0, (2.0**labels) - 1.0, 0.0)
        ranks = np.arange(len(labels), dtype=np.float64)
        dcg10 = float(np.sum(gains / np.log2(ranks + 2.0)))
        dcg5 = float(np.sum(gains[:5] / np.log2(ranks[:5] + 2.0)))

        idcg5 = idcg5_map.get(vid_int, 0.0)
        idcg10 = idcg10_map.get(vid_int, 0.0)
        tot_rel = total_rel_map.get(vid_int, 0)

        ndcg5_list.append(dcg5 / idcg5 if idcg5 > 0.0 else 0.0)
        ndcg10_list.append(dcg10 / idcg10 if idcg10 > 0.0 else 0.0)
        hits = int(np.sum(labels > 0))
        rec10_list.append(hits / tot_rel if tot_rel > 0 else 0.0)

        pos_positions = np.flatnonzero(labels > 0)
        mrr10_list.append(1.0 / float(pos_positions[0] + 1) if len(pos_positions) else 0.0)

    return {
        "ndcg_at_5": float(np.mean(ndcg5_list)) if ndcg5_list else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        "recall_at_10": float(np.mean(rec10_list)) if rec10_list else 0.0,
        "mrr_at_10": float(np.mean(mrr10_list)) if mrr10_list else 0.0,
    }


def save_test_predictions_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Enforce exact 13-column schema and dtypes before writing Parquet."""
    ordered = df[list(TEST_PREDICTIONS_SCHEMA.keys())].copy()
    for col, dtype_name in TEST_PREDICTIONS_SCHEMA.items():
        ordered[col] = ordered[col].astype(dtype_name)

    pa_schema = pa.schema(
        [
            pa.field("visitorid", pa.int64()),
            pa.field("itemid", pa.int64()),
            pa.field("label", pa.int8()),
            pa.field("is_cold_start_user", pa.int8()),
            pa.field("pop_score", pa.float32()),
            pa.field("covis_score", pa.float32()),
            pa.field("svd_score", pa.float32()),
            pa.field("lgbm_score", pa.float32()),
            pa.field("p_click_proxy", pa.float32()),
            pa.field("price_proxy", pa.float32()),
            pa.field("margin_rate", pa.float32()),
            pa.field("expected_unit_margin", pa.float32()),
            pa.field("item_train_views", pa.int32()),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(ordered, schema=pa_schema, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")


def run_pipeline(
    processed_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    tracking_uri: str,
    experiment_name: str,
    max_train_queries: int = 40_000,
    max_val_queries: int = 15_000,
    max_test_queries: int = 30_000,
    max_candidates: int = 60,
    n_threads: int = 4,
    seed: int = 42,
) -> dict[str, object]:
    """Execute full two-stage training, evaluation, MLflow logging, and persistence."""
    items_df = pd.read_parquet(processed_dir / "items_enriched.parquet")
    splits = load_and_split_events(processed_dir / "events.parquet")

    # Stage A: Build Stage 2 ranker training matrix without leakage
    train_q = sample_query_visitors(
        splits.ranker_history, splits.ranker_target, max_train_queries, seed=seed
    )
    ret_train = Stage1Retriever().fit(
        splits.ranker_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_ranker_split"],
        seed=seed,
    )
    cand_train = ret_train.retrieve_candidates(train_q, max_candidates=max_candidates)
    train_df, feature_cols = build_feature_matrix(
        cand_train,
        splits.ranker_history,
        splits.ranker_target,
        items_df,
        train_q,
        cutoff_ms=splits.cutoffs["t_ranker_split"],
    )
    del ret_train, cand_train
    gc.collect()

    # Stage B: Build validation matrix & measure Stage 1 recall
    val_q = sample_query_visitors(
        splits.val_history, splits.val_target, max_val_queries, seed=seed + 1
    )
    ret_val = Stage1Retriever().fit(
        splits.val_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_val_start"],
        seed=seed,
    )
    stage1_recall = ret_val.evaluate_stage1_recall(val_q, splits.val_target)
    cand_val = ret_val.retrieve_candidates(val_q, max_candidates=max_candidates)
    val_df, _ = build_feature_matrix(
        cand_val,
        splits.val_history,
        splits.val_target,
        items_df,
        val_q,
        cutoff_ms=splits.cutoffs["t_val_start"],
    )
    del ret_val, cand_val
    gc.collect()

    # Stage C: Train Stage 2 LGBMRanker
    ranker = train_lambdarank(
        train_df, val_df, feature_cols, n_threads=n_threads, seed=seed
    )
    val_scores = ranker.predict(val_df[feature_cols].astype(np.float32)).astype(
        np.float32
    )
    val_labels = val_df["label"].to_numpy(dtype=np.int8)
    del train_df, val_df
    gc.collect()

    # Stage D: Score test window
    test_q = sample_query_visitors(
        splits.test_history, splits.test_target, max_test_queries, seed=seed + 2
    )
    ret_test = Stage1Retriever().fit(
        splits.test_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_test_start"],
        seed=seed,
    )
    cand_test = ret_test.retrieve_candidates(test_q, max_candidates=max_candidates)
    test_df, _ = build_feature_matrix(
        cand_test,
        splits.test_history,
        splits.test_target,
        items_df,
        test_q,
        cutoff_ms=splits.cutoffs["t_test_start"],
    )
    del ret_test, cand_test
    gc.collect()

    x_test = test_df[feature_cols].astype(np.float32)
    test_df["lgbm_score"] = ranker.predict(x_test).astype(np.float32)
    test_df["p_click_proxy"] = calibrate_p_click_proxy(
        val_scores, val_labels, test_df["lgbm_score"].to_numpy(dtype=np.float32)
    )

    stage2_rows: list[dict[str, object]] = []
    for model_name, col in (
        ("popularity_baseline", "pop_score"),
        ("covisitation_only", "covis_score"),
        ("svd_bm25_only", "svd_score"),
        ("lgbm_lambdarank", "lgbm_score"),
    ):
        res = evaluate_ranking_metrics(test_df, splits.test_target, col)
        stage2_rows.append({"model": model_name, **res})

    cold_df = test_df[test_df["is_cold_start_user"] == 1]
    ret_df = test_df[test_df["is_cold_start_user"] == 0]
    by_segment = {
        "cold_start": evaluate_ranking_metrics(
            cold_df, splits.test_target, "lgbm_score"
        ),
        "returning": evaluate_ranking_metrics(ret_df, splits.test_target, "lgbm_score"),
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    model_txt_path = models_dir / "lgbm_lambdarank.txt"
    ranker.booster_.save_model(str(model_txt_path))

    preds_path = processed_dir / "test_predictions.parquet"
    save_test_predictions_parquet(test_df, preds_path)

    peak_rss_mb = round(get_peak_rss_mb(), 2)
    metrics_payload: dict[str, object] = {
        "run_date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "peak_rss_mb": peak_rss_mb,
        "split": {
            "train_events": int(len(splits.ranker_history) + len(splits.ranker_target)),
            "val_events": int(len(splits.val_target)),
            "test_events": int(len(splits.test_target)),
            "test_queries": int(test_df["visitorid"].nunique()),
        },
        "stage1_recall": stage1_recall,
        "stage2_ranking": stage2_rows,
        "by_segment": by_segment,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "recommender_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    x_sample = x_test.head(5)
    signature = infer_signature(x_sample, ranker.predict(x_sample))

    with mlflow.start_run(run_name="two_stage_covis_svd_lgbm"):
        mlflow.log_params(
            {
                "max_train_queries": max_train_queries,
                "max_val_queries": max_val_queries,
                "max_test_queries": max_test_queries,
                "max_candidates": max_candidates,
                "n_threads": n_threads,
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                "peak_rss_mb": peak_rss_mb,
                **stage1_recall,
                **{f"lgbm_{k}": v for k, v in stage2_rows[-1].items() if k != "model"},
            }
        )
        mlflow.log_artifact(str(metrics_path))
        mlflow.lightgbm.log_model(
            lgb_model=ranker,
            name="lgbm_lambdarank",
            signature=signature,
            input_example=x_sample,
        )

    return metrics_payload


def main() -> None:
    """CLI entrypoint for two-stage recommender training and scoring."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Train two-stage RetailRocket recommender.")
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path(os.getenv("REPORTS_DIR", "reports")),
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=os.getenv("MLFLOW_EXPERIMENT_NAME", "retailrocket_two_stage_recommender"),
    )
    parser.add_argument("--max-train-queries", type=int, default=40_000)
    parser.add_argument("--max-val-queries", type=int, default=15_000)
    parser.add_argument("--max-test-queries", type=int, default=30_000)
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument(
        "--n-threads", type=int, default=int(os.getenv("N_THREADS", "4"))
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.getenv("RANDOM_SEED", "42"))
    )
    args = parser.parse_args()

    payload = run_pipeline(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        max_train_queries=args.max_train_queries,
        max_val_queries=args.max_val_queries,
        max_test_queries=args.max_test_queries,
        max_candidates=args.max_candidates,
        n_threads=args.n_threads,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
```

Write `src/recommender/ranker.py` and verify:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "src\recommender\ranker.py"
$content = @'
"""Stage 2 LightGBM LambdaRank training, calibration, evaluation, and MLflow logging."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

from src.recommender import LABEL_GAIN
from src.recommender.candidates import Stage1Retriever
from src.recommender.features import build_feature_matrix
from src.recommender.split import load_and_split_events, sample_query_visitors

TEST_PREDICTIONS_SCHEMA: dict[str, str] = {
    "visitorid": "int64",
    "itemid": "int64",
    "label": "int8",
    "is_cold_start_user": "int8",
    "pop_score": "float32",
    "covis_score": "float32",
    "svd_score": "float32",
    "lgbm_score": "float32",
    "p_click_proxy": "float32",
    "price_proxy": "float32",
    "margin_rate": "float32",
    "expected_unit_margin": "float32",
    "item_train_views": "int32",
}


def get_peak_rss_mb() -> float:
    """Measure process peak RSS in MiB on Windows 11 via Win32 API."""
    if os.name == "nt":
        class _Pmc(ctypes.Structure):
            _fields_ = [
                ("cb", wt.DWORD),
                ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = _Pmc()
        pmc.cb = ctypes.sizeof(_Pmc)
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = wt.HANDLE
        k32.K32GetProcessMemoryInfo.argtypes = [
            wt.HANDLE,
            ctypes.POINTER(_Pmc),
            wt.DWORD,
        ]
        k32.K32GetProcessMemoryInfo.restype = wt.BOOL
        if k32.K32GetProcessMemoryInfo(
            k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
        ):
            return float(pmc.PeakWorkingSetSize / (1024.0 * 1024.0))
    return 0.0


def make_lgb_groups(df: pd.DataFrame) -> np.ndarray:
    """Validate contiguous visitorid ordering and return integer group counts."""
    if len(df) == 0:
        raise ValueError("Cannot build LGBMRanker groups from an empty DataFrame.")
    visitors = df["visitorid"].to_numpy()
    if not df["visitorid"].is_monotonic_increasing:
        _, first_idx = np.unique(visitors, return_index=True)
        n_groups = len(first_idx)
        changes = 1 + int(np.sum(visitors[1:] != visitors[:-1]))
        if changes != n_groups:
            raise ValueError(
                "DataFrame rows are not grouped contiguously by visitorid."
            )
    return df.groupby("visitorid", sort=False).size().to_numpy(dtype=np.int32)


def filter_positive_groups(df: pd.DataFrame) -> pd.DataFrame:
    """Retain visitor groups with at least one positive label for ranker training."""
    pos_visitors = df.loc[df["label"] > 0, "visitorid"].unique()
    filtered = df[df["visitorid"].isin(pos_visitors)].copy()
    if len(filtered) == 0:
        return df.copy()
    return filtered.sort_values(["visitorid", "itemid"], kind="mergesort").reset_index(
        drop=True
    )


def train_lambdarank(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    feature_cols: list[str],
    n_threads: int = 4,
    seed: int = 42,
) -> lgb.LGBMRanker:
    """Train LightGBM LambdaRank with contiguous visitorid groups and early stopping."""
    train_pos = filter_positive_groups(train_df)
    val_pos = filter_positive_groups(val_df)

    x_train = train_pos[feature_cols].astype(np.float32)
    y_train = train_pos["label"].to_numpy(dtype=np.int32)
    g_train = make_lgb_groups(train_pos)

    eff_min_child = min(50, max(1, len(x_train) // 10))
    ranker = lgb.LGBMRanker(
        objective="lambdarank",
        metric="ndcg",
        eval_at=[5, 10],
        label_gain=LABEL_GAIN,
        n_estimators=400,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=eff_min_child,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        n_jobs=n_threads,
        random_state=seed,
        verbose=-1,
    )

    if len(val_pos) > 0 and int(val_pos["label"].max()) > 0:
        x_val = val_pos[feature_cols].astype(np.float32)
        y_val = val_pos["label"].to_numpy(dtype=np.int32)
        g_val = make_lgb_groups(val_pos)
        ranker.fit(
            x_train,
            y_train,
            group=g_train,
            eval_set=[(x_val, y_val)],
            eval_group=[g_val],
            eval_at=[5, 10],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
    else:
        ranker.fit(x_train, y_train, group=g_train)

    return ranker


def calibrate_p_click_proxy(
    val_scores: np.ndarray,
    val_labels: np.ndarray,
    test_scores: np.ndarray,
) -> np.ndarray:
    """Fit Platt logistic calibration on validation scores with single-class fallback."""
    y_bin = (val_labels >= 1).astype(np.int8)
    if len(np.unique(y_bin)) >= 2:
        clf = LogisticRegression(solver="lbfgs", max_iter=500)
        clf.fit(val_scores.reshape(-1, 1), y_bin)
        probs = clf.predict_proba(test_scores.reshape(-1, 1))[:, 1]
    else:
        clipped = np.clip(test_scores.astype(np.float64), -20.0, 20.0)
        probs = 1.0 / (1.0 + np.exp(-clipped))
    return np.clip(probs, 1e-6, 1.0 - 1e-6).astype(np.float32)


def evaluate_ranking_metrics(
    preds_df: pd.DataFrame,
    target_df: pd.DataFrame,
    score_col: str,
) -> dict[str, float]:
    """Compute NDCG@5, NDCG@10, Recall@10, and MRR@10 against full target truth."""
    if len(preds_df) == 0:
        return {
            "ndcg_at_5": 0.0,
            "ndcg_at_10": 0.0,
            "recall_at_10": 0.0,
            "mrr_at_10": 0.0,
        }

    visitors = preds_df["visitorid"].unique()
    truth_df = target_df[target_df["visitorid"].isin(visitors)]
    truth_agg = truth_df.groupby(["visitorid", "itemid"], as_index=False)[
        "event_code"
    ].max()

    total_rel_map = truth_agg.groupby("visitorid")["itemid"].nunique().to_dict()
    truth_sorted = truth_agg.sort_values(
        ["visitorid", "event_code"], ascending=[True, False], kind="mergesort"
    )
    idcg5_map: dict[int, float] = {}
    idcg10_map: dict[int, float] = {}
    for vid, grp in truth_sorted.groupby("visitorid", sort=False):
        gains = (2.0 ** grp["event_code"].to_numpy(dtype=np.float64)) - 1.0
        g5 = gains[:5]
        g10 = gains[:10]
        idcg5_map[int(vid)] = float(np.sum(g5 / np.log2(np.arange(len(g5)) + 2.0)))
        idcg10_map[int(vid)] = float(np.sum(g10 / np.log2(np.arange(len(g10)) + 2.0)))

    ranked = (
        preds_df[["visitorid", "itemid", score_col, "label"]]
        .sort_values(
            ["visitorid", score_col, "itemid"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        .groupby("visitorid", sort=False)
        .head(10)
    )

    ndcg5_list: list[float] = []
    ndcg10_list: list[float] = []
    rec10_list: list[float] = []
    mrr10_list: list[float] = []

    for vid, grp in ranked.groupby("visitorid", sort=False):
        vid_int = int(vid)
        labels = grp["label"].to_numpy(dtype=np.float64)
        gains = np.where(labels > 0, (2.0**labels) - 1.0, 0.0)
        ranks = np.arange(len(labels), dtype=np.float64)
        dcg10 = float(np.sum(gains / np.log2(ranks + 2.0)))
        dcg5 = float(np.sum(gains[:5] / np.log2(ranks[:5] + 2.0)))

        idcg5 = idcg5_map.get(vid_int, 0.0)
        idcg10 = idcg10_map.get(vid_int, 0.0)
        tot_rel = total_rel_map.get(vid_int, 0)

        ndcg5_list.append(dcg5 / idcg5 if idcg5 > 0.0 else 0.0)
        ndcg10_list.append(dcg10 / idcg10 if idcg10 > 0.0 else 0.0)
        hits = int(np.sum(labels > 0))
        rec10_list.append(hits / tot_rel if tot_rel > 0 else 0.0)

        pos_positions = np.flatnonzero(labels > 0)
        mrr10_list.append(
            1.0 / float(pos_positions[0] + 1) if len(pos_positions) else 0.0
        )

    return {
        "ndcg_at_5": float(np.mean(ndcg5_list)) if ndcg5_list else 0.0,
        "ndcg_at_10": float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        "recall_at_10": float(np.mean(rec10_list)) if rec10_list else 0.0,
        "mrr_at_10": float(np.mean(mrr10_list)) if mrr10_list else 0.0,
    }


def save_test_predictions_parquet(df: pd.DataFrame, out_path: Path) -> None:
    """Enforce exact 13-column schema and dtypes before writing Parquet."""
    ordered = df[list(TEST_PREDICTIONS_SCHEMA.keys())].copy()
    for col, dtype_name in TEST_PREDICTIONS_SCHEMA.items():
        ordered[col] = ordered[col].astype(dtype_name)

    pa_schema = pa.schema(
        [
            pa.field("visitorid", pa.int64()),
            pa.field("itemid", pa.int64()),
            pa.field("label", pa.int8()),
            pa.field("is_cold_start_user", pa.int8()),
            pa.field("pop_score", pa.float32()),
            pa.field("covis_score", pa.float32()),
            pa.field("svd_score", pa.float32()),
            pa.field("lgbm_score", pa.float32()),
            pa.field("p_click_proxy", pa.float32()),
            pa.field("price_proxy", pa.float32()),
            pa.field("margin_rate", pa.float32()),
            pa.field("expected_unit_margin", pa.float32()),
            pa.field("item_train_views", pa.int32()),
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(ordered, schema=pa_schema, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")


def run_pipeline(
    processed_dir: Path,
    models_dir: Path,
    reports_dir: Path,
    tracking_uri: str,
    experiment_name: str,
    max_train_queries: int = 40_000,
    max_val_queries: int = 15_000,
    max_test_queries: int = 30_000,
    max_candidates: int = 60,
    n_threads: int = 4,
    seed: int = 42,
) -> dict[str, object]:
    """Execute full two-stage training, evaluation, MLflow logging, and persistence."""
    items_df = pd.read_parquet(processed_dir / "items_enriched.parquet")
    splits = load_and_split_events(processed_dir / "events.parquet")

    train_q = sample_query_visitors(
        splits.ranker_history, splits.ranker_target, max_train_queries, seed=seed
    )
    ret_train = Stage1Retriever().fit(
        splits.ranker_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_ranker_split"],
        seed=seed,
    )
    cand_train = ret_train.retrieve_candidates(train_q, max_candidates=max_candidates)
    train_df, feature_cols = build_feature_matrix(
        cand_train,
        splits.ranker_history,
        splits.ranker_target,
        items_df,
        train_q,
        cutoff_ms=splits.cutoffs["t_ranker_split"],
    )
    del ret_train, cand_train
    gc.collect()

    val_q = sample_query_visitors(
        splits.val_history, splits.val_target, max_val_queries, seed=seed + 1
    )
    ret_val = Stage1Retriever().fit(
        splits.val_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_val_start"],
        seed=seed,
    )
    stage1_recall = ret_val.evaluate_stage1_recall(val_q, splits.val_target)
    cand_val = ret_val.retrieve_candidates(val_q, max_candidates=max_candidates)
    val_df, _ = build_feature_matrix(
        cand_val,
        splits.val_history,
        splits.val_target,
        items_df,
        val_q,
        cutoff_ms=splits.cutoffs["t_val_start"],
    )
    del ret_val, cand_val
    gc.collect()

    ranker = train_lambdarank(
        train_df, val_df, feature_cols, n_threads=n_threads, seed=seed
    )
    val_scores = ranker.predict(val_df[feature_cols].astype(np.float32)).astype(
        np.float32
    )
    val_labels = val_df["label"].to_numpy(dtype=np.int8)
    del train_df, val_df
    gc.collect()

    test_q = sample_query_visitors(
        splits.test_history, splits.test_target, max_test_queries, seed=seed + 2
    )
    ret_test = Stage1Retriever().fit(
        splits.test_history,
        items_df,
        cutoff_ms=splits.cutoffs["t_test_start"],
        seed=seed,
    )
    cand_test = ret_test.retrieve_candidates(test_q, max_candidates=max_candidates)
    test_df, _ = build_feature_matrix(
        cand_test,
        splits.test_history,
        splits.test_target,
        items_df,
        test_q,
        cutoff_ms=splits.cutoffs["t_test_start"],
    )
    del ret_test, cand_test
    gc.collect()

    x_test = test_df[feature_cols].astype(np.float32)
    test_df["lgbm_score"] = ranker.predict(x_test).astype(np.float32)
    test_df["p_click_proxy"] = calibrate_p_click_proxy(
        val_scores, val_labels, test_df["lgbm_score"].to_numpy(dtype=np.float32)
    )

    stage2_rows: list[dict[str, object]] = []
    for model_name, col in (
        ("popularity_baseline", "pop_score"),
        ("covisitation_only", "covis_score"),
        ("svd_bm25_only", "svd_score"),
        ("lgbm_lambdarank", "lgbm_score"),
    ):
        res = evaluate_ranking_metrics(test_df, splits.test_target, col)
        stage2_rows.append({"model": model_name, **res})

    cold_df = test_df[test_df["is_cold_start_user"] == 1]
    ret_df = test_df[test_df["is_cold_start_user"] == 0]
    by_segment = {
        "cold_start": evaluate_ranking_metrics(
            cold_df, splits.test_target, "lgbm_score"
        ),
        "returning": evaluate_ranking_metrics(ret_df, splits.test_target, "lgbm_score"),
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    model_txt_path = models_dir / "lgbm_lambdarank.txt"
    ranker.booster_.save_model(str(model_txt_path))

    preds_path = processed_dir / "test_predictions.parquet"
    save_test_predictions_parquet(test_df, preds_path)

    peak_rss_mb = round(get_peak_rss_mb(), 2)
    metrics_payload: dict[str, object] = {
        "run_date": datetime.now(UTC).strftime("%Y-%m-%d"),
        "peak_rss_mb": peak_rss_mb,
        "split": {
            "train_events": int(len(splits.ranker_history) + len(splits.ranker_target)),
            "val_events": int(len(splits.val_target)),
            "test_events": int(len(splits.test_target)),
            "test_queries": int(test_df["visitorid"].nunique()),
        },
        "stage1_recall": stage1_recall,
        "stage2_ranking": stage2_rows,
        "by_segment": by_segment,
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = reports_dir / "recommender_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    x_sample = x_test.head(5)
    signature = infer_signature(x_sample, ranker.predict(x_sample))

    with mlflow.start_run(run_name="two_stage_covis_svd_lgbm"):
        mlflow.log_params(
            {
                "max_train_queries": max_train_queries,
                "max_val_queries": max_val_queries,
                "max_test_queries": max_test_queries,
                "max_candidates": max_candidates,
                "n_threads": n_threads,
                "seed": seed,
            }
        )
        mlflow.log_metrics(
            {
                "peak_rss_mb": peak_rss_mb,
                **stage1_recall,
                **{f"lgbm_{k}": v for k, v in stage2_rows[-1].items() if k != "model"},
            }
        )
        mlflow.log_artifact(str(metrics_path))
        mlflow.lightgbm.log_model(
            lgb_model=ranker,
            name="lgbm_lambdarank",
            signature=signature,
            input_example=x_sample,
        )

    return metrics_payload


def main() -> None:
    """CLI entrypoint for two-stage recommender training and scoring."""
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="Train two-stage RetailRocket recommender."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path(os.getenv("PROCESSED_DATA_DIR", "data/processed")),
    )
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path(os.getenv("REPORTS_DIR", "reports")),
    )
    parser.add_argument(
        "--tracking-uri",
        type=str,
        default=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
    )
    parser.add_argument(
        "--experiment-name",
        type=str,
        default=os.getenv(
            "MLFLOW_EXPERIMENT_NAME", "retailrocket_two_stage_recommender"
        ),
    )
    parser.add_argument("--max-train-queries", type=int, default=40_000)
    parser.add_argument("--max-val-queries", type=int, default=15_000)
    parser.add_argument("--max-test-queries", type=int, default=30_000)
    parser.add_argument("--max-candidates", type=int, default=60)
    parser.add_argument(
        "--n-threads", type=int, default=int(os.getenv("N_THREADS", "4"))
    )
    parser.add_argument(
        "--seed", type=int, default=int(os.getenv("RANDOM_SEED", "42"))
    )
    args = parser.parse_args()

    payload = run_pipeline(
        processed_dir=args.processed_dir,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        max_train_queries=args.max_train_queries,
        max_val_queries=args.max_val_queries,
        max_test_queries=args.max_test_queries,
        max_candidates=args.max_candidates,
        n_threads=args.n_threads,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
uv run ruff check $outPath
if ($LASTEXITCODE -ne 0) { throw "ruff check failed for $outPath" }
```

---

### Step 3.6 — Execute Two-Stage Recommender, Verify Outputs & Inspect MLflow UI

Run the end-to-end training and scoring pipeline:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run python -m src.recommender.ranker
if ($LASTEXITCODE -ne 0) { throw "Two-stage recommender pipeline failed" }
```

Verify the 13-column Parquet contract, peak RSS ceiling (`<= 2560 MB`), `models/lgbm_lambdarank.txt`, `reports/recommender_metrics.json`, and MLflow SQLite run:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$checkPy = @'
import json
import pathlib
import mlflow
import pyarrow.parquet as pq

t = pq.read_table("data/processed/test_predictions.parquet")
expected = {
    "visitorid": "int64",
    "itemid": "int64",
    "label": "int8",
    "is_cold_start_user": "int8",
    "pop_score": "float",
    "covis_score": "float",
    "svd_score": "float",
    "lgbm_score": "float",
    "p_click_proxy": "float",
    "price_proxy": "float",
    "margin_rate": "float",
    "expected_unit_margin": "float",
    "item_train_views": "int32",
}
actual = {f.name: str(f.type) for f in t.schema}
assert actual == expected, (actual, expected)
df = t.to_pandas()
assert (df["p_click_proxy"] >= 0.0).all() and (df["p_click_proxy"] <= 1.0).all()
assert set(df["label"].unique()).issubset({0, 1, 2, 3})
assert set(df["is_cold_start_user"].unique()).issubset({0, 1})
assert pathlib.Path("models/lgbm_lambdarank.txt").exists()
metrics = json.loads(pathlib.Path("reports/recommender_metrics.json").read_text(encoding="utf-8"))
assert metrics["peak_rss_mb"] <= 2560.0, f"Peak RSS exceeded 2.5 GB: {metrics['peak_rss_mb']}"
assert len(metrics["stage2_ranking"]) == 4
mlflow.set_tracking_uri("sqlite:///mlflow.db")
runs = mlflow.search_runs(experiment_names=["retailrocket_two_stage_recommender"])
assert len(runs) >= 1
print(
    "M3 VERIFIED OK | rows:",
    len(df),
    "| peak_rss_mb:",
    metrics["peak_rss_mb"],
    "| mlflow_runs:",
    len(runs),
)
'@
$checkPy | uv run python -
if ($LASTEXITCODE -ne 0) { throw "Milestone 3 verification failed" }
```

To inspect runs, parameters, and the logged `lgbm_lambdarank` model in the MLflow UI (press `Ctrl+C` when finished):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run mlflow ui --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db
```

---

## Expected Outputs & Zero-Fabrication Results Table

Record your actual observed outputs from `reports/recommender_metrics.json` after running Step 3.6:

| Metric | Observed Value |
|---|---|
| `peak_rss_mb` | `[FILL AFTER RUNNING MILESTONE 3]` |
| Stage 1 `covis_recall_at_50` | `[FILL AFTER RUNNING MILESTONE 3]` |
| Stage 1 `svd_recall_at_50` | `[FILL AFTER RUNNING MILESTONE 3]` |
| Stage 1 `union_recall_at_100` | `[FILL AFTER RUNNING MILESTONE 3]` |
| `popularity_baseline` (`NDCG@10` / `Recall@10` / `MRR@10`) | `[FILL AFTER RUNNING MILESTONE 3]` |
| `covisitation_only` (`NDCG@10` / `Recall@10` / `MRR@10`) | `[FILL AFTER RUNNING MILESTONE 3]` |
| `svd_bm25_only` (`NDCG@10` / `Recall@10` / `MRR@10`) | `[FILL AFTER RUNNING MILESTONE 3]` |
| `lgbm_lambdarank` (`NDCG@10` / `Recall@10` / `MRR@10`) | `[FILL AFTER RUNNING MILESTONE 3]` |

---

## Milestone 3 Definition of Done (DoD)

- [ ] `uv run ruff check src\recommender` exits `0`.
- [ ] `uv run python -m src.recommender.ranker` exits `0` with `peak_rss_mb <= 2560.0`.
- [ ] `data/processed/test_predictions.parquet` matches the exact 13-column schema (`SCOPE.md` section 5).
- [ ] `models/lgbm_lambdarank.txt` and `reports/recommender_metrics.json` exist and are non-empty.
- [ ] MLflow SQLite database `mlflow.db` contains at least 1 logged run under experiment `retailrocket_two_stage_recommender`.

---

## Milestone 3 Git & GitHub Commit & Push (Side-by-Side Workflow)

Before staging, verify `.gitignore` excludes `models/lgbm_lambdarank.txt` (adding `models/*.txt` without UTF-8 BOM if needed), `mlflow.db`, `mlruns/`, and `data/processed/test_predictions.parquet`, while allowing `reports/recommender_metrics.json`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run ruff check src\recommender
if ($LASTEXITCODE -ne 0) { throw "Ruff check failed on src\recommender" }

git check-ignore -q models\lgbm_lambdarank.txt
if ($LASTEXITCODE -ne 0) {
    $giPath = Join-Path $PWD ".gitignore"
    $utf8NoBom = [System.Text.UTF8Encoding]::new($false)
    $existing = [System.IO.File]::ReadAllText($giPath, $utf8NoBom)
    if ($existing -notmatch "(?m)^models/\*\.txt$") {
        $updated = $existing.TrimEnd() + "`nmodels/*.txt`n"
        [System.IO.File]::WriteAllText($giPath, $updated, $utf8NoBom)
        git add .gitignore
        Write-Output "Added models/*.txt to .gitignore (UTF-8 without BOM)"
    }
}

git check-ignore -v mlflow.db mlruns\ models\lgbm_lambdarank.txt data\processed\test_predictions.parquet
if ($LASTEXITCODE -ne 0) { throw "Expected large/runtime artifacts are NOT ignored by .gitignore" }
git check-ignore -v reports\recommender_metrics.json
if ($LASTEXITCODE -eq 0) { throw "reports\recommender_metrics.json is unexpectedly ignored" }

git status --short
git add src\recommender\__init__.py src\recommender\split.py src\recommender\candidates.py src\recommender\features.py src\recommender\ranker.py reports\recommender_metrics.json docs\03_two_stage_recommender_mlflow.md
git status --short
git commit -m "feat(recommender): add two-stage co-visitation/SVD + LGBMRanker MLflow pipeline (M3)"
if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
git push -u origin main
if ($LASTEXITCODE -ne 0) { throw "git push failed" }
git log -1 --stat
```

[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 02 Funnel & Cohort Analytics](02_funnel_and_cohort_analytics.md) | [04 Business Tradeoff Audit →](04_business_tradeoff_audit.md)
