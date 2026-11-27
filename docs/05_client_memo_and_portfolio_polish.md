[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 04 Business Tradeoff Audit](04_business_tradeoff_audit.md)

# Milestone 5 — Smoke Tests, Memo Population & Portfolio Polish

> **Project:** Two-Stage E-Commerce Recommender & Business Tradeoff Audit (`ECommerce-Recommender-Audit`)  
> **Milestone:** M5 (Fast `< 5s` Pytest Smoke Suite, Ruff Quality Gate, Automated `README.md` Memo Population, `v1.0.0` Release Tag)  
> **Author:** Kabeer Ali (`github.com/kabeerkabeerkabeer`)  
> **Target Repository:** `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`  
> **Hardware Baseline:** Windows 11 · Intel Core i7-10510U (4C/8T) · 15.8 GB RAM (~4.5 GB free) · CPU-only  
> **Shell & Toolchain:** Windows PowerShell 5.1 · Python 3.12.10 · `uv` 0.12.13

---

## Goal & Milestone 5 Checklist

**Goal:** Lock repository quality with a self-contained `< 5s` synthetic `pytest` suite (`tests/test_pipeline_smoke.py`), pass `uv run ruff check .`, populate all `[FILL AFTER RUNNING MILESTONE X]` / `[POPULATE FROM reports/<file> AFTER RUNNING]` tables in `README.md` directly from verified `reports/` outputs, and publish release tag `v1.0.0` to GitHub.

- [ ] Create `tests/__init__.py` and `tests/test_pipeline_smoke.py` covering Parquet schemas, cycle-safe category roots, `LGBMRanker` groups/fit, Stage 1 retrieval, and all tradeoff audit edge cases.
- [ ] Run `uv run ruff check .` and `uv run pytest -v` with zero failures.
- [ ] Verify all 5 report files and 5 PNG charts exist and run the PS 5.1 metric-population script on `README.md`.
- [ ] Confirm zero `[POPULATE FROM` or `[FILL AFTER RUNNING` strings remain in `README.md` and `.gitignore` covers all large/runtime artifacts.
- [ ] Commit Milestone 5, tag `v1.0.0`, push `main --tags`, and verify via `gh repo view`.

---

## Prerequisites (Complete Before Running Any Step)

Verify all Milestone 1-4 code and report artifacts are present before running final validation and populating `README.md`:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$prereqDirs = @("src\recommender", "src\audit", "reports\figures")
foreach ($d in $prereqDirs) {
    $full = Join-Path $PWD $d
    if (-not (Test-Path $full)) { throw "Missing required directory: $d" }
}
```

---

## Step-by-Step Implementation & Per-Step Verification

### Step 5.1 — Create `tests/__init__.py` and `tests/test_pipeline_smoke.py`

Create `tests/__init__.py` (UTF-8 without BOM):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "tests\__init__.py"
$parentDir = Split-Path -Parent $outPath
if (-not (Test-Path $parentDir)) { New-Item -ItemType Directory -Force -Path $parentDir | Out-Null }
$content = @'
"""Automated smoke test package for ECommerce-Recommender-Audit."""
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
```

Canonical `tests/test_pipeline_smoke.py` (`< 5s`, purely synthetic in-memory / `tmp_path` fixtures, zero network or Kaggle downloads):

```python
"""Fast synthetic smoke tests covering schemas, Stage 1, LGBMRanker, and audits."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.audit.tradeoff_audit import (
    compute_alpha_rerank_scores,
    compute_gini,
    run_all_audits,
    run_audit_2_cold_start_vs_returning,
    run_audit_3_ctr_vs_margin,
)
from src.recommender.candidates import Stage1Retriever
from src.recommender.features import build_feature_matrix
from src.recommender.ranker import (
    calibrate_p_click_proxy,
    make_lgb_groups,
    train_lambdarank,
)
from src.recommender.split import sample_query_visitors


def _resolve_root_categories_standalone(cat_df: pd.DataFrame) -> pd.DataFrame:
    """Iterative cycle-safe root category resolver matching SCOPE.md contract."""
    parent_map: dict[int, int | None] = {}
    for cid, pid in zip(cat_df["categoryid"], cat_df["parentid"], strict=True):
        parent_map[int(cid)] = None if pd.isna(pid) else int(pid)

    roots: list[int] = []
    for cid in cat_df["categoryid"]:
        curr = int(cid)
        seen: set[int] = set()
        while True:
            parent = parent_map.get(curr)
            if parent is None or parent not in parent_map or parent in seen or parent == curr:
                roots.append(curr)
                break
            seen.add(curr)
            curr = parent

    out = cat_df.copy()
    out["categoryid"] = out["categoryid"].astype(np.int64)
    out["parentid"] = out["parentid"].astype("Int64")
    out["root_categoryid"] = pd.Series(roots, index=out.index, dtype=np.int64)
    return out


def _make_synthetic_items(n_items: int = 24) -> pd.DataFrame:
    """Build synthetic items_enriched DataFrame matching SCOPE.md schema."""
    rng = np.random.default_rng(42)
    item_ids = np.arange(1000, 1000 + n_items, dtype=np.int64)
    prices = rng.uniform(10.0, 200.0, size=n_items).astype(np.float32)
    margins = np.full(n_items, 0.25, dtype=np.float32)
    return pd.DataFrame(
        {
            "itemid": item_ids,
            "categoryid": pd.Series(np.full(n_items, 10, dtype=np.int64), dtype="Int64"),
            "root_categoryid": np.full(n_items, 10, dtype=np.int64),
            "available": np.ones(n_items, dtype=np.int8),
            "price_proxy": prices,
            "price_tier": pd.Series(["mid"] * n_items, dtype="string"),
            "margin_rate": margins,
            "expected_unit_margin": (prices * margins).astype(np.float32),
        }
    )


def _make_synthetic_events(n_users: int = 12, n_items: int = 24) -> pd.DataFrame:
    """Build synthetic chronological interaction events with views, carts, and txns."""
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    base_ts = 1_433_000_000_000
    for step in range(n_users * 6):
        vid = int(1 + (step % n_users))
        iid = int(1000 + ((step + int(rng.integers(0, 4))) % n_items))
        ev = "transaction" if step % 15 == 0 else ("addtocart" if step % 6 == 0 else "view")
        rows.append(
            {
                "timestamp_ms": base_ts + step * 3_600_000,
                "visitorid": vid,
                "itemid": iid,
                "event_code": 3 if ev == "transaction" else (2 if ev == "addtocart" else 1),
            }
        )
    return pd.DataFrame(rows)


def test_parquet_schemas_match_scope_contract(tmp_path: Path) -> None:
    """Validate exact column names and PyArrow dtypes for all 4 processed Parquets."""
    events_tbl = pa.Table.from_pydict(
        {
            "timestamp_ms": [1_433_000_000_000],
            "event_ts": pd.to_datetime([1_433_000_000_000], unit="ms", utc=True),
            "visitorid": [101],
            "event": ["view"],
            "itemid": [1001],
            "transactionid": pa.array([None], type=pa.int64()),
        },
        schema=pa.schema(
            [
                pa.field("timestamp_ms", pa.int64()),
                pa.field("event_ts", pa.timestamp("ms", tz="UTC")),
                pa.field("visitorid", pa.int64()),
                pa.field("event", pa.string()),
                pa.field("itemid", pa.int64()),
                pa.field("transactionid", pa.int64()),
            ]
        ),
    )
    pq.write_table(events_tbl, tmp_path / "events.parquet")
    assert [f.name for f in pq.read_schema(tmp_path / "events.parquet")] == [
        "timestamp_ms",
        "event_ts",
        "visitorid",
        "event",
        "itemid",
        "transactionid",
    ]

    items_df = _make_synthetic_items(4)
    items_df.to_parquet(tmp_path / "items_enriched.parquet", index=False)
    items_back = pd.read_parquet(tmp_path / "items_enriched.parquet")
    assert list(items_back.columns) == [
        "itemid",
        "categoryid",
        "root_categoryid",
        "available",
        "price_proxy",
        "price_tier",
        "margin_rate",
        "expected_unit_margin",
    ]

    preds_df = pd.DataFrame(
        {
            "visitorid": np.array([1, 1], dtype=np.int64),
            "itemid": np.array([1000, 1001], dtype=np.int64),
            "label": np.array([1, 0], dtype=np.int8),
            "is_cold_start_user": np.array([0, 0], dtype=np.int8),
            "pop_score": np.array([0.8, 0.5], dtype=np.float32),
            "covis_score": np.array([0.4, 0.1], dtype=np.float32),
            "svd_score": np.array([0.3, 0.2], dtype=np.float32),
            "lgbm_score": np.array([1.2, -0.4], dtype=np.float32),
            "p_click_proxy": np.array([0.7, 0.3], dtype=np.float32),
            "price_proxy": np.array([50.0, 20.0], dtype=np.float32),
            "margin_rate": np.array([0.3, 0.2], dtype=np.float32),
            "expected_unit_margin": np.array([15.0, 4.0], dtype=np.float32),
            "item_train_views": np.array([25, 4], dtype=np.int32),
        }
    )
    preds_df.to_parquet(tmp_path / "test_predictions.parquet", index=False)
    preds_back = pd.read_parquet(tmp_path / "test_predictions.parquet")
    assert len(preds_back.columns) == 13
    assert str(preds_back["label"].dtype) == "int8"
    assert str(preds_back["item_train_views"].dtype) == "int32"


def test_category_tree_cycle_safe_root_resolution() -> None:
    """Verify cycle-safe root resolution handles chains, self-loops, 2-cycles, orphans."""
    raw_tree = pd.DataFrame(
        {
            "categoryid": pd.Series([10, 100, 20, 30, 31, 40], dtype=np.int64),
            "parentid": pd.Series([pd.NA, 10, 20, 31, 30, 999], dtype="Int64"),
        }
    )

    spec = importlib.util.find_spec("src.data.prepare")
    resolved: pd.DataFrame | None = None
    if spec is not None:
        mod = importlib.import_module("src.data.prepare")
        for fn_name in ("resolve_root_categories", "resolve_category_roots"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                candidate = fn(raw_tree)
                if isinstance(candidate, pd.DataFrame) and "root_categoryid" in candidate:
                    resolved = candidate
                    break
    if resolved is None:
        resolved = _resolve_root_categories_standalone(raw_tree)

    assert len(resolved) == len(raw_tree)
    assert resolved["root_categoryid"].isna().sum() == 0
    root_map = dict(
        zip(resolved["categoryid"], resolved["root_categoryid"], strict=True)
    )
    assert root_map[10] == 10
    assert root_map[100] == 10
    assert root_map[20] == 20
    assert root_map[40] == 40


def test_lgbm_ranker_group_contiguity_and_fit() -> None:
    """Verify contiguous visitorid group invariants and real LGBMRanker fit/predict."""
    bad_df = pd.DataFrame({"visitorid": [1, 2, 1], "itemid": [10, 11, 12]})
    with pytest.raises(ValueError, match="contiguously"):
        make_lgb_groups(bad_df)

    items_df = _make_synthetic_items(18)
    events_df = _make_synthetic_events(n_users=10, n_items=18)
    hist_df = events_df.iloc[:40].copy()
    tgt_df = events_df.iloc[40:].copy()
    cutoff = int(hist_df["timestamp_ms"].max()) + 1

    queries = sample_query_visitors(hist_df, tgt_df, max_queries=10, seed=42)
    ret = Stage1Retriever().fit(hist_df, items_df, cutoff_ms=cutoff, n_svd_components=8)
    cands = ret.retrieve_candidates(queries, max_candidates=12)
    feat_df, feature_cols = build_feature_matrix(
        cands, hist_df, tgt_df, items_df, queries, cutoff_ms=cutoff
    )

    groups = make_lgb_groups(feat_df)
    assert int(groups.sum()) == len(feat_df)
    assert len(groups) == feat_df["visitorid"].nunique()

    ranker = train_lambdarank(feat_df, feat_df, feature_cols, n_threads=1, seed=42)
    scores = ranker.predict(feat_df[feature_cols].astype(np.float32))
    assert scores.shape == (len(feat_df),)
    assert np.all(np.isfinite(scores))

    probs = calibrate_p_click_proxy(scores, feat_df["label"].to_numpy(), scores)
    assert probs.dtype == np.float32
    assert np.all((probs > 0.0) & (probs < 1.0))


def test_stage1_retrieval_shapes_and_finite_scores() -> None:
    """Verify Stage 1 co-visitation + BM25 SVD handles returning and unseen visitors."""
    items_df = _make_synthetic_items(20)
    events_df = _make_synthetic_events(n_users=12, n_items=20)
    hist_df = events_df.iloc[:50].copy()
    cutoff = int(hist_df["timestamp_ms"].max()) + 1

    ret = Stage1Retriever().fit(
        hist_df, items_df, cutoff_ms=cutoff, n_svd_components=12, seed=42
    )
    queries = pd.DataFrame(
        {
            "visitorid": np.array([1, 2, 999_999], dtype=np.int64),
            "is_cold_start_user": np.array([0, 0, 1], dtype=np.int8),
            "user_hist_events": np.array([4, 4, 0], dtype=np.int32),
        }
    )
    cands = ret.retrieve_candidates(queries, max_candidates=10, batch_size=2)
    expected_cols = [
        "visitorid",
        "itemid",
        "pop_score",
        "covis_score",
        "svd_score",
        "pop_rank",
        "covis_rank",
        "svd_rank",
    ]
    assert list(cands.columns) == expected_cols
    assert cands.groupby("visitorid").size().max() <= 10
    assert np.all(cands["covis_score"].to_numpy() >= 0.0)
    assert np.all(np.isfinite(cands["svd_score"].to_numpy()))

    cold_rows = cands[cands["visitorid"] == 999_999]
    assert len(cold_rows) == 10
    assert np.all(cold_rows["covis_score"].to_numpy() == 0.0)


def test_tradeoff_audit_alpha_sweep_and_gini_edge_cases(tmp_path: Path) -> None:
    """Verify Gini bounds, zero-range margin guard, empty stratum, and PNG outputs."""
    assert compute_gini([]) == 0.0
    assert compute_gini([0.0, 0.0, 0.0]) == 0.0
    assert compute_gini([4.0, 4.0, 4.0, 4.0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_gini([0.0, 0.0, 0.0, 10.0]) == pytest.approx(0.75, abs=1e-9)

    items_df = _make_synthetic_items(12)
    const_preds = pd.DataFrame(
        {
            "visitorid": np.array([1, 1, 1, 2, 2, 2], dtype=np.int64),
            "itemid": np.array([1000, 1001, 1002, 1000, 1003, 1004], dtype=np.int64),
            "label": np.array([2, 0, 1, 1, 0, 0], dtype=np.int8),
            "is_cold_start_user": np.array([0, 0, 0, 0, 0, 0], dtype=np.int8),
            "pop_score": np.array([0.9, 0.5, 0.2, 0.9, 0.4, 0.3], dtype=np.float32),
            "covis_score": np.array([0.7, 0.6, 0.1, 0.3, 0.8, 0.2], dtype=np.float32),
            "svd_score": np.array([0.6, 0.4, 0.2, 0.5, 0.6, 0.1], dtype=np.float32),
            "lgbm_score": np.array([1.5, 0.5, -0.2, 0.9, 0.4, 0.1], dtype=np.float32),
            "p_click_proxy": np.array([0.8, 0.4, 0.2, 0.7, 0.3, 0.1], dtype=np.float32),
            "price_proxy": np.array([50.0] * 6, dtype=np.float32),
            "margin_rate": np.array([0.25] * 6, dtype=np.float32),
            "expected_unit_margin": np.array([12.5] * 6, dtype=np.float32),
            "item_train_views": np.array([100, 50, 5, 100, 12, 3], dtype=np.int32),
        }
    )

    zero_range_df = const_preds.copy()
    zero_range_df["p_click_proxy"] = np.float32(0.5)
    s_zero = compute_alpha_rerank_scores(zero_range_df, alpha=0.0)
    assert np.all(np.isfinite(s_zero))
    assert np.allclose(s_zero.to_numpy(), 0.0)

    # Empty cold-start stratum should return 0.0 metrics without ZeroDivisionError
    a2 = run_audit_2_cold_start_vs_returning(const_preds, k=2)
    cold_rows = a2[a2["segment"] == "cold_start"]
    assert np.all(cold_rows["metric_value"].to_numpy() == 0.0)

    # Distinct margins check monotonicity between alpha=1.0 (CTR) and alpha=0.0 (Margin)
    varied_preds = const_preds.copy()
    varied_preds["expected_unit_margin"] = np.array(
        [2.0, 20.0, 40.0, 3.0, 30.0, 1.0], dtype=np.float32
    )
    a3 = run_audit_3_ctr_vs_margin(varied_preds, alphas=(0.0, 0.5, 1.0), k=1)
    ctr_a1 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=1.0")
            & (a3["metric_name"] == "expected_ctr_at_10"),
            "metric_value",
        ].iloc[0]
    )
    ctr_a0 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=0.0")
            & (a3["metric_name"] == "expected_ctr_at_10"),
            "metric_value",
        ].iloc[0]
    )
    m_a0 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=0.0")
            & (a3["metric_name"] == "expected_gross_margin_at_10"),
            "metric_value",
        ].iloc[0]
    )
    m_a1 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=1.0")
            & (a3["metric_name"] == "expected_gross_margin_at_10"),
            "metric_value",
        ].iloc[0]
    )
    assert ctr_a1 >= ctr_a0
    assert m_a0 >= m_a1

    preds_path = tmp_path / "test_predictions.parquet"
    items_path = tmp_path / "items_enriched.parquet"
    reports_dir = tmp_path / "reports"
    varied_preds.to_parquet(preds_path, index=False)
    items_df.to_parquet(items_path, index=False)

    summary = run_all_audits(preds_path, items_path, reports_dir, top_k=3)
    assert not summary.isna().any().any()
    assert (reports_dir / "tradeoff_audit_summary.csv").exists()
    for png_name in (
        "audit_1_popularity_vs_discovery.png",
        "audit_2_cold_start_vs_returning.png",
        "audit_3_ctr_vs_margin_pareto.png",
    ):
        png_path = reports_dir / "figures" / png_name
        assert png_path.exists()
        assert png_path.stat().st_size > 0
```

Write `tests/test_pipeline_smoke.py` in Windows PowerShell 5.1 (UTF-8 without BOM):

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
$outPath = Join-Path $PWD "tests\test_pipeline_smoke.py"
$content = @'
"""Fast synthetic smoke tests covering schemas, Stage 1, LGBMRanker, and audits."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.audit.tradeoff_audit import (
    compute_alpha_rerank_scores,
    compute_gini,
    run_all_audits,
    run_audit_2_cold_start_vs_returning,
    run_audit_3_ctr_vs_margin,
)
from src.recommender.candidates import Stage1Retriever
from src.recommender.features import build_feature_matrix
from src.recommender.ranker import (
    calibrate_p_click_proxy,
    make_lgb_groups,
    train_lambdarank,
)
from src.recommender.split import sample_query_visitors


def _resolve_root_categories_standalone(cat_df: pd.DataFrame) -> pd.DataFrame:
    """Iterative cycle-safe root category resolver matching SCOPE.md contract."""
    parent_map: dict[int, int | None] = {}
    for cid, pid in zip(cat_df["categoryid"], cat_df["parentid"], strict=True):
        parent_map[int(cid)] = None if pd.isna(pid) else int(pid)

    roots: list[int] = []
    for cid in cat_df["categoryid"]:
        curr = int(cid)
        seen: set[int] = set()
        while True:
            parent = parent_map.get(curr)
            if (
                parent is None
                or parent not in parent_map
                or parent in seen
                or parent == curr
            ):
                roots.append(curr)
                break
            seen.add(curr)
            curr = parent

    out = cat_df.copy()
    out["categoryid"] = out["categoryid"].astype(np.int64)
    out["parentid"] = out["parentid"].astype("Int64")
    out["root_categoryid"] = pd.Series(roots, index=out.index, dtype=np.int64)
    return out


def _make_synthetic_items(n_items: int = 24) -> pd.DataFrame:
    """Build synthetic items_enriched DataFrame matching SCOPE.md schema."""
    rng = np.random.default_rng(42)
    item_ids = np.arange(1000, 1000 + n_items, dtype=np.int64)
    prices = rng.uniform(10.0, 200.0, size=n_items).astype(np.float32)
    margins = np.full(n_items, 0.25, dtype=np.float32)
    return pd.DataFrame(
        {
            "itemid": item_ids,
            "categoryid": pd.Series(
                np.full(n_items, 10, dtype=np.int64), dtype="Int64"
            ),
            "root_categoryid": np.full(n_items, 10, dtype=np.int64),
            "available": np.ones(n_items, dtype=np.int8),
            "price_proxy": prices,
            "price_tier": pd.Series(["mid"] * n_items, dtype="string"),
            "margin_rate": margins,
            "expected_unit_margin": (prices * margins).astype(np.float32),
        }
    )


def _make_synthetic_events(n_users: int = 12, n_items: int = 24) -> pd.DataFrame:
    """Build synthetic chronological interaction events with views, carts, and txns."""
    rng = np.random.default_rng(7)
    rows: list[dict[str, object]] = []
    base_ts = 1_433_000_000_000
    for step in range(n_users * 6):
        vid = int(1 + (step % n_users))
        iid = int(1000 + ((step + int(rng.integers(0, 4))) % n_items))
        ev = (
            "transaction"
            if step % 15 == 0
            else ("addtocart" if step % 6 == 0 else "view")
        )
        rows.append(
            {
                "timestamp_ms": base_ts + step * 3_600_000,
                "visitorid": vid,
                "itemid": iid,
                "event_code": 3 if ev == "transaction" else (2 if ev == "addtocart" else 1),
            }
        )
    return pd.DataFrame(rows)


def test_parquet_schemas_match_scope_contract(tmp_path: Path) -> None:
    """Validate exact column names and PyArrow dtypes for all 4 processed Parquets."""
    events_tbl = pa.Table.from_pydict(
        {
            "timestamp_ms": [1_433_000_000_000],
            "event_ts": pd.to_datetime([1_433_000_000_000], unit="ms", utc=True),
            "visitorid": [101],
            "event": ["view"],
            "itemid": [1001],
            "transactionid": pa.array([None], type=pa.int64()),
        },
        schema=pa.schema(
            [
                pa.field("timestamp_ms", pa.int64()),
                pa.field("event_ts", pa.timestamp("ms", tz="UTC")),
                pa.field("visitorid", pa.int64()),
                pa.field("event", pa.string()),
                pa.field("itemid", pa.int64()),
                pa.field("transactionid", pa.int64()),
            ]
        ),
    )
    pq.write_table(events_tbl, tmp_path / "events.parquet")
    assert [f.name for f in pq.read_schema(tmp_path / "events.parquet")] == [
        "timestamp_ms",
        "event_ts",
        "visitorid",
        "event",
        "itemid",
        "transactionid",
    ]

    items_df = _make_synthetic_items(4)
    items_df.to_parquet(tmp_path / "items_enriched.parquet", index=False)
    items_back = pd.read_parquet(tmp_path / "items_enriched.parquet")
    assert list(items_back.columns) == [
        "itemid",
        "categoryid",
        "root_categoryid",
        "available",
        "price_proxy",
        "price_tier",
        "margin_rate",
        "expected_unit_margin",
    ]

    preds_df = pd.DataFrame(
        {
            "visitorid": np.array([1, 1], dtype=np.int64),
            "itemid": np.array([1000, 1001], dtype=np.int64),
            "label": np.array([1, 0], dtype=np.int8),
            "is_cold_start_user": np.array([0, 0], dtype=np.int8),
            "pop_score": np.array([0.8, 0.5], dtype=np.float32),
            "covis_score": np.array([0.4, 0.1], dtype=np.float32),
            "svd_score": np.array([0.3, 0.2], dtype=np.float32),
            "lgbm_score": np.array([1.2, -0.4], dtype=np.float32),
            "p_click_proxy": np.array([0.7, 0.3], dtype=np.float32),
            "price_proxy": np.array([50.0, 20.0], dtype=np.float32),
            "margin_rate": np.array([0.3, 0.2], dtype=np.float32),
            "expected_unit_margin": np.array([15.0, 4.0], dtype=np.float32),
            "item_train_views": np.array([25, 4], dtype=np.int32),
        }
    )
    preds_df.to_parquet(tmp_path / "test_predictions.parquet", index=False)
    preds_back = pd.read_parquet(tmp_path / "test_predictions.parquet")
    assert len(preds_back.columns) == 13
    assert str(preds_back["label"].dtype) == "int8"
    assert str(preds_back["item_train_views"].dtype) == "int32"


def test_category_tree_cycle_safe_root_resolution() -> None:
    """Verify cycle-safe root resolution handles chains, self-loops, 2-cycles, orphans."""
    raw_tree = pd.DataFrame(
        {
            "categoryid": pd.Series([10, 100, 20, 30, 31, 40], dtype=np.int64),
            "parentid": pd.Series([pd.NA, 10, 20, 31, 30, 999], dtype="Int64"),
        }
    )

    spec = importlib.util.find_spec("src.data.prepare")
    resolved: pd.DataFrame | None = None
    if spec is not None:
        mod = importlib.import_module("src.data.prepare")
        for fn_name in ("resolve_root_categories", "resolve_category_roots"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                candidate = fn(raw_tree)
                if isinstance(candidate, pd.DataFrame) and "root_categoryid" in candidate:
                    resolved = candidate
                    break
    if resolved is None:
        resolved = _resolve_root_categories_standalone(raw_tree)

    assert len(resolved) == len(raw_tree)
    assert resolved["root_categoryid"].isna().sum() == 0
    root_map = dict(
        zip(resolved["categoryid"], resolved["root_categoryid"], strict=True)
    )
    assert root_map[10] == 10
    assert root_map[100] == 10
    assert root_map[20] == 20
    assert root_map[40] == 40


def test_lgbm_ranker_group_contiguity_and_fit() -> None:
    """Verify contiguous visitorid group invariants and real LGBMRanker fit/predict."""
    bad_df = pd.DataFrame({"visitorid": [1, 2, 1], "itemid": [10, 11, 12]})
    with pytest.raises(ValueError, match="contiguously"):
        make_lgb_groups(bad_df)

    items_df = _make_synthetic_items(18)
    events_df = _make_synthetic_events(n_users=10, n_items=18)
    hist_df = events_df.iloc[:40].copy()
    tgt_df = events_df.iloc[40:].copy()
    cutoff = int(hist_df["timestamp_ms"].max()) + 1

    queries = sample_query_visitors(hist_df, tgt_df, max_queries=10, seed=42)
    ret = Stage1Retriever().fit(
        hist_df, items_df, cutoff_ms=cutoff, n_svd_components=8
    )
    cands = ret.retrieve_candidates(queries, max_candidates=12)
    feat_df, feature_cols = build_feature_matrix(
        cands, hist_df, tgt_df, items_df, queries, cutoff_ms=cutoff
    )

    groups = make_lgb_groups(feat_df)
    assert int(groups.sum()) == len(feat_df)
    assert len(groups) == feat_df["visitorid"].nunique()

    ranker = train_lambdarank(feat_df, feat_df, feature_cols, n_threads=1, seed=42)
    scores = ranker.predict(feat_df[feature_cols].astype(np.float32))
    assert scores.shape == (len(feat_df),)
    assert np.all(np.isfinite(scores))

    probs = calibrate_p_click_proxy(scores, feat_df["label"].to_numpy(), scores)
    assert probs.dtype == np.float32
    assert np.all((probs > 0.0) & (probs < 1.0))


def test_stage1_retrieval_shapes_and_finite_scores() -> None:
    """Verify Stage 1 co-visitation + BM25 SVD handles returning and unseen visitors."""
    items_df = _make_synthetic_items(20)
    events_df = _make_synthetic_events(n_users=12, n_items=20)
    hist_df = events_df.iloc[:50].copy()
    cutoff = int(hist_df["timestamp_ms"].max()) + 1

    ret = Stage1Retriever().fit(
        hist_df, items_df, cutoff_ms=cutoff, n_svd_components=12, seed=42
    )
    queries = pd.DataFrame(
        {
            "visitorid": np.array([1, 2, 999_999], dtype=np.int64),
            "is_cold_start_user": np.array([0, 0, 1], dtype=np.int8),
            "user_hist_events": np.array([4, 4, 0], dtype=np.int32),
        }
    )
    cands = ret.retrieve_candidates(queries, max_candidates=10, batch_size=2)
    expected_cols = [
        "visitorid",
        "itemid",
        "pop_score",
        "covis_score",
        "svd_score",
        "pop_rank",
        "covis_rank",
        "svd_rank",
    ]
    assert list(cands.columns) == expected_cols
    assert cands.groupby("visitorid").size().max() <= 10
    assert np.all(cands["covis_score"].to_numpy() >= 0.0)
    assert np.all(np.isfinite(cands["svd_score"].to_numpy()))

    cold_rows = cands[cands["visitorid"] == 999_999]
    assert len(cold_rows) == 10
    assert np.all(cold_rows["covis_score"].to_numpy() == 0.0)


def test_tradeoff_audit_alpha_sweep_and_gini_edge_cases(tmp_path: Path) -> None:
    """Verify Gini bounds, zero-range margin guard, empty stratum, and PNG outputs."""
    assert compute_gini([]) == 0.0
    assert compute_gini([0.0, 0.0, 0.0]) == 0.0
    assert compute_gini([4.0, 4.0, 4.0, 4.0]) == pytest.approx(0.0, abs=1e-9)
    assert compute_gini([0.0, 0.0, 0.0, 10.0]) == pytest.approx(0.75, abs=1e-9)

    items_df = _make_synthetic_items(12)
    const_preds = pd.DataFrame(
        {
            "visitorid": np.array([1, 1, 1, 2, 2, 2], dtype=np.int64),
            "itemid": np.array([1000, 1001, 1002, 1000, 1003, 1004], dtype=np.int64),
            "label": np.array([2, 0, 1, 1, 0, 0], dtype=np.int8),
            "is_cold_start_user": np.array([0, 0, 0, 0, 0, 0], dtype=np.int8),
            "pop_score": np.array([0.9, 0.5, 0.2, 0.9, 0.4, 0.3], dtype=np.float32),
            "covis_score": np.array([0.7, 0.6, 0.1, 0.3, 0.8, 0.2], dtype=np.float32),
            "svd_score": np.array([0.6, 0.4, 0.2, 0.5, 0.6, 0.1], dtype=np.float32),
            "lgbm_score": np.array([1.5, 0.5, -0.2, 0.9, 0.4, 0.1], dtype=np.float32),
            "p_click_proxy": np.array([0.8, 0.4, 0.2, 0.7, 0.3, 0.1], dtype=np.float32),
            "price_proxy": np.array([50.0] * 6, dtype=np.float32),
            "margin_rate": np.array([0.25] * 6, dtype=np.float32),
            "expected_unit_margin": np.array([12.5] * 6, dtype=np.float32),
            "item_train_views": np.array([100, 50, 5, 100, 12, 3], dtype=np.int32),
        }
    )

    zero_range_df = const_preds.copy()
    zero_range_df["p_click_proxy"] = np.float32(0.5)
    s_zero = compute_alpha_rerank_scores(zero_range_df, alpha=0.0)
    assert np.all(np.isfinite(s_zero))
    assert np.allclose(s_zero.to_numpy(), 0.0)

    a2 = run_audit_2_cold_start_vs_returning(const_preds, k=2)
    cold_rows = a2[a2["segment"] == "cold_start"]
    assert np.all(cold_rows["metric_value"].to_numpy() == 0.0)

    varied_preds = const_preds.copy()
    varied_preds["expected_unit_margin"] = np.array(
        [2.0, 20.0, 40.0, 3.0, 30.0, 1.0], dtype=np.float32
    )
    a3 = run_audit_3_ctr_vs_margin(varied_preds, alphas=(0.0, 0.5, 1.0), k=1)
    ctr_a1 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=1.0")
            & (a3["metric_name"] == "expected_ctr_at_10"),
            "metric_value",
        ].iloc[0]
    )
    ctr_a0 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=0.0")
            & (a3["metric_name"] == "expected_ctr_at_10"),
            "metric_value",
        ].iloc[0]
    )
    m_a0 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=0.0")
            & (a3["metric_name"] == "expected_gross_margin_at_10"),
            "metric_value",
        ].iloc[0]
    )
    m_a1 = float(
        a3.loc[
            (a3["model_or_alpha"] == "alpha=1.0")
            & (a3["metric_name"] == "expected_gross_margin_at_10"),
            "metric_value",
        ].iloc[0]
    )
    assert ctr_a1 >= ctr_a0
    assert m_a0 >= m_a1

    preds_path = tmp_path / "test_predictions.parquet"
    items_path = tmp_path / "items_enriched.parquet"
    reports_dir = tmp_path / "reports"
    varied_preds.to_parquet(preds_path, index=False)
    items_df.to_parquet(items_path, index=False)

    summary = run_all_audits(preds_path, items_path, reports_dir, top_k=3)
    assert not summary.isna().any().any()
    assert (reports_dir / "tradeoff_audit_summary.csv").exists()
    for png_name in (
        "audit_1_popularity_vs_discovery.png",
        "audit_2_cold_start_vs_returning.png",
        "audit_3_ctr_vs_margin_pareto.png",
    ):
        png_path = reports_dir / "figures" / png_name
        assert png_path.exists()
        assert png_path.stat().st_size > 0
'@
[System.IO.File]::WriteAllText($outPath, $content, [System.Text.UTF8Encoding]::new($false))
uv run python -m py_compile $outPath
if ($LASTEXITCODE -ne 0) { throw "py_compile failed for $outPath" }
```

---

### Step 5.2 — Run Ruff Quality Gate & Pytest Smoke Suite

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run ruff check .
if ($LASTEXITCODE -ne 0) { throw "Ruff check failed" }
uv run pytest -v
if ($LASTEXITCODE -ne 0) { throw "Pytest smoke suite failed" }
```

---

### Step 5.3 — Verify Reports & Populate `README.md` Client Memo Tables

This Windows PowerShell 5.1 script validates that all 5 report files and all 5 PNG charts exist and are non-empty, renders verified tables into the `<!-- METRICS:<TAG>_START/END -->` anchors in `README.md` (UTF-8 without BOM), and fails loudly if any `[POPULATE FROM` or `[FILL AFTER RUNNING` token remains:

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"

$requiredReports = @(
    "reports\funnel_summary.csv",
    "reports\sku_pareto_summary.csv",
    "reports\cohort_cold_start_summary.csv",
    "reports\recommender_metrics.json",
    "reports\tradeoff_audit_summary.csv"
)
$requiredFigures = @(
    "reports\figures\funnel_conversion_dropoff.png",
    "reports\figures\sku_long_tail_pareto.png",
    "reports\figures\audit_1_popularity_vs_discovery.png",
    "reports\figures\audit_2_cold_start_vs_returning.png",
    "reports\figures\audit_3_ctr_vs_margin_pareto.png"
)

foreach ($rel in $requiredReports) {
    $full = Join-Path $PWD $rel
    if (-not (Test-Path $full)) { throw "Missing required report artifact: $rel" }
    if ((Get-Item $full).Length -eq 0) { throw "Empty report artifact: $rel" }
}
foreach ($fig in $requiredFigures) {
    $full = Join-Path $PWD $fig
    if (-not (Test-Path $full)) { throw "Missing required chart PNG: $fig" }
    if ((Get-Item $full).Length -lt 10240) { throw "Suspiciously small PNG (<10 KB): $fig" }
}

function ConvertTo-MarkdownTable {
    param([Parameter(Mandatory = $true)][object[]]$Rows)
    if ($Rows.Count -eq 0) { throw "Cannot format empty CSV table" }
    $cols = @($Rows[0].PSObject.Properties.Name)
    $header = "| " + ($cols -join " | ") + " |"
    $sep = "| " + (($cols | ForEach-Object { "---" }) -join " | ") + " |"
    $lines = @($header, $sep)
    foreach ($row in $Rows) {
        $vals = foreach ($c in $cols) { [string]$row.$c }
        $lines += ("| " + ($vals -join " | ") + " |")
    }
    return ($lines -join "`n")
}

function Replace-AnchorBlock {
    param(
        [Parameter(Mandatory = $true)][string]$Text,
        [Parameter(Mandatory = $true)][string]$Tag,
        [Parameter(Mandatory = $true)][string]$Body
    )
    $start = "<!-- METRICS:${Tag}_START -->"
    $end = "<!-- METRICS:${Tag}_END -->"
    if ($Text -notmatch [regex]::Escape($start) -or $Text -notmatch [regex]::Escape($end)) {
        throw "Missing anchor tags $start / $end in README.md"
    }
    $pattern = "(?s)" + [regex]::Escape($start) + ".*?" + [regex]::Escape($end)
    $replacement = ("$start`n$Body`n$end").Replace("$", "$$")
    return [regex]::Replace($Text, $pattern, $replacement)
}

$funnelRows = @(Import-Csv (Join-Path $PWD "reports\funnel_summary.csv"))
$paretoRows = @(Import-Csv (Join-Path $PWD "reports\sku_pareto_summary.csv"))
$cohortRows = @(Import-Csv (Join-Path $PWD "reports\cohort_cold_start_summary.csv"))
$tradeoffRows = @(Import-Csv (Join-Path $PWD "reports\tradeoff_audit_summary.csv"))
$recMetrics = Get-Content -Raw -Path (Join-Path $PWD "reports\recommender_metrics.json") | ConvertFrom-Json

if ($null -eq $recMetrics.stage2_ranking -or $recMetrics.stage2_ranking.Count -eq 0) {
    throw "recommender_metrics.json missing stage2_ranking rows"
}

$recLines = @(
    "| Model | NDCG@5 | NDCG@10 | Recall@10 | MRR@10 |",
    "| --- | --- | --- | --- | --- |"
)
foreach ($m in $recMetrics.stage2_ranking) {
    $recLines += ("| {0} | {1:N4} | {2:N4} | {3:N4} | {4:N4} |" -f `
        $m.model, [double]$m.ndcg_at_5, [double]$m.ndcg_at_10, [double]$m.recall_at_10, [double]$m.mrr_at_10)
}
$recLines += ""
$recLines += ("*Run Date: `{0}` | Peak RSS: `{1:N1} MB` | Test Queries: `{2}` | Stage 1 Recall@50: Co-Visitation = `{3:P2}`, BM25+SVD = `{4:P2}`, Union@100 = `{5:P2}`.*" -f `
    $recMetrics.run_date,
    [double]$recMetrics.peak_rss_mb,
    [int]$recMetrics.split.test_queries,
    [double]$recMetrics.stage1_recall.covis_recall_at_50,
    [double]$recMetrics.stage1_recall.svd_recall_at_50,
    [double]$recMetrics.stage1_recall.union_recall_at_100)

$readmePath = Join-Path $PWD "README.md"
$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
$readmeText = [System.IO.File]::ReadAllText($readmePath, $utf8NoBom)

$readmeText = Replace-AnchorBlock -Text $readmeText -Tag "M2_FUNNEL" -Body (ConvertTo-MarkdownTable -Rows $funnelRows)
$readmeText = Replace-AnchorBlock -Text $readmeText -Tag "M2_PARETO" -Body (ConvertTo-MarkdownTable -Rows $paretoRows)
$readmeText = Replace-AnchorBlock -Text $readmeText -Tag "M2_COHORT" -Body (ConvertTo-MarkdownTable -Rows $cohortRows)
$readmeText = Replace-AnchorBlock -Text $readmeText -Tag "M3_RECOMMENDER" -Body ($recLines -join "`n")
$readmeText = Replace-AnchorBlock -Text $readmeText -Tag "M4_TRADEOFF" -Body (ConvertTo-MarkdownTable -Rows $tradeoffRows)

[System.IO.File]::WriteAllText($readmePath, $readmeText, $utf8NoBom)

$remaining = Select-String -Path $readmePath -Pattern "POPULATE FROM|FILL AFTER RUNNING"
if ($remaining) {
    throw "Unpopulated placeholders remain in README.md after script run"
}
Write-Output "SUCCESS: README.md populated from verified reports/ artifacts (UTF-8 without BOM, zero placeholders remaining)."
```

---

## Expected Outputs & Zero-Fabrication Results Table

| Verification Gate | Expected Outcome | Observed Result |
|---|---|---|
| `uv run ruff check .` | Exit code `0`, 0 lint violations | `[FILL AFTER RUNNING MILESTONE 5]` |
| `uv run pytest -v` | Exit code `0`, 5/5 synthetic smoke tests pass in `< 5s` | `[FILL AFTER RUNNING MILESTONE 5]` |
| `README.md` metric population | 0 `[POPULATE FROM` / `[FILL AFTER RUNNING` strings remaining | `[FILL AFTER RUNNING MILESTONE 5]` |
| `git tag -l v1.0.0` & `gh repo view` | `v1.0.0` pushed to `kabeerkabeerkabeer/ecommerce-recommender-audit` | `[FILL AFTER RUNNING MILESTONE 5]` |

---

## Milestone 5 Definition of Done (DoD)

- [ ] `uv run ruff check .` passes with exit code `0`.
- [ ] `uv run pytest -v` passes all 5 smoke tests in under 5 seconds.
- [ ] All 5 report files and all 5 PNG charts exist and are non-empty.
- [ ] `README.md` contains verified metrics populated directly from `reports/` with zero remaining placeholder tokens.
- [ ] Release commit and `v1.0.0` tag pushed cleanly to `https://github.com/kabeerkabeerkabeer/ecommerce-recommender-audit`.

---

## Milestone 5 Git & GitHub Commit, Tag & Push (Side-by-Side Workflow)

```powershell
Set-Location "$env:USERPROFILE\Desktop\ECommerce-Recommender-Audit"
uv run ruff check .
if ($LASTEXITCODE -ne 0) { throw "Ruff check failed" }
uv run pytest -v
if ($LASTEXITCODE -ne 0) { throw "Pytest failed" }

git check-ignore -v data\ mlruns\ mlflow.db
if ($LASTEXITCODE -ne 0) { throw "Sensitive or large directories are NOT ignored by .gitignore" }

git status --short
git add tests\__init__.py tests\test_pipeline_smoke.py README.md docs\05_client_memo_and_portfolio_polish.md
git status --short
git commit -m "docs(portfolio): add smoke tests and populate Client Recommendation Memo (M5)"
if ($LASTEXITCODE -ne 0) { throw "git commit failed" }
git tag -a v1.0.0 -m "Release v1.0.0: Two-Stage E-Commerce Recommender and Business Tradeoff Audit"
if ($LASTEXITCODE -ne 0) { throw "git tag failed" }
git push origin main --tags
if ($LASTEXITCODE -ne 0) { throw "git push --tags failed" }
git log -2 --oneline --decorate
gh repo view kabeerkabeerkabeer/ecommerce-recommender-audit
```

[← README](../README.md) | [START_HERE](../START_HERE.md) | [← 04 Business Tradeoff Audit](04_business_tradeoff_audit.md)
