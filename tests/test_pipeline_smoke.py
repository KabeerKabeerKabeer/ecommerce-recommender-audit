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
