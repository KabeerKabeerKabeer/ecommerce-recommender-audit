"""Stage 2 LightGBM LambdaRank training, calibration, evaluation, and MLflow logging."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path

import lightgbm as lgb
import matplotlib
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.linear_model import LogisticRegression

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from src.recommender import LABEL_GAIN  # noqa: E402
from src.recommender.candidates import Stage1Retriever  # noqa: E402
from src.recommender.features import build_feature_matrix  # noqa: E402
from src.recommender.split import load_and_split_events, sample_query_visitors  # noqa: E402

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


def benchmark_scoring_latency(
    ranker: lgb.LGBMRanker,
    x_test: pd.DataFrame,
    candidates_per_query: int = 60,
    n_queries: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Measure per-request Stage 2 CPU scoring latency (ms) over candidate pools."""
    if len(x_test) == 0:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "mean_ms": 0.0}

    booster = ranker.booster_
    arr = x_test.to_numpy(dtype=np.float32, copy=False)
    n_rows = len(arr)
    pool_size = min(candidates_per_query, n_rows)
    rng = np.random.default_rng(seed)

    # Warm up thread pool / cache before timing
    for _ in range(10):
        booster.predict(arr[:pool_size])

    latencies_ms: list[float] = []
    max_start = max(1, n_rows - pool_size + 1)
    starts = rng.integers(0, max_start, size=n_queries)
    for start in starts:
        batch = arr[int(start) : int(start) + pool_size]
        t0 = time.perf_counter()
        booster.predict(batch)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "candidates_per_query": float(pool_size),
        "n_queries": float(n_queries),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "mean_ms": round(float(np.mean(lat_arr)), 4),
    }


def export_feature_importance(
    ranker: lgb.LGBMRanker,
    feature_cols: list[str],
    out_path: Path,
    top_n: int = 15,
) -> list[dict[str, object]]:
    """Save horizontal bar chart of gain-based feature importance and return top items."""
    gains = ranker.booster_.feature_importance(importance_type="gain").astype(
        np.float64
    )
    total_gain = float(gains.sum())
    shares = gains / total_gain if total_gain > 0.0 else np.zeros_like(gains)

    imp_df = (
        pd.DataFrame(
            {
                "feature": feature_cols,
                "gain": gains,
                "gain_share": shares,
            }
        )
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )

    plot_df = imp_df.head(top_n).iloc[::-1]
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(10.5, 6.0))
    bars = ax.barh(
        plot_df["feature"],
        plot_df["gain_share"] * 100.0,
        color="#2b5c8f",
        edgecolor="#1d3557",
        linewidth=0.7,
    )
    max_pct = float((plot_df["gain_share"] * 100.0).max()) if len(plot_df) else 1.0
    ax.set_xlim(0.0, max(max_pct * 1.18, 5.0))
    ax.set_xlabel("Share of Total Split Gain (%)", fontsize=10.5)
    ax.set_title(
        "Stage 2 LGBMRanker Feature Importance (Top 15 by Split Gain)",
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    for bar, pct in zip(bars, plot_df["gain_share"] * 100.0, strict=True):
        ax.text(
            bar.get_width() + max_pct * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct:.1f}%",
            va="center",
            ha="left",
            fontsize=9.0,
            fontweight="bold",
            color="#1f2933",
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return [
        {
            "feature": str(row["feature"]),
            "gain_share": round(float(row["gain_share"]), 6),
        }
        for _, row in imp_df.head(10).iterrows()
    ]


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
    cold_df = test_df[test_df["is_cold_start_user"] == 1]
    ret_df = test_df[test_df["is_cold_start_user"] == 0]
    segment_by_model: dict[str, dict[str, dict[str, float]]] = {}

    for model_name, col in (
        ("popularity_baseline", "pop_score"),
        ("covisitation_only", "covis_score"),
        ("svd_bm25_only", "svd_score"),
        ("lgbm_lambdarank", "lgbm_score"),
    ):
        res = evaluate_ranking_metrics(test_df, splits.test_target, col)
        stage2_rows.append({"model": model_name, **res})
        segment_by_model[model_name] = {
            "cold_start": evaluate_ranking_metrics(cold_df, splits.test_target, col),
            "returning": evaluate_ranking_metrics(ret_df, splits.test_target, col),
        }

    by_segment = segment_by_model["lgbm_lambdarank"]
    scoring_latency = benchmark_scoring_latency(
        ranker, x_test, candidates_per_query=max_candidates, n_queries=500, seed=seed
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    model_txt_path = models_dir / "lgbm_lambdarank.txt"
    ranker.booster_.save_model(str(model_txt_path))

    preds_path = processed_dir / "test_predictions.parquet"
    save_test_predictions_parquet(test_df, preds_path)

    reports_dir.mkdir(parents=True, exist_ok=True)
    feat_imp_png = reports_dir / "figures" / "feature_importance.png"
    top_features = export_feature_importance(ranker, feature_cols, feat_imp_png)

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
        "scoring_latency_ms": scoring_latency,
        "feature_importance_top10": top_features,
    }

    metrics_path = reports_dir / "recommender_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    x_sample = x_test.head(5)
    signature = infer_signature(x_sample, ranker.booster_.predict(x_sample))

    # Log all 4 benchmark models as separate MLflow runs for side-by-side comparison
    for row in stage2_rows:
        model_name = str(row["model"])
        seg_m = segment_by_model[model_name]
        is_lgbm = model_name == "lgbm_lambdarank"
        with mlflow.start_run(run_name=model_name):
            mlflow.log_params(
                {
                    "model_family": model_name,
                    "max_train_queries": max_train_queries,
                    "max_val_queries": max_val_queries,
                    "max_test_queries": max_test_queries,
                    "max_candidates": max_candidates,
                    "n_threads": n_threads,
                    "seed": seed,
                }
            )
            run_metrics: dict[str, float] = {
                "ndcg_at_5": float(row["ndcg_at_5"]),
                "ndcg_at_10": float(row["ndcg_at_10"]),
                "recall_at_10": float(row["recall_at_10"]),
                "mrr_at_10": float(row["mrr_at_10"]),
                "cold_start_ndcg_at_10": float(seg_m["cold_start"]["ndcg_at_10"]),
                "returning_ndcg_at_10": float(seg_m["returning"]["ndcg_at_10"]),
            }
            if is_lgbm:
                run_metrics.update(
                    {
                        "peak_rss_mb": peak_rss_mb,
                        "latency_p50_ms": float(scoring_latency["p50_ms"]),
                        "latency_p95_ms": float(scoring_latency["p95_ms"]),
                        **stage1_recall,
                    }
                )
            mlflow.log_metrics(run_metrics)
            if is_lgbm:
                mlflow.log_artifact(str(metrics_path))
                mlflow.log_artifact(str(feat_imp_png))
                mlflow.lightgbm.log_model(
                    lgb_model=ranker.booster_,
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
