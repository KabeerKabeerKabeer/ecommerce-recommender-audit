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
