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
