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
