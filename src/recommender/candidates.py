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
