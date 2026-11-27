# Methodology, Proxy Disclosures & Production Validation

## 1. Price & Gross Margin Proxy Disclosure

The public RetailRocket dataset anonymizes item attributes outside `categoryid` and `available`, and does not publish wholesale cost of goods sold (COGS) or true gross margin rates.

- **`price_proxy`:** RetailRocket encodes relative item prices under `property == '790'` with an `'n'` prefix (e.g., `n15360.000`). In `src/data/prepare.py`, we extract the latest finite positive value per item via DuckDB `arg_max(value, timestamp)`, impute missing items hierarchically (`categoryid` median → `root_categoryid` median → global median), and clamp strictly above `0.01` (`float32`).
- **`margin_rate` (Explicit Scenario Assumption):** Items are partitioned into `price_tier` quartiles (`budget`, `mid`, `premium`, `luxury`) with deterministic tier base margins (`0.20`, `0.27`, `0.34`, `0.40`) plus a small deterministic `root_categoryid` adjustment (`±0.02`), clipped to `[0.18, 0.42]`. Expected unit margin is `expected_unit_margin = price_proxy * margin_rate`.
- **Production Swap:** All commercial tradeoff code (`src/audit/tradeoff_audit.py`) treats `expected_unit_margin` as an input column; deploying against live commerce data requires only replacing this proxy table with ERP unit gross margin.

## 2. Active-Catalog Head vs. Tail Definition (Audit 1)

In RetailRocket, `49.7%` of full-catalog SKUs (`231,807 / 466,868`) record zero behavioral events. Defining the "Top 20% Head" over the full catalog sets the head cutoff at `~93,374` items, which swallows virtually every active candidate and collapses tail share to `0.000` across all models.

To preserve diagnostic signal:
- **`gini_at_10` and `catalog_coverage_at_10`** are computed across the **full catalog** (`466,868` SKUs) so total catalog reach is never overstated.
- **`tail_item_share_at_10`** defines Head (Top 20%) vs. Tail (Bottom 80%) over the **active candidate catalog** (`item_train_views > 0`), cleanly separating pure popularity carousels (`0.00%` active-tail exposure) from collaborative and LTR rankers.

## 3. Scale-Normalized Multi-Objective Reranking (Audit 3)

Calibrated click probabilities on sparse e-commerce candidate pools sit near `p_click_proxy ~ 8e-4`, whereas min-max normalized expected margin spans `[0, 1]`—three orders of magnitude larger. Naively blending `alpha * p_click_proxy + (1 - alpha) * norm(EV)` causes the margin term to dominate for all `alpha <= 0.8`.

To trace an interpretable, smooth Pareto frontier, `compute_alpha_rerank_scores` unit-normalizes **both** objectives per visitor (with explicit `range > 1e-12` zero-range guards):

$$\text{score}_u(i;\,\alpha) = \alpha \cdot \text{norm}_u\!\left(p_{\text{click}}(u,i)\right) + (1 - \alpha) \cdot \text{norm}_u\!\left(p_{\text{click}}(u,i) \cdot \text{expected\_unit\_margin}(i)\right)$$

Sweeping $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0\}$ exposes a concave operating knee around $\alpha \in [0.5, 0.8]$ where expected gross margin lifts substantially with minimal CTR proxy degradation.

## 4. Online Validation & Rollout Plan

1. **ERP Margin Integration:** Replace proxy `margin_rate` with live SKU-level contribution margin (net of expected return rates and fulfillment cost).
2. **Shadow Logging:** Run Stage 1 + Stage 2 in shadow mode alongside production carousels for 7 days to verify real-time feature parity and p95 latency budgets (`< 15 ms` end-to-end).
3. **Stratified 14-Day A/B Experiment:** Randomize by `visitorid`, pre-stratified on `is_cold_start_user` (`<=1` vs. `>=2` historical events), with primary guardrails:
   - *Engagement:* CTR, Add-to-Cart rate, conversion rate
   - *Commercial:* Gross margin per session, Revenue per 1,000 impressions
   - *Ecosystem Health:* Recommendation Gini@10, active-catalog coverage, out-of-stock impression rate (`available == 0` strictly `0%`).
