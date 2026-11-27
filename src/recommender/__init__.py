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
