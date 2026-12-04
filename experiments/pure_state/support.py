"""Support directions for the pure-state prompt and candidate stages."""
import os

import numpy as np


def pure_support_enabled():
    return os.environ.get("METAPROMPT_SUPPORT") == "pure"


def support_masks(sampled, stage):
    """Keep the original RNG draws so scoring and query masks stay paired."""
    if not pure_support_enabled():
        return sampled
    states = {"prompt": (0, 1, 2), "candidate": (1, 2)}[stage]
    template = sampled[0]
    if isinstance(template, np.ndarray):
        return [np.full_like(template, state) for state in states]
    return [template.new_full(template.shape, state) for state in states]


def candidate_weights(delta):
    """Score two candidate directions on the three original query conditions."""
    delta = np.asarray(delta, dtype=float)
    if delta.shape != (2, 3) or not np.isfinite(delta).all():
        raise ValueError("Expected two directions and three finite query losses per direction")
    simplex = np.array([(i / 20, (20 - i) / 20) for i in range(2, 19)])
    predicted = simplex @ (delta / max(np.abs(delta).max(), 1e-8))
    cost = predicted.mean(axis=1) + np.maximum(predicted.max(axis=1), 0)
    cost += 0.05 * ((simplex - 0.5) ** 2).sum(axis=1)
    return simplex[cost.argmin()].copy()
