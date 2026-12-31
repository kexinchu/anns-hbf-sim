"""Frozen SPANN prefix policy for sorted 64-head GPU routes. NumPy only."""
import json
from pathlib import Path

import numpy as np

FROZEN = Path(__file__).resolve().parents[1] / "results/prefix-001/raw/frozen.json"


class Policy:
    """Precompute fixed feature terms once. No truth, query archive or evaluation IDs."""

    def __init__(self, counts, offsets):
        self.pages = np.diff(np.asarray(offsets, dtype="i8"))
        self.nonempty = np.asarray(counts) > 0
        assert np.array_equal(self.pages > 0, self.nonempty)
        fit = json.loads(FROZEN.read_text())["64"]
        self.price = next(s["value"] for s in fit["settings"]
                          if s["policy"] == "price" and s["target"] == .953)
        model = fit["model"]
        weights = np.asarray(model["weights"])
        w = weights[1:] / model["scale"]
        bias = weights[0] - np.dot(model["center"], w)
        rank = np.arange(1, 65)
        log_rank = np.log(rank)
        self.bias = bias + w[0] * log_rank + w[1] * log_rank**2 + w[2] * rank
        self.log_pages = np.log1p(self.pages)
        self.size_weight = w[3] + w[15] * log_rank
        self.score_weight = w[4] + w[5]
        self.gap_weight = w[6] + w[16] * log_rank
        self.nearest_weight = w[7] - w[5] - w[10] + w[12] * log_rank
        self.eighth_weight = w[8] + w[10] - w[11] + w[13] * log_rank
        self.middle_weight = w[9] + w[11] + w[14] * log_rank
        self.ordinal = rank[None, :]

    def __call__(self, rank, scores):
        if rank.shape != scores.shape or scores.ndim != 2 or scores.shape[1] != 64:
            raise ValueError("Expected [batch,64] head IDs and squared L2 distances")
        cap = scores[:, :1] * 1.8
        valid = ((scores <= cap) | (cap <= .1)) & self.nonempty[rank]
        d = np.asarray(scores, dtype="f8")
        closest = d[:, :1]
        relative = (d - closest) / np.maximum(d, 1e-5)
        log_gain = (self.bias + self.size_weight * self.log_pages[rank]
                    + self.score_weight * d + self.gap_weight * relative
                    + self.nearest_weight * closest + self.eighth_weight * d[:, 7:8]
                    + self.middle_weight * d[:, 31:32])
        utility = np.where(valid, np.exp(log_gain) - self.price * self.pages[rank], 0.)
        cumulative = np.cumsum(utility, axis=1)
        depth = np.argmax(cumulative, axis=1) + 1
        depth[cumulative.max(1) <= 0] = 0
        return valid & (self.ordinal <= depth[:, None])
