"""Dynamic multi-agent society built on the interdependent altruism network."""

from __future__ import annotations

import numpy as np

from .network import UtilityNetwork


class Society:
    """Mini-society where care weights W evolve through costly helping and reciprocity."""

    def __init__(
        self,
        W_init: np.ndarray,
        alpha: float = 0.65,
        benefit: float = 5.0,
        cost: float = 1.0,
        reciprocity: float = 0.04,
        decay: float = 0.01,
        interactions_per_step: int = 60,
        recursive: bool = True,
        incentive: float = 0.0,
        crowding_out: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.W = np.asarray(W_init, dtype=float).copy()
        np.fill_diagonal(self.W, 0.0)
        self.n = self.W.shape[0]
        self.alpha = alpha
        self.benefit = benefit
        self.cost = cost
        self.reciprocity = reciprocity
        self.decay = decay
        self.interactions_per_step = interactions_per_step
        self.recursive = recursive
        self.incentive = incentive
        self.crowding_out = crowding_out
        self.rng = np.random.default_rng(seed)
        self._enforce_care_budget()

    def _enforce_care_budget(self) -> None:
        np.fill_diagonal(self.W, 0.0)
        row_sums = self.W.sum(axis=1)
        over = row_sums > self.alpha
        if np.any(over):
            self.W[over] *= self.alpha / row_sums[over, None]

    def step(self) -> float:
        """Advance one tick and return the cooperation rate for this step."""
        net = UtilityNetwork(self.W)
        R = net.effective_care() if self.recursive else self.W

        helpers = self.rng.integers(0, self.n, size=self.interactions_per_step)
        recipients = self.rng.integers(0, self.n - 1, size=self.interactions_per_step)
        recipients += (recipients >= helpers)

        will_help = (R[helpers, recipients] * self.benefit + self.incentive) > self.cost
        eff_reciprocity = self.reciprocity * float(np.exp(-self.crowding_out * self.incentive))
        for i, j in zip(helpers[will_help], recipients[will_help]):
            self.W[j, i] += eff_reciprocity

        self.W *= 1.0 - self.decay
        self._enforce_care_budget()
        return float(will_help.mean())

    def run(self, steps: int) -> np.ndarray:
        """Run for `steps` ticks and return the cooperation-rate time series."""
        return np.array([self.step() for _ in range(steps)], dtype=float)