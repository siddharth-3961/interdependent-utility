"""Static network model of interdependent altruism: u = d + W u."""

from __future__ import annotations

import networkx as nx
import numpy as np


def normalize_care_matrix(
    adjacency: np.ndarray, alpha: float | np.ndarray
) -> np.ndarray:
    """Scale each non-isolated row of `adjacency` so its row sum equals `alpha`.

    Guarantees spectral radius rho(W) < 1 whenever 0 <= alpha < 1.
    """
    A = np.asarray(adjacency, dtype=float).copy()
    np.fill_diagonal(A, 0.0)
    alpha_arr = np.broadcast_to(np.asarray(alpha, dtype=float), (A.shape[0],))
    if np.any((alpha_arr < 0.0) | (alpha_arr >= 1.0)):
        raise ValueError("Care budget alpha must satisfy 0 <= alpha < 1.")

    row_sums = A.sum(axis=1)
    W = np.zeros_like(A)
    active = row_sums > 0
    W[active] = (A[active] / row_sums[active, None]) * alpha_arr[active, None]
    return W


def build_layered_society(
    n_households: int = 40,
    household_size: int = 4,
    n_communities: int = 4,
    alpha: float = 0.65,
    layer_shares: tuple[float, float, float] = (0.55, 0.30, 0.15),
    friends_per_person: int = 4,
    community_ties_per_person: int = 6,
    seed: int | None = None,
) -> tuple[np.ndarray, nx.Graph, dict[str, np.ndarray]]:
    """Generate a synthetic society with concentric care layers:
    (1) household/family, (2) close friends, (3) wider community.

    Each person splits their total care budget `alpha` across the three layers
    according to `layer_shares`. Returns (W, graph, metadata).
    """
    rng = np.random.default_rng(seed)
    n = n_households * household_size
    households = np.repeat(np.arange(n_households), household_size)
    communities = households % n_communities

    # Separate raw adjacency matrices per layer
    A_fam = np.zeros((n, n), dtype=float)
    A_frd = np.zeros((n, n), dtype=float)
    A_com = np.zeros((n, n), dtype=float)

    # Layer 1: family cliques (everyone in the same household cares about each other)
    for h in range(n_households):
        members = np.flatnonzero(households == h)
        for i in members:
            for j in members:
                if i != j:
                    A_fam[i, j] = 1.0

    # Layer 2: close friends (mostly within the same community, some cross-community)
    for i in range(n):
        same_comm = np.flatnonzero((communities == communities[i]) & (households != households[i]))
        other_comm = np.flatnonzero(communities != communities[i])
        n_local = max(1, int(round(friends_per_person * 0.75)))
        n_bridge = max(0, friends_per_person - n_local)

        chosen = list(rng.choice(same_comm, size=min(n_local, len(same_comm)), replace=False))
        if n_bridge > 0 and len(other_comm) > 0:
            chosen.extend(rng.choice(other_comm, size=min(n_bridge, len(other_comm)), replace=False))
        for j in chosen:
            A_frd[i, j] = 1.0
            A_frd[j, i] = 1.0  # friendships are mutual in the baseline

    # Layer 3: wider community acquaintances (directed/asymmetric)
    for i in range(n):
        pool = np.flatnonzero((households != households[i]) & (A_frd[i] == 0))
        chosen = rng.choice(pool, size=min(community_ties_per_person, len(pool)), replace=False)
        A_com[i, chosen] = 1.0

    # Combine layers according to each layer's share of the care budget
    shares = np.asarray(layer_shares, dtype=float)
    shares = shares / shares.sum()
    W = (
        normalize_care_matrix(A_fam, alpha * shares[0])
        + normalize_care_matrix(A_frd, alpha * shares[1])
        + normalize_care_matrix(A_com, alpha * shares[2])
    )

    G_nx = nx.from_numpy_array(W, create_using=nx.DiGraph)
    meta = {"households": households, "communities": communities}
    return W, G_nx, meta


class UtilityNetwork:
    """Linear interdependent utility system u = (I - W)^{-1} d = G d."""

    def __init__(self, W: np.ndarray) -> None:
        self.W = np.asarray(W, dtype=float).copy()
        np.fill_diagonal(self.W, 0.0)
        self.n = self.W.shape[0]
        self._G: np.ndarray | None = None

    @property
    def G(self) -> np.ndarray:
        if self._G is None:
            self._G = np.linalg.inv(np.eye(self.n) - self.W)
        return self._G

    def solve(self, d: np.ndarray) -> np.ndarray:
        """Exact overall utility u solving (I - W) u = d."""
        return np.linalg.solve(np.eye(self.n) - self.W, np.asarray(d, dtype=float))

    def effective_care(self) -> np.ndarray:
        """Effective care weights r_ij = G_ij / G_ii (network Hamilton's rule)."""
        return self.G / np.diag(self.G)[:, None]

    def social_multipliers(self) -> np.ndarray:
        """Katz-Bonacich social multiplier m_j = sum_i G_ij for each person j."""
        return self.G.sum(axis=0)

    def hop_contributions(self, d: np.ndarray, max_hops: int = 8) -> np.ndarray:
        """Return array of shape (max_hops + 1, n) where row k is W^k d.

        Shows how a direct shock d propagates step-by-step through the network.
        """
        term = np.asarray(d, dtype=float).copy()
        hops = [term.copy()]
        for _ in range(max_hops):
            term = self.W @ term
            hops.append(term.copy())
        return np.vstack(hops)