"""Generate all visualisations for the interdependent altruism model."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from model import (
    UtilityNetwork,
    Society,
    build_layered_society,
    normalize_care_matrix,
)

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)


def _spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation without needing scipy."""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def experiment_1_shock_ripple() -> None:
    """Visualise how a -1 shock ripples through a society:
    isolated person vs. 'quiet partner' whose only tie is a well-connected spouse.
    """
    # Build a small 28-person community + 2 special nodes (28=isolated, 29=quiet partner)
    W_base, _, _ = build_layered_society(
        n_households=7, household_size=4, n_communities=2, alpha=0.65,
        friends_per_person=3, community_ties_per_person=2, seed=4,
    )
    n = W_base.shape[0] + 2
    W = np.zeros((n, n))
    W[:28, :28] = W_base

    isolated = 28
    quiet_partner = 29
    # Pick the most cared-about person in the base society as the well-connected spouse
    spouse = int(np.argmax(W_base.sum(axis=0)))

    # Quiet partner cares only about spouse (0.65); spouse splits care with partner
    W[quiet_partner, spouse] = 0.65
    W[spouse, :] *= 0.55
    W[spouse, quiet_partner] = 0.45 * 0.65  # keeps spouse's total row sum <= 0.65

    net = UtilityNetwork(W)
    d_iso = np.zeros(n); d_iso[isolated] = -1.0
    d_par = np.zeros(n); d_par[quiet_partner] = -1.0

    u_iso = np.abs(net.solve(d_iso))
    u_par = np.abs(net.solve(d_par))
    hops_par = np.abs(net.hop_contributions(d_par, max_hops=7)).sum(axis=1)

    # Fixed layout for both network panels
    G_undir = nx.from_numpy_array(W + W.T)
    pos = nx.spring_layout(G_undir, seed=12, k=0.45)
    pos[isolated] = np.array([-1.15, 0.85])  # place isolated node cleanly in corner

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.6),
        gridspec_kw={"width_ratios": [1.1, 1.1, 0.9]},
        layout="constrained",
    )
    cmap = plt.cm.YlOrRd

    for ax, u_vals, target, title in [
        (axes[0], u_iso, isolated, f"Shock to Isolated Person\nTotal Social Loss = {u_iso.sum():.2f}"),
        (axes[1], u_par, quiet_partner, f"Shock to Quiet Partner (1 tie)\nTotal Social Loss = {u_par.sum():.2f}"),
    ]:
        nx.draw_networkx_edges(G_undir, pos, ax=ax, alpha=0.18, width=0.8, edge_color="#555555")
        nodes = nx.draw_networkx_nodes(
            G_undir, pos, ax=ax,
            node_color=u_vals, cmap=cmap, vmin=0.0, vmax=1.0,
            node_size=90 + 320 * u_vals, edgecolors="#222222", linewidths=0.7,
        )
        # Highlight shocked node
        ax.scatter(*pos[target], s=420, facecolors="none", edgecolors="#1f77b4", linewidths=2.2, zorder=5)
        ax.annotate("Shocked\n(d = -1)", xy=pos[target], xytext=(8, 8),
                    textcoords="offset points", fontsize=8, fontweight="bold", color="#1f77b4")
        if target == quiet_partner:
            ax.annotate("Spouse", xy=pos[spouse], xytext=(6, -12),
                        textcoords="offset points", fontsize=8, fontweight="bold", color="#8b0000")
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    cbar = fig.colorbar(nodes, ax=axes[:2], fraction=0.025, pad=0.02)
    cbar.set_label(r"Experienced utility loss $|u_i|$", fontsize=9)

    # Panel 3: Hop-by-hop cascade (d, Wd, W^2 d, ...)
    k = np.arange(len(hops_par))
    axes[2].bar(k, hops_par, color="#d95f02", alpha=0.85, edgecolor="#222222", linewidth=0.6)
    axes[2].set_title("Ripple by Substitution Step ($W^k d$)\n(Quiet Partner Shock)", fontsize=10)
    axes[2].set_xlabel("Hop distance $k$ (0 = self, 1 = spouse, 2 = friends...)")
    axes[2].set_ylabel("Aggregate loss added at step $k$")
    axes[2].set_xticks(k)
    axes[2].grid(axis="y", alpha=0.25)

    fig.savefig(OUT_DIR / "01_shock_ripple.png", dpi=170)
    plt.close(fig)


def experiment_2_layered_robustness() -> None:
    """Test the calibration conjecture: how robust are social multipliers to
    individual weight noise vs. changing the macro care budget alpha?
    """
    W_layer, _, _ = build_layered_society(n_households=50, household_size=4, n_communities=4, alpha=0.65, seed=0)
    W_ba = normalize_care_matrix(nx.to_numpy_array(nx.barabasi_albert_graph(200, 4, seed=0)), alpha=0.65)

    rng = np.random.default_rng(7)
    sigmas = np.linspace(0.0, 1.2, 10)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Panel A: Rank stability of social multipliers under multiplicative tie-weight noise
    for label, W0, color in [
        ("Layered society (family/friends/community)", W_layer, "#1b9e77"),
        ("Hub-heavy network (Barabasi-Albert)", W_ba, "#7570b3"),
    ]:
        m_true = UtilityNetwork(W0).social_multipliers()
        corrs = []
        for s in sigmas:
            trials = []
            for _ in range(15):
                noise = rng.lognormal(0.0, s, size=W0.shape)
                W_noisy = normalize_care_matrix(W0 * noise, alpha=0.65)
                m_noisy = UtilityNetwork(W_noisy).social_multipliers()
                trials.append(_spearman_corr(m_true, m_noisy))
            corrs.append(np.mean(trials))
        axes[0].plot(sigmas, corrs, marker="o", linewidth=2, color=color, label=label)

    axes[0].set_title("Robustness of Multiplier Rankings to Edge-Weight Noise")
    axes[0].set_xlabel("Log-normal noise $\\sigma$ on individual weights (keeping macro $\\alpha$ fixed)")
    axes[0].set_ylabel("Spearman rank correlation with true $m$")
    axes[0].set_ylim(0.3, 1.02)
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    # Panel B: Effect of the macro care budget alpha on multiplier distribution
    for a, color in [(0.30, "#66c2a5"), (0.60, "#fc8d62"), (0.82, "#e78ac3")]:
        W_a = normalize_care_matrix(W_layer, alpha=a)
        m_a = UtilityNetwork(W_a).social_multipliers()
        axes[1].hist(m_a, bins=25, alpha=0.6, density=True, color=color,
                     label=f"$\\alpha = {a:.2f}$ (mean={m_a.mean():.2f}, max={m_a.max():.2f})")

    axes[1].set_title("Sensitivity to Macro Care Budget $\\alpha$ (Same Layered Society)")
    axes[1].set_xlabel("Social multiplier $m_j$")
    axes[1].set_ylabel("Density")
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "02_layered_robustness.png", dpi=170)
    plt.close(fig)


def experiment_3_qaly_vs_network_policy() -> None:
    """Compare QALY targeting (d_j) vs. network-aware targeting (m_j * d_j)
    and trace the efficiency-equity frontier.
    """
    rng = np.random.default_rng(21)
    W, _, _ = build_layered_society(n_households=50, household_size=4, n_communities=4, alpha=0.65, seed=3)
    # Add 20 socially isolated or semi-isolated individuals to make the fairness trade-off visible
    n_base = W.shape[0]
    n = n_base + 20
    W_full = np.zeros((n, n))
    W_full[:n_base, :n_base] = W
    # Half of the extra 20 have 1 weak tie; half are completely isolated
    for idx in range(n_base, n_base + 10):
        partner = int(rng.integers(0, n_base))
        W_full[idx, partner] = 0.25
        W_full[partner, idx] = 0.05
    W_full = normalize_care_matrix(W_full, alpha=np.where(W_full.sum(axis=1) > 0, 0.65, 0.0))

    m = UtilityNetwork(W_full).social_multipliers()
    d = rng.lognormal(mean=0.0, sigma=0.45, size=n)  # direct QALY gain per person
    budget_k = int(0.25 * n)  # planner can fund 25% of the population

    top_qaly = set(np.argsort(d)[-budget_k:])
    top_net = set(np.argsort(m * d)[-budget_k:])

    both = np.array([i in (top_qaly & top_net) for i in range(n)])
    qaly_only = np.array([i in (top_qaly - top_net) for i in range(n)])
    net_only = np.array([i in (top_net - top_qaly) for i in range(n)])
    neither = ~(both | qaly_only | net_only)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: Who gets funded under QALY vs. Network Welfare
    axes[0].scatter(d[neither], m[neither], c="#cccccc", s=26, alpha=0.7, label="Not funded")
    axes[0].scatter(d[both], m[both], c="#2ca02c", s=42, edgecolor="#111111", linewidth=0.5, label="Funded by both")
    axes[0].scatter(d[qaly_only], m[qaly_only], c="#1f77b4", s=50, marker="s", edgecolor="#111111", linewidth=0.5, label="QALY only (isolated high need)")
    axes[0].scatter(d[net_only], m[net_only], c="#d62728", s=55, marker="^", edgecolor="#111111", linewidth=0.5, label="Network only (high spillovers)")

    axes[0].set_title("Who Gets Funded? (Top 25% Budget Allocation)")
    axes[0].set_xlabel("Direct utility / QALY gain $d_j$")
    axes[0].set_ylabel("Social multiplier $m_j$")
    axes[0].legend(fontsize=8, loc="upper right")
    axes[0].grid(alpha=0.25)

    # Panel B: Efficiency-Equity frontier as planner blends m_eff(lam) = 1 + lam * (m - 1)
    lambdas = np.linspace(0.0, 1.0, 21)
    isolated_quartile = m <= np.quantile(m, 0.25)
    total_exp_welfare = []
    isolated_share = []
    for lam in lambdas:
        score = (1.0 + lam * (m - 1.0)) * d
        chosen = np.argsort(score)[-budget_k:]
        total_exp_welfare.append(float((m[chosen] * d[chosen]).sum()))
        isolated_share.append(float(isolated_quartile[chosen].mean() * 100.0))

    sc = axes[1].scatter(isolated_share, total_exp_welfare, c=lambdas, cmap="viridis", s=55, zorder=3)
    axes[1].plot(isolated_share, total_exp_welfare, color="#555555", alpha=0.5, zorder=2)
    axes[1].annotate("Pure QALY\n($\\lambda=0$)", xy=(isolated_share[0], total_exp_welfare[0]),
                     xytext=(-48, -26), textcoords="offset points", fontsize=8,
                     arrowprops=dict(arrowstyle="->", lw=0.8))
    axes[1].annotate("Pure Network\n($\\lambda=1$)", xy=(isolated_share[-1], total_exp_welfare[-1]),
                     xytext=(12, -18), textcoords="offset points", fontsize=8,
                     arrowprops=dict(arrowstyle="->", lw=0.8))
    cbar = fig.colorbar(sc, ax=axes[1])
    cbar.set_label("Network spillover weight $\\lambda$", fontsize=8.5)
    axes[1].set_title("Policy Trade-off: Spillover Welfare vs. Protecting the Isolated")
    axes[1].set_xlabel("% of funded slots going to least-connected quartile")
    axes[1].set_ylabel("Total experienced welfare $\\sum m_j d_j$")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_qaly_vs_network_policy.png", dpi=170)
    plt.close(fig)


def experiment_4_cooperation_phase_diagram() -> None:
    """2D phase diagram of emergent cooperation over (care budget alpha, b/c ratio)
    for myopic vs. recursive care, highlighting the 'Altruism Surplus Zone'.
    """
    alphas = np.linspace(0.25, 0.80, 9)
    bc_ratios = np.linspace(2.0, 9.0, 9)
    n, steps, n_seeds = 24, 30, 3

    myopic_grid = np.zeros((len(alphas), len(bc_ratios)))
    recursive_grid = np.zeros((len(alphas), len(bc_ratios)))

    for i, a in enumerate(alphas):
        for j, bc in enumerate(bc_ratios):
            m_vals, r_vals = [], []
            for s in range(n_seeds):
                A = nx.to_numpy_array(nx.watts_strogatz_graph(n, 4, 0.1, seed=s))
                W0 = normalize_care_matrix(A, alpha=a * 0.9)
                m_hist = Society(W0, alpha=a, benefit=bc, cost=1.0,
                                         interactions_per_step=40, recursive=False, seed=s).run(steps)
                r_hist = Society(W0, alpha=a, benefit=bc, cost=1.0,
                                         interactions_per_step=40, recursive=True, seed=s).run(steps)
                m_vals.append(m_hist[-10:].mean())
                r_vals.append(r_hist[-10:].mean())
            myopic_grid[i, j] = np.mean(m_vals)
            recursive_grid[i, j] = np.mean(r_vals)

    surplus = recursive_grid - myopic_grid

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2))
    extent = [bc_ratios[0], bc_ratios[-1], alphas[0], alphas[-1]]

    for ax, data, title, cmap, vmax in [
        (axes[0], myopic_grid, "Myopic Care ($u = d + Wd$)", "magma", 1.0),
        (axes[1], recursive_grid, "Recursive Care ($u = (I - W)^{-1}d$)", "magma", 1.0),
        (axes[2], surplus, "Recursion Surplus (Recursive - Myopic)", "viridis", max(0.3, float(surplus.max()))),
    ]:
        im = ax.imshow(data, origin="lower", aspect="auto", extent=extent, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Benefit-to-cost ratio ($b/c$)")
        ax.set_ylabel("Care budget ($\\alpha$)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Phase Diagram of Emergent Cooperation in the Dynamic Mini-Society", fontsize=11.5, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "04_cooperation_phase_diagram.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def experiment_5_polarization_and_spite() -> None:
    """Allow negative weights (spite) between two communities to show how
    in-group empathy amplifies out-group resentment and can flip multipliers negative.
    """
    n_a, n_b = 15, 15
    n = n_a + n_b
    figure = 0  # prominent member of Community A

    def build_polarized_W(alpha_b: float, spite: float) -> np.ndarray:
        W = np.zeros((n, n), dtype=float)
        # Community A (nodes 0..14): tight-knit, each member cares 0.10 about the figure
        # and splits 0.50 across the other members of A (total row sum = 0.60)
        for i in range(n_a):
            others_a = [j for j in range(n_a) if j != i]
            if i == figure:
                W[i, others_a] = 0.60 / len(others_a)
            else:
                W[i, figure] = 0.10
                rest = [j for j in others_a if j != figure]
                W[i, rest] = 0.50 / len(rest)

        # Community B (nodes 15..29): internal empathy alpha_b + negative weight (-spite) on figure
        for i in range(n_a, n):
            others_b = [j for j in range(n_a, n) if j != i]
            W[i, others_b] = alpha_b / len(others_b)
            W[i, figure] = -spite
        return W

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")

    # Panel A: Network snapshot at moderate spite (gamma = 0.10, tight-knit B with alpha_b = 0.70)
    W_snap = build_polarized_W(alpha_b=0.70, spite=0.10)
    d = np.zeros(n)
    d[figure] = 1.0
    u = UtilityNetwork(W_snap).solve(d)

    # Clean two-cluster circular layout
    pos = {}
    angles_a = np.linspace(0, 2 * np.pi, n_a, endpoint=False)
    angles_b = np.linspace(0, 2 * np.pi, n_b, endpoint=False)
    for idx, ang in enumerate(angles_a):
        pos[idx] = np.array([-1.35 + 0.75 * np.cos(ang), 0.75 * np.sin(ang)])
    pos[figure] = np.array([-0.45, 0.0])  # place public figure facing Community B
    for idx, ang in enumerate(angles_b):
        pos[n_a + idx] = np.array([1.35 + 0.75 * np.cos(ang), 0.75 * np.sin(ang)])

    G_pos = nx.from_numpy_array(np.clip(W_snap, 0, None))
    G_neg = nx.from_numpy_array(np.clip(-W_snap, 0, None))

    nx.draw_networkx_edges(G_pos, pos, ax=axes[0], alpha=0.12, width=0.7, edge_color="#444444")
    nx.draw_networkx_edges(G_neg, pos, ax=axes[0], alpha=0.22, width=0.9, style="dashed", edge_color="#b2182b")
    vmax = float(np.max(np.abs(u)))
    nodes = nx.draw_networkx_nodes(
        G_pos, pos, ax=axes[0],
        node_color=u, cmap="RdBu", vmin=-vmax, vmax=vmax,
        node_size=130 + 180 * np.abs(u), edgecolors="#222222", linewidths=0.7,
    )
    axes[0].scatter(*pos[figure], s=420, facecolors="none", edgecolors="#111111", linewidths=2.0, zorder=5)
    axes[0].text(-1.35, 1.02, "Community A\n(Supporters)", ha="center", fontsize=9, fontweight="bold", color="#2166ac")
    axes[0].text(1.35, 1.02, "Community B\n(Opponents)", ha="center", fontsize=9, fontweight="bold", color="#b2182b")
    axes[0].annotate("Public Figure\n(d = +1)", xy=pos[figure], xytext=(-32, -34),
                     textcoords="offset points", fontsize=8, fontweight="bold")
    axes[0].set_title(f"Utility Shift from +1 Gain to Figure\n(Net Social Welfare = {u.sum():+.2f})", fontsize=10)
    axes[0].axis("off")
    cbar = fig.colorbar(nodes, ax=axes[0], fraction=0.04, pad=0.02)
    cbar.set_label(r"Experienced utility change $u_i$", fontsize=8.5)

    # Panel B: Social multiplier vs. spite for loose vs. tight-knit Community B
    spites = np.linspace(0.0, 0.22, 23)
    for alpha_b, label, color in [
        (0.20, r"Loosely connected opponents ($\alpha_B = 0.20$)", "#fdae61"),
        (0.70, r"Tight-knit opponents ($\alpha_B = 0.70$)", "#b2182b"),
    ]:
        ms = [UtilityNetwork(build_polarized_W(alpha_b, g)).social_multipliers()[figure] for g in spites]
        axes[1].plot(spites, ms, marker="o", markersize=4, linewidth=2.2, color=color, label=label)

    axes[1].axhline(1.0, color="#666666", linestyle=":", linewidth=1.2, label="m = 1 (spillovers turn net-negative)")
    axes[1].axhline(0.0, color="#111111", linestyle="--", linewidth=1.2, label="m = 0 (helping hurts total welfare)")
    axes[1].set_title("In-Group Empathy Amplifies Out-Group Spite", fontsize=10.5)
    axes[1].set_xlabel(r"Individual spite weight $\gamma$ of each opponent toward figure")
    axes[1].set_ylabel(r"Public figure's social multiplier $m$")
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.savefig(OUT_DIR / "05_polarization_and_spite.png", dpi=170)
    plt.close(fig)

def experiment_6_voting_majority() -> None:
    """Test when a 70% majority votes to exploit a 30% minority, and how
    cross-group care and supermajority rules shift the boundary.
    """
    n_maj, n_min = 28, 12
    n = n_maj + n_min
    alpha_in = 0.45

    def yes_vote_share(mean_cross: float, harm: float, n_trials: int = 12) -> float:
        d = np.empty(n, dtype=float)
        d[:n_maj] = 1.0
        d[n_maj:] = -harm
        shares = []

        for t in range(n_trials):
            rng = np.random.default_rng(100 + t)
            W = np.zeros((n, n), dtype=float)

            # In-group care
            for i in range(n_maj):
                others = [j for j in range(n_maj) if j != i]
                W[i, others] = alpha_in / len(others)
            for i in range(n_maj, n):
                others = [j for j in range(n_maj, n) if j != i]
                W[i, others] = alpha_in / len(others)

            # Heterogeneous cross-group care (some people have stronger cross-group ties)
            c_maj = np.clip(rng.normal(mean_cross, 0.10, size=n_maj), -0.45, 0.45)
            c_min = np.clip(rng.normal(mean_cross, 0.10, size=n_min), -0.45, 0.45)
            for idx, i in enumerate(range(n_maj)):
                W[i, n_maj:] = c_maj[idx] / n_min
            for idx, i in enumerate(range(n_maj, n)):
                W[i, :n_maj] = c_min[idx] / n_maj

            u = UtilityNetwork(W).solve(d)
            shares.append(float((u > 0).mean()))
        return float(np.mean(shares))

    cross_vals = np.linspace(-0.15, 0.40, 15)
    harm_vals = np.linspace(1.0, 4.5, 15)
    grid = np.zeros((len(harm_vals), len(cross_vals)))

    for i, h in enumerate(harm_vals):
        for j, c in enumerate(cross_vals):
            grid[i, j] = yes_vote_share(float(c), float(h)) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")

    # Panel A: 2D phase diagram with 50% and 67% constitutional contours
    extent = [cross_vals[0], cross_vals[-1], harm_vals[0], harm_vals[-1]]
    im = axes[0].imshow(grid, origin="lower", aspect="auto", extent=extent,
                        cmap="RdYlBu_r", vmin=0.0, vmax=75.0)
    cs = axes[0].contour(cross_vals, harm_vals, grid, levels=[50.0, 66.7],
                         colors=["#111111", "#ffffff"], linewidths=2.0, linestyles=["-", "--"])
    axes[0].clabel(cs, fmt={50.0: "50% (Majority)", 66.7: "67% (Supermajority)"}, fontsize=8)
    axes[0].axvline(0.0, color="#333333", linestyle=":", linewidth=1.0, alpha=0.7)
    axes[0].set_title("Share Voting Yes on an Extractive Policy (+1 Maj, -h Min)", fontsize=10)
    axes[0].set_xlabel("Average cross-group weight (spite < 0 < empathy)")
    axes[0].set_ylabel("Harm to minority ($h$)")
    cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
    cbar.set_label("% voting Yes", fontsize=8.5)

    # Panel B: 1D slice at h = 2.5 showing the Supermajority Protection Zone
    slice_cross = np.linspace(-0.15, 0.40, 28)
    slice_yes = [yes_vote_share(float(c), harm=2.5, n_trials=20) * 100.0 for c in slice_cross]
    axes[1].plot(slice_cross, slice_yes, linewidth=2.4, color="#2b5c8f", label="Yes vote share (h = 2.5)")
    axes[1].axhline(50.0, color="#111111", linestyle="-", linewidth=1.3, label="50% Simple majority")
    axes[1].axhline(66.7, color="#d95f02", linestyle="--", linewidth=1.5, label="67% Supermajority")
    axes[1].axhspan(50.0, 66.7, color="#d95f02", alpha=0.12, label="Supermajority blocks exploitation")
    axes[1].axvline(0.0, color="#555555", linestyle=":", linewidth=1.0)
    axes[1].set_title("Constitutional Protection at Fixed Harm (h = 2.5)", fontsize=10)
    axes[1].set_xlabel("Average cross-group weight (spite < 0 < empathy)")
    axes[1].set_ylabel("% of society voting Yes")
    axes[1].set_ylim(-2, 78)
    axes[1].legend(fontsize=8, loc="lower left")
    axes[1].grid(alpha=0.25)

    fig.savefig(OUT_DIR / "06_voting_majority_tyranny.png", dpi=170)
    plt.close(fig)


def experiment_7_crowding_out() -> None:
    """Demonstrate motivational crowding out (Arrow/Titmuss & the Gneezy-Rustichini
    daycare fine): a small external payment/fine lowers cooperation, and removing
    an incentive leaves cooperation worse off than before (hysteresis).
    """
    n = 24
    alpha, benefit, cost = 0.70, 6.5, 1.0
    reciprocity, decay, crowding_k = 0.10, 0.035, 6.0
    interactions = 100

    def make_init_W(seed: int) -> np.ndarray:
        A = nx.to_numpy_array(nx.watts_strogatz_graph(n, 4, 0.1, seed=seed))
        return normalize_care_matrix(A, alpha=0.65)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")

    # Panel A: U-shaped steady-state cooperation vs. incentive size p
    incentives = np.linspace(0.0, 1.25, 16)
    n_seeds = 10
    means, cis = [], []
    for p in incentives:
        vals = []
        for s in range(n_seeds):
            soc = Society(
                make_init_W(s), alpha=alpha, benefit=benefit, cost=cost,
                reciprocity=reciprocity, decay=decay, interactions_per_step=interactions,
                incentive=float(p), crowding_out=crowding_k, seed=s,
            )
            hist = soc.run(steps=65)
            vals.append(float(hist[-15:].mean()))
        arr = np.array(vals)
        means.append(arr.mean())
        cis.append(1.96 * arr.std(ddof=1) / np.sqrt(n_seeds))

    means_arr, cis_arr = np.array(means), np.array(cis)
    axes[0].plot(incentives, means_arr, marker="o", linewidth=2.2, color="#1b9e77")
    axes[0].fill_between(incentives, np.clip(means_arr - cis_arr, 0, 1),
                         np.clip(means_arr + cis_arr, 0, 1), alpha=0.2, color="#1b9e77")
    axes[0].axvline(cost, color="#555555", linestyle="--", linewidth=1.1, label="Incentive = direct cost (p = c)")
    axes[0].set_title("Motivational Crowding Out: The U-Shaped Curve", fontsize=10)
    axes[0].set_xlabel("External fine or payment ($p$)")
    axes[0].set_ylabel("Steady-state cooperation rate")
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(fontsize=8.5, loc="upper left")
    axes[0].grid(alpha=0.25)

    # Panel B: The Daycare Trap (hysteresis when a fine is introduced then removed)
    total_steps = 115
    t_on, t_off = 35, 75
    t = np.arange(total_steps)
    scenarios = [
        ("No fine (baseline)", 0.0, "#444444", "--"),
        ("Small fine (p = 0.40)", 0.40, "#d95f02", "-"),
        ("Large fine (p = 1.10)", 1.10, "#7570b3", "-"),
    ]

    for label, p_val, color, ls in scenarios:
        runs = []
        for s in range(12):
            soc = Society(
                make_init_W(s), alpha=alpha, benefit=benefit, cost=cost,
                reciprocity=reciprocity, decay=decay, interactions_per_step=interactions,
                incentive=0.0, crowding_out=crowding_k, seed=s,
            )
            series = np.empty(total_steps, dtype=float)
            for step_i in range(total_steps):
                soc.incentive = p_val if (t_on <= step_i < t_off) else 0.0
                series[step_i] = soc.step()
            runs.append(series)
        arr = np.vstack(runs)
        mean = arr.mean(axis=0)
        ci = 1.96 * arr.std(axis=0, ddof=1) / np.sqrt(12)
        axes[1].plot(t, mean, label=label, color=color, linestyle=ls, linewidth=2.1)
        axes[1].fill_between(t, np.clip(mean - ci, 0, 1), np.clip(mean + ci, 0, 1),
                             alpha=0.14, color=color)

    axes[1].axvspan(t_on, t_off, color="#cccccc", alpha=0.28, label="Fine / payment active")
    axes[1].set_title("The Daycare Trap: Removing a Fine Does Not Restore Trust", fontsize=10)
    axes[1].set_xlabel("Time step")
    axes[1].set_ylabel("Cooperation rate")
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(alpha=0.25)

    fig.savefig(OUT_DIR / "07_crowding_out_daycare_trap.png", dpi=170)
    plt.close(fig)

if __name__ == "__main__":
    experiment_1_shock_ripple()
    experiment_2_layered_robustness()
    experiment_3_qaly_vs_network_policy()
    experiment_4_cooperation_phase_diagram()
    experiment_5_polarization_and_spite()
    experiment_6_voting_majority()
    experiment_7_crowding_out()
    print(f"Saved 7 figures to {OUT_DIR.resolve()}")