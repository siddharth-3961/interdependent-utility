# Interdependent Utility

A set of simulation experiments in Python exploring a network model of interdependent utility, where each person's wellbeing depends recursively on the wellbeing of the people they care about.

The repository includes:
- `model/network.py`: the core linear network model, social multiplier calculations, and a synthetic layered-society generator.
- `model/society.py`: a dynamic multi-agent society where caring ties evolve over time through costly helping and reciprocity.
- `experiments/run_all.py`: five reproducible visual experiments on shock propagation, calibration robustness, QALY vs. network policy trade-offs, emergent cooperation, and polarization.

---

## 1. Motivation

A lot of recent work in multi-agent simulation tries to model societies with LLM-driven agents, either to run policy experiments or to watch norms emerge. In spirit, this is a bit like abiogenesis in biology: start from simple, local ingredients and see whether recognisable social structures (cooperation, norms, perhaps eventually legal or political institutions) emerge on their own.

There is a spectrum of ways to do this. At one end are heavy LLM societies, which are expressive but opaque and hard to analyse. Somewhere in the middle are populations of very simple neural-network agents. At the other end are minimal, non-AI mathematical models where every mechanism is transparent. This repository sits at that minimal end. It starts mainly from one assumption about human preferences, that people care about the wellbeing of others, who in turn care about others, and asks how far that recursive equation gets us before we need anything more complicated.

---

## 2. The Model

Suppose person $A$ has the opportunity to take an action. Every person $i$ in society experiences a direct expected utility change $d_i$ (the material or personal effect on their own circumstances) and an overall expected utility change $u_i$ that also includes their concern for everyone else:

$$u_i = d_i + \sum_{j \neq i} w_{ij}\, u_j \quad \Longleftrightarrow \quad u = d + W u$$

Here $w_{ij}$ is how much person $i$ cares about person $j$ relative to themselves. Each equation is normalised so that the weight on one's own direct utility is $1$, and $w_{ii} = 0$. Person $A$ takes the action if and only if $u_A > 0$.

Direct utilities $d$ are treated as the observable (or estimable) inputs, while overall utilities $u$ are the $n$ unknowns in a linear system. Provided $I - W$ is invertible:

$$u = (I - W)^{-1} d = G d = \left(I + W + W^2 + W^3 + \cdots\right) d$$

A few properties follow from this equation.

### Indirect care through substitution
Suppose $A$ cares about $B$, $B$ cares about $C$, and $A$ does not know $C$ at all ($w_{AC} = 0$). Substituting $B$'s equation into $A$'s expresses $A$'s overall utility in terms of direct utilities alone, and $A$ ends up placing a positive weight $w_{AB} w_{BC}$ on $C$'s direct utility. More generally, for a costly action with direct cost $c$ to $A$ and direct benefit $b$ to $B$, $A$ acts whenever $r_{AB}\, b > c$, where $r_{AB} = G_{AB}/G_{AA}$ is the effective care weight. This resembles Hamilton's rule from evolutionary biology, with genetic relatedness replaced by chains of care.

### Convergence, truncation, and the care budget
Because $u_A$ depends on $u_B$, which depends on $u_C$, and so on, the substitution produces an infinite regress. A natural intuition is that if everyone cares about themselves more than any other individual ($w_{ij} < 1$ for every pair), then long chains of weights shrink toward zero and an $n$-step approximation should be accurate, without "butterfly effects" from the 100th step.

That intuition is close but not quite right, because having every individual weight below $1$ is not enough on its own. If you put weight $0.1$ on each of $50$ people, your row sum is $5$ and the series diverges. The exact condition for convergence is that the spectral radius $\rho(W) < 1$. This is guaranteed if every person has a care budget: their total concern for everyone else combined stays below their concern for themselves ($\sum_j \vert{}w_{ij}\vert{} \le \alpha < 1$). Under that condition, truncating the series after $K$ steps has an error bounded by $\frac{\alpha^{K+1}}{1-\alpha}\Vert{}d\Vert{}_\infty$. In this model, self-interest is what keeps distant feedback loops from exploding.

### Networks, centrality, and scaling via random walks
Treating $W$ as the weighted adjacency matrix of a directed graph lets us use standard network tools. It is tempting to look at eigenvector centrality to see whose utility is most influential, but because the series converges when $\rho(W) < 1$, the quantity that comes out is closely related to Katz–Bonacich centrality: the column sums $m_j = \sum_i G_{ij}$. Eigenvector centrality is recovered only in the limit as the system approaches divergence.

There is also a probabilistic interpretation, for $W \ge 0$. If each person's care budget (their row sum) is $\alpha_i < 1$, then $u_i$ equals the expected total direct utility collected by a random walker who starts at $i$, continues at each step with probability $\alpha_x$ (moving to $j$ with probability $w_{xj}/\alpha_x$), and stops otherwise. This could matter in practice: for a society of millions of people, one would not need to invert a giant matrix, since $u_i$ could be estimated by simulating walks or by a few sparse matrix multiplications.

### Welfare multipliers and the double-counting question
If we sum overall utilities across society, we get:

$$\sum_i u_i = \sum_j m_j\, d_j$$

Each person's direct utility change is scaled by their social multiplier $m_j \ge 1$ (when $W \ge 0$). Standard health metrics like QALYs (Quality-Adjusted Life Years) are the special case $m_j = 1$ for everyone, which ignores spillovers onto family and friends.

Whether $\sum_i u_i$ is a legitimate welfare measure depends on what $u_i$ means, which is Amartya Sen's distinction between commitment and sympathy. If $u_i$ is purely a decision utility (what motivates someone to act), summing $u_i$ double-counts other people's welfare, and a planner would do better to stick to $\sum_i d_i$. If $u_i$ represents experienced utility, meaning genuine empathic joy or grief as in bereavement, then $\sum_i u_i$ may capture real welfare spillovers that QALYs miss.

---

## 3. Visual Experiments

These are toy models, not calibrated to real-world data. A "policy experiment" here means perturbing a synthetic society to isolate qualitative mechanisms, not making quantitative forecasts.

To run all five experiments:

```bash
pip install -r requirements.txt
python -m experiments.run_all
```

---

### I. The Ripple of a Shock (`figures/01_shock_ripple.png`)

![The Ripple of a Shock](figures/01_shock_ripple.png)

* What it shows: The left and middle panels hit the same 30-person society with a direct loss ($d = -1$). On the left, the shock falls on an isolated person with no ties. In the middle, it falls on a "quiet partner" whose only connection in society is a well-connected spouse. The right panel breaks the quiet partner's total social loss down by substitution step ($W^k d$). Step $0$ is the person's own direct loss ($1.0$), step $1$ is the spouse's immediate grief, step $2$ is the spouse's friends feeling for the spouse, step $3$ is the rebound back through those friendships, and so on.
* Why we expect this: Because care is recursive, a person's social multiplier depends on who cares about the people who care about them, not just on their own friend count. Even with a single tie, the quiet partner's loss can spread through the spouse into the wider community and multiply the total impact. The effect then decays geometrically over a few hops because $\alpha < 1$.

---

### II. Can You Calibrate Unobservable Care Weights? (`figures/02_layered_robustness.png`)

![Layered Society Robustness](figures/02_layered_robustness.png)

* What it shows: An obvious objection to this model is that we can never measure how much person $i$ cares about person $j$. Instead, `build_layered_society()` builds a synthetic population from concentric layers (households, close friends, and the wider community), where average group sizes and relative weights could in principle be estimated from surveys and behavioural experiments.
  * Left panel: We scramble every individual tie weight with progressively heavier random noise, keeping the overall care budget $\alpha$ fixed, and measure the Spearman rank correlation with the true multipliers $m$. This is a score from $-1$ to $+1$ that asks whether we still rank people in roughly the same order from lowest to highest spillover. We compare the layered society against a Barabási–Albert network, a "rich-get-richer" graph with a few very large hubs.
  * Right panel: We hold the network fixed and instead vary the macro care budget $\alpha$, the total fraction of self-concern that people devote to others.
* Why we expect this: Even under heavy noise on individual ties, rank correlation tends to stay fairly high, especially in hub-heavy networks where the topology dominates. Shifting the aggregate care budget $\alpha$, by contrast, reshapes the whole multiplier distribution. This suggests that getting the macro structure (network shape and average care budget) roughly right may matter more than measuring every individual friendship accurately, though this is only shown here for synthetic networks.

---

### III. QALY vs. Network Policy and the Fairness Frontier (`figures/03_qaly_vs_network_policy.png`)

![QALY vs Network Policy](figures/03_qaly_vs_network_policy.png)

* What it shows: Suppose a planner has a budget to fund an intervention for 25% of a society, where each person $j$ has a different direct benefit $d_j$ (e.g. QALYs gained) and a different social multiplier $m_j$.
  * Left panel: Every person is plotted by direct gain $d_j$ and multiplier $m_j$. Blue squares are people funded only by a standard QALY planner (high direct need, few social ties). Red triangles are people funded only by a pure network planner (moderate direct need, large caring circle).
  * Right panel: Traces the efficiency–equity frontier as the planner blends in a fairness weight $\lambda \in [0, 1]$, scoring each person by $(1 + \lambda(m_j - 1)) d_j$.
* Why we expect this: Maximising $\sum m_j d_j$ outright is hard to defend ethically, because it treats socially isolated people ($m_j = 1$) as worth less. Blending in $\lambda$ illustrates the trade-off: it is often possible to capture a good share of the network spillovers while still protecting the most isolated quartile from being systematically deprioritised.

---

### IV. Emergent Cooperation: Myopic vs. Recursive Care (`figures/04_cooperation_phase_diagram.png`)

![Cooperation Phase Diagram](figures/04_cooperation_phase_diagram.png)

* What it shows: `Society` turns the static matrix into a dynamic multi-agent simulation. Each tick, random pairs meet, and agent $i$ helps $j$ at cost $c$ and benefit $b$ if their care weight clears the threshold ($r_{ij}b > c$). Helping triggers local reciprocity ($w_{ji}$ increases), unused ties slowly decay, and every row stays capped at the care budget $\alpha$. The heatmaps sweep a grid of care budgets $\alpha$ and benefit-to-cost ratios $b/c$:
  * Left (Myopic Care): Agents only care about their friends' direct utility ($u = d + Wd$) and ignore friends-of-friends.
  * Middle (Recursive Care): Agents use the full model ($u = (I - W)^{-1}d$).
  * Right (Recursion Surplus): The difference between the two (recursive minus myopic).
* Why we expect this: When $b/c$ is very low, nobody helps in either world, and when it is very high, direct friendships alone are enough to sustain helping. In the bright middle band, direct care $w_{ij}$ sits just below the threshold, so a myopic society tends to collapse into defection. In the recursive society, indirect chains through mutual friends can push effective care $r_{ij}$ over the line, which starts reciprocity and can sustain cooperation across the society.

---

### V. Polarization and the Echo Chamber of Spite (`figures/05_polarization_and_spite.png`)

![Polarization and Spite](figures/05_polarization_and_spite.png)

* What it shows: What happens if we relax $w_{ij} \ge 0$ and allow negative weights (spite or political antagonism)? We build two communities of 15 people each. Community A supports a prominent public figure, and each member of Community B holds a small negative weight $-\gamma$ towards that figure.
  * Left panel: A $+1$ direct gain to the public figure makes Community A happier (blue) and Community B angrier (red), leaving total experienced welfare across society negative.
  * Right panel: Plots the public figure's social multiplier $m$ as opponent spite $\gamma$ increases, comparing a loosely connected Community B ($\alpha_B = 0.20$) with a tight-knit one ($\alpha_B = 0.70$).
* Why we expect this: In this model, in-group empathy amplifies out-group spite. When Community B is tight-knit, each opponent doesn't just feel direct annoyance at the figure's win. They also feel worse because their friends in B are annoyed. That internal empathy multiplies B's resentment by roughly $1/(1 - \alpha_B)$, so the public figure's multiplier can drop below $1$ (net negative spillover) and even below $0$ (helping one person makes society as a whole feel worse) at much smaller levels of individual dislike.

---

### VI. Voting and the Tyranny of the Majority (`figures/06_voting_majority_tyranny.png`)

![Voting and the Tyranny of the Majority](figures/06_voting_majority_tyranny.png)

* What it shows: A 40-person society split into a 70% majority and a 30% minority votes on an extractive policy that gives $+1$ to every majority member and inflicts a direct loss of $-h$ on every minority member. Each person votes Yes if and only if $u_i > 0$. Cross-group care weights vary across individuals around a population average (negative means spite, positive means empathy).
  * Left panel: Heat map of the percentage voting Yes across combinations of average cross-group care and minority harm $h$, with contour lines showing the 50% (simple majority) and 67% (supermajority) passing thresholds.
  * Right panel: A slice at $h = 2.5$, highlighting the shaded zone where a simple majority passes the extractive policy but a two-thirds supermajority blocks it.
* Why we expect this: When cross-group care is zero or negative, every member of the majority votes Yes regardless of how severe the harm $h$ is to the minority. Once cross-group care is positive, the most connected majority members flip to No first because they feel the minority's loss indirectly. Because a two-thirds supermajority only requires a small fraction of empathetic majority voters to defect, it blocks exploitation at much lower levels of social cohesion than simple majority rule.

---

### VII. Crowding Out: Fines, Payments, and the Daycare Trap (`figures/07_crowding_out_daycare_trap.png`)

![Crowding Out and the Daycare Trap](figures/07_crowding_out_daycare_trap.png)

* What it shows: Behavioural economists (including Richard Titmuss and Kenneth Arrow on blood markets, and Uri Gneezy and Aldo Rustichini's famous Israeli daycare study) have noted that introducing a monetary payment or fine can sometimes crowd out intrinsic goodwill. To model this in `Society`, we add an external incentive $p \ge 0$ to the helping decision ($r_{ij}b + p > c$), while assuming that external incentives dilute the goodwill signal of helping: recipient $j$'s reciprocity scales down as $\exp(-k p)$ because the act looks more like a transaction than a favour.
  * Left panel: Steady-state cooperation as the incentive $p$ increases from $0$ to above the direct cost $c = 1$.
  * Right panel: A time-series policy shock where a fine or payment is turned on between steps $35$ and $75$, and then removed.
* Why we expect this: The left panel produces a classic U-shaped curve. At $p = 0$, voluntary reciprocity sustains a healthy level of cooperation. A small incentive ($p \approx 0.4$) is too weak to buy compliance on its own, yet strong enough to erode reciprocity so that caring ties $W$ decay—causing cooperation to fall below the unpaid baseline. A large incentive ($p > c$) buys 100% compliance, but the right panel reveals the hidden cost (hysteresis): while the fine is active, the underlying care network $W$ quietly decays in the background. When the fine is removed at step 75, cooperation does not return to its original level—it collapses.

## 4. Assumptions and Limitations

This model is deliberately simple, which leaves several important gaps:

* Linearity: Caring is additive here. In reality, empathy saturates ("compassion fatigue") and people often care about inequality or thresholds rather than pure linear sums.
* Passive others: In the static model, only person $A$ makes a choice, and everyone else's reactions are folded into $d$. A full strategic version would have everyone choosing simultaneously in a network game.
* Perfect information: Agents are assumed to know $W$ and $d$. Real people estimate how much an action will help someone else, and how much their friends care, probably with large errors and biases.
* Recursion is a choice, not a law: The model assumes $A$ cares about $B$'s overall utility ($u = d + Wu$) rather than only $B$'s direct utility ($u = d + Wd$). Those two assumptions make different predictions (as Experiment IV illustrates), and which one better describes real behaviour is an empirical question.
* Ethics of multipliers: A social multiplier $m_j$ measures spillovers through caring relationships, not a person's moral worth. Any real policy application would have to combine spillover estimates with explicit fairness weights.

---

## 5. Related Ideas in Economics and Network Theory

The setup here was developed from scratch, but closely related structures appear in several strands of economics and network science. This list is not a thorough literature review, and some of these may have closer precedents than I am aware of.

* Francis Edgeworth (1881, *Mathematical Psychics*) introduced the "coefficient of sympathy" to model interdependent utility.
* W. D. Hamilton (1964) formulated inclusive fitness and Hamilton's rule ($rb > c$).
* Gary Becker (1974, "A Theory of Social Interactions") studied recursive family altruism and the Rotten Kid Theorem.
* Amartya Sen (1977, "Rational Fools") drew the distinction between sympathy and commitment that separates experienced utility from decision utility.
* Theodore Bergstrom (1999, "Systems of Benevolent Utility Interdependence") studied linear systems of the form $u = (I - W)^{-1}d$ and their convergence conditions.
* Leo Katz (1953) and Phillip Bonacich (1987) defined the centrality measures that correspond to $m_j$, later used in network games by Ballester, Calvó-Armengol, and Zenou (2006).
* The matrix inverse $(I - W)^{-1}$ is also the algebra behind Leontief input-output models in macroeconomics and PageRank on the web.

---

## 6. Minimal Code Usage

```python
from model import UtilityNetwork, build_layered_society

W, graph, meta = build_layered_society(n_households=50, household_size=4, alpha=0.65, seed=0)
net = UtilityNetwork(W)

m = net.social_multipliers()       # Katz-Bonacich welfare multipliers
r = net.effective_care()           # Effective care weights r_ij = G_ij / G_ii
print(f"Mean multiplier: {m.mean():.2f} | Max multiplier: {m.max():.2f}")
```

---

## 7. Future Work

* Empirical calibration: Anchoring layer weights with kinship relatedness ($0.5, 0.25, \dots$), Dunbar layers, and social-discounting curves (Jones & Rachlin, 2006).
* Emergent norms and proto-institutions: Adding costly punishment (targeted negative weights against free-riders) and reputation to explore how informal norms and enforcement mechanisms emerge in a society without a central planner.
* Strategic interaction: Moving from single-actor decisions to simultaneous-move network games.
* Bridging to richer agent models: Embedding $W$ as an explicit preference layer inside standard ABM libraries like [Mesa](https://mesa.readthedocs.io/), testing simple neural-network agents, or estimating the revealed care matrix of LLM-driven agents.