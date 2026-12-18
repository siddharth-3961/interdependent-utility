# Interdependent Utility

A set of simulation experiments in Python exploring a network model of interdependent utility, where each person's wellbeing depends recursively on the wellbeing of the people they care about.

The repository includes:
- `model/network.py`: the core linear network model, social multiplier calculations, and a synthetic layered-society generator.
- `model/society.py`: a dynamic multi-agent society where caring ties evolve over time through costly helping and reciprocity.
- `experiments/run_all.py`: seven reproducible visual experiments on shock propagation, calibration robustness, QALY vs. network policy trade-offs, emergent cooperation, polarization, voting, and motivational crowding out.

---

## 1. Motivation

A lot of recent work in multi-agent simulation tries to model societies with LLM-driven agents, either to run policy experiments or to watch norms emerge. In spirit, this is a bit like abiogenesis in biology: start from simple, local ingredients and see whether recognisable social structures (cooperation, norms, perhaps eventually legal or political institutions) emerge on their own.

There is a spectrum of ways to do this. At one end are heavy LLM societies, which are expressive but opaque and hard to analyse. Somewhere in the middle are populations of very simple neural-network agents. At the other end are minimal, non-AI mathematical models where every mechanism is transparent. This repository sits at that minimal end. It starts mainly from one assumption about human preferences, that people care about the wellbeing of others, who in turn care about others, and asks how far that recursive equation gets us before we need anything more complicated.

---

## 2. The Model

Suppose person $A$ has the opportunity to take an action. Every person $i$ in society experiences a direct expected utility change $d_i$ (the material or personal effect on their own circumstances) and an overall expected utility change $u_i$ that also includes their concern for everyone else:

$$u_i = d_i + \sum_{j \neq i} w_{ij} u_j \quad \Longleftrightarrow \quad u = d + W u$$

Here $w_{ij}$ is how much person $i$ cares about person $j$ relative to themselves. Each equation is normalised so that the weight on one's own direct utility is $1$, and $w_{ii} = 0$. Person $A$ takes the action if and only if $u_A > 0$.

Direct utilities $d$ are treated as the observable (or estimable) inputs, while overall utilities $u$ are the $n$ unknowns in a linear system. Provided $I - W$ is invertible:

$$u = (I - W)^{-1} d = G d = \left(I + W + W^2 + W^3 + \cdots\right) d$$

A few properties follow from this equation.

### Indirect care through substitution
Suppose $A$ cares about $B$, $B$ cares about $C$, and $A$ does not know $C$ at all ($w_{AC} = 0$). Substituting $B$'s equation into $A$'s expresses $A$'s overall utility in terms of direct utilities alone, and $A$ ends up placing a positive weight $w_{AB} w_{BC}$ on $C$'s direct utility. More generally, for a costly action with direct cost $c$ to $A$ and direct benefit $b$ to $B$, $A$ acts whenever $r_{AB} b > c$, where $r_{AB} = G_{AB}/G_{AA}$ is the effective care weight. This resembles Hamilton's rule from evolutionary biology, with genetic relatedness replaced by chains of care.

### Convergence, truncation, and the care budget
Because $u_A$ depends on $u_B$, which depends on $u_C$, and so on, the substitution produces an infinite regress. A natural intuition is that if everyone cares about themselves more than any other individual ($w_{ij} < 1$ for every pair), then long chains of weights shrink toward zero and an $n$-step approximation should be accurate, without "butterfly effects" from the 100th step.

That intuition is close but not quite right, because having every individual weight below $1$ is not enough on its own. If you put weight $0.1$ on each of $50$ people, your row sum is $5$ and the series diverges. The exact condition for convergence is that the spectral radius $\rho(W) < 1$. This is guaranteed if every person has a care budget: their total concern for everyone else combined stays below their concern for themselves ($\sum_j \vert{}w_{ij}\vert{} \le \alpha < 1$). Under that condition, truncating the series after $K$ steps has an error bounded by $\frac{\alpha^{K+1}}{1-\alpha}\Vert{}d\Vert{}_\infty$. In this model, self-interest is what keeps distant feedback loops from exploding.

### Networks, centrality, and scaling via random walks
Treating $W$ as the weighted adjacency matrix of a directed graph lets us use standard network tools. It is tempting to look at eigenvector centrality to see whose utility is most influential, but because the series converges when $\rho(W) < 1$, the quantity that comes out is closely related to Katz–Bonacich centrality: the column sums $m_j = \sum_i G_{ij}$. Eigenvector centrality is recovered only in the limit as the system approaches divergence.

There is also a probabilistic interpretation, for $W \ge 0$. If each person's care budget (their row sum) is $\alpha_i < 1$, then $u_i$ equals the expected total direct utility collected by a random walker who starts at $i$, continues at each step with probability $\alpha_x$ (moving to $j$ with probability $w_{xj}/\alpha_x$), and stops otherwise. This could matter in practice: for a society of millions of people, one would not need to invert a giant matrix, since $u_i$ could be estimated by simulating walks or by a few sparse matrix multiplications.

### Welfare multipliers and the double-counting question
If we sum overall utilities across society, we get:

$$\sum_i u_i = \sum_j m_j d_j$$

Each person's direct utility change is scaled by their social multiplier $m_j \ge 1$ (when $W \ge 0$). Standard health metrics like QALYs (Quality-Adjusted Life Years) are the special case $m_j = 1$ for everyone, which ignores spillovers onto family and friends.

Whether $\sum_i u_i$ is a legitimate welfare measure depends on what $u_i$ means, which is Amartya Sen's distinction between commitment and sympathy. If $u_i$ is purely a decision utility (what motivates someone to act), summing $u_i$ double-counts other people's welfare, and a planner would do better to stick to $\sum_i d_i$. If $u_i$ represents experienced utility, meaning genuine empathic joy or grief as in bereavement, then $\sum_i u_i$ may capture real welfare spillovers that QALYs miss.

---

## 3. Visual Experiments

This model is not calibrated to real-world data, so a "policy experiment" here means perturbing a synthetic society to isolate qualitative mechanisms, not making quantitative forecasts.

To run all seven experiments:

```bash
pip install -r requirements.txt
python -m experiments.run_all
```

---

### I. The Ripple of a Shock (`figures/01_shock_ripple.png`)

![The Ripple of a Shock](figures/01_shock_ripple.png)

* Setup: We take a 30-person society made of a 28-person community plus two extra individuals: an isolated person with no ties, and a "quiet partner" whose only tie is to the single most connected person in the community (their spouse). We apply an identical direct loss ($d = -1$) to the isolated person (left panel) and then to the quiet partner (middle panel), solving $u = (I - W)^{-1}d$ each time.
* Reading the figure:
  * Left and middle panels: Each circle is a person, and grey lines are caring ties. Both the colour (yellow to dark red) and the size of each node show the magnitude of that person's experienced utility loss $\vert{}u_i\vert{}$. The total social loss in the title is $\sum_i \vert{}u_i\vert{}$.
  * Right panel: Breaks the quiet partner's total social loss down by hop distance $k$ in the series $u = d + Wd + W^2d + \cdots$. The x-axis is the substitution step $k$ ($0$ = the person's own direct loss of $1.0$, $1$ = the spouse's immediate grief, $2$ = the spouse's friends feeling for the spouse, $3$ = the echo rebounding back through those friendships, and so on). The y-axis is the total loss added across all 30 people at step $k$, calculated as $\sum_i \vert{}(W^k d)_i\vert{}$.
* Why we expect this: Because care is recursive, a person's social multiplier depends on who cares about the people who care about them, not just on their own friend count. Even with a single tie, the quiet partner's loss spreads through the spouse into the wider community and multiplies the total impact. Each successive hop shrinks geometrically toward zero because every person's care budget satisfies $\alpha < 1$.

---

### II. Can You Calibrate Unobservable Care Weights? (`figures/02_layered_robustness.png`)

![Layered Society Robustness](figures/02_layered_robustness.png)

* Setup: An obvious objection to this model is that we can never measure exact individual weights $w_{ij}$. Instead, `build_layered_society()` builds a 200-person synthetic population from three concentric layers (households of 4, close friends, and wider community ties), where average group sizes and relative weights could in principle be estimated from surveys and behavioural experiments. We compare this layered society against a 200-person Barabási–Albert network, a "rich-get-richer" graph where a few hubs accumulate far more ties than everyone else.
* Reading the figure:
  * Left panel: We scramble every existing tie weight by multiplying it by random log-normal noise of strength $\sigma$ (x-axis), while re-normalising each row so everyone's total care budget stays fixed at $\alpha = 0.65$. Bigger $\sigma$ means individual weights are perturbed much more wildly. The y-axis is the Spearman rank correlation between the true social multipliers $m$ and the noisy multipliers, averaged over 15 random trials. Spearman correlation simply ranks all 200 people from lowest to highest $m_j$ in both networks and measures how closely those two orderings match ($1.0$ = identical ranking, $0$ = unrelated).
  * Right panel: Holds the layered society's ties fixed and instead varies the macro care budget $\alpha$ (the total weight each person puts on others relative to themselves) across $0.30$, $0.60$, and $0.82$. The x-axis is a person's social multiplier $m_j$, and the y-axis is probability density (a normalised histogram whose area equals $1$, so distributions with different spreads can be compared on the same plot).
* Why we expect this: Even under heavy noise on individual ties, rank correlation tends to stay fairly high, especially in hub-heavy networks where topology dominates. Shifting the aggregate care budget $\alpha$, by contrast, reshapes the entire multiplier distribution. In these synthetic networks, getting the macro structure (network shape and average care budget) roughly right matters more than measuring every individual friendship accurately.

---

### III. QALY vs. Network Policy and the Fairness Frontier (`figures/03_qaly_vs_network_policy.png`)

![QALY vs Network Policy](figures/03_qaly_vs_network_policy.png)

* Setup: We take a 220-person population (a 200-person layered society plus 20 socially isolated or weakly connected individuals) and assign each person a random direct benefit $d_j$ (for example, QALYs gained from a medical treatment). A planner has enough budget to fund 25% of the population (55 people).
* Reading the figure:
  * Left panel: Every dot is one person, plotted by their direct benefit $d_j$ (x-axis) and their social multiplier $m_j$ (y-axis). We compare two funding rules: picking the top 55 people by $d_j$ alone (a standard QALY planner) versus picking the top 55 by $m_j d_j$ (a pure network-welfare planner). Green circles are funded under both rules, blue squares only by the QALY planner (high direct need, few social ties), and red triangles only by the network planner (moderate direct need, large caring circle).
  * Right panel: Shows the efficiency–equity trade-off as the planner blends the two rules using a weight $\lambda \in [0, 1]$, ranking people by $(1 + \lambda(m_j - 1)) d_j$. Setting $\lambda = 0$ gives the pure QALY rule; setting $\lambda = 1$ gives the pure network rule. For each $\lambda$ (indicated by dot colour), the y-axis plots the total experienced welfare $\sum m_j d_j$ of the 55 funded people, and the x-axis plots the percentage of funded slots that go to the least-connected quartile (the 25% of people with the lowest $m_j$).
* Why we expect this: Maximising $\sum m_j d_j$ outright is hard to defend ethically, because it treats socially isolated people ($m_j = 1$) as worth less. Tracing the curve in $\lambda$ shows that the trade-off is curved rather than all-or-nothing: an intermediate $\lambda$ can capture a large share of the network spillovers while still protecting the most isolated quartile from being systematically deprioritised.

---

### IV. Emergent Cooperation: Myopic vs. Recursive Care (`figures/04_cooperation_phase_diagram.png`)

![Cooperation Phase Diagram](figures/04_cooperation_phase_diagram.png)

* Setup: `Society` turns the static matrix into a dynamic multi-agent simulation of 24 people connected in a clustered ring (a Watts–Strogatz network). At each time step, 40 random pairs $(i, j)$ are sampled. Person $i$ helps $j$ at direct cost $c = 1$ and direct benefit $b$ if their care weight passes the threshold ($r_{ij} b > c$). Whenever $i$ helps $j$, $j$ reciprocates by increasing $w_{ji}$ slightly; meanwhile all ties decay slightly each step, and every row is capped at the care budget $\alpha$.
* Reading the figure: Each panel is a 2D heatmap testing a 9×9 grid of two parameters: the benefit-to-cost ratio $b/c$ (x-axis, from $2$ to $9$) and the care budget $\alpha$ (y-axis, from $0.25$ to $0.80$). Colour shows the steady-state cooperation rate—meaning we run the simulation for 30 steps so the network settles, take the fraction of sampled pairs that help each other averaged over the final 10 steps, and average that across 3 random seeds ($0$ = nobody helps, $1$ = everyone helps).
  * Left (Myopic Care): Decisions use only direct weights $w_{ij}$ ($u = d + Wd$), ignoring friends-of-friends.
  * Middle (Recursive Care): Decisions use the full effective care weights $r_{ij} = G_{ij}/G_{ii}$ from $u = (I - W)^{-1}d$.
  * Right (Recursion Surplus): Simply Middle minus Left at every grid point, isolating the extra cooperation created purely by recursive caring.
* Why we expect this: When $b/c$ is very low, nobody helps in either world; when $b/c$ is very high, direct friendships alone are enough to sustain helping. In the bright middle band, direct care $w_{ij}$ sits just below the helping threshold, so a myopic society collapses into defection. In the recursive society, indirect chains through mutual friends push effective care $r_{ij}$ over the line, sparking reciprocity and sustaining cooperation across the society.

---

### V. Polarization and the Echo Chamber of Spite (`figures/05_polarization_and_spite.png`)

![Polarization and Spite](figures/05_polarization_and_spite.png)

* Setup: Here we relax $w_{ij} \ge 0$ and allow negative weights (spite or political antagonism). We build two communities of 15 people each: Community A supports a prominent public figure (one of its members), while each member of Community B holds a small negative weight $-\gamma$ towards that figure alongside an internal empathy budget $\alpha_B$ shared among their own friends in B.
* Reading the figure:
  * Left panel: A network snapshot when $\gamma = 0.10$ and Community B is tight-knit ($\alpha_B = 0.70$). The public figure receives a direct gain $d = +1$, and we solve $u = (I - W)^{-1}d$. Node colour shows each person's experienced utility change $u_i$ (blue = happier, red = angrier) and node size scales with $\vert{}u_i\vert{}$. Dashed red lines are negative ties.
  * Right panel: Sweeps the individual spite weight $\gamma$ of each opponent (x-axis) and plots the public figure's social multiplier $m$ (y-axis), which equals total net welfare $\sum_i u_i$ from a $+1$ gain to the figure. The two curves compare a loosely connected Community B ($\alpha_B = 0.20$) against a tight-knit one ($\alpha_B = 0.70$). The dotted line at $m = 1$ marks where external spillovers turn net-negative; the dashed line at $m = 0$ marks where helping the figure lowers total experienced welfare across society.
* Why we expect this: In this model, in-group empathy amplifies out-group spite. When Community B is tight-knit, each opponent does not just feel direct annoyance at the figure's win; they also feel worse because their friends in B are annoyed. That internal empathy multiplies B's collective resentment by roughly $1/(1 - \alpha_B)$, pushing the public figure's multiplier below $1$ and even below $0$ at much smaller levels of individual dislike.

---

### VI. Voting and the Tyranny of the Majority (`figures/06_voting_majority_tyranny.png`)

![Voting and the Tyranny of the Majority](figures/06_voting_majority_tyranny.png)

* Setup: A 40-person society is split into a 70% majority (28 people) and a 30% minority (12 people). They vote on an extractive policy that gives $+1$ to every majority member and inflicts a direct loss of $-h$ on every minority member. Everyone cares about their own group ($\alpha_{\text{in}} = 0.45$), while each individual's total weight on the other group is drawn randomly around a population mean (negative means spite, positive means empathy). Each person votes Yes if and only if $u_i > 0$.
* Reading the figure:
  * Left panel: A 2D heatmap sweeping the average cross-group weight (x-axis) against the harm $h$ inflicted on each minority member (y-axis, from $1.0$ to $4.5$). Colour shows the percentage of the 40 people voting Yes, averaged over 12 random draws of individual weights. The solid black and dashed white contour lines trace the exact boundaries where the Yes vote crosses 50% (simple majority) and 67% (two-thirds supermajority).
  * Right panel: A 1D slice through the heatmap at a fixed minority harm of $h = 2.5$, plotting the Yes vote percentage (y-axis) against average cross-group weight (x-axis). The shaded band between 50% and 66.7% highlights the region where a simple majority passes the extractive policy, but a two-thirds supermajority blocks it.
* Why we expect this: When cross-group care is zero or negative, every majority member votes Yes no matter how severe the harm $h$ is to the minority (so the Yes share sits flat at 70%). Once cross-group care is positive, the most empathetic majority members flip to No first because they feel the minority's loss indirectly. Because a two-thirds supermajority only requires a few majority voters to defect, it blocks exploitation at much lower levels of cross-group cohesion than simple majority rule.

---

### VII. Crowding Out: Fines, Payments, and the Daycare Trap (`figures/07_crowding_out_daycare_trap.png`)

![Crowding Out and the Daycare Trap](figures/07_crowding_out_daycare_trap.png)

* Setup: Behavioural economists (including Richard Titmuss and Kenneth Arrow on blood markets, and Uri Gneezy and Aldo Rustichini's study of late-pickup fines at Israeli daycares) have noted that introducing a monetary payment or fine can sometimes crowd out intrinsic goodwill. To model this in `Society` (24 agents, $c = 1, b = 6.5, \alpha = 0.70$), we add an external incentive $p \ge 0$ to the helping rule ($r_{ij}b + p > c$), while assuming that external incentives dilute the goodwill signal of helping: recipient $j$'s reciprocity scales down as $\exp(-k p)$ (with $k = 6$) because the act looks more like a transaction than a favour.
* Reading the figure:
  * Left panel: Plots the external incentive $p$ (x-axis, with a dashed line where $p$ equals the direct cost $c = 1$) against the steady-state cooperation rate (y-axis). Here, steady-state cooperation is the fraction of sampled pairs helping each other averaged over the final 15 steps of a 65-step run, averaged across 10 random seeds. The shaded ribbon is the 95% confidence interval across those 10 seeds (showing how much the result varies due to randomness).
  * Right panel: A time-series experiment over 115 steps (x-axis: time step; y-axis: cooperation rate at each step, averaged over 12 seeds with 95% confidence bands). All three societies start with $p = 0$. During the grey shaded window (steps 35 to 75), we turn on either no fine (dashed baseline), a small fine ($p = 0.40$), or a large fine ($p = 1.10$), and then remove it at step 75.
* Why we expect this: The left panel produces a U-shaped curve. At $p = 0$, voluntary reciprocity sustains high cooperation. A small incentive ($p \approx 0.4$) is too weak to buy compliance on its own, yet strong enough to erode reciprocity so caring ties $W$ decay, pushing cooperation below the unpaid baseline. A large incentive ($p > c$) buys 100% compliance, but the right panel shows hysteresis—meaning the system's state depends on its history. While the large fine is active, the underlying care network $W$ quietly decays in the background because helping no longer builds goodwill. When the fine is removed at step 75, cooperation does not bounce back to its old baseline; it collapses.

---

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