# Mathematical Framework, Identifiability Scope, and Stochastic Solvers

**Study:** *Decoupling AI-Assisted Performance from Independent Learning: A Bayesian and Stochastic Modelling Study*  
**Author:** Priya  
**Implementation:** `src/models/bayesian_hierarchy.py`, `src/simulation/jacobi_and_nested_mc.py`

---

## 1. Hierarchical Joint Psychometric Observation Models (`Models A–F`)

`Models A–E` are hierarchical joint psychometric observation models with an item-level latent transformation linking binary Part-2 practice scores $y_{i,j}^{(2)} \in \{0, 1\}$ to immediate same-session Part-3 discrete rubric counts $m_{i,j}^{(3)} \in \{0, 1, \dots, M_j\}$ ($M_j \in \{6, 7, 8, 9, 10, 12\}$). Only `Model F` introduces a linear session trend $\beta_{\text{sess}}(s(j) - 1)$ across sessions $s \in \{1, 2, 3, 4\}$ orthogonalized against session-nested item difficulties; none of `Models A–F` are dynamically observed multi-wave state-space filtering models.

### 1.1 Baseline Proficiency and Practice Observation Model

For student $i$ in classroom $c(i)$ (nested within teacher $t(c)$ in sensitivity analyses) on item pair $j \in \{1, \dots, 48\}$ graded by grader $g(i, j)$:
$$\theta_{i,j} = \mu_0 + \eta_{t(c(i))} + \beta_{\text{gpa}} z_{\text{gpa},i} + \beta_{\text{miss}}\mathbb{I}(\text{gpa\_miss}_i) + \beta_{\text{sess}}(s(j) - 1) + \zeta_{c(i)} + u_i,$$
with $\eta_t = 0$ in primary exchangeable models, $\zeta_c \sim \mathcal{N}(0, \sigma_{\text{class}}^2)$, $u_i \sim \mathcal{N}(0, \sigma_{\text{stu}}^2)$, $r_g \sim \mathcal{N}(0, \sigma_{\text{grader}}^2)$ ($0$ if missing), and orthonormal zero-sum Helmert item difficulties $\sum_{j=1}^{48} b_j^{(2)} = \sum_{j=1}^{48} b_j^{(3)} = 0$. With logistic link $\sigma(x) = (1 + e^{-x})^{-1}$ and Control reference $\gamma_{\text{Control}} = \gamma_{\text{Control},u0} = 0$:
$$y_{i,j}^{(2)} \sim \operatorname{Bernoulli}\!\left(\sigma(\eta_{i,j}^{(2)})\right), \qquad \eta_{i,j}^{(2)} = \theta_{i,j} - b_j^{(2)} + r_{g(i,j)} + (1 - U_{i,j})\gamma_{\text{arm}(i),u0} + U_{i,j}\!\left(\gamma_{\text{arm}(i)} + \gamma_{\text{acc}}(A_j - \bar{A}_{\text{train}})\right)$$
(`Model A` sets $\eta_{i,j}^{(2)} = \theta_{i,j} - b_j^{(2)} + r_{g(i,j)} + \gamma_{\text{arm}(i)}$ without $U_{i,j}$ or $A_j$ conditioning).

### 1.2 Latent Item-Level Transition and Ordered-Hurdle Beta–Binomial Rubric Likelihood

Let $\tilde{q}_{i,j}$ denote the conversational offloading proxy marginalized over 10-node Gauss–Hermite logit-normal quadrature when $U_{i,j} = 1$ ($0$ when $U_{i,j} = 0$), and define:
$$\eta_{i,j}^{\text{pre}} = \theta_{i,j} + \delta_0 + \tau_{\text{arm}(i)} + \mathbb{I}(\text{AI}_i)\Big[\beta_{\text{between}}(\bar{q}_i - \bar{q}_{\text{train}}) + \beta_{\text{within}}(U_{i,j}\tilde{q}_{i,j} - \bar{q}_i)\Big].$$
In `Models E` and `F`, $K_{\text{pre}} = \sigma(\eta_{i,j}^{\text{pre}}) \in (0, 1)$ undergoes a smooth $C^\infty$ convex transformation under $\beta_{\text{err}} = 0.999\tanh(\tilde{\beta}_{\text{err}})$ and $s_{i,j} = \beta_{\text{err}}(1 - A_j)U_{i,j}\tilde{q}_{i,j}$:
$$K_{i,j}^+ = K_{\text{pre}}(1 - s_+) + (1 - K_{\text{pre}})s_-, \qquad s_{\pm} = \frac{1}{2}\!\left(\sqrt{s_{i,j}^2 + 10^{-12}} \pm s_{i,j}\right), \qquad \theta_{i,j}^+ = \operatorname{logit}(K_{i,j}^+).$$
With $\eta_{i,j}^{(3)} = \theta_{i,j}^+ - b_j^{(3)} + r_{g(i,j)}$, ordered thresholds $c_0 < c_1 = c_0 + \Delta c$ ($\Delta c > 0$), interior mean $\mu_{\text{int},i,j} = \sigma(\eta_{i,j}^{(3)})$, and Beta–Binomial shape parameters $\alpha_{i,j} = \mu_{\text{int},i,j}\phi_{\text{BB}}$ and $\beta_{i,j} = (1 - \mu_{\text{int},i,j})\phi_{\text{BB}}$ ($\phi_{\text{BB}} > 0$), the discrete PMF on $m \in \{0, 1, \dots, M_j\}$ is:
$$P(m = 0 \mid \eta_{i,j}^{(3)}) = \sigma(c_0 - \eta_{i,j}^{(3)}), \qquad P(m = M_j \mid \eta_{i,j}^{(3)}) = \sigma(\eta_{i,j}^{(3)} - c_1),$$
$$P(m \mid \eta_{i,j}^{(3)}) = \big[\sigma(\eta_{i,j}^{(3)} - c_0) - \sigma(\eta_{i,j}^{(3)} - c_1)\big]\binom{M_j - 2}{m - 1}\frac{\operatorname{B}(m - 1 + \alpha_{i,j},\; M_j - 1 - m + \beta_{i,j})}{\operatorname{B}(\alpha_{i,j},\; \beta_{i,j})}, \quad 1 \le m \le M_j - 1.$$

**Normalization & Shift-Invariance Scope:** In `float64`, $\max |1 - \sum_{m=0}^{M_j} P(m \mid \eta)| < 10^{-14}$ across all $M_j \in \{6, \dots, 12\}$. Under $(\delta_0, c_0) \mapsto (\delta_0 + \epsilon, c_0 + \epsilon)$ with $\Delta c$ fixed, boundary probabilities $P(m = 0)$ and $P(m = M_j)$ are invariant, whereas $\mathbb{E}[m - 1 \mid 0 < m < M_j] = (M_j - 2)\sigma(\eta_{i,j}^{(3)} + \epsilon)$ is strictly increasing in $\epsilon$ ($\operatorname{Corr}(\delta_0, c_0) = +0.258$ in `Model E`), eliminating that specific location shift indeterminacy without implying global structural identification across nonlinear or collinear random effects.

### 1.3 Complete Parameter, Prior, and Identifiability Inventory

| Parameter | Prior / Hyperprior | Constraint | Active Models | Identifiability Scope & Limitations |
| :--- | :--- | :--- | :---: | :--- |
| $\mu_0$ | $\mathcal{N}(-0.80, 1.00^2)$ | $\mathbb{R}$ | A–F | Anchored by $\sum_j b_j^{(2)} = 0$; covaries with classroom grand mean |
| $\beta_{\text{gpa}}, \beta_{\text{miss}}$ | $\mathcal{N}(0.65, 0.70^2),\;\mathcal{N}(0, 0.50^2)$ | $\mathbb{R}$ | A–F | Well identified within/across classrooms (`50/2,899` sessions missing GPA) |
| $\beta_{\text{sess}}$ | $\mathcal{N}(0.0, 0.35^2)$ | $\mathbb{R}$ ($0$ in A–E) | F | Requires item basis $\mathbf{Q}_{\perp,s} \in \mathbb{R}^{48 \times 46}$ orthogonal to $s(j) - \bar{s}$ |
| $\zeta_c, \sigma_{\text{class}}$ | $\mathcal{N}(0, \sigma_{\text{class}}^2),\;\mathcal{HN}(0.65)$ | $\sigma_{\text{class}} > 0$ | A–F | Likelihood-collinear with $\bar{u}_c$ without sufficient-statistic split $S_c$ |
| $u_i, \sigma_{\text{stu}}$ | $\mathcal{N}(0, \sigma_{\text{stu}}^2),\;\mathcal{HN}(0.65)$ | $\sigma_{\text{stu}} > 0$ | A–F | Identified by `~14` matched Part-2/Part-3 item pairs per student |
| $r_g, \sigma_{\text{grader}}$ | $\mathcal{N}(0, \sigma_{\text{grader}}^2),\;\mathcal{HN}(0.30)$ | $\sigma_{\text{grader}} > 0$ | A–F | Partially confounded with classroom/grade assignment ($G_{\text{gr}} = 10$) |
| $\mathbf{b}^{(2)}, \sigma_{b2};\; \mathbf{b}^{(3)}, \sigma_{b3}$ | $\mathbf{c}_b \sim \mathcal{N}(\mathbf{0}, \sigma_b^2 \mathbf{I}),\;\mathcal{HN}(1.00)$ | $\sum_j b_j = 0$ | A–F | Strong-data regime ($n_j \approx 195$); centered Helmert coordinates eliminate funnel |
| $\gamma_{\text{Base}}, \gamma_{\text{Tutor}}$ | $\mathcal{N}(0, 1.50^2),\;\mathcal{N}(0, 1.75^2)$ | $\gamma_{\text{Ctrl}} = 0$ | A–F | Observational $U_{i,j} = 1$ active-chat stratum in `Models B–F` |
| $\gamma_{\text{Base},u0}, \gamma_{\text{Tutor},u0}, \gamma_{\text{acc}}$ | $\mathcal{N}(0, 1.25^2),\;\mathcal{N}(0, 0.875^2)$ | $0$ in A | B–F | Captures non-chat selection ($U = 0$) and cross-item accuracy slope $A_j$ |
| $\delta_0, \tau_{\text{Base}}, \tau_{\text{Tutor}}$ | $\mathcal{N}(0, 0.80^2)$ | $\tau = 0$ in A, B | A–F / C–F | $\tau$ sensitive to cross-teacher vs. within-teacher block conditioning |
| $\beta_{\text{between}}, \beta_{\text{within}}$ | $\mathcal{N}(0, 0.80^2)$ | $0$ in A–C, E | D, F | Observational Mundlak proxy slopes; attenuated by weak-supervision error |
| $\tilde{\beta}_{\text{err}}, \beta_{\text{err}}$ | $\mathcal{N}(0, 0.80^2),\;0.999\tanh(\tilde{\beta}_{\text{err}})$ | $(-0.999, 0.999)$ | E, F | Observational $(1 - A_j)U\tilde{q}$ weight; $1 - A_j$ co-varies with item complexity |
| $c_0, \Delta c, \phi_{\text{BB}}$ | $\mathcal{N}(-0.25, 0.85^2),\;\operatorname{LN}(0.55, 0.45),\;\operatorname{LN}(1.45, 0.45)$ | $\Delta c, \phi_{\text{BB}} > 0$ | A–F | Pooled across items for parsimony |

---

## 2. Unit-Jacobian Orthogonal Classroom–Student Reparameterization

Because the observation likelihood depends on $\zeta_c$ and $\{u_i : i \in c\}$ solely through $S_c + u_{i,\perp}$ where $S_c = \zeta_c + \bar{u}_c$ and $\sum_{i \in c} u_{i,\perp} = 0$, sampling $(\zeta_c, u_i)$ directly induces severe HMC ridge autocorrelation. Using Gaussian conditioning with determinant-1 orthogonal transformations:
$$S_c \sim \mathcal{N}\!\left(0,\; \sigma_{\text{class}}^2 + \frac{\sigma_{\text{stu}}^2}{n_c}\right), \qquad \zeta_c \mid S_c \sim \mathcal{N}\!\left(\frac{\sigma_{\text{class}}^2}{\sigma_{\text{class}}^2 + \sigma_{\text{stu}}^2 / n_c} S_c,\; \frac{\sigma_{\text{class}}^2 \sigma_{\text{stu}}^2}{n_c(\sigma_{\text{class}}^2 + \sigma_{\text{stu}}^2 / n_c)}\right),$$
paired with orthonormal zero-sum within-classroom student coordinates $\mathbf{z}_{\text{stu},\perp} \in \mathbb{R}^{N_{\text{stu}} - C}$ and centered arm intercepts $\tilde{\alpha}_c = \mu_0 + \tau_{\text{arm}(c)} + S_c$ ($\tilde{\gamma}_z = \gamma_z - \tau_z$), preserves the exact joint posterior density up to machine precision (`<= 7.1e-15`) while raising minimum scalar bulk ESS above `1,755` across all models.

---

## 3. Jacobi Diffusion Feller Boundary Classification and Chang–Cooper Solver

For bounded continuous-time sensitivity analyses $dK_t = [a(1 - K_t) - bK_t]\,dt + \sigma\sqrt{K_t(1 - K_t)}\,dW_t$ on $[0, 1]$ ($a, b \ge 0, \sigma > 0$), Feller's scale derivative and speed density are:
$$s(x) \propto x^{-2a/\sigma^2}(1 - x)^{-2b/\sigma^2}, \qquad m(x) \propto x^{2a/\sigma^2 - 1}(1 - x)^{2b/\sigma^2 - 1}.$$
1. **Entrance (Non-Attainable) Domain ($2a \ge \sigma^2$ and $2b \ge \sigma^2$):** Scale integral $\int_0^\epsilon s(x)\,dx = +\infty$ diverges (including logarithmic divergence at critical equality $2a = \sigma^2$), so boundaries $0$ and $1$ are strictly non-attainable from $(0, 1)$.
2. **Sub-Entrance Positive-Angular-Drift Regime ($\sigma^2/4 < a < \sigma^2/2$):** Under $Z_t = 2\arcsin(\sqrt{K_t}) \in (0, \pi)$, the angular Itô drift $c_0 = a - \sigma^2/4$ is positive, keeping discrete implicit Newton iterates inside $(0, \pi)$, yet $\int_0^\epsilon s(x)\,dx < \infty$ so the boundary is **Feller regular attainable** ($\mathbb{P}(\tau_0 < \infty) > 0$). Unreflected implicit-Lamperti stepping distorts near-boundary mass ($p_{\text{KS}} = 0.0097$ at $2a/\sigma^2 = 0.64$) and is therefore explicitly forbidden (`ValueError` enforced when $2a < \sigma^2$ or $2b < \sigma^2$).
3. **Chang–Cooper Implicit Fokker–Planck Discretization:** Backward-Euler time-stepping with Chang–Cooper (1970) exponential flux weights $\delta_{j+1/2} = w_{j+1/2}^{-1} - (e^{w_{j+1/2}} - 1)^{-1} \in (0, 1)$ produces an $L$-stable, strictly diagonally dominant $M$-matrix that preserves strict interior density positivity ($\min_j p_j > 0$) and machine-precision mass conservation across both entrance and zero-flux regular regimes.
