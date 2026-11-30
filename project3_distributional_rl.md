# Project 3: RL Fine-Tuning with Distributional Rewards for Diffusion & Flow Generative Models

- **Supervisor:** Sergei Kholkin (`@kholkinsd`)
- **Tracks:**
  1. **Track 1:** Post-training with distributional rewards for data distribution fidelity ($\alpha = 0,\, q = p_{\text{data}}$).
  2. **Track 2:** Post-training with a target reward and a distributional reward as regularization ($\alpha = 1,\, q = p_{\text{data}}$ main).

---

## 0. Unified Dynamics & Distributional RL Objective

Let $X_0 \sim p_0 = \mathcal{N}(0, I)$, $X_1 \sim p_\theta$ (generated), $p_{\text{ref}}$ (pretrained base model), $p_{\text{data}}$ (real data), and $\phi: \mathbb{R}^d \to \mathbb{R}^m$ a frozen feature map (e.g., $\phi(x)=x$ on 2D toy data; DINOv2 / Inception-v3 / DreamSim / CLIP on images).

**Base Flow-Matching ODE $\to$ Marginal-Preserving SDE** (for affine path $X_t = \alpha_t X_1 + \beta_t X_0$, e.g. $\alpha_t=t,\, \beta_t=1-t$):
$$dX_t = b_{\text{ref}}(X_t, t)\,dt + \sigma_t\,dW_t, \qquad b_{\text{ref}}(x, t) = v_{\text{ref}}(x, t) + \frac{\sigma_t^2}{2}\nabla_x \log p_t^{\text{ref}}(x)$$

$$\nabla_x \log p_t^{\text{ref}}(x) = \frac{\alpha_t v_{\text{ref}}(x, t) - \dot{\alpha}_t x}{\beta_t(\dot{\alpha}_t \beta_t - \alpha_t \dot{\beta}_t)} \;\overset{\alpha_t=t,\,\beta_t=1-t}{=}\; \frac{t\,v_{\text{ref}}(x, t) - x}{1 - t}$$

**Controlled SDE & Path-Space KL (Girsanov):**
$$dX_t^\theta = \big(b_{\text{ref}}(X_t^\theta, t) + \sigma_t u_\theta(X_t^\theta, t)\big)\,dt + \sigma_t\,dW_t, \qquad \mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}}) = \frac{1}{2}\mathbb{E}_{\mathbb{P}^\theta}\!\left[\int_0^1 \|u_\theta(X_t, t)\|_2^2\,dt\right]$$
*(In DDPM/score parameterization, $u_\theta(x, t) = \sigma_t (s_\theta(x, t) - s_{\text{ref}}(x, t))$.)*

**Unified Distributional RL Objective:**
$$\max_{\theta}\; \mathcal{J}(\theta) = \alpha\,\mathbb{E}_{x \sim p_\theta}\big[r_{\text{tgt}}(x)\big] \;-\; \lambda\,\mathcal{D}(p_\theta, q) \;-\; \beta\,\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}}), \qquad \beta \ge 0$$
- **Track 1 (Data Distribution Fidelity):** $\alpha = 0,\; q = p_{\text{data}},\; \lambda > 0,\; \beta \ge 0$ (including $\beta = 0$).
- **Track 2 (Target Reward + Distributional Regularization):** $\alpha = 1,\; q = p_{\text{data}}$ *(main)* or $p_{\text{ref}},\; \lambda > 0,\; \beta \ge 0$ (including $\beta = 0$).

**First-Variation Reduction to Effective Per-Sample Reward:**
For any smooth functional $\mathcal{D}(p, q)$ with first variation $\frac{\delta \mathcal{D}}{\delta p}(x; p, q)$, under stop-gradient $\bar{p} = \mathrm{sg}[p_\theta]$:
$$\nabla_\theta \big[-\mathcal{D}(p_\theta, q)\big] = \nabla_\theta\,\mathbb{E}_{x \sim p_\theta}\!\left[r_{\mathcal{D}}(x; \bar{p}, q)\right], \qquad r_{\mathcal{D}}(x; p, q) \triangleq -\frac{\delta \mathcal{D}}{\delta p}(x; p, q)$$

$$r_{\text{eff}}(x; \bar{p}) = \alpha\,r_{\text{tgt}}(x) + \lambda\,r_{\mathcal{D}}(x; \bar{p}, q), \qquad \nabla_x r_{\text{eff}}(x; \bar{p}) = \alpha\,\nabla_x r_{\text{tgt}}(x) + \lambda\,\nabla_x r_{\mathcal{D}}(x; \bar{p}, q)$$

**Fixed-Point Optimality Condition (when $\mathcal{D}(\cdot, q)$ is convex, $\beta > 0$):**
$$p^*(x) = \frac{1}{Z}\,p_{\text{ref}}(x)\exp\!\left(\frac{1}{\beta}\Big[\alpha\,r_{\text{tgt}}(x) + \lambda\,r_{\mathcal{D}}(x; p^*, q)\Big]\right)$$

---

## 1. Library of Distributional Rewards $\mathcal{D}(p, q) \mapsto (r_{\mathcal{D}},\, \nabla_x r_{\mathcal{D}})$

Let $z = \phi(x) \in \mathbb{R}^m$, batch $\{x_i\}_{i=1}^B \sim p_\theta$, reference batch $\{y_j\}_{j=1}^M \sim q$, and $J_\phi(x) = \frac{\partial \phi(x)}{\partial x}$.

### Main Distributional Rewards

#### (a) Kernel $\mathrm{MMD}^2$ & Hyperparameter-Free Energy Distance
$$\mathcal{D}_{\mathrm{MMD}^2}(p, q) = \frac{1}{2}\mathbb{E}_{p,p}\big[k(\phi(x), \phi(x'))\big] - \mathbb{E}_{p,q}\big[k(\phi(x), \phi(y))\big] + \frac{1}{2}\mathbb{E}_{q,q}\big[k(\phi(y), \phi(y'))\big]$$

$$r_{\mathrm{MMD}}(x; p, q) = \underbrace{\mathbb{E}_{y\sim q}\big[k(\phi(x), \phi(y))\big]}_{\text{attraction to } q} - \underbrace{\mathbb{E}_{x'\sim p}\big[k(\phi(x), \phi(x'))\big]}_{\text{repulsion from } p \text{ (anti-collapse)}}$$

Unbiased U-statistic estimator & spatial gradient:
$$\hat{r}_{\mathrm{MMD}}(x_i) = \frac{1}{M}\sum_{j=1}^M k(z_i, \phi(y_j)) - \frac{1}{B-1}\sum_{j\neq i} k(z_i, z_j)$$

$$\nabla_{x_i}\hat{r}_{\mathrm{MMD}}(x_i) = J_\phi(x_i)^\top\!\left(\frac{1}{M}\sum_{j=1}^M \nabla_1 k(z_i, \phi(y_j)) - \frac{1}{B-1}\sum_{j\neq i}\nabla_1 k(z_i, z_j)\right)$$

*Special case — Energy Distance* ($k(z, z') = -\|z - z'\|_2$, no kernel bandwidth):
$$r_{\mathrm{ED}}(x; p, q) = \mathbb{E}_{x'\sim p}\|\phi(x) - \phi(x')\|_2 - \mathbb{E}_{y\sim q}\|\phi(x) - \phi(y)\|_2$$

#### (b) $f$-Divergences & Discriminator-Guided Rewards (DRL / GAN / WGAN)
$$\mathcal{D}_f(p \parallel q) = \sup_{T_\psi}\Big\{\mathbb{E}_{x\sim p}[T_\psi(\phi(x))] - \mathbb{E}_{y\sim q}[f^*(T_\psi(\phi(y)))]\Big\} \implies r_f(x; p, q) = -T_{\psi^*}(\phi(x))$$

Via BCE discriminator $D_\psi(z) = \sigma(s_\psi(z))$ minimizing $-\mathbb{E}_{q}[\log D_\psi(\phi(y))] - \mathbb{E}_{p}[\log(1 - D_\psi(\phi(x)))]$, at optimum $s_{\psi^*}(z) = \log\frac{q^\phi(z)}{p^\phi(z)}$:
- **Reverse-KL (DRL):** $r_{\mathrm{rKL}}(x) = s_{\psi^*}(\phi(x)) = \log\frac{D_{\psi^*}(\phi(x))}{1 - D_{\psi^*}(\phi(x))}$
- **Jensen–Shannon:** $r_{\mathrm{JS}}(x) = -\log(1 - D_{\psi^*}(\phi(x)))$ (non-saturating variant: $\log D_{\psi^*}(\phi(x))$)
- **Pearson $\chi^2$ (LSGAN):** $r_{\chi^2}(x) = 1 - e^{-s_{\psi^*}(\phi(x))}$
- **$W_1$ Critic ($\|C_\psi\|_{\text{Lip}} \le 1$):** $r_{W_1}(x) = C_{\psi^*}(\phi(x))$

#### (c) DreamSim Diversity
Let $\tilde{\phi}_{\mathrm{DS}}(x) = \frac{\phi_{\mathrm{DS}}(x)}{\|\phi_{\mathrm{DS}}(x)\|_2} \in \mathbb{S}^{m-1}$ be the $\ell_2$-normalized DreamSim embedding, with pairwise cosine distance $d_{\mathrm{DS}}(x, x') = 1 - \langle \tilde{\phi}_{\mathrm{DS}}(x), \tilde{\phi}_{\mathrm{DS}}(x') \rangle$ and mean embedding $\bar{e}_p \triangleq \mathbb{E}_{x'\sim p}[\tilde{\phi}_{\mathrm{DS}}(x')]$:
$$\mathcal{D}_{\mathrm{DS\text{-}div}}(p) = -\frac{1}{2}\mathbb{E}_{x,x'\sim p}\big[d_{\mathrm{DS}}(x, x')\big] = \frac{1}{2}\|\bar{e}_p\|_2^2 - \frac{1}{2}$$

$$r_{\mathrm{DS\text{-}div}}(x; p) = \mathbb{E}_{x'\sim p}\big[d_{\mathrm{DS}}(x, x')\big] = 1 - \langle \tilde{\phi}_{\mathrm{DS}}(x),\, \bar{e}_p \rangle$$

Unbiased leave-one-out estimator & spatial gradient ($\bar{e}_{p,-i} = \frac{1}{B-1}\sum_{j\neq i}\tilde{\phi}_{\mathrm{DS}}(x_j)$):
$$\hat{r}_{\mathrm{DS\text{-}div}}(x_i) = \frac{1}{B-1}\sum_{j\neq i} d_{\mathrm{DS}}(x_i, x_j) = 1 - \langle \tilde{\phi}_{\mathrm{DS}}(x_i),\, \bar{e}_{p,-i} \rangle, \qquad \nabla_{x_i}\hat{r}_{\mathrm{DS\text{-}div}}(x_i) = -J_{\tilde{\phi}_{\mathrm{DS}}}(x_i)^\top \bar{e}_{p,-i}$$

*Reference-matched variant* (penalizing deviation from target diversity $\mathrm{Div}_{\mathrm{DS}}(q) = \mathbb{E}_{q,q}[d_{\mathrm{DS}}(y, y')]$):
$$\mathcal{D}_{\mathrm{DS\text{-}match}}(p, q) = \frac{1}{4}\big(\mathrm{Div}_{\mathrm{DS}}(p) - \mathrm{Div}_{\mathrm{DS}}(q)\big)^2 \implies r_{\mathrm{DS\text{-}match}}(x; p, q) = \big(\mathrm{Div}_{\mathrm{DS}}(q) - \mathrm{Div}_{\mathrm{DS}}(p)\big)\big(1 - \langle \tilde{\phi}_{\mathrm{DS}}(x), \bar{e}_p \rangle\big)$$

---

### Optional Distributional Rewards

#### (d) *(Optional)* Fréchet / Bures–Wasserstein Distance ($\mathrm{FD}^2$ / FID)
With $(\mu_p, \Sigma_p)$, $(\mu_q, \Sigma_q)$ in feature space $\phi(x)$ and Gaussian OT matrix $T_{p \to q} = \Sigma_p^{-1/2}\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Sigma_p^{-1/2}$:
$$\mathcal{D}_{\mathrm{FD}}(p, q) = \frac{1}{2}\|\mu_p - \mu_q\|_2^2 + \frac{1}{2}\mathrm{Tr}\!\left(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\right)$$

$$r_{\mathrm{FD}}(x; p, q) = (\mu_q - \mu_p)^\top(\phi(x) - \mu_p) + \frac{1}{2}(\phi(x) - \mu_p)^\top(T_{p\to q} - I)(\phi(x) - \mu_p)$$

$$\nabla_x r_{\mathrm{FD}}(x; p, q) = J_\phi(x)^\top\Big(\mu_q + T_{p\to q}(\phi(x) - \mu_p) - \phi(x)\Big)$$

*(For $m \gg B$, maintain EMA $(\bar{\mu}_p, \bar{\Sigma}_p)$ with ridge damping $\tilde{\Sigma}_p = \bar{\Sigma}_p + \epsilon I$, or diagonal $T_{p\to q} \approx \mathrm{diag}(\sigma_{q,k}/\sigma_{p,k})$.)*

#### (e) *(Optional)* Debiased Sinkhorn Divergence ($S_\varepsilon$)
With $c(z, z') = \frac{1}{2}\|z - z'\|_2^2$, entropic OT dual potentials $(f_{p,q}, g_{p,q})$, auto-potential $f_{p,p}$, and couplings $\pi_{p,q}, \pi_{p,p}$:
$$S_\varepsilon(p, q) = \mathrm{OT}_\varepsilon(p, q) - \frac{1}{2}\mathrm{OT}_\varepsilon(p, p) - \frac{1}{2}\mathrm{OT}_\varepsilon(q, q)$$

$$r_{S_\varepsilon}(x; p, q) = f_{p,p}(\phi(x)) - f_{p,q}(\phi(x)), \qquad \nabla_x r_{S_\varepsilon}(x; p, q) = J_\phi(x)^\top\Big(\mathbb{E}_{\pi_{p,q}(z'|\phi(x))}[z'] - \mathbb{E}_{\pi_{p,p}(z'|\phi(x))}[z']\Big)$$

#### (f) *(Optional)* Sliced 2-Wasserstein ($SW_2^2$)
$$\mathcal{D}_{SW_2}(p, q) = \frac{1}{2}\mathbb{E}_{\omega \sim \mathbb{S}^{m-1}}\!\left[W_2^2\big((\omega^\top \phi)_\# p,\; (\omega^\top \phi)_\# q\big)\right]$$

With 1D quantile map $T_\omega(u) = F_{q_\omega}^{-1}(F_{p_\omega}(u))$ (exact via sorting for $B = M$ with rank $\sigma_\omega(i)$):
$$\nabla_{x_i} r_{SW_2}(x_i) = J_\phi(x_i)^\top\,\mathbb{E}_{\omega\sim\mathbb{S}^{m-1}}\!\left[\big((\omega^\top \phi(y))_{(\sigma_\omega(i))} - \omega^\top \phi(x_i)\big)\,\omega\right], \qquad r_{SW_2}(x) = \mathbb{E}_{\omega}\!\left[\int_0^{\omega^\top \phi(x)}\big(T_\omega(u) - u\big)\,du\right]$$

#### (g) *(Optional)* Black-Box Leave-One-Out (LOO) Surrogate
For any non-differentiable distributional metric $\mathcal{D}$ on batch $\mathcal{B} = \{x_i\}_{i=1}^B$:
$$r_{\mathrm{LOO}}(x_i; \mathcal{B}) \triangleq B\Big(\mathcal{D}(\mathcal{B}\setminus\{x_i\}, q) - \mathcal{D}(\mathcal{B}, q)\Big) = r_{\mathcal{D}}(x_i; \hat{p}_B, q) - \mathbb{E}_{\hat{p}_B}\!\big[r_{\mathcal{D}}(\cdot; \hat{p}_B, q)\big] + \mathcal{O}(B^{-1})$$

---

## 2. RL / SOC Solvers

Given $r_{\text{eff}}(x; \bar{p})$ and/or $\nabla_x r_{\text{eff}}(x; \bar{p})$:

1. **Lean Adjoint Matching (AM)** *(1st-order, on-policy, $\beta > 0$, memoryless $\sigma_t = \sqrt{2\beta_t(\frac{\dot{\alpha}_t}{\alpha_t}\beta_t - \dot{\beta}_t)}$)*:
   $$\frac{d\tilde{a}_t}{dt} = -\big(\nabla_x b_{\text{ref}}(X_t, t)\big)^\top \tilde{a}_t, \qquad \tilde{a}_1 = -\frac{1}{\beta}\nabla_x r_{\text{eff}}(X_1; \bar{p})$$
   $$\mathcal{L}_{\mathrm{AM}}(\theta) = \mathbb{E}_{\{X_t\}\sim\mathbb{P}^{\bar{\theta}}}\!\left[\int_0^1 \left\|u_\theta(X_t, t) + \sigma_t \tilde{a}_t\right\|_2^2 dt\right]$$

2. **Flow-GRPO** *(0th-order, on-policy, supports both $\beta > 0$ and $\beta = 0$, group size $G$, steps $k = 0,\dots,N-1$)*:
   $$A_i = \frac{r_{\text{eff}}(X_1^{(i)}; \bar{p}) - \mathrm{mean}_j\, r_{\text{eff}}(X_1^{(j)}; \bar{p})}{\mathrm{std}_j\, r_{\text{eff}}(X_1^{(j)}; \bar{p}) + \epsilon}, \qquad \rho_{i,k}(\theta) = \frac{\pi_\theta(X_{t_{k+1}}^{(i)} \mid X_{t_k}^{(i)})}{\pi_{\theta_{\text{old}}}(X_{t_{k+1}}^{(i)} \mid X_{t_k}^{(i)})}$$
   $$\mathcal{J}_{\mathrm{GRPO}}(\theta) = \frac{1}{GN}\sum_{i=1}^G \sum_{k=0}^{N-1}\!\left[\min\!\big(\rho_{i,k}(\theta)A_i,\; \mathrm{clip}(\rho_{i,k}(\theta), 1-\epsilon, 1+\epsilon)A_i\big) - \frac{\beta\Delta t_k}{2}\|u_\theta(X_{t_k}^{(i)}, t_k)\|_2^2\right]$$

3. **Off-Policy Log-Variance (LV)** *(0th-order, $\beta > 0$, arbitrary behavior control $w_t$, invariant to additive constants in $\frac{\delta \mathcal{D}}{\delta p}$)*:
   Along $\tau \sim \mathbb{P}^w$ ($dX_t = (b_{\text{ref}} + \sigma_t w_t)\,dt + \sigma_t\,dW_t^w$):
   $$\mathcal{E}_\theta(\tau; \bar{p}) = \int_0^1 u_\theta(X_t, t)^\top dW_t^w + \int_0^1\!\left(u_\theta(X_t, t)^\top w_t - \frac{1}{2}\|u_\theta(X_t, t)\|_2^2\right)dt - \frac{1}{\beta}r_{\text{eff}}(X_1; \bar{p})$$
   $$\mathcal{L}_{\mathrm{LV}}(\theta) = \mathrm{Var}_{\tau \sim \mathbb{P}^w}\!\Big[\mathcal{E}_\theta(\tau; \bar{p})\Big]$$

4. **Direct Truncated Backprop (DRaFT-$K$)** *(1st-order directly on finite-sample $\widehat{\mathcal{D}}$ through final $K$ steps, supports both $\beta > 0$ and $\beta = 0$)*:
   $$\mathcal{L}_{\mathrm{DRaFT\text{-}K}}(\theta) = -\alpha\,\widehat{\mathbb{E}}\big[r_{\text{tgt}}(X_1^\theta)\big] + \lambda\,\widehat{\mathcal{D}}\big(\{X_1^{\theta,(i)}\}_{i=1}^B, \{y^{(j)}\}_{j=1}^M\big) + \frac{\beta}{2}\widehat{\mathbb{E}}\!\left[\int_0^1 \|u_\theta(X_t^\theta, t)\|_2^2\,dt\right]$$

---

## 3. Track 1: Post-Training with Distributional Reward for Data Fidelity

**Goal:** Close the residual gap $p_{\text{ref}} \neq p_{\text{data}}$ left by pixel-$L_2$ score/flow matching by optimizing non-$L_2$ geometry in feature space $\phi$.

**Objective ($\alpha = 0,\; q = p_{\text{data}},\; \beta \ge 0$):**
$$\min_{\theta}\; \lambda\,\mathcal{D}(p_\theta, p_{\text{data}}) + \beta\,\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{anchor}})$$

### Regimes for $\beta$ and Anchor Choice

1. **Unregularized Distributional Fidelity ($\beta = 0$ option):**
   $$\min_{\theta}\; \mathcal{D}(p_\theta, p_{\text{data}}) \implies p^* = p_{\text{data}} \quad (\text{zero anchor bias})$$
   - Directly executable with **Flow-GRPO ($\beta = 0$)** (using PPO clipping $1\pm\epsilon$ as an implicit trust region) and **DRaFT-$K$ ($\beta = 0$)**.
   - Eliminates permanent pull toward the imperfect base model $p_{\text{ref}}$.

2. **One-Shot DRL ($\beta > 0$, static $D_{\text{ref}}$ on $p_{\text{data}}$ vs. $p_{\text{ref}}$, static anchor $\mathbb{P}^{\text{anchor}} = \mathbb{P}^{\text{ref}}$):**
   $$r(x) = \log\frac{D_{\text{ref}}(\phi(x))}{1 - D_{\text{ref}}(\phi(x))} \approx \log\frac{p_{\text{data}}^\phi(\phi(x))}{p_{\text{ref}}^\phi(\phi(x))} \implies p^*(x) \propto p_{\text{ref}}(x)^{1 - \lambda/\beta}\,p_{\text{data}}(x)^{\lambda/\beta}$$
   - Exact recovery $p^* = p_{\text{data}}$ at $\lambda = \beta$ (in feature-sufficient coordinates) without an adversarial min-max loop; works with **AM**, **Flow-GRPO**, and **LV**.

3. **Static-Anchor Bias vs. Iterative Reference Refresh ($\beta > 0$, online $\mathcal{D}$):**
   - *Static anchor* ($\mathbb{P}^{\text{anchor}} = \mathbb{P}^{\text{ref}}$): for online $r_{\mathcal{D}}(x; p_\theta, p_{\text{data}})$ (online $D_k$, MMD, optional FD/$S_\varepsilon$), stationarity gives:
     $$\beta \log\frac{p^*(x)}{p_{\text{ref}}(x)} + \lambda \frac{\delta \mathcal{D}}{\delta p}(x; p^*, p_{\text{data}}) = \text{const} \implies p^* \neq p_{\text{data}} \text{ whenever } \beta > 0$$
     *(For online $\mathcal{D} = \mathrm{KL}(p \parallel p_{\text{data}})$, $p^* \propto p_{\text{ref}}^{\frac{\beta}{\beta+\lambda}} p_{\text{data}}^{\frac{\lambda}{\beta+\lambda}}$.)*
   - *Iterative anchor refresh* ($\mathbb{P}^{\text{anchor}} = \mathbb{P}^{\theta^{(m)}}$, outer loop $m=0,\dots,M-1$):
     $$p^{(m+1)}(x) \propto p^{(m)}(x)\exp\!\left(\frac{\lambda}{\beta_m} r_{\mathcal{D}}(x; p^{(m)}, p_{\text{data}})\right)$$
     - Restores $p^* = p_{\text{data}}$ as an **exact fixed point** even when $\beta_m > 0$ (required by **AM** and **LV**):
       - Online DRL: $p^{(m+1)} \propto (p^{(m)})^{1-\eta_m} p_{\text{data}}^{\eta_m}$ ($\eta_m = \frac{\lambda}{\beta_m} \in (0, 1]$).
       - Convex $\mathcal{D}$ (e.g., $\mathrm{MMD}^2$): $\mathcal{D}(p^{(M)}, p_{\text{data}}) \le \frac{\beta}{\lambda M}\,\mathrm{KL}(p_{\text{data}} \parallel p_{\text{ref}})$.

---

## 4. Track 2: Target Reward + Distributional Regularization

**Goal:** Maximize target reward $r_{\text{tgt}}(x)$ while preventing **mode collapse** and **reward hacking** using $\mathcal{D}(p_\theta, q)$ as the distributional regularizer.

**Objective ($\alpha = 1,\; \beta \ge 0$):**
$$\max_{\theta}\; \mathbb{E}_{x\sim p_\theta}\big[r_{\text{tgt}}(x)\big] - \lambda\,\mathcal{D}(p_\theta, q) - \beta\,\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}})$$

- **$\beta = 0$ option (pure distributional regularization, no path-KL):**
  $$\max_{\theta}\; \mathbb{E}_{x\sim p_\theta}\big[r_{\text{tgt}}(x)\big] - \lambda\,\mathcal{D}(p_\theta, q)$$
  Directly usable with **Flow-GRPO ($\beta = 0$)** and **DRaFT-$K$ ($\beta = 0$)**, isolating the effect of distributional geometry from path-space $\ell_2$ velocity regularization.
- **$\beta > 0$ option:** keeps path-KL stabilization (required for **AM** / **LV**, optional for **Flow-GRPO** / **DRaFT-$K$**) while allowing much smaller $\beta$ than KL-only fine-tuning.

### 4.1 Path-KL Alone vs. Distributional Regularization
- Path-KL constrains trajectory drift $\frac{1}{2}\int_0^1 \|u_\theta\|^2 dt$, yet permits terminal concentration on narrow modes as $\beta \to 0$:
  $$p_{\mathrm{KL}}^*(x) \propto p_{\text{ref}}(x)\exp\!\left(\frac{1}{\beta}r_{\text{tgt}}(x)\right) \;\xrightarrow{\beta \to 0}\; \delta_{x^*}$$
- Distributional regularization injects explicit **density-dependent anti-collapse repulsion** into $r_{\text{eff}}(x; p_\theta)$:
  - **$\mathrm{MMD}^2$:** $r_{\text{eff}}(x; p_\theta) = r_{\text{tgt}}(x) + \lambda\big(\mathbb{E}_{q}[k(\phi(x), \phi(y))] - \mathbb{E}_{p_\theta}[k(\phi(x), \phi(x'))]\big)$
  - **DreamSim Diversity:** $r_{\text{eff}}(x; p_\theta) = r_{\text{tgt}}(x) + \lambda\big(1 - \langle \tilde{\phi}_{\mathrm{DS}}(x), \bar{e}_{p_\theta}\rangle\big)$
  - **DRL ($f$-div):** $r_{\text{eff}}(x; p_\theta) = r_{\text{tgt}}(x) + \lambda \log\frac{q^\phi(\phi(x))}{p_\theta^\phi(\phi(x))}$

### 4.2 Choice of Reference Distribution $q$
- **$q = p_{\text{data}}$ *(Main Option)*:** Regularizes target optimization directly against the **true data distribution**, simultaneously preventing mode collapse/reward hacking *and* pulling generated samples onto the real data manifold (correcting $p_{\text{ref}}$ flaws at the same time):
  $$\max_{\theta}\; \mathbb{E}_{x\sim p_\theta}\big[r_{\text{tgt}}(x)\big] - \lambda\,\mathcal{D}(p_\theta, p_{\text{data}}) - \beta\,\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}})$$
- **$q = p_{\text{ref}}$ *(Secondary Fallback)*:** Pure anti-drift regularization relative to the pretrained model when real training data is inaccessible at post-training time.
- **Reference-free DreamSim Diversity ($\mathcal{D}_{\mathrm{DS\text{-}div}}(p_\theta)$):** Pure diversity regularizer requiring no $q$ (or paired with $q = p_{\text{data}}$ via $\mathcal{D}_{\mathrm{DS\text{-}match}}$ or alongside $p_{\text{data}}$-anchored MMD/DRL).
- *Optional Two-Stage (Track 1 $\to$ Track 2):* first align $p_{\theta^{(1)}} \approx p_{\text{data}}$ via Track 1, then run Track 2 from $\mathbb{P}^{\theta^{(1)}}$ with $q = p_{\text{data}}$.

### 4.3 Group-Level Distributional Regularization in Conditional Flow-GRPO
For condition $c$, group $\{X_1^{(i)}\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid c)$, and real data batch $\{y^{(j)}\}_{j=1}^M \sim p_{\text{data}}(\cdot \mid c)$:
- With **$\mathrm{MMD}^2$ ($q = p_{\text{data}}$)**:
  $$R_i^{\text{grp}} = r_{\text{tgt}}(X_1^{(i)}, c) + \lambda\left(\frac{1}{M}\sum_{j=1}^M k(\phi(X_1^{(i)}), \phi(y^{(j)})) - \frac{1}{G-1}\sum_{j\neq i} k(\phi(X_1^{(i)}), \phi(X_1^{(j)}))\right)$$
- With **DreamSim Diversity**:
  $$R_i^{\text{grp}} = r_{\text{tgt}}(X_1^{(i)}, c) + \frac{\lambda}{G-1}\sum_{j\neq i} d_{\mathrm{DS}}\big(X_1^{(i)}, X_1^{(j)}\big)$$
- Advantage: $A_i = \dfrac{R_i^{\text{grp}} - \mathrm{mean}_j(R_j^{\text{grp}})}{\mathrm{std}_j(R_j^{\text{grp}}) + \epsilon}$.

### 4.4 Primal–Dual Constrained Formulation (Adaptive $\lambda$)
Enforce an explicit distributional fidelity budget $\delta$ relative to $q = p_{\text{data}}$:
$$\max_{\theta}\; \mathbb{E}_{p_\theta}[r_{\text{tgt}}(x)] - \beta\,\mathrm{KL}(\mathbb{P}^\theta \parallel \mathbb{P}^{\text{ref}}) \qquad \text{s.t.} \qquad \mathcal{D}(p_\theta, p_{\text{data}}) \le \delta$$

$$\theta_{t+1} = \mathrm{RLStep}\!\Big(\theta_t;\; r_{\text{eff}}(x) = r_{\text{tgt}}(x) + \lambda_t\,r_{\mathcal{D}}(x; \bar{p}_t, p_{\text{data}})\Big), \qquad \lambda_{t+1} = \Big[\lambda_t + \eta_\lambda\big(\widehat{\mathcal{D}}(p_{\theta_{t+1}}, p_{\text{data}}) - \delta\big)\Big]_+$$

---

## 5. Experimental Matrix (Low-Dim $\to$ Image-Dim)

| Axis | Low-Dim Toy (2D GMM / Moons / Checkerboard) | Image-Dim (CIFAR-10 / ImageNet-64) |
| :--- | :--- | :--- |
| **Base $p_{\text{ref}}$** | Undertrained / biased Flow Matching | Pretrained FM / SiT / EDM ($\phi$: DINOv2 / DreamSim / Inception-v3) |
| **Main Rewards** | $\mathrm{MMD}^2$, Energy Distance, DRL ($f$-div) *(optional: $\mathrm{FD}^2, S_\varepsilon, SW_2^2$)* | $\mathrm{MMD}^2$, DRL ($D_\psi$), DreamSim Diversity *(optional: $\mathrm{FD}^2$ EMA, $S_\varepsilon, SW_2^2$, LOO)* |
| **Solvers** | `AM`, `Flow-GRPO`, `LV`, `DRaFT-K` | `AM`, `Flow-GRPO`, `LV`, `DRaFT-K` |
| **Track 1 ($\alpha=0$)** | $q = p_{\text{data}}$; compare $\beta = 0$ vs. $\beta > 0$ (static vs. iterative anchor); exact $W_2$, $\mathrm{MMD}^2$ | $q = p_{\text{data}}$; compare $\beta = 0$ vs. $\beta > 0$; FID, $\mathrm{FD}_{\text{DINO}}$, Precision/Recall |
| **Track 2 ($\alpha=1$)** | $r_{\text{tgt}}$ = mode preference / half-space; main $q = p_{\text{data}}$ (vs. $p_{\text{ref}}$ & KL-only); $\beta = 0$ vs. $\beta > 0$; Primal–Dual $\delta$ | $r_{\text{tgt}}$ = classifier / JPEG / aesthetic; main $q = p_{\text{data}}$ + DreamSim diversity; $\beta = 0$ vs. $\beta > 0$; Pareto $\mathbb{E}[r_{\text{tgt}}]$ vs. FID / DreamSim-Div |

---

## 6. Relevant Literature

- **Adjoint Matching:** Domingo-Enrich et al., *Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control*.
- **Flow-GRPO:** Liu et al., *Flow-GRPO: Training Flow Matching Models via Online RL*.
- **Discriminator-Guided RL (DRL):** *The Reward Was in Your Data All Along: Correcting Flow Matching with Discriminator-Guided RL*.
- **Distribution-Based Regularization (DFR):** Passaro et al., *Distribution-Based Regularization for Reward Fine-Tuning Diffusion and Flow Models*.
- **DreamSim:** Fu et al., *DreamSim: Learning New Dimensions of Human Visual Similarity using Synthetic Data*.
