# Losses and gradients for methods 2–4, derived and checked

Every loss the three learned methods need, derived step by step, with a finite-difference
check that was actually run. The checks are self-contained NumPy scripts in
[`checks/`](checks/) (nothing imported from `course/`, so the formulas here are checked on
their own); `checks/results.md` (written by `checks/run_all.py`) is the table they produced. Re-run:

```bash
python docs/methods/checks/run_all.py     # ~10 s on CPU, exit 1 on any failure
```

Last run: 2026-09-29, Python 3.12.3, NumPy 2.5.3. **All 31 gradient checks and 4 property checks pass; all 8
negative controls are caught; the six losses that already exist in `course/nn/losses.py`
agree with the formulas below to ≤ 1e-12.** Added 2026-10-12 (A3, §10.6): one more check (GIoU through the
method-4 decoding), a ninth negative control and a seventh cross-check row; all pass, the earlier rows unchanged.

## 0. How the checks work

- float64, central differences $\big(L(x+\epsilon e_i) - L(x-\epsilon e_i)\big)/2\epsilon$ with
  $\epsilon = 10^{-6}$ (two cases use $10^{-4}$, explained in §10.5).
- An entry passes if its relative error $|a - n|/(|a| + |n|) < 10^{-6}$, or if $|a - n|$ is below
  the round-off floor of the difference quotient, $20\,\varepsilon_{\text{mach}}(|L| + 1)/\epsilon$ for
  whole-loss checks (the rule of `course/gradcheck.py`) and $20\,\varepsilon_{\text{mach}}|\ell_j|/\epsilon$ for
  term-by-term checks.
- Losses that are sums of independent terms (per element, or per box) are checked term by
  term: the derivative of entry $i$ is compared with the difference quotient of its own term.
  This is equivalent, since $\partial(\sum_j \ell_j)/\partial x_i = \partial\ell_{j(i)}/\partial x_i$, and it
  keeps the floor proportional to that term, so the relative error stays meaningful for
  confidently classified negatives whose derivative is $10^{-10}$.
- "Zero entries" are entries whose true derivative is zero (both the analytic and the
  numerical value are below the floor), e.g. translating a predicted box that contains the
  ground truth along that axis does not change GIoU (§10.5). Their relative error is undefined;
  they pass on the absolute error, and "max rel. err" is taken over the other entries.
- Kinks (hinge at $ys = 1$, L1 at 0, min/max inside IoU) are avoided by construction: every
  input is at least $10^{-3}$ from a kink, 1000× the step.
- **Negative controls.** Nine plausible wrong gradients (a factor treated as constant, α on
  the wrong class, a missing term, a dropped ½, a 0.1 % scale error, a forgotten dependence) are run through the same
  checker; every one must fail, and `run_all.py` exits 1 if one passes. They all fail
  (table in §12).

Notation: $\sigma(z) = 1/(1+e^{-z})$, $\mathrm{softplus}(z) = \log(1+e^z)$, $[\cdot]$ is 1 if the
condition holds and 0 otherwise.

## 1. Two identities used everywhere

$$\sigma'(z) = \sigma(z)\,(1-\sigma(z)),\qquad 1 - \sigma(z) = \sigma(-z),\qquad \mathrm{softplus}'(z) = \sigma(z),$$
$$\log\sigma(z) = -\mathrm{softplus}(-z),\qquad \log(1-\sigma(z)) = -\mathrm{softplus}(z),$$
$$\frac{d}{dz}\log\sigma(z) = 1 - \sigma(z),\qquad \frac{d}{dz}\log(1-\sigma(z)) = -\sigma(z).$$

Compute $\mathrm{softplus}(z) = \max(z,0) + \log(1 + e^{-|z|})$ and $1 - p$ as $\sigma(-z)$, never as
`1 - p` (for $z = 40$, `1 - p` is 0 in float64 and $\log(1-p)$ is $-\infty$). Every loss below
takes logits, not probabilities, for this reason; no clamping is needed.

## 2. Binary cross-entropy on a logit

Target $t \in [0,1]$, logit $z$, $p = \sigma(z)$:

$$\ell = -t\log p - (1-t)\log(1-p) = t\,\mathrm{softplus}(-z) + (1-t)\,\mathrm{softplus}(z).$$

Differentiate with §1: $\frac{d\ell}{dz} = -t(1-p) + (1-t)p = p - t$.

With a positive-class weight $w_+$ (method 2's class balancing):
$\ell = w_+ t\,\mathrm{softplus}(-z) + (1-t)\,\mathrm{softplus}(z)$, so
$\frac{d\ell}{dz} = p\,(w_+t + 1 - t) - w_+t$. Per-sample weights $c_i$ and a mean over $n$
multiply both by $c_i/n$.

Check: max relative error $1.3\times10^{-9}$ (40 entries, $w_+ = 3$, random weights).

## 3. Softmax cross-entropy

Logits $z \in \mathbb R^K$, class $y$: $p_k = e^{z_k}/\sum_j e^{z_j}$ and
$\ell = -\log p_y = -z_y + \log\sum_j e^{z_j}$. Since $\partial\log\sum_j e^{z_j}/\partial z_k = p_k$,

$$\frac{\partial\ell}{\partial z_k} = p_k - [k = y].$$

Weighted mean over a batch, $L = \sum_n c_n\ell_n / \sum_n c_n$:
$\partial L/\partial z_{nk} = c_n(p_{nk} - [k = y_n])/\sum_m c_m$ (the denominator does not depend
on $z$). With $K = 2$, $p_1 = \sigma(z_1 - z_0)$: the 2-output crop classifier in
`course/tools/bench.py` is the same model as §2 on the logit difference.

Check: $2.5\times10^{-7}$ (40 entries). Negative control "divided by $n$ instead of $\sum c$": caught.

## 4. Focal loss (Lin et al. 2017)

$p = \sigma(z)$, binary target $t$:
$$\ell = \begin{cases} -\alpha(1-p)^\gamma\log p & t = 1\\ -(1-\alpha)\,p^\gamma\log(1-p) & t = 0\end{cases}$$
[Lin 2017, eq. 5 with $p_t = p$ for $t = 1$ and $1 - p$ otherwise, eq. 2]. Derivatives of the
pieces: $\frac{d}{dz}(1-p)^\gamma = -\gamma(1-p)^{\gamma-1}p(1-p) = -\gamma p(1-p)^\gamma$ and
$\frac{d}{dz}p^\gamma = \gamma p^{\gamma-1}p(1-p) = \gamma p^\gamma(1-p)$. Product rule with §1:

$$t = 1:\quad \frac{d\ell}{dz} = -\alpha\left[-\gamma p(1-p)^\gamma\log p + (1-p)^\gamma(1-p)\right] = \alpha(1-p)^\gamma\left(\gamma p\log p - (1-p)\right),$$
$$t = 0:\quad \frac{d\ell}{dz} = -(1-\alpha)\left[\gamma p^\gamma(1-p)\log(1-p) - p^\gamma p\right] = (1-\alpha)\,p^\gamma\left(p - \gamma(1-p)\log(1-p)\right).$$

For $\alpha_t = 1$ this is the paper's own derivative,
$dFL/dx = y(1-p_t)^\gamma(\gamma p_t\log p_t + p_t - 1)$ with $y = \pm1$ [Lin 2017, app. B, eq. 9];
the script compares the two numerically: max difference $8.9\times10^{-16}$.

Settings from the paper: $\gamma = 2$, $\alpha = 0.25$ worked best together (α should drop as γ
grows), and results were robust for $\gamma \in [0.5, 5]$; the loss of an image is the sum over
all anchors divided by the number of anchors assigned to a ground-truth box; the last
classification layer's bias starts at $b = -\log((1-\pi)/\pi)$ with $\pi = 0.01$, without which
training with plain cross-entropy diverged [Lin 2017, §3.3, §4, §5.1].

Check: $5.3\times10^{-10}$ (200 entries, 10 % positives, normalised by $N_{pos}$). Negative control
"α instead of 1 − α on negatives": caught.

## 5. Penalty-reduced focal loss (CornerNet, CenterNet)

Heat-map logits $z_{xy}$, $p = \sigma(z)$, target $Y_{xy} \in [0,1]$ equal to 1 exactly at object
centres and to Gaussian bumps around them; $N$ = number of objects in the image:

$$L = -\frac1N\sum_{xy}\begin{cases}(1-p)^a\log p & Y = 1\\ (1-Y)^b\,p^a\log(1-p) & \text{otherwise}\end{cases}$$

with $a = 2$, $b = 4$ [Law & Deng 2018, eq. 1; Zhou et al. 2019, eq. 1]. The target is a
constant, so the derivation is §4 with $\gamma = a$, $\alpha_t = 1$ and an extra constant factor
$(1-Y)^b$ on the negatives:

$$Y = 1:\ \frac{\partial\ell}{\partial z} = (1-p)^a\left(a\,p\log p - (1-p)\right),\qquad Y < 1:\ \frac{\partial\ell}{\partial z} = (1-Y)^b\,p^a\left(p - a(1-p)\log(1-p)\right),$$

each divided by $N$. At a negative cell where the target bump is $Y = 0.9$ the penalty is
multiplied by $(0.1)^4 = 10^{-4}$. Ignored cells (occ-2 players, ignore regions) are multiplied
by a 0/1 mask $m_{xy}$ in both loss and gradient. Build $Y$ as the element-wise maximum of the
objects' Gaussians [Zhou 2019, §3], and set the centre cell to exactly 1.0 (the "$Y = 1$" branch is
chosen by equality).

Check: $1.8\times10^{-10}$ (768 entries of a 24×32 map, four elliptical bumps, two of them
overlapping); with an ignore mask, same error, 72 masked entries are exact zeros. Negative
control "$(1-p)^a$ and $p^a$ treated as constants": caught.

## 6. Logistic regression (method 2)

Features $x_i \in \mathbb R^d$ (HOG), $t_i \in \{0,1\}$, weights $c_i$ (class balance), score
$z_i = w^\top x_i + b$:

$$L(w,b) = \frac1n\sum_i c_i\left[\mathrm{softplus}(z_i) - t_iz_i\right] + \frac\lambda2\|w\|^2.$$

(With $y = 2t - 1$ this is $\frac1n\sum c_i\log(1+e^{-y_iz_i})$.) By §2 and the chain rule
$\partial z_i/\partial w = x_i$:

$$\nabla_wL = \frac1n\sum_i c_i(\sigma(z_i) - t_i)\,x_i + \lambda w,\qquad \frac{\partial L}{\partial b} = \frac1n\sum_i c_i(\sigma(z_i) - t_i).$$

Second derivatives, with $\tilde x_i = (x_i, 1)$ and $s_i = \sigma(z_i)$:
$\nabla^2L = \frac1n\sum_i c_is_i(1-s_i)\tilde x_i\tilde x_i^\top + \lambda\,\mathrm{diag}(1,\dots,1,0)$,
positive definite in $w$ for $\lambda > 0$, so $L$ is convex with a unique $w$. Newton / IRLS:
$\theta \leftarrow \theta - (\nabla^2L)^{-1}\nabla L$. For HOG, $d = 3781$: the Hessian has
$1.4\times10^7$ entries (57 MB in float32), feasible; forming it costs $nd^2$ flops per step, so
for large $n$ use mini-batch SGD or Adam from `course/optim.py` instead.

**Prior correction when negatives are subsampled.** If every positive is kept and each negative
with probability $q$, Bayes' rule gives training-set odds $P_s(1|x)/P_s(0|x) = \frac{1}{q}\cdot
P(1|x)/P(0|x)$, so the fitted logit is too high by $\log(1/q)$: use $z - \log(1/q)$ when a
calibrated probability is needed (e.g. to add a geometry log-prior, m2 §6). Ranking, hence
AP, is unaffected.

Checks: gradient $7.9\times10^{-9}$; every row of the Hessian checked as the gradient of
$\partial L/\partial\theta_j$: $3.1\times10^{-8}$ (100 entries). Negative control "λw missing": caught.

## 7. Hinge, squared hinge and the linear SVM (method 2)

$y \in \{-1,+1\}$, score $s$:
$$\ell_1(s) = \max(0, 1 - ys),\qquad \frac{d\ell_1}{ds} = -y\,[ys < 1]\quad(\text{subgradient; any value between } 0 \text{ and } -y \text{ at } ys = 1).$$
$$\ell_2(s) = \max(0, 1 - ys)^2,\qquad \frac{d\ell_2}{ds} = -2y\max(0, 1 - ys)\quad(\text{differentiable everywhere}).$$

Primal SVM with $z_i = w^\top x_i + b$:
$$F(w,b) = \frac\lambda2\|w\|^2 + \frac1n\sum_i\max(0, 1 - y_iz_i),$$
$$\partial_wF \ni \lambda w - \frac1n\sum_{i: y_iz_i < 1}y_ix_i,\qquad \partial_bF \ni -\frac1n\sum_{i:y_iz_i<1}y_i.$$

Relation to the usual $\min \frac12\|w\|^2 + C\sum_i\xi_i$: divide by $nC$, so $\lambda = 1/(nC)$.
Dalal & Triggs used $C = 0.01$ (SVMLight) [Dalal 2005, §6.6]; before hard examples their $n$ was
2,478 positives (with reflections) + 12,180 negatives ≈ $1.5\times10^4$ [§4], i.e. $\lambda \approx 7\times10^{-3}$.

Pegasos [Shalev-Shwartz 2011, Fig. 2, eq. 8]: start at $w_1 = 0$; at step $t$ draw a mini-batch
$A_t$ of $k$ examples, $A_t^+ = \{i \in A_t: y_iw_t^\top x_i < 1\}$, $\eta_t = 1/(\lambda t)$,

$$w_{t+1} = (1 - \eta_t\lambda)\,w_t + \frac{\eta_t}{k}\sum_{i\in A_t^+}y_ix_i,$$

which is $w_t - \eta_t\nabla_t$ with $\nabla_t = \lambda w_t - \frac1k\sum_{A_t^+}y_ix_i$, the subgradient
above on the mini-batch. Optional projection onto $\|w\| \le 1/\sqrt\lambda$; the authors saw
no major difference with or without it. They analyse the objective without a bias; an
unregularised bias learned alongside $w$ loses the strong convexity and the proven rate
drops to $O(1/\sqrt T)$, a constant feature penalises $b$ too [Shalev-Shwartz 2011, §6]. For us: a
constant feature is the simplest, and $b$ can be re-fitted at the end by a 1-D search.

The squared hinge makes $F$ smooth ($\nabla F$ continuous), so plain SGD/Adam and a gradient
check work without special care.

Checks: primal hinge $1.3\times10^{-8}$ (42 of 60 margins active), squared hinge
$1.0\times10^{-9}$; per-score hinge $2.6\times10^{-10}$ and squared hinge $1.9\times10^{-10}$ (19 inactive
entries have derivative exactly 0).

## 8. Smooth L1 (Fast R-CNN) and Huber

Residual $d = p - t$:
$$\ell_\beta(d) = \begin{cases}\tfrac12 d^2/\beta & |d| < \beta\\ |d| - \tfrac12\beta & \text{otherwise}\end{cases},\qquad \frac{d\ell_\beta}{dp} = \begin{cases}d/\beta & |d| < \beta\\ \mathrm{sign}(d) & \text{otherwise.}\end{cases}$$

$\beta = 1$ is Fast R-CNN's eq. 3 ($0.5x^2$ if $|x| < 1$, $|x| - 0.5$ otherwise), used on
regression targets normalised to zero mean and unit variance, with loss weight $\lambda = 1$
[Girshick 2015, §2.3]. The derivative is continuous at $|d| = \beta$ (both sides equal 1). It
is the Huber function divided by $\beta$: $\ell_\beta = \mathrm{Huber}_\beta/\beta$ with
$\mathrm{Huber}_k(d) = d^2/2$ ($|d| \le k$), $k|d| - k^2/2$ otherwise (the same function the prior
fit uses, geometry §a.4).

Checks: $\beta = 1$: $1.0\times10^{-10}$; $\beta = 0.1$: $4.4\times10^{-11}$.

## 9. Size targets relative to the prior

**L1 on a log-ratio.** The size head outputs $\hat s$, decoded as $\hat h = h_a e^{\hat s}$
($h_a$ = prior height at the anchor, a constant). Target $s^* = \log(h/h_a)$:

$$\ell = |\hat s - s^*| = |\log(\hat h/h)|,\qquad \frac{d\ell}{d\hat s} = \mathrm{sign}(\hat s - s^*).$$

The prior cancels in the value; it changes what the head must output (geometry §b). If the
head outputs pixels $\hat h$ and the loss is taken in log space,
$d\ell/d\hat h = \mathrm{sign}(\log\hat h - \log h)/\hat h$: the $1/\hat h$ makes errors relative.
CenterNet instead uses L1 on raw pixel sizes with weight 0.1 ([m4 §2](m4_single_shot.md)).

**Heteroscedastic Laplace NLL** (uncertainty $b = e^u$ predicted per box, for occluded
players, geometry §d): $\ell = |r|e^{-u} + u$ (+ const), $r = \hat s - s^*$:

$$\frac{\partial\ell}{\partial\hat s} = \mathrm{sign}(r)\,e^{-u},\qquad \frac{\partial\ell}{\partial u} = 1 - |r|\,e^{-u}\ (= 0 \text{ at } e^u = |r|).$$

**Gaussian form** [Kendall 2017, eq. 8], $u = \log\sigma^2$: $\ell = \tfrac12e^{-u}r^2 + \tfrac12u$,
$\partial\ell/\partial\hat s = e^{-u}r$, $\partial\ell/\partial u = \tfrac12 - \tfrac12e^{-u}r^2$.

Checks: log-ratio L1 $1.4\times10^{-11}$; pixel output $4.1\times10^{-8}$; Laplace $1.8\times10^{-11}$ ($\hat s$),
$2.8\times10^{-9}$ ($u$); Gaussian $4.6\times10^{-10}$ ($\hat s$), $2.7\times10^{-10}$ ($u$). Negative control
"$e^{-u}$ missing": caught.

## 10. IoU-type losses

### 10.1 The pieces

Prediction $B = (x_1, y_1, x_2, y_2)$ with $w = x_2 - x_1$, $h = y_2 - y_1$; ground truth
$\bar B = (\bar x_1, \bar y_1, \bar x_2, \bar y_2)$ with area $\bar A$.

$$i_w = \min(x_2,\bar x_2) - \max(x_1,\bar x_1),\quad i_h = \min(y_2,\bar y_2) - \max(y_1,\bar y_1),\quad I = [i_w]_+[i_h]_+,$$
$$U = wh + \bar A - I,\qquad c_w = \max(x_2,\bar x_2) - \min(x_1,\bar x_1),\quad c_h = \max(y_2,\bar y_2) - \min(y_1,\bar y_1),\quad C = c_wc_h.$$

Away from ties, $\partial\min(x_2,\bar x_2)/\partial x_2 = [x_2 < \bar x_2]$ and so on, which gives

| | $\partial/\partial x_1$ | $\partial/\partial y_1$ | $\partial/\partial x_2$ | $\partial/\partial y_2$ |
|---|---|---|---|---|
| $I$ | $-[i_h]_+[i_w>0][x_1>\bar x_1]$ | $-[i_w]_+[i_h>0][y_1>\bar y_1]$ | $[i_h]_+[i_w>0][x_2<\bar x_2]$ | $[i_w]_+[i_h>0][y_2<\bar y_2]$ |
| $wh$ | $-h$ | $-w$ | $h$ | $w$ |
| $U$ | $\partial(wh) - \partial I$ | | | |
| $C$ | $-c_h[x_1<\bar x_1]$ | $-c_w[y_1<\bar y_1]$ | $c_h[x_2>\bar x_2]$ | $c_w[y_2>\bar y_2]$ |

### 10.2 The losses

| loss | definition | gradient w.r.t. a coordinate |
|---|---|---|
| IoU | $1 - I/U$ | $-(U\partial I - I\partial U)/U^2$ |
| −ln IoU (UnitBox) | $-\log I + \log U$ | $-\partial I/I + \partial U/U$ |
| GIoU | $1 - \mathrm{IoU} + (C - U)/C = 2 - I/U - U/C$ | $-(U\partial I - I\partial U)/U^2 - (C\partial U - U\partial C)/C^2$ |
| DIoU | $1 - I/U + \rho^2/c^2$ | $-(U\partial I - I\partial U)/U^2 + (c^2\partial\rho^2 - \rho^2\partial c^2)/c^4$ |

GIoU is Rezatofighi et al.'s Algorithm 2 ($\mathrm{GIoU} = \mathrm{IoU} - (A^c - U)/A^c$,
$L_{GIoU} = 1 - \mathrm{GIoU}$, bounded in $[0, 2]$) [Rezatofighi 2019, §3 and §3.1]. For DIoU, $\rho$ is the
distance between the box centres and $c$ the diagonal of the smallest enclosing box
[Zheng 2020, eqs. 6–7]; $\rho^2 = (x_c - \bar x_c)^2 + (y_c - \bar y_c)^2$ with $x_c = (x_1 + x_2)/2$, so
$\partial\rho^2/\partial x_1 = \partial\rho^2/\partial x_2 = x_c - \bar x_c$ (same for $y$), and $c^2 = c_w^2 + c_h^2$,
so $\partial c^2/\partial x_1 = -2c_w[x_1 < \bar x_1]$, $\partial c^2/\partial x_2 = 2c_w[x_2 > \bar x_2]$ (same for $y$ with
$c_h$).

### 10.3 Distance form (UnitBox, FCOS)

A location inside the ground truth predicts distances $(t, b, l, r) > 0$ to the four sides:
$X = (t+b)(l+r)$, $I_h = \min(t,\bar t) + \min(b,\bar b)$, $I_w = \min(l,\bar l) + \min(r,\bar r)$,
$I = I_hI_w$, $U = X + \bar X - I$, $L = -\ln(I/U)$ [Yu 2016, Algorithm 1]. With
$\partial X/\partial t = \partial X/\partial b = l + r$, $\partial X/\partial l = \partial X/\partial r = t + b$,
$\partial I/\partial t = I_w[t < \bar t]$, $\partial I/\partial b = I_w[b < \bar b]$, $\partial I/\partial l = I_h[l < \bar l]$,
$\partial I/\partial r = I_h[r < \bar r]$:

$$\frac{\partial L}{\partial x} = -\frac{\partial_xI}{I} + \frac{\partial_xX - \partial_xI}{U} = \frac{1}{U}\partial_xX - \frac{U + I}{UI}\partial_xI,$$

which is UnitBox's eq. 7 [Yu 2016, §2.3]; the check implements eq. 7 literally. Both boxes
contain the location, so $I > 0$ always and $-\ln\mathrm{IoU}$ is finite at every positive
location. FCOS makes the distances positive with $\exp$ on the regression output (later
$\exp(s_ix)$ with a trainable scalar per pyramid level) [Tian 2019, §3.1–3.2]: with
$t = e^{z}$, $\partial L/\partial z = t\,\partial L/\partial t$.

### 10.4 Through the box decodings

R-CNN decoding [Girshick 2014, app. C, eqs. 1–4]: $\hat G_x = P_wd_x + P_x$, $\hat G_y = P_hd_y + P_y$,
$\hat G_w = P_we^{d_w}$, $\hat G_h = P_he^{d_h}$, corners $\hat x_{1,2} = \hat G_x \mp \hat G_w/2$ (same in $y$).
So $\partial\hat x_1/\partial d_x = \partial\hat x_2/\partial d_x = P_w$ and $\partial\hat x_{1,2}/\partial d_w = \mp\hat G_w/2$:

$$\frac{\partial L}{\partial d_x} = P_w(L_{x_1} + L_{x_2}),\quad \frac{\partial L}{\partial d_w} = \frac{\hat G_w}{2}(L_{x_2} - L_{x_1}),\quad \frac{\partial L}{\partial d_y} = P_h(L_{y_1} + L_{y_2}),\quad \frac{\partial L}{\partial d_h} = \frac{\hat G_h}{2}(L_{y_2} - L_{y_1}).$$

Geometry-anchored decoding (geometry §b.1): $\hat x_{1,2} = x_a + w_ad_x \mp \hat w/2$,
$\hat y_1 = y_a + h_ad_y - \hat h$, $\hat y_2 = y_a + h_ad_y$, $\hat h = h_ae^{d_h}$, $\hat w = \kappa\hat he^{d_r}$
(so $\partial\hat w/\partial d_h = \partial\hat w/\partial d_r = \hat w$):

$$\frac{\partial L}{\partial d_x} = w_a(L_{x_1} + L_{x_2}),\quad \frac{\partial L}{\partial d_y} = h_a(L_{y_1} + L_{y_2}),\quad \frac{\partial L}{\partial d_h} = -\hat hL_{y_1} + \frac{\hat w}{2}(L_{x_2} - L_{x_1}),\quad \frac{\partial L}{\partial d_r} = \frac{\hat w}{2}(L_{x_2} - L_{x_1}).$$

### 10.5 Two properties the checks exposed

- **No centre gradient under containment.** If one box contains the other along $x$
  ($x_1 < \bar x_1$ and $x_2 > \bar x_2$, or the reverse), then $I$, $U$ and $C$ do not change when
  the box slides in $x$, and $L_{x_1} + L_{x_2} = 0$ exactly for IoU and GIoU: only the size
  terms move. This is why 41 (R-CNN) and 58 (geometry) of the 240 checked entries are exact
  zeros. It is common for tall, thin players (the predicted box is often a bit wider than
  the ground truth). Zheng et al. point out that GIoU "almost degrades to IoU loss" when
  the boxes include each other [Zheng 2020, §"Analysis to IoU and GIoU losses"]; DIoU's
  $\rho^2/c^2$ restores a centre gradient $2(x_c - \bar x_c)/c^2$ (under containment the $\partial c^2$
  terms cancel). Practical rule: use IoU-type losses together with an L1 term on the centre
  offset, or use DIoU.
- **IoU loss is flat for disjoint boxes**: $I = 0$ and $\partial I = 0$, so the gradient is exactly 0
  (checked: all 240 entries 0). GIoU and DIoU are not flat there.

The disjoint-box GIoU and DIoU checks use $\epsilon = 10^{-4}$: with the boxes more than 70 px
apart the loss term is ≈ 2 and the derivatives are $10^{-5}$–$10^{-3}$, so at $\epsilon = 10^{-6}$ the
difference quotient is round-off limited (an earlier run of the same GIoU check gave a max relative
error of $2.9\times10^{-6}$, with absolute error $1.0\times10^{-10}$, far below the floor of $8.9\times10^{-9}$);
the kinks are > 70 px away, so the larger step is safe and brings the error to $7.9\times10^{-8}$.

Checks (max relative error, 240 entries each unless noted): IoU $1.1\times10^{-8}$, −ln IoU
$8.1\times10^{-9}$, GIoU $1.0\times10^{-8}$ (overlapping) and $7.9\times10^{-8}$ (disjoint), DIoU $9.3\times10^{-9}$ and
$1.1\times10^{-9}$, UnitBox eq. 7 $6.8\times10^{-9}$ (200), FCOS exp form $1.3\times10^{-9}$ (200), GIoU through
R-CNN decoding $7.8\times10^{-9}$, through geometry decoding $2.5\times10^{-8}$. Negative controls "enclosing
area derivative missing" and "½ dropped in the size chain rule": caught.

### 10.6 Through the method-4 (CenterNet) decoding (A3)

Method 4 decodes $v = (d_x, d_y, t_h, t_r)$ at the centre cell $(i, j)$ as $c_x = (i + d_x)R$,
$c_y = (j + d_y)R$, $h = He^{t_h}$, $w = \kappa he^{t_r}$, corners $c_x \mp w/2$, $c_y \mp h/2$
([decode.py](../../course/centernet/decode.py); $R = 4$, $H = 48$, $\kappa = 0.43$). The box is centred in
$y$ (unlike the geometry decoding of §10.4, whose box hangs from the foot point), and $w$ depends on $t_h$ too.
With $L_c = \partial\ell/\partial c$ from §10.2:

$$\frac{\partial\ell}{\partial d_x} = R(L_{x_1} + L_{x_2}),\quad \frac{\partial\ell}{\partial d_y} = R(L_{y_1} + L_{y_2}),\quad \frac{\partial\ell}{\partial t_r} = \frac w2(L_{x_2} - L_{x_1}),\quad \frac{\partial\ell}{\partial t_h} = \frac h2(L_{y_2} - L_{y_1}) + \frac w2(L_{x_2} - L_{x_1}).$$

$t_h$ reaches the loss along two paths (through $h$ and through $w$). Step-by-step derivation, the subgradient at
min/max ties and the checks: [giou_decoded.md](giou_decoded.md). The full checks live in the course's own tests
(`course/tests/test_gradcheck_giou.py`); `checks/` holds a self-contained copy (`check_iou.py`, 60 pairs, 240
entries, max rel. err 6.9e-09; negative control 9; cross-check against `giou.py` 3.3e-11 / 3.2e-12, §12). Tests: float64, 4 box regimes × 3 seeds × 3 sizes, every
entry: max relative error over non-zero entries 2.5e-08; the negative controls "$w$ without its $t_r$
dependence", "$t_h$ only through $h$", "$R$ dropped" and "½ dropped": caught (measured 12 Oct 2026).

## 11. The per-camera prior fit

Derived in geometry_regression.md §a.4–a.5 (not in this repo): Huber loss on
$\log h - \log(\beta^\top\phi)$ with gradient $-\sum_i\psi_k(r_i)\phi_i/m_i$, solved by Gauss–Newton
IRLS; and the empirical-Bayes MAP fit of $\log h = g^\top\phi$ with gradient
$-\sum_i\psi_k(r_i)\phi_i/\sigma^2 + P(g - \mu)$. Checks: $8.1\times10^{-8}$ and $5.1\times10^{-10}$; both iterations stop
where the gradient vanishes ($1.6\times10^{-15}$ relative, $1.8\times10^{-11}$ absolute).

## 12. Full table (from `checks/results.md`)

| loss | w.r.t. | entries | max rel. err (non-zero entries) | max abs. err | round-off floor | zero entries | pass |
|---|---|---|---|---|---|---|---|
| sigmoid BCE (pos_weight 3, weights) | logits | 40 | 1.3e-09 | 3.4e-11 | 1.3e-09 | 0 | yes |
| softmax CE (weighted mean) | logits | 40 | 2.5e-07 | 1.4e-10 | 5.1e-09 | 0 | yes |
| focal, α = 0.25, γ = 2, / N_pos | logits | 200 | 5.3e-10 | 3.4e-11 | 1.3e-09 | 0 | yes |
| (focal vs Lin et al. eq. 9, max abs diff) | – | 200 | – | 8.9e-16 | – | – | yes |
| penalty-reduced focal (a = 2, b = 4), / N | logits | 768 | 1.8e-10 | 1.0e-10 | 3.5e-09 | 0 | yes |
| penalty-reduced focal with ignore mask | logits | 768 | 1.8e-10 | 1.0e-10 | 3.5e-09 | 72 | yes |
| logistic regression + L2 (class-weighted) | (w, b) | 10 | 7.9e-09 | 1.2e-10 | 9.4e-09 | 0 | yes |
| logistic regression Hessian | rows of H | 100 | 3.1e-08 | 4.5e-11 | 4.7e-09 | 0 | yes |
| linear SVM, hinge (42/60 active) | (w, b) | 10 | 1.3e-08 | 3.3e-10 | 1.2e-08 | 0 | yes |
| linear SVM, squared hinge | (w, b) | 10 | 1.0e-09 | 5.5e-10 | 3.1e-08 | 0 | yes |
| hinge max(0, 1 − ys) | score | 80 | 2.6e-10 | 6.6e-12 | 3.4e-10 | 19 | yes |
| squared hinge | score | 80 | 1.9e-10 | 2.5e-11 | 2.1e-09 | 19 | yes |
| smooth L1, β = 1 | prediction | 60 | 1.0e-10 | 3.4e-12 | 2.2e-10 | 0 | yes |
| smooth L1, β = 0.1 | prediction | 60 | 4.4e-11 | 1.4e-12 | 3.8e-11 | 0 | yes |
| L1 on log(h / h_prior) | size output | 50 | 1.4e-11 | 5.5e-13 | 2.6e-11 | 0 | yes |
| L1 on log h, head outputs pixels | h (px) | 50 | 4.1e-08 | 8.4e-12 | 2.6e-11 | 0 | yes |
| Laplace NLL | size output | 50 | 1.8e-11 | 1.3e-11 | 2.2e-10 | 0 | yes |
| Laplace NLL | u = log b | 50 | 2.8e-09 | 2.5e-11 | 2.2e-10 | 0 | yes |
| Gaussian NLL (Kendall & Gal eq. 8) | size output | 50 | 4.6e-10 | 4.3e-12 | 1.4e-10 | 0 | yes |
| Gaussian NLL (Kendall & Gal eq. 8) | u = log σ² | 50 | 2.7e-10 | 3.2e-12 | 1.4e-10 | 0 | yes |
| 1 − IoU (overlapping) | corners | 240 | 1.1e-08 | 5.9e-10 | 2.5e-09 | 0 | yes |
| −ln IoU (overlapping) | corners | 240 | 8.1e-09 | 8.0e-10 | 3.7e-09 | 0 | yes |
| GIoU (overlapping) | corners | 240 | 1.0e-08 | 6.9e-10 | 2.6e-09 | 0 | yes |
| GIoU (disjoint, ε = 1e-4) | corners | 240 | 7.9e-08 | 1.2e-12 | 8.9e-11 | 0 | yes |
| DIoU (overlapping) | corners | 240 | 9.3e-09 | 6.1e-10 | 2.6e-09 | 0 | yes |
| DIoU (disjoint, ε = 1e-4) | corners | 240 | 1.1e-09 | 3.1e-12 | 8.6e-11 | 0 | yes |
| (1 − IoU on disjoint pairs: gradient exactly 0) | – | 240 | – | 0 | – | – | yes |
| −ln IoU, UnitBox eq. 7 | distances | 200 | 6.8e-09 | 3.1e-10 | 4.6e-09 | 0 | yes |
| −ln IoU, FCOS exp(z) distances | raw outputs | 200 | 1.3e-09 | 3.5e-10 | 4.6e-09 | 0 | yes |
| GIoU through R-CNN decoding | (dx, dy, dw, dh) | 240 | 7.8e-09 | 1.9e-09 | 6.2e-09 | 41 | yes |
| GIoU through geometry decoding | (dx, dy, dh, dr) | 240 | 2.5e-08 | 1.5e-09 | 5.4e-09 | 58 | yes |
| GIoU through method-4 cell decoding (A3, §10.6) | (dx, dy, t_h, t_r) | 240 | 6.9e-09 | 1.2e-09 | 4.1e-09 | 55 | yes |
| robust MAP prior objective (log family) | coefficients | 6 | 5.1e-10 | 9.6e-08 | 9.5e-07 | 0 | yes |
| (IRLS fixed point, max abs gradient) | – | 6 | – | 1.8e-11 | – | – | yes |
| robust prior objective (h-linear family) | coefficients | 6 | 8.1e-08 | 1.7e-08 | 8.5e-07 | 0 | yes |
| (Gauss–Newton fixed point, gradient relative to start) | – | 6 | – | 1.6e-15 | – | – | yes |

Negative controls (all must fail):

| deliberately wrong gradient | max rel. err | caught |
|---|---|---|
| PR focal: $(1-p)^a$ and $p^a$ treated as constants | 5.0e-01 | yes |
| focal: α instead of 1 − α on negatives | 5.0e-01 | yes |
| softmax CE: weighted loss divided by n, not Σw | 9.1e-02 | yes |
| logistic regression: λw missing | 8.1e-01 | yes |
| GIoU: derivative of the enclosing area missing | 1.0e+00 | yes |
| R-CNN decoding: factor ½ of the size chain rule dropped | 3.3e-01 | yes |
| Laplace NLL: $e^{-u}$ missing in d/dŝ | 9.0e-01 | yes |
| BCE: gradient scaled by 1.001 | 5.0e-04 | yes |
| method-4 decoding: $w$ without its $t_r$ dependence (A3) | 1.0e+00 | yes |

Agreement with the existing course implementations (`checks/cross_check_course.py`, random
inputs, max absolute difference of value / gradient): softmax CE 2.2e-16 / 4.2e-17, sigmoid
BCE 8.9e-16 / 0, focal 0 / 1.8e-16, smooth L1 2.2e-16 / 0, hinge 0 / 0, GIoU 8.3e-13 / 1.9e-14
(the course version adds 1e-9 to $U$ and $C$), GIoU through the method-4 decoding against
`course/centernet/giou.py` 3.3e-11 / 3.2e-12.

Not yet in `course/nn/losses.py`, needed by methods 2–4: penalty-reduced focal, squared
hinge, the logistic-regression objective (trivial from BCE), IoU / −ln IoU / DIoU, the
distance-form IoU, L1 on log-ratios, the Laplace NLL, and the two decodings' chain rules.
When they are ported, the course's own `tests/test_gradcheck_losses.py` should check them
again inside `course/`.

## References

- [Lin 2017] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection", ICCV 2017. arXiv:1708.02002, https://arxiv.org/abs/1708.02002
- [Law & Deng 2018] H. Law, J. Deng, "CornerNet: Detecting Objects as Paired Keypoints", ECCV 2018. arXiv:1808.01244, https://arxiv.org/abs/1808.01244
- [Zhou 2019] X. Zhou, D. Wang, P. Krähenbühl, "Objects as Points", 2019. arXiv:1904.07850, https://arxiv.org/abs/1904.07850
- [Dalal 2005] N. Dalal, B. Triggs, "Histograms of Oriented Gradients for Human Detection", CVPR 2005. No arXiv version. Author copy: https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf
- [Shalev-Shwartz 2011] S. Shalev-Shwartz, Y. Singer, N. Srebro, A. Cotter, "Pegasos: Primal Estimated sub-GrAdient SOlver for SVM", Mathematical Programming 127(1), 2011 (first version ICML 2007). No arXiv version. Author copy: https://home.ttic.edu/~nati/Publications/PegasosMPB.pdf
- [Girshick 2014] R. Girshick et al., R-CNN, CVPR 2014. arXiv:1311.2524, https://arxiv.org/abs/1311.2524 (the arXiv version is the extended paper; appendix letters refer to it)
- [Girshick 2015] R. Girshick, "Fast R-CNN", ICCV 2015. arXiv:1504.08083, https://arxiv.org/abs/1504.08083
- [Kendall 2017] A. Kendall, Y. Gal, "What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?", NIPS 2017. arXiv:1703.04977, https://arxiv.org/abs/1703.04977
- [Rezatofighi 2019] H. Rezatofighi et al., "Generalized Intersection over Union", CVPR 2019. arXiv:1902.09630, https://arxiv.org/abs/1902.09630
- [Zheng 2020] Z. Zheng et al., "Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression", AAAI 2020. arXiv:1911.08287, https://arxiv.org/abs/1911.08287
- [Yu 2016] J. Yu, Y. Jiang, Z. Wang, Z. Cao, T. Huang, "UnitBox: An Advanced Object Detection Network", ACM MM 2016. arXiv:1608.01471, https://arxiv.org/abs/1608.01471
- [Tian 2019] Z. Tian, C. Shen, H. Chen, T. He, "FCOS: Fully Convolutional One-Stage Object Detection", ICCV 2019. arXiv:1904.01355 (v5), https://arxiv.org/abs/1904.01355
