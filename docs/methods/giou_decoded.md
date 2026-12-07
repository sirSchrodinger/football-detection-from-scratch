# GIoU on the decoded method-4 box: the decoding's Jacobian by hand (A3)

**Summary**
- **What.** Method 4 learns its box with two L1 terms: on the centre offset $(d_x, d_y)$ and on the log sizes
  $(t_h, t_r)$. A3 adds a third term on the **box itself**: decode the four numbers into the box that inference
  reports, and penalise $1 - \mathrm{GIoU}$ between that box and the ground truth. It is added, not swapped in:
  the two L1 terms stay (§6 says why).
- **What is new.** GIoU and its gradient with respect to the box corners are already in `course/nn/losses.py`
  and derived in [gradients.md §10.1–10.2](gradients.md). New here is only the step from the corners back to the
  network's four outputs: the Jacobian of the decoding. The one trap is $t_h$: it reaches the loss along **two
  paths**, through the height $h$ and through the width $w = \kappa h e^{t_r}$.
- **Switch.** `train_centernet --giou λ` (default 0). With 0 nothing runs and the loss, every step and every
  checkpoint are those of the code before A3, byte for byte (§8).
- **Expected effect.** Small: Rezatofighi et al. report AP75 +0.008 on COCO for Faster R-CNN (Tables 5 and 7).
  That is far below what our val-50 can resolve, so the experiment will most likely be "not distinguishable".
  The value of this item is the derivation, see [docs/prereg/A3-giou-egitim.md](../prereg/A3-giou-egitim.md).

Code: `course/centernet/giou.py` (decoding, Jacobian, the loss on cells), `course/centernet/loss.py` (`L_giou`,
weight `"giou"`), `course/tools/train_centernet.py` (`--giou`), `course/tools/recipe_check.py` (a run without the
flag counts as `--giou 0`). Tests: `course/tests/test_gradcheck_giou.py`.

## 1. Definition

At a trained player's centre cell $(i, j)$ (column, row of the stride-$R$ output, $R = 4$) the network outputs
four numbers, channels 1–4 of [model.py](../../course/centernet/model.py):

$$v = (d_x,\ d_y,\ t_h,\ t_r).$$

The targets at the same cell ([targets.py](../../course/centernet/targets.py)) are the same four quantities for
the labelled box: $\bar d_x = \bar c_x/R - i$, $\bar d_y = \bar c_y/R - j$, $\bar t_h = \log(\bar h/H)$,
$\bar t_r = \log(\bar w/(\kappa\bar h))$, with the constants $H = 48$ px (`H_ANCHOR`) and $\kappa = 0.43$
(`KAPPA`).

The loss over a batch, with $k$ running over the trained players (the same cells, weights $\omega_k$ and
normaliser as the size term: $\omega_k = 1$, or 0.5 for a mostly hidden player; $N = \max(1, \sum_k\omega_k)$):

$$L_{\text{giou}} = \frac{1}{N}\sum_k \omega_k\,\big(1 - \mathrm{GIoU}(B(v_k), B(\bar v_k))\big),
\qquad L = L_{\text{before}} + \lambda L_{\text{giou}}.$$

## 2. Forward: the decoding

$B(v)$ is exactly what inference does with a peak ([decode.py](../../course/centernet/decode.py); the test
`test_decoding_is_inferences` compares the two to $10^{-9}$ px):

$$h = H e^{t_h},\qquad w = \kappa h e^{t_r} = \kappa H e^{t_h} e^{t_r},\qquad
c_x = (i + d_x)R,\qquad c_y = (j + d_y)R,$$

$$B = (x_1, y_1, x_2, y_2) = \big(c_x - \tfrac w2,\ c_y - \tfrac h2,\ c_x + \tfrac w2,\ c_y + \tfrac h2\big)
\quad\text{(input pixels).}$$

The ground-truth box is the same decoding of the targets, $\bar B = B(\bar v)$, so no new target is stored: from
$\bar t_h$ and $\bar t_r$ the decoding gives back $\bar h$ and
$\kappa H e^{\log(\bar h/H)} e^{\log(\bar w/(\kappa\bar h))} = \bar w$ (test
`test_targets_decode_to_their_boxes`: $\le 10^{-4}$ px, the float32 targets). Then
$\mathrm{GIoU} = I/U - (C - U)/C$ with the intersection $I$, union $U$ and enclosing area $C$ of
[gradients.md §10.1](gradients.md).

## 3. Backward

Write $L_{x_1} = \partial\ell/\partial x_1$ and so on for one player's term $\ell = 1 - \mathrm{GIoU}$.
These four numbers come from [gradients.md §10.2](gradients.md) (`giou_loss` returns them). What remains is the
chain rule

$$\frac{\partial\ell}{\partial v_a} = \sum_{c\in\{x_1, y_1, x_2, y_2\}} L_c\,\frac{\partial c}{\partial v_a}.$$

**Step 1: the intermediate derivatives.** From §2:

| | $\partial/\partial d_x$ | $\partial/\partial d_y$ | $\partial/\partial t_h$ | $\partial/\partial t_r$ |
|---|---|---|---|---|
| $c_x$ | $R$ | 0 | 0 | 0 |
| $c_y$ | 0 | $R$ | 0 | 0 |
| $h$ | 0 | 0 | $h$ | 0 |
| $w$ | 0 | 0 | $w$ | $w$ |

The last two rows are the exponentials: $\partial(He^{t_h})/\partial t_h = He^{t_h} = h$, and $w$ contains
both $e^{t_h}$ and $e^{t_r}$, so its derivative is $w$ itself with respect to **each** of them.

**Step 2: the Jacobian of the corners.** With $x_{1,2} = c_x \mp w/2$ and $y_{1,2} = c_y \mp h/2$:

$$J = \frac{\partial(x_1, y_1, x_2, y_2)}{\partial(d_x, d_y, t_h, t_r)} =
\begin{pmatrix}
R & 0 & -w/2 & -w/2\\
0 & R & -h/2 & 0\\
R & 0 & w/2 & w/2\\
0 & R & h/2 & 0
\end{pmatrix}.$$

(test `test_jacobian_by_hand_at_one_point` builds $J$ column by column from the code and compares it with this
matrix.)

**Step 3: the gradient** is $J^\top$ times $(L_{x_1}, L_{y_1}, L_{x_2}, L_{y_2})$:

$$\boxed{\begin{aligned}
\frac{\partial\ell}{\partial d_x} &= R\,(L_{x_1} + L_{x_2}), &
\frac{\partial\ell}{\partial d_y} &= R\,(L_{y_1} + L_{y_2}),\\
\frac{\partial\ell}{\partial t_r} &= \frac w2\,(L_{x_2} - L_{x_1}), &
\frac{\partial\ell}{\partial t_h} &= \underbrace{\frac h2\,(L_{y_2} - L_{y_1})}_{\text{through } h}
 + \underbrace{\frac w2\,(L_{x_2} - L_{x_1})}_{\text{through } w}.
\end{aligned}}$$

Reading it: moving the centre moves both edges of an axis the same way, so their derivatives add; growing the
box moves them apart, so they subtract. $t_r$ only changes the width. $t_h$ changes the height **and**, because
the width is defined relative to the height, the width too; forgetting that second path is the classic mistake
(it is negative control 2 in §7). In code (`decode_vjp`): `d_tr = w/2 (lx2 - lx1)`, `d_th = h/2 (ly2 - ly1) + d_tr`.

For the whole batch each player's four derivatives are multiplied by $\lambda\omega_k/N$ and added into
`dout[b, 1:5, j, i]` with an accumulating scatter (two players on one cell both count, as for the L1 terms).

## 4. Dimensions

| quantity | shape | unit |
|---|---|---|
| network output `out` | $(N_b, 15, H/R, W/R)$ | channels 1–4 used here |
| $v$, $\bar v$ (gathered at the cells) | $(n, 4)$ | cells, cells, log, log |
| cells $(b, j, i)$, weights $\omega$ | $(n,)$ each | integer / – |
| $B$, $\bar B$ | $(n, 4)$ | input pixels |
| $L_c$ from `giou_loss` | $(n, 4)$ | 1/px |
| $\partial\ell/\partial v$ | $(n, 4)$ | per cell / per log unit |

$n$ is the number of trained players in the batch.

## 5. Kinks: which subgradient

$I$, $U$ and $C$ contain $\min$, $\max$ and $[\cdot]_+$, so $\ell$ has kinks where an edge of $B$ equals the
same edge of $\bar B$, or where an intersection side $i_w$ or $i_h$ is exactly 0. `giou_loss` uses strict
comparisons, $[x_1 > \bar x_1]$, $[x_2 < \bar x_2]$, $[i_w > 0]$, … At a tie every bracket is 0: the
$\min$/$\max$ is taken to follow the **ground truth**, and the prediction gets no derivative through it.

Is that a valid choice? Take a tie $x_1 = \bar x_1$ with the boxes overlapping. Moving $x_1$ right shrinks the
intersection ($\partial I = -i_h$, $\partial C = 0$); moving it left grows the enclosing box ($\partial I = 0$,
$\partial C = -c_h$). Since $\ell = 2 - I/U - U/C$ with $U = A + \bar A - I$,

$$\frac{\partial\ell}{\partial I} = -\frac{U + I}{U^2} + \frac1C < 0\quad(\text{as } C \ge U),\qquad
\frac{\partial\ell}{\partial C} = \frac{U}{C^2} > 0.$$

With $g_0$ the derivative with both brackets 0 (the chosen one), the right derivative is
$g_0 + (\partial\ell/\partial I)(-i_h) \ge g_0$ and the left one is $g_0 + (\partial\ell/\partial C)(-c_h) \le g_0$.
So $g_0$ lies between the one-sided derivatives: it is an element of the (Clarke) generalised gradient, the
1-D analogue of choosing 0 for $|x|$ at 0. The same argument holds for the other three edges; at $i_w = 0$
(touching boxes) the chosen value equals the derivative on the disjoint side. Tests
`test_tie_takes_a_subgradient_between_the_one_sided_derivatives` (all four edges) and
`test_touching_boxes_take_the_zero_overlap_side` check exactly this. The decoding is smooth, so the kinks of
$\ell(v)$ are those of $\ell(B)$ mapped through $J$; ties are measure-zero events in float32 training anyway.
At the optimum ($B = \bar B$: all four edges tied) the chosen gradient is 0 up to the $10^{-9}$ guard
(`test_perfect_box_is_a_minimum`).

## 6. Stability and what GIoU does not do

- **Scale.** GIoU is scale-free: a 20 px player and a 90 px player with the same relative error get the same
  loss. The gradient with respect to a corner scales as $1/\text{size}$, the Jacobian multiplies it by the size
  ($w/2$, $h/2$) or by $R$, so $\partial\ell/\partial t$ is $O(1)$ and $\partial\ell/\partial d$ is
  $O(R/\text{size})$ for every player size. No new large numbers enter for boxes of any realistic size; the
  float32 bullet below gives where that stops being true.
- **Guards.** $U$ and $C$ carry $+10^{-9}$ (px²) against 0/0; the boxes are at least ~10 px² here, so it never
  matters. $e^{t}$ is the decoding inference already uses; the L1 term on $(t_h, t_r)$ keeps it in range.
- **float32.** The training loss runs in float32 (the fast engine's outputs are float32 too); the test
  `test_float32_matches_float64` bounds the float32 gradient's difference from float64 by $10^{-5}$.
  **Limit of float32.** The gradient divides by $U^2$ and $C^2$, and float32 ends at $\approx 3.4\times10^{38}$, so
  $U^2$ overflows once $U \gtrsim 1.8\times10^{19}$ px², i.e. $t_h \gtrsim 18.7$ for $t_r = 0$
  ($h \approx 48\,e^{18.7} \approx 6\times10^{9}$ px). Measured (one box, ground truth at $t = 0$, float32, 12 Oct):
  up to $t_h = 18.7$ the gradient is finite (its true size there is $\sim10^{-16}$); from $t_h = 19$ NumPy warns
  "overflow in square" and the gradient comes out as exactly 0; from $t_h \approx 26$ ($24.9$ for $t_r = 2$, $26.7$
  for $t_r = -2$) the products $dU\,C$ overflow too and the gradient is NaN, **while the loss is still a finite
  1.0**. The training loop checks the loss, not the gradient, so it does not see that step as bad; what stops it is
  the optimiser: the fast engine's `FlatAdamW` skips any step whose gradient norm is not finite (and the EMA is not
  updated), and on the CPU path the NaN reaches the weights, the next loss is non-finite and the run stops after
  `MAX_BAD = 20` such losses. In float64 the same input gives a finite gradient. $t_h = 19$ means a box six
  billion pixels tall; the L1 term on $t_h$ pulls far harder than GIoU long before that, so this is a limit to know,
  not a case training meets. No clamp is added: one would change nothing below $t_h \approx 18$ and would make the
  derivative in §3 untrue past it.
- **$\lambda \ne 1$ and the float32 weights.** The per-player weight `T["w"]` is float32 (`targets.py`; its values
  are 1 and `OCC2_WEIGHT` = 0.5). The loss passes `T["w"] * lambda` on to `giou_on_cells`, and that product is formed
  in float32 before it is widened to the output's dtype. When $\lambda w$ is a float32 number the product is
  exact: for $\lambda \in \{1, 0.5, 2.5\}$ and $w \in \{1, 0.5\}$ the reported `parts["giou"]` is the same bit for
  bit as with float64 weights (measured, 12 Oct). For other values the product is rounded once, to a relative
  error $\le 6\times10^{-8}$: measured on the test batch with a float64 output, $\lambda = 0.3$ moves
  `parts["giou"]` by $4.0\times10^{-8}$ relative, $\lambda = 0.1$ by $1.5\times10^{-8}$, $\lambda = 1.7$ by
  $2.8\times10^{-8}$ (`test_lambda_rounding_of_the_float32_weights_is_the_size_the_note_says`). For a float32
  output, which is what training uses, the weights are float32 anyway and the rounding is the one every float32
  product has. $\lambda = 1$ is preregistered, so none of this touches the A3 runs; it only matters for a
  gradient check at an arbitrary $\lambda$, where the comparison tolerance is far above $10^{-7}$. The computation
  is not changed (an order `w.astype(out.dtype) * lambda` would differ only for a float64 output and $\lambda$
  not exactly representable).
- **No centre gradient when nested.** If one box contains the other along $x$, sliding it in $x$ changes neither
  $I$, $U$ nor $C$: $L_{x_1} + L_{x_2} = 0$ exactly, so $\partial\ell/\partial d_x = 0$
  ([gradients.md §10.5](gradients.md); test `test_nested_boxes_have_no_centre_gradient`). Tall, thin players
  are often nested in one axis. This is why GIoU is **added** to the L1 terms, which always pull the centre, and
  not swapped in.
- **Disjoint boxes** still get a gradient (through $C$), unlike plain IoU.

## 7. Checks (measured, `course/tests/test_gradcheck_giou.py`)

float64, central differences, $\epsilon = 10^{-5}$ (`course/gradcheck.py`: pass if relative error $< 10^{-6}$ or
absolute error below the round-off floor). Every input is at least $10^{-2}$ px from a kink (equal edges,
$i_w = 0$, $i_h = 0$); the step moves an edge by at most $\sim 5\times10^{-4}$ px. Four regimes of box pairs,
each with seeds 485, 486, 487 and $n$ = 1, 7, 40 players, every entry checked:

| boxes | entries (3 seeds, n = 1, 7, 40) | max rel. err (non-zero entries) | max abs. err | round-off floor | zero entries | pass |
|---|---|---|---|---|---|---|
| overlapping (not nested in both axes) | 192 | 7.3e-09 | 4.6e-11 | 1.7e-09 | 77 | yes |
| disjoint (8–14 cells apart in $x$) | 192 | 2.5e-08 | 1.8e-10 | 6.9e-09 | 38 | yes |
| prediction around the ground truth | 192 | 7.9e-10 | 1.2e-10 | 3.7e-09 | 96 | yes |
| prediction inside the ground truth | 192 | 8.1e-10 | 8.2e-11 | 3.7e-09 | 96 | yes |

"Zero entries" are true zeros (both values below the floor): in the two nested regimes exactly the two centre
derivatives of every pair (96 = 48 pairs × 2, §6); in the other two, the centre derivative along an axis in which
the pair happens to be nested (an overlapping pair nested in $y$, a disjoint pair nested in $y$). They pass on the
absolute error.

The whole `centernet_loss` with `{"giou": λ}` (all 15 channels, 400 sampled entries, λ = 1, 2.5, 0.5):
λ = 1 (seed 485): max rel. err 2.0e-08, abs. 7.7e-10 (floor 2.4e-08); λ = 2.5 (486): 1.7e-08, 6.8e-10; λ = 0.5
(487): 1.5e-07, 8.8e-10 (floor 2.5e-08). All pass.

**Negative controls** (the same checker must reject these deliberately wrong Jacobians; max relative error):

| deliberately wrong Jacobian | overlapping | disjoint | around | inside |
|---|---|---|---|---|
| $w$ without its $t_r$ dependence ($\partial\ell/\partial t_r = 0$) | 1.0 caught | 1.0 caught | 1.0 caught | 1.0 caught |
| $t_h$ only through $h$ (the path through $w$ forgotten) | 1.0 caught | 1.0 caught | 0.33 caught | 0.33 caught |
| stride $R$ dropped from the centre | 0.60 caught | 0.60 caught | 2.2e-10 passes | 1.1e-10 passes |
| ½ dropped from the size chain rule | 0.33 caught | 0.33 caught | 0.33 caught | 0.33 caught |

The one "passes" is expected and asserted: with nested boxes the true centre gradient is exactly 0, so dropping
the factor $R$ from it changes nothing. A separate test slides nested boxes so that they are partial in $y$, and
there the dropped $R$ is caught. The $w$-without-$t_r$ mutant is also caught through the whole `centernet_loss`.
Positive control of direction: plain gradient descent on $L_{\text{giou}}$ alone brings every one of 20 boxes
closer to its target and the total below 10 % of its start (`test_descent_on_the_gradient_finds_the_box`).

## 8. The switch and the regression

- `WEIGHTS["giou"] = 0.0` in `loss.py`; with 0 the branch does not run, `parts` has no `"giou"` key, and the
  value, `parts` and `dout` are the old ones byte for byte (`test_giou_zero_is_the_old_loss_bit_for_bit`).
- `train_centernet` without `--giou` and with `--giou 0` gives the same `last.npz` bytes and log as before
  (`test_train_giou_zero_is_the_old_run_bit_for_bit`). The same tiny CPU run (40 steps, both EMAs, batch-norm
  re-estimation) with `main`'s code (befcdb6) and with E2's frozen code (fac4481, both from `git archive`) gives
  the same sha256 for `last.npz`, `last_bn.npz` and both EMA files and the same log
  (a cross-version regression script, measured 12 Oct: `last.npz` sha256 `73f7e3e563cd6fff…`
  for all of them); `--giou 1` changes all four files, so the comparison can fail.
- `recipe_check` reads a run whose `config.json` has no `giou` key (every run before 12 Oct, E2 included) as
  `--giou 0`, so E2's scratch runs stay a valid paired baseline; any other missing key is still a difference.

## References

- [Rezatofighi 2019] H. Rezatofighi et al., "Generalized Intersection over Union", CVPR 2019.
  arXiv:1902.09630, https://arxiv.org/abs/1902.09630 (Algorithm 2; Tables 5 and 7 for the AP75 numbers above)
- [Zhou 2019] X. Zhou, D. Wang, P. Krähenbühl, "Objects as Points", 2019. arXiv:1904.07850,
  https://arxiv.org/abs/1904.07850
- [Zheng 2020] Z. Zheng et al., "Distance-IoU Loss", AAAI 2020. arXiv:1911.08287, https://arxiv.org/abs/1911.08287
  (GIoU's behaviour under containment)
