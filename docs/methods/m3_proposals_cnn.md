# Method 3: candidate boxes + a small CNN classifier

**Recommendation.**
- **Proposals** are the union of two sources:
  - method-1 foreground blobs, re-anchored at their foot point with the camera prior (and
    split when they are wider than one player);
  - geometry windows on a foot-point grid at the prior size, three scales.
- **Measure proposal recall on its own first.** It is the ceiling of this method.
- **Crops** are resampled to the benchmarked 64×32 input with a fixed aspect ratio and some
  context.
- **Heads.** The existing crop classifier's global-average-pooled head is kept for
  classification. Box regression needs its own head on spatial features, because global
  pooling throws away position.
- **Losses.** Two-class cross-entropy for classification. For regression, smooth L1 on the
  R-CNN or geometry-anchored deltas, with GIoU/DIoU as the alternative.
- **Labels.**
  - Positive at IoU ≥ 0.5, negative below 0.3, ignored in between.
  - occ-2 players and ignore regions are never negatives.
- **Sampling.** Start at 1 positive : 3 negatives. The classifier is cheap enough (measured
  5,800–7,800 crops/s for a full training step) that online hard example mining over all of a
  frame's proposals is affordable as the next step.

Derivatives: [gradients.md](gradients.md) §2–3 (classification), §8–10 (regression), all checked.

## 1. Pipeline

```
frame ──► proposals ──► crop + resample to 64×32 ──► CNN ──► p(player), box deltas ──► decode ──► NMS
          (m1 blobs ∪ geometry windows)            (RGB [+ background difference])
```

The benchmarked classifier (`course/tools/bench.py`, `m3_classifier`):
- three 3×3 conv–BN–ReLU stages (16, 32, 64 channels) with two 2×2 max-pools;
- global average pooling, then `Linear(64, 2)`;
- 23,826 parameters;
- training step (forward, loss, backward, AdamW) on the RTX 4060 Ti: 7,835 crops/s at
  batch 256 and 5,845 at batch 1024 (`course/reports/gpu_suite.md`).

Its last feature map is 64 × 16 × 8, and each cell there sees an 18×18 px patch of the crop
(3 → 4 → 8 → 10 → 18 through the conv/pool stack).

## 2. Proposals

### 2.1 From method-1 blobs

Method 1 already turns foreground masks into blob boxes (`course/bgmodel/morphology.py`,
`detect_from_mask`, which has a `size_filter` hook for exactly this prior). On a real night
match the blobs catch almost every moving player. Their known failure modes
(`course/README.md`) set what the proposal stage must fix:

| failure | effect on the blob box | fix with the prior |
|---|---|---|
| floodlight shadows (several lights, several shadows) | taller and wider; the bottom may be the tip of a shadow, below the feet | besides the blob box, add prior boxes at foot rows $y_b$, $y_b - 0.1h_p$, $y_b - 0.2h_p$ at the blob's centre column |
| touching players merge | one box several players wide | if $w_{blob} > 1.5\,w_p(x_b, y_b)$, place $k = \mathrm{round}(w_{blob}/w_p)$ prior boxes along the blob bottom, at the peaks of the blob's column histogram of foreground pixels |
| players who stop moving fade into the background | no blob at all | covered only by the geometry windows (§2.2) |
| turf texture + compression noise | small fragments | drop blobs whose area is below ~10 % of the prior box area at their foot point |

Blob boxes whose height is far from the prior, $|\log(h_{blob}/h_p)| > 3\hat s$, are not
deleted. They are replaced by prior boxes at the blob's foot point, because the blob itself
is the unreliable part. Blobs cost nothing extra: method 1 runs anyway.

### 2.2 Geometry windows

Put a grid of foot points over the pitch with spacing $f_x\,w_p(x, y)$ horizontally and
$f_y\,h_p(x, y)$ vertically, and at each foot point a box of the prior size at scales
$e^{\{-\delta, 0, \delta\}}$ ($\delta = 0.15$, as in m2). How fine does the grid need to be?
Two equal $w\times h$ boxes offset by $(\Delta x, \Delta y)$ have
$\mathrm{IoU} = \frac{(w-\Delta x)(h-\Delta y)}{2wh - (w-\Delta x)(h-\Delta y)}$. A player of exactly
the prior size is at most half a grid step from the nearest grid box, so the worst case is

$$\mathrm{IoU}_{min} = \frac{(1 - f_x/2)(1 - f_y/2)}{2 - (1 - f_x/2)(1 - f_y/2)}.$$

$f_x = 0.25$, $f_y = 0.125$ guarantees $\mathrm{IoU} \ge 0.695$. $f_x = 0.5$, $f_y = 0.25$ guarantees only
0.49, below the positive threshold. The box regressor recovers the last part, so the finer
grid is the safe default.

Count. The number of grid points per scale is
$\frac{1}{\kappa f_xf_y}\iint dx\,dy/h_p(x,y)^2$. The resampled-area measurement in
[geometry §c](geometry_regression.md) gives $\iint dx\,dy/h_p^2$ = 108–234 per frame on our six
cameras. So:
- 8,000–17,000 windows per scale at $f_x = 0.25$, $f_y = 0.125$ ($\kappa = 0.43$), i.e.
  24,000–52,000 per frame with three scales;
- 2,000–4,400 per scale with the coarse grid.

A forward-only pass of the 24k-parameter CNN should run faster than the measured 5,800–7,800
training crops/s. That makes it about 1–3 s per frame (estimate, not measured), fine for
evaluation. For training we sample (§5).

### 2.3 Measure the proposals before training anything

Report proposal recall: the share of ground-truth boxes with at least one proposal at
IoU ≥ 0.5, and at ≥ 0.7. Plot it against proposals per frame, separately for blobs,
geometry windows and their union, by height bucket (< 40, 40–80, > 80 px) and by occlusion
level. Whatever the proposals miss, method 3 misses. The MASTER_PLAN already requires this
number (§5, Faz 1: "aday recall'u ayrı ölçülür").

## 3. Crops

- Each proposal becomes a 64×32 crop (the benchmarked input). The player occupies the middle
  48 px of the crop height, as in m2. The crop region is the proposal scaled by 64/48 = 1.33
  in height, centred on the proposal. Its width is always half its height (the input aspect),
  i.e. $0.67h$ against a typical player width of $0.43h$: about $0.12h$ of context either side.
- Fixed aspect, no anisotropic warping, so a wide box (arms out, a merged pair) still looks
  wide to the network.
- Resample with area averaging when shrinking (near players shrink ~4×) and bilinear when
  enlarging.
- Channels: RGB. Optionally a fourth channel, method 1's background difference
  $\lVert I - \mu_{bg}\rVert/\sqrt{\mathrm{var}}$ at the same crop. The proposal lists it as a
  method-4 ablation; it costs the same here and should help most with stationary players and
  dark shirts at night.
- Augmentation: horizontal flip. Fast R-CNN used only that, with probability 0.5
  [Girshick 2015, §2.3]. Add small scale and translation jitter of the proposal.

## 4. Classifier loss and labels

Two logits and softmax cross-entropy, as in the benchmark ($\partial\ell/\partial z_k = p_k - [k = y]$).
With two classes this is the same model as a sigmoid on the logit difference
([gradients §3](gradients.md)).

Labels by IoU with the (amodal) ground truth. Each proposal takes the ground-truth box with
which it has the largest IoU, as in R-CNN [Girshick 2014, app. B]:

| IoU with best ground truth | label | where the threshold comes from |
|---|---|---|
| ≥ 0.5 | player | R-CNN fine-tuning and Fast R-CNN foreground [Girshick 2014, app. B; Girshick 2015, §2.3] |
| [0.3, 0.5) | ignored | R-CNN's SVM "grey zone"; 0.3 chosen by grid search, 0.5 cost 5 mAP points and 0 cost 4 [Girshick 2014, §2.3, app. B] |
| < 0.3 | background | |
| ≥ 0.3 with an occ-2 player, or ≥ 50 % of the area inside an ignore region | ignored | ours ([geometry §d](geometry_regression.md)) |

Fast R-CNN takes background from $[0.1, 0.5)$: "the lower threshold of 0.1 appears to act as
a heuristic for hard example mining" [Girshick 2015, §2.3]. Try it as an ablation. In our crowds
a proposal at IoU 0.4 with one player is often a decent box for a partly hidden neighbour,
so calling it background is risky; the grey zone is the safer default.

**Focal loss** is the alternative to sampling. Use sigmoid focal loss over all proposals,
normalised by the number of positives, with $\alpha = 0.25$, $\gamma = 2$ and the last bias set to
$-\log((1-\pi)/\pi)$, $\pi = 0.01$ [Lin 2017, §3.3, §4]. It is worth trying because the
proposal set is extremely imbalanced (§5).

## 5. Class imbalance and sampling

A frame has 10–14 players against thousands of geometry windows and tens of blob proposals.
What others did (numbers from the papers):

| scheme | rule |
|---|---|
| R-CNN fine-tuning | each SGD step 32 positive and 96 background windows [Girshick 2014, §2.3] |
| Fast R-CNN | 128 RoIs from 2 images, 25 % with IoU ≥ 0.5, the rest from $[0.1, 0.5)$ [Girshick 2015, §2.3] |
| SSD | sort negatives by confidence loss, keep the top ones so that negatives : positives ≤ 3 : 1 [Liu 2016, §2.2] |
| OHEM | forward every RoI, keep the B/N with the highest loss per image after NMS at IoU 0.7 on the losses; backward only on those [Shrivastava 2016, §4.1] |
| focal loss | every example, easy ones down-weighted by $(1-p_t)^\gamma$ [Lin 2017] |

Plan:
1. **Start** with a 1 : 3 ratio per mini-batch (Fast R-CNN's 25 %). Draw negatives half at
   random from geometry windows and half from the previous model's high-scoring false
   positives.
2. **Cap positives per ground-truth box** (e.g. 4). Near players produce many overlapping
   positive proposals and would otherwise dominate.
3. **Then OHEM.** Forward all of a frame's proposals, keep the highest-loss ones after
   NMS 0.7, backpropagate those. Forward is the cheap half, and the crop classifier is tiny.
4. **Focal loss** over all proposals as the third variant.

Frames from the same match are near-duplicates. Draw mini-batches across venues, and never
across the venue split.

## 6. Box regression

### 6.1 Parameterisation

R-CNN [Girshick 2014, app. C]: proposal $P = (P_x, P_y, P_w, P_h)$ (centre, size), ground truth $G$;

$$t_x = \frac{G_x - P_x}{P_w},\quad t_y = \frac{G_y - P_y}{P_h},\quad t_w = \log\frac{G_w}{P_w},\quad t_h = \log\frac{G_h}{P_h},$$

decoded by $\hat G_x = P_wd_x + P_x$, $\hat G_y = P_hd_y + P_y$, $\hat G_w = P_we^{d_w}$, $\hat G_h = P_he^{d_h}$.
R-CNN fitted these by ridge regression on pool5 features ($\lambda = 1000$). It trained only on
proposals whose IoU with a ground-truth box exceeds 0.6, since far-away proposals make "a
hopeless learning problem", and found that iterating the regression did not help. The
regression added 3–4 mAP points [Girshick 2014, §3.5, app. C].

Geometry-anchored variant ([geometry §b](geometry_regression.md)): anchor at a foot point,
$t_x = (x_f - x_a)/w_a$, $t_y = (y_f - y_a)/h_a$, $t_h = \log(h/h_a)$, $t_r = \log(w/\kappa h)$ with
$h_a = h_p(x_a, y_a)$. For geometry windows it coincides with R-CNN's up to the reference
point (feet instead of centre) and the width, which is regressed as an aspect ratio. For blob
proposals it replaces an unreliable anchor (a shadow-stretched blob) with a reliable one.
Training uses proposals with IoU ≥ 0.5 (Fast R-CNN applies the box loss to foreground RoIs
only [Girshick 2015, §2.3]); R-CNN's stricter 0.6 is an ablation.

### 6.2 Head

The classifier's global average pooling makes its features nearly translation-invariant.
Good for "is there a player", bad for "how far is the box off". Regress from spatial
features instead:
- a 1×1 conv, 64 → 8 channels (520 parameters), on the 64 × 16 × 8 map;
- flatten to 1,024 values;
- `Linear(1024, 4)` (4,100 parameters).

The classifier keeps its 24k parameters and the regressor adds 4.6k. The course's `Conv2d`,
`Flatten` and `Linear` layers already exist and are gradient-checked.

### 6.3 Losses

| loss | on | gradient | notes |
|---|---|---|---|
| smooth L1, $\beta = 1$ | $d - t$, targets normalised to zero mean, unit variance | $d/\beta$ inside, $\mathrm{sign}$ outside | Fast R-CNN's choice with weight $\lambda = 1$ [Girshick 2015, §2.3] |
| L1 | $d - t$ | $\mathrm{sign}(d - t)$ | CenterNet found plain L1 better than smooth L1 for its size head (36.3 vs 33.9 AP on COCO) [Zhou 2019, §6.1.1, table 3c] |
| GIoU / DIoU | decoded box vs ground truth | chain rule through the decoding, [gradients §10.4](gradients.md) | scale-free; GIoU gives no centre gradient when one box contains the other along an axis ([gradients §10.5](gradients.md)), so pair it with L1 on $t_x, t_y$, or use DIoU |
| Laplace NLL | $d_h - t_h$ with a predicted $u = \log b$ | [gradients §9](gradients.md) | for occluded players ([geometry §d](geometry_regression.md)) |

Start with smooth L1 on normalised targets, the published recipe for exactly this
two-stage setup. Then compare GIoU+L1 and DIoU, looking at AP75 and mAP@[.5:.95]: those
reward better localisation, AP50 barely does.

Amodal targets: regress to the amodal box. occ-0/1 boxes weight 1; occ-2 boxes weight 0.5,
or use the Laplace NLL so the network discounts them itself.

## 7. Inference

Score every proposal. Decode the boxes. Drop scores below a low threshold (keep enough for
AP). Then greedy NMS (`course/eval/boxes.py`, IoU 0.5 to start, tuned on validation venues),
across the union of blob and geometry proposals.

## 8. What to measure

- Proposal recall vs proposals per frame (§2.3). This is the ceiling.
- Classification quality with ground-truth boxes as proposals (upper bound) vs real proposals.
- AP50, AP75 and mAP with and without box regression. R-CNN vs geometry-anchored deltas.
  Smooth L1 vs L1 vs GIoU+L1 vs DIoU.
- Sampling: fixed 1:3 vs OHEM vs focal loss, at equal training time.
- The background-difference channel, on and off, day and night.
- Label efficiency (250 … 10,000 boxes), with and without the prior (geometry §e).

## 9. Implementation notes and results

The implementation notes and per-run results on my own data are not part of the public copy. The code is in
`course/proposals/` and `course/tools/m3_proposals.py`, `train_m3.py`, `eval_m3.py`.
