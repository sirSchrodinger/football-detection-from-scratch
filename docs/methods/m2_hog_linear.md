# Method 2: HOG + logistic regression / linear SVM over sliding windows

**Recommendation.**
- Compute HOG exactly as Dalal & Triggs define it, but at half their scale: a 32×64 window
  around a canonical 48 px player, 4×4 px cells, 2×2-cell blocks with a one-cell stride,
  9 unsigned orientation bins, trilinear vote interpolation, L2-Hys normalisation. That gives
  3780 dimensions, the same as their 64×128 detector.
- Scan each foot point only at the scale the camera prior predicts, plus one scale either
  side. On our training cameras that is 33–49× fewer windows than a 10-level-per-octave
  pyramid, and it removes every window at an impossible scale
  ([geometry_regression.md](geometry_regression.md) §c).
- Train two classifiers on the same features:
  - a linear SVM with Pegasos, the Dalal–Triggs baseline, and the classifier for which hard-negative mining is proven to converge;
  - L2-regularised logistic regression, which gives calibrated scores and can take the geometry prior as a log-likelihood term.
- Do one or two rounds of hard-negative mining. Never mine inside ignore regions or next to
  occ-2 players. Expect floodlight shadows, net and goal posts to be the hard negatives.
- Expected behaviour:
  - good: well-lit, isolated players at middle distance;
  - weak: players under ~40 px, night footage with compression noise, crowds.

This is the method that tests how far hand-designed features and a linear classifier go.
All its derivatives are in [gradients.md](gradients.md) §6–7, and all of them are checked.

## 1. Window geometry for our players

Dalal & Triggs detect a ~96 px person in a 64×128 window with about 16 px of margin on all
four sides [Dalal 2005, §6.5]. The Caltech benchmark notes the same thing: "HOG outputs 128 × 64
BBs around 96 pixel tall people" [Dollár 2012, §3]. The margin matters. Cutting it to 8 px
(48×112) cost 6 % at 10⁻⁴ false positives per window in their text; the fig. 4(e) caption says
about 3 %. Their best cell width was 6–8 px, "an interesting coincidence as human limbs are
about 6–8 pixels across in our images" [§6.4]. So a cell should be about one limb wide,
roughly $h/12$ to $h/16$.

Our players are about 35–220 px tall (5–95 % over six training cameras, [geometry §a.3](geometry_regression.md));
far players go down to ~20 px. Scaling the whole D&T geometry by ½ gives:

| | Dalal & Triggs | ours |
|---|---|---|
| person height in the window | ≈ 96 px | 48 px (canonical $h_0$) |
| window | 64 × 128 | 32 × 64 |
| cell | 8 × 8 px | 4 × 4 px |
| block | 2 × 2 cells, stride 1 cell | same |
| cells / blocks per window | 8 × 16 / 7 × 15 | same |
| descriptor | 105 blocks × 36 = 3780 | 3780 |

With $w/h \approx 0.43$ (median on our cameras), a 48 px player is ~21 px wide, which leaves
~5 px either side. Each window is resampled by $s = h_0/h_p(x_f, y_f)$. That is 1.4× up for a
35 px far player and 0.22× down for a 220 px near one. Before downsampling, average over
areas (box filter or integral image); decimating by 4 without a low-pass filter aliases the
turf texture into edges. Upsampling adds no information, so far players stay the weak spot
whatever the window. An ablation with 3×3 px cells ($h_0/16$) probes the limb-width rule.

## 2. HOG, step by step

Dalal & Triggs' default detector: "RGB colour space with no gamma correction; [−1, 0, 1]
gradient filter with no smoothing; linear gradient voting into 9 orientation bins in
0°–180°; 16×16 pixel blocks of four 8×8 pixel cells; Gaussian spatial window with σ = 8 pixel;
L2-Hys (Lowe-style clipped L2 norm) block normalization; block spacing stride of 8 pixels
(hence 4-fold coverage of each cell); 64×128 detection window; linear SVM classifier"
[Dalal 2005, §6]. Each step below is written as an equation, with what they measured.

### 2.1 Input

RGB, no gamma correction. RGB and LAB were comparable; grayscale was 1.5 % worse;
square-root gamma helped by 1 % at 10⁻⁴ FPPW; log compression was too strong (−2 %) [§6.1].
Night footage is not their data. Floodlights saturate and dark areas are noisy, so try
$\sqrt{\cdot}$ gamma as an ablation, with day and night reported separately.

### 2.2 Gradients

For each colour channel $c$ of the (resampled) tile $I^c$:

$$g_x^c(x,y) = I^c(x+1,y) - I^c(x-1,y),\qquad g_y^c(x,y) = I^c(x,y+1) - I^c(x,y-1).$$

Take the channel with the largest norm [§6.2],
$c^* = \arg\max_c\,(g_x^c)^2 + (g_y^c)^2$, $g = (g_x^{c^*}, g_y^{c^*})$. Magnitude
$m = \sqrt{g_x^2 + g_y^2}$; unsigned orientation $\vartheta = \mathrm{atan2}(g_y, g_x) \bmod \pi \in [0, \pi)$.

No smoothing: going from Gaussian σ = 0 to σ = 2 before differentiation dropped recall
from 89 % to 80 % at 10⁻⁴ FPPW. Larger masks (Sobel, cubic-corrected) and uncentred
$[-1, 1]$ masks were also worse [§6.2]. The caveat: at ~1 Mbit/s, H.264 leaves block edges
and ringing that $[-1,0,1]$ will pick up. Ablate σ ∈ {0, 0.5, 1}; their result may not
transfer to our compression.

### 2.3 Orientation bins and votes

$\beta = 9$ bins over $[0, \pi)$, width $\Delta = \pi/9$ (20°). Performance rose up to about 9
bins and flattened after that. Signed gradients (0–360°) were worse for people, even with
twice the bins [§6.3]. The vote is the magnitude itself; $\sqrt m$ was slightly worse and
binary edge votes much worse [§6.3]. "Votes are interpolated bilinearly between the
neighbouring bin centres in both orientation and position" [§6.3]. That is trilinear
interpolation in $(x, y, \vartheta)$.

Our convention: cell $i$ covers $[i\eta, (i+1)\eta)$ with centre $(i + \tfrac12)\eta$; pixel $x$
has centre $x + \tfrac12$; bin $k$ has centre $(k + \tfrac12)\Delta$. Define continuous
coordinates and their integer parts:

$$\xi = \frac{x + \tfrac12}{\eta} - \tfrac12,\ i_0 = \lfloor\xi\rfloor,\ a = \xi - i_0;\qquad \zeta = \frac{y + \tfrac12}{\eta} - \tfrac12,\ j_0 = \lfloor\zeta\rfloor,\ b = \zeta - j_0;\qquad \tau = \frac\vartheta\Delta - \tfrac12,\ k_0 = \lfloor\tau\rfloor,\ c = \tau - k_0.$$

The pixel adds $m$ times the product of the 1-D weights to the 8 histogram entries

$$(j_0 + \delta_j,\ i_0 + \delta_i,\ (k_0 + \delta_k) \bmod 9),\qquad \delta \in \{0,1\}^3,$$

with weights $(1-a)$ or $a$, $(1-b)$ or $b$, $(1-c)$ or $c$. Orientation wraps around
because $\vartheta$ and $\vartheta + \pi$ are the same unsigned orientation. The 8 weights sum to 1,
so an interior pixel contributes exactly $m$. Votes that land on cells outside the tile are
dropped. In NumPy this is 8 `np.add.at` (or `np.bincount` with weights) calls over the
flattened indices, once per tile.

### 2.4 Cells, blocks and the Gaussian block window

Blocks are $2\times2$ cells with a stride of one cell, so every cell appears in 4 blocks with 4
different normalisations. In the paper's text, going from no overlap (stride 16) to stride 4
gained 4 % at 10⁻⁴ FPPW (the fig. 4(d) caption says about 5 %). Of the block sizes swept,
3×3 blocks of 6×6 px cells were best, with a 10.4 % miss rate [§6.4, fig. 5].

D&T also weight pixels by a Gaussian centred on each block, σ = 0.5 × block width, which
gained 1 % [§6.4]. The weighting is per block, so doing it exactly means one histogram per
block rather than one per cell. Start without it: cells are computed once and shared by
blocks. Add it later as an ablation; its measured effect (1 %) was among the smallest they
report.

### 2.5 Block normalisation

Let $v \in \mathbb R^{36}$ be a block's four cell histograms concatenated. The four schemes they
compared [§6.4]:

| scheme | map | D&T at 10⁻⁴ FPPW |
|---|---|---|
| L2-norm | $v \mapsto v/\sqrt{\lVert v\rVert_2^2 + \varepsilon^2}$ | as good as L2-Hys |
| **L2-Hys** | L2-norm, then clip every entry at 0.2, then L2-norm again | default |
| L1-norm | $v \mapsto v/(\lVert v\rVert_1 + \varepsilon)$ | 5 % worse |
| L1-sqrt | $v \mapsto \sqrt{v/(\lVert v\rVert_1 + \varepsilon)}$ | as good as L2-Hys |
| none | | 27 % worse |

They give no value for $\varepsilon$, only that "the results are insensitive to ε's value over a
large range". On dark night turf the numerator is mostly noise, and a small $\varepsilon$ stretches
it to unit norm. Start with $\varepsilon$ at 1 % of the median block norm on training tiles, and
ablate one decade either way on night frames.

### 2.6 All windows at once is one convolution

Stack the normalised blocks into a feature map $F \in \mathbb R^{36 \times H_b \times W_b}$ on the
block grid (stride one cell, 4 px at the canonical scale). A linear classifier $w \in \mathbb R^{3780}$
reshaped to a $36 \times 15 \times 7$ filter scores every window position in one pass:

$$s(j, i) = \sum_{c, \Delta j, \Delta i} W[c, \Delta j, \Delta i]\,F[c, j + \Delta j, i + \Delta i] + b.$$

That is the forward pass of the course's `Conv2d(36, 1, (15, 7))` (im2col + one GEMM), on
CPU or GPU, for both classifiers. Window positions are quantised to the cell size.
Detections are refined only by NMS, so localisation is limited to about ±2 px at the
canonical scale.

## 3. Classifiers

Both classifiers score a window as $z = w^\top x + b$; only the loss differs. Gradients and checks:
[gradients.md](gradients.md) §6–7.

### 3.1 Linear SVM (the D&T baseline)

$$\min_{w,b}\ \frac\lambda2\lVert w\rVert^2 + \frac1n\sum_i \max(0, 1 - y_iz_i),\qquad \lambda = \frac{1}{nC}.$$

D&T used a soft linear SVM with $C = 0.01$ in SVMLight [§6.6]. A Gaussian-kernel SVM gained
about 3 % "at the cost of a much higher run time" [§6.6]; not for us. We optimise with
**Pegasos** [Shalev-Shwartz 2011]:
- mini-batches $A_t$ of $k$ windows, step $\eta_t = 1/(\lambda t)$;
- update $w \leftarrow (1-\eta_t\lambda)w + \frac{\eta_t}{k}\sum_{i\in A_t^+}y_ix_i$ over the margin violators $A_t^+$;
- optional projection onto $\lVert w\rVert \le 1/\sqrt\lambda$ (the authors found little difference);
- the bias as a constant feature (see gradients §7 for why);
- $\tilde O(1/(\lambda\epsilon))$ iterations for accuracy $\epsilon$, independent of $n$.

One pass over $10^5$ windows of 3780 floats is $4\times10^8$ multiply–adds: seconds on CPU.
Pick $\lambda$ on validation venues, starting from D&T's $C = 0.01$ at our $n$.

**Squared hinge** (L2-SVM), $\max(0, 1 - yz)^2$, is smooth, so plain SGD or Adam from
`course/optim.py` works too. Treat it as a variant.

### 3.2 Logistic regression

$$L(w,b) = \frac1n\sum_i c_i\left[\mathrm{softplus}(z_i) - t_iz_i\right] + \frac\lambda2\lVert w\rVert^2,$$

with gradient $\frac1n X^\top(c\odot(\sigma(z) - t)) + \lambda w$. It is convex. Newton/IRLS is
feasible at $d = 3781$ (the Hessian is 57 MB in float32) when the mined set is ~$10^5$ windows;
otherwise use mini-batch Adam. Class weights $c_i$ (positives up) or negative subsampling
both work. If negatives are kept with probability $q$, subtract $\log(1/q)$ from the logit to
recover calibrated odds (gradients §6).

### 3.3 Why both

- The SVM is the historical baseline, and the mining theorem below is a hinge-loss result.
- Logistic regression gives probabilities. Those can be combined with the geometry prior in a
  principled way (§6.5), and they are what the report's calibration and label-efficiency
  comparisons need.
- Training both costs one extra line of loss code; features, mining and NMS are shared.

## 4. Training windows

- **Positives**
  - Every occ-0/1 box of the training venues, cropped around the box and resampled so the
    box height becomes 48 px. The label's own height sets the scale; the prior is not needed here.
  - Add left–right reflections, as D&T did [§4].
  - Add small jitter (±1 px, ±5 % scale), because test windows sit on a 4 px grid.
- **Negatives:** windows whose IoU with every ground-truth box is below 0.3.
  - R-CNN chose 0.3 for its SVMs by grid search: a threshold of 0.5 cost 5 mAP points and 0
    cost 4 [Girshick 2014, §2.3].
  - Windows between 0.3 and 0.5 are ignored.
  - Sample negatives at the geometry scales (what the test sees) and at random scales.
- **Ignored, never negative**
  - Windows with IoU ≥ 0.3 against an occ-2 player or an ignore region (people outside the
    pitch, per the label spec).
  - Any person the labels do not call a player. Mining a real person as a negative teaches
    the model to suppress people.

D&T started from 12,180 random negatives from 1,218 person-free photos [§4]. We have no
person-free frames, but method 1 gives the next best thing. Its background model marks turf,
lines and walls as easy negatives. Its foreground blobs with no matching label
(shadows, lamp flicker) are ready-made hard-negative candidates.

## 5. Hard-negative mining

**What D&T did** [§4]:
1. Train a first detector.
2. Search all negative training images exhaustively for false positives.
3. Retrain on the initial negatives plus these hard examples.

This "significantly improves the performance of each detector (by 5 % at 10⁻⁴ FPPW for our
default detector), but additional rounds of retraining make little difference". R-CNN
similarly: mining "converges quickly and in practice mAP stops increasing after only a
single pass" [Girshick 2014, §2.3].

**Why it is sound for the SVM** [Felzenszwalb 2010, §4.4]:
- Call an example hard if $y f(x) < 1$ (inside the margin or wrong) and easy if $y f(x) > 1$.
- Keep a cache $C$ of examples:
  1. train on $C$;
  2. stop if every hard example of the full set is already in $C$;
  3. otherwise drop easy examples from $C$ and add at least one new hard one.
- Theorem 1: if $H(\beta^*(C), D) \subseteq C$, then $\beta^*(C) = \beta^*(D)$. Examples outside
  the margin have zero hinge loss, so leaving them out changes nothing.
- Theorem 2: the procedure terminates.

For logistic regression every example has non-zero loss, so the same procedure only
approximates the full-data solution. It is a good approximation, because easy negatives
contribute gradients of size $\sigma(z) \approx 0$, but it is not exact. Note this in the report.

**Plan**
1. Round 0: all positives and reflections, plus about 20 random negatives per training frame.
2. Train. Run the detector at the geometry scales over all training frames.
3. Collect negatives with $z > -1$ (inside the SVM margin). Remove duplicates with NMS at IoU
   0.7, the threshold OHEM uses to de-duplicate correlated regions [Shrivastava 2016, §4.1].
   Cap them per frame so one bad frame cannot dominate.
4. Retrain. Do one more round only if validation AP still moves.

Memory: 3780 float32 values are 15 KB per window, so $10^5$ mined windows take 1.5 GB. That fits
our machine's 30 GB; D&T had to subsample theirs to fit 1.7 GB [§4].

**Likely hard negatives:**
- floodlight shadows: elongated, human-shaped, and attached to real players;
- goal posts, net posts and fence poles. D&T observe that vertical gradients inside a person
  count as negative evidence, "presumably because this suppresses false positives in which
  long vertical lines trigger vertical head and leg cells" [§6.4]. Posts are exactly that;
- advertising boards;
- the net pattern when the camera films through it.

Sample 50 mined negatives per round and look at them. That is how to see whether the miner
is harvesting shadows or unlabelled people.

## 6. Scale search: image pyramid vs scales chosen by geometry

### 6.1 Pyramid

A pyramid with $\lambda$ levels per octave. DPM uses $\lambda = 5$ for training and 10 at test,
because "fine sampling of scale space is important" [Felzenszwalb 2010, §3]. To cover heights
$[h_{lo}, h_{hi}]$ it needs $L = \lambda\log_2(h_{hi}/h_{lo}) + 1$ levels; 31–35 levels on our
cameras at $\lambda = 10$. Level $l$ scales the frame by $s_l = (h_0/h_{lo})\,2^{-l/\lambda}$, so the
number of windows is

$$N_{pyr} \propto \sum_l W H s_l^2 \approx \frac{W H (h_0/h_{lo})^2}{1 - 2^{-2/\lambda}}.$$

The finest level dominates. It is upsampled so the smallest player reaches $h_0$, and it
covers the whole frame, including rows where only large players can stand.

### 6.2 Geometry-selected scales

A window whose foot is at $(x, y)$ is scored only at $s(x, y) = h_0/h_p(x, y)$ and at
$s\,e^{\pm\delta}$:

$$N_{geo} \propto 3\sum_{y \in \text{foot rows}} W\,s(y)^2.$$

On the six training cameras, with $h_0 = 48$ px and $\lambda = 10$, $N_{pyr}/N_{geo}$ = 33–49
([geometry_regression.md §c](geometry_regression.md)). The prior has the same effect on
false positives. At a given foot point a pyramid also tries scales at which no player can
stand there, and each is a chance for a false positive. The geometry scan never tries them.

### 6.3 Tolerance

The held-out spread of $\log(h/h_p)$ is 0.09–0.14 on detector boxes (to be re-measured on
labels). Suggested $\delta = 0.15$ (a factor 1.16, about one DPM training level,
$\log 2^{1/5} = 0.139$). The three scales then cover $|\log(h/h_p)| \lesssim 0.22$, and HOG's own
tolerance to small scale changes widens that a little. Crouching or fallen players fall
outside. Measure recall with 1, 3 and 5 scales on validation venues before fixing $\delta$.

### 6.4 Tiles

The prior depends on $x$ too, so resample the frame in overlapping tiles within which $h_p$
varies by less than ~10 % (geometry §c), not in horizontal bands. Keep each detection only in
the tile that contains its foot point.

### 6.5 Soft use of the prior with logistic regression

Hard gating throws away players whose size is far from the prior. The soft version adds a
log-likelihood ratio to the calibrated logit:

$$z_{total} = z_{LR} - \log\frac1q + \log\frac{\mathcal N(\log h;\ \log h_p(x_f, y_f),\ \hat s^2)}{p_0(\log h)},$$

where $p_0$ is the distribution of window scales scanned at that foot point, i.e. what a
non-player window looks like in scale. This assumes the classifier's evidence and the
scale evidence are independent given the class. The same idea underlies Hoiem et al.,
who combine a window detector's log-likelihood ratio at each position and scale with a
viewpoint-based prior on object size [Hoiem 2006, §3]. It needs a wider scan (5 scales),
so it is an ablation, not the default.

## 7. Non-maximum suppression

`course/eval/boxes.py` has greedy IoU NMS: keep the best box, drop boxes with IoU above a
threshold, repeat. DPM suppresses instead by coverage: skip a detection whose box is "at
least 50 % covered by a bounding box of a previously selected detection"
[Felzenszwalb 2010, §7.2].

For players:
- Two players side by side at the same distance barely overlap, so IoU NMS keeps both.
- A player partly behind another has a different foot row and height. Their IoU is moderate,
  and a threshold of 0.5 keeps both in most cases.
- Coverage NMS would drop the smaller box inside a larger one. That is wrong for a far
  player seen through a near player's gap.

Start with IoU NMS at 0.5 and tune on validation venues. With geometry scales, most
duplicates are the same player at the two neighbouring scales.

## 8. What to expect and what to measure

**Expected strengths:**
- few parameters (3781), hence good label efficiency;
- fast;
- interpretable: the positive and negative weights can be visualised as in D&T fig. 6.

**Expected weaknesses:**
- far players under ~40 px, which even after upsampling have few informative cells;
- night frames: low contrast, noise, compression;
- crowds and occlusion: one upright whole-body template;
- unusual poses (sliding, falling, goalkeepers diving).

Leaning players at the image sides are a problem only if the real lenses make people lean.
On 5 of our 6 cameras the width ratio at the sides is within ±0.05 of the centre, so it is a
small effect ([geometry §a.6](geometry_regression.md)).

**Measure:**
- AP50 and mAP, by height bucket and day/night;
- windows and seconds per frame, pyramid vs geometry;
- recall at 1, 3 and 5 scales;
- AP after each mining round;
- the composition of mined negatives (inspect 50 per round);
- LR vs SVM at equal features;
- the ablations named above: cell size, √ gamma, σ, ε, Gaussian block window.

## References

- [Dalal 2005] N. Dalal, B. Triggs, "Histograms of Oriented Gradients for Human Detection", CVPR 2005. No arXiv version (the paper predates arXiv use in vision and is not on CVF open access); author copy: https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf. DOI 10.1109/CVPR.2005.177.
- [Felzenszwalb 2010] P. F. Felzenszwalb, R. B. Girshick, D. McAllester, D. Ramanan, "Object Detection with Discriminatively Trained Part Based Models", IEEE TPAMI 32(9), 2010. No arXiv version; author copy: https://cs.brown.edu/people/pfelzens/papers/lsvm-pami.pdf
- [Shalev-Shwartz 2011] S. Shalev-Shwartz, Y. Singer, N. Srebro, A. Cotter, "Pegasos: Primal Estimated sub-GrAdient SOlver for SVM", Mathematical Programming 127(1), 2011. No arXiv version; author copy: https://home.ttic.edu/~nati/Publications/PegasosMPB.pdf
- [Girshick 2014] R. Girshick, J. Donahue, T. Darrell, J. Malik, "Rich feature hierarchies for accurate object detection and semantic segmentation", CVPR 2014. arXiv:1311.2524, https://arxiv.org/abs/1311.2524 (the arXiv version is the extended paper; appendix letters refer to it)
- [Shrivastava 2016] A. Shrivastava, A. Gupta, R. Girshick, "Training Region-based Object Detectors with Online Hard Example Mining", CVPR 2016. arXiv:1604.03540, https://arxiv.org/abs/1604.03540
- [Hoiem 2006] D. Hoiem, A. A. Efros, M. Hebert, "Putting Objects in Perspective", CVPR 2006. No arXiv version; author copy: https://dhoiem.cs.illinois.edu/publications/hoiem_cvpr06.pdf
- [Dollár 2012] P. Dollár, C. Wojek, B. Schiele, P. Perona, "Pedestrian Detection: An Evaluation of the State of the Art", IEEE TPAMI 2012. No arXiv version; author copy: https://pdollar.github.io/files/papers/DollarPAMI12peds.pdf
