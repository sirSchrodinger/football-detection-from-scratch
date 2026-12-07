# Method 4: a single-shot CNN (heat map + box size at stride 4)

**Recommendation**
- **Heads.** Put CenterNet-style heads on the benchmarked stride-4 trunk: one centre heat-map
  channel, two size channels and two offset channels. That is five output channels, the same
  count the benchmark already times.
- **Heat-map targets.** Elliptical Gaussians (TTFNet kernel) with the centre cell set to 1.
  The loss is the penalty-reduced focal loss ($a = 2$, $b = 4$) divided by the number of
  players.
- **Size head.** It predicts geometry-normalised targets, $t_h = \log(h/h_c)$ and
  $t_r = \log(w/\kappa h)$, relative to the camera prior at the cell, with L1 loss. The offset
  head also uses L1.
- **Input.** Run on geometry-normalised tiles where players are 32–48 px tall.
  - The trunk's receptive field is 47×47 px (measured), while near players are up to ~220 px
    tall on our cameras.
  - Tiles also make the input 4–12× smaller than the frame at 48 px.
- **Decoding.** Take 3×3 max-pool peaks and keep the top K. NMS is only needed where tiles
  overlap.
- **FCOS** works on normalised tiles too, but it needs regression ranges or several levels,
  and it has more ambiguous training locations in crowds. Keep it as an optional comparison.
- **YOLO.** YOLOv1's coarse grid is the wrong tool here. The proposal's "YOLO-style anchor
  head with k-means anchors" makes sense if the k-means runs on prior-normalised sizes: the
  anchors then describe posture, not distance.

Derivatives: [gradients.md](gradients.md) §5 (penalty-reduced focal), §9 (log-ratio L1, Laplace),
§10 (IoU family, FCOS distances). All are checked.

## 1. The trunk as benchmarked

`course/tools/bench.py`, `m4_trunk(c)`:

1. conv 3×3 stride 2 (3 → c/2)
2. conv 3×3 s2 (→ c)
3. conv 3×3 s1 (→ c)
4. conv 3×3 s2 (→ 2c)
5. conv 3×3 s1 (→ 2c)
6. nearest ×2 upsampling
7. conv 3×3 s1 (→ c)
8. conv 1×1 (→ 5)

Each 3×3 conv is followed by BatchNorm and SiLU. The output stride is 4.

Measured on the RTX 4060 Ti with CuPy (`course/reports/gpu_suite.md`, 28 Sep). Each row is
one training step (forward, loss, backward, AdamW):

| width c | params | input (N×3×H×W) | ms / step | images / s | memory pool |
|---|---|---|---|---|---|
| 32 | 88,629 | 16 × 288 × 512 | 141 | 113.3 | 2.8 GB |
| 32 | 88,629 | 32 × 288 × 512 | 310 | 103.1 | 5.6 GB |
| 32 | 88,629 | 8 × 544 × 960 | 279 | 28.7 | 5.0 GB |
| 64 | 352,357 | 8 × 544 × 960 | 565 | 14.2 | 9.0 GB |
| 96 | 791,189 | 8 × 544 × 960 | 826 | 9.7 | 14.1 GB |
| 32 | 88,629 | 2 × 1088 × 1920 | 289 | 6.9 | 5.0 GB |

- **Throughput.** Width 32 processes 15–17 Mpx/s in training. Memory limits the batch before
  time does: width 64 at batch 16 × 960×544 is out of memory. The course README also notes
  that the 3×3 stride-1 backward takes ~5× its forward.
- **Receptive field.** 47×47 px, measured by backpropagating a single output cell through
  the course's own layers (`checks/receptive_field.py`). It matches the analytic count:
  39 px at stride 8, plus one stride-8 cell for the 3×3 conv after the upsampling.

The receptive field is the crux. At 960×544 our players are ~17–110 px tall; at full
resolution they are 35–220 px. A 47 px window on a 110 px player sees about the torso. From
that the network can find the centre, but it cannot measure the height. The prior can supply
the height, as §4 describes.

## 2. CenterNet, as published

From "Objects as Points" [Zhou 2019, §3–4], and CornerNet for the loss [Law & Deng 2018, §3.2]:

- **Stride.** $R = 4$ ("the default output stride of R = 4 in literature").
- **Centre target.**
  - A ground-truth centre $p$ maps to the cell $\tilde p = \lfloor p/R\rfloor$.
  - Every object is splatted with $Y_{xy} = \exp\!\big(-\frac{(x-\tilde p_x)^2 + (y - \tilde p_y)^2}{2\sigma_p^2}\big)$, where
    $\sigma_p$ is "an object size-adaptive standard deviation" taken from CornerNet.
  - Where Gaussians of the same class overlap, the element-wise maximum is kept.
- **Heat-map loss.** Penalty-reduced focal loss, $a = 2$, $b = 4$, divided by the number of
  objects $N$ ([gradients §5](gradients.md)).
- **Offset.** $\hat O$ at $\tilde p$. The loss is L1 on $\hat O - (p/R - \tilde p)$, only at centre
  cells, with $\lambda_{off} = 1$.
- **Size.** L1 on the raw pixel size $s_k = (x_2 - x_1, y_2 - y_1)$ at the centre, with
  $\lambda_{size} = 0.1$: "We do not normalize the scale and directly use the raw pixel
  coordinates."
- **Heads.** For each output type, a 3×3 conv, then ReLU, then a 1×1 conv, all on one
  shared backbone.
- **Decoding.** Keep responses that are ≥ their 8 neighbours, and take the top 100.
  - The box is $(\hat x + \delta\hat x - \hat w/2,\ \hat y + \delta\hat y - \hat h/2,\ \hat x + \delta\hat x + \hat w/2,\ \hat y + \delta\hat y + \hat h/2)$.
  - The peak test "can be implemented efficiently on device using a 3 × 3 max pooling
    operation".
- **NMS.** Not used. Adding it moved DLA-34 (flip test) from 39.2 to 39.7 AP and left
  Hourglass-104 at 42.2 [Zhou 2019, §6.1.1].

Their ablations, also §6.1.1:
- **Size weight.** $\lambda_{size}$ = 0.2, 0.1 and 0.02 give 33.5, 36.3 and 35.4 AP. Large
  weights hurt because raw sizes range up to $w/R$ and $h/R$.
- **Size loss.** L1 beats smooth L1 (36.3 vs 33.9 AP).
- **Several sizes per centre.** A "multiple 'anchor' version" regressing more than one size
  per centre "did not yield any success".
- **Centre collisions.** On COCO at stride 4, 614 object pairs of 860,001 objects share a
  centre (< 0.1 %).

On our six training cameras (detector boxes): 0.00 % of boxes share a stride-4 centre cell
with another box, and at most 1.9 % at stride 8 (`checks/geometry_fit_proposals.py`).

In our code, `course.nn.MaxPool2d` has no padding. Pad the heat map by one cell with $-\infty$,
pool 3×3 with stride 1, then take peaks = (H == pooled) & (H ≥ threshold).

## 3. The Gaussian for tall, thin players

**Three kernels:**
- **CornerNet** picks a radius $r$ such that "a pair of points within the radius would
  generate a bounding box with at least t IoU with the ground-truth annotation", with
  $t = 0.3$ and $\sigma = r/3$ [Law & Deng 2018, §3.2]. It is round, and it was designed for
  corners.
- **CenterNet** reuses that size-adaptive $\sigma$.
- **TTFNet** uses an elliptical kernel, $\sigma_x = \alpha w/6$ and $\sigma_y = \alpha h/6$, with
  $\alpha = 0.54$ and $w, h$ in feature-map units. The centre is forced into the cell
  $\lfloor x/r\rfloor$ as in CenterNet [Liu 2020, §"Object Localization"]. Players are about
  2.3× taller than wide, so the ellipse fits their shape.

**What the TTFNet kernel means in output cells** ($R = 4$):
- $\sigma_y = 0.54\,h/24 = 0.0225\,h$ cells and $\sigma_x = 0.0097\,h$ cells, for $h$ in input px.
- On a canonical 48 px tile: $\sigma_y = 1.08$ and $\sigma_x = 0.46$ cells, a bump about 2 cells
  tall and 1 wide.
- For a 17 px far player on a 960×544 full frame: $\sigma = 0.38 \times 0.16$ cells. That is a
  single hot cell, and its neighbours get no penalty reduction at all.

**Penalty reduction does little for small objects.** CornerNet's ablation: 32.9 AP with no
penalty reduction, 35.6 with a fixed radius of 2.5, 38.4 with the object-dependent radius.
But AP on small objects went 19.0 → 18.7 → 18.6 [Law & Deng 2018, §4.4.3, table 2]. The gain
is on medium and large objects. On geometry tiles every player is medium-sized in the
network's input, so all players get the benefit. This is one more argument for tiles.

## 4. Size and offset targets with the camera prior (our design)

**Centre cell and offset.**
- Centre cell $(i, j) = \lfloor(x_c, y_c)/R\rfloor$.
- Offset target $(x_c/R - i,\ y_c/R - j) \in [0, 1)^2$, L1 loss (as CenterNet).

**Size.** The targets are relative to the camera prior at that cell
([geometry §b](geometry_regression.md)):

$$t_h = \log\frac{h}{h_c(\text{cell})},\qquad t_r = \log\frac{w}{\kappa h},\qquad \hat h = h_c\,e^{\hat t_h},\quad \hat w = \kappa\hat h\,e^{\hat t_r}.$$

- $h_c$ is the centre-anchored prior, evaluated at the cell's centre and mapped to tile
  pixels. Precompute it once per camera on the output grid. It is a constant, not a function
  of the prediction.
- L1 on $\hat t - t$ has gradient $\mathrm{sign}(\hat t - t)$ ([gradients §9](gradients.md)).
- On a tile $h_c \approx h_0$ up to the prior's ±10 % variation inside the tile, and the
  targets are $O(0.1)$. Start with $\lambda_{size} = 1$. CenterNet's 0.1 compensated for
  pixel-sized targets, and we no longer have those.

**Regressing at more than the centre cell (option).** TTFNet treats every cell inside the
Gaussian area as a regression sample. Each is weighted by $\log(\text{area})$ times its
normalised Gaussian value, and it uses a GIoU loss on the decoded box [Liu 2020, eqs. 5–7].
On canonical tiles a player's ellipse has only a few cells, so the gain is modest; ablate it.

**Occlusion** ([geometry §d](geometry_regression.md)):
- For an occ-2 player, multiply the heat-map loss by 0 over its Gaussian support. This is
  the ignore mask; its gradient is checked.
- Give its size and offset losses weight 0.5, or use the Laplace NLL with a learned scale.

## 5. Extra input channels

- **Prior channel**, $\log(h_p(x, y)/h_0)$, concatenated to RGB. This is CoordConv's device of
  giving the convolution "access to its own input coordinates through the use of extra
  coordinate channels" [Liu R. 2018]. Here the coordinate is the physically meaningful one: the
  expected scale.
  - It matters most when running on the full frame.
  - On geometry tiles it is nearly constant, and then redundant.
- **Background difference** from method 1. The proposal promises this ablation. It should
  help with stationary players and dark shirts at night.
  - Implemented (11 Oct) in its simplest form, the three-frame difference of the ±1 s context
    frames, as a fourth input channel whose stem column starts at zero; method 1's GMM
    probability is the second variant: [motion_channel.md](motion_channel.md),
    preregistration `docs/prereg/A1-L2-hareket-kanali.md`.

## 6. FCOS, for comparison

As published [Tian 2019, §3; v5 on arXiv]:
- **Positives.** Every location inside a ground-truth box is positive. Its targets are the
  distances $(l^*, t^*, r^*, b^*)$ to the four sides. A location inside several boxes regresses
  the smallest one.
- **Loss.**
  - $L = \frac{1}{N_{pos}}\sum L_{cls} + \frac{\lambda}{N_{pos}}\sum_{pos}L_{reg}$, with focal
    loss for classification, the UnitBox IoU loss for regression, and $\lambda = 1$.
  - Distances come out of $\exp$ (later $\exp(s_ix)$ with a trainable $s_i$ per level).
  - At inference, locations with $p > 0.05$ are kept.
- **Centre-ness.**
  $c^* = \sqrt{\frac{\min(l^*, r^*)}{\max(l^*, r^*)}\cdot\frac{\min(t^*, b^*)}{\max(t^*, b^*)}}$,
  trained with BCE. At test time it is multiplied with the class score.
  - It raised AP from 33.5 to 37.1.
  - Computing it from the predicted distances instead did not help (33.5).
- **Pyramid levels.** An FPN with levels P3–P7 (strides 8–128), each with a regression
  range. The limits $m_2 \dots m_7$ are 0, 64, 128, 256, 512 and ∞.
  - Ambiguous positives were 23.16 % of positives with only P4, and 7.14 % with FPN.

**On our single stride-4 level:**
- **Imbalance across sizes.** Every cell inside a player is positive. A 200×86 px near
  player has ~1,000 positive cells and a 20 px far player ~10, so near players dominate the
  regression loss unless the samples are reweighted. Geometry tiles fix most of this: every
  player becomes ~48 px, i.e. ~60 cells.
- **Ambiguity in crowds.** With one level, overlapping players cannot be separated by scale
  as FPN does. In goal-mouth crowds many cells lie inside two boxes and go to the smaller one.
  CenterNet uses only the centre cell, and on our cameras those almost never collide.
- **Distance range.** At full resolution distances reach ~110 px. On tiles they are at most
  ~0.6 $h_0$, fine for $\exp$.
- **Gradients.** The IoU loss through $\exp$ distances is checked ([gradients §10.3](gradients.md)).

Verdict: viable on tiles, but more machinery for the same job. Implement it only if there is
time after CenterNet works.

## 7. YOLOv1 and v2, for comparison

**YOLOv1** [Redmon 2016, §2]:
- **Grid.** An $S\times S$ grid ($S = 7$, $B = 2$ boxes per cell on VOC). The cell containing
  an object's centre is responsible for it, and among its $B$ predictors the one with the
  highest current IoU is.
- **Loss.** Sum-squared error with $\lambda_{coord} = 5$ and $\lambda_{noobj} = 0.5$. The network
  predicts $\sqrt w, \sqrt h$ so that errors on large boxes weigh less. NMS "adds 2-3 % in mAP".
- **Stated limitation.** Each cell predicts two boxes and one class, so "our model struggles
  with small objects that appear in groups, such as flocks of birds" (§2.4). That is exactly
  our far players in a crowd, at stride 32.

**YOLOv2** [Redmon 2017, §2]:
- **Anchors.** Anchor shapes come from k-means on the training boxes with
  $d(\text{box}, \text{centroid}) = 1 - \mathrm{IoU}(\text{box}, \text{centroid})$ and $k = 5$.
  Five such priors matched nine hand-picked anchors (average IoU 61.0 vs 60.9).
- **Direct location prediction.** $b_x = \sigma(t_x) + c_x$, $b_y = \sigma(t_y) + c_y$,
  $b_w = p_we^{t_w}$, $b_h = p_he^{t_h}$ and $\sigma(t_o) = \Pr(\text{object})\cdot\mathrm{IoU}$.
  Together with dimension clusters this improved YOLO "by almost 5 %" over its anchor-box
  version.

**For us.** At stride 4 a grid cell almost never holds two players, so the per-cell
competition YOLO was built around disappears, and CenterNet is the cleaner version of a fine
grid. For the promised anchor-head variant:
- run k-means (1 − IoU, centred boxes) on prior-normalised sizes $(w/\kappa h_c,\ h/h_c)$ instead
  of pixel sizes;
- the clusters are then posture modes (standing, crouching, lying, a diving goalkeeper),
  because distance has been divided out;
- the anchor at a cell is the cluster size times the prior there.

Given CenterNet's failed multi-size attempt, expect a small effect. The interesting output is
the posture clusters themselves.

## 8. Recommended configuration (a starting point to tune on validation venues)

| item | choice | why |
|---|---|---|
| input | geometry tiles at $h_0$ = 48 px (32 px as ablation), overlapping by one prior height; RGB | RF 47 px covers the player; one scale; 4–12× fewer pixels than the frame |
| trunk | `m4_trunk(c=32)` (88.6k params); c = 64 if it underfits | measured throughput |
| output | the existing 1×1 conv to 5 channels: heat-map logit, 2 offsets, $\hat t_h$, $\hat t_r$ | same cost as benchmarked |
| heat-map bias init | $-\log((1-\pi)/\pi)$, $\pi = 0.01$ | without it plain cross-entropy diverged in RetinaNet [Lin 2017, §5.1] |
| targets | TTFNet ellipse, $\alpha = 0.54$, centre cell = 1 | tall players, sub-cell far players |
| loss | $L_k + 1\cdot L_{size} + 1\cdot L_{off}$, $N$ = players in the tile (min 1) | normalised targets |
| occlusion | occ 2: heat-map ignore mask; size/offset weight 0.5 (or Laplace NLL) | geometry §d |
| optimiser | AdamW with cosine schedule and warm-up (`course/optim.py`) | exists |
| decoding | pad −∞, 3×3 max-pool peaks, top 50 per tile, map back, keep if the foot is in the tile core, NMS 0.7 on overlaps | CenterNet decoding |

**Cost (estimate, not measured).**
- At $h_0 = 48$ the tiles hold 0.08–0.26 of each camera's frame, i.e. 0.25–0.54 Mpx on our six
  cameras.
- At 15–17 Mpx/s training throughput that is roughly 30–70 frames of training data per
  second, before tiling overhead.
- Full frames at 960×544: 28.7 frames/s, with near players ~100 px and far players ~17 px.

**Pretraining on SoccerTrack v2** is allowed by the TA's rules (CC BY 4.0 per MASTER_PLAN
§3.3; https://huggingface.co/datasets/atomscott/soccertrack-v2). Two points before mixing it
in:
- its camera is different (fixed, panoramic 4K per the MASTER_PLAN), so it needs its own
  prior;
- its box convention (visible extent or full body) is not verified here. Check it before
  training against our amodal targets.

Report with and without pretraining, as agreed with the TA.

**Ablations, in priority order:**
1. tiles vs full frame;
2. $t_h$ vs raw $\log h$ vs raw pixel size with $\lambda_{size} = 0.1$ (CenterNet);
3. occ-2 as ignore vs positive;
4. TTFNet vs CornerNet kernel;
5. prior channel;
6. background-difference channel;
7. c = 32 vs 64;
8. CenterNet vs FCOS head;
9. pretraining.

Metrics as in geometry §e: AP by height bucket and day/night, AP75 and mAP for
localisation, and the label-efficiency curve.

## 9. Self-training (S1, stretch)

Unlabelled frames of the training venues can be added to training with pseudo-labels from our own EMA-last
model: a three-view gate (the score, the A1 motion map, the camera's size law) decides which detections are
boxes, which are ignored (heat-map mask 0, the mechanism of §3 for ignored players) and where the frame is
background; the loss is $L_{lab} + 0.5\,L_{ps}$ with separate normalisers. Derivation, worked examples and
checks: [self_training.md](self_training.md); preregistration: `docs/prereg/S1-L3-oz-egitim-uc-gorus.md`.

## References

- [Zhou 2019] X. Zhou, D. Wang, P. Krähenbühl, "Objects as Points", 2019. arXiv:1904.07850, https://arxiv.org/abs/1904.07850
- [Law & Deng 2018] H. Law, J. Deng, "CornerNet: Detecting Objects as Paired Keypoints", ECCV 2018. arXiv:1808.01244, https://arxiv.org/abs/1808.01244 (section and table numbers refer to the arXiv version)
- [Liu 2020] Z. Liu, T. Zheng, G. Xu, Z. Yang, H. Liu, D. Cai, "Training-Time-Friendly Network for Real-Time Object Detection", AAAI 2020. arXiv:1909.00700, https://arxiv.org/abs/1909.00700
- [Tian 2019] Z. Tian, C. Shen, H. Chen, T. He, "FCOS: Fully Convolutional One-Stage Object Detection", ICCV 2019. arXiv:1904.01355 (v5), https://arxiv.org/abs/1904.01355; CVF: https://openaccess.thecvf.com/content_ICCV_2019/html/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.html
- [Redmon 2016] J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", CVPR 2016. arXiv:1506.02640, https://arxiv.org/abs/1506.02640; CVF: https://openaccess.thecvf.com/content_cvpr_2016/html/Redmon_You_Only_Look_CVPR_2016_paper.html
- [Redmon 2017] J. Redmon, A. Farhadi, "YOLO9000: Better, Faster, Stronger", CVPR 2017. arXiv:1612.08242, https://arxiv.org/abs/1612.08242
- [Lin 2017] T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár, "Focal Loss for Dense Object Detection", ICCV 2017. arXiv:1708.02002, https://arxiv.org/abs/1708.02002
- [Liu R. 2018] R. Liu et al., "An Intriguing Failing of Convolutional Neural Networks and the CoordConv Solution", NeurIPS 2018. arXiv:1807.03247, https://arxiv.org/abs/1807.03247
- [Yu 2016] J. Yu et al., "UnitBox: An Advanced Object Detection Network", ACM MM 2016. arXiv:1608.01471, https://arxiv.org/abs/1608.01471
