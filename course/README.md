# course/: detection from scratch in NumPy/CuPy

Player detection in fixed-camera amateur five/seven-a-side football video, four methods written
from scratch. This started as my term project for a machine-learning course, whose rules were:

1. No ready-made model or ML library (no torch/jax/tensorflow/sklearn/scipy).
2. Every model and training algorithm written by hand; **all parameter derivatives computed and
   applied by our own code**, no autograd.
3. CuPy allowed as a NumPy drop-in for the GPU, under the same rules.

How the code enforces them:

| rule | enforcement |
|---|---|
| no ML/autograd imports | `tests/test_rules.py` parses every `.py` under `course/` and fails on any import outside NumPy/CuPy and a short list of standard-library modules, dynamic imports included. OpenCV is banned too: it ships HOG, SVM and a GMM background subtractor, i.e. methods 1-2. Video is decoded outside `course/`. Negative controls check that each kind of violation is caught. |
| hand-written derivatives are correct | `gradcheck.py` + `tests/test_gradcheck_*.py`: every layer and loss against central finite differences in float64. `python -m course.tools.gradcheck_report` writes the table. |
| the checker itself works | `tests/test_gradcheck_negative.py`: deliberately broken backward passes (bias counted twice, flipped conv kernel, a missing BatchNorm term, a 0.1 % ReLU leak, a 0.1 % loss-scale error) must fail. |
| NumPy and CuPy agree | `tests/test_backend.py` (GPU only, `HALISAHA_TEST_CUPY=1`). |

Some docstrings and notes point to `docs/prereg/`, `reports/` or `MASTER_PLAN`. Those are planning and result files of
the private working repo; they aren't published.

## Layout

```
backend.py        numpy|cupy switch (B.xp, B.xp_of, B.to_numpy); CPU-seeded init
nn/module.py      Parameter, Module (forward/backward/params/state_dict), Sequential
nn/functional.py  im2col / col2im (strided slices, exact adjoints), stable sigmoid/softplus
nn/layers.py      Linear, Conv2d, MaxPool2d, GlobalAvgPool2d, BatchNorm1d/2d, ReLU,
                  LeakyReLU, Sigmoid, Tanh, SiLU, Flatten, Upsample, Dropout, Identity
nn/losses.py      softmax CE, BCE-with-logits, focal, penalty-reduced focal (CenterNet),
                  weighted L1, MSE, smooth-L1, hinge, GIoU, DIoU
optim.py          SGD (+momentum, Nesterov), Adam, AdamW, grad clipping, cosine/step LR
ema.py            FP32 moving average of the weights (EMA-last) and batch-norm statistics
                  re-estimated for it (docs/methods/ema_last_step.md)
gradcheck.py      finite-difference checker with a roundoff-aware tolerance
bgmodel/          method 1: per-pixel GMM fitted by EM + online Stauffer–Grimson,
                  morphology, connected components, blob boxes
centernet/        method 4: CenterNet on the stride-4 trunk (optional stride-16 stage and
                  U-Net skip), heads for centre heat map, offset, size and a three-point
                  pose (head, two feet); TTFNet targets with ignore masks, peak decoding,
                  SNIP pyramid detection on whole frames, scale-normalised training crops
proposals/        method 3: method-1 blobs re-anchored with the camera prior + geometry windows on a
                  foot-point grid, 64x32 crops, the benchmarked crop classifier with a box head on
                  its spatial features, 2-class CE + smooth L1 / GIoU / DIoU, proposal recall
                  (tools/m3_proposals.py, train_m3.py, eval_m3.py; docs/methods/m3_proposals_cnn.md)
hog/              method 2: HOG (Dalal & Triggs at half scale, trilinear votes, L2-Hys),
                  Pegasos linear SVM with a dual certificate, logistic regression by
                  gradient descent, pyramid or camera-prior windows scored as one
                  convolution, hard-negative mining (docs/methods/m2_hog_linear.md)
engine/           the training engine on the GPU: our own CUDA kernels (kernels/*.cu, loaded with CuPy's
                  NVRTC) for implicit-GEMM convolution (forward, backward-data, backward-weight; no im2col
                  in memory), batch norm fused with residual add and activation (forward and backward),
                  bilinear resize and its adjoint, the pitch-line loss, and one flat AdamW with clipping
                  and loss scaling; mixed precision (float16 storage, float32 accumulation and master
                  weights); every kernel also instantiated for float32/float64 (see "Engine" below)
eval/             IoU, NMS, AP (VOC all-point, COCO 101-point), mAP@[.5:.95],
                  ignore regions and height-based size ranges
io/               .npz frame loading, PNG writer (zlib), box drawing, area+bilinear
                  resampling — NumPy + stdlib
tools/            gradcheck_report.py, train_centernet.py, infer_centernet.py,
                  train_hog.py
tests/            pytest suite (CPU by default)
```


Method 4 as built (29 Sep) differs from docs/methods/m4_single_shot.md §8 in one
point: scale comes from an image pyramid with SNIP-style valid ranges (players
trained at 28-64 px, detections kept per scale only in 20-96 px) and a constant
48 px size anchor, not yet from the per-camera geometry prior; the prior is the
first ablation to add. Data arrays come from data_tools/coco_to_centernet.py (any COCO-format boxes; we pretrained on SoccerTrack v2, CC BY 4.0).

## Engine (1 Oct 2026)

`course/engine` makes training steps fast without leaving the rules: the kernels are ours (CUDA C++ files under
`engine/kernels/`, each documented at its top, compiled by CuPy's NVRTC), cuBLAS is not needed, and no library
convolution (cuDNN, cupyx) is used. The layers keep their hand-written backward passes; with `engine.enable()`
(or float16 inputs) `Conv2d`/`LeanConv2d`, `BatchNorm`, `SiLU`/`ReLU`, the bilinear `Resize`, the pitch-line
`ConvBN`/`Res` blocks and the loss dispatch to the kernels, and the reference code stays what the gradient checks
and the parity tests compare against.

```python
from course import engine
from course.engine.optim import FlatAdamW
engine.enable(); net.half()                  # mixed precision (PitchLineNet, CenterNet; engine.fuse(net) for
opt = FlatAdamW(net.parameters(), lr, weight_decay=1e-4, max_norm=5.0)   # a Sequential's BN + activation)
```

- layout: NCHW (the implicit GEMM reads runs of pixels of one channel, coalesced along W; cuDNN, by contrast,
  converts NCHW to NHWC and back around its kernels: 14 % of the PyTorch reference's GPU kernel time in the
  1 Oct profile);
- precision: float16 activations and gradients, float32 accumulation (tensor cores), batch-norm statistics,
  logits and loss in float32, float32 master weights with per-step float16 copies, dynamic loss scaling;
- checks: `tests/test_engine.py` (GPU, `HALISAHA_TEST_CUPY=1`): float64 gradient checks of every kernel with a
  negative control each, float32 parity with the reference code, float16 against float64, the whole network;
  `tests/test_engine_index.py` (CPU): the kernels' im2col index arithmetic emulated in NumPy;
- trainer: `python -m course.tools.train_centernet --engine fast`. The pitch-line trainer and the scripts that made
  the speed tables are not in this repo.

## Conventions

- Tensors are NCHW; training runs in float32, gradient checks in float64.
- Boxes are `[x1, y1, x2, y2]` in pixels, `x2`/`y2` exclusive.
- Size buckets for evaluation use box **height** (players shrink with distance).
- Backprop contract: `backward(dout)` adds into `param.grad` and returns
  `dL/dinput`; call `zero_grad()` before each step. Composite models call their
  layers' `backward` in reverse order by hand — there is no graph.

## Running

```bash
python -m pytest course/tests -q            # CPU
python -m course.tools.gradcheck_report     # writes course/reports/gradcheck.md
HALISAHA_TEST_CUPY=1 python -m pytest course/tests -q    # also the GPU parity and engine tests
```

## Notes from the gradient checks

- The gradient of a convolution bias placed directly before BatchNorm is exactly zero (BatchNorm
  subtracts every per-channel constant). The check shows it (relative error 1.0 on a 1e-11
  absolute error). Such biases should be off (`bias=False`).
- Relative error alone misleads for entries whose true derivative is near zero (BatchNorm input
  gradients sum to zero per channel), so the checker also reports the floating-point roundoff
  floor of the finite difference; the negative controls show that real bugs sit orders of
  magnitude above it.
