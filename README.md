# football-detection-from-scratch

[![tests](https://github.com/sirSchrodinger/football-detection-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/sirSchrodinger/football-detection-from-scratch/actions/workflows/ci.yml)

Finds and tracks the players in amateur five/seven-a-side football filmed by fixed venue cameras. The detector,
the tracker, the metrics and the GPU engine are written from scratch in NumPy and CuPy: no PyTorch, no autograd, no
OpenCV in the model code. Every layer's backward pass is written by hand and checked against finite differences, and
the GPU path runs on CUDA kernels written for this project.

On my own hand-labelled validation frames the detector reaches 0.92 AP50, and one training step of the pitch-line
network takes as long as the same step in PyTorch ([numbers and their conditions](#results)).

![A drawn football scene with a box and a trail for each tracked player](docs/quickstart.png)

## Quick start

No GPU and no data needed, only NumPy and pytest:

```bash
git clone https://github.com/sirSchrodinger/football-detection-from-scratch.git && cd football-detection-from-scratch
pip install -r requirements.txt
python -m examples.quickstart
```

It draws a small made-up match, trains the detector on it from zero, finds and tracks the players in a 6-second
clip and scores both. The picture above is its output. It took 25 to 105 seconds on my machine, depending on how
busy the CPU was. With the default seed: AP50 0.961, HOTA 0.695, 11 tracks for 10 players. Drawn players are easy,
so this only shows that the code learns and tracks.

It began as my term project for a machine-learning course, where the rule was: no ML library,
compute every derivative yourself. The same code also had to be license-clean and cheap to run for
another project of mine, so I kept building on it.

## What's in here

| folder | what |
|---|---|
| `course/nn`, `course/optim.py`, `course/gradcheck.py` | layers, losses and optimisers with hand-written backward passes; a finite-difference checker whose own negative controls must fail |
| `course/engine` | the GPU engine: implicit-GEMM convolution (forward, backward-data, backward-weight) on tensor cores, fused BatchNorm + residual + activation, mixed precision, one flat AdamW |
| `course/bgmodel` | method 1: per-pixel Gaussian mixture fitted by EM, blobs |
| `course/hog` | method 2: HOG + linear SVM (Pegasos) or logistic regression, hard-negative mining |
| `course/proposals` | method 3: candidate boxes + a small CNN |
| `course/centernet` | method 4: a CenterNet-style single-shot detector (centre heat map, offset, size) |
| `course/eval` | IoU, NMS, AP (VOC all-point and COCO 101-point), AP50 / AP75 / mAP |
| `tracking/track` | ByteTrack-style tracker in pixels, and one on the pitch plane in metres; kit-colour appearance; learned identity cues |
| `tracking/eval` | MOTA, IDF1 and HOTA written from their definitions, and a synthetic detector for testing trackers |
| `tracking/solve` | our own Hungarian assignment (replaces SciPy's) |
| `docs/methods` | the derivations: gradients of every layer, and one note per method |

`course/README.md` has the layout of the detection code and the rules it enforces on itself.

## Results

Detection numbers are on my own hand-labelled frames, which I can't publish. They are development
numbers, not the held-out test set.

- **Detection, AP50, October and November 2026.** 50 validation frames (592 boxes) from 11 venues that are not
  in the training set, all labelled by hand without detector suggestions. Training set: 108 frames,
  1,063 boxes, 48 venues. The November row uses other frames, see below.

  | method | AP50 | note |
  |---|---|---|
  | 1. background GMM | 0.061 | 0.085 with a per-camera size prior |
  | 2. HOG + linear SVM | 0.663 | on a different 32-frame set; logistic regression 0.590 |
  | 3. proposals + small CNN | 0.619 | one seed, 95 % interval 0.568-0.674 |
  | 4. single-shot CNN, pretrained + fine-tuned | 0.867 | mean of 8 models; AP75 0.492, mAP 0.478 |
  | 4, five models fused (WBF) | 0.897 | exploratory |
  | 4, four seeds fused (WBF), 26 Nov | 0.918 | 32 validation frames, 315 boxes; 95 % interval 0.867-0.959 |

  The November row is a development number like the others: both frame sets were scored many times while I
  worked. I drew 15 of the 32 frames from nothing and corrected a detector's proposals on the other 17, which can favour a
  similar detector. The 32 frames come from 16 venues that aren't in training; five of them, all empty, were left out because there was no
  camera calibration for them. The four models were fine-tuned in mid-October on 149 frames (1,238 boxes, 55 frames
  empty). They run the way my live version runs them: the pitch is cut into strips so that near and far players
  come out at a similar size, and that part is not in this repo. On the 50 frames of the other rows the same
  setup gets 0.903 (0.869-0.930). So what changed since October is the fusing and the strips, not the network.

  Method 4 is pretrained with the same code on SoccerTrack v2 (public, CC BY 4.0) and fine-tuned on
  my frames. Without pretraining, at 10 % of the labels it reaches 0.467 AP50 against 0.618 with it
  (3 seeds, 32 frames, 4 Oct 2026).
- **Gradients, 1 Oct 2026.** Every layer and loss passes a float64 central-difference check, and the
  deliberately broken versions (bias counted twice, flipped kernel, a missing BatchNorm term, a 0.1 %
  ReLU leak, a 0.1 % loss-scale error) fail it.
- **Speed, 1 Oct 2026.** One training step of a pitch-line segmentation network (batch 6 at 1024x576,
  RTX 4060 Ti, both timed under one protocol): 0.158 s compute-only with the engine against 0.157 s
  for PyTorch on the same card, and 0.171 s against 0.190 s with data loading. Before the kernels
  the same step took 0.958 s. That network is the best case; for method 4 I only have our own
  before/after (0.043 -> 0.028 s per step at batch 8, 544x960), no PyTorch twin.
- **Tracking, 29 Sep 2026.** On SoccerTrack v2 (public), with a synthetic detector built from the
  ground truth (controlled misses, jitter, false positives), averaged over 18 noise settings and
  three seeds, two held-out 4-minute clips: HOTA 0.466 +- 0.004, IDF1 0.497, MOTA 0.864. With
  ByteTrack's MOT17 settings the same tracker gets HOTA 0.406. With perfect detections it keeps all
  44 identities (IDF1 0.945). The metrics agree with TrackEval to 2e-16 and with py-motmetrics
  exactly on those sequences. About 1.9 s per 4-minute clip in one CPU process.

## Limits

- The detection evaluation is small: 50 frames from 11 venues, and 32 from 16. The intervals are wide.
- Identities break. With 10 % missed detections the tracker ends up with about 2.7 identities per
  player in 4 minutes, and on real match video it is worse. A learned appearance embedding separated
  same-team neighbours better than kit colour (AUC 0.868 vs 0.776) and still made the tracking
  worse when I plugged it in (HOTA 0.522 vs 0.655 on my validation clips, 15 Oct). That is open.
- The tracking numbers above were measured with the first version of the tracker. The code here is
  the December 2026 version of the same modules (own Hungarian instead of SciPy's, the pitch-plane
  tracker added); its tests pass, but I haven't re-run that benchmark on this exact copy.
- The CUDA engine is tuned for one card (RTX 4060 Ti). It is correct elsewhere (the tests check it
  against float64), but not necessarily fast.

## Running it

```bash
pip install -r requirements.txt          # numpy + pytest; cupy optional
python -m pytest -q                      # CPU tests: gradient checks, metrics, trackers, rules (a few minutes)
python -m course.tools.gradcheck_report  # the gradient-check table
```

Your own data: boxes in COCO format plus images. Convert once (this step may use OpenCV; the model
code never does), then train and evaluate:

```bash
pip install opencv-python-headless        # only for the conversion
cp config.example.env config.env          # HALISAHA_DATA = your data directory
python -m data_tools.coco_to_centernet --out data/my_export \
    --part train=ann/train.json:img/train --part val=ann/val.json:img/val
python -m course.tools.train_centernet --data data/my_export --parts train --val-parts val \
    --out runs/m4 --c 64 --xp cupy --engine fast          # needs an NVIDIA GPU and CuPy

# without a GPU: a small network, to see that your data loads and the loss goes down
python -m course.tools.train_centernet --data data/my_export --parts train --val-parts val \
    --out runs/small --xp numpy --c 16 --crop 96 --batch 8 --steps 200 --warmup 20 --eval-scales 1.0
```

The full-size network on a CPU took about 10 s per step here, so that is not a real option.

`python -m course.tools.train_centernet --help` lists the options (pretraining with `--init`, EMA,
the scale pyramid). For tracking, `tracking.track.tracker.track_sequence` takes MOT-style rows
`[frame, x, y, w, h, score]` and `tracking.eval.mot` scores the result against ground truth.

## Built with AI coding agents

This was built together with AI coding agents (Claude, by Anthropic), and I'm glad it was. Nearly every
commit in the original repositories carries a Claude co-author line. Who did what:

- **Me:** the project and its direction, the rules (from scratch, no autograd, license-clean), the
  labels (the 50 validation frames and the test frames drawn by hand without any detector suggestion;
  training frames corrected from a detector's proposals, a step the course allowed as data preparation;
  the 32-frame set is mixed, see Results), deciding what counts as a result, and learning the
  derivations well enough to defend them.
- **The agents:** most of the code, the CUDA kernels, the gradient checks and their negative controls,
  the long training queues, and reviews of each other's work. Many method comparisons were
  preregistered in the original repository before their first run, so that neither an agent nor I could pick
  the favourable reading afterwards.
- This repository was cut out of the working code and cleaned up by an agent in December 2026; I
  reviewed it before publishing. The working repo is private because it holds footage, so the history here starts in
  December 2026.

## Not included, on purpose

- **No video, frames, crops or labels.** The footage shows people who didn't agree to be in a
  public dataset, and it isn't mine to share.
- **No trained weights.** They were trained on that footage.
- **No pipeline or deployment code**: the video decoder, job queue and service around this live in a
  separate, private product.

## License

MIT. ByteTrack, TrackEval's metric definitions, CenterNet, HOG and the rest were reimplemented from
their papers, not copied from their code; the docstrings say where each method comes from. SoccerTrack v2, if you use it for
pretraining, is CC BY 4.0 and needs attribution.
