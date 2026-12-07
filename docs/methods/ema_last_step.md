# Training discipline: fixed budget, no checkpoint selection, EMA-last with re-estimated batch norm

**Summary**
- **No selection.** A run trains for a budget fixed before it starts (pretraining 15000 steps, scratch 8000,
  fine-tuning 4000) and reports what it has at the end. Nothing is chosen by a score: `best.npz` is not written
  (`--select none`) and the evaluations during training are a diagnostic log only.
- **EMA-last.** The number a run reports is that of the exponential moving average (EMA) of its weights at the
  last step, with constant decay $\beta = 0.999$, kept in float32 beside the optimiser. The last weights
  themselves are reported beside it as a description, never chosen between by a score.
- **Batch norm re-estimated.** The averaged weights get their own batch-norm statistics: the plain mean of
  the statistics of 100 training batches passed through them.
- **Fine-tuning** starts from the pretraining's EMA-last checkpoint (`--init pretrain/ema_0.999.npz`).

Code: `course/ema.py`, its use in `course/tools/train_centernet.py` (`--ema`, `--bn-batches`, `--select`,
`--recal-last`); tests: `course/tests/test_ema.py`. Preregistration of the runs: `docs/prereg/E2-L6-ema-yeni-taban.md`.
Nothing here has a derivative: the averages are never differentiated and never fed back into training.

## 1. Why

- **Selection optimism.** Keeping the checkpoint with the best score on a set and then reporting a score on a
  set that shares its venues favours the lucky checkpoint. On the ball detector it was measured at 0.047 (hit@8,
  research log HS1). Our earlier method-4 runs kept `best.npz` by AP50 on the 15 select frames; pretraining kept
  its best by AP50 on SoccerTrack's val. A fixed budget and the last step remove that choice.
- **Why not just the last weights.** The last step of a noisy optimiser is one draw around where training ended.
  An average of the last ~1000 steps is a less noisy estimate of the same place (§3). Which of the two is
  reported is fixed in advance (EMA-last); looking at val to pick one would be a selection again.
- **Why batch norm needs work.** Batch norm's running statistics were collected for the weights along the
  trajectory. The averaged weights are a different network: every layer's input distribution changes with the
  weights before it, so the old statistics normalise with the wrong mean and variance (§5).

## 2. Definition

Notation: $w_n \in \mathbb R^P$ is the vector of all trainable parameters after optimiser step $n$
($P = 102{,}591$ for the method-4 network with $c = 32$, `head_c` 16; measured from `config.json`), $w_0$ the
weights the run starts from. The EMA is a second vector $e_n \in \mathbb R^P$ of the same size:

$$e_0 = w_0, \qquad e_{n+1} = \beta_n\, e_n + (1 - \beta_n)\, w_{n+1}, \qquad n = 0, 1, \dots$$

with one of two decay schedules:

| variant | $\beta_n$ | name |
|---|---|---|
| constant (the reported one) | $\beta = 0.999$ | `ema_0.999` |
| warm-up (exploratory) | $\min\big(0.9998,\ \tfrac{1+n}{10+n}\big)$ | `ema_0.9998w` |

$e_n$ is updated once per optimiser step that changed the weights. A step the float16 loss scale skipped (the
gradient overflowed, the weights did not move) and a step with a non-finite loss are not counted: $n$ counts
actual updates.

## 3. What the average is

**Unrolling.** Substituting the recurrence into itself (induction on $N$):

$$e_N = \Big(\prod_{k=0}^{N-1}\beta_k\Big) w_0 + \sum_{k=0}^{N-1} a_k\, w_{k+1}, \qquad
a_k = (1 - \beta_k)\prod_{j=k+1}^{N-1}\beta_j .$$

Step of the induction: $e_{N+1} = \beta_N e_N + (1-\beta_N) w_{N+1}$ multiplies every old coefficient by $\beta_N$
(which extends each product by one factor) and adds $w_{N+1}$ with coefficient $1 - \beta_N$ (the new $a_N$, empty
product).

**The coefficients sum to 1.** Write $\Pi_k = \prod_{j=k}^{N-1}\beta_j$ ($\Pi_N = 1$). Then
$a_k = (1-\beta_k)\Pi_{k+1} = \Pi_{k+1} - \Pi_k$, and the sum telescopes:
$\Pi_0 + \sum_k (\Pi_{k+1} - \Pi_k) = \Pi_N = 1$. So $e_N$ is a weighted mean of the start and every later
weight vector: it lives in the same units as $w$, element by element.

**Constant decay.** $a_k = (1-\beta)\beta^{N-1-k}$: the weight of the step $m = N - 1 - k$ steps before the end
is $(1-\beta)\beta^m$, a geometric profile.
- Effective window: the mean age is $\sum_m m (1-\beta)\beta^m = \beta/(1-\beta) \approx 1/(1-\beta) = 1000$
  steps; half the weight lies in the last $\ln 2 / (-\ln\beta) = 693$ steps.
- What is left of the start: $\beta^N$ = 0.018 after the 4000 fine-tuning steps (the start is then the
  pretrained EMA, a good network), $3.3 \times 10^{-4}$ after 8000 scratch steps, $3 \times 10^{-7}$ after
  15000 pretraining steps (computed). A short run is dominated by its start: in the 150-step smoke test the
  constant-decay EMA still carries $0.999^{150} = 0.86$ of the random initialisation and detects nothing
  (measured: AP50 0.0), as it should.

**Warm-up variant.** With $\beta_n = (1+n)/(10+n)$, $1-\beta_n = 9/(10+n)$, and the products telescope through
factorials:

$$\prod_{j=k+1}^{N-1}\frac{j+1}{j+10} = \frac{(k+2)(k+3)\cdots N}{(k+11)(k+12)\cdots(N+9)}
= \frac{N!/(k+1)!}{(N+9)!/(k+10)!}
\quad\Rightarrow\quad a_k = 9\,\frac{(k+2)(k+3)\cdots(k+9)}{(N+1)(N+2)\cdots(N+9)} .$$

The middle step: the numerators run over $j + 1 = k+2, \dots, N$ and the denominators over
$j + 10 = k+11, \dots, N+9$; written as factorial ratios, the numerator is $N!/(k+1)!$ and the denominator
$(N+9)!/(k+10)!$. Multiplying by $1 - \beta_k = 9/(k+10)$ and cancelling, $(k+10)!/((k+1)!\,(k+10))$ leaves
$(k+2)\cdots(k+9)$ above and $N!/(N+9)!$ leaves $(N+1)\cdots(N+9)$ below.

So the weight grows like $k^8$: it is polynomial-decay averaging, with density $\approx 9x^8$ in the run
fraction $x = k/N$ (mean position 0.9: the last ~10-20 % of the run). The start keeps
$\prod_{k<N}\beta_k = 1/\binom{N+9}{9}$, negligible after a few dozen steps (closed form and products agree to
$2 \times 10^{-15}$, computed for $N = 200$). The cap 0.9998 is reached only when $(1+n)/(10+n) \ge 0.9998$:
multiplying out, $1 + n \ge 0.9998\,(10 + n) = 9.998 + 0.9998\,n$, so $0.0002\,n \ge 8.998$, i.e.
$n \ge 44{,}990$ (a loop over $n$ gives the same first $n$): **within our budgets (at most 15000 steps) the cap never binds** and the variant is pure
polynomial averaging, with a final $\beta_n$ of 0.99776 / 0.99888 / 0.99940 after 4000 / 8000 / 15000 steps.

**Why an average helps (one-line model).** Near the end of training model the weights as
$w_k = \bar w + \sigma z_k$ with independent noise $z_k$ of variance 1. With constant decay and the start
forgotten, $\operatorname{Var}(e) = \sigma^2 (1-\beta)^2\sum_m \beta^{2m} = \sigma^2\,\frac{1-\beta}{1+\beta}$,
i.e. $5 \times 10^{-4}\,\sigma^2$ for $\beta = 0.999$ (simulated: $4.8 \times 10^{-4}$). Real iterates are
correlated and $\bar w$ moves, so the actual gain is smaller and can be negative if $\bar w$ moves fast
(the average then lags); this is why the effect is measured (preregistration), not assumed.

## 4. Arithmetic

**Storage.** $e$ is float32, one flat vector. On the fast engine the optimiser (`course/engine/optim.FlatAdamW`)
already keeps the float32 master weights in one flat buffer `w` of length $P$ (the parameters' `data` are views
into it). The EMA follows that buffer, never the float16 weight copies the convolutions use. On the reference
path it follows every parameter's `data`.

**Update.** Three elementwise passes in float32, in this order:
$e \leftarrow \mathrm{fl}(e \cdot \beta_n)$, $t \leftarrow \mathrm{fl}(w \cdot (1-\beta_n))$,
$e \leftarrow \mathrm{fl}(e + t)$, with $\beta_n$ and $1-\beta_n$ rounded to float32 first. No fused multiply-add,
so NumPy and CuPy give the same bits and the tests can compare bit for bit.

**Exact cases.** $\beta = 0$: $e \cdot 0 = \pm 0$, $w \cdot 1 = w$, $\pm 0 + w = w$, so $e = w$ exactly.
$\beta = 1$: $w \cdot 0 = \pm 0$ and $e + (\pm 0) = e$.

**Rounding floor.** With $d = e - w$ and $w$ held fixed, one update gives
$d' = \beta d + \text{(rounding of three operations)}$. The deterministic shrink $(1-\beta)|d|$ stops winning once
it is about one rounding, so the gap can stall at $|d| \sim \mathrm{ulp}(w)/(1-\beta)$ instead of going to 0.
Measured for $w = 0.0123$, 100,000 updates: 353 ulp for $\beta = 0.999$ (the test bound is $2/(1-\beta) = 2000$
ulp), a relative error of $3 \times 10^{-5}$, far below how much the weights move between steps. A compensated
(Kahan) sum would remove it; it is not needed here.

## 5. Batch-norm statistics for the averaged weights

**The problem.** In evaluation mode a batch norm uses fixed per-channel constants $\mu$ (running mean) and
$\sigma^2$ (running variance): $y = \gamma (x - \mu)/\sqrt{\sigma^2 + \epsilon} + \beta_{\text{bn}}$. During training
they were updated with momentum $a = 0.1$, $r \leftarrow (1-a) r + a s$, from the batch statistic $s$ of each step,
so they describe the inputs that layer saw under the last ~10 steps' weights. Under $e$ instead of $w$, a layer's
input $x$ is computed by different earlier layers: its mean and variance are different, and the old
constants are wrong. The network's output then shifts silently.

**The fix.** Reset the running statistics ($\mu = 0$, $\sigma^2 = 1$), then run $K$ training batches through the
network in training mode (each batch normalised by its own statistics, as in training, no gradient), with the
momentum of pass $k = 0, \dots, K-1$ set to $a_k = 1/(k+1)$:

$$r_k = \Big(1 - \tfrac{1}{k+1}\Big) r_{k-1} + \tfrac{1}{k+1} s_k .$$

Claim: $r_k = \frac{1}{k+1}\sum_{i=0}^{k} s_i$. Pass 0 has $a_0 = 1$, so $r_0 = s_0$ whatever came before (the reset
only guards against $0 \cdot \infty$). If $r_{k-1}$ is the mean of $s_0..s_{k-1}$, then
$r_k = \frac{k}{k+1}\cdot\frac{1}{k}\sum_{i<k}s_i + \frac{1}{k+1}s_k = \frac{1}{k+1}\sum_{i\le k}s_i$. So after
$K$ batches the running statistics are the plain mean of the $K$ batches' statistics: for the mean, the mean of
the batch means (= the mean over all $K$ batches, which have equal size); for the variance, the mean of the
batches' unbiased variances $\frac{m}{m-1}\widehat{\mathrm{Var}}$ with $m = N H W$ per channel, exactly the
quantity training feeds into the running variance. Per layer the dimensions are $\mu, \sigma^2 \in \mathbb R^{C}$,
$C$ the layer's channels; each $s_k$ is computed over $m = N H W$ values per channel.

**Mean of batch variances, not the pooled variance.** Pooling all $K m$ values of a channel and taking one
variance gives something else. By the law of total variance (batch index $k$ uniform over the $K$ batches,
biased variances on both sides),
$$\underbrace{\mathrm{Var}_{\text{pooled}}}_{\text{all } Km \text{ values}}
= \underbrace{\tfrac1K\textstyle\sum_k \mathrm{Var}_k}_{\text{mean within-batch variance}}
+ \underbrace{\tfrac1K\textstyle\sum_k (\bar x_k - \bar x)^2}_{\text{variance of the batch means}} ,$$
so the two targets differ by the variance of the batch means. It is small when a batch mean barely moves from
batch to batch: for independent values it is $\mathrm{Var}/m$, with $m = N H W$ at least 32,768 here (batch 32;
the method-4 network's 6 batch norms see $128^2$, $64^2$ and $32^2$ maps of a 256 crop, measured); real pixels are correlated, so it is larger than that bound (not
measured). The mean of the batch variances is the right target anyway: in training every layer normalised its
input by *that batch's* mean and variance, so the layers after it learned to read inputs scaled by a within-batch
variance, and an evaluation-time constant should estimate that quantity. It is also what training's own running
variance estimates (an average of per-batch unbiased variances), and what PyTorch's cumulative mode
(`momentum=None`, factor $1/t$ for the $t$-th batch) computes.

**Which batches.** $K = 100$ batches of the run's batch size, made by the training data pipeline with its
augmentations, each from its own generator seeded by (seed, $10^9 + k$). They are never a training step's batch
(steps are $< 10^9$), the training stream is not touched, and the same $K$ batches are used at every evaluation of
a run, so two evaluations of one run differ only by the weights.

**Scope.** `course.ema.Averaged` swaps the EMA into the live parameter storage, re-estimates, and on exit swaps
back and restores the running statistics from copies: the training run continues bit for bit as if nothing
happened (tested). On the fast engine the swap also advances `engine.optim.VERSION`, so the float16 copies of the
convolution weights are rebuilt from the swapped float32 master (without it they would be the stale copies of
the trained weights; the negative control in the tests shows that).

## 6. What the run writes

`--ema 0.999,0.9998w --recal-last --select none --bn-batches 100`:
- `last.npz`: the last weights with their training-time running statistics (descriptive).
- `ema_0.999.npz`: **EMA-last**, the averaged weights with re-estimated statistics (reported).
- `ema_0.9998w.npz`: the warm-up variant (exploratory).
- `last_bn.npz`: the last weights with re-estimated statistics (diagnostic: separates "averaging" from
  "re-estimating batch norm" when EMA-last and last differ).
- `log.jsonl`: every evaluation of the last weights and of each EMA on `--val-parts` (diagnostic only);
  `summary.json`: `select: none`, `best_AP50: null`, per average its updates, batches and seconds.

## 7. Checks (`course/tests/test_ema.py`)

| property | how | negative control (must be rejected) |
|---|---|---|
| $\beta = 0 \Rightarrow e = w$; $\beta = 1$ keeps $e$ | bits, float32 and float64 | — |
| constant $w$ is approached as $\prod\beta_k$ | $|e - w| \le \prod\beta_k\,|e_0 - w| + 2\,\mathrm{ulp}/(1-\beta)$, 300 updates, 3 schedules | — |
| 10 optimiser steps = NumPy float32 reference | AdamW on a small conv + BN net, bits, 3 schedules | decay of update $n+1$ used at $n$; $e + (1-\beta)(w - e)$ (equal in exact arithmetic); $\beta \leftrightarrow 1-\beta$; one ulp anywhere |
| re-estimation = mean of batch statistics | float64, 5 batches, against means computed apart from the layer; momentum and mode restored | training momentum kept; $1/(k+1)$ without the reset (an $\infty$ in the old state) |
| re-estimation twice = same bits | statistics disturbed in between | — |
| `Averaged` restores weights and statistics bit for bit | inside: the EMA's bits; outside: the trained bits | statistics not restored |
| training unchanged by EMAs and `--select none` | `train_centernet` on synthetic frames, NumPy: `last.npz` bits equal with and without `--ema`, `--select none` | an `Averaged` that leaks statistics changes `last.npz` |
| the written `ema_<β>.npz` is the average | `train_centernet --ema 0,1 --recal-last`, NumPy: `ema_0` parameters = `last.npz`'s and its statistics = `last_bn.npz`'s (bits); `ema_1` parameters = the initial weights | the averages never swapped in (last weights saved under the EMA's name) |
| a preregistered run chooses nothing | `--prereg` without `--select none` stops before training | — |
| fine-tuning starts from `ema_0.999.npz` | `--init` on it runs | — |
| GPU, float16 activations: EMA = float32 master | `FlatAdamW.w` is the source; 10 steps, bits against the NumPy float32 reference | the average of float16-rounded weights differs |
| GPU: swap rebuilds the float16 weights | forward after swap = a fresh model loaded with the EMA | `VERSION` not advanced: stale weights seen |
| GPU: re-estimation twice | relative gap $\le 10^{-6}$ (float64 atomics in the statistics) | — |

**GPU and bit identity.** The fast engine is not bit-reproducible run to run: its convolution, batch-norm and
gradient-norm kernels add with atomics. Measured on 11 Oct (synthetic frames, 40 steps, the code of `main`
twice): the two runs' `last.npz` differ by up to $9 \times 10^{-4}$ relative after 40 steps, and already differ
after 1 step. So "training unchanged" is shown bit for bit on the NumPy reference path (where it also matches
`main`'s `train_centernet` bit for bit: `last.npz` and `best.npz`), and on the GPU only as differences of the same
size as two runs of `main`. The paired seeds of an experiment share initialisation and batches, not bits.
