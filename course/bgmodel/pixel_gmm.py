"""Per-pixel Gaussian-mixture background model (method 1).

The camera never moves, so every pixel sees a stationary colour distribution
(turf, line paint, net, lamp flicker) that players only occasionally occlude.
Each pixel p gets its own K-component mixture with isotropic covariance:

    p(x_p) = sum_k pi_pk N(x_p | mu_pk, var_pk I_C)

fit() runs batch EM, independently and vectorised over all pixels:
  E-step  r_tpk = pi_pk N(x_tp | mu_pk, var_pk) / sum_j pi_pj N(x_tp | mu_pj, var_pj)
  M-step  N_pk = sum_t r_tpk,  pi_pk = N_pk / T,
          mu_pk = sum_t r_tpk x_tp / N_pk,
          var_pk = sum_t r_tpk ||x_tp - mu_pk||^2 / (C N_pk)   (floored at var_min)
The mean log-likelihood never decreases across EM iterations (tested).

Background components follow Stauffer & Grimson (1999): sort by pi/sigma and
keep the smallest prefix whose cumulative weight exceeds bg_ratio. A pixel is
foreground when its squared Mahalanobis distance ||x - mu||^2 / var to every
background component exceeds match_thresh (default 2.5^2 * C: the classic
2.5-sigma rule applied to the C-channel isotropic case).

update() is the online Stauffer-Grimson step for long videos (lighting drifts
over a 60-minute match): the best matching component moves towards x with rate
alpha; when nothing matches, the weakest component is replaced by a wide
Gaussian at x.

Known failure modes this method is expected to show in the comparison:
players who stand still get absorbed into the background, shadows and lamp
flicker become foreground, and touching players merge into one blob.
"""
import math

import numpy as np

from course import backend as B


class PixelGMM:
    def __init__(self, K=4, bg_ratio=0.7, match_sigma=2.5, var_min=4.0, var_init=None,
                 alpha=0.005):
        self.K, self.bg_ratio, self.var_min, self.alpha = K, bg_ratio, var_min, alpha
        self.match_sigma, self.var_init = match_sigma, var_init
        self.pi = self.mu = self.var = None
        self.shape = None  # (H, W, C)

    # ------------------------------------------------------------------ EM
    @staticmethod
    def _as_float(frames):
        frames = frames if frames.ndim == 4 else frames[..., None]  # (T,H,W,C)
        return frames.astype(np.float32)

    def _log_joint(self, X, pi, mu, var):
        """X (T,P,C), pi (P,K), mu (P,K,C), var (P,K) -> log pi N(x|mu,var) (T,P,K)."""
        xp = B.xp_of(X)
        C = X.shape[-1]
        d2 = ((X[:, :, None, :] - mu[None]) ** 2).sum(-1)               # (T,P,K)
        return (xp.log(pi)[None] - 0.5 * C * xp.log(2 * math.pi * var)[None]
                - 0.5 * d2 / var[None])

    def _em_chunk(self, X, iters, rng):
        """EM on one chunk of pixels; X (T,P,C). Returns params + LL trace."""
        xp = B.xp_of(X)
        T, P, C = X.shape
        K = self.K
        t_idx = xp.asarray(np.sort(rng.choice(T, size=K, replace=T < K)))
        mu = X[t_idx].transpose(1, 0, 2).copy()                          # (P,K,C)
        mu += xp.asarray(rng.standard_normal(mu.shape).astype(np.float32))  # break ties
        gvar = float(X.var()) + self.var_min
        var = xp.full((P, K), gvar, dtype=xp.float32)
        pi = xp.full((P, K), 1.0 / K, dtype=xp.float32)
        trace = []
        for _ in range(iters):
            lj = self._log_joint(X, pi, mu, var)
            m = lj.max(-1, keepdims=True)
            lse = m + xp.log(xp.exp(lj - m).sum(-1, keepdims=True))      # (T,P,1)
            trace.append(float(lse.mean()))
            r = xp.exp(lj - lse)                                          # (T,P,K)
            Nk = r.sum(0) + 1e-6                                          # (P,K)
            pi = Nk / Nk.sum(-1, keepdims=True)
            mu = xp.einsum("tpk,tpc->pkc", r, X) / Nk[..., None]
            d2 = ((X[:, :, None, :] - mu[None]) ** 2).sum(-1)
            var = xp.maximum((r * d2).sum(0) / (C * Nk), self.var_min)
        lj = self._log_joint(X, pi, mu, var)
        m = lj.max(-1, keepdims=True)
        trace.append(float((m + xp.log(xp.exp(lj - m).sum(-1, keepdims=True))).mean()))
        return pi, mu, var, trace

    def fit(self, frames, iters=15, seed=0, chunk_pixels=65536):
        """frames: (T,H,W,C) or (T,H,W) array (uint8 or float) on any backend.
        Pixels are independent, so chunking over pixels is exact, not an
        approximation. Returns the mean log-likelihood trace (chunk-averaged)."""
        xp = B.xp_of(frames)
        X = self._as_float(frames)
        T, H, W, C = X.shape
        self.shape = (H, W, C)
        X = X.reshape(T, H * W, C)
        rng = np.random.default_rng(seed)
        P = H * W
        pis, mus, vars_, traces, sizes = [], [], [], [], []
        for s in range(0, P, chunk_pixels):
            pi, mu, var, tr = self._em_chunk(X[:, s:s + chunk_pixels], iters, rng)
            pis.append(pi), mus.append(mu), vars_.append(var)
            traces.append(tr), sizes.append(min(chunk_pixels, P - s))
        self.pi, self.mu, self.var = (xp.concatenate(pis), xp.concatenate(mus),
                                      xp.concatenate(vars_))
        if self.var_init is None:
            self.var_init = float(xp.median(self.var)) * 4
        self._sort()
        w = np.asarray(sizes, dtype=np.float64) / P
        return list((np.asarray(traces) * w[:, None]).sum(0))

    # ------------------------------------------------------ background set
    def _sort(self):
        """Order components by pi/sigma (most stable first) and mark background."""
        xp = B.xp_of(self.pi)
        order = xp.argsort(-(self.pi / xp.sqrt(self.var)), axis=1)
        self.pi = xp.take_along_axis(self.pi, order, 1)
        self.var = xp.take_along_axis(self.var, order, 1)
        self.mu = xp.take_along_axis(self.mu, xp.broadcast_to(order[..., None], self.mu.shape), 1)
        cum = xp.cumsum(self.pi, axis=1)
        prev = cum - self.pi                              # weight before this component
        self.is_bg = prev < self.bg_ratio                 # prefix until cum > bg_ratio

    @property
    def match_thresh(self):
        return (self.match_sigma ** 2) * self.shape[2]

    def _d2(self, frame):
        """frame (H,W[,C]) -> squared Mahalanobis distances (P,K)."""
        x = self._as_float(frame[None])[0].reshape(-1, self.shape[2])
        return ((x[:, None, :] - self.mu) ** 2).sum(-1) / self.var, x

    def bg_distance(self, frame):
        """min over background components of ||x-mu||^2/var, as an (H,W) map."""
        xp = B.xp_of(self.pi)
        d2, _ = self._d2(frame)
        d2 = xp.where(self.is_bg, d2, xp.inf)
        H, W, _ = self.shape
        return d2.min(1).reshape(H, W)

    def foreground(self, frame):
        return self.bg_distance(frame) > self.match_thresh

    # ------------------------------------------------------------- online
    def update(self, frame, alpha=None):
        """One Stauffer-Grimson online step. Returns the foreground mask of
        `frame` computed BEFORE the update (the usual convention)."""
        xp = B.xp_of(self.pi)
        a = self.alpha if alpha is None else alpha
        H, W, C = self.shape
        d2, x = self._d2(frame)
        matched = d2 < self.match_thresh
        any_match = matched.any(1)
        first = xp.argmax(matched, axis=1)       # components are sorted: first match = best
        rows = xp.arange(d2.shape[0])
        fg = ~(any_match & self.is_bg[rows, first])

        hit = xp.zeros_like(self.pi)
        hit[rows, first] = any_match.astype(self.pi.dtype)
        self.pi = (1 - a) * self.pi + a * hit
        upd = hit[..., None] * a
        diff = x[:, None, :] - self.mu
        self.mu = self.mu + upd * diff
        dnew = ((x[:, None, :] - self.mu) ** 2).sum(-1) / C
        self.var = xp.maximum(self.var + hit * a * (dnew - self.var), self.var_min)

        miss = ~any_match                        # replace the weakest component
        last = self.K - 1
        self.mu[:, last] = xp.where(miss[:, None], x, self.mu[:, last])
        self.var[:, last] = xp.where(miss, self.var_init, self.var[:, last])
        self.pi[:, last] = xp.where(miss, a, self.pi[:, last])
        self.pi = self.pi / self.pi.sum(1, keepdims=True)
        self._sort()
        return fg.reshape(H, W)

    # ------------------------------------------------------------ helpers
    def background_image(self):
        """Mean of the dominant component per pixel, (H,W,C) float."""
        H, W, C = self.shape
        return self.mu[:, 0, :].reshape(H, W, C)
