"""The pitch-line network's loss and its metric, as pure functions returning (value, dL/dlogits).

role_loss = class-weighted cross-entropy with an ignore label + dice_w x the mean soft Dice loss over the
line roles (classes 1..K-1), the product's train/pitchlines/train.py loss_fn:

  p = softmax(z) over the class axis; v_n = [y_n != ignore]; t_{n,c} = v_n [y_n = c];
  w_n = weight[y_n] v_n,  S = sum_n w_n
  CE   = -sum_n w_n log p_{n,y_n} / S                  (PyTorch's cross_entropy(weight, ignore_index))
  I_c  = sum_n v_n p_{n,c} t_{n,c},  D_c = sum_n v_n (p_{n,c} + t_{n,c})
  dice_c = 1 - (2 I_c + 1) / (D_c + 1)
  L = CE + dice_w * mean_{c>=1} dice_c

Derivatives (n runs over every pixel of every image):
  dCE/dz_{n,k}   = w_n (p_{n,k} - t_{n,k}) / S
  g_{n,c} = dL_dice/dp_{n,c} = -(dice_w / (K-1)) v_n [2 t_{n,c} / (D_c + 1) - (2 I_c + 1) / (D_c + 1)^2]
            for c >= 1, and 0 for the background;
  through the softmax: dL_dice/dz_{n,k} = p_{n,k} (g_{n,k} - sum_c g_{n,c} p_{n,c}).
"""
import numpy as np

from course import backend as B


def class_weights(class_pixels, classes, bg=1.0):
    """Inverse square-root frequency weights with the line roles' mean 1, the background's times `bg`
    (train.py class_weights: from the data index's class_pixels_sampled)."""
    f = np.array([max(class_pixels.get(c, 0), 1) for c in classes], float)
    w = (f / f.sum()) ** -0.5
    w = w / w[1:].mean()
    w[0] *= bg
    return w.astype(np.float32)


def role_loss(z, y, weight, ignore=255, dice_w=0.5, parts=False):
    """z (N,K,H,W) logits, y (N,H,W) integer labels (ignore = no loss), weight (K,) class weights.
    Returns (L, dL/dz); with parts=True also {"ce", "dice"}."""
    xp = B.xp_of(z)
    N, K, H, W = z.shape
    valid = y != ignore
    yc = xp.where(valid, y, 0).astype(np.int64)
    m = z.max(axis=1, keepdims=True)
    e = xp.exp(z - m)
    se = e.sum(axis=1, keepdims=True)
    p = e / se
    logp_y = xp.take_along_axis(z - m - xp.log(se), yc[:, None], axis=1)[:, 0]
    t = (yc[:, None] == xp.arange(K).reshape(1, K, 1, 1)) & valid[:, None]
    t = t.astype(z.dtype)
    w = xp.asarray(weight, dtype=z.dtype)[yc] * valid
    S = w.sum()
    ce = -(w * logp_y).sum() / S
    grad = (w / S)[:, None] * (p - t)

    v = valid[:, None].astype(z.dtype)
    pv = p * v
    inter = (pv * t).sum(axis=(0, 2, 3))
    den = (pv + t).sum(axis=(0, 2, 3))
    dice = 1 - (2 * inter + 1) / (den + 1)
    L = ce + dice_w * dice[1:].mean()
    a = (2.0 / (den + 1)).reshape(1, K, 1, 1)
    b = ((2 * inter + 1) / (den + 1) ** 2).reshape(1, K, 1, 1)
    g = -(dice_w / (K - 1)) * v * (a * t - b)
    g[:, 0] = 0
    grad += p * (g - (g * p).sum(axis=1, keepdims=True))
    if parts:
        return L, grad, {"ce": float(ce), "dice": float(dice[1:].mean())}
    return L, grad


def iou_counts(pred, y, n_classes, ignore=255):
    """Per-class (intersection, union) pixel counts of an argmax map against labels, ignore left out
    (train.py evaluate(), one frame or a batch)."""
    xp = B.xp_of(pred)
    valid = y != ignore
    inter, union = np.zeros(n_classes), np.zeros(n_classes)
    for c in range(1, n_classes):
        pc, tc = (pred == c) & valid, (y == c) & valid
        inter[c] = float((pc & tc).sum())
        union[c] = float((pc | tc).sum())
    return inter, union


def miou(inter, union, classes):
    """Mean IoU over the line roles with a non-empty union, and the per-role IoU (None when empty)."""
    iou = {classes[c]: (inter[c] / union[c] if union[c] else None) for c in range(1, len(classes))}
    vals = [v for v in iou.values() if v is not None]
    return (float(np.mean(vals)) if vals else 0.0), iou
