"""CenterNet training loss and its gradient with respect to the whole output tensor.

  L = L_heat + w_size L_size + w_off L_off + w_kp L_kp + w_kpheat L_kpheat + w_kpoff L_kpoff [+ w_giou L_giou]

  L_heat     penalty-reduced focal loss (a = 2, b = 4) on the centre heat map, ignore mask applied,
             divided by the number of positives (>= 1)                   [gradients.md §5]
  L_off      L1 of the centre's sub-cell offset at each trained player's centre cell
  L_size     L1 of (t_h, t_r) at the same cells; both summed over x/y (resp. t_h/t_r) and
             divided by the players' total weight (occ 2 counts OCC2_WEIGHT)       [§9]
             With T["w_r"] (targets.py rw, docs/methods/box_width.md) player k's t_r term is weighted
             w_k w_r,k; the normaliser stays sum_k w_k. Without it nothing changes.
  L_kp       smooth L1 (Huber, beta KP_BETA box heights) of the head/feet positions relative to the
             centre (units of box height), labelled points only, divided by the number of players
             with any labelled point
  L_kpheat   the focal loss on the head and foot heat maps (their own mask), over their positives
  L_kpoff    smooth L1 (beta KP_OFF_BETA cells) of the head/feet sub-cell offsets at the points' cells,
             over the number of points
  L_giou     (only with a nonzero weight "giou"; default 0: the loss above, bit for bit) 1 - GIoU of the box
             decoded from (dx, dy, t_h, t_r) at the same cells against the targets' box, same weights and
             normaliser as L_size (course/centernet/giou.py, docs/methods/giou_decoded.md, A3)
The pose points are labelled coarsely on purpose (a head, the shoes; about 1.3 s a player), so the
point losses are quadratic within the labels' own scatter and only linear beyond it.

Gathered predictions come from out[b, ch, j, i]; their gradients are scattered back with an
unbuffered add (np.add.at / cupyx.scatter_add), so two players sharing a cell both count.

Self-training (mixed_loss; docs/methods/self_training.md, S1): a batch of n_lab labelled images followed by
pseudo-labelled ones has L = L(labelled) + lambda L(pseudo), each term the loss above with its own normalisers
(the pseudo images' ignored boxes are heat-map mask 0, exactly as a labelled frame's ignored players); the
labelled term and its gradient are centernet_loss on those images, bit for bit.
"""
from course import backend as B
from course.centernet.giou import giou_on_cells
from course.centernet.model import HEAT, KP, KP_HEAT, KP_OFF, OFF, SIZE
from course.nn.losses import penalty_reduced_focal, weighted_l1, weighted_smooth_l1

WEIGHTS = {"size": 1.0, "off": 1.0, "kp": 1.0, "kpheat": 1.0, "kpoff": 1.0, "giou": 0.0}
KP_BETA = 0.1        # box heights: the scatter of a coarse head/shoe tap
KP_OFF_BETA = 0.5    # cells


def scatter_add(xp, target, index, values):
    """target[index] += values, accumulating repeated indices."""
    if xp.__name__ == "numpy":
        xp.add.at(target, index, values)
    else:
        import cupyx
        cupyx.scatter_add(target, index, values)


def _gather_l1(xp, out, dout, chans, b, j, i, t, w, normalizer, beta=None):
    """L1 (smooth L1 with this beta, if given) on out[b, chans, j, i] (one column per channel of the
    slice) against t with weights w."""
    pred = xp.stack([out[b, c, j, i] for c in range(chans.start, chans.stop)], axis=1)
    if beta is None:
        loss, g = weighted_l1(pred, t, w, normalizer)
    else:
        loss, g = weighted_smooth_l1(pred, t, w, beta, normalizer)
    for k, c in enumerate(range(chans.start, chans.stop)):
        scatter_add(xp, dout[:, c], (b, j, i), g[:, k])
    return loss


def _gather_giou(xp, out, dout, b, j, i, T, w, normalizer):
    """GIoU of the decoded box on out[b, OFF + SIZE, j, i] (dx, dy, t_h, t_r) against the targets' box."""
    chans = range(OFF.start, SIZE.stop)
    assert OFF.stop == SIZE.start and len(chans) == 4
    v = xp.stack([out[b, c, j, i] for c in chans], axis=1)
    t = xp.concatenate([T["off"], T["size"]], axis=1).astype(out.dtype)
    loss, g = giou_on_cells(v, t, i, j, w.astype(out.dtype), normalizer)
    for k, c in enumerate(chans):
        scatter_add(xp, dout[:, c], (b, j, i), g[:, k])
    return loss


def centernet_loss(out, T, weights=None):
    """out (N, 15, h, w) raw network output; T the batch targets (course/centernet/targets.py,
    already on out's device). Returns (loss, parts, dL/dout)."""
    wts = dict(WEIGHTS, **(weights or {}))
    xp = B.xp_of(out)
    dout = xp.zeros_like(out)
    parts = {}
    n_pos = max(1, int(T["n_pos"]))
    parts["heat"], dout[:, HEAT] = penalty_reduced_focal(out[:, HEAT], T["heat"], T["heat_mask"], normalizer=n_pos)
    total = parts["heat"]
    cells = T["cells"]
    if len(cells):
        b, j, i = cells[:, 0], cells[:, 1], cells[:, 2]
        wobj = T["w"]
        norm = max(float(wobj.sum()), 1.0)
        w2 = xp.repeat(wobj[:, None], 2, axis=1)
        parts["off"] = _gather_l1(xp, out, dout, OFF, b, j, i, T["off"], w2 * wts["off"], norm) / wts["off"] \
            if wts["off"] else 0.0
        ws = w2 * wts["size"]
        if "w_r" in T:   # arm 1 (docs/methods/box_width.md): the t_r column of each player times its width weight
            ws[:, 1] *= T["w_r"]
        parts["size"] = _gather_l1(xp, out, dout, SIZE, b, j, i, T["size"], ws, norm) / wts["size"] \
            if wts["size"] else 0.0
        total = total + wts["off"] * parts["off"] + wts["size"] * parts["size"]
        if wts["giou"]:
            parts["giou"] = _gather_giou(xp, out, dout, b, j, i, T, wobj * wts["giou"], norm) / wts["giou"]
            total = total + wts["giou"] * parts["giou"]
        kp_w = T["kp_w"]
        n_kp = int((kp_w.sum(axis=1) > 0).sum())
        if n_kp and wts["kp"]:
            parts["kp"] = _gather_l1(xp, out, dout, KP, b, j, i, T["kp"], kp_w * wts["kp"], n_kp,
                                     KP_BETA) / wts["kp"]
            total = total + wts["kp"] * parts["kp"]
    kpcells = T["kpcells"]
    if len(kpcells) and wts["kpheat"]:
        l, g = penalty_reduced_focal(out[:, KP_HEAT], T["kpheat"], T["kpheat_mask"], normalizer=len(kpcells))
        parts["kpheat"] = l
        dout[:, KP_HEAT] += wts["kpheat"] * g
        total = total + wts["kpheat"] * l
    if len(kpcells) and wts["kpoff"]:
        b2, j2, i2 = kpcells[:, 0], kpcells[:, 2], kpcells[:, 3]
        w2 = xp.ones((len(kpcells), 2), dtype=out.dtype) * wts["kpoff"]
        parts["kpoff"] = _gather_l1(xp, out, dout, KP_OFF, b2, j2, i2, T["kpoff"], w2, len(kpcells),
                                    KP_OFF_BETA) / wts["kpoff"]
        total = total + wts["kpoff"] * parts["kpoff"]
    return total, {k: float(v) for k, v in parts.items()}, dout


def mixed_loss(out, T_lab, T_ps, n_lab, weight, weights=None):
    """out (n_lab + n_ps, 15, h, w): the labelled images first. T_lab, T_ps the two halves' batch targets. Returns
    (L_lab + weight L_ps, parts with the pseudo terms as "ps_<name>", dL/dout = [dL_lab/dout_lab, weight dL_ps/dout_ps]).
    weight 0 leaves the pseudo images' gradient at 0 (their forward still shares the batch-norm statistics)."""
    xp = B.xp_of(out)
    l1, p1, d1 = centernet_loss(out[:n_lab], T_lab, weights)
    l2, p2, d2 = centernet_loss(out[n_lab:], T_ps, weights)
    dout = xp.concatenate([d1, d2 * weight], axis=0)
    return l1 + weight * l2, dict(p1, **{"ps_" + k: v for k, v in p2.items()}), dout
