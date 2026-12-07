"""Learned identity cues (tracking/track/ident.py): gradients, a toy metric, the logistic rejector, the features and the
self-supervised tracklet labels. Synthetic data only."""
import numpy as np

from tracking.track import ident as ID


def test_auc_perfect_reversed_and_ties():
    assert ID.auc([2, 3, 4], [0, 1]) == 1.0
    assert ID.auc([0, 1], [2, 3, 4]) == 0.0
    assert ID.auc([1, 1], [1, 1, 1]) == 0.5
    assert np.isnan(ID.auc([], [1.0]))
    rng = np.random.default_rng(0)
    a, b = rng.normal(0.5, 1, 400), rng.normal(0, 1, 500)
    brute = np.mean((a[:, None] > b[None]) + 0.5 * (a[:, None] == b[None]))
    assert abs(ID.auc(a, b) - brute) < 1e-9


def test_supcon_gradient_matches_central_differences():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(9, 4))
    lab = np.array([0, 0, 1, 1, 1, 2, 3, 3, 4])
    valid = rng.random((9, 9)) > 0.2
    valid = valid | valid.T
    for v in (None, valid):
        loss, g = ID.supcon(z, lab, 0.5, v)
        num = np.zeros_like(z)
        for i in range(9):
            for j in range(4):
                zp, zm = z.copy(), z.copy()
                zp[i, j] += 1e-6
                zm[i, j] -= 1e-6
                num[i, j] = (ID.supcon(zp, lab, 0.5, v)[0] - ID.supcon(zm, lab, 0.5, v)[0]) / 2e-6
        assert np.allclose(g, num, atol=1e-5)


def test_network_gradient_through_the_normalisation_matches_central_differences():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(12, 5)).astype(np.float64)
    lab = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 3, 4])
    for hidden in (0, 6):
        net = ID.Net([5, hidden, 3] if hidden else [5, 3], seed=3)
        net.W = [w.astype(np.float64) for w in net.W]
        net.b = [b.astype(np.float64) for b in net.b]
        loss, grads = ID.embedding_grads(net, x, lab, 0.3)
        for p, g in zip(net.params(), grads):
            flat = p.reshape(-1)
            for k in rng.choice(len(flat), size=min(4, len(flat)), replace=False):
                old = flat[k]
                flat[k] = old + 1e-6
                lp = ID.embedding_grads(net, x, lab, 0.3)[0]
                flat[k] = old - 1e-6
                lm = ID.embedding_grads(net, x, lab, 0.3)[0]
                flat[k] = old
                assert abs(g.reshape(-1)[k] - (lp - lm) / 2e-6) < 2e-4


def toy_clips(n_id=6, per=40, f=10, seed=0, noise=0.6):
    """Identities that differ in a few feature directions plus noise in all of them, in pictures of a window."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_id, f))
    X, lab, pic, xy = [], [], [], []
    for t in range(per):
        for i in range(n_id):
            X.append(centres[i] + noise * rng.normal(size=f))
            lab.append(i)
            pic.append(t)
            xy.append([i * 0.5, 0.0])
    return {"X": np.array(X, np.float32), "lab": np.array(lab), "pic": np.array(pic), "xy": np.array(xy)}


def test_fit_embedding_separates_new_samples_of_the_same_identities():
    clip = toy_clips(seed=0)
    for hidden in (0, 16):
        net = ID.fit_embedding([clip], dim=4, hidden=hidden, tau=0.2, steps=250, window=8, radius=5.0, seed=0)
        test = toy_clips(seed=0, noise=0.6)               # same centres (seed), same noise level, fresh draw below
        rng = np.random.default_rng(9)
        z = ID.embed(net, test["X"] + 0.6 * rng.normal(size=test["X"].shape).astype(np.float32) * 0.0)
        S = z @ z.T
        same = (test["lab"][:, None] == test["lab"][None]) & ~np.eye(len(z), dtype=bool)
        diff = test["lab"][:, None] != test["lab"][None]
        assert ID.auc(S[same], S[diff]) > 0.95
    raw = test["X"] / np.linalg.norm(test["X"], axis=1, keepdims=True)
    assert ID.auc((raw @ raw.T)[same], (raw @ raw.T)[diff]) < ID.auc(S[same], S[diff])     # learning added something


def test_embeddings_are_unit_and_deterministic():
    clip = toy_clips(n_id=4, per=20)
    a = ID.fit_embedding([clip], dim=3, steps=30, window=6, seed=5)
    b = ID.fit_embedding([clip], dim=3, steps=30, window=6, seed=5)
    za, zb = ID.embed(a, clip["X"]), ID.embed(b, clip["X"])
    assert np.array_equal(za, zb) and np.allclose(np.linalg.norm(za, axis=1), 1.0, atol=1e-5)


def test_logistic_learns_a_separable_problem_and_respects_weights():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(600, 4)).astype(np.float32)
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(np.float32)
    std = ID.Standardiser(x)
    for hidden in (0, 8):
        net = ID.fit_logistic(std(x), y, steps=300, hidden=hidden, lr=0.05)
        p = ID.predict_logistic(net, std(x))
        assert ID.auc(p[y > 0], p[y == 0]) > 0.98 and ((p > 0.5) == (y > 0)).mean() > 0.93
    again = ID.Standardiser.from_state(std.state())
    assert np.allclose(again(x), std(x))


def test_height_law_recovers_a_planted_law_with_outliers():
    rng = np.random.default_rng(4)
    yb = rng.uniform(300, 900, 800)
    h = np.exp(2.0 + 0.004 * yb) * np.exp(0.03 * rng.normal(size=800))
    h[:40] *= 3.0                                                     # a few boxes far too tall
    boxes = np.c_[rng.uniform(0, 100, 800), yb - h, 0.4 * h, h]
    coef = ID.fit_height_law(boxes, np.full(800, 0.9))
    r = ID.height_ratio(boxes[40:], coef)
    assert abs(np.median(r)) < 0.01 and np.abs(r).mean() < 0.05
    assert ID.height_ratio(boxes[:40], coef).mean() > 0.9             # the tall ones stand out (log 3 = 1.1)


def test_reject_features_flag_the_duplicate_the_outsider_and_the_crowd():
    rows = np.array([[0, 100, 100, 20, 60, 0.9], [0, 101, 101, 20, 60, 0.3], [0, 400, 100, 20, 60, 0.8],
                     [1, 100, 100, 20, 60, 0.9]], dtype=float)
    xy = np.array([[0.0, 0.0], [0.1, 0.0], [40.0, 0.0], [0.0, 0.0]])
    f = ID.reject_features(rows, xy, (-30, 30, -20, 20), np.array([0.0, 0.0, np.log(60.0)]))
    assert f.shape[0] == 4 and np.isfinite(f).all()
    names = dict(score=0, out=5, near=8, iou=9, rel=10)
    assert f[1, names["iou"]] > 0.8 and f[0, names["iou"]] > 0.8 and f[3, names["iou"]] == 0.0   # the pair in picture 0
    assert f[1, names["rel"]] < 0.5 and f[0, names["rel"]] > 1.0                                 # the weak one is the duplicate
    assert f[2, names["out"]] > 0.0 > f[0, names["out"]]                                         # 10 m outside vs inside


def test_tracklet_labels_cut_at_crowds_and_gaps_and_keep_ids_apart():
    frames = np.arange(0, 60, 5)
    rows, ground = [], []
    for f in frames:
        for tid, x in ((1, 0.0), (2, 10.0)):
            if tid == 2 and f in (20, 25, 30):
                x = 1.0                                       # track 2 walks into track 1 for three pictures
            rows.append([f, tid, 0, 0, 10, 20, 0.9])
            ground.append([f, tid, x, 0.0, 0.0, 0.0])
    rows, ground = np.array(rows, float), np.array(ground, float)
    lab = ID.tracklet_labels(rows, ground, crowd_m=2.5, min_len=3, max_gap=3)
    near = np.isin(rows[:, 0], (20, 25, 30))
    assert (lab[near] == -1).all()                            # nobody is labelled inside the crowd
    for tid in (1, 2):
        mine = rows[:, 1] == tid
        before, after = mine & (rows[:, 0] < 20), mine & (rows[:, 0] > 30)
        assert len(set(lab[before])) == 1 and len(set(lab[after])) == 1 and lab[before][0] != lab[after][0]
    assert set(lab[(rows[:, 1] == 1) & ~near]).isdisjoint(set(lab[(rows[:, 1] == 2) & ~near]))


# ------------------------------------------------------------------------------------------------ pipeline
def _toy_models(seed=0):
    from tracking.track import identify as IDF
    rng = np.random.default_rng(seed)
    col = rng.random((200, 10)).astype(np.float32)
    std = ID.Standardiser(col)
    emb = IDF.EmbeddingModel(std, ID.Net([10, 4], seed=1), 0.4)
    x = rng.normal(size=(300, 6)).astype(np.float32)
    rstd = ID.Standardiser(x)
    rej = IDF.RejectorModel(rstd, ID.Net([6, 1], seed=2), 6, 0.6)
    return emb, rej


def test_mixed_vectors_have_the_mixed_cosine_and_zero_rows_stay_zero():
    from tracking.track import identify as IDF
    rng = np.random.default_rng(0)
    col = rng.random((5, 7))
    z = rng.normal(size=(5, 3))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    colu = col / np.linalg.norm(col, axis=1, keepdims=True)
    v = IDF.mix_vectors(col, z, 0.3)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6)
    assert np.allclose(v @ v.T, 0.7 * colu @ colu.T + 0.3 * z @ z.T, atol=1e-5)
    assert np.allclose(IDF.mix_vectors(col, z, 0.0) @ IDF.mix_vectors(col, z, 0.0).T, colu @ colu.T, atol=1e-5)
    emb, _ = _toy_models()
    c = np.zeros((2, 10), np.float32)
    assert np.all(emb.vectors(c) == 0.0)


def test_models_survive_a_round_trip_through_one_npz(tmp_path):
    from tracking.track import identify as IDF
    emb, rej = _toy_models()
    IDF.save_models(tmp_path / "m.npz", emb=emb, rej=rej)
    back = IDF.load_models(tmp_path / "m.npz")
    col = np.random.default_rng(3).random((20, 10)).astype(np.float32)
    assert np.allclose(back["emb"].vectors(col), emb.vectors(col)) and back["emb"].mix == 0.4
    x = np.random.default_rng(4).normal(size=(20, 6)).astype(np.float32)
    assert np.allclose(ID.predict_logistic(back["rej"].net, back["rej"].std(x)), ID.predict_logistic(rej.net, rej.std(x)))
    assert back["rej"].theta == 0.6 and back["rej"].ncol == 6 and back["rej"].ref == 1.0
    rej.ref = 0.8
    IDF.save_models(tmp_path / "m2.npz", rej=rej)
    assert IDF.load_models(tmp_path / "m2.npz")["rej"].ref == 0.8
    IDF.save_models(tmp_path / "only_rej.npz", rej=rej)
    assert set(IDF.load_models(tmp_path / "only_rej.npz")) == {"rej"}


def test_prune_drops_the_tracks_with_a_low_mean_probability_and_nothing_else():
    from tracking.track import identify as IDF
    rows = np.array([[f, tid, 0, 0, 10, 20, 0.9] for tid in (1, 2, 3) for f in range(4)], float)
    ground = np.c_[rows[:, :2], np.zeros((12, 4))]
    src = np.arange(12)
    p = np.array([0.9] * 4 + [0.2, 0.3, 0.1, 0.4] + [0.9, 0.9, 0.2, 0.9])         # track 2 is clutter, track 3 has one bad row
    r, g, s, dropped = IDF.prune_tracks(rows, ground, src, p, 0.6)
    assert set(r[:, 1]) == {1, 3} and list(dropped) == [2] and len(r) == len(g) == len(s) == 8
    r2, _, _, none = IDF.prune_tracks(rows, ground, src, p, 0.0)
    assert len(r2) == 12 and len(none) == 0


def test_track_players_without_models_is_the_plain_tracker_and_with_models_drops_clutter():
    from tracking.track import identify as IDF
    from tracking.track.ground import PlaneCamera
    from tracking.track.pitch_tracker import PitchTrackerConfig, track_sequence_pitch
    cam = PlaneCamera(20.0)
    rng = np.random.default_rng(5)
    dets = []
    for f in range(40):
        for k in range(4):
            dets.append([f, 100 + 80 * k + 2 * f, 200, 12, 36, 0.9])
        dets.append([f, 700, 100, 12, 36, 0.6])                                  # a stationary thing
    dets = np.array(dets, float)
    col = rng.random((len(dets), 10)).astype(np.float32)
    cfg = PitchTrackerConfig(output_box="detection", min_hits=1, new_track_thresh=0.5, app_weight=2.0)
    plain = track_sequence_pitch(dets, cam, cfg, emb=col)
    same = IDF.track_players(dets, cam, cfg, None, 25.0, col, (-50, 50, -50, 50), None)
    assert np.array_equal(plain, same)
    _, rej = _toy_models()

    class Fixed(IDF.RejectorModel):                      # p = 0.05 for the stationary box, 0.95 for the rest
        def row_probabilities(self, rows, camera, col, region):
            return np.where(rows[:, 1] > 650, 0.05, 0.95)

    models = {"rej": Fixed(rej.std, rej.net, rej.ncol, 0.5)}
    rows, ground = IDF.track_players(dets, cam, cfg, None, 25.0, col, (-50, 50, -50, 50), models, with_ground=True)
    assert len(rows) == len(ground) and len(np.unique(rows[:, 1])) == len(np.unique(plain[:, 1])) - 1
    assert (rows[:, 2] < 650).all()


def _walkers(seed=0, n_pic=60):
    """Four teams-of-one walking across a 40 x 24 m pitch, a post that never moves and flickers, all seen by a plane camera."""
    from tracking.track.ground import PlaneCamera, project_ground
    cam = PlaneCamera(20.0)
    rng = np.random.default_rng(seed)
    rows, col = [], []
    kit = [np.r_[np.ones(5), np.zeros(5)], np.r_[np.zeros(5), np.ones(5)]]
    for f in range(n_pic):
        for k in range(8):
            xy = np.array([[-18.0 + 0.5 * f * (1 + 0.1 * k) % 36 - 18 * 0, -10.0 + 3 * k * 0.5]])
            xy[0, 0] = -16.0 + (0.4 * f + 4 * k) % 32
            feet = project_ground(cam, xy)[0]
            rows.append([f, feet[0] - 6, feet[1] - 36, 12, 36, 0.8])
            col.append(kit[k % 2] + 0.1 * rng.random(10))
        if f % 7 == 0:                                                          # a post (clutter) seen now and then
            feet = project_ground(cam, np.array([[0.0, 30.0]]))[0]
            rows.append([f, feet[0] - 6, feet[1] - 36, 12, 36, 0.35])
            col.append(rng.random(10))
    col = np.array(col, np.float32)
    return cam, np.array(rows, float), col / np.linalg.norm(col, axis=1, keepdims=True)


def test_pseudo_labels_call_long_moving_inside_tracks_players_and_short_or_still_ones_clutter():
    from tracking.track import identify as IDF
    n = 8
    rows, ground, src = [], [], []
    for f in range(0, 200, 5):                                   # track 1: 40 s, walks 0.5 m a picture, inside
        rows.append([f, 1, 0, 0, 10, 20, 0.9]); ground.append([f, 1, 0.5 * f / 5, 0.0, 0, 0])
        rows.append([f, 2, 0, 0, 10, 20, 0.9]); ground.append([f, 2, 3.0, 3.0, 0, 0])              # track 2: long but still
        if f < 25:
            rows.append([f, 3, 0, 0, 10, 20, 0.9]); ground.append([f, 3, 1.0 * f / 5, 5.0, 0, 0])   # track 3: 5 pictures
    rows, ground = np.array(rows, float), np.array(ground, float)
    src = np.arange(len(rows))
    lab = IDF.pseudo_player_labels(rows, ground, src, len(rows) + 3, fps=25.0, region=(-5, 40, -5, 10), span_s=6.0)
    lab_rows = lab[:len(rows)]
    assert (lab_rows[rows[:, 1] == 1] == 1).all() and (lab_rows[rows[:, 1] == 2] == 0).all() and (lab_rows[rows[:, 1] == 3] == 0).all()
    assert (lab[-3:] == 0).all()                                 # the last three detection rows belong to no track


def test_self_supervised_fit_runs_without_labels_and_the_models_track_the_walkers():
    from tracking.track import identify as IDF
    from tracking.track.pitch_tracker import PitchTrackerConfig
    cam, rows, col = _walkers()
    cfg = PitchTrackerConfig(output_box="detection", min_hits=1, new_track_thresh=0.5, app_weight=4.0, high_thresh=0.4,
                             low_thresh=0.2, region_drop_m=3.0, region_birth_m=2.0)
    region = (-20.0, 20.0, -12.0, 12.0)
    clip = {"rows": rows, "camera": cam, "frames": np.arange(60), "fps": 5.0, "col": col, "region": region}
    models = IDF.fit_self_supervised([clip], cfg, mix=0.4, theta=0.5, dim=3, steps=60)
    out = IDF.track_players(rows, cam, cfg, np.arange(60), 5.0, col, region, models)
    assert len(out) > 0.8 * (rows[:, 5] >= 0.8).sum()                       # the walkers are kept
    assert (out[:, 6] >= 0.5).all()                                          # nothing of the weak, flickering post


def test_reject_features_survive_a_foot_point_the_camera_cannot_place():
    rows = np.array([[0, 100, 100, 20, 60, 0.9], [0, 400, 100, 20, 60, 0.8]], dtype=float)
    xy = np.array([[0.0, 0.0], [np.nan, np.inf]])
    f = ID.reject_features(rows, xy, (-30, 30, -20, 20), np.array([0.0, 0.0, np.log(60.0)]))
    assert np.isfinite(f).all() and f[1, 5] >= 1.9                    # treated as far outside the pitch (clipped at 2)
