"""The linear assignment problem, our own: the Hungarian method by shortest augmenting paths. In place of
scipy.optimize.linear_sum_assignment for the tracker (tracking/track/tracker.py), the tracking metrics
(tracking/eval/mot.py), the ball context's player matching (train/ball/context.py) and tools/track_real.py, with
its interface: linear_sum_assignment(cost, maximize=False) -> (rows, cols).

The problem. A cost matrix C, n_r x n_c with n_r <= n_c (a taller one is solved transposed): give every row a
column of its own, sigma(i) all distinct, minimising sum_i C[i, sigma(i)] (maximize: minimising -C). A cell of
+inf is a pair that cannot be (the matrix is then "infeasible" when no complete assignment of finite cost
exists); NaN and -inf are errors. Returns (rows, cols), int64, rows ascending: min(n_r, n_c) pairs.

The method (Kuhn 1955, Munkres 1957; the shortest augmenting path form of Jonker & Volgenant 1987, for
rectangular matrices as Crouse 2016 gives it). Dual potentials u (rows) and v (columns) keep every reduced cost
c_ij - u_i - v_j >= 0, and 0 on every assigned pair. Rows enter one at a time. For row i0, a Dijkstra search over
the reduced costs grows a tree of alternating paths from i0: d_j is the cheapest path cost to column j found so
far; the cheapest column not yet in the tree joins it (at d* = its d_j), and when it is assigned, the search goes
on from the row that holds it,

    d_j <- min(d_j, d* + c_ij - u_i - v_j)    for the row i just reached,

until the column joining is unassigned (the sink). The path to it is flipped (every column on it goes to the row
before it: i0 is assigned, the rows on the path keep a column each) and the potentials move,

    u_i0 += d*,    u_i += d* - d_sigma(i) for the other rows reached,    v_j -= d* - d_j for the columns in the tree,

which keeps every reduced cost >= 0 and the assigned ones 0; after the last row the assignment and the
potentials satisfy complementary slackness, so the assignment is optimal. O(n_r^2 n_c) at most. No column
reachable at a finite cost: infeasible.

Ties. Where several columns are equally cheap, the search takes an unassigned one (the path ends there);
otherwise the order in which it scans the columns decides: last column first, a column taken out of the scan
replaced by the last one still in it. These are the choices scipy's implementation makes, kept so that a tie is
broken as it was before this module replaced it: the callers' matches, and every number computed from them, are
the same as before, bit for bit (tests/solve/test_assign.py checks the pairs against scipy's on thousands of
matrices full of ties). The arithmetic is theirs too (the same sums in the same order), so that a near tie is
not broken the other way by rounding.

Speed. The first step of every row's search runs over all columns with v alone (u_i0 = 0 until i0 enters), and
most rows end there (their cheapest column is free): those rows are done with whole-row array operations, the
potentials unchanged but u_i0; only a row whose cheapest column is taken runs the search step by step.

References (the method is ours; these are where its parts come from):
  Kuhn, The Hungarian method for the assignment problem, Naval Res. Logist. Q. 2, 1955; Munkres, Algorithms for
    the assignment and transportation problems, J. SIAM 5(1), 1957.
  Jonker & Volgenant, A shortest augmenting path algorithm for dense and sparse linear assignment problems,
    Computing 38, 1987.
  Crouse, On implementing 2D rectangular assignment algorithms, IEEE Trans. Aerosp. Electron. Syst. 52(4), 2016.
"""
import numpy as np


def linear_sum_assignment(cost, maximize=False):
    """The one-to-one assignment of min(n_r, n_c) rows and columns with the least (maximize: greatest) summed
    cost. Returns (rows, cols), int64 arrays, rows ascending. ValueError: not a matrix, NaN or -inf (+inf when
    maximizing) in it, or no complete assignment of finite cost."""
    C = np.asarray(cost)
    if C.ndim != 2:
        raise ValueError(f"expected a matrix (2-D array), got a {C.ndim}-D array")
    C = np.array(C, dtype=float)
    nr, nc = C.shape
    if nr == 0 or nc == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    transpose = nc < nr
    if transpose:
        C = np.ascontiguousarray(C.T)
    if maximize:
        C = -C
    if not (C > -np.inf).all():         # NaN or -inf
        raise ValueError("matrix contains invalid numeric entries")
    col4row = _shortest_augmenting_paths(C)
    if col4row is None:
        raise ValueError("cost matrix is infeasible")
    if transpose:
        order = np.argsort(col4row)
        return col4row[order].astype(np.int64), order.astype(np.int64)
    return np.arange(C.shape[0], dtype=np.int64), col4row.astype(np.int64)


def _shortest_augmenting_paths(C):
    """col4row of an optimal assignment of a cost matrix with n_r <= n_c and no NaN / -inf; None if infeasible."""
    nr, nc = C.shape
    u, v = np.zeros(nr), np.zeros(nc)
    col4row, row4col = [-1] * nr, [-1] * nc      # the assignment (lists: most rows touch single entries)
    path = np.full(nc, -1, np.int64)
    reverse = np.arange(nc - 1, -1, -1)
    low = first = None                  # every row's cheapest reduced cost and its first column, while v is as then
    fast_rows, fast_u = [], []          # rows done in one step: u_cur = lowest, written into u when u is next read
    for cur in range(nr):
        if low is None:                 # v changed (or first use): the first step of the rows still to come
            R = C[cur:] - v
            low, first, base = R.min(1).tolist(), R.argmin(1).tolist(), cur
        lowest = low[cur - base]
        if lowest == np.inf:            # no column at a finite cost
            return None
        j = first[cur - base]           # the first cheapest column; the scan meets the last one first
        if row4col[j] < 0:              # free: the path is one edge, and only u_cur moves
            fast_rows.append(cur)
            fast_u.append(lowest)
            row4col[j], col4row[cur] = cur, j
            continue
        r = C[cur] - v                  # the reduced costs of the whole row (u_cur = 0 before it enters)
        tied = np.flatnonzero(r == lowest)
        taken = np.array(row4col)
        free = tied[taken[tied] < 0]
        if free.size:                   # a free column among the equally cheap: it ends the path
            j = int(free[0])
            fast_rows.append(cur)
            fast_u.append(lowest)
            row4col[j], col4row[cur] = cur, j
            continue
        if fast_rows:
            u[fast_rows] += fast_u
            fast_rows, fast_u = [], []
        sink, spc, SR, SC, min_val = _search(C, u, v, taken, path, cur, r, int(tied[-1]), lowest, reverse)
        if sink < 0:
            return None
        u[cur] += min_val               # the potentials: reduced costs stay >= 0, assigned ones 0
        rows = np.flatnonzero(SR)
        rows = rows[rows != cur]
        u[rows] += min_val - spc[np.array(col4row)[rows]]
        cols = np.flatnonzero(SC)
        v[cols] -= min_val - spc[cols]
        j = sink                        # flip the path
        while True:
            i = int(path[j])
            row4col[j] = i
            col4row[i], j = j, col4row[i]
            if i == cur:
                break
        low = None                      # v moved: the rows to come see new reduced costs
    return np.array(col4row, np.int64)


def _search(C, u, v, row4col, path, cur, r, j, lowest, reverse):
    """Row cur's Dijkstra search, its first step (reduced costs r over all columns, cheapest `lowest` at the
    assigned column j) already made. Returns (sink, path costs, rows reached, columns in the tree, d*); sink -1
    when no free column is reachable at a finite cost."""
    nr, nc = C.shape
    spc = r.copy()                      # every column's path cost after the first step
    path[:] = cur
    SR, SC = np.zeros(nr, bool), np.zeros(nc, bool)
    SR[cur] = True
    SC[j] = True
    remaining = reverse.copy()          # the scan order: last column first ...
    k = nc - 1
    remaining[nc - 1 - j] = remaining[k]   # ... a column taken out replaced by the last one in the scan
    min_val = lowest
    i = int(row4col[j])
    while True:
        SR[i] = True
        rem = remaining[:k]
        d = min_val + C[i, rem] - u[i] - v[rem]
        better = d < spc[rem]
        if better.any():
            jb = rem[better]
            path[jb] = i
            spc[jb] = d[better]
        vals = spc[rem]
        lowest = vals.min()
        if lowest == np.inf:
            return -1, spc, SR, SC, min_val
        tied = np.flatnonzero(vals == lowest)
        free = tied[row4col[rem[tied]] < 0]
        pos = int(free[-1]) if free.size else int(tied[0])   # the last free one the scan meets, else the first
        min_val = lowest
        j = int(rem[pos])
        SC[j] = True
        remaining[pos] = remaining[k - 1]
        k -= 1
        if row4col[j] < 0:
            return j, spc, SR, SC, min_val
        i = int(row4col[j])
