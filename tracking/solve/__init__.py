"""Our own numerical methods in place of SciPy's.

    assign.py  the linear assignment problem: the Hungarian method by shortest augmenting paths
               (used by the tracker and the tracking metrics)

The interface is the part of scipy.optimize.linear_sum_assignment that the callers use, so a caller
swaps the import and nothing else; tracking/tests/solve checks it against brute force and, if SciPy is
installed, against SciPy (reference only).
"""
