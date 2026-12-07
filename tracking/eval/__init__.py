"""Evaluation: metrics and synthetic inputs, kept independent of the methods they grade.

Nothing here imports from the pipeline packages (``tracking.track`` etc.), so a
bug in a method cannot silently cancel out in its own evaluation
(docs/MASTER_PLAN.md §6.3 rule 4).
"""
