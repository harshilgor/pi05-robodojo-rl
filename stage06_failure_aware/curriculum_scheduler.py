"""Select high-priority skills for the next RL batch under a GPU-hour budget.

Heuristic (engineering proposal, not a proven optimum):

    Priority = Importance × FailureRate × Learnability

Learnability ≈ recent diagnostic success − previous diagnostic success
on a FIXED validation set (never the official held-out RoboDojo test set).

Keep a small exploration budget for uncertain skills and some general-task
practice to limit forgetting (ALP-GMM / learning-progress inspired).
"""

from __future__ import annotations

# TODO: rank Weakness rows → TrainingTarget list
# TODO: persist scheduler state across rounds
