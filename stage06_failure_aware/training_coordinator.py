"""Trigger RL training batches and checkpoint re-evaluation.

Input:  scenario batch + current π0.5 ckpt + GPU budget
Output: new ckpt path + diagnostic metrics for weakness_tracker update

Loop (keep official RoboDojo test OUTSIDE this feedback loop):
  1. eval on fixed diagnostic validation set
  2. analyze failures → update weakness DB
  3. schedule targets
  4. generate scenarios
  5. RL (+ optional self-imitation on successes)
  6. re-eval diagnostic set → next round
"""

from __future__ import annotations

# TODO: wire stage04 train_manager + stage08 eval_manager (diagnostic split only)
