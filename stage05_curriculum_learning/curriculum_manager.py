"""Stage 5 — Automatic curriculum learning: performance → difficulty.

Goal: Track how the policy is doing across task variants and choose the
difficulty distribution for upcoming training episodes — without
collapsing to only easy or only impossible work.

What to implement here:

  Three core responsibilities:
    1) Track performance by task variation / difficulty bin
       (rolling success rate, failure modes, sample counts).
    2) Select the difficulty distribution for future episodes
       (up-weight mid-success “learnable” bins; keep a floor of easy
       coverage; avoid flooding with hopeless hard tasks).
    3) Ensure a portion of training still covers easier tasks so skills
       do not forget and self-imitation still receives successes.

  - Expose a distribution or difficulty sample that TaskSampler consumes.
  - Persist curriculum state (so runs can resume).
  - Log distribution shifts over time for Stage 8 experiment E writeups.

Suggested API:
    CurriculumManager.update(trajectory_or_metrics)
    CurriculumManager.difficulty_distribution() -> dict[level, prob]
    CurriculumManager.sample_difficulty(rng) -> level
    CurriculumManager.save / load

Completion test: Simulate rising then falling success rates and show the
manager increases then decreases difficulty without going to 100% easy or
100% hard.

What you'll learn: Adaptive curricula, competence tracking, and catastrophic
forgetting safeguards via easy-task replay.
"""

# TODO: track per-variant performance and output a difficulty distribution
