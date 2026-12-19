"""Stage 5 — Automatic curriculum learning: sample the next scenario.

Goal: Use CurriculumManager distributions to request new randomized
training scenarios (via Stage 1 generator + validator).

What to implement here:

  - Ask CurriculumManager for a difficulty (or full distribution sample).
  - Call EnvironmentGenerator.sample(...), then EnvironmentValidator;
    reject/retry invalid layouts.
  - A reasonable initial policy: increase difficulty only after a rolling
    success rate exceeds a threshold; decrease it when performance is too
    poor to yield useful learning signal (thresholds live in config).
  - Optional later extension: an LLM proposes task variants / constraints,
    but the simulation validator remains the authority on physical
    validity and challenge level — never trust LLM layouts blindly.
  - Feed accepted scenarios into Stage 2 RolloutManager / Stage 4 training.

Suggested API:
    TaskSampler.sample(n=1) -> list[EnvironmentConfig]
    TaskSampler.sample_with_retries(max_tries=...) -> EnvironmentConfig

Completion test: Show that sampled difficulty responds to training
performance without collapsing into only easy or only impossible scenarios
(plot or log difficulty vs rolling success over a mock run).

What you'll learn: Curriculum sampling, exploration vs competence, and
validator-gated automated task generation.
"""

# TODO: sample difficulty → generate → validate → return usable scenarios
