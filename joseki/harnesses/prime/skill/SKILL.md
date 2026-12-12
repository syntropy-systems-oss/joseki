---
name: joseki_actions
description: Run train.py under the compute budget (`test`) or submit train.py for grading (`submit`).
---

# Joseki Actions

Call directly from the Python kernel:

- `await joseki_actions(action="test", seed=0)` — runs `train.py` under remaining `compute_budget` and returns stdout/stderr.
- `await joseki_actions(action="submit")` — grades `train.py` under `train_budget`. Ends rollout on pass; returns error on failure.
