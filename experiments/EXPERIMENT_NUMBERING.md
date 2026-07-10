# Class I Experiment Numbering

This document records the canonical numbering after the July 10 cleanup. Use this
mapping when citing results or adding new Class I experiments.

## Canonical Families

| Family | Scope |
|---|---|
| I13 | IMMD losses |
| I14 | MonoReg losses and MonoReg ablations |
| I15 | IMMD + MonoReg combined losses |
| I16 | Ensemble, gating, stacking, and routing over model pools |
| I19 | PGA post-hoc correction |
| I20 | Legacy PGA applications; prefer I19 for new PGA work |
| I27 | Progression-aware descriptors and supervised delta-loss studies |
| I28 | CIC / drift / domain-adaptation losses |
| I29 | Sequence-length imbalance and case-balanced training |
| I30 | Curriculum / anti-curriculum variants |

## Recent Canonical IDs

| Canonical ID | Description | Notes |
|---|---|---|
| I27_S1 | Cumulative descriptor experiments | CumDelta/CumRaw FeatLSTM/FeatGRU |
| I27_S2 | Progression-aware loss study | Delta Huber, consistency, combo; canonical source for fixed delta arms |
| I27_S3 | Delta Huber + DWA | DWA applied to supervised delta loss |
| I27_S4 | Delta lambda sweep and Huber beta sensitivity | Interrupted full run is marked partial; rerun before citing beta sensitivity |
| I19_S3 | PGA on I27_S2 delta-loss predictions | PGA belongs to I19 even when source predictions come from I27 |
| I28_S1 | CIC drift loss ablation | Keep I28 reserved for drift/domain-adaptation losses |
| I29_S1 | Case-balanced loss ablation | Interrupted full run is marked partial |

## Cleanup Rules

- Do not mix multiple experiment families under the same `I*/S*` directory.
- Smoke runs are retained but must not be included in leaderboard-style summaries.
- Interrupted runs get a `status.json` with `include_in_leaderboard=false`.
- Use `experiments/experiment_registry.csv` as the current index of execution directories.
- If a result is moved, update the script docstring, output path, `summary.json`, and `run_log.txt` path strings together.

