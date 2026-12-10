# Project Rosetta DSPy Pilot — Local Splits (`rosetta` Suite)

Generated: `2026-12-07T22:36:20.651475+00:00`

## Aggregate Scorecard (Intent-to-Treat)

| Arm | Macro chrF++ | Δ vs Baseline [95% CI] | Failures | Mean IBM1 Recall | Cloning Violations | Mean s/verse |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 28.65 | — | 0/46 | 0.721 | 0 | 3.47 |
| `dspy_rules` | 28.29 | -0.16 [-2.62, +2.32] | 0/46 | 0.766 | 0 | 2.10 |
| `dspy_decomposed` | 24.45 | -3.22 [-9.04, +1.06] | 0/46 | 0.786 | 0 | 7.04 |
| `dspy_compiled` | 28.29 | -0.16 [-2.62, +2.32] | 0/46 | 0.766 | 0 | 1.05 |

## Per-Language Breakdown (Mean chrF++ / Corpus chrF++)

| Arm | `gju` | `mgh` |
|---|---:|---:|
| `baseline` | 24.46 (19.22) | 32.84 (26.39) |
| `dspy_rules` | 23.47 (19.48) | 33.11 (30.48) |
| `dspy_decomposed` | 17.05 (18.39) | 31.85 (29.49) |
| `dspy_compiled` | 23.47 (19.48) | 33.11 (30.48) |
