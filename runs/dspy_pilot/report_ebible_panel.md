# Project Rosetta DSPy Pilot — Frozen 8-Language eBible Panel (24 Units, k=10)

Generated: `2026-12-07T22:21:33.527603+00:00` | Metric parity max diff vs `ebiblebench`: `0.0000`

## Primary Contrast (Identical 10 Exemplars Held Constant Across All Arms)

| System / Arm | Macro chrF++ | Δ vs Local Baseline [95% CI] | Δ vs Raw Luna [95% CI] | Failures | Mean s/verse |
|---|---:|---:|---:|---:|---:|
| `baseline` | 22.15 | — | -13.60 [-17.12, -9.95] | 0/24 | 4.75 |
| `dspy_rules` | 22.40 | +0.25 [-3.54, +3.57] | -13.35 [-16.75, -10.22] | 0/24 | 4.68 |
| `dspy_decomposed` | 23.16 | +1.02 [-2.95, +4.52] | -12.59 [-16.22, -9.44] | 0/24 | 9.15 |
| `dspy_compiled` | 22.57 | +0.42 [-3.74, +4.08] | -13.18 [-17.01, -9.60] | 0/24 | 3.80 |
| Raw Fable (10-ex, frontier) | 38.10 | — | — | 2/24 | — |
| Raw Luna (10-ex, frontier) | 35.75 | — | — | 0/24 | — |
| Raw Sonnet (10-ex, frontier) | 29.55 | — | — | 3/24 | — |

## Per-Language Mean chrF++

| Arm | `aii` | `gaq` | `kgk` | `lif` | `mpj` | `tzo` | `usa` | `wbi` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 30.26 | 19.31 | 23.98 | 27.46 | 17.06 | 20.22 | 7.74 | 31.14 |
| `dspy_rules` | 33.40 | 24.81 | 22.76 | 18.83 | 11.18 | 19.36 | 17.12 | 31.73 |
| `dspy_decomposed` | 30.93 | 22.37 | 24.13 | 22.96 | 15.11 | 16.60 | 19.68 | 33.51 |
| `dspy_compiled` | 28.88 | 27.08 | 26.60 | 18.83 | 12.12 | 19.36 | 15.93 | 31.73 |
