# Figures

Every figure is made by a script in `scripts/` (named in SUPPLEMENT.md) and
saved as PNG and PDF in the style of `figstyle.py`. Scripts find the folder
through `paths.FIGURES`, selected with `NH_RUN=<run>`.

## Layout (since 2026-12-03)

| folder | run | data | status |
|---|---|---|---|
| `w25/` | `w25` (DECISIONS D24) | Anchal's group consensus mask (1,001 edges) ∪ each infant's maximum spanning tree, weighted; communicability in 12 lobes; twin-safe cohort | **current** |
| `archive/bin10_no7/`, `archive/bin10/` | D19–D23 | binarised networks (8–12% density), communicability in 12 lobes | archived: steps 1–6 complete (mostly null) |
| `archive/d18/` | D18 | 270 regional features, weighted, one clustering normaliser | archived |
| `archive/v1/` | original run | 270 regional features, clustering normalised per infant (axis 1 withdrawn, D17) | archived |

`archive/README.md` is the earlier README, with the figure lists of those runs.
SUPPLEMENT entries written before 2026-12-03 name the old paths
(`figures/d18/`, `figures/bin10/`, ...): these are now under `figures/archive/`.

## `w25/` figures

The names follow the bin10 steps:

| figure | step | script |
|---|---|---|
| `b5_model_selection` | 2: model selection (K, q) | `scripts/compare_models.py` |
| `b6`–`b9` | 3: trajectories, axes, spread | `scripts/summarise_bin10_step3.py` |
| `b7b_*` | 3b: spread with age | `scripts/summarise_scale.py` |
| `b10_covariates`, `b10b_ga_spread` | 4: infant characteristics | `scripts/run_bin10_step4.py` |
| `b11_prs`, `b11b_prs_factors` | 5, 5b: polygenic scores | `scripts/run_bin10_step5.py`, `run_bin10_step5b.py` |
| `b12_outcomes` | 6: behaviour at 18 months | `scripts/run_bin10_step6.py` |
| `b13_pls` | PLS: polygenic scores and behaviour × 12 lobes | `scripts/fig_pls.py` |
