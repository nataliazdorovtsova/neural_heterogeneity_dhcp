# Figures

Every figure is made by a script in `scripts/` (named in SUPPLEMENT.md) and
saved as PNG and PDF in the style of `figstyle.py`. Scripts find the folder
through `paths.FIGURES`, selected with `NH_RUN=<run>`.

## Layout (since 2026-12-03)

| folder | run | data | status |
|---|---|---|---|
| `nx25/` | `nx25` (DECISIONS D28) | o25 networks, networkx subgraph centrality (binary, logged) in 12 lobes; Anchal's PLS covariates | **current (primary, D29)**: steps 2–6 (b6–b12, fig7) and PLS (`b13_pls`); provisional until the edge-count question is settled (S47) |
| `fx25/` | `fx25` (DECISIONS D31, D32) | fixed-count 25% networks (`perbin25fix_mst_n753_nbins9`), `nx.communicability` (binary, mean to other regions, log) in 12 lobes | **current (primary)**: full pipeline (b5–b15) |
| `fx20/` | `fx20` (D31, D32) | as fx25 on the fixed-count 20% networks | threshold check: full pipeline |
| `o25/` | `o25` (DECISIONS D25, D26) | each infant's own 25% network (perbin25_mst), weighted; communicability in 12 lobes; w25's cohort | complete (S44, S45) |
| `w25/` | `w25` (DECISIONS D24) | Anchal's group consensus mask (1,001 edges) ∪ each infant's maximum spanning tree, weighted; communicability in 12 lobes; twin-safe cohort | complete (S43); `b13b_pls_d22` = PLS with the 10 D22 scores (D25) |
| `archive/bin10_no7/`, `archive/bin10/` | D19–D23 | binarised networks (8–12% density), communicability in 12 lobes | archived: steps 1–6 complete (mostly null) |
| `archive/d18/` | D18 | 270 regional features, weighted, one clustering normaliser | archived |
| `archive/v1/` | original run | 270 regional features, clustering normalised per infant (axis 1 withdrawn, D17) | archived |

`archive/README.md` is the earlier README, with the figure lists of those runs.
SUPPLEMENT entries written before 2026-12-03 name the old paths
(`figures/d18/`, `figures/bin10/`, ...): these are now under `figures/archive/`.

## `w25/` and `o25/` figures

The names follow the bin10 steps:

| figure | step | script |
|---|---|---|
| `b5_model_selection` | 2: model selection (K, q) | `scripts/compare_models.py` |
| `b6`–`b9` | 3: trajectories, axes, spread | `scripts/summarise_bin10_step3.py` |
| `b7b_*` | 3b: spread with age | `scripts/summarise_scale.py` |
| `b10_covariates`, `b10b_ga_spread` | 4: infant characteristics | `scripts/run_bin10_step4.py` |
| `b11_prs`, `b11b_prs_factors` | 5, 5b: polygenic scores | `scripts/run_bin10_step5.py`, `run_bin10_step5b.py` |
| `b12_outcomes` | 6: behaviour at 18 months | `scripts/run_bin10_step6.py` |
| `b13_pls` | PLS: polygenic scores and behaviour × 12 lobes (fx runs: lobes age-adjusted directly, D24; a check from D33) | `scripts/fig_pls.py` |
| `b16_pls_lobes` | PLS: polygenic scores and behaviour × the mixture model's 12 lobe z-scores (D33, strand 2) | `scripts/fig_pls.py --dir pls` |
| `b17_pls_axes` | PLS: polygenic scores and behaviour × positions on the mixture model's axes (D33, strand 3) | `scripts/fig_pls.py --dir pls_axes` |
| `b14_global_weight` | total connection weight and the genetic check (o25, D26) | `scripts/run_global_weight.py` |
| `b15_lobe_strength` | lobe strength and the training / validation check (o25, D27) | `scripts/run_weight_followup.py` |

`o25/` has the same figures as `w25/` (names as above) plus `b14_global_weight` and `b15_lobe_strength`. `o25/iter2000/` keeps the step 3b–6 figures from the first step 3b fit (D27).
