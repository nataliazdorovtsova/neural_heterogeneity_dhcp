# Figures

Every figure is made by a script in `scripts/` and saved as PNG and PDF in
the style of `figstyle.py`. Scripts find their folder through
`paths.FIGURES` (`NH_RUN=<run>`).

## Layout (since 2026-12-31)

| where | run | what |
|---|---|---|
| `figures/` (this folder) | **`fx25`, the current run** (DECISIONS D31–D33) | fixed-count 25% networks (`perbin25fix_mst_n753_nbins9`), `nx.communicability` (binary, mean to the other regions, log) in 12 lobes |
| `fx20/` | `fx20`, threshold check of the current run | the same on the fixed-count 20% networks; same figure names |
| `archive/` | every earlier run | `nx25`, `o25`, `w25`, `bin10`, `bin10_no7`, `d18`, `v1`; see `archive/README.md` |

When the current run changes, its figures move to `archive/<run>/` and
`paths.CURRENT_RUN` is updated.

**Status, 2027-01-01:** all figures are from the converged step 3b rerun
(5,000 sweeps in model comparison and bootstrap; 20,000 in the final fit).
`b10b` exists only for fx20, where GA at birth passes on an axis.

## Figures of the current run

The paper has three strands, all from the mixture model (D33): (1) how
infants differ; (2) the model's lobe values vs genes and behaviour; (3) the
model's axes vs genes and behaviour.

| figure | step | script |
|---|---|---|
| `fig7_model_comparison` | 2: model selection (K, q) | `scripts/compare_models.py` |
| `b6`–`b9` | 3: trajectories, axes, spread, axis significance | `scripts/summarise_bin10_step3.py` |
| `b7b_spread_age_model` | 3b: spread with age | `scripts/summarise_scale.py` |
| `b10_covariates`, `b10b_ga_spread` | 4: infant characteristics | `scripts/run_bin10_step4.py` |
| `b11_prs`, `b11b_prs_factors` | 5, 5b: polygenic scores | `scripts/run_bin10_step5.py`, `run_bin10_step5b.py` |
| `b12_outcomes` | 6: behaviour at 18 months | `scripts/run_bin10_step6.py` |
| `b16_pls_lobes` | PLS, strand 2: the model's 12 lobe z-scores × polygenic scores and × behaviour | `scripts/fig_pls.py --dir pls` |
| `b17_pls_axes` | PLS, strand 3: positions on the model's axes × polygenic scores and × behaviour | `scripts/fig_pls.py --dir pls_axes` |
| `b18_axis4` | strand 3: what axis 4 is (lobe loadings, on the brain) and its behaviour PLS pattern (S48, S49) | `scripts/fig_axis4.py` |
| `b19_axis4_maturation` | strand 3: axis 4 region by region, vs age change, by Yeo network, spread with age (S50) | `scripts/axis4_maturation.py` |
| `b13_pls` | check: the same PLS on lobes age-adjusted directly (D24), not by the model | `scripts/fig_pls.py` |
| `b14_global_weight` | total connection weight and the genetic check (D26) | `scripts/run_global_weight.py` |
| `b15_lobe_strength` | lobe strength and the training / validation check (D27) | `scripts/run_weight_followup.py` |
