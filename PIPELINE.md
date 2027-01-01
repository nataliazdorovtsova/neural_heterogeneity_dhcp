# Current pipeline — one table, checked against the code

What each step does **now**, for the primary run. Every run must match this
table; a change to any row is a decision (DECISIONS.md) and is applied to
every row that shares the element. Last audited: 2026-12-29 (D29, D30);
updated 2027-01-01 for the fx25 / fx20 runs (D31–D33, S48).

## Shared elements (all steps)

| element | current choice | decision | where in code |
|---|---|---|---|
| Primary run | **`fx25`**; threshold check **`fx20`** (S48) | D31, D32 | `paths.RUNS`, `paths.CURRENT_RUN` |
| Infants | earliest scan per infant, 670; family-safe split 568 training / 102 validation; the D20 seven excluded | D3, D20, D24 add. | `results/fx25/cohort/`, `excluded_infants.csv`, applied by `run_spec.load()` and `build_dense_lobes.py` |
| Network | **fixed count:** every infant keeps the same number of their strongest edges per distance bin (25% of possible; two longest bins merged, 9 bins) + own maximum spanning tree; FBC weights (`perbin25fix_mst_n753_nbins9`, 1,004–1,026 edges); check at 20% (`perbin20fix_mst_n753_nbins9`, 812–831) | D31 | `scripts/build_fixed_count_stack.py`, `paths.STACK` |
| Edges | edges that are zero in every primary infant removed (no effect on a nodal measure) | D28 | `build_dense_lobes.py` |
| **Brain measure** | **`nx.communicability`** (binary graph): each region's mean communicability with the other 89 regions, log, mean per lobe (6 lobes × 2 hemispheres = 12) | D32 | `build_dense_lobes.py --measure nx_comm` |
| Brain-side age adjustment | always: the brain values are adjusted for PMA at scan (factor-model positions in steps 3–6 and both PLS strands (D33); direct lobe z-scores only as a PLS check; a PMA spline when a brain variable is not age-adjusted, e.g. total weight) | D21, D24 add., D30 | see rows below |
| Genetic-side covariates | sex, GA at birth, PMA at scan (spline), ancestry PC1–10; EUR ancestry only (n = 411) | D9, D22, D28 | `run_bin10_step5.fit`, `run_pls.prs_covariates` |
| Behaviour-side covariates | sex, GA at birth, questionnaire age (no PMA at scan) | D28, D30 | `run_bin10_step6.fit`, `run_pls.behaviour_covariates --beh-age questionnaire` |
| Polygenic scores | the 10 D22 scores (one per condition); volume, ICVF, FA as positive controls | D22, D25 | `run_bin10_step5.PRIMARY` |
| Behaviour | 7 CBCL syndrome t-scores + 3 ECBQ broad scales at 18 months | D28 | `run_bin10_step6.CBCL`, `ECBQ` |

## Steps

| step | what | model / test | output (`results/fx25/`, `results/fx20/`) |
|---|---|---|---|
| 1 Features | 12 lobe values per infant; age-adjusted lobe z-scores for PLS (age model chosen by held-out fit: M0/M1/M2) | `build_dense_lobes.py` | `features/`, `positions_fx25.csv` |
| 2 Model selection | mixture of factor analysers with PMA-spline means; K = 1–2, q = 0–7; 5 family folds; one-SE rule. **Steps 3–6 use the selected model** | `run_spec.py`, `compare_models.py` | `selection.json` (fx25 and fx20: K = 1, q = 6; 5,000 sweeps, `NH_CV_NITER`) |
| 3 Axes | selected model; 1,000 permutations (family-wise), 1,000 bootstraps, 10 split-halves | `run_bin10_step3.sh` | `step3_summary.json`, `positions.csv` |
| 3b Spread with age | 39 specifications (layer 0/1/2, q = 0–7, + motion/hinge checks), CV + one-SE; 5,000 sweeps in CV and bootstrap (`NH_CV_NITER`); final fit 20,000 iterations; positions rescaled by s(t). **3b selects its own q** (fx25 and fx20: L1_q7) | `run_bin10_step3b.sh` (`NH_CV_NITER=5000 NH_SCALE_NITER=20000`) | `scale/`, `positions_scaled.csv` |
| 4 Infant characteristics | position ~ x + PMA spline [+ GA]; 6 predictors × axes 1–3, Bonferroni 18; × 12 lobes, BH 72; SEs clustered by family | `run_bin10_step4.py` | `step4/` |
| 5 Polygenic scores | position ~ PRS + genetic-side covariates; 10 × axes 1–3, BH 30; lobes BH 120 | `run_bin10_step5.py` | `step5/` |
| 5b Genetic factors | 5 factor means (Grotzinger groups), same model; BH 15 | `run_bin10_step5b.py` | `step5b/` |
| 6 Behaviour | behaviour ~ position + behaviour-side covariates; 10 × axes 1–3, BH 30; lobes BH 120; partial Spearman beside | `run_bin10_step6.py` | `step6/` |
| PLS, lobes (strand 2) | **from D33:** the 12 lobe z-scores of the mixture model (`positions_scaled.csv`, step 3b) × 10 PRS, and × 10 behaviour scales; covariates residualised from both blocks (genetic-side / behaviour-side); 10,000 family permutations and bootstraps; gatekeeping for LV2+; BH over the two LV1 (genes, behaviour) **within each strand** (D33). Direct lobe z-scores (`positions_<run>.csv`, D24) kept as a check | `run_pls.py --brain lobes --positions positions_scaled.csv --prs-primary d22 --beh-age questionnaire` | `pls/` (check: `pls_<run>/`) |
| PLS, axes (strand 3) | **D33:** positions on all axes of the step 3b model × the same two blocks, same settings | `run_pls.py --brain axes ...` | `pls_axes/` |

## Total connection weight (D26, D27; post hoc, exploratory)

Not a nodal measure, so it does not depend on the brain measure: log of the
sum of FBC edge weights of the same network (`results/<run>/network_totals.csv`;
for fx25/fx20 the edge count is fixed, so this is mean edge weight). Not age-adjusted, so
every model includes PMA: genetic side as above (PMA spline); behaviour side
as step 6 **plus linear PMA at scan** (`run_global_weight.py` sets
`WITH_SCAN_AGE`). Outputs in `results/<run>/global_weight/`,
`results/<run>/weight_followup/`.

## Secondary and archived runs

| run | differs from the primary in | status |
|---|---|---|
| `fx20` | fixed count at 20% instead of 25% | threshold check (S48) |
| `nx25` | `nx.subgraph_centrality` on each infant's own 25% network (edge count varies with PMA) | archived, provisional (S47) |
| `o25` | strength-normalised weighted communicability (Crofts–Higham); steps 3–6 on K = 1 although step 2 chose K = 2; step 6 with PMA at scan | secondary (D29) |
| `w25` | group consensus mask + MST; strength-normalised communicability | archived comparison (S43) |
| `bin10`, `bin10_no7` | binarised density-averaged networks, shared (not family-safe) cohort | archived (S34–S42) |

## Known open points (from the 2026-12-29 audit)

1. **The "25%" networks are not fixed-density.** Edge count 711–1,007
   (median density 0.22), and it *falls* with PMA (r = −0.68). The primary
   measure is binary, so edge count feeds straight into it. **Cause
   (2026-12-29, from Anchal's `session_connectivity_stats.csv`):** each
   infant keeps 25.6% (0.252–0.258) of *their own nonzero* edges, not 25% of
   all possible edges; kept edges vs nonzero edges r = 1.00. Younger infants
   have more nonzero edges (2,783–3,970; r = −0.69 with PMA), so they keep
   more. Asked Anchal whether this is intended and whether a fixed-count
   version (same number of edges per bin for every infant) exists.
   **History:** found on 2026-10-08 (D4), and a fixed-count rebuild was
   requested (25% of *possible* edges per bin = 1,001 for everyone + own
   MST). It was never delivered in that form: Anchal's rebuild (w25, D24) used
   one group mask for everyone. bin10 (D19) fixed the count but thresholded
   globally (no distance bins). D25 (o25) returned to `perbin25_mst` without
   D4 being raised again.
2. **Weighted vs binary.** D24 chose weighted edges (Duncan); D28 made the
   primary measure binary (networkx binarises). The weights now enter only
   through total connection weight, which is the one positive result.
3. **Two age adjustments of the same lobe values:** direct lobe z-scores
   (PLS) and factor-model positions (steps 4–6). bin10: r ≥ 0.977; to be
   checked on nx25. **From D33 the PLS uses the model's values too**; the
   direct version stays only as a check. fx25/fx20: r = 0.985–0.99 per lobe (S48).
4. Step 3b chooses q separately from step 2 (o25: both 7; fx25/fx20: step 2 q = 6, step 3b q = 7). Steps 4–6 and both PLS analyses (D33) use the step 3b model's positions; step 3 tests the step 2 model.
5. D26 behaviour models use linear PMA; D26 genetic models use a PMA spline.
6. The validation infants have been looked at more than once; D27's
   "replication" is a consistency check within the same sample.
7. GWAS sources behind the polygenic scores are not yet confirmed (yh03).
8. **Convergence is checked for every fit before its result is used.** nx25
   step 2: all K = 1 fits converged, but every K = 2 fit with q ≥ 1 failed
   the rule (relative change < 10⁻⁶) in at least one fold at 1,000 sweeps.
   The selection (K1q7 over K2q6 by 15.8) compared converged with
   unconverged fits. In the next run, step 2 gets more sweeps and the
   selection is accepted only when the compared fits converged.
9. ~~Which communicability is "the lab's" is not settled.~~ **Settled by D32 (nx.communicability, mean to other regions).** The
   primary measure (D28) is `nx.subgraph_centrality` = the *diagonal* of
   `nx.communicability` (a region's walks back to itself), on the binary
   graph. The evidence that this is Anchal's measure is one archived
   threshold-test script (`archive_not_in_use/connectome_threshold_tests/
   run_topological_measures.py`). Her current scripts compute no
   communicability. The lab's generative-network-model code in her folder
   (`gnm/utils/graph_properties.py`) defines communicability as the
   **weighted, strength-normalised** `exp(S^-1/2 W S^-1/2)`, which is our
   original measure (o25). To confirm with Anchal / the published methods
   before the next run.
10. **Closed by S48 (fx25/fx20):** open point 1 (fixed count, D31) and the
    convergence rule (point 8: all fits used converged; step 3b needed the
    `NH_CV_NITER` fix). **New:** the global level still follows the infant's
    pre-threshold density (axis 1 β ≈ 0.8, S48), and step 3b axes 5–6 are not
    stable one by one (S48); axes 1–4 are.
11. **Step 3's permutation test cannot pass a small axis after one takes > 90%
    (S49 simulation).** The sequential factor-analysis test
    (`scripts/sim_minor_axis_test.py`) retains 6 axes at fx25 and fx20,
    including axis 4. Report it beside step 3's test.
