# Analysis decisions

A running record of choices made, why, and what is still open. Newest section
last. Numbers here were measured on the actual data, not assumed — the scripts
that produced them are named alongside.

---

## D1. Data source — local copies, read-only genetics
**2026-10-02, revised 2026-10-08**

All connectome and behavioural data is a **local copy** under `data/`, taken
from ab15's tree and verified byte-for-byte (`DATA_PROVENANCE.md`). Reason: she
reorganises frequently — the symlinks this project started with broke within 24
hours — and copying removes any chance of writing into her folder.

**Polygenic scores are the exception: read in place, never copied.** They sit
behind a restricted five-person access group. This project lives on
`/imaging/astle`, readable by the whole lab group. Copying would widen access
beyond who is authorised under the dHCP 2026 agreement. `paths.PRS` points at
the controlled location.

---

## D2. Inference engine — NumPyro / JAX, explicit marginalisation
**2026-10-01**

CPU-only (no GPUs on this cluster: 37 nodes, 32 CPUs each, no GRES, 7-day limit).
`JAX_ENABLE_X64=1` is mandatory — float32 is not adequate for Cholesky factors
and log-determinants of a 270-dim covariance.

The discrete cluster label is **marginalised explicitly with `logsumexp`**, not
enumerated. NumPyro's enumeration requires `funsor`, which is broken against
jax >= 0.4.3x. Explicit marginalisation is faster anyway and keeps per-infant
responsibilities available as `exp(lp - logsumexp(lp, axis=0))`.

---

## D3. The sample is 753 SESSIONS from 670 INFANTS
**2026-10-08**

Verified: 753 rows, 670 unique `dhcp_id`, **83 repeat scans**. The methods
supplement states "each of N infants contributes one usable connectome" — this
is not true of the stack as delivered.

**99% of repeat scans are preterm infants** (median gap 7.3 wk, max 16.7 wk) —
scanned once early and again near term-equivalent age. So the dependence is
confounded with the preterm contrast, which is the contrast most likely to drive
group structure.

| sample | n | corr(PMA, PNA) |
|---|---|---|
| all sessions | 753 | +0.164 |
| **earliest scan per infant** | **670** | **+0.039** |
| latest scan per infant | 670 | +0.233 |

**Decision:** earliest scan per infant as primary (near-orthogonal clocks, clean
independence, matches ab15's PLS-C selection); all 753 sessions as sensitivity.

**Non-negotiable either way:** cross-validation and the held-out validation split
must be grouped on `dhcp_id`, not on rows. Held-out predictive density is the
sole basis for selecting K, q, covariance sharing, trajectory shape and clock —
session-level splitting would inflate it and bias selection toward complexity,
and nothing else in the design would catch it.

---

## D4. Density is confounded with age and preterm status
**2026-10-08 — the most consequential finding so far**

The per-bin 25% + MST rule takes the top 25% of each subject's **observed**
edges. Since pre-threshold density falls steeply with PMA, that confound passes
almost perfectly through:

- `corr(retained edges, pre-threshold edges) = +0.999`
- post-threshold density: mean 0.218, sd 0.013, **range 0.178–0.251**
- `corr(density, PMA) = -0.669` (pre-threshold was -0.688 — barely reduced)
- preterm 0.2249 vs term 0.2144, t = 11.6, p = 1.3e-28

Effect on the three measures:

| measure | r(age) | r(density) | r(age \| density) |
|---|---|---|---|
| strength | +0.891 | -0.734 | +0.770 |
| **clustering** | **+0.133** | -0.418 | **-0.264** |
| log-communicability | +0.067 | -0.036 | +0.059 |

**Clustering's age trend reverses sign** once density is controlled. RQ1 would
otherwise report the opposite of what the data support for segregation.

**Decision:** request a fixed-density rebuild from ab15 — top 25% of *possible*
connections within each distance bin (1001 edges for everyone), same Betzel
bin logic, same MST union. Pending that, carry density as a covariate and treat
any uncorrected age effect in clustering as unsafe.

Rejected alternative: keep variable density and regress it out. At r = -0.669
with PMA, that removes genuine age signal too.

NB: the `density` column in `participants_with_index.csv` is the **pre**-threshold
figure (0.854). Post-threshold density must be computed from the stack.

---

## D5. Regional measures — definitions fixed here
**2026-10-08**

ab15's topology numbers were computed for a previous project and are not
authoritative (confirmed by her). We compute our own and pin the definitions:

- **Strength** — weighted row sum. (Her `localmean_degree` is also weighted
  strength, not binary degree; they coincide at 17.7.)
- **Clustering** — NetworkX weighted = **Onnela**, normalised by the
  **per-subject** maximum weight. Scale-free, unlike Barrat.
- **Communicability** — `expm(D^-1/2 W D^-1/2)` (Crofts & Higham), regional mean
  **excluding the diagonal**, then **log**-transformed.

The normalisation is not optional. `expm` on raw µ weights is dominated by
exp(λ_max): ab15's `localmean_sub_centrality` has mean 1.15e9, sd 4.1e9, max
6.3e10 — four orders of magnitude, unusable per-subject. Normalised, max is 1.24.

**Add Crofts & Higham (2009) to the reference list.**

---

## D6. Coordinates WILL be standardised
**2026-10-08 — overrides the methods supplement**

§1 says "I will not standardise the coordinates across measures", on the grounds
that factor analysis estimates a separate residual variance per coordinate. That
is correct **for the likelihood** and false for everything we report. Measured:

| measure | mean | sd |
|---|---|---|
| strength | 17.49 | 10.61 |
| clustering | 0.0189 | 0.0124 |
| log-communicability | -4.16 | 0.359 |

**Variance ratio strength : clustering = 733,000 : 1.**

Consequences if left unstandardised: "each measure averaged across regions" and
the group-ordering rule are numerically pure strength; eigenvectors of C_k are
not scale-invariant, so the leading axis is the strength block and the
segregation/integration contrast the study hopes to find cannot emerge; the
shared-λ smoothness variant is not scale-invariant; and PCA initialisation of
the loadings becomes a strength detector.

**Decision:** z-score each of the 270 coordinates using **training-fold moments
only**. Also makes the ψ-scaling of the spline penalty (raised in review) far less
damaging, since residual variances become comparable across coordinates.

---

## D7. Edge weights are not streamline counts
**2026-10-08**

Edge weight = Σ SIFT2 streamline weights × participant-specific µ = relative
fibre-bundle capacity. The proposal's Data section says "streamline-count
matrices" and **must be corrected**.

**2026-11-03, ab15 confirmed the weight scale.** Each infant's SIFT2-weighted
connectome is multiplied by its own µ (`tcksift2 -out_mu`); the saved µ
matrices equal raw × µ exactly. No further per-subject scaling (total weight,
streamline count or brain volume) is applied; max normalisation appears only
in QC display figures. Before µ, FODs were put on a common scale across
infants: shared (Pietsch) response functions → `dwi2fod` → `mtnormalise` →
sum of the two normalised WM FODs → tractography and SIFT2. No `dwinormalise`.
This is the MRtrix-recommended setup for comparing FBC across subjects (Smith
et al. 2022). So between-infant differences in total FBC are retained by
design and are as comparable as current methods allow; the global-scale axis
(S29) is not a processing artefact of the weights.

---

## D8. No additional motion exclusions — but motion is a reporting diagnostic
**2026-10-08 (ab15 confirmed the preprocessing)**

Motion was corrected at source (SHARD, Christiaens et al. 2021) and the dHCP QC
gate already removed 129 of 887 sessions on dMRI quality. ab15 confirms no
further exclusions are needed. **Agreed — we add none.**

Checked rather than assumed. Residual `qc_dmri_eddy_rel_motion` on our sessions
(745 of 753 have a QC row): median 1.56, p95 3.94, max 16.3.

| | r |
|---|---|
| motion vs PMA | −0.141 |
| motion vs GA at birth | −0.173 |
| preterm vs term (median) | 1.61 vs 1.52 |

Motion is **not** meaningfully confounded with age or preterm status — unlike
density (D4) — so it cannot masquerade as a developmental or group effect. That
is the reassurance that makes "no exclusions" safe.

But it is not inert:

| measure | r(motion) | r(motion \| age) |
|---|---|---|
| strength | −0.143 | +0.046 |
| clustering | +0.099 | +0.121 |
| **log-communicability** | **−0.266** | **−0.242** |

An association of ≈ −0.24 with log-communicability survives age adjustment. This
matters specifically for RQ2, which *is* the characterisation of between-infant
variation: a nuisance axis driven by scan quality could surface as one of the
recovered directions of variation.

**Decision:** no exclusions; instead, after fitting, correlate each infant's
position along each axis of Cₖ with residual motion. An axis that tracks motion
is an artefact, not biology. Same logic as the preterm-ARI diagnostic (Stage 5).

---

## D9. Ancestry PCs found — and the PRS are already EUR-restricted
**2026-10-08**

`paths.ANCESTRY_PCS` → `genetics_qc/plink/dhcp_imputed/dhcp.hg19.EUR.eigenvec`
(not in `prs/`, which is why the first search missed them). 50 PCs.

Two sets exist, and the distinction matters:

| file | n |
|---|---|
| `dhcp.hg19.eigenvec` (all genotyped) | 766 |
| `dhcp.hg19.EUR.eigenvec` | **569** |
| `dhcp_prs_all.csv` | **569** |

The PRS row count matches the EUR eigenvec exactly, so **the scores were
computed only for the European-ancestry subset**. Use the EUR PCs; they are the
ones that correspond to the PRS sample.

No further attrition: **all 415** of our PRS infants have PCs, and 341 have PRS
+ PCs + CBCL. Convention is the first 5–10 PCs as covariates (PC1–5 carry 21.9%
of genotypic variance, PC1–10 31.7%).

**Caveat to state in any write-up:** the genetics arm covers 415 of 670 infants
(62%), and the restriction is *by ancestry*. Whatever we find genetically does
not automatically generalise to the full cohort.

---

## D10. The log belongs on clustering, not communicability
**2026-10-08 — overrides the methods supplement, measured on the training set**

§1 says: "I will log-transform communicability because its raw distribution is
strongly right-skewed." On this data, after the degree normalisation of D5, that
is backwards. Median |skew| across the 90 regions, 569 training infants:

| coordinate | median \|skew\| |
|---|---|
| communicability, raw | **0.41** |
| communicability, logged | 0.67 — the log makes it *worse* |
| strength, raw | 0.26 |
| **clustering, raw** | **1.51** — 33 of 90 regions exceed \|skew\| 2 |
| clustering, logged | **0.24** |

The supplement's reasoning was sound for *unnormalised* communicability, which
is dominated by exp(λ_max) and wildly skewed. Adopting Crofts & Higham
normalisation (D5) removes the premise: the normalised measure is bounded and
already symmetric.

**Decision:** communicability enters raw; clustering enters as
`log(c + 1e-4)`. The offset sits below the smallest observed nonzero (4.6e-4),
so real values are undistorted, and it keeps the 62 exact zeros (0.12% of
values) finite. Resulting median |skew| is 0.25 / 0.25 / 0.43 across the three
measures, against 0.25 / 1.61 / 0.68 before.

Both transforms remain switchable in `features.regional_features()`, so the
supplement's original choice is one flag away.

**Flag for sign-off:** this changes two documented methods decisions. The
evidence is in `results/features/` and reproducible from
`scripts/extract_features.py`.

---

## D11. The three measures are not redundant — gate passed
**2026-10-08**

Degree-normalising communicability builds strength into it, so there was a real
risk that two of the three measures were one measure. Checked on the training
set, across-infant correlation per region:

| pair | median r | IQR |
|---|---|---|
| strength vs communicability | +0.595 | [+0.39, +0.74] |
| strength vs clustering | +0.066 | [-0.04, +0.18] |
| clustering vs communicability | -0.029 | [-0.19, +0.15] |

Strength and communicability share moderate variance but are far from
collinear; at the global-mean level r is only +0.29. Clustering is close to
orthogonal to both. **Three genuinely complementary measures — proceed as
specified.**

---

## D12. Non-converged specs are rerun at 1000 sweeps, not reported as-is

*2026-10-15.* In the K×q sweep (job 4132482, 250 ECM sweeps per restart), 9 of
35 specs had at least one fold whose best restart had not met the
convergence criterion (relative change < 1e-6 on the final sweep). They are
K1q15, K1q25, K2q25, K3q15, K3q25, K4q15, K5q5, K5q10 and K5q15, mostly at
large K or q. Two more specs, K4q25 and K5q25, crashed at initialisation: a
k-means start cluster had ≤ 25 members, so it had fewer than q residual
directions to seed the loadings.

- **Fix:** the missing loading columns are filled with small random columns
  (1% of the residual SD). Zero columns would never move under ECM. Specs
  whose start clusters were large enough draw no extra random numbers, so
  their initialisations are unchanged.
- **Rerun:** all 11 specs at 1000 sweeps (job 4164190, about 430 core-hours).
  The provenance files are timestamped, so collect_sweep takes the newest
  file per spec. The 250-sweep files stay on disk.
- **Why it matters:** the K1-vs-K2 comparison turns on lpd margins of tens to
  hundreds of units. An unconverged fold understates its spec's lpd, so the
  comparison has to wait for converged fits.

---

## D13. Figures follow the project style guide (Wong palette, serif)

*2026-10-16.* All figures now use Natalia's figure style guide in place of the
proposal-figure styling (S12). The guide names a `geodesic_style` package that
is not installed on the cluster, so `figstyle.py` implements it directly,
mirroring HMM_MEG/analysis/viz/style.py. That means the Wong palette, serif
type at 16/14/11 pt, L-shaped axes, the four standard sizes, grey dashed
reference lines, rounded-top bars with thin black edges, and PNG (150 DPI) +
PDF output.

Colours carry fixed meanings across figures:
- each K has its own Wong colour and marker;
- preterm is vermillion and term (the reference group) is neutral grey;
- ordered quantities (age, q) use Blues;
- signed quantities (loadings, correlations) use RdBu_r, red = higher.

Wong defines no continuous scales; Blues and RdBu_r follow the HMM_MEG choice.

Layout changes this required:
- the model-selection figure is two panels (double column), and the
  group-collapse panel became its own single-column figure (fig2b);
- the region-profile heatmap is split by hemisphere so 11 pt region names fit;
- panel titles are the guide's 16 pt bold titles, and notes are 11 pt.

---

## D14. One population (K = 1); q = 70 selected, q not bracketed; interpret axes 1–3

*2026-10-22. Evidence: SUPPLEMENT S16–S20.*

- **K = 1.** On paired per-infant comparison, one group beats two at every
  q ≥ 15 (z = 7.6 to 14.5) and ties at q = 10. Two groups win only when
  within-group covariance is too poor (q ≤ 5). This holds on the 101
  validation infants, scored once: +3,606 ± 446, with 96/101 infants
  favouring K = 1 (S17).
- **q = 70 by the pre-set one-SE rule**, but only because it is the largest q
  tried. The score still rises, and every step is several SEs. The rule cannot
  bracket q on this grid. q = 70 is the predictive model, and the
  validation score (104.5 per infant vs 106.1 in CV) shows it does not overfit.
- **Interpretation is restricted to axes 1–3.** All axes beat the permutation
  null (S18), but only axes 1–3 replicate in independent halves (S19).
  Axes 1–3 are identical across q = 5–70, so the choice of q does not change
  what is interpreted. Axes 4 onwards are reported as a block of smaller,
  less stable structure.

---

## D15. Initialisation: 20 random starts per fit is sufficient; no further seed checks

*2026-10-22.* Every model is fitted from 20 random starts in each CV fold
(100 per specification), and from 20 starts for the final fits; seeds are
fixed and recorded. One-group fits reach a single optimum from all starts
(spread 0.0 at q = 5, 15, 25, 70). Two-group fits are multimodal (spread 392
at K = 2, q = 25), so under-optimising K = 2 is a conceivable bias towards
K = 1. But the K = 1 margins at q ≥ 15 (z = 7.6–14.5) are far larger than a
better K = 2 optimum could plausibly recover, and the only close case (q = 10,
a tie) carries no conclusion. Not run, and held in reserve should a reviewer
ask:
- more starts for K = 2;
- repeated CV over new fold partitions;
- refitting the final models with fresh seeds;
- a record of how many of 20 starts reach the best K = 2 optimum.

---

## D16. Axes 1–3 survive removing the threshold; axis 1's density link is not a threshold artefact

*2026-10-23. Evidence: SUPPLEMENT S26.* Refitting on unthresholded networks
recovers axes 1–3:
- as patterns: |cos| 0.89 / 0.91 / 0.71;
- as infant orderings: r = 0.88 / 0.97 / 0.82.

Axis 1 grows (6.8% → 20.6%) and still correlates with post-threshold density
(−0.20) where no threshold acts. The interpretation of axes 1–3 stands. The
density caveat on axis 1 changes from "possible thresholding artefact" to
"tracks an underlying edge-weight property of unknown origin".

The fixed-density rebuild (D4) is now a refinement rather than a blocker. The
measure-set checks (communicability swapped for eigenvector centrality, or
dropped) go ahead as agreed.

---

## D17. Axis 1 is withdrawn: it was produced by Onnela's per-infant max normalisation

*2026-10-26. Evidence: SUPPLEMENT S29, S32.* With clustering computed without
dividing by each infant's maximum edge weight, primary axis 1 disappears:
- best match |cos| 0.11;
- share 6.8% → 0.7%;
- infant scores r = 0.06.

Its −0.62 correlation with the maximum weight was the normaliser. Axes 2 and 3
survive (0.81 / 0.84; infant scores 0.94 / 0.83), and so does K = 1
(z = 9.5, 15.5). Axis 1 is not reported as biology. D16's statement that axis
1 is "not a thresholding artefact" stands, but S32 shows it is a normalisation
artefact.

---

## D18. Primary features: FBC weights kept, one clustering normaliser for every infant

*2026-11-04. Follows D7 (ab15's confirmation) and D17.*

**Decision.** Option (a) of the open item on the global weight scale:
- edge weights stay in FBC units (µ × SIFT2), with no per-infant rescaling;
- clustering uses one normaliser for every infant instead of each infant's
  maximum edge weight (feature set `perbin25_mst_cl`, the S32 variant). This
  is Onnela clustering × max W, so the only change is that the per-infant
  denominator is gone;
- strength and communicability are unchanged (communicability is already
  scale-free: it is degree-normalised before the matrix exponential);
- global connectivity (total FBC) is treated as a possible finding, reported
  with its age trajectory and its relation to head size, not normalised away.

**Why.** The weights were built to be comparable across infants (shared
response functions, `mtnormalise`, µ; D7), which is the MRtrix-recommended
setup for cross-subject FBC. Dividing by each infant's strongest edge then
adds noise from a single edge and produced the artefactual axis 1 (D17).
Total-weight normalisation (Wu et al. 2023) was considered and not adopted,
because it would remove global connectivity, which may be biology. The
density-matched binary networks of the lab's dHCP precedent (Mousley et al.
2025) remain an optional topology-only sensitivity check.

**Consequences.**
- Clustering now partly moves with overall connectivity, so the
  global-connectivity axis may involve clustering as well as strength.
- Clustering's age trajectory will be steeper: max W rises with PMA
  (r = 0.78), and dividing by it had flattened part of the age increase.
- Everything downstream of the features is rerun once (run `d18`, below).

**The rerun.** `scripts/slurm/run_d18.sh` (jobs 4746832–4746855), same settings
as the original run, normal QOS only. Outputs go to `results/d18/` and
`figures/d18/` (selected with `NH_RUN=d18`, see `paths.py`), so the original
run in `results/` and `figures/` is untouched.
- CV: K = 1 at q = 0–70 and K = 2 at q = 0–25, 1000 sweeps, 20 starts. K ≥ 3
  is not rerun: it lost at every q ≥ 5 in S15 and collapsed groups.
- Selection: paired per-infant comparison, 1-SE rule (unchanged).
- Final fits, 1,000 permutations (q = 15), 1,000 bootstrap replicates of the
  selected model, split-half at q = 15 and 70, summaries and figures.
- **The validation set is scored a second time.** It was scored once for the
  original features (S17), and the feature change was prompted by results on
  the training infants only. The result is reported as a second look, not as
  an independent test; `validate_once.py` records this in its output.

Estimated cost ≈ 2,400 core-hours, mostly the bootstrap (≈ 1,800 at q = 70).

---

## D19. Reframed design: binarised networks, one measure, lobe features (run `bin10`)

*2026-11-11. After the supervisor meeting (Duncan); plan in
`RESEARCH_PLAN_BIN10.md` (local only). Pilot: `scripts/build_bin10.py`,
`scripts/pilot_bin10.py`, `scripts/check_bin10_frontal.py` (jobs 4764211–15).*

**Decision.**
- **Networks:** binarised at a fixed density for every infant, from the
  unthresholded µ-weighted stack: the maximum-weight spanning tree (89 edges,
  so no region is disconnected), then the strongest remaining edges.
- **Density:** each region's value is averaged over 8, 9, 10, 11 and 12%
  (320–481 of 4,005 edges), centred on 10% (cost integration; Ginestet et
  al. 2011).
- **One measure: communicability** (degree-normalised, mean off-diagonal;
  D5), computed per region on the full 90-region network. It is read as the
  ease of communication by diffusion along all routes, short routes counting
  most (Estrada & Hatano 2008).
- **Lobe features:** the mean of each lobe × hemisphere group's regions,
  giving 12 features (feature set `bin10_comm_avg_lobe`). The model, the
  selection rule and the PRS/outcome plans are unchanged; figures show lobes,
  not nodes.

**Why.**
- In weighted networks, total connection weight dominates every measure
  (D18 axis 1, r = 0.89 with total weight). A fixed edge count removes it by
  construction: in the pilot, the mean change from 30 to 42 weeks is
  +0.08 SD of the spread, against 2.2 SD for weighted strength.
- This also resolves D4 (density confounded with age), without waiting for
  a rebuild.
- Communicability was preferred over between-lobe share (the other pilot
  candidate) for two reasons:
  - between-lobe share depends on lobe size (more possible within-lobe
    partners in a big lobe), so lobe levels are not comparable;
  - communicability has a mechanistic reading (diffusion).
  On the pilot criteria the two were close.
- Averaging over densities: at a single density, an infant's lobe values at
  8% or 12% agree only moderately with 10% (r = 0.48–0.78). The lobe pattern
  of the age change is more stable (r = 0.81, 0.86).

**Pilot facts (569 training infants).**
- Artefact links are small: |r| ≤ 0.15 with motion and with pre-threshold
  density, age-adjusted.
- The spread is not one global component (first PC 17% at 10%).
- Younger infants' networks are less like the consensus (r = 0.57 with PMA),
  so part of the early change may be noise in the youngest, mostly preterm,
  networks.

**Frontal skew (check, averaged features).** Frontal communicability is
left-skewed (−2.6 L, −2.3 R). This comes from 7 infants (1.2%) with
residual z < −3, down to −9.8. Without them, the skew is −0.2 / −0.3; a log
makes it worse (−2.8).
- The low values sit in orbitofrontal regions (gyrus rectus, orbital
  superior and middle frontal): in these infants, those regions keep only
  2–3 edges instead of 6–9.
- 6 of the 7 are preterm-born, scanned early (median PMA 34 vs 41 weeks),
  with more motion (median 2.7 vs 1.6) and higher radiology scores (median 3
  vs 2).
- Orbitofrontal cortex is prone to susceptibility signal loss in diffusion
  MRI. So these values most likely reflect acquisition (dropout, motion),
  not development. How to handle them is open (below).

---

## D20. The 7 orbitofrontal low-communicability infants are excluded

*2026-11-13. Natalia, after step 3 (SUPPLEMENT S36). Supersedes the
"keep them" choice of 2026-11-11 (D19).*

**Decision.** The 7 training infants with frontal communicability residual
z < −3 (D19) are excluded from the binarised analysis. Run `bin10_no7`
(562 training infants, selected q = 6) is now the **primary** result;
`bin10` (all 569) is kept as the sensitivity check. Steps 4–6 use
`bin10_no7`. The excluded infants are listed in
`results/bin10_no7/excluded_infants.csv` (local).

**Why.** The reason is data quality, not the results:
- the low values sit in orbitofrontal regions, which are prone to
  susceptibility signal loss; 6 of the 7 are preterm-born, scanned early,
  with more motion (D19);
- they make the frontal features skewed (−2.6 / −2.3; −0.2 / −0.3 without
  them) and form most of the small second group of the bin10 two-group
  model (step 2, S35).

**What does not change.** Step 3 is the same with or without them:
- the three axes above noise are the same patterns (|cos| 0.99, 1.00, 0.98
  between runs; principal angles 3°, 5°, 12°), each with permutation
  p = 0.001 (corrected) in both runs;
- the 30→42-week changes per lobe agree (r = 0.997 across the 12 lobes).

Without the 7, axes 1 and 2 are almost the same size (17.6% and 16.1%), so
they can swap between split halves; the three-axis set is stable (bootstrap
median angle 16°). Axes 1–3 are reported as a set, and their order is not
interpreted.

---

## D21. The spread around the trajectories scales with age (one shared scale)

*2026-11-17. Natalia asked for an age-dependent spread after step 3
(2026-11-14); the model is chosen by the pre-specified rule of plan section
4b (SUPPLEMENT S37).*

**Decision.** The binarised model (`bin10_no7`, K = 1, q = 6) gets **one age
scale for the whole spread**: C(t) = s(t)² C(40), with
log s(t) = g₁u + g₂u², u = (t − 40)/5, so s = 1 at 40 weeks, and an N(0, 1)
prior on g₁, g₂. Steps 4–6 use the age-adjusted positions in
`results/bin10_no7/positions_scaled.csv` (axis scores and lobe z-scores
divided by the spread at the infant's own age; the 7 `low7` infants are
dropped, D20). `positions.csv` (constant spread) is kept as a check.

**Why.**
- An age scale predicts held-out infants better at every q (q = 6: +122
  log-density units over 562 infants, SE 50). The fit gives s(30) = 1.52
  (95% band 1.41–1.64): the spread at 30 weeks is about 1.5× the spread at
  term.
- A scale per axis plus one for ψ (layer 2) predicts worse (−55, SE 20), and
  the axes are the same in infants scanned before and after 37 weeks (S37).
  The extra spread of the young infants is spread over all directions.
- A more flexible curve (log-linear above 36 weeks, free slopes in 32–36 and
  below 32 weeks) predicts worse than the quadratic (−42, SE 26).
- Head motion in the scale changes s(30) only from 1.52 to 1.44 and does not
  predict better (+7, SE 12). Motion is not in the scale; it stays an
  artefact check in steps 4–6.

**What does not change.** The axes: axes 1–3 of C(40) are within 2°, 3° and
7° (principal angles) of the step 3 axes, less than the bootstrap variation
(median 14°). Axes 1 and 2 rotate by 22° inside their common plane, which is
expected because they are almost equal in size (16.7% vs 16.3%); D20 already
reports axes 1–3 as a set. The permutation test and split-halves of step 3
are not repeated.

**Caveat.** Below 32 weeks (21 training infants) the quadratic curve is
higher than the observed spread (1.6 vs 1.3), so the age-adjusted positions
of these infants are about 20% too small. Step 4 repeats its main results
without the infants scanned before 32 weeks.

---

## D22. A pre-specified primary family of 10 polygenic scores

*2026-11-18. Natalia, before step 5 (plan section 6).*

**Decision.** The primary family for step 5 is one score per
neurodevelopmental or psychiatric condition (30 tests: 10 scores x axes 1–3,
BH FDR):

| condition | score |
|---|---|
| ADHD | `adhd2022` |
| autism | `asd2019` |
| early-diagnosed autism | `asd_early_2025` |
| schizophrenia | `scz2022` |
| bipolar disorder | `bip2024_noUKBB` |
| depression | `mdd2025_noUKBB` |
| anxiety | `anx2024` |
| OCD | `ocd2024` |
| anorexia nervosa | `an2019` |
| substance use disorder | `sud2023` |

- Positive controls (reported beside the family, not in it): `volume`,
  `ICVF`, `FA`.
- All 48 scores are still tested and reported as exploratory (BH FDR over
  48 x 3).
- Left out of the family: PTSD and panic (small GWAS), the subtype and
  difference scores (mostly repeat the main scores), the neurological
  scores (late-life conditions), and the later releases `adhd2025` and
  `anx2026` (source not yet confirmed; they can replace the 2022/2024 scores
  only by a new decision before the results are seen).

**Why.** One score per condition counts each condition once and keeps the
family small (n = 411 infants; 80% power for |r| ≈ 0.14 at one test).

**Open.** The GWAS behind each score is not recorded with the scores (PRS-CS,
computed by yh03); the sources are inferred from the names. Confirm them
with yh03 before any write-up.

---

## D23. Step 5b: five genetic factors instead of single scores

*2026-11-18. Natalia, after the step 5 null (S39). Defined after the step 5
results were seen; step 5 (D22) stays the pre-specified result. Committed
before step 5b was run.*

**Why.** Single polygenic scores are noisy and the 30-test family is
large; Natalia's colleague finds PRS links with edge-level outcomes in the
same data. A combined score per genetic factor is less noisy and needs fewer
tests.

**Decision.** Five factors, following the genomic factor model of
Grotzinger et al. 2022 (Nat Genet), built from the D22 scores:

| factor | scores |
|---|---|
| neurodevelopmental | `adhd2022`, `asd2019` |
| psychotic | `scz2022`, `bip2024_noUKBB` |
| internalising | `mdd2025_noUKBB`, `anx2024` |
| compulsive | `ocd2024`, `an2019` |
| substance use | `sud2023` |

- Factor score = mean of the z-scored scores (z within the 411 infants),
  z-scored again. Equal weights; no weights are estimated from our data.
- `asd_early_2025` is not used: it would count autism twice. It was the one
  nominal hit of step 5, so leaving it out is the conservative choice.
- Test: the step 5 model with the factor in place of the score
  (+ PC1–10, sex, GA at birth, PMA spline; SEs clustered by family).
  **Primary family: 5 factors × axes 1–3 = 15 tests, BH FDR.** Lobes
  (5 × 12, BH) secondary; sensitivity sets as in step 5.
- Reported as a follow-up defined after a null, not as a confirmatory test.

---

## D24. Partial least squares (PLS) on denser weighted networks (Duncan)

*2026-11-19. Natalia and Duncan, after steps 5, 5b and 6 were null. Replaces
a draft on segregation and triple-network measures, which was withdrawn
before it was committed or run.*

**Why.** The bin10 axes go with GA at birth but not with polygenic scores or
18-month behaviour. Duncan: keep the 12 lobes and one interpretable
measure, use the denser connectomes, and look at the covariance between
blocks with PLS instead of many single tests.

**Decision.**
- **Networks:** Anchal's rethresholded connectomes, about 25% dense, when
  ready. These are probably the fixed-density rebuild asked for in D4 (top
  25% of possible edges per distance bin + MST); Natalia confirms with
  Anchal.
- **Features:** weighted nodal communicability (Crofts–Higham,
  strength-normalised, `features.communicability`; invariant to a global
  rescaling of each infant's weights), averaged into the 12 lobe ×
  hemisphere groups, then age-adjusted as in D21. These values go into PLS
  directly (no factor model); the age trajectories are descriptive.
- **Method:** PLS correlation (McIntosh & Lobaugh 2004), `model/pls.py`.
  Both blocks are residualised on covariates and z-scored. 10,000
  family-block permutations (twins move as a pair), with deflation for
  LV ≥ 2. 10,000 family bootstraps, sign-matched (Procrustes alignment was
  mis-calibrated in simulation, S42). Replication: saliences from the
  training infants, latent correlation in the validation infants.
- **PLS 1:** 12 lobes × **one polygenic score per condition** (12 scores:
  ADHD, autism, anorexia, anxiety, bipolar, insomnia, depression, OCD,
  panic, PTSD, schizophrenia, substance use; the D22 choice where D22 has
  one). Covariates: PC1–10, sex, GA at birth, PMA spline. Sensitivity: the
  27 psychiatric / neurodevelopmental scores; all 48.
- **PLS 2:** 12 lobes × the 7 CBCL syndrome scales + 3 ECBQ scales (infants
  with all 10). Covariates: sex, GA at birth, PMA spline, age at each
  assessment. Sensitivity: ranks (CBCL floor).
- A significant LV is one with permutation p < 0.05; only those LVs are
  interpreted, through bootstrap ratios (|BSR| ≥ 2.58) and structure
  correlations.

**Addendum, 2026-11-19 (before Anchal's stack arrived; no result seen on it).**
- **Edges: weighted** (Duncan: "more information"). Natalia had first leaned
  to binary edges for topology; binarised, density-controlled analyses may
  follow later. `build_dense_lobes.py --binarise` is kept for that.
- **Age adjustment for PLS (Natalia):** direct lobe z-scores, not the factor
  model's, so the factor model stays simple. Spread model chosen by
  held-out log predictive density over M0 (constant), M1 (one age scale
  shared by the lobes, as D21) and M2 (one per lobe), 5 family-grouped
  folds, one-SE rule (`scripts/compare_age_spread.py`). On the bin10 values
  M1 won (M0 −54.8, SE 31.1; M2 −27.8, SE 10.2; s(30)/s(40) = 1.52, as D21);
  its z-scores correlate r ≥ 0.977 with the factor-model z-scores.
- **Twins kept together (Natalia):** the shared cohort (D3) splits 9 of 41
  multi-infant families between training and validation and 21 across
  folds. Run `w25` gets its own cohort (`scripts/make_family_cohort.py`):
  the minimum moves (9 infants between training and validation, 26 between
  folds) put each family on one side and in one fold. The shared cohort and
  the earlier runs are unchanged.
- **Run `w25`** (paths.RUNS): the whole pipeline again on Anchal's
  fixed-density rebuild (steps 1–6, figures), then the two PLS analyses.
  The D20 seven stay excluded (`results/w25/excluded_infants.csv`); the
  builder reports their values on the new stack.

**Addendum 2, 2026-11-26 (Natalia; before Anchal's stack arrived).**
- **Correction across the two PLS analyses:** Benjamini–Hochberg FDR over
  the two LV1 permutation p-values (q < 0.05: both pass if both p ≤ 0.05;
  otherwise the smaller passes if p ≤ 0.025). LV2 onwards (deflated) is
  tested only within an analysis whose LV1 passes, in order, stopping at
  the first LV with p ≥ 0.05 (sequential gatekeeping, so later, mostly
  noise LVs do not enlarge the family).
- **The D20 seven:** excluded, no with-them check (their data are flawed).
- **Total-weight rule:** if any age-adjusted lobe value correlates
  |r| ≥ 0.3 with total weight (after PMA), or edge count varies with PMA,
  PLS is repeated with total weight (and edge count) as covariates, as a
  labelled sensitivity analysis.

---

## D25. Run o25: each infant's own 25% network; 10 polygenic scores in the PLS

*2026-12-04. Natalia, after the w25 results (S43). Defined after w25 was
seen; w25 (D24) stays the reported pre-specified result. Committed before
o25 was run.*

**Why.** w25 lost the positive control: GA at birth went with bin10 axis 2
and 3 lobes, but with nothing in w25 (S43). In Anchal's stack 1,001 of about
1,070 edges are the same group mask in every infant, so only the weights
differ, and total weight correlates r = 0.90 with PMA. Natalia: go back to
the original weighted connectomes, which keep each infant's own topology,
and use fewer polygenic scores in the PLS.

**Decision.**
- **Run `o25`** (paths.RUNS): the w25 pipeline (D24 and its addenda:
  weighted communicability, 12 lobes, age adjustment chosen as in D24,
  steps 1–6, the two PLS analyses, BH FDR over the two LV1 p-values,
  total-weight sensitivity) on `data/connectomes/perbin25_mst_n753/
  weighted_perbin_retain25_mst.npy`: each infant's own top 25% of edges in
  each distance bin plus their own maximum spanning tree, weighted (the
  stack of runs v1 and d18). Same cohort as w25 (twins kept together; files
  copied from `results/w25/cohort/`), the D20 seven excluded.
- **Positive control:** GA at birth in step 4 (axes and lobes, as bin10
  and w25). Reported first. If o25 also misses GA at birth, its null
  results on polygenic scores and behaviour are not taken as evidence of
  no effect.
- **PLS 1 polygenic block: the 10 D22 scores** (the step 5 primary family,
  chosen before step 5; the first 10 rows of figure b11). The 12-score
  block of D24 becomes a sensitivity analysis. `run_pls.py --prs-primary d22`.
- **The same 10-score PLS on w25** (`results/w25/pls_w25_d22/`, figure
  `b13b_pls_d22`), labelled exploratory, so the effect of the smaller block
  can be seen on the same lobe values.
- Step 2 sweeps q = 0–7 from the start (w25 needed q = 7 added later).
- The selected o25 model is not scored on the validation infants (they
  were already used for v1, d18, bin10 and w25); that needs a separate
  decision.

**Addendum, 2026-12-04 (Natalia; after step 2, before steps 3–6 were seen).**
Step 2 selected K = 2, q = 7 (K = 1, q = 7 is 224 log units worse, SE 40).
The small group (91 of 561 training infants, 16%) is younger at scan (median
35.7 vs 40.7 weeks), born earlier (GA 33.3 vs 39.6 weeks) and moves more
(1.86 vs 1.50): the preterm, high-motion end of a continuum, as in w25 and
bin10, not a subtype. Step 3b models a spread that grows at young ages
within one population. **Steps 3–6 use the one-group model K = 1, q = 7**
(`summarise_bin10_step3.py --q`). The K = 2 selection is reported.

---

## D26. Can the genetic data detect anything? And total connection weight as one measure

*2026-12-09. Natalia, after the o25 PLS null (both LV1 p ≥ 0.50) and before
o25 steps 4–6 were seen. Defined after nulls; reported as follow-ups.
Committed before it was run. `scripts/run_global_weight.py`, run o25.*

**Why.** The polygenic scores for adult brain structure (volume, ICVF, FA)
did not relate to the bin10 lobe values (S39). If the genetic data cannot
detect even a brain-size score acting on brain size, the psychiatric nulls
say little. Separately, the largest difference between infants in the
weighted networks is their overall connection weight (d18 axis 1: r = 0.89
with log total weight, 0.35 with head circumference; S33). Strength-
normalised communicability ignores it by design, so it has never been
tested against polygenic scores or behaviour.

**Measure.** Total connection weight = log of the sum of all edge weights
of the infant's own o25 network (`perbin25_mst`, FBC units;
`results/o25/network_totals.csv`). Age is handled in each regression by the
PMA spline. Infants: the o25 primary infants without the D20 seven.

**Part 1, genetic check.**
- Primary (one test, α = 0.05): `volume` score → head circumference at
  scan. Covariates as step 5: PC1–10, sex, GA at birth, PMA spline; SEs
  clustered by family.
- Secondary: `volume`, `ICVF`, `FA` → total connection weight (BH over 3).
- Exploratory: all 15 brain-structure scores → head circumference and →
  total connection weight.

**Part 2, total connection weight.**
- Checks first (descriptive, as step 4): GA at birth, birth weight z, head
  circumference, sex → total connection weight.
- **Primary family, 20 tests, BH FDR:** the 10 D22 scores → total
  connection weight (step 5 covariates), and total connection weight → the
  10 behaviour scales (step 6 covariates: sex, GA at birth, PMA, age at
  assessment).
- Sensitivity: + log motion; + edge count; total weight of the
  unthresholded network instead; partial Spearman for behaviour (floor).

**Addendum (post hoc, after the results were seen).** Two checks added to
`run_global_weight.py`: the 10 D22 scores → total weight with head
circumference, or birth weight z, as an extra covariate; and each effect in
SDs of age-adjusted total weight (β divided by the SD left after the
covariates, 0.36 of the raw SD). Labelled post hoc wherever reported.

**Not done (option 3).** Bayley-III and Q-CHAT are not in
`/imaging/projects/external/dHCP_2026/data` (the 18-month folder holds only
CBCL and ECBQ). Open: ask ab15 whether they can be requested.

---

## D27. Total connection weight: replication, where it is, and the step 3b fit

*2026-12-09. Natalia, after D26. Committed before it was run.
`scripts/run_weight_followup.py`, run o25. Behaviour (Bayley-III,
Q-CHAT) is parked until Anchal has the data from the dHCP team.*

**1. Replication within dHCP.** The D26 result used all 411 infants. Fit
the same model (step 5 covariates) for the ADHD and schizophrenia scores
→ total weight separately in the training infants (n ≈ 351) and the
validation infants (n ≈ 60). The validation infants were part of the D26
sample, so this is a consistency check, not an independent replication.
Pass: β negative with one-sided p < 0.05 in the validation infants. Power
there is low (about 35% for the D26 effect size), so a miss is weak
evidence against. An external sample is still needed.

**2. Where is the lower weight? (lobe strength)** Regional strength = sum
of a region's edge weights in the o25 network; lobe strength = mean over
the lobe's regions, logged (12 lobes × hemisphere).
- Primary: ADHD and schizophrenia scores → each lobe's strength
  (24 tests, BH FDR).
- Relative: the same with log lobe strength − log total weight (24 tests,
  BH): does any lobe differ beyond the global effect?
- Exploratory: all 10 D22 scores × 12 lobes (absolute), as a map.
- Narrative: global → regional. If every lobe is lower by a similar
  amount, the effect is global; if some lobes carry it, it is regional.

**3. Step 3b final fit.** It did not meet the convergence rule at 2,000
iterations (S44). Refit with up to 20,000 iterations
(`summarise_scale.py --n-iter`), then rerun the scale bootstrap, the report
and steps 4–6. The earlier outputs are kept as `*_iter2000` copies.

---

## D28. Main analysis: networkx communicability (Anchal's measure) and Anchal's covariates

*2026-12-09. Natalia, after reading Anchal's methods. Replaces the
strength-normalised communicability of D24/D25 as the main brain measure.
Committed before it was run. Run `nx25`.*

**What Anchal does** (read from her scripts in `/imaging/astle/ab15/Project 1/
scripts/`, read only; no data taken from there):
- Nodal measure: `nx.subgraph_centrality(G)` (networkx 3.4.2), the
  diagonal of `nx.communicability(G)`: each region's communicability with
  itself, on the **binary** graph (networkx sets every edge to 1) with no
  normalisation.
- PLS: edges with zero weight in every infant are dropped. Covariates
  are regressed out of both blocks: polygenic scores × brain = sex, scan
  age, GA at birth, PC1–10; brain × behaviour = questionnaire age, sex,
  scan age, GA at birth.

**Decision (Natalia).**
- **Network:** each infant's own 25% network (`perbin25_mst`, as o25).
  Edges that are zero in every primary infant are removed (1,260 of 4,005;
  for a nodal measure this changes nothing, since such an edge is already 0).
- **Measure:** networkx communicability per region = `nx.subgraph_centrality`
  (checked against the diagonal of `nx.communicability` on 5 sessions),
  log-transformed (the values span several orders of magnitude), averaged
  into the 12 lobes, age-adjusted as in D24 (age model chosen on held-out
  folds).
- **PLS covariates:**
  - polygenic scores (and the lobe block in that PLS): sex, PMA at scan
    (spline), ancestry PC1–10, GA at birth (as Anchal);
  - behaviour (and the lobe block in that PLS): sex, **questionnaire age**
    (age at CBCL, age at ECBQ), GA at birth (as Anchal). PMA at scan is no
    longer a behaviour covariate (Natalia); the lobe values are already
    age-adjusted.
- **Behaviour:** the 7 CBCL syndrome t-scores and the 3 ECBQ broad scales
  (surgency, negative affect, effortful control); no item-level data
  (checked: the data files hold only these scores).
- **Polygenic scores:** the 10 D22 scores (D25); 12, 27 and 48 as
  sensitivity. Rest as D24 (10,000 permutations and bootstraps, family
  blocks, BH over the two LV1 p-values, total-weight sensitivity).
- Not changed: Anchal's PLS uses ~2,600 single edges as the brain block;
  we keep the 12 lobes (Duncan, D24). Edge-level PLS would need a separate
  decision.


---

## D29. networkx communicability is primary for the whole pipeline (steps 2–6 on nx25)

*2026-12-29. Natalia, after reading a draft methods section in which the
networkx measure was "secondary". Committed before any nx25 step 2–6 result
was seen.*

**Decision.** networkx communicability (`nx.subgraph_centrality`, D28) is
the primary brain measure for every step, as in the lab's other papers.
Run `nx25` gets the full pipeline that o25 had:
- **Step 2:** K = 1, 2 × q = 0–7, as o25 (cross-validation, one-SE rule).
  ~~Steps 3–6 use the one-group model K = 1 at the selected q, whatever K
  is selected.~~ **Revised the same day (Natalia, before step 2 was seen):
  steps 3–6 use the model that step 2 selects (K and q, held-out fit and
  the one-SE rule).** The project is exploratory; when the selection
  prefers a different model, we follow it and adapt steps 3–6. Applies from
  nx25 on; the earlier runs keep their recorded choices. Outcome: nx25
  step 2 selected K = 1, q = 7 (q = 7 is the largest identifiable q for 12
  features), so steps 3–6 run as planned.
- **Step 3:** 1,000 permutations, 1,000 bootstraps, 10 split-halves.
- **Step 3b:** the 39 spread specifications; the final fit uses 20,000
  iterations from the start (D27: 2,000 did not converge on o25).
- **Steps 4, 5, 5b, 6:** the same pre-specified tests and covariates as o25
  (D19–D23), on the nx25 positions. Only the brain measure changes.
- Validation infants are not scored (as o25).
- The strength-normalised o25 results become the secondary analysis.
  Total connection weight (D26, D27) does not depend on the nodal measure
  and is unchanged.


---

## D30. One set of behaviour covariates for every step; PIPELINE.md

*2026-12-29. Natalia, after a consistency audit. Before any nx25 step 6
result.*

- **Behaviour side, everywhere:** sex, GA at birth, questionnaire age (as
  the behaviour PLS, D28). Step 6 drops PMA at scan, because the positions
  are already age-adjusted (`run_bin10_step6.py`; `--with-scan-age`
  reproduces bin10, w25 and o25).
- **Brain side, everywhere:** adjusted for PMA at scan. Total connection
  weight is not age-adjusted, so its behaviour tests (D26) keep PMA
  (`run_global_weight.py` sets it explicitly; results unchanged).
- **PIPELINE.md:** one table of the current choices per step, with the
  decision and the code behind each. Every run is checked against it; a
  method change is applied to every row that shares the element.


---

## D31. Fixed-count per-bin networks: 25% main, 20% check, two longest bins merged

*2026-12-30. Natalia, after the threshold diagnostics
(`scripts/check_fixed_count_threshold.py`; `results/threshold_check/`).
Chosen on network properties only, before any result on the new networks.
Resolves D4 / PIPELINE.md open point 1; not yet confirmed with Anchal (asked
2026-12-29).*

**Problem.** `perbin25_mst` keeps 25% of each infant's *own* nonzero edges per
distance bin (Anchal's code: `& (w > 0)` in the bin count), so edge count is
711–1,007 and falls with PMA (r = −0.67). With a binary measure, nx25 axis 1
was density (r = 0.90, S47).

**Decision.**
- **Fixed count:** in each distance bin, every infant keeps their strongest
  nonzero edges up to round(p × all possible edges in the bin), plus their own
  maximum-weight spanning tree; µ weights kept. Same bins as Anchal (10
  equal-width bins of the neonatal AAL90 centroid distances).
- **The two longest bins (> 79 mm) are merged** (9 bins). The longest bin had
  37 possible edges, mostly diagonal interhemispheric frontal–occipital pairs;
  at 25% its quota could not be filled in 179 of 753 sessions.
- **Main: p = 25%** (`data/connectomes/perbin25fix_mst_n753_nbins9/`): the
  only change from `perbin25_mst` is the fixed count (+ merged bins), so
  results stay comparable with o25, nx25 and Anchal's work. Diagnostics:
  1,004–1,026 edges; 40 sessions short of the long-range quota (≤ 17 edges).
- **Check: p = 20%** (`perbin20fix_mst_n753_nbins9/`): 812–831 edges; 4
  sessions short (≤ 6 edges); fewer weak edges.
- Built by `scripts/build_fixed_count_stack.py`; the same code without the two
  changes reproduces Anchal's stack exactly (753 / 753).
- Known remainder: at every threshold older infants keep relatively more of
  their weak edges (r ≈ 0.75 with PMA), because they have fewer nonzero edges.
- Which runs move to the new networks is a separate step (PIPELINE.md).


---

## D32. The measure is nx.communicability; run fx25 on the fixed-count networks

*2026-12-30. Natalia, after talking to Anchal in person: Anchal's dHCP work
now uses the networkx communicability function, and this line of research
uses it. Committed before the run. Resolves PIPELINE.md open point 9.
Supersedes the D28 measure (subgraph centrality, the diagonal).*

- **Measure:** `nx.communicability(G)` on each infant's network (networkx
  3.4.2; binary: it sets every nonzero weight to 1; = expm(A), checked on 5
  sessions). One value per region = its **mean communicability with the
  other 89 regions** (the off-diagonal row mean; the diagonal would be
  subgraph centrality again). Logged (values span orders of magnitude), then
  averaged within the 12 lobes. `build_dense_lobes.py --measure nx_comm`.
- **Networks:** the fixed-count stacks of D31: `fx25` on
  `perbin25fix_mst_n753_nbins9` (main), `fx20` on `perbin20fix_mst_n753_nbins9`
  (check). Cohort, exclusions and covariates as nx25 (D29, D30).
- **fx25:** the whole pipeline (features, PLS, steps 2–6). Step 2 with 5,000
  sweeps per fit (`NH_CV_NITER`); the selection is used only if every fit in
  the K × q grid converged; steps 3–6 follow the selected model (D29). Step 3b
  final fit 20,000 iterations.
- **fx20:** ~~features, PLS, steps 2–3 only~~ **the whole pipeline, as fx25
  (Natalia, 2026-12-30, before any result)**: features, PLS, steps 2–6 and
  the total-weight analyses (D26, D27), so both thresholds are complete.
- **Reported first:** axis 1 vs edge count and pre-threshold density; the GA
  positive control; convergence.
- nx25 (S47) stays as recorded.

---

## D33. Both PLS analyses take their brain block from the mixture model

*2026-12-30. Natalia, before any fx25/fx20 result from step 3b on. Changes
the D24 addendum ("direct lobe z-scores, not the factor model's"): a PLS
that does not use the model "stands on its own and is kind of weird".*

**The study has three strands, all from one model:**
1. The model: in which ways do infants differ (steps 2, 3, 3b, 4)?
2. Do the lobe differences, as the model describes them, go with genes and
   behaviour? (lobe PLS; steps 5, 5b, 6 on lobes)
3. Do the model's axes of variation go with genes and behaviour? (axes PLS;
   steps 5, 5b, 6 on axes 1–3)

**Decision.**
- **Lobe PLS (strand 2):** the 12 lobe z-scores of `positions_scaled.csv`,
  i.e. age-adjusted by the step 3b mixture model (mean trajectory and
  age-dependent spread), as in bin10 (D21). `run_pls.py --brain lobes` →
  `results/<run>/pls/`, figure `b16_pls_lobes`.
- **Axes PLS (strand 3, new):** each infant's positions on **all** the axes
  of the step 3b model (`axis1` … `axisQ` of `positions_scaled.csv`).
  `run_pls.py --brain axes` → `results/<run>/pls_axes/`, figure
  `b17_pls_axes`.
- Everything else as the D24/D25/D28 PLS: the 10 D22 scores; the 10
  behaviour scales; genetic-side and behaviour-side covariates (D30)
  residualised from both blocks; 10,000 family-block permutations and
  bootstraps; train → validation replication; the same sensitivity analyses.
- The PLS on directly age-adjusted lobes (`pls_<run>/`, `b13_pls`) is kept
  as a check of the age adjustment (PIPELINE open point 3), not reported as
  a main result.
- The axes are those of the model whose positions steps 4–6 use (step 3b).
  If step 3b selects a q different from step 2's, the step 3b q is used
  (D29: follow the selection) and the difference is reported.
- **Correction: one family per strand (Natalia, 2026-12-30, before any
  result).** The D24 addendum 2 rule is applied within each strand: BH over
  the two LV1 p-values (genes, behaviour) of the lobe PLS, and separately of
  the axes PLS; LV2 onwards by gatekeeping within an analysis whose LV1
  passes. Why: the strands use the same data but ask different questions
  (lobe differences vs axes of variation). Each `run_pls.py` call is one
  strand, so its `primary` block in `pls_summary.json` is the family.

Run on fx25 and fx20 (jobs after the step 3b report).

---

## Open — needs a decision or an answer
- **How to handle the per-infant global weight scale** (S29, S32). Axis 2
  ≈ total edge weight (r = 0.89). Max normalisation of clustering creates
  axis 1; no normalisation lets clustering join the global-scale axis.
  Options:
  - (a) keep raw weights and report the global-scale axis as such;
  - (b) normalise each infant's weights by a robust scale (total or mean
    weight) before computing every measure, report that scale as a separate
    infant-level variable (with its own trajectory and correlates), and
    re-run the main pipeline on the scale-free features. The validation set
    has been used once already, so any re-scoring must be reported as a
    second look.

  **Decided 2026-11-04: option (a), with one clustering normaliser (D18).**

  2026-11-03: ab15 confirmed the weights are cross-subject FBC with
  `mtnormalise` and µ, no further scaling (D7). The user wants global
  connectivity kept as a possible finding, not normalised away. Still to
  decide: the clustering normaliser, and whether topology is also reported
  separately from the global scale (density-matched binary, as in the lab's
  dHCP precedent, or total-weight normalised).
- **Audit of 2026-10-24** (`AUDIT.md`): axis 1 partly tracks each infant's
  maximum edge weight through the Onnela normalisation (r = −0.62 after age);
  test with a cohort-wide normaliser before axis 1 is interpreted. AUDIT.md
  lists the full prioritised task list.
- ~~**Eigenvector centrality and the group question** (S27).~~ *(b) answered
  in S28: the groups are a left/right hemispheric localisation of eigenvector
  centrality, unrelated to age, prematurity, sex or density. Eigenvector
  centrality is not adopted. (a) answered in S28: one group wins at
  q = 35, 50, 70 (z = 5.8, 13.1, 19.7). Resolved: no measure set supports
  subtypes.*
  Original note: With eigenvector
  centrality in place of communicability, K = 2 beats K = 1 at q = 15
  (z = −4.0) and the two tie at q = 25. To tell "needs more axes" from
  "eigenvector hub-switching creates group-like values":
  - (a) extend K = 1 vs K = 2 for this set to q = 35, 50, 70 (~150 core-hours);
  - (b) fit K = 2 at q = 15 and inspect what separates the two groups, and
    whether group membership tracks the bimodal regions (~5 core-hours).

  Communicability itself is not needed for any conclusion: dropping it changes
  nothing (S27).
- **How far to take q** (D14). Options: (a) report q = 70 as "at least 70
  dimensions improve prediction" and stop; (b) extend to q = 100/150 to
  bracket the optimum, at roughly 400+ core-hours plus refits; or
  (c) pre-register a practical-significance rule (e.g. stop when a step adds
  < 1 log unit per infant). The leading axes do not depend on this choice.
- **BCa intervals for axis sizes** (S20): percentile intervals are biased
  upward for axes ≥ 5. Needed only if those sizes are reported.
- ~~**Orbitofrontal low-communicability infants**~~ — resolved 2026-11-13
  by D20: excluded; `bin10_no7` is primary. Earlier entry: 7 training infants
  with frontal residual z < −3. Keep them (consistent with D8) with a
  without-them check at each step, or exclude them by a stated rule?
  **Decided 2026-11-11: keep them; every step is repeated without them**
  (run `bin10_no7`, `results/bin10_no7/excluded_infants.csv`). If an axis is
  driven by them, it is reported as an orbitofrontal dropout artefact.
- ~~**Fixed-density rebuild** (D4) — asked, awaiting ab15.~~ Superseded by D19:
  fixed-density networks built here from the unthresholded stack.
- **Sign-off on D10** (log on clustering rather than communicability).
- ~~**Knot span**~~ — resolved: 26.5–45.5 (SUPPLEMENT S8, `model/splines.py`).
- ~~**Basis size M**~~ — resolved: M = 20 (SUPPLEMENT S8).
- **Reference age** for the both-clocks model (raised in review) — "centre at 40 wk
  PMA" is underdetermined; need a profile, e.g. PMA 40 / GA 40 / PNA 0.
- **Group ordering statistic** — ordering by mean-across-coordinates is
  scale-dominated. Use mixing proportion π instead.
- **Stability design** (raised in review) — ARI needs partitions of the same
  infants; parametric bootstrap generates new ones. Assign the original infants
  to each bootstrap-fitted model by responsibility instead.
