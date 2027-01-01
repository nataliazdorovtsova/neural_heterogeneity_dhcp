# Methodological supplement — empirical justification

Every methodological choice in this project that was settled by looking at the
data rather than by convention, with the numbers behind it. Written to be lifted
into a paper supplement.

`DECISIONS.md` records *what* we decided. This records *why*, with evidence.
Sections are appended as decisions are made; numbers are never edited in place —
if something is superseded, the old entry is marked and the new one appended.

Unless stated otherwise, statistics are computed on the **training set only**
(569 infants, earliest scan each) to avoid informing choices with held-out data.

**Contents**

| § | Topic | Settles |
|---|---|---|
| S1 | Sample structure: sessions vs infants | split grouping, cohort definition |
| S2 | Density is confounded with age and preterm status | thresholding, covariates |
| S3 | The matrix exponential needs degree normalisation | communicability definition |
| S4 | Measures differ in scale by five orders of magnitude | standardisation |
| S5 | Which measure needs the log transform | transforms |
| S6 | The three measures are not redundant | measure set |
| S7 | Residual motion is not a design confound | exclusions |
| S8 | Spline basis size M | M = 20 |
| S9 | Cohort and frozen splits | split validity |
| S10 | Genetic data coverage | extension sample |
| S11 | Model implementation is correct | validity of everything downstream |
| S12 | Figure palettes | colour choices are computed, not eyeballed |
| S13 | Scores as gain per infant over a null baseline | how model scores are reported |
| S14 | The within-population axes (K = 1, q = 15) | size, content, stability across q, correlates |
| S15 | K × q sweep, final (fold totals) | the grid, convergence reruns |
| S16 | Paired per-infant model comparison and selection | K = 1; q not bracketed (best tested q = 70) |
| S17 | Validation set, scored once | the selection generalises |
| S18 | Permutation null (parallel analysis) | every axis is bigger than noise |
| S19 | Split-half replication | which axes reproduce in independent infants |
| S20 | Parametric bootstrap of the selected model | loading and axis-size intervals |
| S21 | Brain surface renders | how the maps are drawn, atlas check |
| S22 | Compute ledger | core-hours for every run |
| S23 | What the axis tail encodes; split-half at q = 70 | why interpretation stops at three axes |
| S24 | Nodal measures: robustness, redundancy, shape | whether to keep communicability; clustering's fragility |
| S25 | Bootstrap and permutation null extended to 1,000 each | final intervals and p-values; supersedes the counts in S18 and S20 |
| S26 | Axes refitted on unthresholded networks | axes 1–3 are not a thresholding artefact |
| S27 | Measure sets: communicability dropped or replaced by eigenvector centrality | conclusions do not depend on communicability; eigenvector centrality changes the group question |
| S28 | What separates the eigenvector-set "groups" | a left/right localisation of eigenvector centrality, not infant subtypes |
| S29 | Axis 2 and the per-infant weight scale | axis 2 is the infant's total connection weight |
| S30 | Developmental trajectories (research question 2) | strength doubles 30→42 weeks; cortical vs subcortical divergence |
| S31 | Axes as eigenvectors of C; bootstrap principal angles | plan-compliant reporting; axes 1–3 stable within 12–21° |
| S32 | Clustering without per-infant max normalisation | **axis 1 was an artefact of Onnela's normalisation**; axes 2–3 and K = 1 stand |
| S33 | The D18 run: core pipeline with one clustering normaliser | K = 1, q = 70; axis 1 = global connectivity (r = 0.89 with total weight); clustering rises 1.47 SD from 30 to 42 weeks |
| S34 | Binarised networks (bin10): pilot of two measures; frontal low infants | communicability averaged over 8–12% (D19); 7 orbitofrontal-low infants kept, with a without-them check |
| S35 | Model selection on 12 lobe features | K = 1, q = 5 (q = 6 without the 7); the two-group winner's small group = poor-quality frontal networks |
| S36 | Trajectories and the spread around them (bin10_no7 primary, D20) | frontal L rises, temporal and parietal fall (relative to other lobes); age explains 1–16% per lobe; three axes above noise (frontal vs limbic, subcortical vs limbic L, parietal vs occipital/limbic), the same with or without the 7 |
| S37 | A spread that changes with age (D21) | one age scale for the whole spread: 1.5× wider at 30 weeks than at term (1.41–1.64); same axes; not motion; positions_scaled.csv for steps 4–6 |
| S38 | What goes with the position in the spread (covariates) | at the same PMA, infants born earlier sit lower on axis 2 (β = 0.15 per 4.2 weeks, Bonferroni p = 0.003; not motion); 10 lobe links pass FDR; no deprivation index in the release |
| S39 | Polygenic scores and the position in the spread | no association: none of the 10 pre-specified scores (D22), the positive controls or the 48 scores passes FDR; CIs exclude \|β\| > 0.24 |
| S40 | Five genetic factors and the position in the spread (D23) | no association: 0 of 15 factor × axis tests at p < 0.05; lobes at chance |
| S41 | Positions at birth and behaviour at 18 months | no association with CBCL or ECBQ (0 of 30 axis tests at p < 0.05; lobes at chance); CIs within ±0.17 |
| S42 | PLS code check on the binarised lobe values (D24) | method passes 5 simulation checks; on the bin10 features no LV is significant for polygenic scores or behaviour (smallest p = 0.17) |

**Tests at a glance** — every check run on the model and its outputs:

| test | question | result | § |
|---|---|---|---|
| Woodbury / determinant lemma vs dense algebra | is the likelihood computed correctly? | agree to 8 d.p. | S11 |
| ECM monotonicity | is the fitting algorithm correct? | no decrease in 120 sweeps | S11 |
| Parameter recovery on simulated data | can the model recover known structure? | ARI 1.000; centres within 5.1% | S11 |
| Selection recovers the generating K | is the selection criterion biased? | K = 2 recovered | S11 |
| Per-infant scores sum to the total | is the per-infant refactor correct? | exact (|Δ| < 10⁻⁶) | S11 |
| Convergence rerun, 250 → 1000 sweeps | were fold scores stable? | lpd changed −152 to +96; no ranking changed | S15 |
| Axis stability across q (5, 15, 25) | do the leading axes depend on q? | axes 1–3 identical (|cos| ≈ 1.00) | S14 |
| Covariate correlations (Bonferroni, 42 tests) | are axes technical or biological? | density, motion and age-since-birth links | S14 |
| Paired per-infant comparison (SE of difference) | which model predicts unseen infants best, beyond noise? | K = 1 at q ≥ 15 (z = 7.6–14.5); K = 2 at q ≤ 5 | S16 |
| One-standard-error rule | simplest adequate model? | K = 1, q = 70 (grid not bracketed) | S16 |
| Reserved validation set (scored once) | does the selection generalise? | gain 104.5 vs 106.1 in CV; beats K = 2 by z ≈ 8 | S17 |
| Permutation null, 100 shuffles | is each axis bigger than noise? | all 15 axes, smallest 0.94% vs null ≤ 0.78% | S18 |
| Split-half replication, 10 splits | do axes reproduce in independent infants? | axes 1–3 yes (0.91, 0.81, 0.74); 4–8 weakly | S19 |
| Parametric bootstrap, 200 replicates | how precise are loadings and axis sizes? | 64–78% of loadings exclude zero (axes 1–8) | S20 |
| Display vs connectome atlas centroids | are regions drawn in the right place? | r = 0.999 / 0.996 / 0.994 | S21 |
| Permutation null, 1,000 shuffles | corrected significance of each axis | all 15 axes p < 0.001, family-wise corrected | S25 |
| Parametric bootstrap, 1,000 replicates | final loading and axis-size intervals | stable vs 200; 0.7–4% of calls changed | S25 |
| Warm-start-only refits (gate) | can bootstrap refits drop the random starts? | no: loadings differ by up to 0.03; not used | S25 |
| Measure set: strength + clustering only | do conclusions need communicability? | no: same axes (0.99 / 0.99 / 0.94); K = 1 (z = 9.5, 18.5) | S27 |
| Measure set: eigenvector centrality instead of communicability | do conclusions survive a different third measure? | axes 1–3 present (0.94 / 0.98 / 0.83), but a new 18% eigenvector axis; K = 2 at q = 15 (z = −4.0), tie at q = 25 | S27 |
| Eigenvector set, K = 1 vs 2 at higher q | does one group win once there are enough axes? | yes: tie at q = 25, then K = 1 at q = 35 / 50 / 70 (z = 5.8 / 13.1 / 19.7) | S28 |
| Eigenvector-set K = 2 groups inspected | are the groups infant subtypes? | no: they split on which hemisphere holds the eigenvector centrality (r = 0.81; dominant hub V = 0.77); no age, prematurity, sex or density difference | S28 |
| Axes vs per-infant weight scale (age-adjusted) | is axis 2 a global scale? | yes: r = 0.89 with total edge weight; axis 1: r = −0.62 with max edge weight | S29 |
| Bootstrap principal angles | how stable are axis directions? | median 12° / 19° / 21° (axes 1–3); subspace 1–3 median 17° | S31 |
| Clustering without max-weight normalisation | is axis 1 real? | **no**: it vanishes (\|cos\| 0.09–0.11; share 6.8% → 0.7%; infant r = 0.06); axes 2–3 survive (0.81 / 0.84); K = 1 (z = 9.5, 15.5) | S32 |
| Refit on unthresholded networks | are axes 1–3 a thresholding artefact? | no: same axes (\|cos\| 0.89 / 0.91 / 0.71), same infants (r = 0.88 / 0.97 / 0.82) | S26 |
| Anatomy of the axis tail | what do axes beyond 3 encode? | increasingly local: within-region coupling 33× chance in axes 21–70 | S23 |
| Split-half replication at q = 70 | does the three-axis conclusion hold in the selected model? | axes 1–3: 0.91 / 0.80 / 0.73; tail replicates as blocks only | S23 |
| Measure robustness to thresholding | which measures depend on preprocessing? | clustering 0.22; communicability 0.84; strength 0.92 | S24 |
| Measure redundancy and communality | does communicability add information? | \|r\| = 0.77 with strength; 5% of its variance on axes 1–3 | S24 |
| D18 rerun: CV, selection, validation (second look), 1,000 permutations, 1,000 bootstrap, split-half | do the conclusions hold with one clustering normaliser? | yes: K = 1, q = 70 (K = 1 from q = 10, z up to 15.5); all 15 axes p_fwe < 0.001; axes 1–3 replicate (0.94 / 0.79 / 0.76) | S33 |
| bin10 step 3: 1,000 permutations, 1,000 bootstrap, 10 split-halves (both runs) | how many axes of the lobe spread are real? | three (p_fwe = 0.001 each); axes 4+ at chance (p_fwe ≥ 0.86) | S36 |
| bin10 vs bin10_no7 axes and trajectories | do the 7 orbitofrontal-low infants drive step 3? | no: axes 1–3 \|cos\| 0.99 / 1.00 / 0.98; 30→42 changes r = 0.997 | S36 |
| Spread vs PMA (Brown-Forsythe, 4 bins, Bonferroni) | is the spread constant with age, as the model assumes? | no for frontal L/R, limbic R and axis 1: SD 1.4–1.5× larger below 35 weeks; preterm = term at ≥ 38 weeks | S36 |
| bin10 step 3b: CV of 39 spread models (layers 0/1/2, hinged curve, motion), q = 0–7 | does the spread change with age, and how? | yes: one shared scale (layer 1, q = 6), +122 (SE 50) over constant spread; per-axis scales and a hinged curve predict worse | S37 |
| Scale calibration (40 simulations per truth) and 500-replicate bootstrap | is the fitted age scale real and unbiased? | null s(30) 0.89–1.07; known curve recovered (log bias ≤ 0.004); fitted s(30) = 1.52 (1.41–1.64) | S37 |
| Young (< 37 wk) vs older axes, 1,000 random splits; motion in the scale | is the young spread a different shape, or motion? | same shape (p = 0.10 / 0.16 / 0.34); motion moves s(30) 1.52 → 1.44 | S37 |
| bin10 step 4: 6 biological predictors × axes 1–3 (Bonferroni) and × 12 lobes (FDR), clustered SEs | which infant characteristics go with the position in the spread? | GA at birth → axis 2 (+0.15, p_bonf = 0.003); 10 of 72 lobe links | S38 |
| Step 4 sensitivity: + motion, training only, without < 32 weeks, constant-spread positions | do the step 4 links depend on motion, the split, the youngest infants or the age scale? | no: axis 2 – GA +0.13 to +0.15 in every set; all 10 lobe links keep sign and p < 0.05 | S38 |
| bin10 step 5: 10 pre-specified polygenic scores × axes 1–3 (BH), all 48 (BH), lobes, score × PMA, 3 sensitivity sets | do polygenic scores go with the position in the spread? | no: smallest q = 0.85 (primary), nominal hits at chance (8 of 144) | S39 |
| bin10 step 5b: 5 genetic factors (Grotzinger groups) × axes 1–3 (BH) and × lobes | does combining scores into factors reveal a signal? | no: smallest q = 0.70 (axes), 0.21 (lobes) | S40 |
| bin10 step 6: 10 outcomes (CBCL, ECBQ) × axes 1–3 (BH), lobes, partial Spearman, 2 sensitivity sets | do positions at birth go with behaviour at 18 months? | no: smallest q = 0.71; rank-based 1 of 30 at p < 0.05 | S41 |
| PLS simulation: planted LV, null calibration, LV2 after a real LV1 | does the PLS permutation test work? | planted LV found; false-positive rate 5.5% (LV1), 4.5% (LV2, deflated) | S42 |
| PLS bootstrap SE vs true sampling SD (3 alignments) | are bootstrap ratios calibrated? | sign matching 1.01–1.09; Procrustes 0.00–0.65 (rejected) | S42 |
| PLS code check, bin10 features (4 analyses, 10,000 permutations) | do lobe values covary with PRS or behaviour? | no LV significant (smallest p = 0.17); none replicates | S42 |

---

## S1 Sample structure: 753 sessions from 670 infants

*Produced by: `scripts/build_cohort.py`. Settles DECISIONS.md D3.*

The delivered stack contains **753 sessions from 670 unique infants — 83 repeat
scans**. The methods supplement's premise that "each of N infants contributes
one usable connectome" does not hold as delivered.

The repeats are not random: **82 of 83 repeat sessions (99%) are preterm
infants**, scanned once early and again near term-equivalent age (median gap
7.3 weeks, maximum 16.7). Within-infant dependence is therefore almost entirely
confined to the preterm group — the same contrast most likely to drive cluster
structure.

Deduplication also affects whether the two developmental clocks are separable:

| cohort | n | corr(PMA, PNA) |
|---|---|---|
| all sessions | 753 | +0.164 |
| **earliest scan per infant** | **670** | **+0.039** |
| latest scan per infant | 670 | +0.233 |

The earliest-scan cohort gives near-orthogonal clocks, so postmenstrual and
postnatal age contributions are separately identifiable. This is the primary
cohort; all 753 sessions are retained as a sensitivity analysis.

**Consequence for inference.** Cross-validation folds and the held-out
validation split are assigned at infant level on `dhcp_id`. Because held-out
predictive density is the sole criterion for selecting K, q, covariance sharing,
trajectory shape and developmental clock, session-level splitting would place
repeat scans of one infant in both training and test, inflating the score and
biasing selection toward more complex models.

---

## S2 Density is confounded with age and preterm status

*Produced by ad-hoc analysis, 2026-10-08. Settles DECISIONS.md D4. **Open: a
fixed-density rebuild has been requested.***

The thresholding rule (per-bin top 25% + MST, Betzel distance bins) retains the
top 25% of each subject's **observed** edges. Pre-threshold density declines
steeply with age, and that confound passes through almost unchanged:

- `corr(retained edges, pre-threshold edges) = +0.999`
- post-threshold density: mean 0.218, SD 0.013, **range 0.178–0.251**
- `corr(density, PMA) = −0.669` (pre-threshold: −0.688)
- preterm 0.2249 vs term 0.2144, t = 11.57, p = 1.3 × 10⁻²⁸

Taking 25% of *possible* rather than observed connections within each bin would
retain 1001 edges for every subject, fixing density by construction.

Effect on the three regional measures (150 sessions):

| measure | r(age) | r(density) | r(age \| density) |
|---|---|---|---|
| strength | +0.891 | −0.734 | +0.770 |
| **clustering** | **+0.133** | −0.418 | **−0.264** |
| log-communicability | +0.067 | −0.036 | +0.059 |

**The age trend in clustering reverses sign once density is controlled.**
Uncorrected, segregation appears to increase mildly across the perinatal period;
net of density it decreases. Any developmental claim about clustering is unsafe
until density is fixed or adjusted.

Note: the `density` column distributed with the participants file is the
*pre*-threshold figure (mean 0.854). Post-threshold density must be computed
from the stack.

---

## S3 The matrix exponential requires degree normalisation

*Settles DECISIONS.md D5.*

The methods supplement defines pairwise communicability as an entry of the
matrix exponential of the adjacency matrix, without normalisation. Applied to
µ-weighted matrices the result is dominated by exp(λ_max):

| | max value |
|---|---|
| `expm(W)`, thresholded stack | 4.95 × 10⁷ |
| `expm(W)`, unthresholded stack | 3.56 × 10⁸ |
| `expm(D^−1/2 W D^−1/2)` | **1.24** |

Independent confirmation comes from ab15's own earlier topology run, which
computed subgraph centrality — the diagonal of `expm(A)` — on raw weights:
mean 1.15 × 10⁹, SD 4.14 × 10⁹, maximum 6.32 × 10¹⁰. A standard deviation 3.6
times the mean, spanning four orders of magnitude, is not a usable per-subject
feature.

We therefore use the degree-normalised form (Crofts & Higham, 2009), taking the
regional mean over off-diagonal entries only, since self-communicability
dominates the row mean. **Crofts & Higham should be added to the reference
list.**

---

## S4 The measures differ in scale by five orders of magnitude

*Settles DECISIONS.md D6, overriding the methods supplement.*

Measured on 100 infants, before any transform:

| measure | mean | SD |
|---|---|---|
| strength | 17.49 | 10.61 |
| clustering | 0.0189 | 0.0124 |
| log-communicability | −4.16 | 0.359 |

**Variance ratio, strength to clustering: 733,000 : 1.**

The supplement declines to standardise on the grounds that factor analysis
estimates a separate residual variance per coordinate. That argument holds for
the *likelihood* but not for the reported quantities:

- "each measure averaged across regions", and the group-ordering rule at 40
  weeks, are numerically dominated by strength alone;
- eigenvectors of Cₖ are not scale-invariant, so the leading axis of within-group
  variation would be essentially the strength block — the segregation/integration
  contrast the study sets out to find could not emerge;
- the shared-precision smoothness variant is not scale-invariant;
- initialising loadings from principal components of unstandardised residuals
  makes the initialisation a strength detector.

Each of the 270 coordinates is therefore z-scored using **training-fold moments
only**. This also reduces the consequences of misplacing the ψ factor in the
penalised spline solve (raised in review), since residual variances become
comparable across coordinates.

---

## S5 The log belongs on clustering, not communicability

*Produced by: `scripts/extract_features.py`. Settles DECISIONS.md D10,
overriding the methods supplement.*

The supplement log-transforms communicability "because its raw distribution is
strongly right-skewed", and leaves clustering untransformed. After adopting
degree normalisation (S3) this is the wrong way round. Median |skew| across the
90 regions, 569 training infants:

| coordinate | median \|skew\| |
|---|---|
| communicability, raw | **0.41** |
| communicability, log-transformed | 0.67 *(the transform makes it worse)* |
| strength, raw | 0.26 |
| **clustering, raw** | **1.51** — 33 of 90 regions exceed \|skew\| 2 |
| clustering, log-transformed | **0.24** |

The supplement's reasoning was sound for *unnormalised* communicability (S3).
Normalisation bounds the measure and removes the skew, eliminating the premise.

**Adopted:** communicability enters untransformed; clustering enters as
log(c + 10⁻⁴). The offset lies below the smallest observed non-zero value
(4.6 × 10⁻⁴), leaving real values undistorted while keeping the 62 exact zeros
(0.12% of values) finite. The offset was chosen from a sweep over 10⁻⁶ to 10⁻³,
across which skew varied only between 0.26 and 0.28.

Resulting median |skew| on the training set:

| | strength | clustering | communicability |
|---|---|---|---|
| as specified in the supplement | 0.26 | 1.51 | 0.67 |
| **as adopted** | **0.26** | **0.28** | **0.41** |

Both transforms remain switchable in `features.regional_features()`.

---

## S6 The three measures are not redundant

*Settles DECISIONS.md D11.*

Degree-normalising communicability (S3) incorporates strength into it, raising
the possibility that two of the three measures carry the same information.
Across-infant correlation computed separately within each of the 90 regions,
training set:

| pair | median r | IQR |
|---|---|---|
| strength vs communicability | +0.595 | [+0.39, +0.74] |
| strength vs clustering | +0.066 | [−0.04, +0.18] |
| clustering vs communicability | −0.029 | [−0.19, +0.15] |

At the level of region-averaged means, r(strength, communicability) = +0.29.
Strength and communicability share moderate variance without approaching
collinearity; clustering is close to orthogonal to both. The three-measure
specification is retained.

---

## S7 Residual motion is not a design confound

*Settles DECISIONS.md D8.*

Motion was corrected at acquisition and reconstruction (SHARD; Christiaens et
al., 2021) and the dHCP quality gate removed 129 of 887 sessions on diffusion
quality. No further exclusions are applied. Residual
`qc_dmri_eddy_rel_motion` on retained sessions (745 of 753 have a QC record):
median 1.56, 95th percentile 3.94, maximum 16.3.

| | r |
|---|---|
| motion vs PMA | −0.141 |
| motion vs GA at birth | −0.173 |
| preterm vs term (median) | 1.61 vs 1.52 |

Motion is **not** meaningfully associated with age or preterm status, so unlike
density (S2) it cannot imitate a developmental trajectory or group structure.
This is what makes the absence of a motion exclusion defensible.

It is not inert, however:

| measure | r(motion) | r(motion \| age) |
|---|---|---|
| strength | −0.143 | +0.046 |
| clustering | +0.099 | +0.121 |
| **communicability** | **−0.266** | **−0.242** |

An association of approximately −0.24 with communicability survives age
adjustment. Because the second research question *is* the characterisation of
between-infant variation, an axis driven by scan quality could be recovered and
misread as biological. Motion is therefore retained as a post-hoc diagnostic:
each infant's position along each axis of Cₖ is correlated with residual motion,
and an axis tracking motion is reported as artefactual.

---

## S8 Spline basis size

*Settles the choice M = 20. A review comment asked whether M is fixed or
selected; it is fixed, on the evidence below.*

The developmental trajectories use cubic B-splines with a second-order
random-walk (P-spline) prior. M is the number of basis functions. Under the
P-spline construction of Eilers & Marx (1996), which the supplement cites, M is
set generously and the penalty controls smoothness; M = 8 as originally proposed
is small enough that the basis itself does the smoothing, making it a regression
spline with mild shrinkage.

Demonstration on region-averaged strength against postmenstrual age, fitted on
569 training infants and scored on the 101 held-out infants:

| setting | effective df | train RMSE | **validation RMSE** | wiggliness |
|---|---|---|---|---|
| M = 8, no penalty *(as proposed)* | 8.0 | 1.4026 | 1.6132 | 0.005 |
| M = 15, no penalty | 15.0 | 1.3982 | 1.6125 | 0.005 |
| M = 30, no penalty | 29.0 | 1.3712 | 1.6229 | **8.55** |
| M = 15, penalty λ = 1 | 9.0 | 1.4012 | 1.6103 | 0.004 |
| M = 15, penalty λ = 100 | 4.0 | 1.4282 | 1.6082 | 0.002 |
| **M = 30, penalty λ = 100** | **6.5** | 1.4083 | **1.6047** | 0.002 |
| M = 30, penalty λ = 10⁴ | 2.7 | 1.4470 | 1.6213 | 0.005 |

Without a penalty, increasing M improves training error, worsens validation
error, and inflates wiggliness by three orders of magnitude. With a penalty, a
30-function basis uses only 6.5 effective degrees of freedom and achieves the
best held-out score.

With the penalty active, predictive performance is insensitive to M:

| M | 10 | 15 | 20 | 30 | 40 |
|---|---|---|---|---|---|
| validation RMSE | 1.627 | 1.608 | 1.604 | 1.605 | 1.607 |

a spread of 1.4%, against an effective degrees of freedom ranging from 3.0 to
8.0. The penalty, not M, is doing the work.

**Two features of this cohort reinforce the choice.** The age distribution is
markedly uneven — 74% of infants are 38 weeks or older and only 59 (8.8%) fall
below 34 weeks — so a single fixed stiffness must compromise between
data-dense and data-sparse regions, whereas a penalty shrinks toward linearity
where support is thin. And the model fits 270 such curves per group, each with
its own smoothness precision λₖd; a small basis leaves that per-coordinate
adaptation little room to act.

**Adopted: M = 20**, knots equally spaced over 26.5–45.5 weeks (the observed
range is 26.71–45.14; the originally proposed 26–45 span extrapolates for two
infants), with λ estimated per coordinate as specified.

For transparency: on the single coordinate tested, M = 8 unpenalised scored
1.6132 against 1.6047 for the best penalised fit — a difference of 0.5%. The
case for M = 20 rests on matching the cited method, on per-coordinate
adaptivity, and on behaviour where data is sparse, not on a large gain in this
one comparison.

---

## S9 Cohort and frozen splits

*Produced by: `scripts/build_cohort.py`; outputs in `results/cohort/`.*

| stage | n |
|---|---|
| imaging sessions released | 887 |
| T2w passing QC | 886 |
| dMRI passing QC | 758 |
| infants with both required modalities | 673 |
| connectome matrices constructed | 756 |
| excluded — isolated nodes surviving mask dilation | 3 |
| **connectomes delivered** | **753** |
| unique infants | 670 |
| **primary cohort (earliest scan per infant)** | **670** |

The cascade above the final two rows is ab15's pipeline, not ours; we apply no
further exclusions (S7).

Primary cohort: 194 preterm, 476 term; PMA 26.71–45.14 weeks; PNA 0–19.43 weeks.

**Splits**, assigned at infant level and frozen (seed 20261008): 101 infants
held out for final validation, 569 allocated to 5 cross-validation folds,
stratified by PMA quartile crossed with preterm status. No `dhcp_id` appears in
more than one fold or spans both splits. Validation and training PMA
distributions do not differ (Kolmogorov–Smirnov p = 0.98), so the hold-out is
not age-biased.

Age distribution of the primary cohort (2-week bands): 2, 7, 17, 33, 66, 50,
114, 201, 150, 30 from 26–28 through 44–46 weeks. Median 40.6.

---

## S10 Genetic data coverage

*Settles DECISIONS.md D9.*

Polygenic scores: 569 infants × 48 scores, no missing values, covering
psychiatric, neurological and imaging-derived phenotypes. Ancestry principal
components are supplied in two sets:

| file | n |
|---|---|
| all genotyped individuals | 766 |
| European-ancestry subset | **569** |
| polygenic score file | **569** |

The exact correspondence indicates the scores were computed for the
European-ancestry subset only; the EUR components are therefore the matching
covariate set. The first five components account for 21.9% of genotypic
variance and the first ten for 31.7%.

Coverage within the primary cohort of 670 infants:

| | n |
|---|---|
| polygenic scores | 415 |
| polygenic scores + ancestry components | 415 |
| 18-month CBCL | 522 |
| ECBQ | 520 |
| **polygenic scores + components + CBCL** | **341** |

Coverage is balanced across preterm status (63% vs 61%). **The genetic arm
covers 62% of the cohort and is restricted by ancestry; findings from it do not
automatically generalise to the full sample, and this should be stated
explicitly.**

---

## S11 Model implementation validated before use

*Produced by: `scripts/validate_model.py`. Gate for Stage 4.*

The mixture of factor analysers with P-spline centres is fitted by ECM, using
the Woodbury identity and matrix determinant lemma so that every covariance
operation stays at q × q. Three checks were run before the model was applied to
real data.

**Woodbury identities.** Log-determinant and quadratic form computed through the
low-rank decomposition agree with direct computation on the dense D × D
covariance to eight decimal places. The q = 0 case reduces correctly to a
diagonal covariance.

**ECM monotonicity.** On data simulated at K = 2, q = 3, the penalised log
likelihood rose from −25,367.6 to −15,353.5 over 120 sweeps, with a largest
single-step change of **+9.7 × 10⁻⁶** — no decrease at any iteration, against a
tolerance of 1.5 × 10⁻². A decrease would indicate an error in the M-step,
most plausibly in the ψ scaling of the spline penalty (raised in review).

**Parameter recovery.** Simulating at K = 3, q = 3 and refitting from eight
random initialisations:

| quantity | recovery |
|---|---|
| partition (adjusted Rand index vs true labels) | **1.000** |
| group centres, mean absolute error | 0.088 — **5.1%** of signal scale |
| within-group covariance C = WW′ + Ψ | 0.067 — 13.6% of scale |

Covariance is compared through C rather than W, because the likelihood
identifies W only up to rotation.

**Model selection recovers the generating K.** Data simulated at K = 2, fitted
at K = 1, 2, 3 and scored by held-out log predictive density on a 20% hold-out:

| K | held-out log predictive density |
|---|---|
| 1 | −5,908.9 |
| **2** | **−3,401.5** |
| 3 | −3,495.3 |

The procedure selects K = 2, penalising both the under- and over-specified
alternatives.

**Per-infant scores** (added 2026-10-16). Model comparison now uses each
infant's held-out log density (`mfa.pointwise_log_density`), not only fold
totals. The E-step was refactored to expose these, and the gate was rerun
before any new fits (job 4199427): all checks above still pass, and the
per-infant scores sum to the total held-out density to within 10⁻⁶.

### Run provenance

Every fit writes a JSON record (`results/provenance/`) holding the
configuration, a SHA-256 digest of it, SHA-256 digests of the input feature and
cohort files, the git commit, library versions, and whether float64 was active.
Thresholds are recorded as value-plus-method pairs rather than bare numbers —
`{"value": 1e-4, "method": "below smallest observed nonzero",
"smallest_nonzero": 4.59e-4}` — so the rule behind each constant remains
recoverable at write-up. This addresses a review comment, which asks for
rules rather than values. The pattern follows mr09's study-provenance records.

---

## S12 Figure palettes were validated, not chosen by eye

*Produced by: `figstyle.py`, checked with the data-viz palette validator.*

Figures follow the style of the proposal figure: warm sequential ramp for
postmenstrual age, light panels, bold panel letters, horizontal colourbar
beneath. Every palette was checked numerically rather than selected by eye.

**Age ramp.** The proposal's own yellow-to-red ramp fails two computable checks
against a near-white surface: its lightest step reaches only 1.26:1 contrast
(2:1 floor) and it spans 70 degrees of hue, so it is not a single-hue sequential
scale. The adopted six-step amber-to-deep-red ramp passes all four ordinal
checks — monotone in lightness, adjacent lightness gaps at or above 0.06,
light end above the contrast floor, hue spread under 40 degrees — while keeping
the warmth of the original.

**Categorical series** (group count K). Slots 1–5 of the validated reference
palette, in fixed order. Light mode passes every gate on the adjacent pairlist:
worst CVD separation ΔE 9.1 (target ≥ 8), worst normal-vision separation ΔE 19.6
(floor ≥ 15). Three slots fall below 3:1 contrast on the light surface, so the
relief rule applies and **every series carries a visible direct label** — colour
never carries identity alone.

**Scatter palettes** use only the first three slots, which clear the stricter
all-pairs gate (CVD ΔE 9.2, normal-vision ΔE 24.0).

Two defects were found by rendering the figures and inspecting them, which the
validator cannot catch because they are geometry rather than colour: overlapping
direct labels where two trajectories converged, and a line drawn from K = 1
straight to K = 3 implying a K = 2 result that did not exist. A third was a
genuine encoding error — two scatter calls on the same panel normalised the same
variable independently, so identical values rendered in different hues. The
collapse panel now labels values directly instead.

## S13 Model scores are reported as a gain per infant over a null baseline

Held-out log predictive densities are large negative sums: the log of a density
over 270 coordinates, summed over 569 held-out infants. Their absolute value
has no direct interpretation. The model-selection figure therefore plots

  gain per infant = (spec held-out lpd − null held-out lpd) / 569

where the null model treats each standardised coordinate as an independent
normal with its fit-fold mean and SD: no age, no groups and no axes. It is
scored on the same folds and infants as every specification
(`collect_sweep.baseline_lpd`).

| quantity | value |
|---|---|
| null held-out lpd (total) | −218,986.1 |
| per infant | −384.9 |
| per coordinate | −1.425 (the expectation for an exact N(0,1) is −1.419) |

A gain difference of 1 between two models means the better one gives a typical
held-out infant's data e ≈ 2.7 times the density. Its gain is the mean log
density ratio, i.e. a geometric mean over infants. On the 250-sweep sweep,
gains ranged from +37.8 (K=1, q=0) to +84.3 (K=1, q=25, not yet converged).
Unconverged fits are drawn with open markers until the 1000-sweep rerun (D12)
replaces them.

An earlier version of this figure had a fourth encoding error. matplotlib reads
a single RGBA tuple passed as `c=` as four data values when a series has exactly
four points, so several K=4 points in panel B took colours from an unrelated
colormap. It is fixed by passing `color=`.

## S14 The within-population axes (K = 1): size, content, stability, correlates

Fitted on all 569 training infants (`scripts/fit_final.py`; 20 restarts, 1000
ECM sweeps; the validation infants were not used). Every fit converged, and all
20 restarts reached the same optimum (spread 0.0 log-likelihood units):

| model | penalised log lik | wall time (8 CPUs) |
|---|---|---|
| K=1, q=5 | −161,953.9 | 2.8 min |
| K=1, q=15 | −150,325.8 | 17.7 min |
| K=1, q=25 | −140,945.6 | 28.6 min |

Axes are rotated to principal axes (largest first) and signed so that their
loadings sum positive (`scripts/make_axes_figures.py`).

**Size (q = 15).** The share of variation beyond age carried by each axis:
6.7, 4.8, 3.9, 2.8, 2.3, 2.1, 1.9, 1.7, 1.6, 1.4, 1.3, 1.3, 1.2, 1.0 and 0.9%.
The top 3 carry 15%, the top 6 carry 23% and all 15 carry 35%. The remaining
65% is region-specific (the unique variances ψ).

**Stability across q.** Each q = 15 axis was matched to its best-matching axis
in the other models (|cosine|):

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| vs q = 25 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 0.99 | 0.97 |
| vs q = 5 | 1.00 | 1.00 | 1.00 | 0.92 | 0.71 | | | |

Axes 1–3 are the same pattern whatever q is. Adding axes appends smaller
patterns without changing the leading ones.

**Content and correlates (top 6).** r is computed with infants' posterior axis
scores, n = 569. Bonferroni over 42 tests gives |r| ≥ 0.14.

| axis | share | dominant content | notable correlates |
|---|---|---|---|
| 1 | 6.7% | clustering throughout, strongest in insula, putamen and precuneus | network density −0.29, age since birth +0.18 |
| 2 | 4.8% | strength throughout the brain | age since birth −0.31, density −0.26, female −0.23, GA at birth +0.18, motion +0.17 |
| 3 | 3.9% | orbitofrontal strength and communicability vs posterior | motion −0.23, density −0.15 |
| 4 | 2.8% | orbitofrontal/occipital clustering (−) vs pallidum (+) | motion −0.26, age since birth −0.15 |
| 5 | 2.3% | posterior cingulate strength and communicability | age since birth −0.37, GA at birth +0.21, density +0.14 |
| 6 | 2.1% | right olfactory (all three measures) | none |

Notes for interpretation:
- PMA at scan correlates 0.00 with every axis, as it must: age is modelled by
  the trajectories. At fixed PMA, GA at birth and age since birth are the same
  information (PMA = GA + PNA), so axis 5's two correlations are one finding.
  Infants scanned longer after birth (i.e. born earlier) score lower.
- Axis 1 is clustering-dominated and correlates with post-threshold density.
  This is the density confound of S2. Its interpretation waits on the
  fixed-density rebuild.
- Axes 3 and 4 carry the strongest motion correlations. Per D8 they are
  reported with that caveat, not removed.
- Axis 6 is essentially one region and may be parcellation-specific.

## S15 K × q sweep, final (group-specific covariance, PMA clock)

All 35 specifications, 5-fold CV over 569 training infants. The 11 specs that
did not converge or crashed at 250 sweeps were rerun at 1000 (D12). Values are
the total held-out log predictive density (higher is better); the null baseline
is −218,986.1 (S13).

| q \ K | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 0 | −197,438 | −194,353 | −191,489 | −190,595 | −189,157 |
| 1 | −192,677 | −188,555 | −187,193 | −186,929 | −187,104 |
| 2 | −188,013 | −184,484 | −184,638 | −185,770 | −186,442 |
| 5 | −183,442 | −181,678 | −182,582 | −184,606 | −185,254 |
| 10 | −178,979 | −179,054 | −183,521 | −186,046 | −186,810 |
| 15 | −175,867 | −177,982 | −183,459 | −187,054 | −190,494 |
| 25 | **−170,915** | −176,069 | −183,455 | −190,789 | −198,451 |

- **Best: K = 1, q = 25.** Gain over the null +84.5 per infant, vs +75.4 for the
  best two-group model (K = 2, q = 25): a margin of 9.0 log units per held-out
  infant.
- The best K falls as q rises: q ≤ 1 → K = 4–5; q = 2–5 → K = 2; q ≥ 10 → K = 1.
  Groups substitute for within-group covariance, and once q is adequate they
  stop helping.
- Every K = 1, 2 and 3 spec converged. Ten specs drove a group's share to zero:
  K = 3 at q = 10, 15, 25; K = 4 at q = 10, 15, 25; and K = 5 at q = 5, 10, 15, 25.
  Five of them (K = 4, q = 25 and all four K = 5 specs) still did not meet
  the strict convergence criterion at 1000 sweeps. Where a 250-sweep score
  exists (K = 5 at q = 5, 10, 15), the lpd moved by < 20 units, so the flag
  reflects a slowly vanishing group, not an unreliable score.
- 250 → 1000 sweeps changed the reruns' lpd by −152 to +96 (K = 1, q = 25:
  −171,011 → −170,915). No ranking changed.
- **q is still rising at 25 for K = 1.** The q grid has not bracketed the
  optimum (see open items).
- Compute: 52.7 task wall-hours at 8 CPUs per task ≈ 420 core-hours for the
  full grid, including the reruns.

---

## S16 Paired per-infant model comparison and selection

*Produced by: `scripts/run_spec.py --n-iter 1000` (job 4199428) and
`scripts/compare_models.py` (job 4199431). 2026-10-16.*

Fold totals (S15) give five numbers per model; they cannot say whether a
difference exceeds infant-to-infant noise. Every training infant is held out
exactly once in the 5-fold CV, so two models can be compared on the same 569
infants: dᵢ = lpdᵢ(model 1) − lpdᵢ(model 2), with SE(Σdᵢ) = √n · sd(d)
(Vehtari, Gelman & Gabry, 2017).

All K = 1 and K = 2 specifications were refitted at 1000 ECM sweeps (equal
budgets), plus K = 1 at q = 35, 50, 70 because the score was still rising at 25
(S15). K ≥ 3 was not rerun: it lost at every q ≥ 5 and collapsed groups (S15).
Every fold of every specification converged.

| K | q | total held-out lpd | gain per infant | parameters | below best ± SE |
|---|---|---|---|---|---|
| 1 | 0 | −197,437.7 | 37.9 | 5,670 | 38,823 ± 1,729 |
| 1 | 1 | −192,676.7 | 46.2 | 5,940 | 34,062 ± 1,753 |
| 1 | 2 | −188,012.8 | 54.4 | 6,209 | 29,398 ± 1,736 |
| 1 | 5 | −183,441.8 | 62.5 | 7,010 | 24,827 ± 1,729 |
| 1 | 10 | −178,979.4 | 70.3 | 8,325 | 20,365 ± 1,661 |
| 1 | 15 | −175,866.7 | 75.8 | 9,615 | 17,252 ± 1,591 |
| 1 | 25 | −170,915.1 | 84.5 | 12,120 | 12,300 ± 1,470 |
| 1 | 35 | −167,242.5 | 90.9 | 14,525 | 8,628 ± 1,315 |
| 1 | 50 | −162,731.7 | 98.9 | 17,945 | 4,117 ± 923 |
| **1** | **70** | **−158,614.9** | **106.1** | 22,155 | — (best) |
| 2 | 0 | −194,352.6 | 43.3 | 11,341 | 35,738 ± 1,698 |
| 2 | 1 | −188,555.3 | 53.5 | 11,881 | 29,940 ± 1,819 |
| 2 | 2 | −184,484.4 | 60.6 | 12,419 | 25,870 ± 1,871 |
| 2 | 5 | −181,761.0 | 65.4 | 14,021 | 23,146 ± 1,773 |
| 2 | 10 | −179,054.6 | 70.2 | 16,651 | 20,440 ± 1,647 |
| 2 | 15 | −177,920.2 | 72.2 | 19,231 | 19,305 ± 1,486 |
| 2 | 25 | −176,068.5 | 75.4 | 24,241 | 17,454 ± 1,300 |

Parameters = K(MD + Dq − q(q−1)/2 + D) + (K − 1), with M = 20, D = 270.

**One group or two, at each q** (positive favours K = 1):

| q | K1 − K2 | SE | z |
|---|---|---|---|
| 0 | −3,085.1 | 320.1 | −9.6 |
| 1 | −4,121.4 | 477.6 | −8.6 |
| 2 | −3,528.4 | 423.3 | −8.3 |
| 5 | −1,680.8 | 267.9 | −6.3 |
| 10 | +75.2 | 232.7 | +0.3 |
| 15 | +2,053.4 | 271.9 | +7.6 |
| 25 | +5,153.4 | 354.7 | +14.5 |

Two groups win decisively when within-group covariance is too poor (q ≤ 5),
the two tie at q = 10, and one group wins decisively once q ≥ 15. This is
the substitution the methods plan warns of (§3): groups stand in for missing
covariance and stop helping once the covariance is adequate.

**Selection.** The rule was fixed before the results: among models whose
total is within one SE (of the paired difference) of the best, take the one
with the fewest parameters (Hastie, Tibshirani & Friedman, 2009). The best
model, **K = 1, q = 70**, is also the only one within 1 SE: each step in q is
several SEs (q = 50 → 70: +4,117 ± 923, z ≈ 4.5). **The rule therefore selects
the largest q tested, and the q grid is not bracketed.** Held-out density is
still rising at q = 70, though with diminishing increments (+7.2 per infant
from 50 to 70 vs +8.4 from 0 to 1). That suggests the residual covariance has
many small, real dimensions. It does not mean that 70 interpretable axes
exist (see S18–S19).

Figure: `fig7_model_comparison`.

---

## S17 Validation set, scored once

*Produced by: `scripts/validate_once.py` (job 4199435). 2026-10-16. The script
refuses to run again without `--force`; it has not been rerun.*

The 101 reserved infants (ages 29.9–44.4 weeks PMA, all inside the spline
basis) had not been used for fitting, standardisation, selection or figures.
The selected model (K = 1, q = 70) and the best model with a different K
(K = 2, q = 25) were fitted on all 569 training infants (20 restarts, 1000
sweeps; both converged) and scored once, standardised with the training
moments.

| | total lpd | gain per infant over null | |
|---|---|---|---|
| null baseline | −38,968.9 | 0 | |
| **K = 1, q = 70 (selected)** | **−28,416.7** | **104.5 ± 7.9** | CV estimate 106.1 |
| K = 2, q = 25 (runner-up) | −32,022.6 | 68.8 ± 5.3 | CV estimate 75.4 |

Selected minus runner-up: **+3,605.9 ± 445.5** (z ≈ 8.1); 96 of 101 infants
are better predicted by the selected model.

The selected model's gain on new infants (104.5) matches its cross-validated
estimate (106.1), so the selection did not overfit the CV. The one-group
model's advantage over two groups replicates in infants never used for any
decision.

Fitting note: the K = 2 fit had a restart spread of 392 log-likelihood units
across 20 starts, i.e. a multimodal likelihood. The K = 1 fit's 20 starts all
reached the same optimum (spread 0.0).

---

## S18 Permutation null (parallel analysis)

> **Extended to 1,000 permutations in S25.** The conclusion is unchanged, and
> S25 adds corrected p-values.

*Produced by: `scripts/permutation_null.py` (job 4199430) and
`scripts/summarise_axes_significance.py` (job 4199432). Model: K = 1, q = 15.*

Question: would axes this large appear if there were no shared structure? For
each of 100 permutations:
1. the fitted age trajectory was removed from the standardised training data;
2. each of the 270 coordinates' residuals was shuffled independently across
   infants, which destroys every between-coordinate correlation (the only
   thing the axes describe) but keeps each coordinate's distribution and age
   trend;
3. the trajectory was added back and the q = 15 model refitted (5 starts,
   1000 sweeps).

All 100 null fits converged. An axis "beats the null" if its variance exceeds
the 95th percentile of the null variance at the same rank (Horn, 1965).

| | axis 1 | axis 2 | axis 3 | … | axis 15 |
|---|---|---|---|---|---|
| observed share of variation beyond age | 6.75% | 4.75% | 3.95% | … | 0.94% |
| null, 95th percentile | 0.76% | 0.71% | 0.70% | … | 0.51% |

**All 15 axes beat the null.** The largest axis in any of the 100 permutations
carried 0.78%, below the smallest observed axis (0.94%). There is real
correlated structure along every axis. Whether each axis is a reproducible
*pattern* is a separate question (S19).

Figure: `fig8_axis_significance`, panel A.

---

## S19 Split-half replication

*Produced by: `scripts/split_half.py` (jobs 4199429, and 4199764 which also
saves loadings) and `scripts/summarise_axes_significance.py`. Model: K = 1,
q = 15.*

Ten random splits of the 569 training infants into halves (284/285),
stratified by age quartile × preterm status. Each half was fitted on its own
(5 starts, 1000 sweeps; all 20 fits converged), using the full training set's
standardisation so the halves share one scale. Each full-data axis was matched
to one axis in each half by Hungarian assignment on |cosine|, and the two
halves' matched axes were compared. Chance was simulated by applying the same
matching to random loading vectors.

**Axis by axis** (|cos| between halves; 1 = identical):

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| median over 10 splits | **0.91** | **0.82** | **0.74** | 0.48 | 0.44 | 0.38 | 0.34 | 0.34 |
| worst split | 0.78 | 0.69 | 0.59 | 0.25 | 0.27 | 0.20 | 0.10 | 0.17 |
| chance (95th percentile) | 0.17 | 0.18 | 0.18 | 0.17 | 0.18 | 0.16 | 0.17 | 0.17 |

**By block.** Axes of similar size (4–8 each carry 1.7–2.8%) can mix between
fits, which lowers the axis-by-axis match even when the space they span
replicates. Mean cos² of the principal angles between the two halves'
subspaces:

| block | median | worst | chance |
|---|---|---|---|
| axis 1 | 0.83 | 0.60 | 0.004 |
| axis 2 | 0.66 | 0.48 | 0.004 |
| axis 3 | 0.55 | 0.35 | 0.004 |
| axes 1–3 | **0.76** | 0.74 | 0.011 |
| axes 4–8 | **0.42** | 0.35 | 0.019 |

Interpretation:
- **Axes 1–3 are reproducible patterns** in independent sets of ~285 infants.
- **Axes 4–8 span a real but poorly determined subspace.** It overlaps
  between halves about 20× more than chance, but at half the sample its
  individual axes are not stably resolved.
- Half samples understate full-sample reliability; S20 gives the full-sample
  view, conditional on the model.

**Consequence for interpretation:** region-level claims are restricted to axes
1–3. Axes 4 and beyond (including the posterior-cingulate / time-since-birth
axis 5 of S14) are reported as a block of smaller, less stable structure.

Figure: `fig8_axis_significance`, panel B.

---

## S20 Parametric bootstrap of the selected model

> **Extended to 1,000 replicates in S25**, which gives the final intervals.
> The figures now use those.

*Produced by: `scripts/bootstrap.py` (job 4199434, 20 tasks × 10) and
`scripts/summarise_bootstrap.py` (job 4199759). Model: K = 1, q = 70 (the
selection, S16).*

Following the methods plan (§4), 200 datasets of 569 infants were simulated
from the fitted model at the observed ages exactly, so the age and prematurity
distribution matches by construction. Each was refitted from the fitted
parameters plus two random starts (1000 sweeps); all 200 converged. Each
replicate's loadings were rotated onto the original principal loadings by
orthogonal Procrustes before comparison, because the axes are identified only
up to rotation.

**Axis sizes** (% of variation beyond age, 95% percentile interval):

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| estimate | 6.82 | 4.83 | 4.10 | 2.88 | 2.45 | 2.19 | 2.02 | 1.87 |
| 2.5% | 6.21 | 4.57 | 3.76 | 2.82 | 2.45 | 2.24 | 2.05 | 1.89 |
| 97.5% | 7.83 | 5.53 | 4.66 | 3.38 | 2.89 | 2.55 | 2.39 | 2.16 |

From axis 5 on, the estimate sits at or below the lower percentile. This is
the known upward bias of bootstrapped sample eigenvalues: re-estimation noise
adds variance to every axis. The size intervals for axes ≥ 5 should not be
read as unbiased. A bias-corrected (BCa) interval would be the fix if they are
reported.

**Loadings.** The share of the 270 region × measure loadings whose 95%
interval excludes zero:

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| significant loadings | 195 | 185 | 206 | 210 | 180 | 175 | 179 | 173 |
| fraction | 0.72 | 0.69 | 0.76 | 0.78 | 0.67 | 0.65 | 0.66 | 0.64 |

These intervals are pointwise: if every loading were truly zero, about 14 of
270 per axis would exclude zero by chance.

Two caveats:
- **A parametric bootstrap assumes the model is true.** It measures how
  precisely loadings are estimated *if* the data come from this model. It does
  not test whether the patterns reproduce in real data. For axes 4 and beyond,
  the split-half result (S19) is the more conservative evidence, and the two
  disagree: the bootstrap says these loadings are precise, while split halves
  say the axes are not stably resolved at half the sample size. Region-level
  interpretation therefore follows S19.
- These intervals exclude model-selection uncertainty (methods plan §4).

The brain maps (S21) grey out loadings whose interval includes zero.

---

## S21 Brain surface renders

*Produced by: `scripts/make_brain_figures.py`. Figures `fig5_axis{1-5}_brain`,
`fig6_region_profiles`.*

Regions are drawn on the UNC neonatal T2w template using its own AAL90 labels
(1 mm, RAS), for display only. The connectomes used AAL90 in GA40 space. Both
atlases use the AAL numbering: their region-centroid layouts correlate at
r = 0.999 (x), 0.996 (y) and 0.994 (z) across the 90 regions. The connectome
node index (`data/atlases/AAL90_node_index.csv`, copied from ab15) maps node i
to label i.

How each hemisphere is rendered:
1. Its surface is extracted from the template brain mask (Gaussian σ = 1.3
   voxels; marching cubes).
2. It is smoothed (Taubin λ = 0.5, μ = −0.53, 25 iterations), subdivided once
   (~260k triangles per hemisphere) and smoothed again (10 iterations).
3. Each vertex takes the region whose Gaussian-smoothed mask (σ = 1 voxel) is
   strongest at that point. Vertices where the smoothed union of the
   hemisphere's regions falls below 0.12 (σ = 1.5) are left unlabelled.

Triangles are lit by orientation and painted back to front as polygons. No
image is resampled, so borders are smooth curves rather than voxel steps.

The deep-structure panel is an axial slice through the thalamic centroid at
4× resolution, with region borders from the same smoothed-mask rule.
Loadings whose 95% bootstrap interval includes zero (S20) are drawn light
grey; tissue outside the 90 regions is dark grey.

---

## S22 Compute ledger (CBU cluster)

Core-hours from SLURM accounting (CPUTimeRAW: wall time × allocated CPUs).

| run | jobs | core-hours |
|---|---|---|
| K × q sweep, 35 specs, 250 sweeps + 11 reruns at 1000 (S15) | 4132482, 4164190 | ≈ 420 |
| per-infant rerun, 17 specs at 1000 sweeps (S16) | 4199428 | 309.4 |
| final fits, selected + runner-up (S17) | 4199433 | 27.2 |
| permutation null, 100 fits (S18) | 4199430 | 14.2 |
| split-half, 2 × 10 splits (S19) | 4199429, 4199764 | 7.5 |
| parametric bootstrap, 200 fits at q = 70 (S20) | 4199434 | **843.9** |
| figures, summaries, validation, gate | various | < 2 |
| warm-start gate and bootstrap timing tests (S25) | 4282435, 4282307, 4282319 | ≈ 8 |
| permutations 101–1,000 (S25) | 4282437 | 151 |
| bootstrap replicates 201–1,000 at 4 CPUs (S25) | 4283506 | 1,567 |
| bootstrap at 8 CPUs, cancelled after 45 min for the 4-CPU rerun | 4282929 | ≈ 73 |
| tail anatomy, q = 70 split-half, measure evaluation (S23–S24) | 4281650–2, 4282577 | ≈ 85 |
| unthresholded refits and comparison (S26) | 4301050–1, 4303540 | ≈ 12 |
| measure sets: features, CV, fits, split-half (S27) | 4303541–5 | 82 |
| eigenvector set: K = 2 fit and inspection (S28b) | 4309285–6 | ≈ 2 |
| eigenvector set: K = 1/2 CV at q = 35, 50, 70 (S28a) | 4309287–8 | 261 |
| D18 run: CV, final fits, permutations, bootstrap, split-half, report (S33) | 4746832–55, 4746951, 4748765 | ≈ 2,840 |

The bootstrap was costed in advance for q = 15. The selection then chose
q = 70, which made each refit take about 28 minutes and the run about 4× the
estimate. Future runs should be costed after the selection is known.

---

## S23 What the axis tail encodes; split-half replication at q = 70

*Produced by: `scripts/characterise_tail.py` (jobs 4281652, 4282578) and
`scripts/split_half.py --q 70` (job 4281650). Model: K = 1, q = 70.
Figure: `fig9_tail_structure`.*

**Anatomy of each axis block.** Each block of axes implies a correlation
between every pair of the 270 coordinates (region × measure). The pairs are
grouped by anatomical relation:
- **within region:** a region's own three measures;
- **mirror:** a region and its homologue in the other hemisphere;
- **neighbour:** regions that touch in the connectome atlas, within 1 mm;
- **distant:** everything else.

For each block, the share of its squared implied correlation in each group is
compared with each group's share of pairs, which is what an evenly spread
block would give.

| | within region | mirror | neighbour | distant | local total |
|---|---|---|---|---|---|
| share of pairs (chance) | 0.7% | 1.1% | 9.9% | 88.2% | 11.8% |
| age-detrended data | 10.2% | 6.0% | 19.9% | 63.9% | 36.1% |
| axes 1–3 (15.7% of variation) | 0.4% (0.6×) | 2.0% (1.8×) | 12.3% (1.2×) | 85.2% | 14.8% |
| axes 4–8 (11.4%) | 2.5% (3.4×) | 4.1% (3.7×) | 12.4% (1.2×) | 81.0% | 19.0% |
| axes 9–20 (15.6%) | 5.6% (7.5×) | 5.3% (4.7×) | 15.3% (1.5×) | 73.8% | 26.2% |
| axes 21–70 (25.8%) | **24.4% (32.9×)** | 2.5% (2.3×) | 13.8% (1.4×) | 59.3% | **40.7%** |

The leading axes are brain-wide: their structure is spread across the brain
in close to chance proportions, and is if anything depleted within regions,
because each is dominated by a single measure. Moving down the tail, axes
become progressively local. In axes 21–70, a quarter of the implied
correlation lies between the three measures of a single region, 33× chance.
The data themselves carry this local coupling (36% local against 12% by
chance), so the tail models real structure. That structure is anatomically
expected (one region's measures co-vary; homologous and adjacent regions
co-vary) rather than a set of distinct patterns.

**Split-half replication at q = 70.** As in S19, but for the selected model:
10 stratified halves, each fitted at q = 70 (3 starts, 1000 sweeps; all 20
fits converged).

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| median \|cos\| | 0.91 | 0.80 | 0.73 | 0.48 | 0.40 | 0.40 | 0.31 | 0.28 | 0.28 | 0.21 |
| worst split | 0.78 | 0.70 | 0.57 | 0.25 | 0.21 | 0.19 | 0.06 | 0.07 | 0.16 | 0.02 |

| block | subspace overlap (median) | worst | chance |
|---|---|---|---|
| axes 1–3 | **0.75** | 0.71 | 0.011 |
| axes 4–8 | 0.38 | 0.33 | 0.019 |
| axes 9–20 | 0.27 | 0.24 | 0.044 |
| axes 21–70 | 0.44 | 0.43 | 0.185 |

Axes 1–3 replicate at q = 70 exactly as at q = 15 (S19). Every tail block
replicates well above chance as a subspace, but not as individual axes.

**Conclusion.** Interpretation stops at three axes because the axes beyond
them are local and not individually resolvable, not because they are noise.
The predictive gain from q > 3 is real, diffuse, local coupling.

---

## S24 Nodal measures: robustness to thresholding, redundancy and shape

*Produced by: `scripts/evaluate_measures.py` (job 4282577). Figure:
`fig10_measure_evaluation`.*

Question: is communicability too dependent on preprocessing to keep, and
would another nodal measure carry more distinct information?

All measures were computed for the 569 training infants on the primary
(per-bin 25% + MST) and the unthresholded networks. Three candidates were
added to the current three:
- weighted **betweenness** (lengths 1/w, normalised by (n−1)(n−2));
- **nodal efficiency** (mean inverse shortest-path length);
- **eigenvector centrality**.

Every measure's age trend was removed per region (penalised spline, as in the
model). All correlations are Spearman, taken per region across infants, with
the median over the 90 regions reported.

| measure | robust to thresholding | \|r\| with strength | \|r\| with clustering | median \|skew\| | zeros | age R² | communality (q = 70) | share on axes 1–3 |
|---|---|---|---|---|---|---|---|---|
| strength | 0.92 | — | 0.12 | 0.3 | 0% | 0.53 | 0.95 | 0.25 |
| clustering (log) | **0.22** | 0.12 | — | 0.3 | 0% | 0.09 | 0.48 | 0.15 |
| communicability | 0.84 | **0.77** | 0.15 | 0.4 | 0% | 0.13 | 0.88 | **0.05** |
| betweenness | 0.79 | 0.35 | 0.07 | 1.1 | **29%** | 0.08 | — | — |
| nodal efficiency | 0.97 | 0.72 | 0.09 | 0.5 | 0% | 0.77 | — | — |
| eigenvector centrality | 0.89 | 0.37 | 0.15 | 0.8 | 0% | 0.07 | — | — |

*Robust to thresholding:* per-region rank agreement between the thresholded
and unthresholded networks. *Communality:* the share of a coordinate's
variance carried by all 70 shared axes, rather than its region-specific term.

Findings:
1. **Communicability is not fragile to thresholding** (0.84). The fragile
   measure is **clustering** (0.22): infants are ranked almost differently by
   it in thresholded and unthresholded networks, and half its variance (0.52)
   is region-specific. Axis 1 is clustering-dominated and correlates with
   post-threshold density (S14). Together these make axis 1 the axis most
   at risk of being a thresholding artefact.
2. **Communicability is largely regional strength in another form**
   (|r| = 0.77 within region, after age). Its variance is well captured by
   the model (communality 0.88), but almost none of it by axes 1–3 (5%). It
   enters through the local tail, coupled to its own region's strength (the
   within-region coupling of S23), not as a brain-wide pattern of its own.
3. **Betweenness** is fairly robust (0.79) and less redundant (0.35), but it
   is zero-inflated (29% of values exactly 0) and the most skewed. That is a
   poor fit for a Gaussian factor model without a mixed discrete-continuous
   treatment.
4. **Nodal efficiency** is the most robust (0.97), but nearly as redundant
   with strength as communicability (0.72), and 77% of it is age.
5. **Eigenvector centrality** is robust (0.89), far less redundant with
   strength than communicability (0.37), has no zeros and only moderate skew.
   On these criteria it is the strongest replacement candidate.

---

## S25 Bootstrap and permutation null extended to 1,000 each

*2026-10-22/23. Jobs 4282437 (permutations), 4283506 (bootstrap) and 4283507
(summary). Supersedes the replicate counts in S18 and S20; their methods are
unchanged.*

**Why.** With 200 bootstrap replicates, a 95% interval rests on the 5 most
extreme replicates at each end. For 31–50 of the 270 loadings per axis (axes
1–8), whether the interval excluded zero was within Monte Carlo error of the
cut-off: another seed could flip the call, and with it the colour on the brain
maps. With 100 permutations, the smallest p-value expressible is about 0.01,
too coarse for a correction across 15 axes.

### Permutations: 1,000 (900 new, same settings as S18)

All 1,000 null fits converged. The largest axis in any of the 1,000 permuted
datasets carried 0.79% of variation; the smallest observed axis carries 0.94%.

| | every axis, 1–15 |
|---|---|
| p, against the null axis of the same rank | **< 0.001** (0 of 1,000 null axes as large; reported as 1/1,001) |
| p, family-wise corrected (max-statistic over all 15 axes) | **< 0.001** |

Every axis is larger than anything 1,000 shuffled datasets produced, after
correcting for testing 15 axes.

### Bootstrap: 1,000 replicates (800 new, same settings as S20)

All 1,000 refits converged. Every replicate used the same procedure as the
original 200 (warm start plus two random starts, 1000 sweeps), so all are
pooled.

**Axis sizes** (% of variation beyond age, 95% percentile interval):

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| estimate | 6.82 | 4.83 | 4.10 | 2.88 | 2.45 | 2.19 | 2.02 | 1.87 |
| 1,000 replicates | 6.26–7.86 | 4.51–5.54 | 3.77–4.67 | 2.79–3.43 | 2.46–2.91 | 2.23–2.59 | 2.05–2.37 | 1.91–2.17 |
| 200 replicates (S20) | 6.21–7.83 | 4.57–5.53 | 3.76–4.66 | 2.82–3.38 | 2.45–2.89 | 2.24–2.55 | 2.05–2.39 | 1.89–2.16 |

The upward bias noted in S20 for axes ≥ 5 (estimate at or below the lower
limit) persists, as expected: it is a property of bootstrapped eigenvalues,
not of the number of replicates.

**Loadings significantly non-zero** (95% interval excludes zero), out of 270:

| axis | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| 1,000 replicates | 195 | 182 | 204 | 205 | 180 | 174 | 178 | 175 |
| calls that changed from 200 replicates | 2 | 3 | 2 | 9 | 6 | 5 | 11 | 4 |
| calls still within Monte Carlo error | 12 | 14 | 12 | 17 | 11 | 14 | 21 | 16 |

Going from 200 to 1,000 replicates changed 2–3 significance calls on each of
the interpreted axes (1–3), out of 270 loadings. The number of calls within
Monte Carlo error of the cut-off fell from 31–50 to 11–21 per axis. The
conclusions of S20 stand. The intervals are now precise enough that further
replicates would mainly settle loadings sitting right at the cut-off.

### A faster refit was tested and rejected

Before the run, refitting from the warm start alone (no random starts) was
timed at ~5× faster. A gate job refitted 5 of the original replicates that way
on identical simulated data (`scripts/check_warm_start.py`, job 4282435). The
loadings differed by up to 0.033 and axis variances by up to 4%: at q = 70 a
random start sometimes reaches a better optimum than the warm start. The
shortcut was not used, and all 1,000 replicates share one procedure.

### Cost and duration

| run | core-hours | wall time | setup |
|---|---|---|---|
| 900 permutations | 151 | ~5 h | 4 CPUs × 8 tasks |
| 800 bootstrap replicates | 1,567 | ~17 h (12:28 → 05:26) | 4 CPUs × 24, then 32 tasks |

Bootstrap replicates averaged 1,789 s each at 4 CPUs (range 991–2,368 s),
against 1,265 s in a solo timing run. With eight tasks per node they compete
for memory bandwidth. Planning figure for future runs: about 2.0 core-hours
per replicate at q = 70, so ~10,000 core-hours (about 3.5 days on the 128-CPU
allowance) for 5,000.

---

## S26 Axes refitted on unthresholded networks

*2026-10-23. Produced by: `scripts/fit_final.py --variant unthresholded`
(job 4301050) and `scripts/compare_variant_axes.py` (jobs 4301051, 4303540).
Figure: `fig11_preprocessing_check`.*

**Why.** Clustering, which dominates axis 1, ranks infants very differently in
thresholded and unthresholded networks region by region (0.22, S24), and axis
1 correlates with post-threshold network density (S14). So axis 1 might have
been produced by the thresholding itself.

**What.** The one-group model was refitted at q = 15 and q = 70 to the same
three measures computed on the **unthresholded** networks: same infants,
training-moment standardisation, 20 starts and 1000 sweeps. Both fits
converged, and all 20 starts reached one optimum. A coordinate means the same
region × measure in both versions, so axes were compared directly
(Hungarian matching on |cosine|). Infants' scores on matched axes were also
correlated.

| | axis 1 | axis 2 | axis 3 | axes 4–8 |
|---|---|---|---|---|
| pattern similarity, \|cos\| (q = 70; q = 15 within 0.02) | **0.89** | **0.91** | **0.71** | 0.30–0.59 |
| same infants? score correlation | **0.88** | **0.97** | **0.82** | — |
| subspace overlap, axes 1–3 (chance 0.011) | 0.75 | | | 0.34 (4–8) |
| share of variation beyond age: primary → unthresholded | 6.8% → **20.6%** | 4.8% → 6.7% | 4.1% → 5.4% | similar |
| composition (primary → unthresholded) | 86% → 97% clustering | 82% → 82% strength | 40% → 48% communicability | |
| r with thresholded-network density | −0.28 → −0.20 | −0.27 → −0.31 | −0.13 → 0.01 | |
| r with head motion | 0.00 → −0.09 | +0.16 → +0.13 | −0.22 → −0.14 | |

Interpretation:
- **Axes 1–3 are not artefacts of thresholding.** The same three patterns
  re-emerge from networks that were never thresholded. They agree about as
  well as two independent halves of the sample do (S19: 0.91, 0.80, 0.73),
  and they order the same infants (r = 0.82–0.97).
- **Axis 1 is, if anything, stronger without thresholding:** 20.6% of
  variation, and even more purely clustering. This reconciles with S24: per
  region, clustering is threshold-sensitive (0.22), but its brain-wide shared
  component, which is what axis 1 captures, is robust because it averages over
  90 regions.
- **Axis 1's density link persists (−0.20) where no threshold acts.** The
  post-threshold density of an infant's network therefore reflects an
  underlying property of its edge weights, one that also drives brain-wide
  clustering, rather than being created by the threshold. Whether that
  property is biological or acquisition-related (e.g. tractography or
  streamline-count characteristics) is not settled by this check.
- **Axis 3's motion link weakens** (−0.22 → −0.14), and its density link
  disappears (−0.13 → 0.01).
- As in S19 and S23, axes 4 and beyond do not reproduce individually.

---

## S27 Measure sets: communicability dropped, or replaced by eigenvector centrality

*2026-10-23. Jobs 4303541–5, with the comparison re-run after a figure fix. Scripts:
`extract_alt_features.py`, `run_spec.py --variant`, `fit_final.py --variant`,
`split_half.py --variant` and `compare_measure_sets.py`. Figure:
`fig12_measure_sets`. Cost: 82 core-hours, 4.6 h wall.*

**Why.** Communicability largely restates regional strength (|r| = 0.77, S24).
Eigenvector centrality was the most promising replacement: robust to
thresholding (0.89), far less redundant with strength (0.37), no zeros.

**Sets**, each fitted to the same 569 training infants:
- **primary:** strength + clustering + communicability;
- **eig:** strength + clustering + eigenvector centrality. It is kept
  untransformed: by the D10 rule the log raised the median |skew| from 0.76
  to 1.06;
- **sc:** strength + clustering only (D = 180).

Strength and clustering are byte-identical across sets. Held-out scores are not
comparable across sets, since the predicted data differ, so each check
compares conclusions within a set.

**One group or two?** The paired per-infant K = 1 minus K = 2 difference (as
in S16), 20 starts per fold, 1000 sweeps:

| set | q = 15 | q = 25 |
|---|---|---|
| primary (S16) | +2,053 ± 272, z = **7.6** | +5,153 ± 355, z = **14.5** |
| sc | +1,528 ± 160, z = **9.5** | +3,523 ± 190, z = **18.5** |
| eig | −2,599 ± 644, z = **−4.0** (favours K = 2) | +330 ± 637, z = 0.5 (tie) |

**Same axes?** One-group model, q = 15. Each set's axes were matched to
primary axes 1–8 on the strength and clustering coordinates every set shares:

| | primary axis 1 (clustering) | axis 2 (strength) | axis 3 |
|---|---|---|---|
| sc: matching axis (\|cos\|) | axis 1 (0.995) | axis 2 (0.995) | axis 3 (0.935) |
| eig: matching axis (\|cos\|) | axis 2 (0.941) | axis 4 (0.984) | axis 6 (0.832) |
| split-half of the matched axis: sc / eig | 0.96 / 0.93 | 0.91 / 0.84 | 0.66 / 0.69 |

**What eigenvector centrality adds** (eig model, own axes):

| eig axis | share of variation beyond age | strength / clustering / eigenvector | split-half |
|---|---|---|---|
| 1 | **18.1%** | 0.02 / 0.06 / **0.92** | 0.98 |
| 2 (= primary axis 1) | 8.0% | 0.04 / 0.34 / 0.62 | 0.93 |
| 3 | 6.0% | 0.12 / 0.29 / 0.59 | 0.88 |
| 4 (= primary axis 2) | 4.3% | 0.83 / 0.07 / 0.09 | 0.84 |

Eigenvector centrality is skewed in many regions and looks bimodal in some:
the median per-region bimodality coefficient is 0.46, and 18% of regions
exceed 0.555, the usual bimodality flag.

Interpretation:
- **Communicability is not driving any conclusion.** Without it, the same
  axes 1–3 appear (|cos| 0.99, 0.99, 0.94), axes 1–2 reproduce at least as
  well, and one group beats two more decisively (z = 9.5 and 18.5). This is
  consistent with S24: communicability adds little beyond strength.
- **Eigenvector centrality carries a large brain-wide dimension of its own**
  (18% of variation, highly reproducible), which strength and clustering do
  not. The strength and clustering axes survive inside the eig model, mixed
  with eigenvector centrality.
- **With eigenvector centrality, the evidence for one group weakens.** Two
  groups win at q = 15 and the two tie at q = 25. Two explanations remain
  open:
  1. the extra dimensions need more axes before continuous variation absorbs
     them, the same substitution seen in the primary set at q ≤ 5 (S16);
  2. eigenvector centrality can jump between hubs when two regions compete for
     the network's leading eigenvector. That produces near-discrete,
     partly bimodal values, which a mixture model can capture as "groups".

  This is unresolved and should not be reported as evidence for subtypes
  without the follow-ups in DECISIONS.md.

---

## S28 What separates the eigenvector-set "groups"

*2026-10-23. Jobs 4309285 (K = 2, q = 15 fit, eigenvector set: 20 starts,
converged, restart spread 272) and 4309286, re-run after a figure revision.
Script: `inspect_eig_groups.py`. Figure: `fig13_eig_groups`.*

**Question.** In the strength + clustering + eigenvector set, two groups beat
one at q = 15 (S27). Is that structure among infants, or a property of the
measure?

| | result |
|---|---|
| group sizes | 321 / 248; every infant assigned with probability > 0.9 |
| what differs between group centres (at 40 weeks PMA) | **94% eigenvector centrality**; strength 2%, clustering 4% |
| largest differences | eigenvector centrality of left-hemisphere regions (putamen, precentral, insula, SMA, frontal: −1.4 to −1.6 SD in group 2), and right middle occipital (+1.4 SD) |
| membership vs each infant's dominant hub (region with the highest centrality) | Cramér's V = **0.77**: left middle frontal → group 1 in 153 of 154 infants; right middle temporal → group 2 in 138 of 154 |
| membership vs share of eigenvector centrality in the left hemisphere | group means **0.56 vs 0.23**; \|r\| = **0.81**; across infants the share ranges from 0.01 to 0.91 |
| membership vs the one-group model's eigenvector axis | \|r\| = 0.85 |
| PMA at scan, GA at birth, age since birth, network density | no difference (p = 0.50–0.99, Mann–Whitney) |
| preterm, female | no difference (p = 0.79, 0.25, χ²) |
| head motion | 1.76 vs 1.96 (p = 0.015 uncorrected; not significant after correcting for 7 tests) |

**Interpretation.** The two "groups" are infants whose eigenvector centrality
concentrates in the left hemisphere versus the right. Eigenvector centrality
is the leading eigenvector of the connectivity matrix. When a network has two
similarly strong, weakly coupled modules, here the two hemispheres, the
leading eigenvector tends to localise on whichever is marginally stronger.
Small differences in edge weights can then shift centrality wholesale from one
hemisphere to the other. That is a property of the measure, not a
distinct kind of infant: the groups show no differences in age, prematurity,
sex or network density, and strength and clustering barely differ between
them.

**Consequence.**
- The K = 2 preference in the eigenvector set is not evidence for neonatal
  subtypes.
- Eigenvector centrality is unsuitable as a regional measure for this
  question in these networks, because its hemispheric localisation dominates
  its variance (its 18% axis, S27).
- The primary measure set stands. Communicability is retained as planned, and
  S27 shows the conclusions do not depend on it.

### Part (a): one group vs two at higher q, eigenvector set

*Job 4309287, 6 tasks: K = 1, 2 at q = 35, 50, 70, 20 starts per fold, 1000
sweeps. Then job 4309288. 261 core-hours; the slowest fit (K = 2, q = 70)
took 24 h.*

Paired per-infant K = 1 minus K = 2, within the eigenvector set:

| q | difference ± SE | z | favours |
|---|---|---|---|
| 15 | −2,599 ± 644 | −4.0 | two groups |
| 25 | +330 ± 637 | 0.5 | tie |
| 35 | +4,178 ± 725 | **5.8** | one group |
| 50 | +12,805 ± 976 | **13.1** | one group |
| 70 | +28,751 ± 1,459 | **19.7** | one group |

The preference for two groups at q = 15 reverses once the model has enough
axes. This is the substitution seen in the primary set (S16), where two
groups also win at q ≤ 5 and lose from q = 15. It is simply shifted to higher
q, because eigenvector centrality adds large extra dimensions (S27).

Both explanations raised in S27 hold together:
- **at low q,** the extra (largely hemispheric) variance of eigenvector
  centrality is absorbed by a two-group split along the left/right
  localisation (part b);
- **with enough axes,** that variance is modelled as continuous variation and
  one group wins decisively.

**In no measure set does the evidence support infant subtypes.**

---

## S29 Axis 2 and the per-infant weight scale

*2026-10-26. `scripts/weight_scale_check.py` (job 4323693). Selected model,
K = 1, q = 70; axes as in S31. Every quantity is adjusted for PMA with the
model's penalised spline, and birth weight also for GA at birth.*

Strength is measured in raw edge-weight units, so anything that scales an
infant's whole connectome moves every region's strength together. Correlations
with axis scores:

| per-infant quantity (age-adjusted) | n | axis 1 | axis 2 | axis 3 |
|---|---|---|---|---|
| log total edge weight | 569 | −0.07 | **+0.89** | −0.16 |
| log maximum edge weight | 569 | **−0.62** | +0.50 | −0.19 |
| head circumference at scan | 543 | +0.06 | +0.34 | −0.09 |
| birth weight (also GA-adjusted) | 568 | +0.01 | +0.26 | −0.15 |
| post-threshold network density | 569 | −0.39 | −0.31 | −0.20 |

Between the quantities: total weight correlates with head circumference at
+0.40, with birth weight at +0.28 and with maximum weight at +0.63.

**Axis 2 is the infant's overall connection weight** (r = 0.89). Part of it
tracks body and head size (head circumference +0.34), so part is plausibly
biological. The rest is a global scaling of the weights whose origin
(biological or acquisition-related, e.g. tractography normalisation) the data
here cannot settle. Two ways to report it:
- as a global-scale axis, stated as such;
- as relative strength (each region's strength divided by the infant's total),
  to ask whether a regional strength pattern remains once the global scale is
  removed.

Axis 1's −0.62 with maximum weight is AUDIT.md finding A, tested in S32.

The sentinel codes in birth weight and head circumference (AUDIT finding I)
were cleaned before this analysis; n reflects the remaining missing values.

---

## S30 Developmental trajectories (research question 2)

*2026-10-26. `scripts/make_trajectory_figures.py` (jobs 4323694, 4323700).
Figures: `fig15_trajectories`, `fig16_trajectory_maps`.*

The selected model's mean trajectory μ(t) = B(t)β, back-transformed to each
measure's original units, with pointwise 95% bands from the 1,000 bootstrap
replicates (S25). Bands are conditional on the selected model.

**Averaged over the 90 regions, change from 30 to 42 weeks PMA:**

| measure | at 30 weeks | at 42 weeks | change (95% band) | change in SD units |
|---|---|---|---|---|
| strength (edge-weight units) | 9.17 | 19.80 | **+10.63 (10.18 to 11.02)** | +2.19 |
| log clustering | −4.173 | −4.116 | +0.057 (0.020 to 0.095) | +0.06 |
| communicability | 0.01637 | 0.01646 | +0.00009 (0.00005 to 0.00013) | +0.04 |

**By lobe (figure 15, D–F):**
- Strength rises steeply in every cortical lobe, most in parietal, but much
  less in subcortical regions.
- Clustering and communicability rise in frontal, parietal and occipital
  cortex but **fall in subcortical and limbic regions**.

Averaged over the brain, these opposing trends nearly cancel, which is why
clustering and communicability barely change on average. The regional maps
(figure 16, at 30, 34, 38 and 42 weeks) show the same divergence.

Caveats:
- The occipital clustering curve oscillates below 30 weeks, where few infants
  were scanned; its band is correspondingly wide.
- The global rise in strength overlaps axis 2's weight-scale question (S29):
  part of the developmental increase may be a change in overall weight scale.

---

## S31 Axes as eigenvectors of C; bootstrap principal angles

*2026-10-26. `scripts/make_axes_figures.py` (`principal_axes`) and
`scripts/summarise_bootstrap.py` (job 4323695). Resolves AUDIT.md findings B
and C.*

**Reporting now follows the methods plan (section 5).** Axes are the
eigenvectors of the within-group covariance C = WW′ + Ψ, largest eigenvalue
first, each signed so its largest-magnitude coordinate is positive:
- loadings are eigenvector × √eigenvalue;
- infant scores are projections of the age-detrended data onto each
  eigenvector, scaled to unit variance;
- shares are eigenvalue / trace(C).

Previously the axes were the principal axes of W alone. For axes 1–5 the two
agree to |cos| ≥ 0.994. Shares rise slightly because C's eigenvalues include
the uniquenesses' projection (q = 70: 6.82 / 4.83 / 4.10% → 6.99 / 4.88 /
4.21%). Under the new sign rule, axis 4 of the q = 15 model flips, and its
motion correlation now reads +0.26, not −0.26. Figures 3–6 were regenerated.
Earlier sections keep the numbers they were written with.

The bootstrap was run on the principal axes of W. Its intervals are
sign-aligned to the reported axes and applied as offsets around the reported
loadings, which is justified by the |cos| ≥ 0.994 agreement.

**Principal angles** (methods plan, section 4): for each of the 1,000
replicates, the angle between each leading axis and its best-matching
replicate axis, and the largest principal angle between the axis 1–3
subspaces.

| | axis 1 | axis 2 | axis 3 | axis 4 | axis 5 | subspace 1–3 |
|---|---|---|---|---|---|---|
| median angle | 12.1° | 18.6° | 20.6° | 26.7° | 36.3° | 16.5° |
| 95th percentile | 18.4° | 37.2° | 37.4° | 42.9° | 51.8° | 22.9° |

Axes 1–3 are well determined individually and very well as a subspace. From
axis 4 on, angles of 30–50° mean the directions are only loosely fixed. This
is consistent with the split-half results (S19, S23).

---

## S32 Clustering without per-infant max normalisation: axis 1 was an artefact

*2026-10-26. Jobs 4323688–92: features, one-group fits at q = 15 and 70
(20 starts, 1000 sweeps; converged, restart spread 0.0), K = 1 vs 2 CV at
q = 15 and 25, split-half at q = 15, and `check_clustering_norm.py`. Figure:
`fig14_clustering_norm`. Tests AUDIT.md finding A.*

**Change.** Onnela clustering divides every edge weight by the infant's
maximum weight, which shifts all 90 regions' log clustering by −log(max W).
Feature set `perbin25_mst_cl` uses the same Onnela formula without that
division. Since the triangle term is homogeneous of degree 1, this is exactly
c_onnela × max W. Strength, communicability, infants, folds and fitting
settings are unchanged. The log floor keeps the primary definition's ratio to
the smallest non-zero value (0.00102 vs a smallest non-zero of 0.00467).

| primary axis | 1 (clustering) | 2 (strength) | 3 (front vs side) | 4 | 5 |
|---|---|---|---|---|---|
| pattern similarity, \|cos\| (q = 70; q = 15 within 0.02) | **0.11** | 0.81 | 0.84 | 0.62 | 0.76 |
| same infants? score correlation | **0.06** | **0.94** | **0.83** | 0.61 | 0.75 |
| share: primary → without normalisation | 6.8% → **0.7%** | 4.8% → 7.8% | 4.1% → 4.4% | 2.9% → 3.5% | 2.5% → 2.7% |
| r with age-adjusted log max weight: primary → new | −0.62 → **0.00** | +0.50 → +0.55 | −0.19 → +0.13 | +0.23 → −0.22 | −0.16 → +0.09 |

The model without the normalisation (its own axes, q = 70):

| new axis | share | strength / clustering / communicability | split-half (q = 15) |
|---|---|---|---|
| 1 (= primary axis 2) | 7.9% | 0.50 / 0.45 / 0.06 | 0.94 |
| 2 (= primary axis 3) | 4.5% | 0.29 / 0.23 / 0.49 | 0.79 |
| 3 | 3.6% | 0.24 / 0.55 / 0.21 | 0.76 |

K = 1 vs K = 2 within this feature set: +3.82 per infant at q = 15 (z = 9.5)
and +8.83 at q = 25 (z = 15.5). One population stands.

Interpretation:
- **Primary axis 1 ("clustering everywhere") was produced by Onnela's
  per-infant max normalisation.** Without it, the axis disappears: its best
  match is a 0.7% axis, |cos| 0.11, and infant scores correlate at 0.06. Its
  −0.62 correlation with the maximum edge weight (S29) is the normaliser
  itself. This also explains why it survived without thresholding (S26): the
  maximum weight varies there too. **Axis 1 must not be interpreted as
  biology.**
- **Primary axes 2 and 3 are robust** to this change (patterns 0.81 / 0.84;
  infant scores 0.94 / 0.83). So is the one-population result.
- **The leading axis is now a global weight-scale axis.** Without the
  normalisation, clustering also scales with an infant's overall weights, so
  the global-scale axis (primary axis 2, r = 0.89 with total weight, S29)
  carries both strength and clustering.
- The deeper issue is a per-infant global scale. Max normalisation removes it
  from clustering but replaces it with noise from one extreme edge. No
  normalisation leaves it in. The principled option is to normalise each
  infant's weights by a robust global scale (e.g. total or mean weight)
  before computing every measure, and to report that scale as a separate
  infant-level variable. This is open in DECISIONS.md.


---

## S33 The D18 run: the core pipeline with one clustering normaliser

*2026-11-04 to 06. `scripts/slurm/run_d18.sh` (jobs 4746832–55; figures
redrawn by 4746855). Run `d18`: results in `results/d18/`, figures in
`figures/d18/`. Settles DECISIONS.md D18. The original run's numbers above
are unchanged.*

The whole core pipeline (S15–S25, S30, S31) was rerun with feature set
`perbin25_mst_cl`, i.e. clustering = Onnela × max W, the same normaliser for
every infant (S32). Strength, communicability, infants, folds and every
fitting setting are unchanged. All fits converged: 17 CV specifications,
5 final fits, 1,000 permutations, 1,000 bootstrap replicates, 20 split-half
fits.

**Selection (paired per-infant comparison, 1-SE rule).** K = 1, q = 70, gain
113.8 per infant (original run 106.1). The best model is again at the largest
q tested, so the q grid is not bracketed (D14 open). The runner-up is K = 2,
q = 25.

| q | 0 | 1 | 2 | 5 | 10 | 15 | 25 |
|---|---|---|---|---|---|---|---|
| K = 1 minus K = 2, per infant | −8.8 | −5.7 | −3.5 | −0.7 | +1.5 | +3.8 | +8.8 |
| z | −13.7 | −6.8 | −8.7 | −2.1 | +3.8 | +9.5 | +15.5 |

As in S16: two groups only win when the model has almost no axes to describe
variation; from q = 10 on, one population with axes wins, and its lead grows
with q.

**Validation set (second look).** Gain 110.3 ± 8.7 per infant (CV 113.8). The
selected model beats the runner-up by 3,239 ± 593 log units (z ≈ 5.5); 94 of
101 infants favour it. These 101 infants were already scored for the original
run (S17), and the feature change was motivated by results on training
infants, so this is a consistency check, not an independent test.

**Axes (q = 70, eigenvectors of C).**

| axis | share (95% bootstrap) | strength / clustering / communicability | split-half \|cos\|, q = 15 / 70 | bootstrap angle, median (95th) |
|---|---|---|---|---|
| 1 | 7.8% (7.1–8.9) | 0.50 / 0.45 / 0.06 | 0.94 / 0.94 | 10.0° (13.3°) |
| 2 | 4.4% (4.2–5.2) | 0.29 / 0.23 / 0.49 | 0.79 / 0.78 | 16.9° (27.5°) |
| 3 | 3.5% (3.3–4.1) | 0.24 / 0.55 / 0.21 | 0.76 / 0.76 | 21.6° (33.8°) |
| 4 | 2.7% (2.7–3.2) | | 0.58 / 0.52 | 29.8° (46.9°) |
| 5 | 2.4% (2.4–2.8) | | 0.49 / 0.53 | 38.0° (52.1°) |

Subspace 1–3: split-half overlap 0.73 (chance 0.01); largest principal angle
to bootstrap replicates, median 19.3° (95th 29.2°). Of 270 loadings,
174–231 per axis exclude zero (axes 1–8).

- **Axis 1, global connectivity.** Strength and clustering together, almost
  everywhere; the strongest loadings are clustering in the putamen, superior
  temporal cortex, insula and thalamus. Infant scores correlate (age-adjusted)
  with log total edge weight r = 0.89, log max edge weight 0.55, head
  circumference 0.35 (n = 543), GA-adjusted birth weight 0.26 and network
  density −0.46. It is the original run's axis 2 (S29, S32), now larger
  because clustering carries the weight scale too. Whether it reflects
  biology (brain size, maturity of white matter) or acquisition is open;
  head circumference and birth weight say it is at least partly the former.
- **Axis 2, orbitofrontal communicability and strength** (orbital
  middle-frontal, both sides). Not related to total weight (r = 0.04).
- **Axis 3, insula and superior temporal clustering with pallidum strength.**
  Correlates with density r = −0.34.
- Axes 1–3 replicate as well as or better than in the original run
  (0.94 / 0.79 / 0.76 vs 0.91 / 0.81 / 0.74, q = 15). Beyond axis 3,
  directions are loose, as before (S23).

Caveat on bootstrap shares: for axes 4 and beyond, the estimate sits at or
below the lower end of its percentile interval (also in S25). Refitting on
data simulated from the model inflates small eigenvalues, so those intervals
are biased upward and should not be quoted as confidence intervals. The
intervals for axes 1–3 contain their estimates.

**Permutation null (q = 15, 1,000).** All 15 axes beat the null,
p_fwe < 0.001; the smallest (0.86%) exceeds the largest null axis (0.80%).

**Axis tail (q = 70).** Same pattern as S23: later axes are increasingly
local. Within-region coupling is 1.2× chance in axes 1–3, 4.3× in 4–8, 7.8×
in 9–20 and 31× in 21–70.

**Trajectories, 30 → 42 weeks PMA (average over 90 regions, 1,000
replicates).**

| measure | at 30 | at 42 | change (95% band) | SD units | original run (S30) |
|---|---|---|---|---|---|
| strength | 9.26 | 19.81 | +10.55 (10.15 to 10.97) | +2.17 | +2.19 |
| log clustering | −2.03 | −1.40 | +0.64 (0.60 to 0.66) | **+1.47** | +0.06 |
| communicability | 0.01636 | 0.01646 | +0.00010 (0.00005 to 0.00013) | +0.04 | +0.04 |

- Clustering now rises in every lobe, steepest in temporal and occipital
  cortex and least in subcortical regions. In the original run the
  subcortical and limbic fall cancelled the cortical rise; that cancellation
  partly came from dividing by each infant's maximum weight, which itself
  rises with age (r = 0.78).
- Caveat: with one normaliser, clustering scales with an infant's overall
  weights, so part of its rise is the same weight growth seen in strength.
  The lobe differences (e.g. subcortical strength and clustering both rising
  least) are the more specific result.
- Strength and communicability are as in S30: strength rises steeply in
  cortex, least in subcortical regions; subcortical communicability falls.

**Cost.** ≈ 2,840 core-hours (estimate ≈ 2,400): bootstrap 2,157, CV 339,
permutations 242, split-half 68, final fits 30. All on normal QOS, ≤ 128 CPUs.

---

## S34 Binarised networks: pilot of two measures, and the frontal low infants

*2026-11-11. `scripts/build_bin10.py`, `scripts/pilot_bin10.py`,
`scripts/check_bin10_frontal.py` (jobs 4764211–15). Figures
`figures/bin10/b1–b4b`. Training infants only; no PRS or outcomes read.
Settles DECISIONS D19.*

**Networks.** Each session: the maximum-weight spanning tree of the
unthresholded network, then the strongest remaining edges, to 320–481 edges
(8–12% of 4,005; 10% = 400). The tree is verified against networkx; every
network is binary, symmetric, connected and has the exact edge count.
- 949 of 4,005 edges are kept in at least one infant, 80 in every infant,
  386 in half or more.
- Younger infants' networks are less like the consensus (the 400 most
  common edges): r = 0.57 with PMA. Their weakest kept edges are weaker
  (Spearman r = 0.54).

**Candidate measures** (12 lobe × hemisphere features at 10%; criteria fixed
in advance):

| criterion | communicability | between-lobe share |
|---|---|---|
| mean change 30→42 weeks, SDs of the spread | +0.08 | −0.51 |
| SD of that change across lobes | 0.68 | 0.87 |
| per-infant r with 8% / 12% values, by lobe | 0.48–0.78 | 0.43–0.78 |
| r of the lobe pattern of change with 8% / 12% | 0.81 / 0.86 | 0.90 / 0.80 |
| largest age-adjusted \|r\| with motion or pre-threshold density | 0.15 | 0.15 |
| first principal component of the spread | 17% | 15% |

Communicability was chosen (D19): between-lobe share depends on lobe size,
and communicability reads as diffusion. Because per-infant values depend on
the exact density, each region's value is averaged over 8–12% before lobe
averaging.

**Frontal low infants** (averaged features). Frontal communicability is
skewed (−2.6 L, −2.3 R) because of 7 infants with residual z < −3 (to −9.8).
Without them the skew is −0.2 / −0.3; a log makes it worse.
- The low values are in orbitofrontal regions (rectus, orbital superior and
  middle frontal), which keep 2–3 edges instead of 6–9.
- 6 of the 7 are preterm-born and scanned early (median PMA 34 vs 41), with
  more motion (2.7 vs 1.6) and higher radiology scores (3 vs 2): most likely
  susceptibility dropout and motion.
- Decision (D19): keep them; repeat every step without them (run
  `bin10_no7`).

---

## S35 Model selection on the 12 lobe features (bin10)

*2026-11-11. `scripts/slurm/run_bin10_step2.sh` (jobs 4764216–35), q = 7
added (4764254, 4764256), reselection (4764258–61),
`scripts/check_bin10_groups.py` (4764253). Figures `b5_model_selection`,
`b5b_k_both`.*

Same procedure as S16:
- K = 1 and 2 at q = 0–7 (q ≤ 7 is identifiable at D = 12);
- 1000 sweeps, 20 starts, the frozen folds;
- paired per-infant comparison and the 1-SE rule.
Every fit converged except K = 2 at q = 1 (bin10) and q = 4 (bin10_no7).

| | all 569 training infants | without the 7 (562) |
|---|---|---|
| best model | K = 2, q = 4 (gain 1.25 per infant) | K = 1, q = 6 (1.23) |
| selected (1-SE rule) | **K = 1, q = 5** (1.12) | **K = 1, q = 6** |
| one minus two groups, z at q = 0 / 1 / 2 / 3 / 4 / 5 / 6 / 7 | −4.0 / −4.2 / −1.3 / −1.8 / −2.0 / −0.7 / +1.2 / +1.6 | −3.6 / −2.5 / −0.5 / +0.6 / −0.8 / +1.1 / +2.2 / +2.9 |

**The two-group model's second group is not a subtype.** In the full-training
K = 2, q = 4 fit, it holds 24 infants (4.2%; mean responsibility 0.97). It
includes all 7 orbitofrontal-low infants. Its members have:
- frontal communicability 2.1 SD below the curve, with other lobes near 0;
- a younger scan age (median PMA 34.8 vs 40.6 weeks);
- more preterm-born infants (75% vs 27%) and more motion (2.4 vs 1.5).
Without the 7, two groups lose from q = 6 on (z = 2.2, 2.9). So the second
group absorbs poor-quality frontal networks.

**Validation (bin10, third look at these 101 infants; v1 and d18 before):**
- selected K = 1, q = 5: gain 0.85 ± 0.17 per infant (CV 1.12);
- K = 2, q = 4: gain 0.77 ± 0.27;
- difference: 8 ± 16 log units in total, so the two predict equally well on
  new infants.

**Size of the structure.** The gains are small. Over a null of 12 independent
features, the age curves alone add 0.26 log units per infant, and 5 axes add
about 0.9 more. With a fixed edge count, communicability changes little with
age. Most of the structure is in how lobes vary together.

Compute: ≈ 3 core-hours for steps 1–2.

---

## S36 Trajectories and the spread around them (bin10 step 3)

*2026-11-13. `scripts/slurm/run_bin10_step3.sh`: bootstrap, permutations
and split-halves (jobs 4764266–81, 11 Nov), `scripts/summarise_bin10_step3.py`
(figures rebuilt in 4774730–31). Figures `b6_trajectories`,
`b6b_trajectories_standardised`, `b7_spread`, `b8_axes` (axes above noise,
with brain views), `b8b_all_axes`, `b9_axis_significance`. Numbers:
`results/<run>/step3_summary.json`.*

**Primary run `bin10_no7`** (D20: 562 training infants, K = 1, q = 6);
`bin10` (569, q = 5) is the check. Every one of the 1,000 bootstrap and
1,000 permutation fits converged in both runs.

**Trajectories (mean curve, 30 → 42 weeks, in SDs of the spread, 95%
bootstrap interval).** With a fixed edge count, communicability is shared
between lobes, so the changes are relative: a lobe that rises gains a larger
share of the network's diffusion.

| lobe | left | right |
|---|---|---|
| frontal | **+1.49** (1.03 to 1.64) | +0.23 (−0.18 to 0.42) |
| parietal | **−0.82** (−1.13 to −0.51) | **−0.72** (−1.05 to −0.44) |
| temporal | **−0.62** (−0.92 to −0.35) | **−1.19** (−1.54 to −0.96) |
| occipital | **+0.71** (0.43 to 0.99) | **−0.39** (−0.71 to −0.15) |
| limbic | −0.07 (−0.27 to 0.31) | **+0.71** (0.45 to 1.04) |
| subcortical | +0.49 (−0.03 to 0.58) | +0.25 (−0.10 to 0.47) |

- Age explains little of each lobe's variance: 1 − (spread SD / total SD)²
  = 1–16% (largest for frontal L, 16%; temporal R, 12%).
- Several lobes differ between hemispheres (frontal, occipital, limbic);
  the occipital lobes change in opposite directions. A hemisphere-specific
  effect of the atlas or registration is not excluded; this is not
  interpreted as lateralised development until checked.
- `bin10` gives the same changes (r = 0.997 across the 12 lobes).

**The axes.** Shares of the spread, with bootstrap 95% intervals and the
corrected permutation p (1,000; age trajectory removed, each feature shuffled):

| axis | share | p_fwe | lobes with intervals excluding 0 |
|---|---|---|---|
| 1 | 17.6% (15.8–19.9) | 0.001 | frontal L/R, temporal L (+); limbic R (−) |
| 2 | 16.1% (14.6–18.5) | 0.001 | subcortical L/R, occipital R (+); limbic L (−) |
| 3 | 12.6% (11.5–14.0) | 0.001 | parietal L/R (+); occipital L/R, limbic L/R (−) |
| 4–6 | 10.1%, 9.3%, 7.7% | 0.86, 1.0, 1.0 | — |

- There is no dominant global axis: under the null each of 12 features
  would carry about 8–11%. Binarisation removed the total-weight axis of D18
  (S33), as intended.
- **Axes 1 and 2 are nearly equal in size**, so their directions can mix:
  split-half median |cos| 0.53 and 0.61 against a chance 95th percentile of
  0.60 and 0.64, while axis 3 replicates (0.64 vs 0.60). The three-axis set
  is stable (bootstrap: largest principal angle of axes 1–3, median 16°,
  95th percentile 30°). Axes 1–3 are reported as a set; their order is not
  interpreted. In `bin10`, where axis 1 is larger than axis 2 (18.4% vs
  15.8%), all three replicate (0.72 / 0.70 / 0.70 vs chance ≈ 0.60).
- Artefact checks (age-adjusted): |r| ≤ 0.10 with motion and ≤ 0.05 with
  pre-threshold density for every axis.
- With and without the 7: axes 1–3 |cos| 0.99 / 1.00 / 0.98 (principal
  angles 3°, 5°, 12°). In `bin10`, the 7 infants sit at −3.8 on axis 1, but
  the axis does not depend on them.

**Size of the spread, shared vs lobe-specific (b7A).** The split of each
lobe's spread into the part carried by the axes (diag WWᵀ) and the
lobe-specific part (ψ) is not reliable lobe by lobe: some lobes come out
≈ 99% shared (ψ near zero, a Heywood-type solution), and they are different
lobes in the two runs (bin10: frontal R, temporal R, limbic L; bin10_no7:
frontal L, parietal R, occipital R, limbic L). Only the total spread per lobe
is interpreted.

**Does the spread change with age?** The model assumes not. The SD of the
standardised residuals in four PMA bins (< 35, 35–38, 38–41, ≥ 41 weeks),
Brown-Forsythe test, Bonferroni over 18 tests:
- larger below 35 weeks for frontal L (1.42 vs 0.85–1.13 later),
  frontal R (1.36), limbic R (1.42) and axis 1 (1.52); p = 1e−5 to 0.001;
- the same pattern, weaker, in `bin10` (frontal L 1.66);
- preterm- and term-born infants scanned at ≥ 38 weeks have the same spread
  (no test passes; smallest p = 0.05, occipital R).
The young infants are mostly preterm, scanned early, with more motion; part
of this extra spread may be scan quality (S34). An age-dependent spread is
modelled in step 3b (S37, D21).

**Per-infant outputs** for steps 4–6: `results/bin10_no7/positions.csv`
(all 670 infants: axis scores 1–6 and the 12 lobe z-scores from the
training-fitted model, a train/validation flag, and a `low7` flag; steps 4–6
drop the 7 flagged infants, per D20).

Compute: ≈ 9 core-hours for step 3 (both runs).

## S37 A spread that changes with age (bin10 step 3b)

*2026-11-17. Model `model/mfa_scale.py` (tests `scripts/test_mfa_scale.py`);
`scripts/slurm/run_bin10_step3b.sh`: CV `scripts/run_scale_cv.py` (jobs
4774975, 39 specifications with 4797024), selection and final fit
`scripts/summarise_scale.py --stage select` (4797025), 500 bootstrap
replicates `scripts/bootstrap_scale.py` (4794048), calibration
`scripts/calibrate_scale.py` (4775003), report `--stage report`. Figure
`b7b_spread_age_model`. Numbers: `results/bin10_no7/scale/`
(`comparison.csv`, `selection.json`, `summary.json`). Decision: D21.*

**Why.** Step 3 assumed the same spread at every age, but the residual SD
below 35 weeks was 1.4–1.5× the SD at term (S36).

**Model.** C(t) = W S(t)² Wᵀ + s₀(t)² Ψ, each log-scale curve quadratic in
u = (t − 40)/5 and 0 at 40 weeks, N(0, 1) prior on its two coefficients.
- Layer 0: constant spread (the step 2/3 model; the new code reproduces it,
  held-out log density difference < 1e−11).
- Layer 1: one scale for everything, C(t) = s(t)² C(40).
- Layer 2: a scale per axis and one for Ψ (q + 1 curves).
Fitted by ECME (closed-form steps for the mean, W and Ψ on the rescaled
data; damped Newton for the scale coefficients). Every CV fold of every
specification converged, with no decrease of the objective.

**Comparison (5-fold CV, held-out log density, 562 infants; paired SE).**

| model (q = 6) | total | vs layer 0 |
|---|---|---|
| layer 0, constant spread | −8945.6 | — |
| **layer 1, one scale, quadratic** | **−8823.9** | **+121.7 (SE 50.0)** |
| layer 1 + log motion in the scale (check) | −8817.3 | +128.3 (SE 48.7) |
| layer 1, hinged curve (post hoc, see below) | −8866.0 | +79.6 (SE 29.0) |
| layer 2, a scale per axis | −8879.2 | +66.4 (SE 34.9) |

- Layer 1 gains +85 to +122 over layer 0 at every q from 0 to 7. The 1-SE
  rule over all specifications without motion selects layer 1, q = 6
  (q = 7 is within 1 SE; q stays 6, as in step 2).
- Layer 2 is worse than layer 1 at every q except q = 3 (+13 there;
  q = 6: −55, SE 20). In the
  recovery test, layer 2 also overestimated the per-axis scales at the young
  end, so its per-axis curves are not used.

**The fitted scale** (final fit, 10 starts): g = (−0.089, 0.061);
s = 1.76 at 28 weeks, 1.52 at 30 (bootstrap 95% band 1.41–1.64; 499 of 500
replicates converged), 1.16 at 35, 0.97 at 44 (lowest near 43.6 weeks).

**Checks.**
- **Calibration** (40 simulated data sets per truth, the real ages, layer 1
  q = 6). With no true age effect, s(30) = 0.99 (95% of fits 0.89–1.07) and
  s(28) = 0.99 (0.84–1.11). With a known curve (s(30) = 1.52), the median
  fit is 1.525 (1.41–1.63); median log bias ≤ 0.004 at 28, 30, 35 and 44
  weeks. The fitted 1.52 is far outside what noise produces, and the method
  is not biased when the curve is quadratic.
- **Motion.** Log motion (z-scored) in the scale has a coefficient of 0.05
  (5% more spread per SD of motion) at every q, and the 30-week scale drops
  from 1.52 to 1.44 (median over folds, q = 6). The CV gain from motion is
  small and not consistent (q = 6: +7, SE 12; other q: +14 to +24, SE 8–14).
  Most of the age effect is not motion.
- **Same axes when young?** The leading 3 axes of infants scanned before
  37 weeks (n = 120) and after (n = 442) differ by principal angles of 18°,
  28° and 46°; random splits of the same sizes give medians of 13°, 23° and
  41° (p = 0.10, 0.16, 0.34). There is no evidence of a different shape.
- **Do the scaled scores have a constant spread?** SD of the axis scores in
  four PMA bins (< 35, 35–38, 38–41, ≥ 41 weeks), training infants:

  | | without scaling | with the age scale |
  |---|---|---|
  | axis 1 | 1.57, 1.13, 0.97, 0.97 | 1.10, 1.02, 0.96, 0.99 |
  | axis 2 | 1.40, 0.87, 0.97, 1.00 | 1.02, 0.79, 0.96, 1.03 |
  | axis 3 | 1.25, 1.04, 1.06, 0.99 | 0.93, 0.93, 1.05, 1.02 |

- **The youngest infants** (figure b7b B). Whitened by the 40-week spread,
  the root mean square score is 1.28 (leading 6 axes) and 1.32 (the other
  directions) in the 21 infants scanned before 32 weeks, against about 1.6
  on the fitted curve; from 32 weeks the curve and the bins agree. The
  leading axes and the other directions agree in every bin, which supports
  one shared scale. A more flexible curve (log-linear from 36 weeks, with its
  own slopes in 32–36 and below 32 weeks; added after seeing this panel)
  predicts worse at every q (q = 6: −42 vs the quadratic, SE 26), probably
  because it cannot bend between 36 and 45 weeks, where most infants are. The
  quadratic is kept. The age-adjusted positions of the infants scanned
  before 32 weeks are about 20% too small (SD 0.9 instead of 1); step 4
  repeats its main results without them (D21).

**The axes under the age scale** (eigenvectors of C(40)). Shares 16.7%,
16.3%, 12.6%, 9.9%, 9.5%, 7.9%. Against the step 3 axes: |cos| 0.93, 0.93,
1.00 for axes 1–3; principal angles of the 3-axis sets 2°, 3°, 7°; of the
axes 1–2 planes 2° and 8°. Axes 1 and 2 rotate by 22° inside the same plane
because they are almost equal in size. This is smaller than the bootstrap
variation (largest angle of axes 1–3: median 14°, 95th percentile 22°), so
the permutation test and the split-halves are not repeated.

**Per-infant outputs** for steps 4–6:
`results/bin10_no7/positions_scaled.csv` (all 670 infants: axis scores 1–6
divided by the spread along each axis at the infant's own age, and the 12
lobe z-scores divided by the lobe's SD at that age; train/validation and
`low7` flags).

Compute: ≈ 86 core-hours (bootstrap ≈ 37; the rest CV, calibration,
selection and reports).

## S38 What goes with an infant's position in the spread (bin10 step 4)

*2026-11-18. `scripts/run_bin10_step4.py` (final run job 4801085,
< 1 core-minute). Figures `b10_covariates`, `b10b_ga_spread`
(per-infant points, local). Numbers: `results/bin10_no7/step4/`
(`covariates.csv`, `step4_summary.json`).*

**Sample.** 663 infants (the primary set without the 7 `low7`, D20),
training and validation together; age-adjusted positions (D21). 40
families have two or three infants (twins, one set of triplets), so standard
errors are clustered by family.

**Model.** One regression per outcome × predictor:
y ~ x + restricted cubic spline of PMA at scan (4 knots) + GA at birth
(not when x is GA at birth or preterm). y is z-scored; continuous x per SD
(GA at birth SD 4.2 weeks, head circumference SD 3.1 cm); male and preterm
(n = 188, < 37 weeks) as differences in SD. Birth weight z for GA is
computed within the cohort (log birth weight on a GA spline and sex).
Radiology score 1–5 is used as a number.
- Tested family: 6 biological predictors × axes 1–3 (Bonferroni, 18 tests)
  and × 12 lobe z-scores (BH FDR, 72 tests).
- Artefact checks: log motion; density before thresholding.
- Exploratory: the mother's age at leaving full-time education (n = 633;
  median 22, IQR 21–25). **The dHCP 2026 release has no deprivation index**
  (enrolment, clinical-details and follow-up folders searched; the
  clinical-details folder is empty); education is the nearest
  socioeconomic measure, from the enrolment form (`cpenr01`).

**Axes (β, 95% CI).**

| | GA at birth | preterm | male | BW z | head circ. | radiology | motion | density | education |
|---|---|---|---|---|---|---|---|---|---|
| axis 1 | +0.03 | +0.05 | −0.20 | −0.11 | −0.23 | +0.10 | +0.01 | +0.07 | −0.01 |
| axis 2 | **+0.15** (0.07, 0.23) | −0.23 | +0.16 | +0.03 | +0.21 | +0.00 | −0.15 | +0.01 | +0.06 |
| axis 3 | −0.02 | −0.10 | −0.13 | +0.05 | −0.03 | +0.04 | −0.07 | −0.01 | +0.01 |

- **One test passes: GA at birth and axis 2** (β = +0.15 per 4.2 weeks,
  p = 0.0001, Bonferroni p = 0.003). At the same PMA, infants born earlier
  sit lower on axis 2: a smaller share of communicability in the subcortical
  and occipital lobes and a larger one in limbic L. Preterm as a yes/no is
  in the same direction but not significant (−0.23, −0.51 to 0.05).
- The axis 2 – GA link holds in every sensitivity set: with log motion as a
  covariate (+0.14, Bonferroni p = 0.008), training infants only (+0.15,
  p = 0.0008), without the 25 infants scanned before 32 weeks (+0.13,
  p = 0.0003), and with the constant-spread positions of step 3 (+0.13,
  p = 0.0004).
- Nominal effects that do not pass correction: axis 1 with head
  circumference (−0.23), male (−0.20) and birth weight z (−0.11); axis 2
  with head circumference (+0.21) and male (+0.16); p = 0.004–0.035.
- Artefact checks: axis 2 goes with motion (−0.15, p = 0.0005), and motion
  goes weakly with GA at birth (r = −0.13). Motion does not explain the GA
  link (above). Density before thresholding: |β| ≤ 0.07 for every axis.
- Mother's education: |β| ≤ 0.06 for every axis, p ≥ 0.13.

**Lobes (BH FDR < 0.05, 10 of 72).** GA at birth: parietal R −0.11, occipital
R +0.12, limbic L −0.13 (the same pattern as axis 2). Head circumference:
subcortical R +0.30, temporal L −0.28, parietal L −0.23. Male: limbic R
+0.22. Birth weight z: frontal R −0.12. Radiology score: frontal L +0.12.
All ten keep their sign and p < 0.05 in every sensitivity set; with motion
as a covariate, temporal L – GA at birth (+0.11) also passes.

**Not done here.** The per-infant figure `b10b_ga_spread` stays local
(plan section 5). Interactions (e.g. GA × PMA) were not tested.

## S39 Polygenic scores and the position in the spread (bin10 step 5)

*2026-11-18. `scripts/run_bin10_step5.py` (job 4801102, < 1 core-minute).
Figure `b11_prs` (summary statistics only). Numbers:
`results/bin10_no7/step5/` (`prs.csv`, `step5_summary.json`). Family
pre-specified in D22 (committed before the run).*

**Sample.** 411 infants with age-adjusted positions (D21, without the 7,
D20) and polygenic scores (EUR ancestry only, D9); 26 families with twins
or triplets, so standard errors are clustered by family. The scores and
PCs were read in place and are not written to any output.

**Model.** y ~ score (z) + PC1–10 + male + GA at birth + PMA spline, one
score at a time; y z-scored.

**Result: no association.**
- **Primary family (10 scores × axes 1–3, 30 tests):** none passes
  (smallest BH q = 0.85). One test has p < 0.05 (early-diagnosed autism →
  axis 3, β = +0.10, 0.01 to 0.20, p = 0.034), against 1.5 expected by
  chance. Every 95% CI lies within ±0.24 SD per SD of score, so effects
  larger than about |β| = 0.24 are unlikely for these scores.
- **Positive controls** (brain volume, ICVF, FA): no association either
  (all p ≥ 0.06). The axes do not track the genetics of adult brain
  structure, which makes a null for the psychiatric scores unsurprising.
- **All 48 scores (144 tests):** none passes BH FDR; 8 have p < 0.05
  (7.2 expected by chance).
- **Lobes (10 primary scores × 12 lobes, 120 tests):** none passes
  (smallest q = 0.58); 7 have p < 0.05 (6 expected).
- **Score × PMA (exploratory):** none passes (smallest p = 0.033).
- Sensitivity sets (term-born n = 291, PC1–5, training n = 350) give the
  same picture; e.g. early-diagnosed autism → axis 3: β = +0.10 (main),
  +0.11 (PC1–5), +0.14 (term-born), +0.07 (training only).

**Power.** At n = 411, one test at α = 0.05 has 80% power for |r| ≈ 0.14;
with a Bonferroni-level threshold over 30 tests it is |r| ≈ 0.19.
Polygenic scores for psychiatric conditions typically explain < 1% of the
variance of brain measures (|r| < 0.1), so this study can rule out only
larger effects.

**Caveats.** EUR ancestry only (411 of 663 infants). The GWAS source of
each score is inferred from its name (D22, open item).

## S40 Five genetic factors and the position in the spread (bin10 step 5b)

*2026-11-18. `scripts/run_bin10_step5b.py` (job 4801105, < 1 core-minute).
Figure `b11b_prs_factors`. Numbers: `results/bin10_no7/step5b/`. Defined in
D23 after the step 5 null and committed before the run; a follow-up, not a
confirmatory test.*

**Factors** (Grotzinger et al. 2022 groups; equal-weight mean of z-scored
scores): neurodevelopmental (ADHD, autism), psychotic (schizophrenia,
bipolar), internalising (depression, anxiety), compulsive (OCD, anorexia),
substance use. Correlation of the two scores in each factor: 0.50, 0.62,
0.49 and −0.005 (OCD and anorexia are uncorrelated in this sample, so the
compulsive factor is an average of two independent scores). The factors
correlate 0.12–0.60 with each other.

**Result: no association.**
- Axes (15 tests): none passes (smallest q = 0.70); no test has p < 0.05
  (smallest: psychotic → axis 2, β = +0.10, −0.03 to 0.23, p = 0.14). All
  95% CIs lie within ±0.23.
- Lobes (60 tests): none passes (smallest q = 0.21); 2 have p < 0.05 (3
  expected): internalising → parietal L (−0.18, p = 0.004) and psychotic →
  parietal L (−0.17, p = 0.007).
- Sensitivity sets (term-born, PC1–5, training only): no β larger than
  0.12 in any set.

**Reading.** Combining scores did not reveal a signal hidden by noise or by
the size of the family. With step 5, the evidence is that polygenic
liability does not go with the 12-lobe relative-communicability axes at
effects above |β| ≈ 0.23. This does not conflict with edge-level links in
the same infants (Anchal): lobe averages of a relative, binarised measure
can miss effects on single connections or on total connection strength.

## S41 Positions at birth and behaviour at 18 months (bin10 step 6)

*2026-11-18. `scripts/run_bin10_step6.py` (job 4801108, < 1 core-minute).
Figure `b12_outcomes`. Numbers: `results/bin10_no7/step6/`.*

**Sample.** Age-adjusted positions (D21, without the 7) with CBCL
(n = 518) or ECBQ (n = 516) at about 18 months. Outcomes: the 7 CBCL
syndrome t-scores (the file has no internalising / externalising totals)
and the 3 ECBQ scales. CBCL t-scores are floored at 50: 32–68% of infants
sit at the floor per scale.

**Model.** outcome (z) ~ position (z) + male + GA at birth + PMA at scan +
age at assessment; SEs clustered by family. Primary: 10 outcomes × axes
1–3 (BH, 30 tests). Every test repeated as a partial Spearman correlation.
No PRS–outcome analysis (no PRS–axis link in step 5).

**Result: no association.**
- Axes: no test has p < 0.05 (1.5 expected by chance); smallest q = 0.71.
  All 95% CIs lie within ±0.17 SD per SD of position. Partial Spearman:
  1 of 30 at p < 0.05 (anxious/depressed – axis 2, ρ = 0.10, p = 0.03),
  smallest q = 0.72.
- Lobes (120 tests): none passes (smallest q = 0.53; rank-based 0.71);
  6 have p < 0.05 (6 expected).
- Sensitivity (training only; + mother's education): the largest β stay
  below 0.10 in every set.

**Reading.** With steps 5 and 5b, the binarised 12-lobe axes go with GA at
birth (step 4) but not with polygenic liability or with behaviour and
temperament at 18 months. Effects larger than about 0.17 SD (outcomes) or
0.23 SD (polygenic scores) are unlikely for this measure.

## S42 PLS code check on the binarised lobe values (D24)

*2026-11-19. `model/pls.py`, `scripts/run_pls.py` (job 4804446, 2 minutes),
checks `scripts/check_pls.py` (4804445) and `scripts/check_pls_bootstrap.py`
(4804414). Numbers: `results/bin10_no7/pls/`. A code check on the bin10
features, before Anchal's denser connectomes arrive (D24); it is the fourth
look at these lobe values.*

**Method checks (simulation, twin families).**
1. Planted LV (lobes 0–2 with items 0–3): found, with the planted
   variables as the stable ones.
2. No signal: LV1 p < 0.05 in 5.5% of 200 datasets.
3. One real LV: LV2 p < 0.05 in 4.5%. The undeflated test (compare s₂ with
   the second permuted singular value) was anti-conservative here (LV2
   p = 0.001 for pure noise), so LVs ≥ 2 are tested after deflation.
4. A 12 × 10 block: bootstrap ratios finite. Procrustes alignment fitted to
   V alone is exact when V is square, so the bootstrap SD is 0 (ratios
   ~10¹⁵ in the first full run).
5. Bootstrap SD / true sampling SD (400 fresh datasets): sign matching
   1.01–1.09; Procrustes on U and V stacked 0.56–0.65; on V alone 0.00 for
   the square block. Sign matching is used.

**Result on bin10 features: no significant LV.**

| analysis | n | Y block | LV1 covariance share | LV1 p | validation r (p) |
|---|---|---|---|---|---|
| PRS, one per condition (main) | 411 | 12 | 46% | 0.18 | 0.09 (0.26) |
| PRS, 27 psychiatric | 411 | 27 | 40% | 0.17 | 0.04 (0.40) |
| PRS, all 48 | 411 | 48 | 28% | 0.52 | −0.03 (0.57) |
| behaviour | 515 | 10 | 33% | 0.76 | −0.11 (0.84) |
| behaviour, ranks | 515 | 10 | 34% | 0.78 | −0.09 (0.79) |

No LV in any analysis has p < 0.05. LV1 saliences are not interpreted.

**Reading.** As steps 5, 5b and 6: the binarised lobe values do not covary
with polygenic scores or 18-month behaviour, also when the tests are pooled
into one latent variable. The pipeline is ready for the denser weighted
networks.


## S43 Run w25: weighted dense networks, steps 1–6 and PLS (D24)

*2026-12-03. Data: Anchal's group consensus mask (1,001 edges) ∪ each
infant's maximum spanning tree, original weights
(`data/connectomes/consbin_plus_maxmst_n753_nbins10_keep25/`,
DATA_PROVENANCE.md). Twin-safe cohort (`scripts/make_family_cohort.py`:
568 train, 102 validation; 9 infants moved across the split, 26 across
folds). The D20 seven excluded (D24 addendum 2). Numbers:
`results/w25/`; figures: `figures/archive/w25/` (README there).*

**Features (`scripts/build_dense_lobes.py`).** 670 sessions; 952–1,077
edges (median density 0.27; r = −0.43 with PMA at scan); total weight
r = 0.90 with PMA. Weighted communicability per lobe (strength-normalised).
Age model chosen on held-out log density (5 family folds, one-SE rule): M1,
one age scale shared by all lobes (M2 −5.1, SE 14.2; M0 −51.1, SE 19.6).
After adjustment |r(z, PMA)| ≤ 0.04 and |r(z, total weight | PMA)| ≤ 0.14.
The D20 seven are outliers again (frontal z −7 to −9).

**Step 2, model selection (`compare_models.py`, b5).** One-SE rule over
K = 1–4, q = 0–7: **K = 1, q = 7** (best K2q6; K1q7 −22.7, SE 30.4).
Before q = 7 was added the rule chose K2q6; the validation infants (second
look) scored K2q6 over K1q5 by 17.4 (SE 14.9). K1q7 is not validation-scored.
The K2q6 small group (73 infants, 13%) was younger (PMA 37.7 vs 40.7 wk),
more often preterm (55% vs 24%) and moved more (1.85 vs 1.53): read as the
end of a continuum.

**Step 3, axes (b6–b9).** Variance shares 18.6, 16.5, 15.1, 11.6%. Axes 1–3
beat the permutation null (p_fwe = 0.001 each); axis 4 does not (0.73).
Axis 1: temporal, frontal vs parietal, occipital. Axis 2: frontal, occipital
vs parietal, limbic. Axis 3: parietal vs limbic. Split-half medians 0.59,
0.56, 0.65 (chance 95th 0.64, 0.60, 0.65). |r| with motion and density
≤ 0.14.

**Step 3b, spread with age (b7b).** One shared age scale, quadratic,
selected (L1_q7; +42.3 log density over constant spread, SE 18.0). Spread
falls with age: about 1.33 × the 40-week spread at 30 weeks (95% CI
1.21–1.43; 498 bootstraps). Axes nearly unchanged by the scaling (cosines
0.99). Axes of infants < 37 vs ≥ 37 weeks: angles within random-split
null (p = 0.17, 0.63, 0.36). Motion check: adding motion to the scale gains
17–24 (SE 10–11) per fold; not in the selected model.

**Step 4, infant characteristics (b10; n = 663).** One test passes
Bonferroni (18 tests): axis 3 ~ male, β = −0.24 (95% CI −0.39 to −0.09),
p_bonf = 0.039; holds in training only, without < 32 weeks, with motion,
and with constant spread (β −0.21 to −0.26). GA at birth does not pass, so
b10b is not made. Artefact checks: motion goes with axes 1 and 3
(β 0.14, 0.15) and density before threshold with axis 3 (0.16). No lobe
test passes FDR.

**Steps 5, 5b, polygenic scores (b11, b11b; n = 411).** Nothing passes:
smallest primary q = 0.73 (OCD on axis 3, p = 0.06); genetic factors
smallest q = 0.37 (compulsive on axis 3, p = 0.024). No lobe or
interaction test passes.

**Step 6, behaviour at 18 months (b12; n = 518 CBCL, 516 ECBQ).** One axis
test passes BH FDR (30 tests): somatic complaints ~ axis 2, β = 0.13
(0.06–0.21), q = 0.021, unchanged with mother's education (0.13) and in
training only (0.14). It does **not** hold as a rank correlation (ρ = 0.09,
q_rank = 0.64): 68% of infants are at the CBCL floor of 50, so the linear
fit rests on few high scores. Not read as a finding. No lobe test passes
(smallest q = 0.09).

**PLS (`scripts/run_pls.py`, b13; 10,000 permutations and bootstraps).**

| analysis | n | Y | LV1 covariance share | LV1 p | validation r (p) |
|---|---|---|---|---|---|
| PRS, one per condition (primary) | 411 | 12 | 35% | 0.47 (q 0.47) | −0.10 (0.62) |
| PRS, 27 psychiatric | 411 | 27 | 30% | 0.68 | −0.03 (0.56) |
| PRS, all 48 | 411 | 48 | 25% | 0.74 | −0.09 (0.73) |
| PRS + network totals | 411 | 12 | 33% | 0.55 | −0.07 (0.49) |
| behaviour (primary) | 515 | 10 | 41% | 0.10 (q 0.21) | 0.20 (0.039) |
| behaviour, ranks | 515 | 10 | 42% | 0.12 | 0.19 (0.032) |
| behaviour + network totals | 515 | 10 | 39% | 0.13 | 0.14 (0.098) |

No LV passes the D24 rule. The behaviour LV1 (right limbic with withdrawn
behaviour and negative affect) replicates weakly in the validation infants
but is not significant in the full sample.

**Reading.** The denser weighted networks give three stable axes of lobe
communicability, as bin10 did. Apart from sex on axis 3, these axes and the
lobe values do not covary with infant characteristics, polygenic scores or
18-month behaviour beyond chance.

---

## S44 Run o25 (each infant's own 25% network) and total connection weight (D25, D26)

*2026-12-04 to 09. Run `o25`: `results/o25/`, `figures/archive/o25/`. Network:
`perbin25_mst` (each infant's top 25% of edges per distance bin + own
maximum spanning tree, weighted; the stack of runs v1 and d18). Method as
w25 (S43); w25's cohort; the D20 seven excluded. PLS polygenic block: the
10 D22 scores (D25).*

**Features.** 670 sessions; 711–1,007 edges (r = −0.68 with PMA); total
weight r = 0.90 with PMA; no isolated nodes. Age model M1 (7.3 below M2, SE 16.4, within
one SE; M0 −142.7, SE 40.3). Age-adjusted lobe values vs PMA |r| ≤ 0.05; vs total weight after
PMA ≤ 0.22 (occipital L). The D20 seven: frontal z −8.8 / −9.2.

**PLS (10,000 permutations and bootstraps; `pls_o25/`).** Null.
- 10 D22 scores × lobes: LV1 p = 0.66 (q = 0.66), validation r = −0.05.
- Behaviour × lobes: LV1 p = 0.50, validation r = −0.07.
- Sensitivity (12 scores, 27, 48, + totals, ranks): smallest LV1 p = 0.38.
- The same 10-score PLS on w25 (`results/w25/pls_w25_d22/`, exploratory):
  LV1 p = 0.29; behaviour p = 0.10 (as S43). Fewer scores did not change
  the result.

**Step 2.** K = 2, q = 7 selected (K1q7 −224, SE 40; the q grid ends at the
identifiable maximum). Small group: 91 of 561 (16%), mean responsibility
0.94, younger (PMA 35.7 vs 40.7), born earlier (GA 33.3 vs 39.6), more
motion (1.86 vs 1.50); lower frontal, higher temporal. Not a subtype: the
preterm, high-motion end of a continuum. Steps 3–6 use K = 1, q = 7
(Natalia, D25 addendum).

**Step 3.** Shares 21.3 / 17.2 / 14.7%; axes 1–3 p_fwe = 0.001, axis 4
p = 1.0. Split-half medians 0.82 / 0.70 / 0.88 (chance 95th 0.61 / 0.63 /
0.63): better than w25 and bin10. Axes (C at 40 weeks): 1 frontal,
occipital vs temporal, parietal; 2 temporal, frontal vs parietal, limbic;
3 limbic vs parietal.

**Step 3b.** L1_q7 (quadratic) selected. Spread at 30 weeks = 1.64 × the
40-week spread (95% CI 1.51–1.77). **Caveat:** the final fit did not meet the
convergence rule (relative change < 10⁻⁶ at iteration 2,000); w25 and bin10
did. Steps 4–6 use its positions; PLS and D26 do not. **Resolved by the
20,000-iteration refit (S45 part 3): it converges, and steps 4–6 do not
change.** The numbers below are from the first fit.

**Step 4 (positive control).** GA at birth → axis 1, β = +0.13, Bonferroni
p = 0.048, and → occipital R (q = 0.039): the control is back, but weak
(bin10: axis 2, p = 0.003, 3 lobes). Male → axis 3 (+0.28, p_bonf = 0.005);
head circumference → axis 3 (+0.27, p_bonf = 0.034). Lobes passing FDR:
5 of 72.

**Steps 5, 5b, 6.** Null. Step 5: no primary test passes (smallest q = 0.19,
OCD → axis 3); positive controls null. Step 5b: smallest q = 0.59. Step 6:
smallest q = 0.28; lobes 8 of 120 at p < 0.05 (6 expected).

**D26, part 1: the genetic data can detect a brain-size effect**
(`results/o25/global_weight/`, figure `b14_global_weight`).
- Primary: `volume` score → head circumference at scan, β = +0.08 (95% CI
  0.03 to 0.13), p = 0.001, n = 392.
- Secondary: `volume` → total connection weight, β = +0.07, q = 0.0002;
  ICVF q = 0.52; FA q = 0.38.
- Exploratory: 14 of 30 brain-score tests at p < 0.05, mostly size and
  surface-area scores (SA, cortical expansion, folding index, subcortical
  volume).

**D26, part 2: total connection weight.**
- Checks: higher with head circumference (+0.29), male (+0.18), GA at birth
  (+0.11), birth weight z (+0.10) and motion (+0.07); all p < 10⁻⁴.
- **Primary family (20 tests, BH): 2 pass.** ADHD score → lower total weight,
  β = −0.071 (−0.113 to −0.029), q = 0.021; schizophrenia score → lower,
  β = −0.086 (−0.141 to −0.030), q = 0.028. Next: substance use q = 0.064,
  bipolar q = 0.067 (both lower). Behaviour: none (smallest q = 0.66).
- β is per SD of raw total weight, which is mostly age. Per SD of
  age-adjusted total weight (residual SD = 0.36 of raw; post hoc): ADHD
  −0.20, schizophrenia −0.24, bipolar −0.15, substance use −0.14.
- Robust: + motion, + edge count and the unthresholded network all keep
  ADHD (p ≤ 0.0007) and schizophrenia (p ≤ 0.008). Post hoc: + head
  circumference (ADHD p = 0.0007, schizophrenia p = 0.017) and + birth
  weight z (0.002, 0.004).
- Interpretation open: total weight (FBC) is partly biological (head size,
  birth weight) and partly acquisition (motion). The effect is not
  explained by head size, birth weight or motion. Not yet replicated.

**Bayley-III / Q-CHAT:** not in `dHCP_2026/data` (D26).

Compute: ≈ 75 core-hours (o25), < 1 for D26.

---

## S45 Total connection weight: training vs validation, and lobe strength (D27)

*2026-12-09. `scripts/run_weight_followup.py`, run o25: `results/o25/
weight_followup/`, figure `b15_lobe_strength`. Step 5 model throughout
(PC1–10, sex, GA at birth, PMA spline; SEs clustered by family).*

**1. Training vs validation infants** (score → total weight):

| score | all (411) | training (351) | validation (60) |
|---|---|---|---|
| ADHD | −0.071 (−0.113 to −0.029) | −0.062 (−0.104 to −0.021), p = 0.003 | −0.130 (−0.271 to +0.012), one-sided p = 0.036 |
| schizophrenia | −0.086 (−0.141 to −0.030) | −0.084 (−0.141 to −0.027), p = 0.004 | −0.221 (−0.465 to +0.023), one-sided p = 0.038 |

Both pass the D27 rule (β < 0, one-sided p < 0.05 in the validation
infants). The training infants alone already show the effect. This is a
consistency check: the validation infants were part of the D26 sample. Not
an independent replication.

**2. Where is it?** Lobe strengths are highly correlated with each other
(mean r = 0.79).
- Absolute (24 tests, BH): **all 12 lobes are lower for both scores**; 11
  pass FDR. ADHD: frontal L/R, temporal L/R, occipital R, limbic R
  (β −0.06 to −0.11). Schizophrenia: frontal R, parietal L/R, temporal R,
  limbic L (−0.08 to −0.11).
- **Relative to total weight (24 tests, BH): none passes** (smallest
  q = 0.81).
- So the effect is **global**: every lobe is lower by a similar share. No
  lobe stands out beyond the overall lower weight; which lobes pass the
  absolute test is not itself evidence of a regional pattern.
- Exploratory map (all 10 D22 scores): bipolar, depression, anxiety and
  substance use are lower in most lobes too (none tested for FDR).

**3. Step 3b refit (20,000 iterations).** The final fit now converges
(relative change 4.6 × 10⁻¹⁰ at iteration 20,000). Same model (L1_q7).
First-fit results are kept in `results/o25/*_iter2000/` and
`figures/archive/o25/iter2000/`; `figures/archive/o25/` now holds the refit figures.

| | first fit (2,000, not converged) | refit (20,000, converged) |
|---|---|---|
| spread at 30 weeks (× 40-week spread) | 1.64 (1.51–1.77) | 1.64 (1.49–1.76) |
| GA at birth → axis 1 | +0.13, p_bonf = 0.048 | +0.13, p_bonf = 0.031 |
| male → axis 3 | +0.28, p_bonf = 0.005 | +0.28, p_bonf = 0.005 |
| head circumference → axis 3 | +0.27, p_bonf = 0.034 | +0.26, p_bonf = 0.042 |
| step 5 (PRS), smallest q | 0.19 | 0.35 |
| step 6 (outcomes), smallest q | 0.28 | 0.26 |

The same three step 4 tests pass; steps 5, 5b and 6 stay null. The
convergence caveat in S44 did not affect any conclusion.

---

## S46 Run nx25: networkx communicability and Anchal's covariates (D28)

*2026-12-09. `build_dense_lobes.py --measure nx_subgraph` (job 4862325),
`run_pls.py --prs-primary d22 --beh-age questionnaire` (4862326). Results:
`results/nx25/pls_nx25/`; figure `figures/archive/nx25/b13_pls`.*

**Features.** `nx.subgraph_centrality` on each infant's own 25% network
(binary; equals the diagonal of `nx.communicability`, checked on 5
sessions), logged, 12 lobes. 1,260 of 4,005 edges are zero in every
primary infant (removed; no effect on a nodal measure). Raw lobe values
fall with PMA (r −0.52 to −0.61), following the edge count (r = −0.68 with
PMA). Age model M1 (M2 −2.1, SE 3.3; M0 −30.9, SE 26.1). Age-adjusted
values vs PMA |r| ≤ 0.03; vs total weight after PMA −0.16 to −0.23 (below
the 0.3 rule; the totals sensitivity runs because edge count varies with
PMA). The D20 seven are not outliers here (min z −1.5).

**PLS (10,000 permutations and bootstraps).** Not significant.
- 10 D22 scores × lobes: LV1 p = 0.13 (q = 0.16), validation r = −0.08.
  **LV1 is a global level:** all 12 lobes have structure correlations
  0.94–0.97. Scores with the largest loadings: schizophrenia (0.66,
  BSR 2.9), anxiety (0.66, 2.7), depression (0.68), bipolar (0.58), OCD
  (0.42).
- Behaviour × lobes (sex, questionnaire age, GA at birth): LV1 p = 0.16
  (q = 0.16); LV2 p = 0.042 but not tested (gatekeeping: LV1 did not pass).
- Sensitivity: 12 scores p = 0.15; 27 p = 0.21; 48 p = 0.085; + totals
  p = 0.58; behaviour ranks p = 0.11; behaviour + totals p = 0.18
  (validation r = 0.27, p = 0.008).
- With total weight and edge count as covariates the polygenic LV1 drops
  to p = 0.58: what signal there is overlaps with the global network size
  (S44, S45).


---

## S47 Run nx25, steps 2–6 (D29, D30) — PROVISIONAL

*2026-12-29/30. networkx subgraph centrality (binary, logged, 12 lobes) on
each infant's own `perbin25_mst` network; the whole pipeline as o25. Step 6
with the D30 behaviour covariates. Results: `results/nx25/`; figures
`figures/archive/nx25/`. **Provisional:** the networks keep 25% of each infant's own
nonzero edges, so edge count varies (711–1,007) and falls with PMA
(PIPELINE.md open point 1; question sent to Anchal 2026-12-29).*

**Step 2.** K = 1, q = 7 selected (runner-up K2q6, 15.8 lower). **Caveat:**
all eight K = 1 fits converged, but the K = 2 fits with q = 1–7 did not
meet the convergence rule in at least one fold at 1,000 sweeps (o25: all 16
converged). The K = 2 scores may be underestimated, so the K choice is not
secure. The final K1q7 fit meets the rule (relative change 1.2 × 10⁻⁷);
bootstraps and permutations 1,000 / 1,000 converged.

**Step 3: one global axis.** Axis 1 holds **94.3%** of the variance (95% CI
93.5–95.0%); all 12 lobes load 0.78–0.83. It is the only axis above the
permutation null (p_fwe = 0.001; axes 2–7 p = 1.0). It correlates
**r = 0.90 with network density**. Axis 2 (3.2%, a left vs right contrast)
replicates across split-halves (median 0.996) but is below the null; with
one axis taking 94%, the share-based null cannot pass a later axis.
Lobe values fall 2.0–2.6 SD from 30 to 42 weeks.

**Step 3b.** L1_q7 selected; final fit converged (20,000 iterations,
relative change 4.5 × 10⁻¹⁰). Spread at 30 weeks = 1.27 × the 40-week
spread (1.13–1.34); o25: 1.64.

**Step 4.** The GA-at-birth positive control is **lost** (axis 1 β = +0.10,
p_bonf = 0.22). Passing: male → axis 1 (−0.30, p_bonf = 0.002); birth
weight z → axis 3 (−0.19) and head circumference → axis 3 (−0.43), both
p_bonf < 0.001. Artefact checks: unthresholded density → axis 1, β = 1.28
(p < 10⁻⁴); motion → axes 1 and 3 (p ≤ 0.015).

**Steps 5, 5b, 6.** Null. Step 5: smallest primary q = 0.37; lobes 0.42;
positive controls: volume → axes 1 and 3 nominal (p = 0.034, 0.027).
Exploratory PRS × PMA on axis 1: ADHD, autism, schizophrenia, depression
pass BH over 30 (q 0.003–0.042), not interpreted (axis 1 = density).
Step 5b: smallest q = 0.36. Step 6: smallest q = 0.16 (axes), 0.38
(lobes).

**Reading.** With a binary measure on networks whose edge count varies, the
main difference between infants is how many edges they kept: axis 1 is
density (r = 0.90). This confirms PIPELINE.md open point 1 empirically. The
regional (axes 2+) and genetic results cannot be read until the thresholding
is settled.

---

## S48 Runs fx25 (main) and fx20 (check): fixed-count networks, networkx communicability, steps 2–6 and both PLS strands (D31–D33)

*2026-12-30 to 2027-01-01. Networks: every infant keeps the same number of
strongest edges per distance bin (quota = round(p × possible edges in the
bin), two longest bins merged, 9 bins) + own maximum spanning tree;
p = 0.25 (fx25: 1,004–1,026 edges) and p = 0.20 (fx20: 812–831 edges).
Brain measure: `nx.communicability` on the binary network, each region's
mean off-diagonal row, log, mean per lobe (12). Results: `results/fx25/`,
`results/fx20/`; figures `figures/` (fx25) and `figures/fx20/`. Sweep budget
`NH_CV_NITER=5000` in steps 2–3b, `NH_SCALE_NITER=20000` for the 3b final fit.*

**Convergence (rule: relative change < 10⁻⁶).**
- Step 2: all 16 CV fits and both final fits converged at both thresholds.
- Step 3: permutations 1,000 / 1,000 and bootstraps 1,000 / 1,000.
- Step 3b, first attempt at 1,000 sweeps: the CV and bootstrap scripts still
  had a hard-coded 1,000-sweep budget (missed when D32 raised the budget for
  steps 2–3). fx25: 3 of 39 specifications did not converge; fx20: 14 of 39,
  including the selected L1_q7 and its nearest competitors, and only 257 of
  500 bootstraps. **That run was not used** (snapshots kept in
  `results/fx2*_snap_3bcv1000/`). The scripts now read `NH_CV_NITER`
  (commit d3fedba) and step 3b was rerun at 5,000 sweeps.
- Step 3b rerun: fx25 39 / 39 converged; fx20 34 / 39 (the 5 unconverged
  are all layer 2, q = 2, 3, 4, 5, 7, and are 48–495 points (2.1–11.8 SE)
  behind the selected model; at fx25, where all of layer 2 converged, the
  best layer-2 model is 44 points (3.4 SE) behind). Final fits converged
  (relative change 3.7 × 10⁻¹⁰ / 1.1 × 10⁻⁹). Bootstraps 500 / 500 and
  482 / 500.

**Step 2.** K = 1, q = 6 at both thresholds (runners-up K2q5 / K2q7).

**Step 3: one global axis.** Axis 1 holds 96.1% (fx20: 92.1%) of the
variance; all 12 lobes load ≈ 0.94–0.98. Only axis 1 beats the permutation
null (p_fwe = 0.001; others 1.0); split-half median 1.0. Axis 1 vs
age-adjusted pre-threshold density r = 0.60 / 0.57 (nx25: 0.90); vs
edge count r = 0.04 / −0.01; vs motion 0.20 / 0.17.

**Step 3b.** Selected **L1_q7** at both thresholds (spread changes with age,
quadratic curve, q = 7). We follow it (D33), so steps 4–6 and both PLS
analyses use 7 axes, while step 3 tested the step 2 model with 6. Spread at
30 weeks = 1.26 × the 40-week spread (1.13–1.33); fx20 1.29 (1.16–1.36).
Axis shape in infants < 35 vs ≥ 35 weeks does not differ from random splits
(p = 0.12–0.47). Shares of shared variance at 40 weeks (fx25): 96.1, 1.7,
0.63, 0.48, 0.23, 0.21, 0.16%. Model lobe z-scores vs the direct D24 ones:
r = 0.985–0.99 per lobe (open point 3).

**Axis stability (`scripts/check_axis_stability.py`; saved bootstrap fits, no
refitting; `scale/axis_stability.json`).** |cosine| between each original axis
and the same-rank bootstrap axis:

| axis | fx25 median (2.5%) | fx25 share > 0.9 | fx20 median (2.5%) | fx20 share > 0.9 |
|---|---|---|---|---|
| 1 | 1.00 (1.00) | 100% | 1.00 (1.00) | 100% |
| 2 | 1.00 (0.99) | 100% | 1.00 (1.00) | 100% |
| 3 | 0.99 (0.92) | 98% | 0.99 (0.88) | 97% |
| 4 | 0.99 (0.93) | 98% | 0.99 (0.87) | 97% |
| 5 | 0.92 (0.18) | 56% | 0.74 (0.05) | 27% |
| 6 | 0.90 (0.18) | 50% | 0.74 (0.05) | 26% |
| 7 | 0.80 (0.07) | 31% | 0.94 (0.67) | 74% |

Axis 4 is the best match at rank 4 in 100% / 99.6% of resamples; infants'
axis 4 scores correlate median r = 0.99 with the original (2.5th percentile
0.91 / 0.85). Axes 5 and 6 have near-equal variance and swap or mix between
resamples: **not interpretable one by one.** Axis 4 loadings whose 95%
interval excludes 0 (same at both thresholds): occipital L/R + (0.10–0.16),
temporal + (0.05–0.06; left borderline at fx20), parietal L/R − (−0.08 to
−0.15), subcortical − (−0.03 to −0.06); frontal and limbic ≈ 0. A posterior
contrast, occipital/temporal vs parietal, relative to the global level.

**Step 4 (n = 663).**
- Lobes (BH 72): GA at birth → higher communicability in 10 of 12 lobes
  (β ≈ +0.09 SD per week; fx20: 3 of 12); preterm → lower in 11 (fx20: 9);
  male → lower in 12 (both). **The GA positive control is back at the lobe
  level** (lost in w25 and nx25), weaker at 20%.
- Axes 1–3 (Bonferroni 18): axis 3 ~ birth-weight z (β −0.18 / −0.19) and
  head circumference (−0.42 / −0.45), p_bonf < 0.001. fx20 only: axis 3 ~ GA
  (+0.15, p_bonf = 0.005) and axis 1 ~ male (−0.24, p_bonf = 0.048). GA → axis 1
  nominal at both (p = 0.010 / 0.025). All passing tests hold in training
  only, without < 32 weeks, with motion and with constant spread.
- **Artefact check: axis 1 ~ pre-threshold density β = 0.80 / 0.75
  (p < 10⁻³¹), every lobe ≈ 0.72–0.76**; motion β = 0.24 / 0.21. Fixing the
  edge count removed the edge-count effect but the global level still tracks
  how dense the infant's raw connectome was.
- Axes 4–7 (`scripts/check_axes4to7_covariates.py`, not part of step 4's
  families): axis 4 ~ motion β = −0.08 / −0.10 (p = 0.04 / 0.01), ~ density
  +0.19 / +0.11 (p = 0.002 / 0.06), ~ birth-weight z −0.09 (p = 0.02);
  r with PMA −0.03. No large artefact load on axis 4.

**Step 5 (n = 411).** No primary result: smallest q = 0.32 (fx20: 0.09);
lobes 0.99 / 0.67. Positive controls (volume, FA, ICVF PRS) all p > 0.1.
**Exploratory PRS × PMA (BH 30) passes at both thresholds:** on axis 1,
ADHD (β = 0.23, q = 0.018 / 0.016), anxiety (0.23, q = 0.031 / 0.016),
autism (0.19, q = 0.045 / 0.016); fx25 also autism on axis 3 (q = 0.045);
fx20 also schizophrenia (q = 0.041) and depression (q = 0.044). Higher PRS
goes with a steeper age change of the global axis. Pre-specified as
exploratory and flagged (plan section 5); supplementary only. Step 5b:
smallest q = 0.41 / 0.30.

**Step 6 (n = 518 CBCL, 516 ECBQ).** Nothing passes: smallest q = 0.33 /
0.43 (axes), 0.20 / 0.28 (lobes; withdrawn ~ right limbic, frontal,
parietal, β ≈ 0.13).

**Total connection weight (log sum of FBC weights of the fixed-count
network; edge count now constant, so this is mean edge weight).** D26 holds:
ADHD PRS β = −0.071 (q = 0.018; fx20 −0.070, q = 0.021), schizophrenia
−0.086 (q = 0.026; −0.084, 0.030). Holds with head circumference
(ADHD −0.074, p = 0.0007) or birth weight added. fx25 training: ADHD −0.063,
schizophrenia −0.085; validation (n = 60): −0.13 and −0.23, one-sided
p = 0.034 and 0.036. All 12 lobes negative for both scores; ADHD passes in
6 lobes (fx20: 6), schizophrenia in 5 (fx20: 4); no lobe
stands out relative to the global level (smallest q = 0.78 / 0.98).

**PLS (10,000 family permutations and bootstraps; BH over the two LV1 within
each strand; n = 411 genes, 515 behaviour).**

| strand | block | fx25 LV1 p (q) | fx20 LV1 p (q) | held-out r (p) |
|---|---|---|---|---|
| 2 lobes | 10 PRS | 0.68 (0.68) | 0.35 (0.35) | — |
| 2 lobes | 10 behaviour | **0.022 (0.043)** | 0.051 (0.10) | 0.19 (0.042) / 0.14 (0.11) |
| 3 axes | 10 PRS | 0.39 (0.39) | 0.41 (0.41) | — |
| 3 axes | 10 behaviour | **0.0009 (0.0018)** | **0.0003 (0.0006)** | 0.20 (0.042) / 0.18 (0.048) |
| check: direct lobes (D24) | behaviour | 0.037 (0.073) | 0.063 (0.13) | — |

- **Strand 2, behaviour:** LV1 is the global level (all 12 lobes BSR 8–25,
  structure r ≈ 0.97–0.99). Behaviour side: only withdrawn is reliable
  (BSR 4.1; surgency and negative affect ≈ 2.1). Higher global
  communicability ↔ more withdrawn. Passes at 25% only; given axis 1 ~
  density (β = 0.8), not read as a regional finding.
- **Strand 3, behaviour:** LV1 carries 69% / 67% of the cross-covariance.
  Brain side: **axis 4** (BSR 4.7 / 6.7, structure r = 0.69 / 0.83); axis 1
  −2.3 at fx25 only. Behaviour side: withdrawn (−5.6 / −6.0), attention
  problems (−5.6 / −5.4), anxious-depressed (−4.4 / −4.9), negative affect
  (−3.5 / −3.1), emotionally reactive (−3.4 / −3.8), aggressive (−2.3 / −3.5),
  sleep (−2.3 / −2.9); surgency and effortful control ≈ 0. **Higher axis 4 ↔
  fewer emotional and behavioural problems at 18 months.** Axes 5–6 get
  small weights, so their instability does not carry the result.

**Reading.**
1. Fixed-count networks did what they were meant to: axis 1 no longer
   follows edge count, and the GA positive control returns at lobe level.
   The global level still follows pre-threshold density (β ≈ 0.8), so the
   global axis and the strand 2 PLS mix biology with raw-connectome density.
2. The one new, threshold-robust result is strand 3: a small but stable
   posterior axis (axis 4; 0.5–0.75% of shared variance) that predicts
   broad emotional and behavioural problems at 18 months, in held-out
   infants too. It did not pass the step 3 permutation test; that
   share-based null is conservative for small axes after one axis takes
   > 90% (as noted in S47), so the claim is "reproducible and linked to
   behaviour", not "larger than chance by variance alone".
3. Polygenic scores do not map onto lobes or axes (both strands null). The
   ADHD / schizophrenia → lower total weight result (D26) survives the
   change of network and threshold.

---

## S49 Robustness of strand 3, and why step 3's test cannot see axis 4

*2027-01-01. `run_pls.py --confounds-only` (job 4882756; outputs
`pls*/confounds_summary.json`), `scripts/sim_minor_axis_test.py` (4882764;
`scale/minor_axis_test.json`), figure `b18_axis4` (`scripts/fig_axis4.py`).*

**PLS with extra covariates** (residualised from both blocks; 10,000
permutations and bootstraps). These re-run the two primary analyses of each
strand as sensitivity checks; they are not new tests and are not corrected
as a family. The largest axes p-value would still pass Bonferroni over the
four axes × behaviour rows (0.003 × 4 = 0.012).

| analysis | + motion, density: fx25 / fx20 p (held-out r) | + mother's education too: fx25 / fx20 p (held-out r) |
|---|---|---|
| axes × behaviour (n = 511 / 495) | 0.003 (0.21) / 0.001 (0.20) | 0.002 (0.20) / 0.001 (0.18) |
| lobes × behaviour | 0.083 (0.27) / 0.21 (0.21) | 0.089 (0.26) / 0.20 (0.24) |
| axes × PRS (n = 408 / 400) | 0.54 / 0.67 | 0.61 / 0.63 |
| lobes × PRS | 0.59 / 0.44 | 0.61 / 0.51 |

Axis 4 stays the only reliable axis (BSR 4.8 / 6.6; with mother's
education 4.1 / 5.4). Earlier sensitivity runs (S48 outputs): ranks
p = 0.001 / 0.0002 (held-out r = 0.23 / 0.24); + total weight and edge count
p = 0.0009 / 0.0002. **The axes × behaviour result survives every
adjustment available; the lobes × behaviour result (strand 2) does not
survive motion and density** (it was the global level, which tracks
density, S48).

**Step 3's permutation test and small axes.** Step 3 (Horn's parallel
analysis) compares each axis's share of the total variance with the shares
from lobe-shuffled data, where no axis dominates (null 95th percentile
≈ 0.09–0.11 at every rank). After axis 1 takes 92–96%, a later axis's share
is < 0.05 even when real. Simulation: data from the step 3b covariance at
40 weeks (C40; n = 561; 500 datasets per scenario), tested on the sample
covariance (its shares equal the model's to 3 decimals on the real data).

| test | A: axis 4 real (C40) — passes axis 4 | B: only 3 axes — passes axis 4 (false positive) |
|---|---|---|
| parallel analysis (step 3), p_fwe or p_rank | 0% (fx25), 0% (fx20) | 0% |
| sequential factor-analysis test | 100%, 100% | 0%, 0% |

The sequential test (revised parallel analysis; Green et al. 2012): for
rank k the null is a maximum-likelihood factor analysis with k − 1 factors
fitted to the data, 200 Gaussian datasets from it; p = share of null
k-th eigenvalues ≥ the observed one. **A first version was wrong:** it built
the null from the top k − 1 eigen-components plus the leftover diagonal,
which spreads the leftover variance over all 12 directions, makes the null
too small, and "found" axis 4 in 100% of scenario-B datasets. Caught by
scenario B before use; replaced by the factor-analysis null.

**On the real data** (training infants, 1,000 null datasets): sequential
p for axes 1–7 = 0.001, 0.001, 0.001, **0.001**, 0.017, 0.002, 0.67 (fx25);
0.001, 0.001, 0.001, **0.001**, 0.008, 0.001, 0.26 (fx20). It retains **6
axes**, as step 2 did (q = 6); step 3b's q = 7 keeps one axis this test does
not support. **Axis 4 is larger than expected if only axes 1–3 existed.**
Caveat: the null assumes Gaussian residuals.

**Reading.** Axis 4 failing step 3 says nothing about whether it is real:
that test cannot pass any axis after one takes > 90%. A test suited to the
question retains axis 4 at both thresholds, with a controlled false-positive
rate in simulation. Together with its bootstrap stability (S48) and its
behaviour link surviving all covariates, axis 4 is a real, small dimension
of variation.

---

## S50 Is axis 4 a maturational pattern? (three brain checks)

*2027-01-01. `scripts/axis4_maturation.py` (job 4882772); outputs
`scale/axis4_maturation.json`, `scale/axis4_regions.csv`; figure
`b19_axis4_maturation` (fx25 top level, fx20 in `figures/fx20/`).*

Question (Natalia): axis 4 is occipital/temporal vs parietal, and occipital
cortex matures early. Is axis 4 an "ahead for age" pattern, and does it
support early small differences diverging over development?

**1. Ahead for age? No; if anything slightly the reverse, and weak.**
From the model's mean trajectory, the direction in which the 12 lobes move
with PMA, after removing the global (axis 1) part, was compared with each
axis (cosine; mean over the training infants' ages; 95% intervals from the
500 / 482 bootstrap fits). Axis 4: cos = **−0.30** (−0.46 to −0.02; fx20
−0.26, −0.42 to 0.00). A random direction gives |cos| ≈ 0.30, and the value
changes with age (+0.2 at 32 weeks, −0.5 at 40, −0.2 at 44). Axes 2, 3 and 5
align more (+0.36 to +0.42). So infants high on axis 4 do not look older
than their PMA; the small negative value would mean slightly younger.
(The global share of the age change differs by threshold: 19% at fx25, 76%
at fx20; the average regional value barely changes with PMA at fx25.)

**2. Region map: a visual-cortex vs parietal contrast.** Each region's
age-adjusted log communicability regressed on all 7 axis positions (n = 742;
SEs clustered by family; BH over 90). **44 / 47 of 90 regions pass FDR**
(16 positive, 28 / 31 negative).
- Positive, at both thresholds: inferior occipital L, cuneus L/R, calcarine
  L/R, lingual L/R, fusiform R (visual cortex; coefficients 0.09–0.19).
- Negative: inferior parietal L/R, supramarginal L/R, angular L,
  **postcentral L/R** (−0.11 to −0.21), olfactory.
- Yeo networks (adult atlas, a coarse guide in neonates): visual mean +0.09 /
  +0.10; every other network negative, **including somatomotor (−0.035 /
  −0.047)**. Primary (visual + somatomotor) vs association: p = 0.002 /
  0.008, but that is carried by visual alone; primary somatosensory cortex
  (postcentral), which also matures early, is on the negative side.
- Vs each region's own age change relative to the mean: ρ = −0.17 (naive
  p = 0.10) / −0.22 (0.037), in the same direction as check 1 (the
  visual regions change less with age than the rest). No spatial null for
  AAL90; descriptive only.
The lobes define the axes, so the map is not independent of the lobe
loadings; what it adds is that within the occipital lobe all visual regions
carry the pattern, and within the parietal lobe it is the inferior parietal /
supramarginal / angular and postcentral regions.

**3. Spread with age: axis 4 converges, like everything else.** SD of the
unscaled axis 4 scores (training infants; unit variance at 40 weeks) in PMA
bins < 33, 33–35, 35–37, 37–39, 39–41, ≥ 41 (n = 32, 31, 55, 61, 150, 232):
1.54, 1.03, 0.82, 1.05, 0.92, 1.04 (fx25; fx20 1.67 … 0.98). Trend
log(score²) ~ PMA: SD at 30 weeks = 1.20 × the 40-week SD (p = 0.11; fx20
1.30, p = 0.036), close to the model's shared curve (1.26 / 1.29). After
rescaling by that curve, no trend (p = 0.94 / 0.80): axis 4's spread follows
the shared curve, as the cross-validation (L1 over L2, S48) implied. The
larger spread comes from the infants scanned before 33 weeks.

**Reading.**
1. Axis 4 is best described as **visual cortex vs inferior parietal and
   somatosensory cortex**, relative to the infant's global level. It is not
   an "early-maturing vs late-maturing" axis: somatosensory cortex matures
   early but sits on the negative side.
2. It is not an "ahead for age" pattern. If anything it leans the other
   way, but the alignment is at the level of a random direction.
3. Over 29–45 weeks infants **converge** on axis 4 (as on every axis).
   These data give no sign of divergence in the brain during the newborn
   period, so the cascade idea (early small differences that amplify) can
   only be tested with later brain or behaviour data.
