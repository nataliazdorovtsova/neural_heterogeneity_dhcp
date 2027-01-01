"""PLS correlation between the 12 lobe communicability values and (1) polygenic
scores, (2) 18-month behaviour (Duncan, 2026-11-19). model/pls.py has the
method.

    NH_RUN=bin10_no7 python scripts/run_pls.py [--positions positions_scaled.csv]
                                               [--n-perm 10000] [--n-boot 10000]

Brain block (--brain):
  lobes  the 12 age-adjusted lobe z-scores of a positions file:
         positions_scaled.csv, written by the mixture model (step 3b; bin10,
         D21; from D33 on the main lobe PLS) or positions_<tag>.csv from
         scripts/build_dense_lobes.py (direct age adjustment, D24; now a check).
  axes   (D33) each infant's positions on all the axes of the step 3b model
         (axis1 ... axisQ of positions_scaled.csv).
Output: results/<run>/pls/ (lobes) or pls_axes/ (axes) for positions_scaled.csv,
else pls_<tag>/.

PLS 1, polygenic scores (n = 411, EUR ancestry, D9):
  prs_d22        main with --prs-primary d22 (D25; run o25 and the w25
                 re-analysis): the 10 pre-specified scores of D22 (the
                 primary family of step 5, first 10 rows of figure b11).
                 prs_condition is then a sensitivity analysis.
  prs_condition  main by default (D24): one score per condition (12; Natalia, 2026-11-19).
                 The 27 psychiatric / neurodevelopmental scores cover 12
                 conditions; several have near-copies (ADHD r = 0.94, eight
                 autism variants) that PLS would over-weight. Per condition:
                 the overall-diagnosis score, as chosen in D22 where D22 has
                 one; otherwise the only score.
  prs_psych      the 27 psychiatric / neurodevelopmental scores (sensitivity)
  prs_all48      all 48 scores (sensitivity)
  Both blocks are residualised on PC1-10, sex, GA at birth, rcs(PMA at scan).
PLS 2, behaviour: the 7 CBCL syndrome t-scores + 3 ECBQ scales, infants with
  all 10. Both blocks residualised on sex, GA at birth, rcs(PMA at scan), age
  at CBCL and at ECBQ; with --beh-age questionnaire (D28) without PMA at scan. behaviour_rank: the same with each behaviour scale
  rank-transformed first (CBCL floor at 50).

*_totals (when results/<run>/network_totals.csv exists): the primary
analyses with total edge weight and edge count as extra covariates
(sensitivity, D24 addendum 2).

--confounds-only (S49, sensitivity; writes confounds_summary.json and nothing
else): the two primary analyses again with extra covariates residualised from
both blocks:
  *_artefacts   + log motion and pre-threshold density
  *_confounds   + log motion, pre-threshold density and mother's age at
                leaving full-time education (the only socioeconomic proxy in
                the dHCP release; infants without it dropped).

Primary family (D24 addendum 2): prs_condition (or prs_d22, D25) and behaviour. BH FDR over
their two LV1 p-values; later LVs tested in order only where LV1 passes.
The other analyses are sensitivity analyses.

Each analysis: 10,000 family-block permutations, 10,000 family bootstraps
(Procrustes-aligned), and a train -> validation replication (saliences from
the training infants, latent correlation in the validation infants,
10,000 permutations). Residualisation is done within each sample used.

Summary statistics only. Writes results/<run>/pls/.
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy import stats

import paths
from model import pls as P
from scripts.run_bin10_step4 import LOBES, rcs
from scripts.run_bin10_step5 import load as load_prs, NEURO, BRAIN, PRIMARY as D22
from scripts.run_bin10_step6 import load as load_behaviour, CBCL, ECBQ

OUT = paths.RESULTS / "pls"
PER_CONDITION = ["adhd2022", "asd2019", "an2019", "anx2024", "bip2024_noUKBB", "insomnia2017",
                 "mdd2025_noUKBB", "ocd2024", "panic2019", "ptsd2019", "scz2022", "sud2023"]


def residualise(A, C):
    A = np.asarray(A, float)
    return A - C @ np.linalg.lstsq(C, A, rcond=None)[0]


def prs_covariates(d):
    return np.column_stack([np.ones(len(d)), d[[f"PC{i}" for i in range(1, 11)]].values, d.male, d.ga_birth,
                            rcs(d.scan_age.values)])


def behaviour_covariates(d):
    if BEH_QUESTIONNAIRE_AGE_ONLY:      # D28: sex, questionnaire age, GA at birth (no PMA at scan)
        return np.column_stack([np.ones(len(d)), d.male, d.ga_birth, d.age_cbcl_clean, d.age_ecbq_clean])
    return np.column_stack([np.ones(len(d)), d.male, d.ga_birth, rcs(d.scan_age.values), d.age_cbcl_clean,
                            d.age_ecbq_clean])


BEH_QUESTIONNAIRE_AGE_ONLY = False


def with_totals(covfun):
    """Sensitivity (D24 addendum 2): + total edge weight and number of non-zero
    edges of the infant's network (results/<run>/network_totals.csv)."""
    return lambda d: np.column_stack([covfun(d), d.total_weight, d.n_edges])


CONFOUNDS = {"artefacts": ["log_motion", "density_unthresh"],
             "confounds": ["log_motion", "density_unthresh", "mother_education"]}


def with_extra(covfun, cols):
    """Sensitivity (S49): covfun's covariates + the given columns."""
    return lambda d: np.column_stack([covfun(d)] + [d[c].values.astype(float) for c in cols])


def add_totals(d):
    f = paths.RESULTS / "network_totals.csv"
    if not f.exists():
        return d, False
    t = pd.read_csv(f)[["session", "total_weight", "n_edges"]]
    d = d.merge(t, on="session", how="left")
    assert d.total_weight.notna().all()
    return d, True


BRAIN_BLOCK = "lobes"    # --brain: "lobes" or "axes" (D33)
BRAIN_COLS = LOBES


def run_one(name, d, ycols, covfun, rank, n_perm, n_boot):
    def blocks(sub):
        C = covfun(sub)
        Y = sub[ycols].values.astype(float)
        if rank:
            Y = np.apply_along_axis(stats.rankdata, 0, Y)
        return residualise(sub[BRAIN_COLS].values, C), residualise(Y, C)

    X, Y = blocks(d)
    r = P.pls(X, Y, d.family.values, n_perm=n_perm, n_boot=n_boot)
    tr, te = d[d.split == "train"], d[d.split != "train"]
    Xtr, Ytr = blocks(tr)
    Xte, Yte = blocks(te)
    rep = P.replicate(Xtr, Ytr, Xte, Yte, te.family.values, n_perm=n_perm)

    L = len(r["s"])
    lv = pd.DataFrame(dict(lv=np.arange(1, L + 1), singular_value=r["s"], cov_share=r["cov_share"],
                           p_perm=r["p_perm"], s_null_95=r["s_perm_95"], r_validation=rep["r"],
                           p_validation=rep["p"]))
    rows = []
    for block, names, U, bsr, rs, ci in ((BRAIN_BLOCK, BRAIN_COLS, r["U"], r["bsr_x"], r["rx"], r["rx_ci"]),
                                          ("y", ycols, r["V"], r["bsr_y"], r["ry"], r["ry_ci"])):
        for i, v in enumerate(names):
            for l in range(min(L, 3)):
                rows.append(dict(block=block, variable=v, lv=l + 1, salience=U[i, l], bsr=bsr[i, l],
                                 r_structure=rs[i, l], r_lo=ci[0, i, l], r_hi=ci[1, i, l]))
    sal = pd.DataFrame(rows)
    lv.to_csv(OUT / f"{name}_lvs.csv", index=False)
    sal.to_csv(OUT / f"{name}_saliences.csv", index=False)
    lv1 = sal[sal.lv == 1]
    stable = lv1[lv1.bsr.abs() >= 2.58].sort_values("bsr", key=np.abs, ascending=False)
    return dict(name=name, n=r["n"], n_train=len(tr), n_validation=len(te), n_y=len(ycols),
                lvs=lv.head(5).round(4).to_dict("records"),
                n_lv_p05=int((r["p_perm"] < 0.05).sum()),
                lv1_stable_bsr258=stable[["block", "variable", "bsr", "r_structure"]].round(3).to_dict("records"))


PRIMARY_PLS = ("prs_condition", "behaviour")   # D24; ("prs_d22", "behaviour") with --prs-primary d22 (D25)


def primary_family(out, alpha=0.05):
    """D24 addendum 2: BH FDR over the two primary LV1 p-values; within an
    analysis whose LV1 passes, LV2, LV3, ... are tested in order at alpha and
    the sequence stops at the first LV with p >= alpha."""
    res = {a["name"]: a for a in out if a["name"] in PRIMARY_PLS}
    p1 = np.array([res[n]["lvs"][0]["p_perm"] for n in PRIMARY_PLS])
    order = np.argsort(p1)
    q = np.empty(2)
    q[order[1]] = p1[order[1]]
    q[order[0]] = min(p1[order[0]] * 2, q[order[1]])
    fam = {}
    for n, qi in zip(PRIMARY_PLS, q):
        sig = []
        if qi < alpha:
            sig = [1]
            for lv in res[n]["lvs"][1:]:
                if lv["p_perm"] >= alpha:
                    break
                sig.append(lv["lv"])
        fam[n] = dict(lv1_p=float(p1[PRIMARY_PLS.index(n)]), lv1_q_bh=float(qi), significant_lvs=sig)
    return fam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positions", default="positions_scaled.csv")
    ap.add_argument("--n-perm", type=int, default=10_000)
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--prs-primary", choices=("condition12", "d22"), default="condition12",
                    help="primary polygenic block: 12 scores, one per condition (D24), or the 10 D22 scores (D25)")
    ap.add_argument("--out", help="output folder name under results/<run>/ (default: from --positions)")
    ap.add_argument("--beh-age", choices=("scan_and_questionnaire", "questionnaire"), default="scan_and_questionnaire",
                    help="age covariates of the behaviour PLS: + PMA spline (D24) or questionnaire age only (D28)")
    ap.add_argument("--brain", choices=("lobes", "axes"), default="lobes",
                    help="brain block: the 12 lobe z-scores, or the axis positions of the step 3b model (D33)")
    ap.add_argument("--confounds-only", action="store_true",
                    help="S49: only the primary analyses + motion, density [, mother's education]")
    a = ap.parse_args()
    global OUT, PRIMARY_PLS, BEH_QUESTIONNAIRE_AGE_ONLY, BRAIN_BLOCK, BRAIN_COLS
    BRAIN_BLOCK = a.brain
    if BRAIN_BLOCK == "axes":
        assert a.positions == "positions_scaled.csv", "axis positions come from the mixture model (step 3b)"
        head = pd.read_csv(paths.RESULTS / a.positions, nrows=1).columns
        BRAIN_COLS = sorted([c for c in head if c.startswith("axis")], key=lambda c: int(c[4:]))
        assert BRAIN_COLS == [f"axis{i}" for i in range(1, len(BRAIN_COLS) + 1)] and BRAIN_COLS
    BEH_QUESTIONNAIRE_AGE_ONLY = a.beh_age == "questionnaire"
    if a.out:
        OUT = paths.RESULTS / a.out
    elif a.positions == "positions_scaled.csv" and BRAIN_BLOCK == "axes":
        OUT = paths.RESULTS / "pls_axes"
    elif a.positions != "positions_scaled.csv":
        OUT = paths.RESULTS / ("pls_" + a.positions.removeprefix("positions_").removesuffix(".csv"))
    OUT.mkdir(parents=True, exist_ok=True)
    prs_main = "prs_d22" if a.prs_primary == "d22" else "prs_condition"
    PRIMARY_PLS = (prs_main, "behaviour")

    d, scores = load_prs(a.positions)
    psych = [s for s in scores if s not in NEURO + BRAIN]
    assert set(PER_CONDITION) <= set(psych) and len(psych) == 27
    assert len(D22) == 10 and set(D22) <= set(psych)
    main_cols = D22 if prs_main == "prs_d22" else PER_CONDITION
    if a.confounds_only:
        b = load_behaviour(a.positions)
        b = b.dropna(subset=CBCL + ECBQ + BRAIN_COLS + ["age_cbcl_clean", "age_ecbq_clean", "ga_birth", "scan_age"])
        out = []
        for key, cols in CONFOUNDS.items():
            out.append(run_one(f"{prs_main}_{key}", d.dropna(subset=cols).reset_index(drop=True), main_cols,
                               with_extra(prs_covariates, cols), False, a.n_perm, a.n_boot))
            out.append(run_one(f"behaviour_{key}", b.dropna(subset=cols).reset_index(drop=True), CBCL + ECBQ,
                               with_extra(behaviour_covariates, cols), False, a.n_perm, a.n_boot))
        summ = dict(run=paths.RUN, positions=a.positions, brain=BRAIN_BLOCK, n_perm=a.n_perm, n_boot=a.n_boot,
                    confounds=CONFOUNDS, analyses=out)
        (OUT / "confounds_summary.json").write_text(json.dumps(summ, indent=2, default=float))
        print(json.dumps(summ, indent=1, default=float))
        return
    out = [run_one(prs_main, d, main_cols, prs_covariates, False, a.n_perm, a.n_boot)]
    if prs_main == "prs_d22":
        out.append(run_one("prs_condition", d, PER_CONDITION, prs_covariates, False, a.n_perm, a.n_boot))
    out += [run_one("prs_psych", d, psych, prs_covariates, False, a.n_perm, a.n_boot),
            run_one("prs_all48", d, scores, prs_covariates, False, a.n_perm, a.n_boot)]
    d, totals = add_totals(d)
    if totals:
        out.append(run_one(f"{prs_main}_totals", d, main_cols, with_totals(prs_covariates), False,
                           a.n_perm, a.n_boot))

    b = load_behaviour(a.positions)
    b = b.dropna(subset=CBCL + ECBQ + BRAIN_COLS + ["age_cbcl_clean", "age_ecbq_clean", "ga_birth", "scan_age"])
    b = b.reset_index(drop=True)
    for name, rank in (("behaviour", False), ("behaviour_rank", True)):
        out.append(run_one(name, b, CBCL + ECBQ, behaviour_covariates, rank, a.n_perm, a.n_boot))
    b, totals = add_totals(b)
    if totals:
        out.append(run_one("behaviour_totals", b, CBCL + ECBQ, with_totals(behaviour_covariates), False,
                           a.n_perm, a.n_boot))

    summ = dict(run=paths.RUN, positions=a.positions, brain=BRAIN_BLOCK, brain_cols=BRAIN_COLS, n_perm=a.n_perm, n_boot=a.n_boot,
                prs_primary=a.prs_primary, beh_age=a.beh_age, primary_analyses=list(PRIMARY_PLS), psych_scores=psych, analyses=out, primary=primary_family(out))
    (OUT / "pls_summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
