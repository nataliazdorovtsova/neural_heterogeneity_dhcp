"""Genetic check and total connection weight (DECISIONS D26).

    NH_RUN=o25 python scripts/run_global_weight.py

Part 1, can the genetic data detect anything?
  primary   `volume` score -> head circumference at scan (one test)
  secondary `volume`, `ICVF`, `FA` -> total connection weight (BH over 3)
  explor.   the 15 brain-structure scores -> both outcomes
Part 2, total connection weight = log(sum of edge weights) of the infant's
own network (results/<run>/network_totals.csv):
  checks    GA at birth, birth weight z, head circumference, sex -> weight
            (step 4 model)
  primary   the 10 D22 scores -> weight (step 5 model) and weight -> the 10
            behaviour scales (step 6 model): one family of 20, BH FDR
  sens.     + log motion; + edge count; unthresholded total weight;
            partial Spearman for behaviour
  post hoc  (D26 addendum, added after the results were seen) the 10 D22
            scores -> weight + head circumference; + birth weight z; and the
            effect in SDs of age-adjusted weight (beta / sqrt(1 - R2 of
            weight on the covariates), = the partial correlation scale)
Age enters every model through the PMA spline (or PMA, step 6 model).
Summary statistics only. Writes results/<run>/global_weight/ and figure
b14_global_weight.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import paths
import figstyle as fs
from scripts.run_bin10_step4 import fit_one, bh
from scripts.run_bin10_step5 import load as load_prs, fit as fit_prs, PRIMARY as D22, BRAIN, NAMES
from scripts.run_bin10_step6 import load as load_behaviour, fit as fit_beh, CBCL, ECBQ, LABEL as BEH_LABEL
import scripts.run_bin10_step6 as _step6
# Total weight is not age-adjusted (r = 0.90 with PMA), so the behaviour tests keep PMA at scan
# as the brain-side age adjustment (D26 as run; D30 dropped PMA only for age-adjusted positions).
_step6.WITH_SCAN_AGE = True

OUT = paths.RESULTS / "global_weight"
W = "log_total_weight"
BRAIN_CHECK = ["volume", "ICVF", "FA"]


def add_weight(d):
    for f, col, n_col in (("network_totals.csv", W, "n_edges"),
                          ("network_totals_unthresholded.csv", W + "_unthr", None)):
        t = pd.read_csv(paths.RESULTS / f)
        t[col] = np.log(t.total_weight)
        keep = ["session", col] + ([n_col] if n_col else [])
        d = d.merge(t[keep], on="session", how="left")
        assert d[col].notna().all(), f
    return d


def prs_fit(d, y, s, extra=()):
    """step 5 model (+ extra covariates entered as extra PCs-like columns)."""
    if not extra:
        return fit_prs(d, y, s)
    e = d.copy()
    for i, c in enumerate(extra):          # fit_prs adds PC1..PCn; append extras as further columns
        e[f"PC{11 + i}"] = e[c]
    return fit_prs(e, y, s, n_pc=10 + len(extra))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    # ---------------------------------------------------------- polygenic arm
    d, scores = load_prs("positions_scaled.csv")
    d = add_weight(d)
    assert set(D22 + BRAIN) <= set(scores)
    for s in BRAIN:
        for y in ("head_circumference", W):
            fam = ("p1_primary" if (s, y) == ("volume", "head_circumference") else
                   "p1_secondary" if s in BRAIN_CHECK and y == W else "p1_exploratory")
            rows.append(dict(part=1, family=fam, set="main", x=s, y=y, **prs_fit(d, y, s)))
    for s in D22:
        rows.append(dict(part=2, family="p2_primary", set="main", x=s, y=W, **prs_fit(d, W, s)))
        rows.append(dict(part=2, family="sens", set="+motion", x=s, y=W, **prs_fit(d, W, s, ("log_motion",))))
        rows.append(dict(part=2, family="sens", set="+edges", x=s, y=W, **prs_fit(d, W, s, ("n_edges",))))
        rows.append(dict(part=2, family="sens", set="unthresholded", x=s, y=W + "_unthr",
                         **prs_fit(d, W + "_unthr", s)))
        for name, extra in (("posthoc_+head", ("head_circumference",)), ("posthoc_+bw", ("birth_weight_z",))):
            rows.append(dict(part=2, family="posthoc", set=name, x=s, y=W, **prs_fit(d, W, s, extra)))
    n_prs = int(d[D22].notna().all(1).sum())
    # SD of total weight left after the step 5 covariates, as a share of its raw SD
    from scripts.run_bin10_step4 import rcs
    C = np.column_stack([np.ones(len(d)), d.male, d.ga_birth, rcs(d.scan_age.values),
                         d[[f"PC{i}" for i in range(1, 11)]].values])
    y = (d[W] - d[W].mean()) / d[W].std(ddof=1)
    res = y - C @ np.linalg.lstsq(C, y.values, rcond=None)[0]
    resid_sd = float(res.std(ddof=1))

    # ------------------------------------------------------------- behaviour
    b = add_weight(load_behaviour("positions_scaled.csv"))
    for o in CBCL + ECBQ:
        r = fit_beh(b, o, W)
        rows.append(dict(part=2, family="p2_primary", set="main", x=W, y=o,
                         **{k: r[k] for k in ("beta", "lo", "hi", "t", "p", "n")}))
        rows.append(dict(part=2, family="sens", set="spearman", x=W, y=o, beta=r["rho"], p=r["p_rank"], n=r["n"]))
        for name, extra in (("+motion", ("log_motion",)), ("+edges", ("n_edges",))):
            r = fit_beh(b, o, W, extra)
            rows.append(dict(part=2, family="sens", set=name, x=W, y=o,
                             **{k: r[k] for k in ("beta", "lo", "hi", "t", "p", "n")}))
        r = fit_beh(b, o, W + "_unthr")
        rows.append(dict(part=2, family="sens", set="unthresholded", x=W + "_unthr", y=o,
                         **{k: r[k] for k in ("beta", "lo", "hi", "t", "p", "n")}))

    # ---------------------------------------------- checks (step 4 model)
    for pred in ("ga_birth", "birth_weight_z", "head_circumference", "male", "log_motion"):
        rows.append(dict(part=2, family="checks", set="main", x=pred, y=W, **fit_one(b, W, pred)))

    r = pd.DataFrame(rows)
    r["q"] = np.nan
    for fam in ("p1_secondary", "p2_primary"):
        m = (r.family == fam) & (r.set == "main")
        r.loc[m, "q"] = bh(r.loc[m, "p"].values)
    r.to_csv(OUT / "results.csv", index=False)

    def pick(**kw):
        m = np.ones(len(r), bool)
        for k, v in kw.items():
            m &= r[k] == v
        return r[m]

    prim1 = pick(family="p1_primary").iloc[0]
    p2 = pick(family="p2_primary")
    summ = dict(run=paths.RUN, n_prs=n_prs, n_behaviour=int(b[W].notna().sum()),
                r_weight_pma=float(np.corrcoef(b[W], b.scan_age)[0, 1]),
                resid_sd_share=resid_sd,
                p2_prs_beta_in_adjusted_sd={x: round(float(v) / resid_sd, 3) for x, v in
                                            zip(pick(family="p2_primary", y=W).x, pick(family="p2_primary", y=W).beta)},
                posthoc=pick(family="posthoc")[["set", "x", "beta", "lo", "hi", "p", "n"]].round(4).to_dict("records"),
                part1_primary=prim1[["x", "y", "beta", "lo", "hi", "p", "n"]].to_dict(),
                part1_secondary=pick(family="p1_secondary")[["x", "y", "beta", "lo", "hi", "p", "q", "n"]]
                .round(4).to_dict("records"),
                part1_exploratory_p05=pick(family="p1_exploratory").query("p < 0.05")[["x", "y", "beta", "p"]]
                .round(4).to_dict("records"),
                checks=pick(family="checks")[["x", "beta", "lo", "hi", "p", "n"]].round(4).to_dict("records"),
                part2_primary_min_q=float(p2.q.min()), part2_primary_n_p05=int((p2.p < 0.05).sum()),
                part2_primary=p2[["x", "y", "beta", "lo", "hi", "p", "q", "n"]].round(4).to_dict("records"),
                sensitivity_p05=pick(family="sens").query("p < 0.05")[["set", "x", "y", "beta", "p"]]
                .round(4).to_dict("records"))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=1, default=float))
    figure(r)


def forest(ax, df, labels, title, colour):
    df = df.reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    for yi, (_, row) in zip(y, df.iterrows()):
        sig = (row.q < 0.05) if not np.isnan(row.q) else row.p < 0.05
        ax.plot([row.lo, row.hi], [yi, yi], color=colour, lw=2)
        ax.plot(row.beta, yi, "o", ms=7, color=colour, mfc=colour if sig else "white", mew=1.8)
    fs.reference_line(ax, 0, axis="x")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlabel("standardised β (95% CI)")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")


def figure(r):
    fs.apply_style()
    fig = plt.figure(figsize=(17, 9))
    gs = fig.add_gridspec(1, 3, wspace=0.75, left=0.1, right=0.98, top=0.86, bottom=0.14)
    m = r[r.set == "main"]
    a = pd.concat([m[m.family == "p1_primary"], m[m.family == "p1_secondary"], m[m.family == "checks"]])
    lab = {"head_circumference": "head circumference", W: "total weight", "ga_birth": "GA at birth",
           "birth_weight_z": "birth weight z", "male": "male", "log_motion": "motion (log)"}
    names = [f"{lab.get(x, x)} score → {lab[y]}" if x in BRAIN else f"{lab[x]} → total weight"
             for x, y in zip(a.x, a.y)]
    forest(fig.add_subplot(gs[0]), a, names, "A  Genetic check and checks\n    on total weight",
           fs.COLOR_CYCLE[0])
    p = m[(m.family == "p2_primary") & (m.y == W)]
    forest(fig.add_subplot(gs[1]), p, [NAMES.get(x, x) for x in p.x],
           "B  Polygenic scores (D22)\n    → total weight", fs.COLOR_CYCLE[1])
    o = m[(m.family == "p2_primary") & (m.x == W)]
    forest(fig.add_subplot(gs[2]), o, [BEH_LABEL.get(y, y) for y in o.y],
           "C  Total weight\n    → behaviour at 18 months", fs.COLOR_CYCLE[2])
    fig.text(0.1, 0.95, "Total connection weight and the genetic check (D26)", fontsize=15, fontweight="bold")
    fig.text(0.1, 0.01, f"Run {paths.RUN}. Total weight: log sum of edge weights of each infant's own network. "
             "Filled: passes FDR (B, C: BH over the 20; A: secondary BH over 3, others p < 0.05).\n"
             "A, B: PC1-10, sex, GA at birth, PMA spline (checks: PMA spline, GA). C: sex, GA at birth, PMA, "
             "age at assessment. SEs clustered by family.", fontsize=fs.NOTE_SIZE - 1, color=fs.TEXT_SECONDARY)
    fs.save_figure(fig, paths.FIGURES / "b14_global_weight")


if __name__ == "__main__":
    main()
