"""Total connection weight: replication within dHCP, and where it is (D27).

    NH_RUN=o25 python scripts/run_weight_followup.py --stack S.npy --participants P.csv

1. ADHD and schizophrenia scores -> total weight (step 5 model) in the
   training and in the validation infants separately. Pass: beta < 0 with
   one-sided p < 0.05 in the validation infants (a consistency check: they
   were part of the D26 sample).
2. Lobe strength: regional strength = sum of a region's edge weights;
   lobe strength = mean over the lobe's regions, logged.
   primary   ADHD, schizophrenia -> each lobe (24 tests, BH)
   relative  the same with log lobe strength - log total weight (24, BH)
   explor.   the 10 D22 scores x 12 lobes (absolute), as a map
Writes results/<run>/lobe_strength.csv (per session) and
results/<run>/weight_followup/, figure b15_lobe_strength. Summary
statistics only.
"""

import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy import stats

import paths
import figstyle as fs
from scripts.build_bin10 import GROUP_NAMES, lobe_means
from scripts.run_bin10_step4 import bh
from scripts.run_bin10_step5 import load as load_prs, fit as fit_prs, PRIMARY as D22, NAMES
from scripts.run_global_weight import add_weight, W

OUT = paths.RESULTS / "weight_followup"
TWO = ["adhd2022", "scz2022"]


def lobe_strength(stack, participants):
    part = pd.read_csv(participants)
    S = np.load(stack, mmap_mode="r")
    strength = np.stack([np.asarray(S[:, :, i], float).sum(1) for i in range(S.shape[2])])   # (n, 90)
    L = lobe_means(strength)
    out = pd.DataFrame(np.log(L), columns=[f"ls_{g}" for g in GROUP_NAMES])
    out.insert(0, "session", part.session.values)
    out.to_csv(paths.RESULTS / "lobe_strength.csv", index=False)
    return out


def one_sided(r):
    t = r["beta"] / ((r["hi"] - r["lo"]) / (2 * stats.norm.ppf(0.975)))
    return float(stats.norm.cdf(t))          # p for beta < 0 (normal approximation to the t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--participants", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    d, _ = load_prs("positions_scaled.csv")
    d = add_weight(d).merge(lobe_strength(a.stack, a.participants), on="session", how="left")
    lobes = [f"ls_{g}" for g in GROUP_NAMES]
    assert d[lobes].notna().all().all()
    for g in GROUP_NAMES:
        d[f"rel_{g}"] = d[f"ls_{g}"] - d[W]
    rows = []

    # 1. replication
    for s in TWO:
        for name, sub in (("all", d), ("train", d[d.split == "train"]), ("validation", d[d.split != "train"])):
            r = fit_prs(sub.reset_index(drop=True), W, s)
            rows.append(dict(part="replication", subset=name, x=s, y=W, **r, p_one_sided=one_sided(r)))

    # 2. lobe strength
    for s in D22:
        for g in GROUP_NAMES:
            fam = "lobes_primary" if s in TWO else "lobes_exploratory"
            rows.append(dict(part=fam, subset="all", x=s, y=f"ls_{g}", **fit_prs(d, f"ls_{g}", s)))
            if s in TWO:
                rows.append(dict(part="lobes_relative", subset="all", x=s, y=f"rel_{g}",
                                 **fit_prs(d, f"rel_{g}", s)))
    r = pd.DataFrame(rows)
    r["q"] = np.nan
    for fam in ("lobes_primary", "lobes_relative"):
        m = r.part == fam
        r.loc[m, "q"] = bh(r.loc[m, "p"].values)
    r.to_csv(OUT / "results.csv", index=False)

    rep = r[r.part == "replication"]
    lp, lr = r[r.part == "lobes_primary"], r[r.part == "lobes_relative"]
    corr = np.corrcoef(d[lobes].values.T)
    summ = dict(run=paths.RUN, n=len(d), n_train=int((d.split == "train").sum()),
                n_validation=int((d.split != "train").sum()),
                replication=rep[["subset", "x", "beta", "lo", "hi", "p", "p_one_sided", "n"]].round(4)
                .to_dict("records"),
                validation_pass={s: bool(((rep.subset == "validation") & (rep.x == s) & (rep.beta < 0)
                                          & (rep.p_one_sided < 0.05)).any()) for s in TWO},
                lobes_primary_passing=lp[lp.q < 0.05][["x", "y", "beta", "q"]].round(4).to_dict("records"),
                lobes_primary_n_negative={s: int((lp[lp.x == s].beta < 0).sum()) for s in TWO},
                lobes_relative_passing=lr[lr.q < 0.05][["x", "y", "beta", "q"]].round(4).to_dict("records"),
                lobes_relative_smallest_q=float(lr.q.min()),
                lobe_strength_mean_r=float(corr[np.triu_indices(12, 1)].mean()))
    (OUT / "summary.json").write_text(json.dumps(summ, indent=2, default=float))
    print(json.dumps(summ, indent=1, default=float))
    figure(r)


def figure(r):
    fs.apply_style()
    fig = plt.figure(figsize=(17, 8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 0.9, 1.0], wspace=0.75, left=0.09, right=0.98,
                          top=0.84, bottom=0.2)
    lab = [g.replace("_", " ") for g in GROUP_NAMES]

    def heat(ax, fam, prefix, scores, title):
        m = r[r.part.isin(fam)]
        M = np.array([[m[(m.x == s) & (m.y == f"{prefix}_{g}")].beta.iloc[0] for s in scores] for g in GROUP_NAMES])
        Q = np.array([[m[(m.x == s) & (m.y == f"{prefix}_{g}")].q.iloc[0] for s in scores] for g in GROUP_NAMES])
        v = max(0.1, float(np.ceil(np.abs(M).max() * 20) / 20))
        ax.imshow(M, cmap=fs.DIVERGING, norm=TwoSlopeNorm(0, -v, v), aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                star = Q[i, j] < 0.05
                ax.text(j, i, f"{M[i, j]:+.2f}" + ("*" if star else ""), ha="center", va="center",
                        fontsize=fs.VALUE_SIZE - 1, fontweight="bold" if star else "normal",
                        color="white" if abs(M[i, j]) > 0.6 * v else fs.TEXT_PRIMARY)
        ax.set_xticks(range(len(scores)), [NAMES.get(s, s) for s in scores], rotation=40, ha="right", fontsize=9)
        ax.set_yticks(range(12), lab, fontsize=9)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", fontsize=12, fontweight="bold")

    heat(fig.add_subplot(gs[0]), ["lobes_primary", "lobes_exploratory"], "ls", D22,
         "A  Polygenic scores → lobe strength\n    (* q < 0.05, ADHD and schizophrenia only)")
    heat(fig.add_subplot(gs[1]), ["lobes_relative"], "rel", TWO,
         "B  Relative to the infant's\n    total weight")
    ax = fig.add_subplot(gs[2])
    rep = r[r.part == "replication"]
    y = 0
    ticks = []
    for s, col in zip(TWO, fs.COLOR_CYCLE[:2]):
        for name in ("all", "train", "validation"):
            row = rep[(rep.x == s) & (rep.subset == name)].iloc[0]
            ax.plot([row.lo, row.hi], [y, y], color=col, lw=2)
            ax.plot(row.beta, y, "o", ms=7, color=col)
            ticks.append((y, f"{NAMES[s]}, {name} ({row.n})"))
            y -= 1
        y -= 0.6
    fs.reference_line(ax, 0, axis="x")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=9)
    ax.set_xlabel("standardised β (95% CI)")
    ax.set_title("C  Total weight: training vs\n    validation infants", loc="left", fontsize=12,
                 fontweight="bold")
    fig.text(0.09, 0.95, "Where the lower connection weight is, and whether it holds in held-out infants (D27)",
             fontsize=15, fontweight="bold")
    fig.text(0.09, 0.01, f"Run {paths.RUN}. Lobe strength: log mean regional strength (sum of edge weights) of the "
             "infant's own network. B: log lobe strength − log total weight.\nAll models: PC1-10, sex, GA at birth, "
             "PMA spline; SEs clustered by family. A, B: β per SD of score, per SD of the raw outcome.",
             fontsize=fs.NOTE_SIZE - 1, color=fs.TEXT_SECONDARY)
    fs.save_figure(fig, paths.FIGURES / "b15_lobe_strength")


if __name__ == "__main__":
    main()
