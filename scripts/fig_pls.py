"""Figure b13_pls: the two primary PLS analyses (DECISIONS D24).

    NH_RUN=w25 python scripts/fig_pls.py [--dir pls_w25]

Rows: polygenic scores (one per condition) x lobes; behaviour x lobes.
A: singular value of each LV (bars) and the 95th percentile of its deflated
   permutation null (black ticks); permutation p above each bar.
B, C: LV1 structure correlations (corr of each variable with its block's
   latent score), with bootstrap 95% CIs; filled points: |bootstrap ratio|
   >= 2.58. Reads results/<run>/<dir>/ (written by scripts/run_pls.py).
"""

import argparse
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import paths
import figstyle as fs
from scripts.build_bin10 import GROUP_NAMES
from scripts.run_bin10_step6 import LABEL as BEHAVIOUR_LABEL

TITLES = {"prs_condition": "Polygenic scores (one per condition) × lobes",
          "prs_d22": "Polygenic scores (10 pre-specified, D22) × lobes",
          "behaviour": "Behaviour at 18 months (CBCL, ECBQ) × lobes"}
PRS_LABEL = {"adhd2022": "ADHD", "asd2019": "autism", "asd_early_2025": "autism, early diagnosis", "an2019": "anorexia nervosa", "anx2024": "anxiety",
             "bip2024_noUKBB": "bipolar disorder", "insomnia2017": "insomnia", "mdd2025_noUKBB": "depression",
             "ocd2024": "OCD", "panic2019": "panic disorder", "ptsd2019": "PTSD", "scz2022": "schizophrenia",
             "sud2023": "substance use"}
N_LV = 6


def ci_panel(ax, df, labels, colour):
    df = df.reset_index(drop=True)
    y = np.arange(len(df))[::-1]
    for yi, (_, r) in zip(y, df.iterrows()):
        ax.plot([r.r_lo, r.r_hi], [yi, yi], color=colour, lw=2)
        filled = abs(r.bsr) >= 2.58
        ax.plot(r.r_structure, yi, "o", ms=7, color=colour, mfc=colour if filled else "white", mew=1.8)
    fs.reference_line(ax, 0, axis="x")
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel("structure correlation, LV1 (95% CI)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=f"pls_{paths.RUN}")
    ap.add_argument("--name", default="b13_pls", help="figure file name")
    a = ap.parse_args()
    src = paths.RESULTS / a.dir
    summ = json.loads((src / "pls_summary.json").read_text())
    prim = summ["primary"]
    brain = summ.get("brain", "lobes")
    rows = [(n, TITLES[n].replace("× lobes", f"× {brain}")) for n in summ.get("primary_analyses", ["prs_condition", "behaviour"])]
    fs.apply_style()
    fig = plt.figure(figsize=(17, 12))
    gs = fig.add_gridspec(2, 3, width_ratios=[0.9, 1, 1], wspace=0.55, hspace=0.45,
                          left=0.07, right=0.98, top=0.92, bottom=0.1)
    for i, (name, title) in enumerate(rows):
        lv = pd.read_csv(src / f"{name}_lvs.csv").head(N_LV)
        sal = pd.read_csv(src / f"{name}_saliences.csv")
        n = next(x["n"] for x in summ["analyses"] if x["name"] == name)
        ax = fig.add_subplot(gs[i, 0])
        ax.bar(lv.lv, lv.singular_value, color=fs.COLOR_CYCLE[0], width=0.7)
        ax.scatter(lv.lv, lv.s_null_95, marker="_", s=400, color=fs.TEXT_PRIMARY, lw=2.5, zorder=3,
                   label="95th percentile of the null")
        for _, r in lv.iterrows():
            ax.text(r.lv, max(r.singular_value, r.s_null_95) * 1.03, f"p = {r.p_perm:.2f}", ha="center",
                    va="bottom", fontsize=fs.VALUE_SIZE, color=fs.TEXT_MUTED)
        ax.set_xticks(lv.lv)
        ax.set_xlabel("latent variable")
        ax.set_ylabel("singular value")
        ax.set_ylim(0, lv[["singular_value", "s_null_95"]].max().max() * 1.2)
        if i == 0:
            ax.legend(loc="upper right", fontsize=9, frameon=False)
        q = prim[name]["lv1_q_bh"]
        ax.set_title(f"{'AB'[i]}   {title}\nn = {n}; LV1 q (FDR over the two) = {q:.2f}", loc="left",
                     fontsize=12, fontweight="bold")
        lob = sal[(sal.block == brain) & (sal.lv == 1)]
        ci_panel(fig.add_subplot(gs[i, 1]), lob, [g.removeprefix("z_").replace("_", " ").replace("axis", "axis ")
                                                  for g in lob.variable], fs.COLOR_CYCLE[1])
        yv = sal[(sal.block == "y") & (sal.lv == 1)]
        lab = PRS_LABEL if name.startswith("prs") else BEHAVIOUR_LABEL
        ci_panel(fig.add_subplot(gs[i, 2]), yv, [lab.get(v, v) for v in yv.variable], fs.COLOR_CYCLE[2])
    what = "lobe communicability" if brain == "lobes" else "positions on the mixture-model axes"
    fig.text(0.07, 0.965, f"Partial least squares: {what} with polygenic scores and with behaviour",
             fontsize=15, fontweight="bold")
    fig.text(0.07, 0.01,
             f"Run {paths.RUN}. Brain block: {brain}, from {summ['positions']} "
             f"({'age-adjusted by the mixture model, step 3b' if summ['positions'] == 'positions_scaled.csv' else 'direct age adjustment, D24'}). "
             "Both blocks residualised on "
             f"covariates. {summ['n_perm']:,} family-block permutations (deflated for LV ≥ 2) and {summ['n_boot']:,} family bootstraps.\n"
             "Middle and right: LV1 only; filled points |bootstrap ratio| ≥ 2.58. An LV is interpreted only if it "
             "passes the FDR rule (D24 addendum 2).", fontsize=fs.NOTE_SIZE - 1, color=fs.TEXT_SECONDARY, va="bottom")
    fs.save_figure(fig, paths.FIGURES / a.name)


if __name__ == "__main__":
    main()
