"""Figure b18_axis4: what axis 4 of the step 3b model is, and its link to behaviour (S49).

    NH_RUN=fx25 python scripts/fig_axis4.py

Row 1: the 12 lobe loadings of axis 4 at 40 weeks (bars; 95% intervals from the
step 3b bootstrap, scale/summary.json), and the same loadings painted on the
neonatal template (each region takes its lobe's loading; light grey where the
interval includes 0), drawn as figure b8 (scripts/summarise_bin10_step3.py).
Row 2: the behaviour PLS on the axes (strand 3, pls_axes/): A, bootstrap ratio
of each axis on LV1; C, each behaviour scale's correlation with the infants'
behaviour scores on LV1 (structure correlation, model/pls.structure), with 95%
bootstrap intervals; the behaviour score rises with the brain score. The LV is oriented so that
axis 4's salience is positive.

Reads results/<run>/scale/summary.json and pls_axes/; writes
figures/.../b18_axis4.{png,pdf}.
"""

import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import paths
import figstyle as fs
from scripts import make_brain_figures as mb
from scripts.build_bin10 import GROUP_OF
from scripts.summarise_bin10_step3 import COL, SHORT, XPOS
from scripts.run_bin10_step6 import LABEL, CBCL, ECBQ

AX = 3    # axis 4, 0-based


def main():
    fs.apply_style()
    s = json.loads((paths.RESULTS / "scale" / "summary.json").read_text())
    L = np.array(s["loadings"])[:, AX]
    ci = np.array(s["loadings_ci"])[:, :, AX]                  # (2, 12)
    share = s["share_C40"][AX]
    excl = (ci[0] > 0) | (ci[1] < 0)

    summ = json.loads((paths.RESULTS / "pls_axes" / "pls_summary.json").read_text())
    lv = pd.read_csv(paths.RESULTS / "pls_axes" / "behaviour_lvs.csv").iloc[0]
    sal = pd.read_csv(paths.RESULTS / "pls_axes" / "behaviour_saliences.csv")
    sal = sal[sal.lv == 1]
    bx_ = sal[sal.block == "axes"].set_index("variable")
    by_ = sal[sal.block == "y"].set_index("variable").loc[CBCL + ECBQ]
    sign = np.sign(bx_.loc[f"axis{AX + 1}", "salience"])

    lab, t2, mask, aff = mb.load_display_atlas()
    mb.check_same_numbering(lab, aff)
    z = np.load(paths.PROJECT / "results" / "final" / "brain_mesh.npz")
    meshes = {h: (z[f"v{h}"], z[f"f{h}"], z[f"l{h}"]) for h in "LR"}
    k_deep = int(round(np.argwhere(np.isin(lab, [77, 78]))[:, 2].mean()))

    views = list(mb.VIEWS) + ["deep (axial)"]
    H = 9.6
    fig = plt.figure(figsize=(18, H))
    gs = fig.add_gridspec(2, 1 + len(views), width_ratios=[2.1, 1, 1, 1, 1, 0.75],
                          height_ratios=[1, 1.15], left=0.05, right=0.99, top=0.93,
                          bottom=0.2, wspace=0.03, hspace=0.75)

    # row 1: loadings
    vmax = float(np.abs(L).max())
    cmap, norm = fs.DIVERGING, Normalize(-vmax, vmax)
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(XPOS[0] - 0.7, XPOS[-1] + 0.7)
    lim = 1.15 * float(np.abs(ci).max())
    ax.set_ylim(-lim, lim)
    fs.rounded_bars(ax, XPOS, L, width=0.8, color=[c if e else fs.NEUTRAL_GREY for c, e in zip(COL, excl)])
    ax.errorbar(XPOS, L, yerr=[L - ci[0], ci[1] - L], fmt="none", ecolor=fs.TEXT_PRIMARY,
                elinewidth=0.8, capsize=2, zorder=4)
    fs.reference_line(ax, 0)
    ax.set_xticks(XPOS, SHORT, rotation=60, ha="right", fontsize=9)
    ax.set_ylabel("loading (SD)")
    fs.panel_title(ax, "A", f"Axis 4 ({100 * share:.2f}% of shared spread)")
    colours = mb.region_colours(L, cmap, norm, excl)[GROUP_OF]
    for c, view in enumerate(views):
        bx = fig.add_subplot(gs[0, 1 + c])
        if view == "deep (axial)":
            mb.draw_deep_slice(bx, lab, t2, colours, k_deep)
        else:
            mb.draw_surface(bx, meshes, colours, view)
        pos = gs[0, 1 + c].get_position(fig)
        fig.text(0.5 * (pos.x0 + pos.x1), pos.y1 + 0.012, view, ha="center", va="bottom",
                 fontsize=12, fontweight="bold")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    pos = gs[0, 1].get_position(fig)
    fs.horizontal_colorbar(fig, sm, [0.45, pos.y0 - 0.06, 0.3, 0.012],
                           "loading (SD): red = higher in infants high on axis 4")

    # row 2: PLS
    axes_names = [f"axis{i}" for i in range(1, len(bx_) + 1)]
    bsr = sign * bx_.loc[axes_names, "bsr"].values
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(1, len(bsr) + 1)
    fs.rounded_bars(ax, x, bsr, width=0.7,
                    color=[fs.COLORS["vermillion"] if abs(b) >= 3 else fs.NEUTRAL_GREY for b in bsr])
    fs.reference_line(ax, 0)
    for v in (-3, 3):
        ax.axhline(v, color=fs.TEXT_SECONDARY, ls=":", lw=1)
    ax.set_xticks(x, [str(i) for i in x])
    ax.set_xlim(0.4, len(bsr) + 0.6)
    ax.set_xlabel("axis"); ax.set_ylabel("bootstrap ratio")
    fs.panel_title(ax, "B", "Behaviour PLS, brain side")

    ax = fig.add_subplot(gs[1, 2:])
    r = sign * by_.r_structure.values
    lo, hi = sign * by_.r_lo.values, sign * by_.r_hi.values
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    y = np.arange(len(r))
    reliable = (lo > 0) | (hi < 0)
    fs.rounded_bars(ax, y, r, horizontal=True,
                    color=[fs.COLORS["blue"] if e else fs.NEUTRAL_GREY for e in reliable])
    ax.errorbar(r, y, xerr=[r - lo, hi - r], fmt="none", ecolor=fs.TEXT_PRIMARY, elinewidth=0.8,
                capsize=2, zorder=4)
    fs.reference_line(ax, 0, axis="x")
    ax.set_yticks(y, [("CBCL " if c in CBCL else "ECBQ ") + LABEL[c] for c in CBCL + ECBQ])
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.set_xlabel("correlation with the behaviour pattern score (which rises with axis 4)")
    fs.panel_title(ax, "C", f"Behaviour at 18 months: LV1 p = {lv.p_perm:.4f}, "
                            f"held-out r = {lv.r_validation:.2f} (p = {lv.p_validation:.3f})")

    fig.text(0.05, 0.03,
             f"Run {paths.RUN}. A: 95% intervals from {s['n_boot']} bootstrap fits of the step 3b model; "
             "grey bars and light grey regions: interval includes 0. Each region takes its lobe's "
             "loading; drawn on the UNC neonatal template.\n"
             f"B, C: PLS of the {len(bsr)} axis positions with 7 CBCL and 3 ECBQ scales "
             f"(n = {int(summ['analyses'][[a['name'] for a in summ['analyses']].index('behaviour')]['n'])}; "
             f"sex, GA at birth and questionnaire age residualised from both blocks), "
             f"{summ['n_perm']:,} family permutations and bootstraps. B: coloured if |ratio| >= 3. "
             "C: blue if the 95% interval excludes 0.",
             fontsize=fs.NOTE_SIZE, color=fs.TEXT_SECONDARY, va="bottom")
    fs.save_figure(fig, paths.FIGURES / "b18_axis4")


if __name__ == "__main__":
    main()
