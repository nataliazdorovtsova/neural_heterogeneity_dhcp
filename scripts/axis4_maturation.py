"""Is axis 4 of the step 3b model a maturational pattern? Three checks (S50).

    NH_RUN=fx25 python scripts/axis4_maturation.py

1. Ahead for age (lobe level, from the fitted model). The model's mean
   trajectory mu(t) gives the direction in which the 12 standardised lobe
   values move with PMA, d(t) = dmu/dt. Axis 1 is the global level, so the
   age change is split into its part along axis 1 and the rest (d_perp).
   For each axis j >= 2: cos(axis j, d_perp), averaged over the training
   infants' ages (and at 32, 36, 40, 44 weeks). |cos| near 1 = the axis is the
   regional (non-global) direction of age change; the sign says whether
   infants high on the axis look older (+) or younger (-) than their PMA.
   For a random direction in the 11-dimensional space orthogonal to axis 1,
   E[cos^2] = 1/11 (|cos| ~ 0.30). Bootstrap intervals: the 500 saved step 3b
   bootstrap fits (axes matched by rank and sign, as scripts/summarise_scale.py).
2. Region map. For each of the 90 AAL regions: log communicability (the
   values the lobe means are built from), age-adjusted with a PMA spline,
   standardised, regressed on all 7 axis positions (positions_scaled.csv);
   the axis 4 coefficient = that region's loading on axis 4 with the other
   axes held fixed. SEs clustered by family, BH FDR over 90. The lobes define
   the axes, so the map is not independent of the lobe loadings; what it adds
   is which regions inside each lobe carry the pattern.
   Compared with (a) Yeo 7 networks (data/atlases/AAL90_yeo7.csv; adult
   atlas, a coarse guide for neonates): primary (visual, somatomotor) vs
   association (dorsal and ventral attention, limbic, frontoparietal,
   default); (b) each region's own age change relative to the mean age change
   over regions (training infants; linear slope on PMA, SD per week).
   No spatial-autocorrelation null exists for AAL90 volumes here, so the
   region-level p-values are descriptive.
3. Spread with age. The selected model (L1) has one spread curve for all axes
   (layer 2, a curve per axis, lost in cross-validation: S48). Data check:
   SD of the unscaled axis 4 scores (training infants, the mean trajectory
   removed, projected on axis 4, unit variance at 40 weeks) in PMA bins, with
   family-bootstrap intervals (2,000), beside axis 1 and the model's shared
   curve s(t); trend test: log(score^2) ~ PMA, SEs clustered by family, for the
   unscaled scores (does the spread change?) and the scaled ones
   (positions_scaled.csv; does axis 4 depart from the shared curve?).

Writes results/<run>/scale/axis4_maturation.json, axis4_regions.csv and
figures/.../b19_axis4_maturation.{png,pdf}.
"""

import glob
import json

import numpy as np
import pandas as pd
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import paths
import atlas
import figstyle as fs
from features import standardise
from model import mfa_scale as ms, splines
from scripts.run_spec import load
from scripts.run_bin10_step4 import ols_cluster, bh, rcs
from scripts.summarise_scale import eig, load_params, curves, OUT
from scripts import make_brain_figures as mb

AX = 3                       # axis 4, 0-based
H = 0.05                     # weeks, for the numerical derivative
PMA_BINS = (0, 33, 35, 37, 39, 41, 99)
PRIMARY = ("visual", "somatomotor")
ASSOC = ("dorsal_attention", "salience_ventral_attention", "limbic", "frontoparietal", "default")
YEO_ORDER = ("visual", "somatomotor", "dorsal_attention", "salience_ventral_attention", "limbic",
             "frontoparietal", "default", "none")
YEO_LABEL = {"visual": "visual", "somatomotor": "somatomotor", "dorsal_attention": "dorsal att.",
             "salience_ventral_attention": "ventral att.", "limbic": "limbic",
             "frontoparietal": "frontoparietal", "default": "default", "none": "deep / none"}
SEED = 50_000


def age_direction(beta, t):
    """d mu / dt at each t, (len(t), 12), standardised lobe units per week."""
    t = np.asarray(t, float)
    return (splines.basis(t + H) - splines.basis(t - H)) @ np.asarray(beta) / (2 * H)


def cos_perp(V, d):
    """cos between each axis j >= 2 and the part of d orthogonal to axis 1; d (n, 12)."""
    v1 = V[:, 0]
    dp = d - np.outer(d @ v1, v1)
    dp /= np.linalg.norm(dp, axis=1, keepdims=True)
    return dp @ V[:, 1:]                      # (n, q - 1): axes 2..q


def check_ahead(p, layer, q, t_train):
    z40 = ms.scale_design([40.0], curve=ms.curve_of(p.g))
    ev, V = eig(np.asarray(ms.covariance(p, z40, layer, q)))
    d = age_direction(p.beta, t_train)
    c = cos_perp(V[:, :q], d).mean(0)
    global_share = float(np.mean((d @ V[:, 0]) ** 2 / (d ** 2).sum(1)))
    at = {int(w): cos_perp(V[:, :q], age_direction(p.beta, [w]))[0].round(3).tolist() for w in (32, 36, 40, 44)}
    reps = []
    for f in sorted(glob.glob(str(OUT / "boot" / "chunk*.npz"))):
        z = np.load(f)
        reps += [{k: z[k][i] for k in ms.Params._fields} for i in range(len(z["g"])) if z["ok"][i]]
    cb = []
    for r in reps:
        pb = ms.Params(**{k: jnp.asarray(v) for k, v in r.items()})
        zb = ms.scale_design([40.0], curve=ms.curve_of(pb.g))
        _, Vb = eig(np.asarray(ms.covariance(pb, zb, layer, q)))
        Vb = Vb[:, :q] * np.sign((Vb[:, :q] * V[:, :q]).sum(0))
        cb.append(cos_perp(Vb, age_direction(pb.beta, t_train)).mean(0))
    cb = np.array(cb)
    return V, ev, dict(cos_axes_2_to_q=c.round(3).tolist(),
                       ci=np.percentile(cb, [2.5, 97.5], axis=0).round(3).tolist(),
                       n_boot=len(cb), random_abs_cos_expected=round(float(np.sqrt(1 / 11)), 3),
                       global_share_of_age_change=round(global_share, 3), at_weeks=at)


def check_regions(pos):
    z = np.load(paths.RESULTS / "features" / f"{paths.RUN}_comm_lobe.npz", allow_pickle=True)
    node = pd.DataFrame(z["node"], columns=atlas.NAMES)
    node["dhcp_id"] = z["dhcp_id"].astype(str)
    d = pos.merge(node, on="dhcp_id")
    d = d[~d.low7.astype(bool)].dropna(subset=atlas.NAMES).reset_index(drop=True)
    fam = d.dhcp_id.str[:7].values
    axes = [c for c in pos.columns if c.startswith("axis")]
    A = d[axes].values
    A = (A - A.mean(0)) / A.std(0)
    S = rcs(d.scan_age.values)
    C = np.column_stack([np.ones(len(d)), S])
    tr = (d.split == "train").values
    rows, slopes = [], []
    for r in atlas.NAMES:
        y = d[r].values.astype(float)
        e = y - C @ np.linalg.lstsq(C, y, rcond=None)[0]
        e = (e - e.mean()) / e.std()
        b, se, df = ols_cluster(e, np.column_stack([np.ones(len(d)), A]), fam)
        from scipy import stats
        tval = b[1 + AX] / se[1 + AX]
        rows.append(dict(region=r, coef=b[1 + AX], lo=b[1 + AX] - 1.96 * se[1 + AX],
                         hi=b[1 + AX] + 1.96 * se[1 + AX], p=2 * stats.t.sf(abs(tval), df)))
        # own age change: standardised raw values ~ PMA (linear), training infants, SD per week
        yt = (y[tr] - y[tr].mean()) / y[tr].std()
        slopes.append(float(np.polyfit(d.scan_age.values[tr], yt, 1)[0]))
    out = pd.DataFrame(rows)
    out["q"] = bh(out.p.values)
    out["age_slope"] = slopes
    out["age_slope_rel"] = out.age_slope - out.age_slope.mean()
    yeo = pd.read_csv(paths.ATLAS_DIR / "AAL90_yeo7.csv")
    assert list(yeo.region) == atlas.NAMES
    out["lobe"] = yeo.lobe.values
    out["system"] = yeo.system.values
    from scipy import stats
    prim = out.system.isin(PRIMARY)
    assoc = out.system.isin(ASSOC)
    u = stats.mannwhitneyu(out.coef[prim], out.coef[assoc])
    rs = stats.spearmanr(out.coef, out.age_slope_rel)
    summ = dict(n=len(d), n_fdr=int((out.q < 0.05).sum()),
                n_fdr_pos=int(((out.q < 0.05) & (out.coef > 0)).sum()),
                n_fdr_neg=int(((out.q < 0.05) & (out.coef < 0)).sum()),
                by_system=out.groupby("system").coef.agg(["mean", "count"]).round(3).reset_index().to_dict("records"),
                primary_vs_association=dict(mean_primary=round(float(out.coef[prim].mean()), 3),
                                            mean_association=round(float(out.coef[assoc].mean()), 3),
                                            mannwhitney_p=round(float(u.pvalue), 4),
                                            n_primary=int(prim.sum()), n_association=int(assoc.sum())),
                visual_vs_rest_cortex=dict(mean_visual=round(float(out.coef[out.system == "visual"].mean()), 3),
                                           mean_other=round(float(out.coef[(out.system != "visual") & (out.system != "none")].mean()), 3)),
                spearman_with_rel_age_slope=dict(rho=round(float(rs.statistic), 3), p_naive=round(float(rs.pvalue), 4)),
                mean_age_slope=round(float(out.age_slope.mean()), 4),
                top_pos=out.nlargest(8, "coef")[["region", "coef", "q"]].round(4).to_dict("records"),
                top_neg=out.nsmallest(8, "coef")[["region", "coef", "q"]].round(4).to_dict("records"))
    return out, summ


def check_spread(p, layer, q, V, ev, pos):
    coh, X = load()
    Xs = standardise(X)[0]
    t = coh.scan_age.values
    E = Xs - splines.basis(t) @ np.asarray(p.beta)
    fam = coh.dhcp_id.astype(str).str[:7].values
    raw = {k: E @ V[:, k] / np.sqrt(ev[k]) for k in (0, AX)}
    bins = pd.cut(t, PMA_BINS, right=False)
    cats = bins.categories
    rng = np.random.default_rng(SEED)
    ufam = np.unique(fam)
    idx_by_fam = {f: np.flatnonzero(fam == f) for f in ufam}
    sd = {k: [float(np.std(v[bins == c], ddof=1)) for c in cats] for k, v in raw.items()}
    boot = {k: [] for k in raw}
    for _ in range(2000):
        ii = np.concatenate([idx_by_fam[f] for f in rng.choice(ufam, len(ufam))])
        bb = pd.cut(t[ii], PMA_BINS, right=False)
        for k, v in raw.items():
            boot[k].append([np.std(v[ii][bb == c], ddof=1) if (bb == c).sum() > 2 else np.nan for c in cats])
    ci = {k: np.nanpercentile(np.array(b), [2.5, 97.5], axis=0).round(3).tolist() for k, b in boot.items()}
    s0, s_ax = curves(p.g, layer, q)
    tgrid = np.linspace(28, 45, 69)
    from scripts.summarise_scale import T_GRID
    shared = np.interp(tgrid, T_GRID, np.asarray(s0))

    def trend(v, tt, ff):
        y = np.log(v ** 2 + 1e-12)
        b, se, df = ols_cluster(y, np.column_stack([np.ones(len(tt)), tt - 40]), ff)
        # log(score^2) slope per week; spread (SD) changes by exp(slope / 2) per week
        return dict(slope_log_var_per_week=round(float(b[1]), 4), se=round(float(se[1]), 4),
                    p=round(float(2 * __import__("scipy").stats.t.sf(abs(b[1] / se[1]), df)), 4),
                    sd_ratio_30_vs_40=round(float(np.exp(-10 * b[1] / 2)), 3))
    ptr = pos[(pos.split == "train") & ~pos.low7.astype(bool)]
    out = dict(bins=[str(c) for c in cats], n_per_bin=[int((bins == c).sum()) for c in cats],
               sd_unscaled={f"axis{k + 1}": np.round(v, 3).tolist() for k, v in sd.items()},
               sd_unscaled_ci={f"axis{k + 1}": v for k, v in ci.items()},
               trend_unscaled={f"axis{k + 1}": trend(v, t, fam) for k, v in raw.items()},
               trend_scaled_axis4=trend(ptr[f"axis{AX + 1}"].values, ptr.scan_age.values,
                                        ptr.dhcp_id.astype(str).str[:7].values),
               trend_scaled_axis1=trend(ptr["axis1"].values, ptr.scan_age.values,
                                        ptr.dhcp_id.astype(str).str[:7].values),
               shared_curve_at=dict(zip(["30", "35", "40", "44"],
                                        np.round(np.interp([30, 35, 40, 44], tgrid, shared), 3).tolist())))
    return out, (tgrid, shared, t, raw)


def figure(ahead, regions, rsumm, spread, curve):
    fs.apply_style()
    lab, t2, mask, aff = mb.load_display_atlas()
    mb.check_same_numbering(lab, aff)
    z = np.load(paths.PROJECT / "results" / "final" / "brain_mesh.npz")
    meshes = {h: (z[f"v{h}"], z[f"f{h}"], z[f"l{h}"]) for h in "LR"}
    k_deep = int(round(np.argwhere(np.isin(lab, [77, 78]))[:, 2].mean()))
    views = list(mb.VIEWS) + ["deep (axial)"]
    Hh = 11.0
    fig = plt.figure(figsize=(18, Hh))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.1], left=0.05, right=0.98, top=0.93, bottom=0.14,
                          hspace=0.55, wspace=0.35)
    top = gs[0, :].subgridspec(1, len(views), width_ratios=[1, 1, 1, 1, 0.75], wspace=0.03)

    vals = regions.coef.values
    vmax = float(np.abs(vals).max())
    cmap, norm = fs.DIVERGING, Normalize(-vmax, vmax)
    colours = mb.region_colours(vals, cmap, norm, (regions.q < 0.05).values)
    for c, view in enumerate(views):
        bx = fig.add_subplot(top[0, c])
        if view == "deep (axial)":
            mb.draw_deep_slice(bx, lab, t2, colours, k_deep)
        else:
            mb.draw_surface(bx, meshes, colours, view)
        bx.set_title(view, fontsize=12, fontweight="bold")
    fig.text(0.05, 0.965, f"Axis 4 region by region (run {paths.RUN}): each region's loading on axis 4 "
             f"with the other axes held fixed; light grey = FDR q >= 0.05 "
             f"({rsumm['n_fdr']} of 90 pass)", fontsize=13, fontweight="bold")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fs.horizontal_colorbar(fig, sm, [0.35, 0.585, 0.3, 0.012],
                           "standardised coefficient: red = higher in infants high on axis 4")

    # A: age-change direction vs axes
    ax = fig.add_subplot(gs[1, 0])
    c = np.array(ahead["cos_axes_2_to_q"]); ci = np.array(ahead["ci"])
    x = np.arange(2, 2 + len(c))
    fs.rounded_bars(ax, x, c, width=0.7,
                    color=[fs.COLORS["vermillion"] if j == AX + 1 else fs.NEUTRAL_GREY for j in x])
    ax.errorbar(x, c, yerr=[c - ci[0], ci[1] - c], fmt="none", ecolor=fs.TEXT_PRIMARY, elinewidth=0.8,
                capsize=2, zorder=4)
    fs.reference_line(ax, 0)
    r0 = ahead["random_abs_cos_expected"]
    for v in (-r0, r0):
        ax.axhline(v, color=fs.TEXT_SECONDARY, ls=":", lw=1)
    ax.set_ylim(-1, 1); ax.set_xticks(x, [str(i) for i in x]); ax.set_xlabel("axis")
    ax.set_ylabel("cos with regional age change")
    fs.panel_title(ax, "A", "Ahead for age?")

    # B: by Yeo network
    ax = fig.add_subplot(gs[1, 1])
    rng = np.random.default_rng(1)
    for i, s in enumerate(YEO_ORDER):
        v = regions.coef[regions.system == s].values
        if not len(v):
            continue
        sig = (regions.q[regions.system == s] < 0.05).values
        xx = i + rng.uniform(-0.18, 0.18, len(v))
        ax.scatter(xx[sig], v[sig], s=22, color=fs.COLORS["blue"], zorder=3)
        ax.scatter(xx[~sig], v[~sig], s=22, facecolor="none", edgecolor=fs.NEUTRAL_GREY, zorder=3)
        ax.plot([i - 0.3, i + 0.3], [v.mean()] * 2, color=fs.TEXT_PRIMARY, lw=2)
    fs.reference_line(ax, 0)
    ax.set_xticks(range(len(YEO_ORDER)), [YEO_LABEL[s] for s in YEO_ORDER], fontsize=9, rotation=45, ha="right")
    ax.set_ylabel("axis 4 coefficient")
    pv = rsumm["primary_vs_association"]
    ax.text(0.03, 0.97, f"primary vs association\np = {pv['mannwhitney_p']:.3g}", transform=ax.transAxes,
            va="top", fontsize=9, color=fs.TEXT_SECONDARY)
    fs.panel_title(ax, "B", "By Yeo network")

    # C: vs own relative age change
    ax = fig.add_subplot(gs[1, 2])
    sig = (regions.q < 0.05).values
    ax.scatter(regions.age_slope_rel[sig], regions.coef[sig], s=20, color=fs.COLORS["blue"])
    ax.scatter(regions.age_slope_rel[~sig], regions.coef[~sig], s=20, facecolor="none",
               edgecolor=fs.NEUTRAL_GREY)
    fs.reference_line(ax, 0); fs.reference_line(ax, 0, axis="x")
    ax.set_xlabel("region's age change, relative to mean (SD/week)")
    ax.set_ylabel("axis 4 coefficient")
    sp = rsumm["spearman_with_rel_age_slope"]
    ax.text(0.97, 0.97, f"rho = {sp['rho']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color=fs.TEXT_SECONDARY)
    fs.panel_title(ax, "C", "Vs regional age change")

    # D: spread by PMA
    ax = fig.add_subplot(gs[1, 3])
    tgrid, shared, t, raw = curve
    mids = [np.median(t[pd.cut(t, PMA_BINS, right=False) == cc])
            for cc in pd.cut(t, PMA_BINS, right=False).categories]
    for k, col, lab_ in (("axis1", fs.NEUTRAL_GREY, "axis 1"), (f"axis{AX + 1}", fs.COLORS["vermillion"], "axis 4")):
        v = np.array(spread["sd_unscaled"][k]); lo, hi = np.array(spread["sd_unscaled_ci"][k])
        off = -0.15 if k == "axis1" else 0.15
        ax.errorbar(np.array(mids) + off, v, yerr=[v - lo, hi - v], fmt="o-", color=col, label=lab_,
                    capsize=2, lw=1.5)
    ax.plot(tgrid, shared, color=fs.TEXT_PRIMARY, ls="--", lw=1.2, label="model's shared curve")
    ax.set_xlabel("PMA at scan (weeks)"); ax.set_ylabel("SD of scores (1 = 40 weeks)")
    tr = spread["trend_unscaled"][f"axis{AX + 1}"]
    ax.legend(loc="upper right", fontsize=9, title=f"axis 4 trend p = {tr['p']:.3g}", title_fontsize=9)
    fs.panel_title(ax, "D", "Spread with age")

    fig.text(0.05, 0.02,
             f"A: cosine between each axis and the direction the 12 lobes move with age after removing the "
             f"global (axis 1) part; + = infants high on the axis look older than their PMA. Bars: mean over "
             f"training infants' ages; whiskers: 95% interval from {ahead['n_boot']} bootstrap fits; dotted: "
             f"|cos| expected for a random direction.\n"
             f"B, C: filled = FDR q < 0.05 (90 regions; SEs clustered by family). Networks: Yeo 7 (adult "
             f"atlas; a coarse guide in neonates); deep / none: subcortical and medial temporal. C: p-values "
             f"are descriptive (no spatial null for AAL90).\n"
             f"D: training infants, scores not rescaled by the model's spread curve; bins "
             f"{', '.join(spread['bins'])}; whiskers: 95% family-bootstrap intervals.",
             fontsize=fs.NOTE_SIZE, color=fs.TEXT_SECONDARY, va="bottom")
    fs.save_figure(fig, paths.FIGURES / "b19_axis4_maturation")


def main():
    layer, q, p = load_params(OUT / "final.npz")
    coh, _ = load()
    pos = pd.read_csv(paths.RESULTS / "positions_scaled.csv")
    pos["dhcp_id"] = pos.dhcp_id.astype(str)
    V, ev, ahead = check_ahead(p, layer, q, coh.scan_age.values)
    regions, rsumm = check_regions(pos)
    spread, curve = check_spread(p, layer, q, V, ev, pos)
    regions.round(5).to_csv(OUT / "axis4_regions.csv", index=False)
    out = dict(run=paths.RUN, ahead_for_age=ahead, regions=rsumm, spread=spread)
    (OUT / "axis4_maturation.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    figure(ahead, regions, rsumm, spread, curve)


if __name__ == "__main__":
    main()
