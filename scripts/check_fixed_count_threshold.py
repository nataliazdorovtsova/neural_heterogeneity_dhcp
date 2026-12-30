"""Diagnostics for a fixed-count per-bin rebuild (PIPELINE.md open point 1, D4).

    python scripts/check_fixed_count_threshold.py

1. Reproduce Anchal's per-bin 25% + MST stack (build_perbin_mst_stack.py and
   perbin_retain20.threshold_top_frac_per_distance_bin, re-implemented here from
   her code, not imported) from our copy of the unthresholded stack, and check
   it equals data/connectomes/perbin25_mst_n753 exactly.
2. Without building or saving anything, measure what a fixed-count version
   would look like: in each of the same 10 distance bins, every infant keeps
   round(0.25 x all possible edges in the bin) of their strongest edges, plus
   their own maximum-weight spanning tree.

Writes results/threshold_check/summary.json and sessions.csv (no connectomes).
"""

import json

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.sparse import csgraph
from scipy.spatial.distance import pdist, squareform
from scipy import stats

import paths

OUT = paths.PROJECT / "results" / "threshold_check"
NBINS, FRAC = 10, 0.25


def load():
    U = np.load(paths.STACK_UNTHRESH).astype(float)
    for s in range(U.shape[2]):                      # as Anchal: symmetrise, zero diagonal
        M = np.maximum(U[:, :, s], U[:, :, s].T)
        np.fill_diagonal(M, 0.0)
        U[:, :, s] = M
    P = np.load(paths.STACK)
    pu = pd.read_csv(paths.CONNECTOMES_UNTHRESH / "participants_with_index.csv").sort_values("subject_index", kind="mergesort")
    pp = pd.read_csv(paths.CONNECTOMES / "participants_with_index.csv").sort_values("subject_index", kind="mergesort")
    assert (pu.subject_index.values == pp.subject_index.values).all()
    s = loadmat(str(paths.DATA / "atlases" / "shi2011_aal90.mat"), struct_as_record=False, squeeze_me=True)["aal90"]
    dist = squareform(pdist(np.array(s.coor_neonate, dtype=float)))
    np.fill_diagonal(dist, 0.0)
    return U, P, pp.reset_index(drop=True), dist


def bins_of(dist):
    n = dist.shape[0]
    iu = np.triu_indices(n, k=1)
    d = dist[iu]
    edges = np.linspace(float(d[d > 0].min()), float(d.max()), NBINS + 1)
    edges[-1] += 1e-9
    b = np.full(d.shape, -1)
    for i in range(NBINS):
        b[(d >= edges[i]) & (d < edges[i + 1])] = i
    return iu, b, edges


def mst_mask(A):
    g = np.where(A > 0, -A, 0.0)
    np.fill_diagonal(g, 0.0)
    m = (np.asarray(csgraph.minimum_spanning_tree(g).todense()) != 0)
    return m | m.T


def keep_topk(w, idx, k):
    order = np.argsort(-w[idx])                       # as Anchal (argsort of -w, default kind)
    return idx[order[:k]]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    U, P, part, dist = load()
    iu, b, edges = bins_of(dist)
    n_possible = np.array([(b == i).sum() for i in range(NBINS)])
    k_fixed = np.array([max(1, int(round(FRAC * n))) for n in n_possible])
    rows, n_identical, max_diff = [], 0, 0.0
    short_by_bin = np.zeros(NBINS, int)
    nonzero_by_bin = []
    for s in range(U.shape[2]):
        A = U[:, :, s]
        w = A[iu]
        mst = mst_mask(A)[iu]
        cur, fix = np.zeros(w.shape, bool), np.zeros(w.shape, bool)
        nz_bins, frac_kept_bins, short = [], [], 0
        for i in range(NBINS):
            idx_nz = np.where((b == i) & (w > 0))[0]
            nz_bins.append(idx_nz.size)
            if idx_nz.size:
                k = min(max(1, int(round(FRAC * idx_nz.size))), idx_nz.size)
                cur[keep_topk(w, idx_nz, k)] = True
            kf = min(k_fixed[i], idx_nz.size)        # cannot keep edges that do not exist
            if k_fixed[i] > idx_nz.size:
                short += k_fixed[i] - idx_nz.size
                short_by_bin[i] += 1
            if kf:
                fix[keep_topk(w, idx_nz, kf)] = True
            frac_kept_bins.append(kf / idx_nz.size if idx_nz.size else np.nan)
        nonzero_by_bin.append(nz_bins)
        cur_all, fix_all = cur | mst, fix | mst
        # reproduction check against Anchal's stack
        M = np.zeros_like(A)
        M[iu] = np.where(cur_all, w, 0.0)
        M = M + M.T
        d_ = float(np.abs(M - P[:, :, s]).max())
        max_diff = max(max_diff, d_)
        n_identical += d_ == 0.0
        # weakest kept edge: share of the infant's nonzero edges that are weaker
        wk = w[fix_all]
        nzw = w[w > 0]
        rows.append(dict(
            subject_index=int(part.subject_index[s]), scan_age=float(part.scan_age[s]),
            n_nonzero=int((w > 0).sum()), n_current=int(cur_all.sum()), n_fixed=int(fix_all.sum()),
            n_fixed_before_mst=int(fix.sum()), mst_added=int((mst & ~fix).sum()), shortfall=int(short),
            frac_nonzero_kept=float(fix.sum() / (w > 0).sum()),
            max_frac_kept_in_a_bin=float(np.nanmax(frac_kept_bins)),
            weakest_kept_pct=float((nzw < wk.min()).mean() * 100),
            median_kept_weight_rel=float(np.median(wk) / np.median(nzw)),
            jaccard_current_fixed=float((cur_all & fix_all).sum() / (cur_all | fix_all).sum()),
            log_total_weight_fixed=float(np.log(w[fix_all].sum())),
            log_total_weight_current=float(np.log(w[cur_all].sum())),
        ))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "sessions.csv", index=False)
    nz = np.array(nonzero_by_bin)
    corr = {c: round(float(stats.pearsonr(r[c], r.scan_age)[0]), 3)
            for c in r.columns if c not in ("subject_index", "scan_age") and r[c].std() > 0}
    desc = {c: dict(min=round(float(r[c].min()), 4), median=round(float(r[c].median()), 4), max=round(float(r[c].max()), 4))
            for c in r.columns if c not in ("subject_index", "scan_age")}
    summ = dict(
        reproduction=dict(sessions=int(U.shape[2]), identical=int(n_identical), max_abs_diff=max_diff),
        bins_mm=[round(float(e), 2) for e in edges],
        per_bin=[dict(bin=i, n_possible=int(n_possible[i]), k_fixed=int(k_fixed[i]),
                      nonzero_min=int(nz[:, i].min()), nonzero_median=float(np.median(nz[:, i])),
                      sessions_short=int(short_by_bin[i])) for i in range(NBINS)],
        k_fixed_total=int(k_fixed.sum()),
        describe=desc, r_with_pma=corr,
    )
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def bins_merged(b, merge_last):
    """Merge the `merge_last` longest bins into one (option 2)."""
    b = b.copy()
    if merge_last > 1:
        b[b >= NBINS - merge_last] = NBINS - merge_last
    return b


def scan(U, part, iu, b, frac):
    """One fixed-count configuration: per-bin quota round(frac x possible) + own MST."""
    ids = sorted(set(b[b >= 0]))
    n_possible = {i: int((b == i).sum()) for i in ids}
    k = {i: max(1, int(round(frac * n_possible[i]))) for i in ids}
    E, rows = np.zeros((U.shape[2], len(b)), bool), []
    short_bin = {i: 0 for i in ids}
    full_bin = {i: 0 for i in ids}
    for s in range(U.shape[2]):
        A = U[:, :, s]
        w = A[iu]
        mst = mst_mask(A)[iu]
        fix, short = np.zeros(w.shape, bool), 0
        for i in ids:
            idx = np.where((b == i) & (w > 0))[0]
            kf = min(k[i], idx.size)
            short += k[i] - kf
            short_bin[i] += k[i] > idx.size
            full_bin[i] += idx.size > 0 and kf == idx.size
            if kf:
                fix[keep_topk(w, idx, kf)] = True
        allk = fix | mst
        E[s] = allk
        nzw = w[w > 0]
        rows.append(dict(scan_age=float(part.scan_age[s]), n=int(allk.sum()), short=short,
                         weakest_kept_pct=float((nzw < w[allk].min()).mean() * 100),
                         kept_in_weakest_half=float((w[allk] < np.median(nzw)).mean() * 100)))
    r = pd.DataFrame(rows)
    inter = E.astype(np.float32) @ E.T.astype(np.float32)
    nn = E.sum(1).astype(np.float32)
    jac = inter / (nn[:, None] + nn[None, :] - inter)
    iu2 = np.triu_indices(len(E), k=1)
    share = E.mean(0)
    kept_any = share > 0
    rr = lambda c: round(float(stats.pearsonr(r[c], r.scan_age)[0]), 3) if r[c].std() > 0 else None
    return dict(
        frac=frac, n_bins=len(ids), k_total=int(sum(k.values())), k_longest_bin=int(k[ids[-1]]),
        n_possible_longest_bin=n_possible[ids[-1]],
        edges=dict(min=int(r.n.min()), max=int(r.n.max()), r_pma=rr("n")),
        sessions_short=int((r.short > 0).sum()), max_short=int(r.short.max()), r_short_pma=rr("short"),
        sessions_keeping_all_of_a_bin=int(max(full_bin.values())),
        kept_in_weakest_half_pct=dict(median=round(float(r.kept_in_weakest_half.median()), 2),
                                      max=round(float(r.kept_in_weakest_half.max()), 2), r_pma=rr("kept_in_weakest_half")),
        weakest_kept_pct_r_pma=rr("weakest_kept_pct"),
        between_infant_similarity=dict(mean_jaccard=round(float(jac[iu2].mean()), 3)),
        edges_in_90pct_of_infants=round(float((share >= 0.9).sum() / kept_any.sum()), 3),
        edges_in_under_10pct=round(float(((share < 0.1) & kept_any).sum() / kept_any.sum()), 3),
    )


def sweep():
    OUT.mkdir(parents=True, exist_ok=True)
    U, P, part, dist = load()
    iu, b, edges = bins_of(dist)
    res = []
    for merge in (1, 2):
        bb = bins_merged(b, merge)
        for frac in (0.15, 0.18, 0.20, 0.22, 0.25):
            res.append(dict(merge_longest=merge, **scan(U, part, iu, bb, frac)))
            print(json.dumps(res[-1]), flush=True)
    (OUT / "sweep.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    import sys
    sweep() if "--sweep" in sys.argv else main()
