"""Fixed-count per-bin + MST connectome stacks (DECISIONS D31).

    python scripts/build_fixed_count_stack.py --pct 25
    python scripts/build_fixed_count_stack.py --pct 20

Anchal's per-bin method (build_perbin_mst_stack.py; reproduced exactly by
scripts/check_fixed_count_threshold.py) with two changes:
1. the quota in each distance bin is round(pct x ALL possible edges in the bin),
   the same for every infant (Anchal: pct x the infant's own nonzero edges);
2. the two longest of the 10 equal-width bins (> 79 mm) are one bin
   (9 bins; the longest bin alone had 37 possible edges).
Each infant keeps their strongest nonzero edges up to the quota in each bin
(fewer if they have fewer nonzero edges there), plus their own maximum-weight
spanning tree. Original mu weights are kept.

Writes data/connectomes/perbin<pct>fix_mst_n753_nbins9/:
  weighted_perbin<pct>fix_mst.npy   (90, 90, 753), same session order as Anchal's stacks
  participants_with_index.csv      copy of the perbin25_mst one
  session_stats.csv                edges, MST additions, shortfall per session
  README.md
"""

import argparse
import hashlib
import json
import shutil

import numpy as np
import pandas as pd
from scipy.sparse import csgraph

import paths
from scripts.check_fixed_count_threshold import load, bins_of, bins_merged, mst_mask, keep_topk

MERGE_LONGEST = 2


def build(pct):
    U, P, part, dist = load()
    iu, b10, edges_mm = bins_of(dist)
    b = bins_merged(b10, MERGE_LONGEST)
    ids = sorted(int(x) for x in set(b[b >= 0]))
    assert (b >= 0).all()
    n_possible = {i: int((b == i).sum()) for i in ids}
    quota = {i: max(1, int(round(pct / 100 * n_possible[i]))) for i in ids}
    n, S = U.shape[0], U.shape[2]
    out = np.zeros_like(U)
    rows = []
    for s in range(S):
        A = U[:, :, s]
        w = A[iu]
        mst = mst_mask(A)[iu]
        keep, short, per_bin = np.zeros(w.shape, bool), 0, {}
        for i in ids:
            idx = np.where((b == i) & (w > 0))[0]
            k = min(quota[i], idx.size)
            short += quota[i] - k
            if k:
                keep[keep_topk(w, idx, k)] = True
            per_bin[i] = int(k)
        allk = keep | mst
        M = np.zeros((n, n))
        M[iu] = np.where(allk, w, 0.0)
        M = M + M.T
        # checks
        assert np.allclose(M, M.T) and not np.diag(M).any()
        assert (M[iu][allk] > 0).all(), "a kept edge has zero weight"
        assert np.array_equal(M[iu][allk], w[allk]), "weights changed"
        ncomp = csgraph.connected_components(M > 0, directed=False)[0]
        assert ncomp == 1, f"session {s}: {ncomp} components"
        for i in ids:
            assert (keep & (b == i)).sum() == per_bin[i]
        out[:, :, s] = M
        rows.append(dict(subject_index=int(part.subject_index[s]), scan_age=float(part.scan_age[s]),
                         n_edges=int(allk.sum()), n_quota_edges=int(keep.sum()),
                         mst_added=int((mst & ~keep).sum()), shortfall=int(short),
                         density=float(allk.sum() / len(w))))
    r = pd.DataFrame(rows)
    d = paths.DATA / "connectomes" / f"perbin{pct}fix_mst_n753_nbins9"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"weighted_perbin{pct}fix_mst.npy"
    if f.exists():                                   # never overwrite: an existing stack must be identical
        assert np.array_equal(np.load(f), out), f"{f} exists and differs; not overwritten"
        print(f"{f} exists and is identical to this build", flush=True)
    else:
        np.save(f, out)
    shutil.copy2(paths.CONNECTOMES / "participants_with_index.csv", d / "participants_with_index.csv")
    r.to_csv(d / "session_stats.csv", index=False)
    sha = hashlib.sha256(f.read_bytes()).hexdigest()
    rr = lambda c: float(np.corrcoef(r[c], r.scan_age)[0, 1])
    stats = dict(
        pct=pct, bins_mm=[round(float(x), 2) for x in np.r_[edges_mm[:NB_KEEP], edges_mm[-1]]],
        n_possible=n_possible, quota=quota, quota_total=int(sum(quota.values())),
        edges=dict(min=int(r.n_edges.min()), median=float(r.n_edges.median()), max=int(r.n_edges.max()), r_pma=round(rr("n_edges"), 3)),
        mst_added=dict(min=int(r.mst_added.min()), max=int(r.mst_added.max())),
        sessions_short=int((r.shortfall > 0).sum()), max_shortfall=int(r.shortfall.max()),
        sha256=sha)
    (d / "build_summary.json").write_text(json.dumps(stats, indent=1))
    readme = f"""# Fixed-count per-bin {pct}% + MST connectomes (n = 753 sessions)

Built {pd.Timestamp.now():%Y-%m-%d} by `scripts/build_fixed_count_stack.py --pct {pct}` (DECISIONS D31).

**Method.** Anchal Bhaskar's per-bin + MST thresholding
(`Project 1/scripts/final_connectomes_and_pls/connectomes/build_perbin_mst_stack.py`),
from `data/connectomes/unthresholded_n753/mu_unthresholded_stack.npy`, with two changes:
1. **Fixed count:** in each distance bin every infant keeps their strongest
   nonzero edges up to round({pct}% x all possible edges in the bin), the same
   quota for everyone. (Anchal: {pct}% of the infant's own nonzero edges, so the
   count varied with age.)
2. **Bins:** Euclidean distance between the neonatal AAL90 centroids
   (`data/atlases/shi2011_aal90.mat`, `coor_neonate`), 10 equal-width bins as
   Anchal, with the two longest (> {edges_mm[NB_KEEP - 1]:.1f} mm) merged: 9 bins.
Plus each infant's maximum-weight spanning tree. Original µ (FBC) weights.

**Check.** The same code without change 1 and 2 reproduces Anchal's
`perbin25_mst_n753` stack exactly (753 / 753 sessions;
`scripts/check_fixed_count_threshold.py`). Every session: symmetric, zero
diagonal, weights unchanged, connected (one component).

| | value |
|---|---|
| quota per bin | {', '.join(str(quota[i]) for i in ids)} (total {sum(quota.values())}) |
| edges per session | {r.n_edges.min()}–{r.n_edges.max()} (median {r.n_edges.median():.0f}); r with PMA = {rr('n_edges'):.2f} |
| MST edges outside the quota | {r.mst_added.min()}–{r.mst_added.max()} |
| sessions short of a quota | {(r.shortfall > 0).sum()} (at most {r.shortfall.max()} edges) |

Files: `weighted_perbin{pct}fix_mst.npy` (90 x 90 x 753, session order as
`participants_with_index.csv`, identical to the perbin25_mst one),
`session_stats.csv`, `build_summary.json`.
sha256 of the stack: `{sha}`
"""
    (d / "README.md").write_text(readme)
    print(json.dumps(stats, indent=1))


NB_KEEP = 10 - MERGE_LONGEST + 1   # bin edges kept before the outer edge; edges_mm[NB_KEEP - 1] starts the merged bin

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pct", type=int, required=True)
    build(ap.parse_args().pct)
