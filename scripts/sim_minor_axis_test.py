"""Can the step 3 permutation test find a small real axis next to a dominant one? (S49)

    NH_RUN=fx25 python scripts/sim_minor_axis_test.py [--n-sim 500]

Step 3 (scripts/permutation_null.py, Horn's parallel analysis) compares each
axis's *share* of the total variance with the shares from data whose lobes were
shuffled independently. In shuffled data no axis dominates, so every null share
is near 1/12 (95th percentile 0.09-0.11 at every rank). After one axis takes
> 90% of the variance, a later axis has a share of well under 0.1 even when it
is real, so it cannot pass, whatever its size relative to the noise left after
the earlier axes. This script measures that, and compares a sequential test
that asks the right question for axis k: is it bigger than expected if only
axes 1..k-1 existed?

Truth: the covariance of the step 3b model at 40 weeks, C40 (12 lobes,
standardised units), with its eigenvalues lam_1 >= ... >= lam_12.
  A  "axis 4 real":   data ~ N(0, C40), n = number of training infants
  B  "only 3 axes":   the top 3 eigen-components of C40 + the remaining
                      diagonal (each lobe's leftover variance, independent
                      across lobes): no 4th shared direction exists
Each simulated dataset is tested in two ways, on its sample covariance:
  parallel analysis (as step 3): share of eigenvalue k vs the 95th percentile
      of the shares at rank k (p_rank) and at rank 1 (p_fwe, as reported) in
      200 column-shuffled copies of the same dataset;
  sequential parametric test (revised parallel analysis; Green et al. 2012,
      Educ Psychol Meas 72:357): null for rank k = a maximum-likelihood factor
      analysis with k-1 factors fitted to the dataset (C0 = Lambda Lambda' +
      Psi; k = 1: Psi only); 200 Gaussian datasets from C0; p = share of null
      lam_k >= observed lam_k. (A first version used the top k-1
      eigen-components + the leftover diagonal; that null spreads the leftover
      variance over all 12 directions, is too small, and rejected 100% of the
      time when only 3 axes existed. Not used.)
The sequential test is also applied to the real data: the 12 age-adjusted,
spread-scaled lobe z-scores of positions_scaled.csv, training infants, the D20
seven excluded.

Shortcut, stated: the pipeline takes shares from the fitted model's covariance;
here they come from the sample covariance (checked against the model's shares
on the real data, printed as 'model vs sample shares'). The Gaussian null
assumes normal residuals.

Writes results/<run>/scale/minor_axis_test.json.
"""

import argparse
import json

import numpy as np
import pandas as pd

import paths
from scripts.build_bin10 import GROUP_NAMES

SEED = 49_000
N_NULL = 200
K_MAX = 7


def eig_desc(S):
    return np.linalg.eigvalsh(S)[::-1]


def pa_test(X, rng, n_perm=N_NULL):
    """Step 3's logic on a sample covariance: shares vs column-shuffled shares."""
    ev = eig_desc(np.cov(X.T)); share = ev / ev.sum()
    null = np.empty((n_perm, len(ev)))
    for i in range(n_perm):
        e = eig_desc(np.cov(rng.permuted(X, axis=0).T)); null[i] = e / e.sum()
    p_rank = (1 + (null >= share).sum(0)) / (n_perm + 1)
    p_fwe = (1 + (null[:, [0]] >= share).sum(0)) / (n_perm + 1)
    return share, p_rank, p_fwe


def seq_test(X, rng, k_max=K_MAX, n_null=N_NULL):
    """Sequential parametric test; p for ranks 1..k_max (all computed; read in order)."""
    from sklearn.decomposition import FactorAnalysis
    n, D = X.shape
    S = np.cov(X.T)
    w = eig_desc(S)
    p = []
    for k in range(1, k_max + 1):
        if k == 1:
            C0 = np.diag(np.diag(S))
        else:
            C0 = FactorAnalysis(n_components=k - 1, max_iter=5000, tol=1e-8,
                                random_state=0).fit(X).get_covariance()
        L = np.linalg.cholesky(C0)
        null = np.array([eig_desc(np.cov((rng.standard_normal((n, D)) @ L.T).T))[k - 1]
                         for _ in range(n_null)])
        p.append((1 + (null >= w[k - 1]).sum()) / (n_null + 1))
    return np.array(p)


def first_fail(p, alpha=0.05):
    """Number of axes retained by the sequential rule (stop at the first p >= alpha)."""
    for i, v in enumerate(p):
        if v >= alpha:
            return i
    return len(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sim", type=int, default=500)
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)

    # truth: the step 3b model's covariance at 40 weeks
    from model import mfa_scale as ms
    from scripts.summarise_scale import load_params, OUT
    layer, q, prm = load_params(OUT / "final.npz")
    z40 = ms.scale_design([40.0], curve=ms.curve_of(prm.g))
    C40 = np.asarray(ms.covariance(prm, z40, layer, q))
    lam, U = np.linalg.eigh(C40); lam, U = lam[::-1], U[:, ::-1]

    # real data
    pos = pd.read_csv(paths.RESULTS / "positions_scaled.csv")
    tr = pos[(pos.split == "train") & ~pos.low7.astype(bool)]
    Xr = tr[[f"z_{g}" for g in GROUP_NAMES]].values
    Xr = Xr - Xr.mean(0)
    n = len(Xr)
    ev_r = eig_desc(np.cov(Xr.T))
    real = dict(n=n, model_share=(lam / lam.sum())[:K_MAX].round(4).tolist(),
                sample_share=(ev_r / ev_r.sum())[:K_MAX].round(4).tolist())
    sh, pr, pf = pa_test(Xr, rng, n_perm=1000)
    real["parallel_p_rank"] = pr[:K_MAX].round(4).tolist()
    real["parallel_p_fwe"] = pf[:K_MAX].round(4).tolist()
    real["sequential_p"] = seq_test(Xr, rng, n_null=1000).round(4).tolist()
    real["sequential_n_axes"] = first_fail(real["sequential_p"])

    out = dict(run=paths.RUN, n_sim=a.n_sim, n=n, truth_share=(lam / lam.sum())[:K_MAX].round(4).tolist(),
               real=real, scenarios={})
    top3 = (U[:, :3] * lam[:3]) @ U[:, :3].T
    truths = {"A_axis4_real": C40, "B_only_3_axes": top3 + np.diag(np.diag(C40 - top3))}
    for name, Ct in truths.items():
        L = np.linalg.cholesky(Ct + 1e-10 * np.eye(len(lam)))
        pa_rank, pa_fwe, sq, nax = [], [], [], []
        for _ in range(a.n_sim):
            X = rng.standard_normal((n, len(lam))) @ L.T
            _, pr, pf = pa_test(X, rng)
            p = seq_test(X, rng)
            pa_rank.append(pr[:K_MAX]); pa_fwe.append(pf[:K_MAX]); sq.append(p); nax.append(first_fail(p))
        pa_rank, pa_fwe, sq, nax = map(np.array, (pa_rank, pa_fwe, sq, nax))
        out["scenarios"][name] = dict(
            parallel_pass_rank=(pa_rank < 0.05).mean(0).round(3).tolist(),
            parallel_pass_fwe=(pa_fwe < 0.05).mean(0).round(3).tolist(),
            sequential_pass_each=(sq < 0.05).mean(0).round(3).tolist(),
            sequential_retains_ge4=float((nax >= 4).mean()),
            sequential_n_axes_counts={int(k): int(v) for k, v in zip(*np.unique(nax, return_counts=True))})
    f = OUT / "minor_axis_test.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
