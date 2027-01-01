"""Bootstrap stability of the step 3b axes (S48), from the saved resamples; no refitting.
Read-only: loads results/<run>/scale/{final.npz,boot/chunk*.npz}; writes nothing in the project."""
import sys, glob, json
sys.path.insert(0, "/imaging/astle/natalia/neural_heterogeneity_dhcp")
import numpy as np, pandas as pd, jax.numpy as jnp
import paths
from features import standardise
from model import mfa_scale as ms, splines
from scripts.run_spec import load, clean_covariates
from scripts.build_bin10 import GROUP_NAMES
from scripts.summarise_scale import eig, load_params, OUT

layer, q, p = load_params(OUT / "final.npz")
coh, X = load()
mu_x, sd_x = X.mean(0), X.std(0)
curve = ms.curve_of(p.g)
z40 = ms.scale_design([40.0], curve=curve)
ev, V = eig(np.asarray(ms.covariance(p, z40, layer, q)))

allc = clean_covariates(pd.read_csv(paths.RESULTS / "cohort" / "cohort.csv"))
feat = np.load(paths.RESULTS / "features" / f"{paths.FEATURE_SET}.npz")["X"]
prim = allc.in_primary.values.astype(bool)
ac, Xa = allc[prim].reset_index(drop=True), feat[prim]
ta = ac.scan_age.values
Ba, Za = splines.basis(ta), ms.scale_design(ta, curve=curve)

def scores(pp, VV):
    E = (Xa - mu_x) / sd_x - Ba @ np.asarray(pp.beta)
    Cs = np.array([np.asarray(ms.covariance(pp, z, layer, q)) for z in Za])
    out = np.empty((len(ta), q))
    for k in range(q):
        var_k = np.einsum("d,nde,e->n", VV[:, k], Cs, VV[:, k])
        out[:, k] = E @ VV[:, k] / np.sqrt(var_k)
    return out

S0 = scores(p, V)
pos = pd.read_csv(paths.RESULTS / "positions_scaled.csv")
chk = [np.corrcoef(S0[:, k], pos[f"axis{k+1}"])[0, 1] for k in range(q)]

reps = []
for f in sorted(glob.glob(str(OUT / "boot" / "chunk*.npz"))):
    z = np.load(f)
    reps += [{k: z[k][i] for k in ms.Params._fields} for i in range(len(z["g"])) if z["ok"][i]]

same_pos, best, best_rank, r_scores, evb_all, L_all = [], [], [], [], [], []
for r in reps:
    pb = ms.Params(**{k: jnp.asarray(v) for k, v in r.items()})
    zb = ms.scale_design([40.0], curve=ms.curve_of(pb.g))
    evb, Vb = eig(np.asarray(ms.covariance(pb, zb, layer, q)))
    C = np.abs(V[:, :q].T @ Vb[:, :q])            # |cos| original axis i vs boot axis j
    same_pos.append(np.diag(C)); best.append(C.max(1)); best_rank.append(C.argmax(1))
    sign = np.sign((Vb[:, :q] * V[:, :q]).sum(0))
    Vb_al = Vb[:, :q] * sign
    L_all.append(Vb_al * np.sqrt(evb[:q])); evb_all.append(evb[:q + 1] / evb.sum())
    Sb = scores(pb, Vb_al)
    r_scores.append([np.corrcoef(S0[:, k], Sb[:, k])[0, 1] for k in range(q)])

same_pos, best, best_rank = np.array(same_pos), np.array(best), np.array(best_rank)
r_scores, evb_all, L_all = np.array(r_scores), np.array(evb_all), np.array(L_all)
pct = lambda a: np.percentile(a, [2.5, 50, 97.5], axis=0).round(3).tolist()
L = V[:, :q] * np.sqrt(ev[:q]); ci = np.percentile(L_all, [2.5, 97.5], axis=0)
out = dict(run=paths.RUN, n_boot=len(reps), check_scores_vs_positions_file=np.round(chk, 4).tolist(),
           share=np.round(ev[:q] / ev.sum(), 4).tolist(),
           share_boot_median_lo_hi=pct(evb_all[:, :q]),
           cos_same_rank_median_lo_hi=pct(same_pos),
           frac_cos_same_rank_gt_0p9=(same_pos > 0.9).mean(0).round(3).tolist(),
           frac_best_match_at_same_rank=[float((best_rank[:, k] == k).mean()) for k in range(q)],
           cos_best_any_rank_median_lo_hi=pct(best),
           r_scores_median_lo_hi=pct(r_scores),
           axis4_loadings={GROUP_NAMES[d]: [round(float(L[d, 3]), 3), round(float(ci[0, d, 3]), 3), round(float(ci[1, d, 3]), 3),
                                            bool(ci[0, d, 3] > 0 or ci[1, d, 3] < 0)] for d in range(len(GROUP_NAMES))})
print(json.dumps(out, indent=1))
