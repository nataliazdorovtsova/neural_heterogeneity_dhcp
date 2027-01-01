"""Step 4 predictors on axes 4-7 of the step 3b model (S48; step 4 itself tests axes 1-3).
Read-only. Run with NH_RUN=<run> in a SLURM job."""
import sys, os
sys.path.insert(0, "/imaging/astle/natalia/neural_heterogeneity_dhcp/scripts")
sys.path.insert(0, "/imaging/astle/natalia/neural_heterogeneity_dhcp")
import pandas as pd, numpy as np
import run_bin10_step4 as s4
d = s4.load_data("positions_scaled.csv")
rows = []
for ax in ["axis4", "axis5", "axis6", "axis7"]:
    for pred in s4.BIO + s4.ARTEFACT + s4.EXPLORATORY:
        r = s4.fit_one(d, ax, pred, ())
        rows.append(dict(outcome=ax, predictor=pred, **r))
out = pd.DataFrame(rows)
out["r_pma"] = np.nan
for ax in ["axis4", "axis5", "axis6", "axis7"]:
    out.loc[out.outcome == ax, "r_pma"] = np.corrcoef(d[ax], d.scan_age)[0, 1]
pd.set_option("display.width", 200)
print(os.environ["NH_RUN"]); print(out[["outcome", "predictor", "beta", "lo", "hi", "p", "n", "r_pma"]].round(4).to_string())
