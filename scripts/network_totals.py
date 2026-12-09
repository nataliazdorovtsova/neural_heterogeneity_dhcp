"""Total edge weight and number of non-zero edges per session of a stack
(D24 addendum 2: covariates for the PLS sensitivity analysis).

    NH_RUN=w25 python scripts/network_totals.py --stack S.npy --participants P.csv

Writes results/<run>/network_totals.csv (session, dhcp_id, total_weight,
n_edges). Summary values only, per session.
"""

import argparse

import numpy as np
import pandas as pd

import paths
from scripts.build_bin10 import IU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True)
    ap.add_argument("--participants", required=True)
    ap.add_argument("--out", default="network_totals.csv", help="file name under results/<run>/")
    a = ap.parse_args()
    part = pd.read_csv(a.participants)
    S = np.load(a.stack, mmap_mode="r")
    W = np.stack([np.asarray(S[:, :, i], float)[IU] for i in range(S.shape[2])])
    out = pd.DataFrame(dict(session=part.session, dhcp_id=part.dhcp_id.astype(str),
                            total_weight=W.sum(1), n_edges=(W > 0).sum(1)))
    out.to_csv(paths.RESULTS / a.out, index=False)
    print(out.describe().round(2).to_string())


if __name__ == "__main__":
    main()
