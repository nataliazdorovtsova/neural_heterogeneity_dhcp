"""Central pointers to this project's data.

Everything lives inside data/ as a local copy owned by nz01 (copied 2026-10-02
from /imaging/astle/ab15/Project 1). Nothing here reads from a colleague's
folder, so their reorganising cannot break this project and we cannot touch
their files. See DATA_PROVENANCE.md for sources and checksums.
"""

import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent

DATA = PROJECT / "data"

# --- analysis runs (DECISIONS.md D18) -----------------------------------------
# Each run is the whole pipeline on one primary feature set. The original run
# ("v1": Onnela clustering normalised by each infant's maximum weight) lives in
# results/ and figures/. Any other run writes to results/<run>/ and
# figures/<run>/, whose cohort/ and features/ are symlinks to the shared ones,
# so a new run never overwrites an earlier one. Select with NH_RUN=<run>.
RUNS = {"v1": "perbin25_mst",          # Onnela clustering, per-infant max normalisation
        "d18": "perbin25_mst_cl",      # clustering with one normaliser for every infant
        "bin10": "bin10_comm_avg_lobe",       # D19: binarised, communicability, 12 lobes
        "bin10_no7": "bin10_comm_avg_lobe",   # D19 check: without the 7 orbitofrontal-low infants
        "w25": "w25_comm_lobe",               # D24: weighted communicability, Anchal's fixed-density
                                              # rebuild, 12 lobes; own family-grouped cohort
        "o25": "o25_comm_lobe",               # D25: as w25 on each infant's own 25% network
                                              # (perbin25_mst, no shared mask); w25's cohort
        "nx25": "nx25_comm_lobe",             # D28: networkx subgraph centrality (binary) on the o25
                                              # networks; Anchal's PLS covariates
        "fx25": "fx25_comm_lobe",             # D32: nx.communicability (binary, mean to other regions)
                                              # on the fixed-count 25% networks (D31)
        "fx20": "fx20_comm_lobe"}             # D32 check: the same on the fixed-count 20% networks
RUN = os.environ.get("NH_RUN", "v1")
if RUN not in RUNS:
    raise ValueError(f"NH_RUN={RUN!r}: expected one of {sorted(RUNS)}")
FEATURE_SET = RUNS[RUN]
RESULTS = PROJECT / "results" if RUN == "v1" else PROJECT / "results" / RUN
# Figures (2026-12-31, Natalia): the current run's figures sit directly in
# figures/; its threshold check in figures/<run>/; every other run in
# figures/archive/<run>/. When the current run changes, move the old run's
# figures to figures/archive/<run>/ and update these two names.
CURRENT_RUN = "fx25"
CURRENT_CHECKS = ("fx20",)
if RUN == CURRENT_RUN:
    FIGURES = PROJECT / "figures"
elif RUN in CURRENT_CHECKS:
    FIGURES = PROJECT / "figures" / RUN
else:
    FIGURES = PROJECT / "figures" / "archive" / RUN
# A run may drop named infants (a sensitivity check): results/<run>/excluded_infants.csv
# with a dhcp_id column. scripts/run_spec.load() applies it, so every model fit,
# selection and baseline in that run sees the same infants.
EXCLUDE = RESULTS / "excluded_infants.csv"

# --- connectomes: AAL90 streamline-count (mu) stacks, shape (90, 90, 753) ----
CONNECTOMES = DATA / "connectomes" / "perbin25_mst_n753"      # primary
CONNECTOMES_UNTHRESH = DATA / "connectomes" / "unthresholded_n753"

STACK = CONNECTOMES / "weighted_perbin_retain25_mst.npy"
STACK_UNTHRESH = CONNECTOMES_UNTHRESH / "mu_unthresholded_stack.npy"

# subject_index aligns with the third axis of the stack it sits beside
PARTICIPANTS = CONNECTOMES / "participants_with_index.csv"
PARTICIPANTS_UNTHRESH = CONNECTOMES_UNTHRESH / "participants_with_index.csv"

# QC for the thresholding variants
QC_SUMMARY = CONNECTOMES / "qc_summary_with_nbins.csv"
SESSION_STATS = CONNECTOMES / "session_connectivity_stats.csv"

# --- behaviour and demographics ---------------------------------------------
BEHAVIOUR = DATA / "behaviour_outcomes"
DEMOGRAPHICS = BEHAVIOUR / "demographics.csv"   # birth weight, head circ., dMRI QC
CBCL = BEHAVIOUR / "cbcl_clean.csv"             # 18-month CBCL t-scores
ECBQ = BEHAVIOUR / "ecbq_clean.csv"             # ECBQ temperament scales

# --- topology descriptives for the final stack (ab15's, for cross-checking) --
DESCRIPTIVES = DATA / "descriptives" / "descriptives_topology_summary.csv"
DESCRIPTIVES_SUBJECTS = DATA / "descriptives" / "combined_df_dhcp_with_ids.csv"

# --- atlases and templates ---------------------------------------------------
ATLAS_DIR = DATA / "atlases"
AAL90 = ATLAS_DIR / "AAL90_in_GA40.nii.gz"

# --- polygenic scores: READ IN PLACE, DO NOT COPY ---------------------------
# These live behind a restricted five-person access group
# (nz01, ab15, da02, fp02, yh03). This project sits on /imaging/astle, readable
# by the whole cbsu-fs-astle-lab group, which is far wider. Copying genotype-
# derived data across that boundary would widen access beyond who is authorised
# under the dHCP 2026 agreement. Read from these paths; do not mirror them into
# data/. See DECISIONS.md.
DHCP2026 = Path("/imaging/projects/external/dHCP_2026")
PRS = DHCP2026 / "data" / "genetics_qc" / "prs" / "dhcp_prs_all.csv"

# Wider dHCP 2026 release, also read-in-place: participant enrolment, imaging,
# genomics (incl. methylation), 18-month follow-up at source (CBCL + ECBQ,
# possibly more complete than the cleaned copies in data/behaviour_outcomes),
# eye tracking, clinical details.
DHCP2026_DATA = DHCP2026 / "data"

# Ancestry principal components, same controlled area — READ IN PLACE.
# Two sets exist. dhcp_prs_all.csv has exactly 569 rows and the EUR eigenvec has
# exactly 569 individuals: the PRS are already restricted to the
# European-ancestry subset, so the EUR PCs are the ones that match them.
_PLINK = DHCP2026_DATA / "genetics_qc" / "plink" / "dhcp_imputed"
ANCESTRY_PCS = _PLINK / "dhcp.hg19.EUR.eigenvec"       # use with PRS (n=569)
ANCESTRY_PCS_ALL = _PLINK / "dhcp.hg19.eigenvec"       # all genotyped (n=766)
ANCESTRY_EIGENVAL = _PLINK / "dhcp.hg19.eigenval"
