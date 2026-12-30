# Data provenance

Everything in `data/` is a **copy**, made 2026-10-02, now owned by `nz01`.
Nothing in this project reads from or writes to a colleague's folder any more.

Source for all of it: **`/imaging/astle/ab15/Project 1`** (read-only; verified
unchanged after copying).

## What was copied

| Here | Copied from (under `Project 1`) | Size |
|---|---|---|
| `data/connectomes/perbin25_mst_n753/` | `results/connectomes qcs/perbin25_mst_n753_nbins10/` | 49 MB |
| `data/connectomes/unthresholded_n753/` | `results/connectomes qcs/unthresholded_n753/` | 49 MB |
| `data/behaviour_outcomes/` | `data/behavior/` | 1.5 MB |
| `data/participants_index/` | `data/participants/` | 396 KB |
| `data/atlases/` | `data/atlases_templates/*.nii.gz` (the 8 loose NIfTIs only) | 7 MB |
| `data/descriptives/` | `archive_not_in_use/connectome_threshold_tests/topology_perbin25_mst_n753_nbins10/` | 34 MB |

All 41 files verified byte-for-byte identical to source with `diff -r` / `cmp`.

**Added 2026-12-03 (D24, run `w25`):** `data/connectomes/consbin_plus_maxmst_n753_nbins10_keep25/`
(7 files, 49 MB) from `/imaging/astle/ab15/connectomes/consbin_plus_maxmst_n753_nbins10_keep25/`
(files dated 2026-12-01). Group consensus mask (1,001 edges: 25% kept within each
of 10 distance bins) ∪ each session's maximum-weight spanning tree; original µ
weights. All 7 files sha256-identical to source; `participants_with_index.csv`
is identical to the perbin25 one (same 753 sessions, same order).

### Checksums (sha256) of the files that matter

```
c4f95936d32988b2aa6dc4ab3c723252ed298ca51235fd22dc07bca46586dd10  connectomes/perbin25_mst_n753/weighted_perbin_retain25_mst.npy
2d2e9a231c1e02c4c94a5723dc3dc26a1f47893d9d6df6bce244b1359da998e7  connectomes/unthresholded_n753/mu_unthresholded_stack.npy
29cba2386bef805f55e5b9357a8639d57929baf252fa10ac2bc0a07456663847  connectomes/perbin25_mst_n753/participants_with_index.csv
d8d4905654ff521bbee68848b270c186430b05c088ae596d2471f4a3939abd31  connectomes/consbin_plus_maxmst_n753_nbins10_keep25/weighted_consbin_plus_maxmst_nbins10_keep25.npy
a44c085b980a30cf305a8644358cebee28869bcfa825f541845ba974eb9a08cd  connectomes/consbin_plus_maxmst_n753_nbins10_keep25/edge_mask_group_upper.npy
6111bbd137111d7d5fe3642ad6995423c3b3f7efb410d595a556f55c32f78fef  behaviour_outcomes/cbcl_clean.csv
53a22a495cfcc0694031520c82bdfb115f64e7d7abc1d162c38115c073579e5b  behaviour_outcomes/demographics.csv
51fd2da03815c8eb40e451321b14d2e9017f7713096c5d243b731720d07aba62  behaviour_outcomes/ecbq_clean.csv
c33c57a0eb9d8dc148cdf952e9f02c66514b8c16dbdcc067a8e5669fe8d91d12  descriptives/descriptives_topology_summary.csv
```

Re-check any time with `sha256sum -c` against this list.

## What was deliberately NOT copied

- **`data/atlases_templates/` in full — 23 GB.** Only the 8 loose `.nii.gz`
  atlas/template files (7 MB) were taken. The bulk is raw registration output
  (`Neonate/` 14 GB, `registration_aal90/` 4.8 GB, `dhcp_atlas_extended/`
  4.2 GB) which this project does not need. Reach for it in place if ever
  required.
- **`results/pls/` (8.5 MB)** — ab15's PLSC analysis output, not an input here.
- The raw pipeline trees (`final connectomes (scaleup_batalle_10M)/`,
  `derivatives_sc/`, `troubleshooting connectomes/`) — per-subject intermediates,
  hundreds of GB.

## ab15's 2026-10-01 renames

The folders were renamed again the day after this project was set up. Her
`README.md` and `PATH_MAP.md` still describe the *old* names, so they are stale:

| Was | Is now |
|---|---|
| `dHCP project` | `Project 1` |
| `results/connectomes/` | `results/connectomes qcs/` |
| `scaleup_batalle_10M/` | `final connectomes (scaleup_batalle_10M)/` |
| — | `troubleshooting connectomes/` (new) |

This broke the symlinks this project originally used — which is exactly why the
data is copied now rather than linked. Five dead symlinks remain in `data/`
(`behavior`, `participants`, `connectomes_perbin25_mst_n753`,
`connectomes_unthresholded_n753`, `atlases_templates`). They point at the old
`dHCP project` path, contain no data, and are harmless. They are superseded by
the real directories above and can be removed whenever convenient.

## Still missing: polygenic scores and the "dhcp2026" folder

**Not found.** Searched `/imaging` and `/home` for anything matching `dhcp2026`,
`dhcp*2026*`, `polygenic`, `pgs`, `prs` — nothing dHCP-related exists.

The polygenic-score material that does exist on `/imaging/astle` belongs to
other projects and other cohorts, not dHCP:

- `users/ts04/ALSPAC_Genetics/` — ALSPAC, PRSice IQ/education scores
- `am11/ABCD/pgs/`, `am11/talia_abcd/abcd_prs_external/` — ABCD
- `users/da04/Postdoc/pgs_dissim/`, `users/ai05/genetics/` — other work

None were copied. **Ask ab15 for the actual path** — the folder may be named
something else, may live outside `/imaging/astle`, or may not be readable with
current group permissions.

## History rewrite before publication (2026-10-22)

Before the repository was made public, its git history was rewritten so that
no version of any file contains:
- planning documents that are not ours to publish, or not yet: transcriptions
  of the study proposal, the methods supplement (with its review comments) and
  a colleague's unpublished first year report. These are kept locally in
  `notes/` and are git-ignored;
- references to review comments by number, now "raised in review";
- the name of the restricted access group for the genetic data;
- a colleague's unpublished project names.

At the same time, 23 commits authored with the cluster address were
re-attributed to the author's own email. Code and every other document are
otherwise unchanged.

Rewriting changes commit IDs, and every provenance record in
`results/provenance/` stores the commit it ran on. **`COMMIT_MAP.tsv` maps
each original commit ID to its published one**, so a record written before
publication can still be traced to its code. The original history is preserved
as a git bundle outside the repository
(`neural_heterogeneity_dhcp_backups/pre_public_rewrite_2026-10-22.bundle`).

Participant-level files (`results/`, `data/`) have never been committed.

**Added 2026-12-30 (fixed-count rebuild, PIPELINE.md open point 1):**
`data/atlases/shi2011_aal90.mat`, copied from `/imaging/astle/am11/atlases/shi2011/aal90.mat`
(dated 2022-10-31). The neonatal AAL90 centroids (`coor_neonate`) that Anchal's
per-bin thresholding uses for its distance bins (`build_perbin_mst_stack.py`).
sha256 `b159963cc161b6fc35f27ec00c3658d72cff536c7677fff355ed1a9947f0a8b8`, identical to source.

**Added 2026-12-30 (D31):** `data/connectomes/perbin25fix_mst_n753_nbins9/` and
`perbin20fix_mst_n753_nbins9/`, **built here** (not copied) by
`scripts/build_fixed_count_stack.py` from `unthresholded_n753/mu_unthresholded_stack.npy`
and `atlases/shi2011_aal90.mat`. Method, checks and sha256 in each folder's README.md.
