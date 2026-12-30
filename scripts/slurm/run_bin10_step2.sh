#!/bin/bash
# Step 2 of RESEARCH_PLAN_BIN10.md: model selection on the 12 lobe features
# (DECISIONS.md D19). Two runs, same settings:
#   bin10       all training infants
#   bin10_no7   without the 7 orbitofrontal-low infants (the D19 check; no validation)
#
#   bash scripts/slurm/run_bin10_step2.sh --dry-run
#   bash scripts/slurm/run_bin10_step2.sh
#
#   1 cv       K = 1, 2 at q = 0-7 (D = 12, so q <= 7 is identifiable), 1000 sweeps, 20 starts
#              (q = 0-6 for bin10, bin10_no7 and w25; w25 added q = 7 afterwards, S43)
#   2 select   paired comparison, 1-SE rule, sweep summary
#   3 final    full-training fits of the selected model and the runner-up
#   4 valid    validation set, bin10 only (a third look, flagged as such)
set -euo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUBMIT="${PROJECT}/scripts/slurm/submit.sh"
DRY=()
[[ "${1:-}" == "--dry-run" ]] && DRY=(--dry-run)

jid() {
  local out; out=$(bash "$SUBMIT" "$@" "${DRY[@]}")
  echo "$out" >&2
  if (( ${#DRY[@]} )); then echo "DRY$RANDOM"; else echo "$out" | awk '/^submitted array job/ {print $4}'; fi
}

# NH_PIPE_AFTER=<jobid>: the cv array waits for that job (e.g. the feature build)
# NH_CV_NITER: sweeps per cross-validation fit and per final fit (default 1000; D32: 5000);
#   compare_models.py reads it too, to pick the records with that budget
for RUN in ${NH_PIPE_RUNS:-bin10 bin10_no7}; do   # NH_PIPE_RUNS=w25 for run w25
  R="export NH_RUN=${RUN}; export NH_CV_NITER=${NH_CV_NITER:-1000};"
  CV=$(jid --name ${RUN}_cv --tasks 16 --cpus 4 --mem 8G --concurrent 16 ${NH_PIPE_AFTER:+--after $NH_PIPE_AFTER} \
    --cmd "$R K=(1 1 1 1 1 1 1 1 2 2 2 2 2 2 2 2); Q=(0 1 2 3 4 5 6 7 0 1 2 3 4 5 6 7); python scripts/run_spec.py --n-iter ${NH_CV_NITER:-1000} --K \${K[\$SLURM_ARRAY_TASK_ID]} --q \${Q[\$SLURM_ARRAY_TASK_ID]}")
  SEL=$(jid --name ${RUN}_select --tasks 1 --cpus 2 --mem 8G --after "$CV" \
    --cmd "$R python scripts/compare_models.py && python scripts/collect_sweep.py")
  # third task: the one-group model at the selected q, which step 3 uses when K = 2 is selected
  FIN=$(jid --name ${RUN}_final --tasks 3 --cpus 4 --mem 8G --concurrent 3 --after "$SEL" \
    --cmd "$R A=('--from-selection selected' '--from-selection runner_up' 'K1SEL'); if [[ \${A[\$SLURM_ARRAY_TASK_ID]} == K1SEL ]]; then python scripts/fit_final.py --skip-existing --n-iter \${NH_CV_NITER} --K 1 --q \$(python scripts/selected_q.py); else python scripts/fit_final.py --skip-existing --n-iter \${NH_CV_NITER} \${A[\$SLURM_ARRAY_TASK_ID]}; fi")
  if [[ "$RUN" == "bin10" || "$RUN" == "w25" ]]; then
    VAL=$(jid --name ${RUN}_valid --tasks 1 --cpus 2 --mem 8G --after "$FIN" \
      --cmd "$R python scripts/validate_once.py")
    echo "$RUN: cv $CV -> select $SEL -> final $FIN -> valid $VAL" >&2
  else
    echo "$RUN: cv $CV -> select $SEL -> final $FIN" >&2
  fi
done
