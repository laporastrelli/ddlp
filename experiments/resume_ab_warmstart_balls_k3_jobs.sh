#!/usr/bin/env bash
# Submit full-state resumes for the balls-K3 A/B warm-start pair.

set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SUBMITTER="${AB_MATRIX_SUBMITTER:-${REPO}/experiments/submit_ab_warmstart_2x4_jobs.sh}"
CELL="all"
DRY_RUN=0
MAIL_USER="${SLURM_MAIL_USER:-lr4617}"

usage() {
  cat <<'EOF'
Usage: experiments/resume_ab_warmstart_balls_k3_jobs.sh [options]

Submits full-state continuation jobs using each run's
saves/stage1_native_last.pth checkpoint.

Options:
  --cell all|A_warmstart|B_warmstart
  --mail-user ADDRESS       Empty disables email
  --dry-run
  -h, --help
EOF
}

while (($#)); do
  case "$1" in
    --cell) CELL="$2"; shift 2 ;;
    --mail-user) MAIL_USER="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "${CELL}" in
  all|A_warmstart|B_warmstart) ;;
  *) echo "invalid --cell" >&2; exit 2 ;;
esac

command=(
  "${SUBMITTER}"
  --dataset balls
  --k 3
  --cell "${CELL}"
  --mode resume
  --validation full
  --mail-user "${MAIL_USER}"
)
if ((DRY_RUN)); then
  command+=(--dry-run)
fi
exec "${command[@]}"
