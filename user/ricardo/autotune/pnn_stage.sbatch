#!/usr/bin/env bash
# Generic single-job stage used by autotune_pnn.py: icp training, pnn training, or pnn validation (loss + closure plots).
# Usage (from repo root): sbatch [--time ... --qos ... --job-name ...] user/ricardo/nnlo_reweighting/pnn_stage.sbatch <icp|pnn|validate> <config> <job_id> [extra flags]
# Stage validate needs the env vars PNN_ROOT (model dir holding the PNN job folders) and PREFIX (loss plot sub-folder).
# Also runs outside Slurm in an interactive shell: bash user/ricardo/nnlo_reweighting/pnn_stage.sbatch <stage> <config> <job_id>
#SBATCH --job-name=pnn_stage
#SBATCH --partition=c
#SBATCH --qos=short
#SBATCH --time=08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=user/ricardo/logs/autotune/%x-%j.out
#SBATCH --error=user/ricardo/logs/autotune/%x-%j.err
set -euo pipefail

STAGE="$1"; CONFIG="$2"; JOB_ID="$3"; shift 3
NUM_CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"

# submitted with --export=NONE: build the whole environment here instead of inheriting it from the submitting shell
# (an inherited EESSI python on PATH or an already "active" conda env otherwise wins over the conda env)
export PATH=/usr/bin:/bin
export USER="$(id -un)"          # read by common/user.py
export CERN_USER=rcoelhob        # read by common/syncer.py
cd /users/ricardo.barrue/nsbi_gluon_pdf/GOLLUM
ENV_DIR=/groups/hephy/cms/robert.schoefbeck/conda/envs/hephy-ml-gpu-2
source /software/system/miniforge3/miniforge3-26.7.2-0/etc/profile.d/conda.sh
set +u; conda activate "$ENV_DIR"; set -u
echo "python: $(which python) ($(python -c 'import sys; print(sys.version.split()[0])'))"

export OMP_NUM_THREADS="$NUM_CPUS"
export TF_NUM_INTRAOP_THREADS="$NUM_CPUS"
export TF_NUM_INTEROP_THREADS=2

echo "[$(date)] $STAGE on $(hostname): $CONFIG --job $JOB_ID $*"
case "$STAGE" in
  icp) python -u ML/ICP/icp_training.py "$CONFIG" --job "$JOB_ID" "$@" ;;
  pnn) python -u ML/PNN/pnn_training.py "$CONFIG" --job "$JOB_ID" "$@" ;;
  validate)
    python -u ML/PNN/plot_loss_curve.py --root-dir "${PNN_ROOT:?}" --version-prefix "${PREFIX:?}" --jobs "$JOB_ID"
    python -u ML/PNN/pnn_training_closure_mpl.py "$CONFIG" --job "$JOB_ID" "$@"
    ;;
  *) echo "Unknown stage '$STAGE' (expected icp, pnn or validate)" >&2; exit 1 ;;
esac
echo "[$(date)] done"
