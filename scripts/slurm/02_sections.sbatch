#!/bin/bash
#SBATCH --job-name=p3d_sections
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G

# Stage 2 of 3, one array task: warp, segment and detect nuclei in this task's
# share of the sections (every N_TASKS-th, starting at the task index).
# Sections already on disk are skipped, so a failed task can be resubmitted
# alone: sbatch ... --array=<index> (see README).
# submit_all.sh sets --array, --gpus, --cpus-per-task and --mem, which override
# the defaults above (sized for one H100 3g.40gb MIG slice).
set -euo pipefail
source "$REPO/scripts/slurm/common.sh"

# Record which GPU or MIG slice this task got, for checking the smoke run.
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
nvidia-smi -L || true

# UNI2-h from the Hugging Face cache under $P3HOME (README, step 3), not the
# Hub: passed through apptainer's clean environment by the APPTAINERENV_ prefix.
export APPTAINERENV_HF_HUB_OFFLINE=1

# Without DPT_CKPT, run_full.py uses the decoder shipped in the checkout.
seg=()
[[ -n ${DPT_CKPT:-} ]] && seg=(--seg-model "$DPT_CKPT")
p3d --stage sections ${seg[@]+"${seg[@]}"} \
    --task-index "$SLURM_ARRAY_TASK_ID" --n-tasks "$N_TASKS"
