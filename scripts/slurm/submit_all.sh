#!/bin/bash
# Submit a staged run as chained Slurm jobs. RUN in the env file picks what
# the run produces:
#
#   RUN=tissue (default)  the tissue-class volume and its quantification
#     1. register       CPU        VALIS over the whole stack
#     2. sections       GPU array  N_TASKS tasks, each warping, segmenting and
#                                  detecting nuclei in its share of the sections
#     3. volume         CPU        3D volume + quantification
#
#   RUN=niches            tissue neighbourhoods (path3d.niches) only
#     1. register
#     4. niches         GPU array  NICHE_TASKS tasks, each warping its share at
#                                  native resolution and predicting niches
#     5. niches-volume  CPU        niche volume under $OUTDIR/neighbourhoods/
#
#   RUN=both              all five; stage 4 needs only stage 1, so it runs
#                         beside stage 2, and stage 5 attaches stage 3's nuclei
#
# Each job starts only when the one before succeeded (afterok; for an array,
# when every task did). Logs go to $OUTDIR/logs/.
#
#   bash scripts/slurm/submit_all.sh my_run.env                 # whole run
#   bash scripts/slurm/submit_all.sh my_run.env sections        # from stage 2
#   bash scripts/slurm/submit_all.sh my_run.env volume          # stage 3 only
#   bash scripts/slurm/submit_all.sh my_run.env niches          # stages 4-5 only
#   bash scripts/slurm/submit_all.sh my_run.env niches-volume   # stage 5 only
#
# Starting from a later stage reuses what is already in $OUTDIR: rerunning
# "sections" after a failed task redoes only the sections that never finished.
set -euo pipefail

env_file=${1:?usage: submit_all.sh <env file> [register|sections|volume|niches|niches-volume]}
from=${2:-register}
set -a
source "$env_file"
set +a

for v in ACCOUNT REPO SIF P3HOME OUTDIR; do
    [[ -n ${!v:-} ]] || { echo "$v is not set in $env_file" >&2; exit 1; }
done
if [[ ! $from =~ ^(register|sections|volume|niches|niches-volume)$ ]]; then
    echo "unknown stage: $from" >&2; exit 1
fi
# NICHES=1 is the older spelling of RUN=both.
if [[ -z ${RUN:-} ]]; then
    [[ ${NICHES:-0} == 1 ]] && RUN=both || RUN=tissue
fi
if [[ ! $RUN =~ ^(tissue|niches|both)$ ]]; then
    echo "RUN=$RUN: use tissue, niches or both" >&2; exit 1
fi
tissue=0 niches=0
[[ $RUN =~ ^(tissue|both)$ ]] && tissue=1
[[ $RUN =~ ^(niches|both)$ || $from == niches* ]] && niches=1
if [[ $tissue == 0 && $from =~ ^(sections|volume)$ ]]; then
    echo "RUN=niches has no $from stage" >&2; exit 1
fi
if [[ $from == register && ! -f ${MANIFEST:-} ]]; then
    echo "manifest not found: ${MANIFEST:-}" >&2; exit 1
fi
# Segmentation uses DPT_CKPT when set, else the decoder shipped in the repo.
if [[ $tissue == 1 && $from =~ ^(register|sections)$ ]]; then
    ckpt=${DPT_CKPT:-$REPO/src/path3d/models/dpt_v2_decoder.pt}
    if [[ ! -f $ckpt ]]; then
        echo "segmentation checkpoint not found: $ckpt" >&2
        echo "set DPT_CKPT, or add the decoder (scripts/make_dpt_decoder.py)" >&2
        exit 1
    fi
fi
export N_TASKS=${N_TASKS:-10}
export NICHE_TASKS=${NICHE_TASKS:-$N_TASKS}
GPU=${GPU:-nvidia_h100_80gb_hbm3_3g.40gb:1}

# Cores and memory for each array task. A MIG slice is billed by the largest
# of its GPU, core and memory shares, so asking for more cores or memory than
# the slice's bundle bills a bigger slice. The values are Nibi's recommended
# amounts per instance (Alliance docs, "Ratios in bundles"), with memory
# capped at the 64G a task has needed. Set SECTIONS_CPUS / SECTIONS_MEM to
# override, e.g. on another cluster.
case $GPU in
    *1g.*) cpus=2 mem=31G ;;
    *2g.*) cpus=4 mem=62G ;;
    *3g.*) cpus=6 mem=64G ;;
    *)     cpus=8 mem=64G ;;
esac
SECTIONS_CPUS=${SECTIONS_CPUS:-$cpus}
SECTIONS_MEM=${SECTIONS_MEM:-$mem}

# A job may hold only one MIG slice: Slurm rejects more at submission. The
# array is what spreads the work over several slices.
if [[ $GPU =~ [0-9]g\.[0-9]+gb:([0-9]+)$ && ${BASH_REMATCH[1]} != 1 ]]; then
    echo "GPU=$GPU: a job can hold only one MIG slice; use :1 and raise N_TASKS" >&2
    exit 1
fi

slurm_dir="$REPO/scripts/slurm"
mkdir -p "$OUTDIR/logs"
common=(--parsable --account="$ACCOUNT" --export=ALL --chdir="$REPO")
after=()
j1="" j3="" j4=""

if [[ $from == register ]]; then
    j1=$(sbatch "${common[@]}" --output="$OUTDIR/logs/%x-%j.out" "$slurm_dir/01_register.sbatch")
    echo "register       $j1"
    after=(--dependency=afterok:$j1)
fi
if [[ $tissue == 1 && $from =~ ^(register|sections)$ ]]; then
    j2=$(sbatch "${common[@]}" ${after[@]+"${after[@]}"} --output="$OUTDIR/logs/%x-%A_%a.out" \
        --array=0-$((N_TASKS - 1)) --gpus="$GPU" \
        --cpus-per-task="$SECTIONS_CPUS" --mem="$SECTIONS_MEM" "$slurm_dir/02_sections.sbatch")
    echo "sections       $j2 ($N_TASKS tasks, each $GPU, $SECTIONS_CPUS cores, $SECTIONS_MEM)"
    after=(--dependency=afterok:$j2)
fi
if [[ $tissue == 1 && $from =~ ^(register|sections|volume)$ ]]; then
    j3=$(sbatch "${common[@]}" ${after[@]+"${after[@]}"} --output="$OUTDIR/logs/%x-%j.out" "$slurm_dir/03_volume.sbatch")
    echo "volume         $j3"
fi

if [[ $niches == 1 ]]; then
    # Stage 4 waits only for registration, not for the sections array.
    if [[ $from =~ ^(register|sections|niches)$ ]]; then
        dep=()
        [[ -n $j1 ]] && dep=(--dependency=afterok:$j1)
        j4=$(sbatch "${common[@]}" ${dep[@]+"${dep[@]}"} --output="$OUTDIR/logs/%x-%A_%a.out" \
            --array=0-$((NICHE_TASKS - 1)) --gpus="$GPU" \
            --cpus-per-task="$SECTIONS_CPUS" --mem="$SECTIONS_MEM" "$slurm_dir/04_niches.sbatch")
        echo "niches         $j4 ($NICHE_TASKS tasks, each $GPU, $SECTIONS_CPUS cores, $SECTIONS_MEM)"
    fi
    # Stage 5 needs every niches task to succeed; the DPT volume only has to
    # have finished (afterany), since without its nuclei the niche volume is
    # still built, just without a nuclei table.
    deps=()
    [[ -n $j4 ]] && deps+=("afterok:$j4")
    [[ -n $j3 ]] && deps+=("afterany:$j3")
    dep=()
    (( ${#deps[@]} )) && dep=(--dependency="$(IFS=,; echo "${deps[*]}")")
    j5=$(sbatch "${common[@]}" ${dep[@]+"${dep[@]}"} --output="$OUTDIR/logs/%x-%j.out" "$slurm_dir/05_niches_volume.sbatch")
    echo "niches-volume  $j5"
fi
echo "logs:          $OUTDIR/logs/"
