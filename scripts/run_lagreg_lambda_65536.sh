#!/bin/bash
#SBATCH --job-name=lagreg_lam100k
#SBATCH --array=0-17
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=logs/%x_%A_%a.out
#
# Self-contained lambda scan at N = 65536, 100k steps:
#     reg_lambda in {0.0, 0.01, 0.03, 0.1, 0.3, 1.0}  x  seed in {2,3,4}
#     = 18 tasks
#
# SELF-CONTAINED IS THE POINT. lambda=0.0 and 0.1 are generated here rather
# than reused from results_lagreg_sweep, because the lr schedule is a function
# of total_steps:
#     T = total_steps - 50;   mult(s) = 0.1 + 0.2*(1 + cos(pi*(s-50)/T))
# so a 200k run and a 100k run share only their first 50 steps. The two
# multipliers agree within 5% up to step ~18000 (18% of this run) and diverge
# to 1.47x at step 50000 and 3.0x at step 100000, where the 200k run is still
# at 0.300 and a 100k run has annealed to its 0.100 floor. Interpolating the
# existing 200k lambda=0.0/0.1 curves onto this step grid would fix the grid
# and not the trajectory -- and the divergence is worst in exactly the late,
# annealed region where the lag is expected to close. So every lambda in this
# scan, control included, runs under one identical schedule.
#
# SEPARATE RESULTS ROOT: results_lagreg_lam100k, not results_lagreg_sweep.
# One generation, one n_iter, one eval grid in the whole tree -- so the
# combine_* scripts need no --n-iter-map, no --flag-dir, and no --seeds
# filtering to avoid the two stale generations that share the old root.
#
# Task index (seed-major, lambda fastest; N_LAMBDAS = 6):
#     seed_idx   = TASK_ID / N_LAMBDAS
#     lambda_idx = TASK_ID % N_LAMBDAS
#   tasks  0- 5  seed 2
#   tasks  6-11  seed 3
#   tasks 12-17  seed 4
#
# n_iter = 100000 / 128 = 781  ->  total 99968 steps (32 short, 0.03%).
# Output: results_lagreg_lam100k/.../test_model_script_781_65536_cross_entropy_loss/
#             8_512_lagreg_reg<tag>/
#
# Plot with (single N, single generation):
#   python combine_lagreg_composition.py --results-root ../results_lagreg_lam100k \
#       --reg-lambda <L> --n-vals 65536 --seeds 2,3,4 --require-seeds 3 --per-seed \
#       --out ../plots/lam100k_composition_reg<tag>.png
#   python combine_lagreg_ladder_beforeafter.py --results-root ../results_lagreg_lam100k \
#       --reg-lambda-before 0.0 --reg-lambda-after <L> --source pop \
#       --n-vals 65536 --seeds 2,3,4 --require-seeds 3 \
#       --out ../plots/lam100k_ladder_0p0_vs_<tag>.png
#
# Submit from $REPO/scripts after:  mkdir -p logs

set -euo pipefail

REPO=${REPO:-$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)}
BATCH=512
TARGET_STEPS=100000
CHECKPOINTS=40
EVAL_BLOCK_I=10
N=65536

OUT_ROOT="$REPO/results_lagreg_lam100k"
mkdir -p "$OUT_ROOT"
cd "$REPO/scripts"

SEEDS=(2 3 4)
LAMBDAS=(0.0 0.01 0.03 0.1 0.3 1.0)
N_SEEDS=${#SEEDS[@]}
N_LAMBDAS=${#LAMBDAS[@]}
TOTAL=$(( N_SEEDS * N_LAMBDAS ))

TASK_ID=${SLURM_ARRAY_TASK_ID}
if (( TASK_ID >= TOTAL )); then
    echo "task $TASK_ID >= $TOTAL tasks -- nothing to do (check --array; expected 0-$(( TOTAL - 1 )))"
    exit 0
fi

SEED=${SEEDS[$(( TASK_ID / N_LAMBDAS ))]}
LAMBDA=${LAMBDAS[$(( TASK_ID % N_LAMBDAS ))]}
ADD_FLAG="lagreg_reg${LAMBDA/./p}"

STEPS_PER_EPOCH=$(( (N + BATCH - 1) / BATCH ))
N_ITER=$(( TARGET_STEPS / STEPS_PER_EPOCH ))

echo "=== task $TASK_ID / $TOTAL : N=$N seed=$SEED reg_lambda=$LAMBDA add_flag=$ADD_FLAG ==="
echo "steps/epoch = $STEPS_PER_EPOCH   n_iter = $N_ITER   total_steps = $(( N_ITER * STEPS_PER_EPOCH ))   evals = $CHECKPOINTS"
echo "results root: $OUT_ROOT"
echo "writes under: .../models_*_continuous_${SEED}/test_model_script_${N_ITER}_${N}_cross_entropy_loss/8_512_${ADD_FLAG}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python train_and_eval.py \
    --seed "$SEED" \
    --data-path ../data/labeled_data_restrictedfixed_6_4_1.0_4_0.npy \
    --reduced-length "$N" \
    --pick-i-for-training 0 \
    --eval-block-i "$EVAL_BLOCK_I" \
    --batch-size "$BATCH" \
    --n-iter "$N_ITER" \
    --hidden-size-encoder 512 \
    --num-layers 8 \
    --nhead 4 \
    --model-channels 32 \
    --t-final 500 \
    --s 1e-4 \
    --lr 3e-4 \
    --lr-schedule default \
    --use-cross-entropy-loss \
    --n-evals "$CHECKPOINTS" \
    --n-ladder-eval "$N" \
    --n-gen 1000 \
    --reg-lambda "$LAMBDA" \
    --reg-delta-margin 0.08 \
    --reg-delta-huber 1.0 \
    --add-flag "$ADD_FLAG" \
    --results-dir "$OUT_ROOT"

echo "=== task $TASK_ID done (N=$N seed=$SEED reg_lambda=$LAMBDA) ==="