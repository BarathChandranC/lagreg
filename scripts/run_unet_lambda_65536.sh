#!/bin/bash
#SBATCH --job-name=unet_lam100k
#SBATCH --array=0-2
#SBATCH --time=12:00:00
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --output=logs/%x_%A_%a.out
#
# 1-D U-Net at a single setting: N = 65536, reg_lambda = 0.0 (UNREGULARIZED),
# 100k steps, seeds {2,3,4} = 3 tasks. Everything except the backbone matches
# run_lagreg_lambda_65536.sh, so these curves line up with that sweep's
# lambda=0.0 runs point for point and the only difference is the architecture.
#
# WHAT THIS ANSWERS: does the U-Net show the lag at all, and does it show it
# differently from the transformer. That is the right first question here --
# the U-Net's skip connections are a literal implementation of the local-only
# solution, and its downsampling gives it a coarse-first bias that runs AGAINST
# the local-first prediction, so observing local-first on this backbone is
# stronger evidence than observing it on the transformer.
# It does NOT give a regularizer effect on this backbone -- that needs
# lambda=0.1 too, which is 3 more tasks: LAMBDAS=(0.0 0.1), --array=0-5.
#
# ARCHITECTURE (modules/unet1d.py, selected by --model-name unet):
#   base 128, multipliers (1,2,2,2,4) -> channels 128,256,256,256,512 at
#   sequence lengths 16,8,4,2,1.  25.447M parameters against the 8 x (d=512,
#   ff=2048, 4-head) transformer's 25.51M -- matched to 0.2%.
#   Every downsample is kernel = stride = s = 2, non-overlapping, so one stage
#   is exactly one level of the generative tree: the encoder has BP's upward
#   shape, the length-1 bottleneck is the root, the decoder is the downward
#   pass. Depth is derived as log_s(seq_len), not set by a flag.
#   --num-layers 1 only shapes the save-path leaf name (1_128_<flag>); the
#   U-Net reads --unet-nres and ignores --num-layers / --hidden-size-encoder.
#
# SEPARATE RESULTS ROOT. create_save_path puts the model name at the top level
# (results_unet_pick_0_for_training/ vs results_transformer_.../), but
# discover() rglobs the whole --results-root and its path regexes see only
# models_*_continuous_<seed> and test_model_script_<n_iter>_<N>_ -- not the
# architecture. Sharing a root with the transformer runs would put two files
# under one (N, seed, lambda) key and raise a duplicate-seed error.
#
# n_iter = 100000 / 128 = 781 -> 99968 steps. Output:
#   results_unet_lam100k/results_unet_pick_0_for_training/
#       models_restricted_continuous_<seed>/
#           test_model_script_781_65536_cross_entropy_loss/1_128_lagreg_reg0p0/
#
# OPTIONAL ABLATION: SKIP_GATE=zero puts a learned scalar on every skip,
# initialised at 0, forcing information through the root early. The skips are
# otherwise a literal implementation of the local-only solution -- every leaf is
# reconstructible from its own neighbourhood with the bottleneck unused, so
# n_global ~ 1 is reachable with the global pathway never used. Runs get a
# _skipzero add-flag suffix, so both conditions coexist in one root.
#
# Plot against this root (NOT the transformer's):
#   python combine_lagreg_ladder_beforeafter.py --results-root ../results_unet_lam100k \
#       --reg-lambda-before 0.0 --reg-lambda-after 0.0 --source pop \
#       --n-vals 65536 --seeds 2,3,4 --require-seeds 3 \
#       --out ../plots/unet_ladder_reg0p0.png
#
# Submit from $REPO/scripts after:  mkdir -p logs

set -euo pipefail

REPO=${REPO:-$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)}
BATCH=512
TARGET_STEPS=100000
CHECKPOINTS=40
EVAL_BLOCK_I=10
N=65536
LAMBDA=0.0
SKIP_GATE=one           # 'zero' for the forced-through-the-root ablation

OUT_ROOT="$REPO/results_unet_lam100k"
mkdir -p "$OUT_ROOT"
cd "$REPO/scripts"

SEEDS=(2 3 4)
TOTAL=${#SEEDS[@]}

TASK_ID=${SLURM_ARRAY_TASK_ID}
if (( TASK_ID >= TOTAL )); then
    echo "task $TASK_ID >= $TOTAL tasks -- nothing to do (check --array; expected 0-$(( TOTAL - 1 )))"
    exit 0
fi

SEED=${SEEDS[$TASK_ID]}
ADD_FLAG="lagreg_reg${LAMBDA/./p}"
[ "$SKIP_GATE" = "zero" ] && ADD_FLAG="${ADD_FLAG}_skipzero"

STEPS_PER_EPOCH=$(( (N + BATCH - 1) / BATCH ))
N_ITER=$(( TARGET_STEPS / STEPS_PER_EPOCH ))

echo "=== task $TASK_ID / $TOTAL : unet N=$N seed=$SEED reg_lambda=$LAMBDA add_flag=$ADD_FLAG ==="
echo "steps/epoch = $STEPS_PER_EPOCH   n_iter = $N_ITER   total_steps = $(( N_ITER * STEPS_PER_EPOCH ))   evals = $CHECKPOINTS"
echo "results root: $OUT_ROOT   skip_gate=$SKIP_GATE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python train_and_eval.py \
    --seed "$SEED" \
    --model-name unet \
    --branching 2 \
    --unet-base 128 \
    --unet-nres 1 \
    --unet-mult 1,2,2,2,4 \
    --unet-skip-gate "$SKIP_GATE" \
    --num-layers 1 \
    --nhead 4 \
    --model-channels 32 \
    --data-path ../data/labeled_data_restrictedfixed_6_4_1.0_4_0.npy \
    --reduced-length "$N" \
    --pick-i-for-training 0 \
    --eval-block-i "$EVAL_BLOCK_I" \
    --batch-size "$BATCH" \
    --n-iter "$N_ITER" \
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

echo "=== task $TASK_ID done (unet N=$N seed=$SEED reg_lambda=$LAMBDA) ==="