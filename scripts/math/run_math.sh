#!/bin/bash
set -e
set -x

# --- MATH: three-phase reproduction ---
# Defaults run Codebook Agent (vqvae generator + mlp proxy). Set
# GENERATOR=diffusion PROXY=gnn to run the guided-diffusion baseline instead.
# experiments.run_math always scores with the symbolic checker.

GENERATOR="${GENERATOR:-vqvae}"
PROXY="${PROXY:-mlp}"

LLM_NAME="gpt-4o-mini"
DOMAIN="math"
AGENT_NAMES="MathSolver"
AGENT_NUMS=4
BATCH_SIZE=4

# Separate training and testing datasets to avoid data leakage.
TRAIN_DATASET_JSON="datasets/MATH/math_train.jsonl"    # Phase 1: data generation
TEST_DATASET_JSON="datasets/MATH/math_test200.jsonl"   # Phase 3: fixed evaluation subset
CKPT_DIR="checkpoints/math"
GTD_DATA="datasets/MATH/gtd_math_dataset.jsonl"
mkdir -p "$CKPT_DIR"

# The reward recipe of the paper: the proxy is regressed on measured utility and
# measured token cost, normalized per task, with no teacher soft labels. The GNN
# baseline keeps the original edge-count reward and default weights.
if [ "$PROXY" = "mlp" ]; then
    TRAIN_REWARD_FLAGS="--gtd_mlp_lambda_soft 0 --cost_normalize per_task"
    EVAL_REWARD_FLAGS="--cost_normalize per_task"
else
    TRAIN_REWARD_FLAGS=""
    EVAL_REWARD_FLAGS=""
fi

MODEL_PATHS="\
    --gtd-proxy-model-path $CKPT_DIR/proxy_model_math.pth \
    --gtd-mlp-proxy-path $CKPT_DIR/mlp_proxy_math.pth \
    --gtd-mlp-tokenizer-path $CKPT_DIR/mlp_tokenizer_math.pth \
    --gtd-diffusion-model-path $CKPT_DIR/diffusion_model_math.pth \
    --vq-model-path $CKPT_DIR/vqvae_model_math.pth \
    --vq-predictor-path $CKPT_DIR/code_predictor_math.pth"


# == Phase 1: collect execution records (LLM calls) ==
echo "--- Phase 1: dataset generation for MATH (using TRAINING set) ---"
python -m experiments.run_math \
     --llm_name $LLM_NAME \
     --domain $DOMAIN \
     --agent_names $AGENT_NAMES \
     --agent_nums $AGENT_NUMS \
     --dataset_json $TRAIN_DATASET_JSON \
     --mode GTD \
     --gtd-generate-data \
     --gtd-datagen-limit 50 \
     --cost_metric tokens \
     --gtd-dataset-path "$GTD_DATA"


# == Phase 2: train the designers on those records (no LLM calls) ==
echo "--- Phase 2: training for MATH GENERATOR=$GENERATOR PROXY=$PROXY ---"
python -m experiments.run_math \
    --llm_name $LLM_NAME \
    --domain $DOMAIN \
    --agent_names $AGENT_NAMES \
    --agent_nums $AGENT_NUMS \
    --dataset_json $TRAIN_DATASET_JSON \
    --mode GTD \
    --gtd-train-models \
    --gtd_generator $GENERATOR \
    --gtd_proxy $PROXY \
    $TRAIN_REWARD_FLAGS \
    --gtd_mlp_distill_codes on \
    --gtd-epochs 10 --vq_epochs 200 \
    --vq_codebook_size 16 --vq_code_dim 32 --vq_topm 5 --vq_gamma 2.0 \
    --gtd-dataset-path "$GTD_DATA" \
    $MODEL_PATHS


# == Phase 3: evaluate on the held-out test subset (LLM calls) ==
echo "--- Phase 3: evaluation for MATH GENERATOR=$GENERATOR PROXY=$PROXY (using TEST set) ---"
python -m experiments.run_math \
    --llm_name $LLM_NAME \
    --domain $DOMAIN \
    --agent_names $AGENT_NAMES \
    --agent_nums $AGENT_NUMS \
    --batch_size $BATCH_SIZE \
    --dataset_json $TEST_DATASET_JSON \
    --mode GTD \
    --gtd_generator $GENERATOR \
    --gtd_proxy $PROXY \
    --vq_topm 5 \
    $EVAL_REWARD_FLAGS \
    $MODEL_PATHS


echo "--- Script finished ---"
