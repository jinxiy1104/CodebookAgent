#!/bin/bash
set -e
set -x

# --- HumanEval: three-phase reproduction ---
# Defaults run Codebook Agent (vqvae generator + mlp proxy) on the homogeneous
# team. Set GENERATOR=diffusion PROXY=gnn for the guided-diffusion baseline, and
# TEAM=hetero for the heterogeneous four-role team.

GENERATOR="${GENERATOR:-vqvae}"
PROXY="${PROXY:-mlp}"
TEAM="${TEAM:-homo}"

LLM_NAME="gpt-4o-mini"
DOMAIN="humaneval"
BATCH_SIZE=4

if [ "$TEAM" = "hetero" ]; then
    AGENT_NAMES="Algorithm_Designer Bug_Fixer Programming_Expert Test_Analyst"
    AGENT_NUMS="1 1 1 1"
    TAG="humaneval_het"
else
    AGENT_NAMES="Programming_Expert"
    AGENT_NUMS="4"
    TAG="humaneval_homo"
fi

# Separate training and testing datasets to avoid data leakage. The HumanEval
# test split is used in full.
TRAIN_DATASET_JSON="datasets/humaneval/humaneval-train.jsonl"  # Phase 1
TEST_DATASET_JSON="datasets/humaneval/humaneval-test.jsonl"    # Phase 3
CKPT_DIR="checkpoints/humaneval"
GTD_DATA="datasets/humaneval/gtd_${TAG}_dataset.jsonl"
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
    --gtd-proxy-model-path $CKPT_DIR/proxy_model_${TAG}.pth \
    --gtd-mlp-proxy-path $CKPT_DIR/mlp_proxy_${TAG}.pth \
    --gtd-mlp-tokenizer-path $CKPT_DIR/mlp_tokenizer_${TAG}.pth \
    --gtd-diffusion-model-path $CKPT_DIR/diffusion_model_${TAG}.pth \
    --vq-model-path $CKPT_DIR/vqvae_model_${TAG}.pth \
    --vq-predictor-path $CKPT_DIR/code_predictor_${TAG}.pth"


# == Phase 1: collect execution records (LLM calls) ==
echo "--- Phase 1: dataset generation for HumanEval/$TEAM (using TRAINING set) ---"
python -m experiments.run_humaneval \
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
echo "--- Phase 2: training for HumanEval/$TEAM GENERATOR=$GENERATOR PROXY=$PROXY ---"
python -m experiments.run_humaneval \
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


# == Phase 3: evaluate on the held-out test set (LLM calls) ==
echo "--- Phase 3: evaluation for HumanEval/$TEAM GENERATOR=$GENERATOR PROXY=$PROXY ---"
python -m experiments.run_humaneval \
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
