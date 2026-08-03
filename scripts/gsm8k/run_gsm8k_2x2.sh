#!/bin/bash
set -e
set -x

# --- 2x2 (generator x proxy) driver for GSM8K ---
# GENERATOR in {diffusion, vqvae};  PROXY in {gnn, mlp}. Defaults are Codebook
# Agent (vqvae + mlp); GENERATOR=diffusion PROXY=gnn is the guided-diffusion
# baseline. Reuses the Phase-1 dataset produced by run_gsm8k.sh (Phase 1 is
# generator- and proxy-agnostic).
#
#   GENERATOR=diffusion PROXY=gnn ./run_gsm8k_2x2.sh
#
GENERATOR="${GENERATOR:-vqvae}"
PROXY="${PROXY:-mlp}"

LLM_NAME=gpt-4o-mini
DOMAIN="gsm8k"
AGENT_NAMES="MathSolver"
AGENT_NUMS=4
BATCH_SIZE=4

TRAIN_DATASET_JSON="datasets/gsm8k/gsm8k_train.jsonl"
TEST_DATASET_JSON="datasets/gsm8k/gsm8k_test200.jsonl"
DATASET="datasets/gsm8k/gtd_gsm8k_dataset_training.jsonl"

# The reward recipe of the paper: measured token cost, normalized per task, and
# no teacher soft labels. The GNN baseline keeps the original edge-count reward.
if [ "$PROXY" = "mlp" ]; then
    TRAIN_REWARD_FLAGS="--gtd_mlp_lambda_soft 0 --cost_normalize per_task"
    EVAL_REWARD_FLAGS="--cost_normalize per_task"
else
    TRAIN_REWARD_FLAGS=""
    EVAL_REWARD_FLAGS=""
fi

# Shared model paths.
PROXY_PATH="checkpoints/gsm8k/proxy_model_gsm8k.pth"          # GNN teacher (always trained)
MLP_PROXY_PATH="checkpoints/gsm8k/mlp_proxy_gsm8k.pth"        # distilled MLP student
MLP_TOKENIZER_PATH="checkpoints/gsm8k/mlp_tokenizer_gsm8k.pth"
DIFFUSION_PATH="checkpoints/gsm8k/diffusion_model_gsm8k.pth"
VQ_PATH="checkpoints/gsm8k/vqvae_model_gsm8k.pth"
VQ_PRED_PATH="checkpoints/gsm8k/code_predictor_gsm8k.pth"

echo "--- Phase 2: GENERATOR=$GENERATOR PROXY=$PROXY ---"
python -m experiments.run_gsm8k \
    --llm_name $LLM_NAME --domain $DOMAIN \
    --agent_names $AGENT_NAMES --agent_nums $AGENT_NUMS \
    --dataset_json $TRAIN_DATASET_JSON \
    --mode GTD --gtd-train-models \
    --gtd_generator $GENERATOR \
    --gtd_proxy $PROXY \
    $TRAIN_REWARD_FLAGS \
    --gtd_mlp_distill_codes on \
    --gtd-epochs 10 --vq_epochs 200 \
    --vq_codebook_size 16 --vq_code_dim 32 --vq_topm 5 --vq_gamma 2.0 \
    --gtd-dataset-path "$DATASET" \
    --gtd-proxy-model-path "$PROXY_PATH" \
    --gtd-mlp-proxy-path "$MLP_PROXY_PATH" \
    --gtd-mlp-tokenizer-path "$MLP_TOKENIZER_PATH" \
    --gtd-diffusion-model-path "$DIFFUSION_PATH" \
    --vq-model-path "$VQ_PATH" --vq-predictor-path "$VQ_PRED_PATH"

echo "--- Phase 3: GENERATOR=$GENERATOR PROXY=$PROXY (TEST set) ---"
python -m experiments.run_gsm8k \
    --llm_name $LLM_NAME --domain $DOMAIN \
    --agent_names $AGENT_NAMES --agent_nums $AGENT_NUMS \
    --dataset_json $TEST_DATASET_JSON \
    --mode GTD --batch_size $BATCH_SIZE \
    --gtd_generator $GENERATOR \
    --gtd_proxy $PROXY \
    --vq_topm 5 \
    $EVAL_REWARD_FLAGS \
    --gtd-proxy-model-path "$PROXY_PATH" \
    --gtd-mlp-proxy-path "$MLP_PROXY_PATH" \
    --gtd-diffusion-model-path "$DIFFUSION_PATH" \
    --vq-model-path "$VQ_PATH" --vq-predictor-path "$VQ_PRED_PATH"

echo "--- Script finished (GENERATOR=$GENERATOR PROXY=$PROXY) ---"
