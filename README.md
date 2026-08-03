# Codebook Agent: Amortized Topology Design for LLM Multi-Agent Systems

Codebook Agent replaces iterative, per-query topology generation for LLM
multi-agent systems with three feed-forward pieces: a vector-quantized
autoencoder that compresses successful topologies into a small discrete
codebook, a reward-weighted MLP that maps the query embedding to a distribution
over codes, and an MLP proxy trained on measured utility and per-task
normalized token cost that reranks the decoded candidates in one batched
forward pass.

## Directory structure

```
codebook_agent/            Library package
  agents/                  Agent roles (math solver, programmer, critic, ...)
  graph/                   Multi-agent execution graph
  llm/                     OpenAI-compatible chat API wrappers, embeddings
  prompt/                  Per-benchmark prompt sets
  gnn/                     GCN/MLP building blocks
  topology/                Topology designers
    vqvae_model.py           VQ autoencoder (topology codebook)
    code_predictor.py        Query-conditioned code predictor
    mlp_proxy.py             MLP proxy + structure tokenizer
    codebook_framework.py    Codebook Agent training / inference framework
    diffusion_model.py       Guided diffusion baseline (denoiser)
    graph_transformer.py     Diffusion denoiser backbone
    guided_generation.py     Guidance loop for the diffusion baseline
    proxy_reward_model.py    GNN proxy baseline
    diffusion_framework.py   Diffusion baseline framework
    helpers.py               Shared build/train/eval helpers
  tools/                   Code execution sandbox, file readers, search
experiments/               One run_<benchmark>.py entry point per benchmark
benchmarks/                Dataset loaders and answer checkers
datasets/                  Downloaded benchmark data (not included; see below)
config/                    Role configuration
scripts/                   Reproduction scripts, one directory per benchmark
```

## Installation

- Python 3.11 (tested with 3.11.13)
- CUDA 12.1 (for the pinned `torch==2.3.0` build; CPU also works, slower)

```bash
pip install -r requirements.txt
```

No installation step is needed; the code runs directly from the repository
root.

Configure API access by copying `template.env` to `.env` in the repository
root and filling in your key. The code reads `API_KEY` (or `OPENAI_API_KEY`)
and optionally `BASE_URL` (or `OPENAI_API_BASE`) for OpenAI-compatible
endpoints:

```
API_KEY = 'your-api-key'
BASE_URL = 'https://api.openai.com/v1/chat/completions'
```

All commands below are run from the repository root.

## Data preparation

Data files are not included. Download each benchmark from its public source
and place JSONL files under the matching directory:

| Benchmark  | Public source                                   | Expected files |
|------------|--------------------------------------------------|----------------|
| GSM8K      | github.com/openai/grade-school-math              | `datasets/gsm8k/gsm8k_train.jsonl`, `datasets/gsm8k/gsm8k_test200.jsonl` |
| MATH       | github.com/hendrycks/math                        | `datasets/MATH/math_train.jsonl`, `datasets/MATH/math_test200.jsonl` |
| MMLU       | github.com/hendrycks/test                        | `datasets/MMLU/mmlu_train.jsonl`, `datasets/MMLU/mmlu_test200.jsonl` |
| SVAMP      | github.com/arkilpatel/SVAMP                      | `datasets/SVAMP/svamp_train.jsonl`, `datasets/SVAMP/svamp_test200.jsonl` (records reshaped to GSM8K format) |
| MultiArith | github.com/wangxr14/Algebraic-Word-Problem-Solver (Roy & Roth 2015) | `datasets/MultiArith/multiarith_train.jsonl`, `datasets/MultiArith/multiarith_test.jsonl` (GSM8K format) |
| HumanEval  | github.com/openai/human-eval                     | `datasets/humaneval/humaneval-train.jsonl`, `datasets/humaneval/humaneval-test.jsonl` |

Each record needs the fields the corresponding loader in `benchmarks/*_dataset.py`
expects (`task`/`question` and `answer`; HumanEval uses the original fields).
The `*_test200.jsonl` files are a fixed test subset sampled once from the public
test split (200 tasks for GSM8K/MATH/MMLU/SVAMP; MultiArith uses its full
180-task split and HumanEval its full 160-task split) and reused for every
method. Because the subset is drawn from the public split rather than shipped
here, absolute numbers depend on which questions a given subset contains.

The local package name is `benchmarks`, not `datasets`, so that the `datasets/`
data directory does not shadow the HuggingFace `datasets` package that
`sentence-transformers` imports.

## Reproducing the main experiments

Every benchmark runs the same three phases through its entry point
(`experiments/run_<benchmark>.py`); `scripts/<benchmark>/run_<benchmark>*.sh`
chain them end to end. GSM8K shown here; MATH, MMLU, and HumanEval are
identical with their own entry point, dataset paths, and agent team.

Phase 1 - collect execution records (LLM calls; ~300 records/benchmark):

```bash
python -m experiments.run_gsm8k \
    --llm_name gpt-4o-mini --domain gsm8k \
    --agent_names MathSolver --agent_nums 4 \
    --dataset_json datasets/gsm8k/gsm8k_train.jsonl \
    --mode GTD --gtd-generate-data --gtd-datagen-limit 50 \
    --cost_metric tokens \
    --gtd-dataset-path datasets/gsm8k/gtd_gsm8k_dataset_training.jsonl
```

`--cost_metric tokens` records the measured token usage of each executed
topology as the cost term. The alternative, `edges` (the default, kept for the
baseline recipe), stores the edge count instead.

Phase 2 - train the designers on those records (no LLM calls). The
`--gtd_generator {diffusion,vqvae}` and `--gtd_proxy {gnn,mlp}` flags select
the generator/proxy combination; `vqvae`+`mlp` is Codebook Agent, and
`diffusion`+`gnn` is the guided-diffusion baseline. The Codebook Agent recipe
also sets `--gtd_mlp_lambda_soft 0` (the proxy is trained on measured outcomes
only, with no teacher soft labels) and `--cost_normalize per_task` (each row's
cost is divided by that task's mean cost); the baseline recipe leaves both at
their defaults:

```bash
python -m experiments.run_gsm8k \
    --llm_name gpt-4o-mini --domain gsm8k \
    --agent_names MathSolver --agent_nums 4 \
    --dataset_json datasets/gsm8k/gsm8k_train.jsonl \
    --mode GTD --gtd-train-models \
    --gtd_generator vqvae --gtd_proxy mlp \
    --gtd_mlp_lambda_soft 0 --cost_normalize per_task \
    --gtd_mlp_distill_codes on \
    --gtd-epochs 10 --vq_epochs 200 \
    --vq_codebook_size 16 --vq_code_dim 32 --vq_topm 5 --vq_gamma 2.0 \
    --gtd-dataset-path datasets/gsm8k/gtd_gsm8k_dataset_training.jsonl \
    --gtd-proxy-model-path checkpoints/gsm8k/proxy_model_gsm8k.pth \
    --gtd-mlp-proxy-path checkpoints/gsm8k/mlp_proxy_gsm8k.pth \
    --gtd-mlp-tokenizer-path checkpoints/gsm8k/mlp_tokenizer_gsm8k.pth \
    --gtd-diffusion-model-path checkpoints/gsm8k/diffusion_model_gsm8k.pth \
    --vq-model-path checkpoints/gsm8k/vqvae_model_gsm8k.pth \
    --vq-predictor-path checkpoints/gsm8k/code_predictor_gsm8k.pth
```

Phase 3 - evaluate on the held-out test subset (LLM calls):

```bash
python -m experiments.run_gsm8k \
    --llm_name gpt-4o-mini --domain gsm8k \
    --agent_names MathSolver --agent_nums 4 --batch_size 4 \
    --dataset_json datasets/gsm8k/gsm8k_test200.jsonl \
    --mode GTD \
    --gtd_generator vqvae --gtd_proxy mlp --vq_topm 5 \
    --cost_normalize per_task \
    --gtd-proxy-model-path checkpoints/gsm8k/proxy_model_gsm8k.pth \
    --gtd-mlp-proxy-path checkpoints/gsm8k/mlp_proxy_gsm8k.pth \
    --gtd-mlp-tokenizer-path checkpoints/gsm8k/mlp_tokenizer_gsm8k.pth \
    --vq-model-path checkpoints/gsm8k/vqvae_model_gsm8k.pth \
    --vq-predictor-path checkpoints/gsm8k/code_predictor_gsm8k.pth
```

Accuracy and token counts are printed at the end of the run; per-task results
are appended as JSON under `result/`.

Benchmark-specific notes:

- Agent teams. The main results use homogeneous teams: GSM8K/MATH/SVAMP/
  MultiArith use `--agent_names MathSolver --agent_nums 4` with
  `--decision_method FinalRefer`; HumanEval uses `--agent_names
  Programming_Expert --agent_nums 4`; MMLU uses `--agent_names
  Knowlegable_Expert --agent_nums 3` (note the spelling used by the role
  registry). The heterogeneous HumanEval variant, reported alongside the
  homogeneous one, is `--agent_names Algorithm_Designer Bug_Fixer
  Programming_Expert Test_Analyst --agent_nums 1 1 1 1`.
- MATH is scored with the symbolic checker; pass `--answer_type math` when
  running it through `experiments.run_gsm8k`. GSM8K, SVAMP and MultiArith use
  `--answer_type numeric` (the default).
- SVAMP and MultiArith run through the GSM8K pipeline: reshape their records
  to the GSM8K format, then use `experiments.run_gsm8k` with
  `--dataset_json datasets/SVAMP/...` and `--result-setting svamp` (or
  `multiarith`) so results are filed per benchmark.
- The 2x2 generator/proxy matrix of the paper is scripted in
  `scripts/gsm8k/run_gsm8k_2x2.sh` (`GENERATOR=vqvae PROXY=mlp
  ./run_gsm8k_2x2.sh`).
- `scripts/<benchmark>/` covers GSM8K, MATH, MMLU, SVAMP, MultiArith and
  HumanEval. Each script runs the three phases with the Codebook Agent recipe
  (`vqvae` + `mlp`); set `GENERATOR=diffusion PROXY=gnn` to run the
  guided-diffusion baseline instead. HumanEval defaults to the homogeneous
  team; set `TEAM=hetero` for the heterogeneous variant.
