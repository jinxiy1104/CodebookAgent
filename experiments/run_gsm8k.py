import sys
import os
import argparse
import yaml
import json
import time
import asyncio
from pathlib import Path
import torch
import copy
from typing import List,Union,Literal
import random
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
sys.stdout.reconfigure(encoding='utf-8')

from codebook_agent.utils.const import codebook_agent_ROOT
from codebook_agent.graph.graph import Graph
from codebook_agent.tools.reader.readers import JSONLReader
import codebook_agent.agents
from codebook_agent.utils.globals import Time
from codebook_agent.utils.globals import Cost, PromptTokens, CompletionTokens
from benchmarks.gsm8k_dataset import gsm_data_process,gsm_get_predict
from benchmarks.math_dataset import math_get_predict, math_check_correctness

from codebook_agent.topology.diffusion_framework import GTDFramework
from codebook_agent.topology.codebook_framework import VQTGFramework
from codebook_agent.topology.proxy_reward_model import ProxyRewardModel
from codebook_agent.topology.mlp_proxy import (
    MLPProxyRewardModel, build_synthetic_pool, train_tokenizer, distill_proxy,
)
from codebook_agent.topology.helpers import normalize_costs, result_file_path
from codebook_agent.llm.profile_embedding import get_sentence_embedding
from codebook_agent.prompt.prompt_set_registry import PromptSetRegistry
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.utils import dense_to_sparse

def load_result(result_file):
    if not result_file.exists():
        with open(result_file, 'w',encoding='utf-8') as file:
            json.dump([], file)

    try:
        with open(result_file, 'r',encoding='utf-8') as file:
            data = json.load(file)
    except (json.JSONDecodeError, ValueError):
        # Result file got corrupted mid-write on a prior record; don't crash the
        # whole run (accuracy/tokens are parsed from stdout, not this file).
        data = []
    return data

def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch*batch_size:i_batch*batch_size + batch_size]

def _answers_match(predict_answer, true_answer):
    """Robust answer comparison: numeric when both parse as float, else normalized
    string equality. Lets the gsm8k pipeline also serve MultiArith/SVAMP/MATH
    (whose gold answers may be non-numeric) with a consistent checker for both
    generators (fair A/B even if stricter than a full symbolic checker)."""
    if not predict_answer:
        return False
    try:
        return float(predict_answer) == float(true_answer)
    except (ValueError, TypeError):
        return str(predict_answer).strip().replace(" ", "") == str(true_answer).strip().replace(" ", "")

def extract_and_check(answer_type, raw_response, true_answer):
    """Dispatch answer extraction + correctness by --answer_type. 'math' uses the
    symbolic-equivalence checker (handles LaTeX fractions/roots/pi); 'numeric'
    uses the gsm8k extractor + numeric-or-string match (GSM8K/MultiArith/SVAMP)."""
    if answer_type == 'math':
        pred = math_get_predict(raw_response)
        return pred, math_check_correctness(pred, true_answer)
    pred = gsm_get_predict(raw_response)
    return pred, _answers_match(pred, true_answer)

def load_config(config_path):
    with open(config_path, 'r',encoding='utf-8') as file:
        return yaml.safe_load(file)
    
def parse_args():
    parser = argparse.ArgumentParser(description="codebook_agent Experiments on gsm8k")
    parser.add_argument("--dataset_json", type=str, default="datasets/gsm8k/gsm8k.jsonl")
    parser.add_argument("--result_file", type=str, default=None)
    parser.add_argument("--llm_name", type=str, default="gpt-4o")
    parser.add_argument('--mode', type=str, default='FullConnected',
                        choices=['DirectAnswer', 'FullConnected', 'Random', 'Chain','Debate','Layered','Star', 'GTD'],
                        help="Mode of operation. Default is 'FullConnected'.")
    parser.add_argument('--lr', type=float, default=0.1,help="learning rate")
    parser.add_argument('--batch_size', type=int, default=4,help="batch size")
    parser.add_argument('--num_rounds',type=int,default=1,help="Number of optimization/inference rounds for one query")
    parser.add_argument('--pruning_rate', type=float, default=0.25,help="The Rate of Pruning. Default 0.05.")
    parser.add_argument('--num_iterations', type=int, default=10,help="The num of training iterations.")
    parser.add_argument('--domain', type=str, default="gsm8k",help="Domain (the same as dataset name), default 'gsm8k'")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['MathSolver'],
                        help='Specify agent names as a list of strings')
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[4],
                        help='Specify the number of agents for each name in agent_names')
    parser.add_argument('--decision_method', type=str, default='FinalRefer',
                        help='The decison method of the codebook_agent')
    parser.add_argument('--optimized_spatial',action='store_true')
    parser.add_argument('--optimized_temporal',action='store_true')
    parser.add_argument('--answer_type', type=str, default='numeric', choices=['numeric', 'math'],
                        help="Answer checker: 'numeric' (GSM8K/MultiArith/SVAMP) or 'math' (symbolic).")

    # GTD Specific Arguments
    gtd_group = parser.add_argument_group('GTD Mode Options')
    gtd_group.add_argument('--gtd_node_feat_dim', type=int, default=384, help='Node feature dimension for GTD')
    gtd_group.add_argument('--gtd_cond_dim', type=int, default=128, help='Condition vector dimension for GTD')
    gtd_group.add_argument('--gtd_task_cond_input_dim', type=int, default=384, help='Raw input dimension of the task condition embedding')
    gtd_group.add_argument('--gtd_time_emb_dim', type=int, default=128, help='Time embedding dimension for GTD')
    gtd_group.add_argument('--gtd_layers', type=int, default=2, help='Number of layers in the Graph Transformer')
    gtd_group.add_argument('--gtd_heads', type=int, default=2, help='Number of attention heads in the Graph Transformer')
    gtd_group.add_argument('--gtd_diffusion_steps', type=int, default=50, help='Number of timesteps for the diffusion model')
    gtd_group.add_argument('--gtd_candidates', type=int, default=5, help='Number of candidates for Zeroth-Order optimization')
    gtd_group.add_argument('--gtd-generate-data', action='store_true', help='[Phase 1] Generate initial dataset for GTD training.')
    gtd_group.add_argument('--gtd-train-models', action='store_true', help='[Phase 2] Train Proxy and Diffusion models from a dataset.')
    gtd_group.add_argument('--gtd-datagen-limit', type=int, default=50, help='Number of records to use for dataset generation.')
    gtd_group.add_argument('--gtd-dataset-path', type=str, default='datasets/gsm8k/gtd_gsm8k_dataset_training.jsonl', help='Path to the GTD training dataset.')
    gtd_group.add_argument('--gtd-proxy-model-path', type=str, default='checkpoints/gsm8k/proxy_model_gsm8k.pth', help='Path to save/load the proxy model.')
    gtd_group.add_argument('--gtd-diffusion-model-path', type=str, default='checkpoints/gsm8k/diffusion_model_gsm8k.pth', help='Path to save/load the diffusion model.')
    gtd_group.add_argument('--gtd-epochs', type=int, default=10, help='Number of training epochs for Phase 2.')
    gtd_group.add_argument('--gtd-enrich', action='store_true',
                           help='[Phase 1] Use an enriched, diverse set of directed topologies '
                                '(ER graphs at varying density, perturbations, degenerate cases) '
                                'so utility varies and topology choice can become task-dependent.')
    gtd_group.add_argument('--gtd-enrich-seed', type=int, default=0, help='Seed for enriched topology sampling.')

    # Generator selection: diffusion (original) or vqvae (fast VQ-VAE replacement).
    gtd_group.add_argument('--result-setting', type=str, default=None,
                           help='Subdirectory of result/ to write into. Defaults to --domain. '
                                'MATH, SVAMP and MultiArith all run through this pipeline with '
                                '--domain gsm8k, so pass e.g. --result-setting math to keep their '
                                'results out of result/gsm8k/.')
    gtd_group.add_argument('--gtd_generator', type=str, default='diffusion',
                           choices=['diffusion', 'vqvae'],
                           help='Topology generator to use in Phases 2/3.')
    gtd_group.add_argument('--vq_codebook_size', type=int, default=16, help='VQ-VAE codebook size K.')
    gtd_group.add_argument('--vq_code_dim', type=int, default=32, help='VQ-VAE code dimension.')
    gtd_group.add_argument('--vq_hidden_dim', type=int, default=128, help='VQ-VAE encoder/decoder hidden dim.')
    gtd_group.add_argument('--vq_topm', type=int, default=5, help='Number of top codes to decode + rerank at inference.')
    gtd_group.add_argument('--vq_gamma', type=float, default=2.0, help='Reward temperature for soft code targets.')
    gtd_group.add_argument('--vq_epochs', type=int, default=200, help='Training epochs for VQ-VAE and code predictor.')
    gtd_group.add_argument('--vq-model-path', type=str, default='checkpoints/gsm8k/vqvae_model_gsm8k.pth', help='Path to save/load the VQ-VAE.')
    gtd_group.add_argument('--vq-predictor-path', type=str, default='checkpoints/gsm8k/code_predictor_gsm8k.pth', help='Path to save/load the code predictor.')

    # Reward proxy selection: gnn (original GAT teacher) or mlp (distilled, dense,
    # PyG-free student). Orthogonal to --gtd_generator, giving a 2x2 matrix.
    gtd_group.add_argument('--gtd_proxy', type=str, default='gnn', choices=['gnn', 'mlp'],
                           help='Reward proxy to use for guidance/rerank in Phases 2/3.')
    gtd_group.add_argument('--gtd_mlp_distill_codes', type=str, default='on', choices=['on', 'off'],
                           help='VQGraph structure-token alignment term when distilling the MLP proxy (ablation D1).')
    gtd_group.add_argument('--gtd-mlp-proxy-path', type=str, default='checkpoints/gsm8k/mlp_proxy_gsm8k.pth', help='Path to save/load the distilled MLP proxy.')
    gtd_group.add_argument('--gtd-mlp-tokenizer-path', type=str, default='checkpoints/gsm8k/mlp_tokenizer_gsm8k.pth', help='Path to save/load the structure tokenizer.')
    gtd_group.add_argument('--gtd_mlp_tokenizer_k', type=int, default=32, help='Codebook size of the structure tokenizer.')
    gtd_group.add_argument('--gtd_mlp_pool_per_cond', type=int, default=100, help='Synthetic topologies labeled per task condition.')
    gtd_group.add_argument('--gtd_mlp_hidden', type=int, default=256, help='Hidden width of the MLP proxy student.')
    gtd_group.add_argument('--gtd_mlp_epochs', type=int, default=200, help='Distillation epochs for the MLP proxy.')
    gtd_group.add_argument('--gtd_mlp_lambda_code', type=float, default=0.1, help='Weight of the VQGraph code-alignment term.')
    gtd_group.add_argument('--gtd_mlp_lambda_hard', type=float, default=0.5, help='Weight of the ground-truth hard-label term on real rows.')

    # Add missing GNN/MLP hyperparameter arguments
    parser.add_argument('--gnn_hidden_dim', type=int, default=32)
    parser.add_argument('--gnn_layers', type=int, default=2)
    parser.add_argument('--mlp_hidden_dim', type=int, default=64)

    # v2 reward options (mirrors gtd_helpers.add_proxy_args for the flags this
    # runner does not already define locally).
    gtd_group.add_argument('--gtd_mlp_lambda_soft', type=float, default=1.0,
                           help='Teacher soft-label weight; 0 = v2 direct training (teacher excluded).')
    gtd_group.add_argument('--cost_metric', type=str, default='edges', choices=['edges', 'tokens'],
                           help="Phase-1 cost term: 'edges' (original) or 'tokens' (measured, kilotokens).")
    gtd_group.add_argument('--cost_normalize', type=str, default='none', choices=['none', 'per_task'],
                           help="'per_task' divides each row's cost by that task's mean cost.")
    gtd_group.add_argument('--macp_util_weight', type=float, default=1.0)
    gtd_group.add_argument('--macp_cost_weight', type=float, default=-0.1)
    gtd_group.add_argument('--vq_rerank', type=str, default='proxy', choices=['proxy', 'random', 'none'],
                           help="Guidance ablation: proxy rerank / random candidate / Top-1 decode.")
    gtd_group.add_argument('--vq_samples', type=int, default=1,
                           help='Bernoulli samples per decoded code for the candidate set.')

    args = parser.parse_args()
    result_path = codebook_agent_ROOT / "result"
    os.makedirs(result_path, exist_ok=True)
    if len(args.agent_names) != len(args.agent_nums):
        parser.error("The number of agent names must match the number of agent counts.")

    return args

def generate_enriched_topologies(n, seed=0):
    """
    A diverse set of DIRECTED topologies for n agents. Beyond the 6 static families,
    this samples Erdos-Renyi directed graphs at several densities, perturbs the
    known-good families, and includes degenerate (very sparse / partially
    disconnected) graphs. The goal is real variation in utility AND cost so that
    (a) the proxy sees a spread of outcomes and (b) topology choice has a chance to
    become task-dependent instead of "cheapest-that-works always wins".
    """
    rng = random.Random(seed)

    def zero_diag(m):
        for i in range(n):
            m[i][i] = 0
        return m

    tops = {
        'fully_connected': [[1 if i != j else 0 for j in range(n)] for i in range(n)],
        'chain': [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)],
        'star': [[1 if i == 0 and j > 0 else 0 for j in range(n)] for i in range(n)],
        'reverse_chain': [[1 if i == j + 1 else 0 for j in range(n)] for i in range(n)],
        'reverse_star': [[1 if j == 0 and i > 0 else 0 for j in range(n)] for i in range(n)],
        'ring': [[1 if (j == (i + 1) % n) else 0 for j in range(n)] for i in range(n)],
    }

    # Erdos-Renyi directed graphs at several densities.
    for p in (0.25, 0.4, 0.6):
        for k in range(2):
            m = zero_diag([[1 if (i != j and rng.random() < p) else 0 for j in range(n)] for i in range(n)])
            tops[f'er_p{int(p*100)}_{k}'] = m

    # Perturbations of known-good families (add or drop one edge).
    def perturb(base, add):
        m = [row[:] for row in base]
        pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
        if add:
            zeros = [(i, j) for (i, j) in pairs if m[i][j] == 0]
            if zeros:
                i, j = rng.choice(zeros); m[i][j] = 1
        else:
            ones = [(i, j) for (i, j) in pairs if m[i][j] == 1]
            if ones:
                i, j = rng.choice(ones); m[i][j] = 0
        return m

    tops['chain_plus'] = perturb(tops['chain'], add=True)
    tops['star_plus'] = perturb(tops['star'], add=True)
    tops['fc_minus'] = perturb(tops['fully_connected'], add=False)

    # Degenerate / sparse cases that are likely to fail on harder tasks.
    single = zero_diag([[0] * n for _ in range(n)])
    if n >= 2:
        single[0][1] = 1
    tops['single_edge'] = single

    # Deduplicate identical matrices (ER sampling can collide) to avoid wasting
    # LLM executions on the same topology.
    seen, deduped = set(), {}
    for name, m in tops.items():
        key = tuple(tuple(row) for row in m)
        if key in seen:
            continue
        seen.add(key)
        deduped[name] = m
    return deduped


async def generate_initial_dataset(args, dataset):
    """PHASE 1: Generate initial dataset by running baseline topologies."""
    print("--- Starting Phase 1: Initial Dataset Generation ---")
    agent_names_list = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    num_nodes = len(agent_names_list)
    prompt_set = PromptSetRegistry.get(args.domain)
    agent_profiles = [prompt_set.get_description(name) for name in agent_names_list]
    node_features_base = [get_sentence_embedding(p) for p in agent_profiles]

    def generate_static_topologies(n):
        topologies = {
            'fully_connected': [[1 if i != j else 0 for j in range(n)] for i in range(n)],
            'chain': [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)],
            'star': [[1 if i == 0 and j > 0 else 0 for j in range(n)] for i in range(n)],
        }
        # Add a few random graphs for diversity
        for i in range(3):
            topologies[f'random_{i}'] = [[random.randint(0, 1) if i != j else 0 for j in range(n)] for i in range(n)]
        return topologies

    if args.gtd_enrich:
        static_topologies = generate_enriched_topologies(num_nodes, seed=args.gtd_enrich_seed)
        print(f"[enrich] Using {len(static_topologies)} diverse directed topologies per record.")
    else:
        static_topologies = generate_static_topologies(num_nodes)
    generated_data = []
    proxy_data_list = []

    for i, record in enumerate(dataset):
        if i >= args.gtd_datagen_limit: # Limit dataset size for initial run
            print(f"Reached data generation limit ({args.gtd_datagen_limit} records).")
            break
        
        task_query = record["task"]
        true_answer = record["answer"]
        task_condition_embedding = get_sentence_embedding(task_query)
        print(f"\nProcessing record {i}: {task_query[:60]}...")

        for name, topology_matrix in static_topologies.items():
            print(f"  Testing topology: {name}")
            gdesigner_graph = Graph(
                domain=args.domain, llm_name=args.llm_name, agent_names=agent_names_list,
                decision_method=args.decision_method, fixed_spatial_masks=topology_matrix
            )
            # Meter real LLM token consumption for THIS topology's execution.
            pt0 = PromptTokens.instance().value
            ct0 = CompletionTokens.instance().value
            raw_answer, _ = await gdesigner_graph.arun({"task": task_query}, args.num_rounds)
            tokens = (PromptTokens.instance().value - pt0) + (CompletionTokens.instance().value - ct0)

            predict_answer, ok = extract_and_check(args.answer_type, raw_answer[0], true_answer)
            utility = 1.0 if ok else 0.0
            edges = sum(sum(row) for row in topology_matrix)
            # Edge count is an empirically *inverted* proxy for real LLM cost; with
            # --cost_metric tokens the cost term is measured usage in kilotokens.
            cost = (tokens / 1000.0) if args.cost_metric == 'tokens' else edges

            adj_matrix = torch.tensor(topology_matrix, dtype=torch.float)
            edge_index, _ = dense_to_sparse(adj_matrix)
            proxy_data_list.append(Data(
                x=torch.tensor(node_features_base, dtype=torch.float),
                edge_index=edge_index,
                condition=torch.tensor(task_condition_embedding, dtype=torch.float).unsqueeze(0),
                true_rewards=torch.tensor([utility, cost], dtype=torch.float).unsqueeze(0)
            ))

            data_point = {
                'graph': topology_matrix,
                'condition': task_condition_embedding.tolist(),
                'node_features': [feat.tolist() for feat in node_features_base],
                'performance': {'utility': utility, 'cost': cost,
                                'tokens': tokens, 'edges': edges}
            }
            generated_data.append(data_point)

    with open(args.gtd_dataset_path, 'w') as f:
        for item in generated_data:
            f.write(json.dumps(item) + '\n')
    print(f"\n--- Phase 1 Finished: Saved {len(generated_data)} data points to {args.gtd_dataset_path} ---")

async def train_gtd_models(args):
    """PHASE 2: Train the Proxy and Diffusion models from the generated dataset."""
    print(f"--- Starting Phase 2: Training GTD Models from {args.gtd_dataset_path} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the dataset
    proxy_data_list = []
    diffusion_A0_list, diffusion_nodes_list, diffusion_cond_list = [], [], []
    # All-row records (any utility) for the VQ-VAE code predictor's soft targets.
    all_graphs, all_nodes, all_cond, all_util, all_cost = [], [], [], [], []
    with open(args.gtd_dataset_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            # For Proxy Model
            adj_matrix = torch.tensor(item['graph'], dtype=torch.float)
            edge_index, _ = dense_to_sparse(adj_matrix)
            rewards = item['performance']
            proxy_data_item = Data(
                x=torch.tensor(item['node_features'], dtype=torch.float),
                edge_index=edge_index,
                condition=torch.tensor(item['condition'], dtype=torch.float).unsqueeze(0),
                true_rewards=torch.tensor([rewards['utility'], rewards['cost']], dtype=torch.float).unsqueeze(0)
            )
            proxy_data_list.append(proxy_data_item)

            all_graphs.append(item['graph'])
            all_nodes.append(item['node_features'])
            all_cond.append(item['condition'])
            all_util.append(rewards['utility'])
            all_cost.append(rewards['cost'])

            # For the generator (VQ-VAE / diffusion): only high-quality graphs.
            if rewards['utility'] > 0.5:
                diffusion_A0_list.append(item['graph'])
                diffusion_nodes_list.append(item['node_features'])
                diffusion_cond_list.append(item['condition'])

    print(f"Loaded {len(proxy_data_list)} samples for Proxy Model training.")
    print(f"Loaded {len(diffusion_A0_list)} high-quality samples for generator training.")

    if not diffusion_A0_list:
        print("No high-quality graphs found to train the generator. Aborting.")
        return

    # 2. Train Proxy Model
    proxy_model = ProxyRewardModel(
        task_cond_input_dim=args.gtd_task_cond_input_dim,
        node_feature_dim=args.gtd_node_feat_dim,
        condition_dim=args.gtd_cond_dim,
        gnn_hidden_dim=args.gnn_hidden_dim,
        gnn_layers=args.gnn_layers,
        mlp_hidden_dim=args.mlp_hidden_dim,
        num_reward_components=2
    ).to(device)
    pyg_dataloader = PyGDataLoader(proxy_data_list, batch_size=16, shuffle=True)
    optimizer = torch.optim.Adam(proxy_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    print("\n--- Training Proxy Reward Model ---")
    proxy_model.train()
    for epoch in range(args.gtd_epochs):
        total_loss = 0
        for batch in pyg_dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred_rewards = proxy_model(batch)
            loss = criterion(pred_rewards, batch.true_rewards)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}/{args.gtd_epochs}, Proxy Model Loss: {total_loss / len(pyg_dataloader):.4f}")
    
    torch.save(proxy_model.state_dict(), args.gtd_proxy_model_path)
    print(f"--- Saved trained Proxy Model to {args.gtd_proxy_model_path} ---")

    # 2b. Optionally distill the GNN teacher into a dense MLP student (VQGraph-style).
    #     Independent of the generator choice, so all four generator x proxy combos
    #     are supported. The GNN teacher is always trained above and left unchanged.
    if args.gtd_proxy == 'mlp':
        proxy_model.reward_component_names = ['utility', 'cost']
        distill_mlp_proxy(args, device, proxy_model,
                          all_graphs, all_nodes, all_cond, all_util, all_cost)

    # 3. Train the generator (VQ-VAE or diffusion)
    if args.gtd_generator == 'vqvae':
        train_vqvae_generator(args, device, diffusion_A0_list, diffusion_nodes_list,
                              diffusion_cond_list, all_graphs, all_nodes, all_cond,
                              all_util, all_cost)
        return

    diffusion_model = GTDFramework(
        task_cond_input_dim=args.gtd_task_cond_input_dim, node_feature_dim=args.gtd_node_feat_dim,
        condition_dim=args.gtd_cond_dim, time_embed_dim=args.gtd_time_emb_dim, gt_num_layers=args.gtd_layers,
        gt_num_heads=args.gtd_heads, diffusion_num_timesteps=args.gtd_diffusion_steps, device=device
    )

    diffusion_dataset = TensorDataset(
        torch.tensor(diffusion_A0_list, dtype=torch.float),
        torch.tensor(diffusion_nodes_list, dtype=torch.float),
        torch.tensor(diffusion_cond_list, dtype=torch.float)
    )
    diffusion_dataloader = DataLoader(diffusion_dataset, batch_size=16, shuffle=True)

    print("\n--- Training Diffusion Model ---")
    diffusion_model.train_diffusion_model(dataloader=diffusion_dataloader, epochs=args.gtd_epochs, learning_rate=1e-4)
    torch.save(diffusion_model.diffusion_model.state_dict(), args.gtd_diffusion_model_path)
    print(f"--- Saved trained Diffusion Model to {args.gtd_diffusion_model_path} ---")


def train_vqvae_generator(args, device, hq_graphs, hq_nodes, hq_cond,
                          all_graphs, all_nodes, all_cond, all_util, all_cost):
    """Train the VQ-VAE topology generator and its conditional code predictor."""
    print("\n--- Training VQ-VAE Topology Generator ---")
    num_nodes = len(hq_graphs[0])

    # pos_weight for reconstruction BCE = (#off-diagonal zeros) / (#ones) over the HQ set.
    A_hq = torch.tensor(hq_graphs, dtype=torch.float)
    offdiag = ~torch.eye(num_nodes, dtype=torch.bool)
    ones = A_hq[:, offdiag].sum().item()
    zeros = A_hq[:, offdiag].numel() - ones
    pos_weight = zeros / max(ones, 1.0)

    framework = VQTGFramework(
        num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
        node_feature_dim=args.gtd_node_feat_dim, condition_dim=args.gtd_cond_dim,
        code_dim=args.vq_code_dim, num_codes=args.vq_codebook_size,
        vq_hidden_dim=args.vq_hidden_dim, pos_weight=pos_weight,
        top_m=args.vq_topm, device=device,
    )

    # Train the VQ-VAE on the high-quality subset.
    vq_dataset = TensorDataset(
        A_hq,
        torch.tensor(hq_nodes, dtype=torch.float),
        torch.tensor(hq_cond, dtype=torch.float),
    )
    vq_dataloader = DataLoader(vq_dataset, batch_size=16, shuffle=True)
    framework.train_vqvae(vq_dataloader, epochs=args.vq_epochs, learning_rate=3e-4)
    torch.save(framework.vqvae.state_dict(), args.vq_model_path)
    print(f"--- Saved trained VQ-VAE to {args.vq_model_path} ---")

    # Assign codes to ALL rows and train the code predictor on reward-weighted soft targets.
    A_all = torch.tensor(all_graphs, dtype=torch.float)
    X_all = torch.tensor(all_nodes, dtype=torch.float)
    C_all = torch.tensor(all_cond, dtype=torch.float)
    util = torch.tensor(all_util, dtype=torch.float)
    # Same MACP reward the rerank uses, on the same (optionally normalized) cost;
    # the soft targets weight codes by exp(gamma * R), so a stale cost definition
    # here would keep biasing the generator's prior even after the proxy is fixed.
    cost = torch.tensor(normalize_costs(args, all_cond, all_cost), dtype=torch.float)
    rewards = args.macp_util_weight * util + args.macp_cost_weight * cost

    codes = framework.assign_code_labels(A_all, X_all, C_all)
    print(f"Assigned codes to {len(codes)} rows; active codes = {sorted(set(codes.tolist()))}")

    print("\n--- Training Conditional Code Predictor ---")
    framework.train_code_predictor(
        conditions=C_all, code_indices=codes, rewards=rewards,
        epochs=args.vq_epochs, learning_rate=1e-3, gamma=args.vq_gamma,
        use_soft_targets=True,
    )
    torch.save(framework.code_predictor.state_dict(), args.vq_predictor_path)
    print(f"--- Saved trained Code Predictor to {args.vq_predictor_path} ---")


def distill_mlp_proxy(args, device, teacher, all_graphs, all_nodes, all_cond,
                      all_util, all_cost):
    """
    PHASE 2b: distill the trained GNN teacher into a dense MLP student.

    Builds a teacher-labeled synthetic topology pool (zero LLM cost), optionally
    trains a structure tokenizer and adds the VQGraph code-alignment term, then
    distills. Saves the student (+ tokenizer) for Phase 3.
    """
    print("\n--- Distilling GNN proxy into MLP student (VQGraph-style) ---")
    num_nodes = len(all_graphs[0])
    node_features = torch.tensor(all_nodes[0], dtype=torch.float)  # (N, F), constant

    # Distinct task conditions (rows repeat each condition once per topology).
    C_all = torch.tensor(all_cond, dtype=torch.float)
    uniq, seen = [], []
    for i in range(C_all.shape[0]):
        if not any(torch.allclose(C_all[i], u, atol=1e-6) for u in seen):
            seen.append(C_all[i]); uniq.append(C_all[i])
    uniq_cond = torch.stack(uniq, dim=0)
    print(f"[distill] {uniq_cond.shape[0]} distinct conditions, "
          f"{args.gtd_mlp_pool_per_cond} synthetic topologies each.")

    all_cost = normalize_costs(args, all_cond, all_cost)
    real_rewards = torch.tensor(
        [[all_util[i], all_cost[i]] for i in range(len(all_util))], dtype=torch.float)

    pool = build_synthetic_pool(
        conditions=uniq_cond, node_features=node_features,
        teacher=(teacher if args.gtd_mlp_lambda_soft > 0 else None),
        num_nodes=num_nodes, device=device,
        real_graphs=all_graphs, real_conditions=C_all, real_rewards=real_rewards,
        per_cond=args.gtd_mlp_pool_per_cond,
    )
    print(f"[distill] pool size = {pool['adj'].shape[0]} teacher-labeled graphs.")

    tokenizer = None
    use_codes = args.gtd_mlp_distill_codes == 'on'
    if use_codes:
        tokenizer = train_tokenizer(
            adj=pool['adj'], node_features=node_features, cond=pool['cond'],
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            condition_dim=args.gtd_cond_dim, num_codes=args.gtd_mlp_tokenizer_k,
            code_dim=args.vq_code_dim, epochs=args.vq_epochs // 2, device=device,
        )
        torch.save(tokenizer.state_dict(), args.gtd_mlp_tokenizer_path)
        print(f"--- Saved structure tokenizer to {args.gtd_mlp_tokenizer_path} ---")

    student = MLPProxyRewardModel(
        num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
        num_reward_components=2, num_codes=args.gtd_mlp_tokenizer_k,
        hidden_dim=args.gtd_mlp_hidden,
    ).to(device)
    student.reward_component_names = ['utility', 'cost']

    distill_proxy(
        student=student, pool=pool, tokenizer=tokenizer,
        epochs=args.gtd_mlp_epochs, lambda_soft=args.gtd_mlp_lambda_soft,
        lambda_hard=args.gtd_mlp_lambda_hard,
        lambda_code=(args.gtd_mlp_lambda_code if use_codes else 0.0),
        device=device, node_features=node_features,
    )
    torch.save(student.state_dict(), args.gtd_mlp_proxy_path)
    print(f"--- Saved distilled MLP proxy to {args.gtd_mlp_proxy_path} ---")


async def run_gtd_experiment(args, dataset):
    """PHASE 3: Main logic for running experiments with a pre-trained GTD Framework."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--- Starting Phase 3: GTD Inference on device: {device} ---")

    # 1. Initialize GTD Framework and load trained models
    agent_names_list = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    num_nodes = len(agent_names_list)

    # Load the reward proxy: either the GNN teacher or the distilled MLP student.
    if args.gtd_proxy == 'mlp':
        proxy_model = MLPProxyRewardModel(
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            num_reward_components=2, num_codes=args.gtd_mlp_tokenizer_k,
            hidden_dim=args.gtd_mlp_hidden,
        )
        proxy_model.load_state_dict(torch.load(args.gtd_mlp_proxy_path))
        print(f"--- Loaded distilled MLP proxy from {args.gtd_mlp_proxy_path} ---")
    else:
        proxy_model = ProxyRewardModel(
            task_cond_input_dim=args.gtd_task_cond_input_dim, node_feature_dim=args.gtd_node_feat_dim,
            condition_dim=args.gtd_cond_dim, gnn_hidden_dim=args.gnn_hidden_dim, gnn_layers=args.gnn_layers, mlp_hidden_dim=args.mlp_hidden_dim, num_reward_components=2
        )
        proxy_model.load_state_dict(torch.load(args.gtd_proxy_model_path))
    proxy_model.to(device)
    proxy_model.eval()

    # Add reward component names to the loaded proxy model instance
    proxy_model.reward_component_names = ['utility', 'cost']
    macp_weights = {'utility': args.macp_util_weight, 'cost': args.macp_cost_weight}

    # Initialize the generator framework and load its trained weights.
    if args.gtd_generator == 'vqvae':
        gtd_framework = VQTGFramework(
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            node_feature_dim=args.gtd_node_feat_dim, condition_dim=args.gtd_cond_dim,
            code_dim=args.vq_code_dim, num_codes=args.vq_codebook_size,
            vq_hidden_dim=args.vq_hidden_dim, proxy_reward_model=proxy_model,
            macp_weights=macp_weights, top_m=args.vq_topm,
            rerank_mode=getattr(args, 'vq_rerank', 'proxy'),
            samples_per_code=getattr(args, 'vq_samples', 1), device=device,
        )
        gtd_framework.vqvae.load_state_dict(torch.load(args.vq_model_path))
        gtd_framework.code_predictor.load_state_dict(torch.load(args.vq_predictor_path))
        gtd_framework.vqvae.to(device).eval()
        gtd_framework.code_predictor.to(device).eval()
    else:
        gtd_framework = GTDFramework(
            task_cond_input_dim=args.gtd_task_cond_input_dim, node_feature_dim=args.gtd_node_feat_dim,
            condition_dim=args.gtd_cond_dim, time_embed_dim=args.gtd_time_emb_dim, gt_num_layers=args.gtd_layers,
            gt_num_heads=args.gtd_heads, diffusion_num_timesteps=args.gtd_diffusion_steps,
            proxy_reward_model=proxy_model, macp_weights=macp_weights,
            num_candidates_per_step=args.gtd_candidates, device=device
        )
        gtd_framework.diffusion_model.load_state_dict(torch.load(args.gtd_diffusion_model_path))
        gtd_framework.diffusion_model.to(device)
        gtd_framework.diffusion_model.eval()

    print("--- Loaded Pre-trained Proxy and Diffusion models ---")

    # 2. Setup for experiment run
    prompt_set = PromptSetRegistry.get(args.domain)
    agent_profiles = [prompt_set.get_description(name) for name in agent_names_list]
    node_features_base = torch.tensor([get_sentence_embedding(p) for p in agent_profiles]).float().to(device)

    # Result file setup
    current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
    Time.instance().value = current_time
    result_file = result_file_path(codebook_agent_ROOT, args, timestamp=current_time)
    result_dir = result_file.parent

    # 3. Batch Processing Loop
    num_batches = int(len(dataset) / args.batch_size)
    total_solved, total_executed = (0, 0)

    for i_batch in range(num_batches):
        print(f"GTD Batch {i_batch}", 80*'-')
        start_ts = time.time()
        current_batch = dataloader(dataset, args.batch_size, i_batch)
        if not current_batch:
            break
        
        for record in current_batch:
            task_query = record["task"]
            true_answer = record["answer"]

            # Generate task-specific condition
            task_condition_embedding = torch.tensor(get_sentence_embedding(task_query)).float().unsqueeze(0).to(device)

            # Generate topology for this specific task (timed, so the speedup is measured).
            gen_ts = time.time()
            generated_A0_probs = gtd_framework.generate_graphs(
                num_graphs=1,
                num_nodes=num_nodes,
                node_features=node_features_base.unsqueeze(0),
                task_condition=task_condition_embedding,
                use_guidance=True
            )
            gen_time = time.time() - gen_ts
            # Binarize the generated graph
            generated_adj_matrix = (generated_A0_probs.squeeze(0) > 0.5).int()
            print(f"  [{args.gtd_generator}] topology generation time: {gen_time:.4f}s")

            # Create a codebook_agent Graph with the generated topology
            gdesigner_graph = Graph(
                domain=args.domain,
                llm_name=args.llm_name,
                agent_names=agent_names_list,
                decision_method=args.decision_method,
                fixed_spatial_masks=generated_adj_matrix.tolist()
            )

            # Run the multi-agent simulation. Capture token deltas around it so we
            # can report the paper's efficiency metric (token consumption) per task.
            pt0 = PromptTokens.instance().value
            ct0 = CompletionTokens.instance().value
            input_dict = {"task": task_query}
            raw_answer, _ = await gdesigner_graph.arun(input_dict, args.num_rounds)
            task_prompt_tokens = PromptTokens.instance().value - pt0
            task_completion_tokens = CompletionTokens.instance().value - ct0
            task_total_tokens = task_prompt_tokens + task_completion_tokens

            # Process and save results
            predict_answer, is_solved = extract_and_check(args.answer_type, raw_answer[0], true_answer)
            total_solved += is_solved
            total_executed += 1
            accuracy = total_solved / total_executed if total_executed > 0 else 0
            
            print(f"Query: {task_query[:50]}... | Solved: {is_solved} | Accuracy: {accuracy:.3f} "
                  f"| tokens: {task_total_tokens:.0f} (edges={int(generated_adj_matrix.sum())})")

            data = load_result(result_file)
            updated_item = {
                "Question": task_query, "Answer": true_answer, "Response": raw_answer,
                "Attempt answer": predict_answer, "Solved": is_solved,
                "Generated_Topology": generated_adj_matrix.tolist(),
                "Generator": args.gtd_generator, "Generation_time_s": gen_time,
                "Topology_edges": int(generated_adj_matrix.sum()),
                "Prompt_tokens": task_prompt_tokens, "Completion_tokens": task_completion_tokens,
                "Total_tokens": task_total_tokens,
                "Total solved": total_solved, "Total executed": total_executed, "Accuracy": accuracy
            }
            data.append(updated_item)
            with open(result_file, 'w', encoding='utf-8') as file:
                json.dump(data, file, indent=4)

        print(f"Batch time {time.time() - start_ts:.3f}")
        print(f"Cost {Cost.instance().value}")
        print(f"PromptTokens {PromptTokens.instance().value}")
        print(f"CompletionTokens {CompletionTokens.instance().value}")

async def main():
    args = parse_args()
    
    dataset = JSONLReader.parse_file(args.dataset_json)
    dataset = gsm_data_process(dataset)
    
    if args.gtd_generate_data:
        await generate_initial_dataset(args, dataset)
    elif args.gtd_train_models:
        await train_gtd_models(args)
    elif args.mode == 'GTD':
        await run_gtd_experiment(args, dataset)
    else:
        # Fallback to original logic for other modes
        result_file = None
        current_time = Time.instance().value or time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())
        Time.instance().value = current_time
        result_dir = Path(f"{codebook_agent_ROOT}/result/gsm8k")
        result_dir.mkdir(parents=True, exist_ok=True)
        result_file = result_dir / f"{args.domain}_{args.llm_name}_{current_time}.json"
        
        agent_names = [name for name,num in zip(args.agent_names,args.agent_nums) for _ in range(num)]
        decision_method = args.decision_method
        kwargs = get_kwargs(args.mode,len(agent_names))
        graph = Graph(domain="gsm8k",
                    llm_name=args.llm_name,
                    agent_names=agent_names,
                    decision_method=decision_method,
                    optimized_spatial=args.optimized_spatial,
                    optimized_temporal=args.optimized_temporal,
                    **kwargs)
        
        optimizer = None
        if args.mode != 'GTD' and graph.gcn is not None:
            graph.gcn.train()
            optimizer = torch.optim.Adam(graph.gcn.parameters(), lr=args.lr)   
        
        num_batches = int(len(dataset)/args.batch_size)
        total_solved, total_executed = (0, 0)
        
        for i_batch in range(num_batches):
            print(f"Batch {i_batch}",80*'-')
            start_ts = time.time()
            answer_log_probs = []
            answers = []
            
            current_batch = dataloader(dataset,args.batch_size,i_batch)
            if current_batch is None:
                print("No more data available.")
                break
            
            for i_record, record in enumerate(current_batch):
                realized_graph = copy.deepcopy(graph)
                if args.mode != 'GTD':
                    realized_graph.gcn = graph.gcn
                    realized_graph.mlp = graph.mlp
                task = record["task"]
                step = record["step"]
                answer = record["answer"]
                answers.append(answer)
                input_dict = {"task": task}
                answer_log_probs.append(asyncio.create_task(realized_graph.arun(input_dict,args.num_rounds)))
            raw_results = await asyncio.gather(*answer_log_probs)
            raw_answers, log_probs = zip(*raw_results)
            loss_list: List[torch.Tensor] = []
            utilities: List[float] = []
            data = load_result(result_file)
            
            for task_record, answer, log_prob, true_answer in zip(current_batch, raw_answers, log_probs, answers):
                predict_answer = gsm_get_predict(answer[0])
                is_solved = float(predict_answer)==float(true_answer) if predict_answer else False
                total_solved = total_solved + is_solved
                total_executed = total_executed + 1
                accuracy = total_solved/ total_executed
                utility = is_solved
                utilities.append(utility)
                if log_prob is not None:
                    single_loss = -log_prob * utility
                    loss_list.append(single_loss)
                updated_item = {
                    "Question": task_record["task"],
                    "Answer": true_answer,
                    "Step": task_record["step"],
                    "Response": answer,
                    "Attempt answer": predict_answer,
                    "Solved": is_solved,
                    "Total solved": total_solved,
                    "Total executed": total_executed,
                    "Accuracy": accuracy
                }
                data.append(updated_item)
            with open(result_file, 'w',encoding='utf-8') as file:
                json.dump(data, file, indent=4)
            
            if loss_list and (args.optimized_spatial or args.optimized_temporal):
                total_loss = torch.mean(torch.stack(loss_list))
                if optimizer:
                    optimizer.zero_grad()
                    total_loss.backward()
                    optimizer.step()
                
                print(f"Batch time {time.time() - start_ts:.3f}")
                print(f"Accuracy: {accuracy}")
                print("utilities:", utilities)
                print("loss:", total_loss.item())
            else:
                print(f"Batch time {time.time() - start_ts:.3f}")
                print(f"Accuracy: {accuracy}")
                print("utilities:", utilities)

            if i_batch+1 == args.num_iterations:
                args.optimized_spatial = False
                args.optimized_temporal = False
                total_solved = 0
                total_executed = 0
                if graph.gcn:
                    graph.gcn.eval()
                print("Start Eval")
            
            print(f"Cost {Cost.instance().value}")
            print(f"PromptTokens {PromptTokens.instance().value}")
            print(f"CompletionTokens {CompletionTokens.instance().value}")


def get_kwargs(mode:Union[Literal['DirectAnswer'],Literal['FullConnected'],Literal['Random'],Literal['Chain'],Literal['Debate'],Literal['Layered'],Literal['Star'],Literal['GTD']]
               ,N:int):
    initial_spatial_probability: float = 0.5
    fixed_spatial_masks:List[List[int]] = None
    initial_temporal_probability: float = 0.5
    fixed_temporal_masks:List[List[int]] = None
    node_kwargs = None
    
    def generate_layered_graph(n,layer_num=2):
        adj_matrix = [[0 for _ in range(n)] for _ in range(n)]
        base_size = n // layer_num
        remainder = n % layer_num
        layers = []
        for i in range(layer_num):
            size = base_size + (1 if i < remainder else 0)
            layers.extend([i] * size)
        random.shuffle(layers)
        for i in range(n):
            current_layer = layers[i]
            for j in range(n):
                if layers[j] == current_layer + 1:
                    adj_matrix[i][j] = 1
        return adj_matrix
    
    def generate_star_graph(n):
        matrix = [[0] * n for _ in range(n)]
        for i in range(0, n):
            for j in range(i+1,n):
                matrix[i][j] = 1
        return matrix
    
    if mode=='DirectAnswer':
        fixed_spatial_masks = [[0]]
        fixed_temporal_masks = [[0]]
        node_kwargs = [{'role':'Programming Expert'}]
    elif mode=='FullConnected':
        fixed_spatial_masks = [[1 if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for _ in range(N)] for _ in range(N)]
    elif mode=='Random':
        fixed_spatial_masks = [[random.randint(0, 1)  if i!=j else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[random.randint(0, 1) for _ in range(N)] for _ in range(N)]
    elif mode=='Chain':
        fixed_spatial_masks = [[1 if i==j+1 else 0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 if i==0 and j==N-1 else 0 for i in range(N)] for j in range(N)]
    elif mode == 'Debate':
        fixed_spatial_masks = [[0 for i in range(N)] for j in range(N)]
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Layered':
        fixed_spatial_masks = generate_layered_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'Star':
        fixed_spatial_masks = generate_star_graph(N)
        fixed_temporal_masks = [[1 for i in range(N)] for j in range(N)]
    elif mode == 'GTD':
        pass # GTD mode does not require predefined masks.
    
    return {"initial_spatial_probability": initial_spatial_probability,
            "fixed_spatial_masks": fixed_spatial_masks,
            "initial_temporal_probability": initial_temporal_probability,
            "fixed_temporal_masks": fixed_temporal_masks,
            "node_kwargs":node_kwargs}    

if __name__ == '__main__':
    asyncio.run(main())