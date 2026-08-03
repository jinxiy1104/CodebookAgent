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
sys.stdout.reconfigure(encoding='utf-8')

from codebook_agent.utils.const import codebook_agent_ROOT
from codebook_agent.graph.graph import Graph
from codebook_agent.tools.reader.readers import JSONLReader
import codebook_agent.agents  # Import to register all agent classes
from codebook_agent.utils.globals import Time
from codebook_agent.utils.globals import Cost, PromptTokens, CompletionTokens
from benchmarks.math_dataset import math_data_process, math_get_predict, math_check_correctness

from codebook_agent.topology.diffusion_framework import GTDFramework
from codebook_agent.topology.proxy_reward_model import ProxyRewardModel
from codebook_agent.topology.helpers import (add_vqvae_args, add_proxy_args, load_gtd_dataset,
                                       train_vqvae_generator, build_generator,
                                       distill_mlp_proxy, build_proxy,
                                       result_file_path)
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

    with open(result_file, 'r',encoding='utf-8') as file:
        data = json.load(file)
    return data

def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch*batch_size:i_batch*batch_size + batch_size]
    
def parse_args():
    parser = argparse.ArgumentParser(description="codebook_agent Experiments on MATH")
    parser.add_argument("--dataset_json", type=str, default="datasets/MATH/test500.jsonl")
    parser.add_argument("--llm_name", type=str, default="gpt-4o")
    parser.add_argument('--mode', type=str, default='GTD', choices=['GTD'])
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_rounds',type=int,default=1)
    parser.add_argument('--domain', type=str, default="math")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['MathSolver'])
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[4])
    parser.add_argument('--decision_method', type=str, default='FinalRefer')
    
    gtd_group = parser.add_argument_group('GTD Mode Options')
    gtd_group.add_argument('--gtd_node_feat_dim', type=int, default=384)
    gtd_group.add_argument('--gtd_cond_dim', type=int, default=128)
    gtd_group.add_argument('--gtd_task_cond_input_dim', type=int, default=384)
    gtd_group.add_argument('--gtd_time_emb_dim', type=int, default=128)
    gtd_group.add_argument('--gtd_layers', type=int, default=2)
    gtd_group.add_argument('--gtd_heads', type=int, default=2)
    gtd_group.add_argument('--gtd_diffusion_steps', type=int, default=50)
    gtd_group.add_argument('--gtd_candidates', type=int, default=5)
    gtd_group.add_argument('--gtd-generate-data', action='store_true')
    gtd_group.add_argument('--gtd-train-models', action='store_true')
    gtd_group.add_argument('--gtd-datagen-limit', type=int, default=50)
    gtd_group.add_argument('--gtd-dataset-path', type=str, default='datasets/MATH/gtd_math_dataset.jsonl')
    gtd_group.add_argument('--gtd-proxy-model-path', type=str, default='checkpoints/math/proxy_model_math.pth')
    gtd_group.add_argument('--gtd-diffusion-model-path', type=str, default='checkpoints/math/diffusion_model_math.pth')
    gtd_group.add_argument('--gtd-epochs', type=int, default=10)
    
    # Add missing GNN/MLP hyperparameter arguments
    parser.add_argument('--gnn_hidden_dim', type=int, default=128)
    parser.add_argument('--gnn_layers', type=int, default=2)
    parser.add_argument('--mlp_hidden_dim', type=int, default=256)
    
    # Add missing GTDFramework hyperparameter arguments
    parser.add_argument('--time_embed_dim', type=int, default=128)
    parser.add_argument('--gt_num_layers', type=int, default=4)
    parser.add_argument('--gt_num_heads', type=int, default=8)

    add_vqvae_args(parser)
    add_proxy_args(parser)
    args = parser.parse_args()
    return args

async def generate_initial_dataset(args, dataset):
    print("--- Starting Phase 1: Initial Dataset Generation for MATH---")
    agent_names_list = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    num_nodes = len(agent_names_list)
    prompt_set = PromptSetRegistry.get("gsm8k") # Reuse gsm8k prompts
    agent_profiles = [prompt_set.get_description(name) for name in agent_names_list]
    node_features_base = [get_sentence_embedding(p) for p in agent_profiles]

    def generate_static_topologies(n):
        topologies = {
            'fully_connected': [[1 if i != j else 0 for j in range(n)] for i in range(n)],
            'chain': [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)],
            'star': [[1 if i == 0 and j > 0 else 0 for j in range(n)] for i in range(n)],
        }
        for i in range(3):
            topologies[f'random_{i}'] = [[random.randint(0, 1) if i != j else 0 for j in range(n)] for i in range(n)]
        return topologies

    static_topologies = generate_static_topologies(num_nodes)
    generated_data = []
    proxy_data_list = []

    for i, record in enumerate(dataset):
        if i >= args.gtd_datagen_limit:
            break
        
        task_query = record["task"]
        true_answer = record["answer"]
        task_condition_embedding = get_sentence_embedding(task_query)
        print(f"\nProcessing record {i}: {task_query[:60]}...")

        for name, topology_matrix in static_topologies.items():
            print(f"  Testing topology: {name}")
            gdesigner_graph = Graph(
                domain="gsm8k", llm_name=args.llm_name, agent_names=agent_names_list,
                decision_method=args.decision_method, fixed_spatial_masks=topology_matrix
            )
            # Meter real LLM token consumption for THIS topology's execution.
            pt0 = PromptTokens.instance().value
            ct0 = CompletionTokens.instance().value
            raw_answer, _ = await gdesigner_graph.arun({"task": task_query}, args.num_rounds)
            tokens = (PromptTokens.instance().value - pt0) + (CompletionTokens.instance().value - ct0)

            predict_answer = math_get_predict(raw_answer[0])
            is_solved = math_check_correctness(predict_answer, true_answer)
            utility = 1.0 if is_solved else 0.0
            edges = sum(sum(row) for row in topology_matrix)
            # See run_humaneval.py: edge count is an inverted proxy for real LLM cost.
            # --cost_metric tokens uses measured usage, in kilotokens.
            cost = (tokens / 1000.0) if args.cost_metric == 'tokens' else edges

            generated_data.append({'graph': topology_matrix, 'condition': task_condition_embedding.tolist(),
                                   'node_features': [f.tolist() for f in node_features_base],
                                   'performance': {'utility': utility, 'cost': cost,
                                                   'tokens': tokens, 'edges': edges}})

    with open(args.gtd_dataset_path, 'w') as f:
        for item in generated_data:
            f.write(json.dumps(item) + '\n')
    print(f"\n--- Phase 1 Finished: Saved {len(generated_data)} data points to {args.gtd_dataset_path} ---")

async def train_gtd_models(args):
    print(f"--- Starting Phase 2: Training GTD Models from {args.gtd_dataset_path} ---")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    proxy_data_list, diffusion_A0_list, diffusion_nodes_list, diffusion_cond_list = [], [], [], []
    with open(args.gtd_dataset_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            adj_matrix = torch.tensor(item['graph'], dtype=torch.float)
            edge_index, _ = dense_to_sparse(adj_matrix)
            rewards = item['performance']
            proxy_data_list.append(Data(
                x=torch.tensor(item['node_features'], dtype=torch.float), edge_index=edge_index,
                condition=torch.tensor(item['condition'], dtype=torch.float).unsqueeze(0),
                true_rewards=torch.tensor([rewards['utility'], rewards['cost']], dtype=torch.float).unsqueeze(0)
            ))
            if rewards['utility'] >= 0.0:
                diffusion_A0_list.append(item['graph'])
                diffusion_nodes_list.append(item['node_features'])
                diffusion_cond_list.append(item['condition'])

    # Always train models even if no high-quality data (will use all available data)
    if not diffusion_A0_list:
        print("Warning: No high-quality graphs found, but proceeding with available data for training.")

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
        for batch in pyg_dataloader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred_rewards = proxy_model(batch)
            loss = criterion(pred_rewards, batch.true_rewards)
            loss.backward()
            optimizer.step()
    torch.save(proxy_model.state_dict(), args.gtd_proxy_model_path)

    # Optionally train the dense MLP proxy (v1 distill or v2 direct, per
    # --gtd_mlp_lambda_soft). Independent of the generator choice.
    if args.gtd_proxy == 'mlp':
        proxy_model.reward_component_names = ['utility', 'cost']
        _, allrows_for_distill = load_gtd_dataset(args.gtd_dataset_path)
        distill_mlp_proxy(args, device, proxy_model, allrows_for_distill)

    # Train the generator: VQ-VAE (+ code predictor) or diffusion.
    if args.gtd_generator == 'vqvae':
        hq, allrows = load_gtd_dataset(args.gtd_dataset_path)
        train_vqvae_generator(args, device, hq, allrows)
        print("--- Phase 2 Finished ---")
        return

    diffusion_model = GTDFramework(
        task_cond_input_dim=args.gtd_task_cond_input_dim,
        node_feature_dim=args.gtd_node_feat_dim,
        condition_dim=args.gtd_cond_dim,
        time_embed_dim=args.time_embed_dim,
        gt_num_layers=args.gt_num_layers,
        gt_num_heads=args.gt_num_heads,
        device=device
    )
    # Ensure we have data for training, even if all are low quality
    if not diffusion_A0_list:
        # Use all available data if no high-quality data exists
        with open(args.gtd_dataset_path, 'r') as f:
            for line in f:
                item = json.loads(line)
                diffusion_A0_list.append(item['graph'])
                diffusion_nodes_list.append(item['node_features'])
                diffusion_cond_list.append(item['condition'])
    
    if diffusion_A0_list:  # Only train if we have any data at all
        diffusion_dataset = TensorDataset(
            torch.tensor(diffusion_A0_list, dtype=torch.float),
            torch.tensor(diffusion_nodes_list, dtype=torch.float),
            torch.tensor(diffusion_cond_list, dtype=torch.float)
        )
        diffusion_dataloader = DataLoader(diffusion_dataset, batch_size=16, shuffle=True)
        
        print("\n--- Training Diffusion Model ---")
        diffusion_model.train_diffusion_model(dataloader=diffusion_dataloader, epochs=args.gtd_epochs, learning_rate=1e-4)
    
    torch.save(diffusion_model.diffusion_model.state_dict(), args.gtd_diffusion_model_path)
    print("--- Phase 2 Finished ---")

async def run_gtd_experiment(args, dataset):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent_names_list = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    num_nodes = len(agent_names_list)

    proxy_model = build_proxy(args, num_nodes, device)
    macp_weights = {'utility': args.macp_util_weight, 'cost': args.macp_cost_weight}
    gtd_framework = build_generator(args, num_nodes, proxy_model, macp_weights, device)

    prompt_set = PromptSetRegistry.get("gsm8k")
    agent_profiles = [prompt_set.get_description(name) for name in agent_names_list]
    node_features_base = torch.tensor([get_sentence_embedding(p) for p in agent_profiles]).float().to(device)

    result_file = result_file_path(codebook_agent_ROOT, args)
    result_dir = result_file.parent

    total_solved, total_executed = 0, 0
    for record in dataset:
        task_query, true_answer = record["task"], record["answer"]
        task_condition = torch.tensor(get_sentence_embedding(task_query)).float().unsqueeze(0).to(device)

        gen_ts = time.time()
        adj_matrix = (gtd_framework.generate_graphs(1, num_nodes, node_features_base.unsqueeze(0), task_condition, True).squeeze(0) > 0.5).int()
        gen_time = time.time() - gen_ts

        gdesigner_graph = Graph(
            domain="gsm8k", llm_name=args.llm_name, agent_names=agent_names_list,
            decision_method=args.decision_method, fixed_spatial_masks=adj_matrix.tolist()
        )
        pt0 = PromptTokens.instance().value; ct0 = CompletionTokens.instance().value
        raw_answer, _ = await gdesigner_graph.arun({"task": task_query}, args.num_rounds)
        task_total_tokens = (PromptTokens.instance().value - pt0) + (CompletionTokens.instance().value - ct0)

        predict_answer = math_get_predict(raw_answer[0])
        # MATH must be scored with the symbolic checker, not plain
        # string equality (undercounts ~8 points on LaTeX fractions/roots/tuples).
        is_solved = bool(math_check_correctness(predict_answer, true_answer))
        total_solved += is_solved
        total_executed += 1

        data = load_result(result_file)
        data.append({
            "Question": task_query, "Solved": is_solved,
            "Generated_Topology": adj_matrix.tolist(),
            "Generator": args.gtd_generator, "Generation_time_s": gen_time,
            "Topology_edges": int(adj_matrix.sum()), "Total_tokens": task_total_tokens,
            "Accuracy": total_solved/total_executed,
        })
        with open(result_file, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"Accuracy: {total_solved/total_executed:.3f} | tokens: {task_total_tokens} "
              f"(edges={int(adj_matrix.sum())}, gen={gen_time*1000:.1f}ms)")

async def main():
    args = parse_args()
    dataset = JSONLReader.parse_file(args.dataset_json)
    dataset = math_data_process(dataset)
    
    if args.gtd_generate_data:
        await generate_initial_dataset(args, dataset)
    elif args.gtd_train_models:
        await train_gtd_models(args)
    else:
        await run_gtd_experiment(args, dataset)

if __name__ == '__main__':
    asyncio.run(main())
