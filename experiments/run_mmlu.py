import sys
import os
import argparse
import json
import time
import asyncio
from pathlib import Path
import torch
import random
sys.stdout.reconfigure(encoding='utf-8')

from codebook_agent.utils.const import codebook_agent_ROOT
from codebook_agent.graph.graph import Graph
from codebook_agent.tools.reader.readers import JSONLReader
import codebook_agent.agents  # Import to register all agent classes
from codebook_agent.utils.globals import Time, Cost, PromptTokens, CompletionTokens
from benchmarks.mmlu_dataset import mmlu_data_process, mmlu_get_predict, mmlu_check_correctness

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
    try:
        return json.load(open(result_file, 'r',encoding='utf-8'))
    except (json.JSONDecodeError, ValueError):
        return []

def dataloader(data_list, batch_size, i_batch):
    return data_list[i_batch*batch_size:i_batch*batch_size + batch_size]

def parse_args():
    parser = argparse.ArgumentParser(description="codebook_agent Experiments on MMLU")
    parser.add_argument("--dataset_json", type=str, default="datasets/MMLU/mmlu.jsonl")
    parser.add_argument("--llm_name", type=str, default="gpt-4o")
    parser.add_argument('--mode', type=str, default='GTD', choices=['GTD'])
    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--num_rounds',type=int,default=1)
    parser.add_argument('--domain', type=str, default="mmlu")
    parser.add_argument('--agent_names', nargs='+', type=str, default=['KnowledgeableAcademic', 'LogicalDeductionMaster', 'CriticalThinker'])
    parser.add_argument('--agent_nums', nargs='+', type=int, default=[1, 1, 1])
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
    gtd_group.add_argument('--gtd-dataset-path', type=str, default='datasets/MMLU/gtd_mmlu_dataset.jsonl')
    gtd_group.add_argument('--gtd-proxy-model-path', type=str, default='checkpoints/mmlu/proxy_model_mmlu.pth')
    gtd_group.add_argument('--gtd-diffusion-model-path', type=str, default='checkpoints/mmlu/diffusion_model_mmlu.pth')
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
        for i in range(3):
            topologies[f'random_{i}'] = [[random.randint(0, 1) if i != j else 0 for j in range(n)] for i in range(n)]
        return topologies
    static_topologies = generate_static_topologies(num_nodes)
    
    generated_data = []
    for i, record in enumerate(dataset):
        if i >= args.gtd_datagen_limit: break
        task_query, true_answer, choices = record["task"], record["answer"], record["choices"]
        task_condition_embedding = get_sentence_embedding(task_query)

        for name, topology_matrix in static_topologies.items():
            gdesigner_graph = Graph(args.domain, args.llm_name, agent_names_list, args.decision_method, fixed_spatial_masks=topology_matrix)
            # Meter real LLM token consumption for THIS topology's execution.
            pt0 = PromptTokens.instance().value
            ct0 = CompletionTokens.instance().value
            raw_answer, _ = await gdesigner_graph.arun({"task": task_query}, args.num_rounds)
            tokens = (PromptTokens.instance().value - pt0) + (CompletionTokens.instance().value - ct0)

            predict_index = mmlu_get_predict(raw_answer[0], choices); print(f"Model response: {raw_answer[0]}"); print(f"Predicted index: {predict_index}"); print(f"True answer: {true_answer}"); print(f"Comparison result: {predict_index == true_answer}"); print("---")
            utility = 1.0 if predict_index == true_answer else 0.0
            edges = sum(sum(row) for row in topology_matrix)
            # See run_humaneval.py: edge count is an inverted proxy for real LLM cost.
            # --cost_metric tokens uses measured usage, in kilotokens so the existing
            # MACP weight (-0.1) stays on the same scale as utility (0-1).
            cost = (tokens / 1000.0) if args.cost_metric == 'tokens' else edges

            generated_data.append({
                'graph': topology_matrix, 'condition': task_condition_embedding.tolist(),
                'node_features': [feat.tolist() for feat in node_features_base],
                'performance': {'utility': utility, 'cost': cost,
                                'tokens': tokens, 'edges': edges}
            })

    with open(args.gtd_dataset_path, 'w') as f:
        for item in generated_data:
            f.write(json.dumps(item) + '\n')

async def train_gtd_models(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proxy_data_list, diffusion_A0_list, diffusion_nodes_list, diffusion_cond_list = [], [], [], []
    with open(args.gtd_dataset_path, 'r') as f:
        for line in f:
            item = json.loads(line)
            rewards = item['performance']
            proxy_data_list.append(Data(
                x=torch.tensor(item['node_features'], dtype=torch.float), 
                edge_index=dense_to_sparse(torch.tensor(item['graph'], dtype=torch.float))[0],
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
    optimizer = torch.optim.Adam(proxy_model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()
    proxy_model.train()
    for _ in range(args.gtd_epochs):
        for batch in PyGDataLoader(proxy_data_list, batch_size=16, shuffle=True):
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(proxy_model(batch), batch.true_rewards)
            loss.backward()
            optimizer.step()
    torch.save(proxy_model.state_dict(), args.gtd_proxy_model_path)

    # Optionally distill the GNN teacher into a dense MLP student. Independent of
    # the generator, so all four generator x proxy combos are supported.
    if args.gtd_proxy == 'mlp':
        proxy_model.reward_component_names = ['utility', 'cost']
        _, allrows_for_distill = load_gtd_dataset(args.gtd_dataset_path)
        distill_mlp_proxy(args, device, proxy_model, allrows_for_distill)

    if args.gtd_generator == 'vqvae':
        hq, allrows = load_gtd_dataset(args.gtd_dataset_path)
        train_vqvae_generator(args, device, hq, allrows)
        return

    gtd_framework = GTDFramework(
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
        gtd_framework.train_diffusion_model(
            dataloader=DataLoader(TensorDataset(
                torch.tensor(diffusion_A0_list, dtype=torch.float),
                torch.tensor(diffusion_nodes_list, dtype=torch.float),
                torch.tensor(diffusion_cond_list, dtype=torch.float)
            ), batch_size=16, shuffle=True),
            epochs=args.gtd_epochs
        )
    
    torch.save(gtd_framework.diffusion_model.state_dict(), args.gtd_diffusion_model_path)

async def run_gtd_experiment(args, dataset):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent_names_list = [name for name, num in zip(args.agent_names, args.agent_nums) for _ in range(num)]
    num_nodes = len(agent_names_list)

    # Load the selected reward proxy: GNN teacher or distilled dense MLP student.
    proxy_model = build_proxy(args, num_nodes, device)
    macp_weights = {'utility': args.macp_util_weight, 'cost': args.macp_cost_weight}

    gtd_framework = build_generator(args, num_nodes, proxy_model, macp_weights, device)

    prompt_set = PromptSetRegistry.get(args.domain)
    agent_profiles = [prompt_set.get_description(name) for name in agent_names_list]
    node_features_base = torch.tensor([get_sentence_embedding(p) for p in agent_profiles]).float().to(device)

    result_file = result_file_path(codebook_agent_ROOT, args)
    result_file.parent.mkdir(parents=True, exist_ok=True)

    total_solved, total_executed = 0, 0
    for record in dataset:
        task_query, true_answer, choices = record["task"], record["answer"], record["choices"]
        task_condition = torch.tensor(get_sentence_embedding(task_query)).float().unsqueeze(0).to(device)
        gen_ts = time.time()
        adj_matrix = (gtd_framework.generate_graphs(1, num_nodes, node_features_base.unsqueeze(0), task_condition, True).squeeze(0) > 0.5).int()
        gen_time = time.time() - gen_ts
        print(f"  [{args.gtd_generator}] topology generation time: {gen_time:.4f}s")

        gdesigner_graph = Graph(
            domain=args.domain, llm_name=args.llm_name, agent_names=agent_names_list,
            decision_method=args.decision_method, fixed_spatial_masks=adj_matrix.tolist()
        )
        pt0 = PromptTokens.instance().value; ct0 = CompletionTokens.instance().value
        raw_answer, _ = await gdesigner_graph.arun({"task": task_query}, args.num_rounds)
        task_total_tokens = (PromptTokens.instance().value - pt0) + (CompletionTokens.instance().value - ct0)

        predict_index = mmlu_get_predict(raw_answer[0], choices)
        is_solved = predict_index == true_answer
        total_solved += is_solved
        total_executed += 1

        data = load_result(result_file)
        data.append({"Question": task_query, "Solved": bool(is_solved), "Generator": args.gtd_generator,
                     "Generation_time_s": gen_time, "Total_tokens": task_total_tokens,
                     "Topology_edges": int(adj_matrix.sum()), "Accuracy": total_solved/total_executed})
        with open(result_file, 'w') as f: json.dump(data, f, indent=4)
        print(f"Query: {task_query[:50]}... | Solved: {bool(is_solved)} | Accuracy: {total_solved/total_executed:.3f} "
              f"| tokens: {task_total_tokens:.0f} (edges={int(adj_matrix.sum())})")

async def main():
    args = parse_args()
    dataset = JSONLReader.parse_file(args.dataset_json)
    dataset = mmlu_data_process(dataset)
    
    if args.gtd_generate_data:
        await generate_initial_dataset(args, dataset)
    elif args.gtd_train_models:
        await train_gtd_models(args)
    else:
        await run_gtd_experiment(args, dataset)

if __name__ == '__main__':
    asyncio.run(main())
