"""Shared helpers so any benchmark's run_*.py can use the VQ-VAE generator with a
few lines instead of duplicating the integration. Keeps the diffusion path intact.
"""
import json
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, TensorDataset

from .codebook_framework import VQTGFramework
from .diffusion_framework import GTDFramework
from .proxy_reward_model import ProxyRewardModel
from .mlp_proxy import (MLPProxyRewardModel, build_synthetic_pool,
                        train_tokenizer, distill_proxy)


def combo_tag(args):
    """Short generator+proxy tag: diffgnn / diffmlp / vqgnn / vqmlp.

    Matches the naming used by the archived eval logs and result files, so a
    result JSON, its log, and its table cell all carry the same tag.
    """
    gen = 'vq' if getattr(args, 'gtd_generator', 'diffusion') == 'vqvae' else 'diff'
    return gen + getattr(args, 'gtd_proxy', 'gnn')


def result_file_path(root, args, timestamp=None):
    """result/<setting>/<llm>_<combo>_<timestamp>_<pid>.json

    The combo tag makes the file self-describing (the old name recorded only
    the LLM and a start timestamp, so a JSON could not be traced back to the
    generator/proxy that produced it). The pid suffix is what prevents
    collisions: the runner used to name files by start-second alone, so two
    parallel chains sharing a result directory that started within the same
    second appended into a single file.
    """
    setting = getattr(args, 'result_setting', None) or args.domain
    stamp = timestamp or time.strftime('%Y%m%d-%H%M%S')
    result_dir = Path(root) / 'result' / setting
    result_dir.mkdir(parents=True, exist_ok=True)
    name = f'{args.llm_name}_{combo_tag(args)}_{stamp}_{os.getpid()}.json'
    return result_dir / name


def add_vqvae_args(parser):
    """Add the generator-selection + VQ-VAE args to an existing argparse parser."""
    g = parser.add_argument_group('VQ-VAE generator options')
    g.add_argument('--result-setting', type=str, default=None,
                   help='Subdirectory of result/ to write into. Defaults to --domain. '
                        'Set this when several benchmarks share one --domain (e.g. MATH, '
                        'SVAMP and MultiArith all run through the gsm8k pipeline) so their '
                        'results do not land in the same directory.')
    g.add_argument('--gtd_generator', type=str, default='diffusion', choices=['diffusion', 'vqvae'])
    g.add_argument('--vq_codebook_size', type=int, default=16)
    g.add_argument('--vq_code_dim', type=int, default=32)
    g.add_argument('--vq_hidden_dim', type=int, default=128)
    g.add_argument('--vq_topm', type=int, default=5)
    g.add_argument('--vq_gamma', type=float, default=2.0)
    g.add_argument('--vq_epochs', type=int, default=200)
    g.add_argument('--vq-model-path', type=str, default='vqvae_model.pth')
    g.add_argument('--vq-predictor-path', type=str, default='code_predictor.pth')
    g.add_argument('--vq_rerank', type=str, default='proxy', choices=['proxy', 'random', 'none'],
                   help="Guidance ablation: 'proxy' = normal proxy rerank; 'random' = "
                        "uniform-random candidate; 'none' = Top-1 code decode (prior only).")
    g.add_argument('--vq_samples', type=int, default=1,
                   help='Bernoulli samples per decoded code when building the candidate '
                        'set (1 = deterministic threshold decode). More samples widen the '
                        'candidate pool the proxy reranks over.')
    return parser


def add_proxy_args(parser):
    """
    Reward-proxy selection (GNN teacher vs distilled MLP student) + the cost metric.

    `--cost_metric tokens` replaces the reward's `cost = edge count` with the
    *measured* LLM token usage of that topology's execution (in kilotokens, so the
    existing MACP weight -0.1 stays on utility's 0-1 scale). This matters because
    edge count is empirically an **inverted** proxy for real cost: denser graphs let
    agents read each other's answers and converge with shorter completions, so
    fewer edges cost MORE tokens (measured corr(edges, tokens) ~= -0.4).
    """
    g = parser.add_argument_group('Reward proxy options')
    g.add_argument('--gtd_proxy', type=str, default='gnn', choices=['gnn', 'mlp'],
                   help='Reward proxy: original GNN teacher, or the distilled dense MLP student.')
    g.add_argument('--gtd_mlp_distill_codes', type=str, default='on', choices=['on', 'off'],
                   help='VQGraph structure-token alignment term when distilling (ablation D1).')
    g.add_argument('--gtd-mlp-proxy-path', type=str, default='mlp_proxy.pth')
    g.add_argument('--gtd-mlp-tokenizer-path', type=str, default='mlp_tokenizer.pth')
    g.add_argument('--gtd_mlp_tokenizer_k', type=int, default=32)
    g.add_argument('--gtd_mlp_pool_per_cond', type=int, default=100)
    g.add_argument('--gtd_mlp_hidden', type=int, default=256)
    g.add_argument('--gtd_mlp_epochs', type=int, default=200)
    g.add_argument('--gtd_mlp_lambda_code', type=float, default=0.1)
    g.add_argument('--gtd_mlp_lambda_hard', type=float, default=0.5)
    g.add_argument('--gtd_mlp_lambda_soft', type=float, default=1.0,
                   help='Weight of the teacher soft-label term. 1.0 = original v1 '
                        'distillation; 0 = v2 direct training, where the topology-blind '
                        'GNN teacher exits the training path entirely (its labels are '
                        'per-condition constants that blunt the ranking signal) and the '
                        'reward head learns from real execution outcomes only.')
    g.add_argument('--cost_metric', type=str, default='edges', choices=['edges', 'tokens'],
                   help="Phase-1 cost term: 'edges' (original) or 'tokens' (measured usage, kilotokens).")
    g.add_argument('--cost_normalize', type=str, default='none', choices=['none', 'per_task'],
                   help="'per_task' divides each row's cost by the mean cost over all "
                        "topologies of the SAME task before it reaches any consumer "
                        "(proxy hard labels + code-predictor soft targets). Reranking only "
                        "ever compares candidates within one task, so this is lossless for "
                        "selection while (a) removing task difficulty as a variance source "
                        "the cost head would otherwise have to model and (b) pinning the "
                        "cost scale near 1.0 so a small MACP cost weight stays dominated "
                        "by utility on every task, easy or hard.")
    g.add_argument('--macp_util_weight', type=float, default=1.0,
                   help='MACP composite-reward weight on predicted utility.')
    g.add_argument('--macp_cost_weight', type=float, default=-0.1,
                   help='MACP composite-reward weight on predicted cost. Applied at '
                        'reranking AND in the code-predictor soft targets. Keep |weight| '
                        'small: utility (accuracy) is the primary objective.')
    return parser


def normalize_costs(args, all_C, all_c):
    """
    Apply the selected cost normalization to per-row costs.

    Groups rows by (exact) task condition and divides each cost by that task's mean
    cost, so 1.0 == "average cost for this task". Returns a new list; 'none' returns
    the input unchanged.
    """
    if getattr(args, 'cost_normalize', 'none') != 'per_task':
        return all_c
    groups = {}
    for i, c in enumerate(all_C):
        groups.setdefault(tuple(c), []).append(i)
    normed = list(all_c)
    for idxs in groups.values():
        mean = sum(all_c[i] for i in idxs) / len(idxs)
        denom = max(mean, 1e-8)
        for i in idxs:
            normed[i] = all_c[i] / denom
    print(f"[cost] per-task normalization over {len(groups)} tasks: "
          f"cost range [{min(normed):.3f}, {max(normed):.3f}] (1.0 = task mean)")
    return normed


def distill_mlp_proxy(args, device, teacher, allrows):
    """
    PHASE 2b: train the dense MLP proxy student.

    v1 (--gtd_mlp_lambda_soft > 0): distill from the GNN teacher over a
    teacher-labeled synthetic pool, plus ground-truth hard labels on real rows.
    v2 (--gtd_mlp_lambda_soft 0): the teacher exits the training path -- the reward
    head learns from real execution outcomes only, and the synthetic pool serves
    just the structure tokenizer / code-alignment term (which needs no labels).
    Independent of the generator choice.
    """
    all_A, all_X, all_C, all_u, all_c = allrows
    all_c = normalize_costs(args, all_C, all_c)
    num_nodes = len(all_A[0])
    node_features = torch.tensor(all_X[0], dtype=torch.float)
    C_all = torch.tensor(all_C, dtype=torch.float)

    uniq = []
    for i in range(C_all.shape[0]):
        if not any(torch.allclose(C_all[i], u, atol=1e-6) for u in uniq):
            uniq.append(C_all[i])
    uniq_cond = torch.stack(uniq, dim=0)
    lambda_soft = args.gtd_mlp_lambda_soft
    mode = 'distilling from GNN teacher' if lambda_soft > 0 else \
           'direct training (v2, teacher excluded)'
    print(f"\n--- MLP proxy student: {mode} "
          f"({uniq_cond.shape[0]} conditions x {args.gtd_mlp_pool_per_cond} topologies) ---")

    real_rewards = torch.tensor([[all_u[i], all_c[i]] for i in range(len(all_u))],
                                dtype=torch.float)
    pool = build_synthetic_pool(
        conditions=uniq_cond, node_features=node_features,
        teacher=(teacher if lambda_soft > 0 else None),
        num_nodes=num_nodes, device=device, real_graphs=all_A,
        real_conditions=C_all, real_rewards=real_rewards,
        per_cond=args.gtd_mlp_pool_per_cond,
    )
    print(f"[distill] pool size = {pool['adj'].shape[0]} graphs.")

    tokenizer = None
    use_codes = args.gtd_mlp_distill_codes == 'on'
    if use_codes:
        tokenizer = train_tokenizer(
            adj=pool['adj'], node_features=node_features, cond=pool['cond'],
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            condition_dim=args.gtd_cond_dim, num_codes=args.gtd_mlp_tokenizer_k,
            code_dim=args.vq_code_dim, epochs=max(1, args.vq_epochs // 2), device=device,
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
        epochs=args.gtd_mlp_epochs, lambda_soft=lambda_soft,
        lambda_hard=args.gtd_mlp_lambda_hard,
        lambda_code=(args.gtd_mlp_lambda_code if use_codes else 0.0),
        device=device, node_features=node_features,
    )
    torch.save(student.state_dict(), args.gtd_mlp_proxy_path)
    print(f"--- Saved distilled MLP proxy to {args.gtd_mlp_proxy_path} ---")
    return student


def build_proxy(args, num_nodes, device):
    """Load the selected reward proxy: the GNN teacher or the distilled MLP student."""
    if args.gtd_proxy == 'mlp':
        proxy = MLPProxyRewardModel(
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            num_reward_components=2, num_codes=args.gtd_mlp_tokenizer_k,
            hidden_dim=args.gtd_mlp_hidden,
        )
        proxy.load_state_dict(torch.load(args.gtd_mlp_proxy_path))
        print(f"--- Loaded distilled MLP proxy from {args.gtd_mlp_proxy_path} ---")
    else:
        proxy = ProxyRewardModel(
            task_cond_input_dim=args.gtd_task_cond_input_dim,
            node_feature_dim=args.gtd_node_feat_dim, condition_dim=args.gtd_cond_dim,
            gnn_hidden_dim=args.gnn_hidden_dim, gnn_layers=args.gnn_layers,
            mlp_hidden_dim=args.mlp_hidden_dim, num_reward_components=2,
        )
        proxy.load_state_dict(torch.load(args.gtd_proxy_model_path))
    proxy.to(device).eval()
    proxy.reward_component_names = ['utility', 'cost']
    return proxy


def load_gtd_dataset(path):
    """Return (hq lists, all-rows lists incl. utility/cost) from a GTD dataset jsonl."""
    hq_A, hq_X, hq_C = [], [], []
    all_A, all_X, all_C, all_u, all_c = [], [], [], [], []
    with open(path) as f:
        for line in f:
            it = json.loads(line)
            all_A.append(it['graph']); all_X.append(it['node_features']); all_C.append(it['condition'])
            all_u.append(it['performance']['utility']); all_c.append(it['performance']['cost'])
            if it['performance']['utility'] > 0.5:
                hq_A.append(it['graph']); hq_X.append(it['node_features']); hq_C.append(it['condition'])
    return (hq_A, hq_X, hq_C), (all_A, all_X, all_C, all_u, all_c)


def train_vqvae_generator(args, device, hq, allrows):
    """Train VQ-VAE + code predictor on a loaded GTD dataset and save both."""
    hq_A, hq_X, hq_C = hq
    all_A, all_X, all_C, all_u, all_c = allrows
    if not hq_A:  # fall back to all rows if nothing passed the HQ filter
        hq_A, hq_X, hq_C = all_A, all_X, all_C
    num_nodes = len(hq_A[0])

    A_hq = torch.tensor(hq_A, dtype=torch.float)
    offdiag = ~torch.eye(num_nodes, dtype=torch.bool)
    ones = A_hq[:, offdiag].sum().item()
    zeros = A_hq[:, offdiag].numel() - ones
    pos_weight = zeros / max(ones, 1.0)

    fw = VQTGFramework(
        num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
        node_feature_dim=args.gtd_node_feat_dim, condition_dim=args.gtd_cond_dim,
        code_dim=args.vq_code_dim, num_codes=args.vq_codebook_size,
        vq_hidden_dim=args.vq_hidden_dim, pos_weight=pos_weight,
        top_m=args.vq_topm, device=device,
    )
    dl = DataLoader(TensorDataset(A_hq, torch.tensor(hq_X, dtype=torch.float),
                                  torch.tensor(hq_C, dtype=torch.float)), batch_size=16, shuffle=True)
    print("\n--- Training VQ-VAE Topology Generator ---")
    fw.train_vqvae(dl, epochs=args.vq_epochs, learning_rate=3e-4)
    torch.save(fw.vqvae.state_dict(), args.vq_model_path)

    A_all = torch.tensor(all_A, dtype=torch.float); X_all = torch.tensor(all_X, dtype=torch.float)
    C_all = torch.tensor(all_C, dtype=torch.float)
    # Same MACP reward the rerank uses, on the same (optionally normalized) cost.
    # This is one of the three places the composite reward enters the pipeline
    # (proxy labels, rerank, and these code-predictor soft targets): the soft
    # targets weight codes by exp(gamma * R), so a stale cost definition here would
    # keep biasing the generator's conditional prior even after the proxy is fixed.
    all_c_n = normalize_costs(args, all_C, all_c)
    w_u = getattr(args, 'macp_util_weight', 1.0)
    w_c = getattr(args, 'macp_cost_weight', -0.1)
    rewards = w_u * torch.tensor(all_u, dtype=torch.float) \
        + w_c * torch.tensor(all_c_n, dtype=torch.float)
    codes = fw.assign_code_labels(A_all, X_all, C_all)
    print(f"Assigned codes; active = {sorted(set(codes.tolist()))}")
    print("--- Training Conditional Code Predictor ---")
    fw.train_code_predictor(C_all, codes, rewards, epochs=args.vq_epochs,
                            gamma=args.vq_gamma, use_soft_targets=True)
    torch.save(fw.code_predictor.state_dict(), args.vq_predictor_path)
    print(f"--- Saved VQ-VAE to {args.vq_model_path} and predictor to {args.vq_predictor_path} ---")


def build_generator(args, num_nodes, proxy_model, macp_weights, device):
    """Construct + load the selected generator (diffusion or vqvae)."""
    if args.gtd_generator == 'vqvae':
        fw = VQTGFramework(
            num_nodes=num_nodes, task_cond_input_dim=args.gtd_task_cond_input_dim,
            node_feature_dim=args.gtd_node_feat_dim, condition_dim=args.gtd_cond_dim,
            code_dim=args.vq_code_dim, num_codes=args.vq_codebook_size,
            vq_hidden_dim=args.vq_hidden_dim, proxy_reward_model=proxy_model,
            macp_weights=macp_weights, top_m=args.vq_topm,
            rerank_mode=getattr(args, 'vq_rerank', 'proxy'),
            samples_per_code=getattr(args, 'vq_samples', 1), device=device,
        )
        fw.vqvae.load_state_dict(torch.load(args.vq_model_path))
        fw.code_predictor.load_state_dict(torch.load(args.vq_predictor_path))
        fw.vqvae.to(device).eval(); fw.code_predictor.to(device).eval()
        return fw
    fw = GTDFramework(
        task_cond_input_dim=args.gtd_task_cond_input_dim, node_feature_dim=args.gtd_node_feat_dim,
        condition_dim=args.gtd_cond_dim, time_embed_dim=args.time_embed_dim,
        gt_num_layers=args.gt_num_layers, gt_num_heads=args.gt_num_heads,
        diffusion_num_timesteps=args.gtd_diffusion_steps,
        proxy_reward_model=proxy_model, macp_weights=macp_weights,
        num_candidates_per_step=args.gtd_candidates, device=device,
    )
    fw.diffusion_model.load_state_dict(torch.load(args.gtd_diffusion_model_path))
    fw.diffusion_model.to(device).eval()
    return fw
