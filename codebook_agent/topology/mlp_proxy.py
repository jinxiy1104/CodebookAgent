"""
VQGraph-style distillation of the GNN reward proxy into a structure-blind MLP
student.

Background (arXiv:2308.02117, VQGraph): distill a GNN teacher into an MLP student
via (a) soft-label distillation and (b) alignment on discrete structure tokens from
a graph VQ-VAE codebook, so a student that cannot do message passing still inherits
structural knowledge.

Our setting differs in one important way, and the code below is written to make that
difference testable rather than assumed:

  * The teacher `ProxyRewardModel` scores a *whole* directed topology `(A, X, C)`.
    Node features `X` are constant across samples (fixed agent-profile embeddings),
    so the GNN's only varying inputs are the adjacency `A` and the task condition
    `C` -- exactly what the MLP student is given (flattened off-diagonal `A`, plus
    `C`). Unlike VQGraph's node-classification student, ours is NOT structure-blind:
    it already sees the full adjacency. The codebook-token alignment term is
    therefore a *regularizer* here, not a lifeline, and is gated behind
    `use_code_distill` so its contribution can be measured (ablation D1).

The student consumes dense adjacency directly, so proxy evaluation at inference
becomes a single dense tensor op with no PyG `Data`/`Batch` construction, no
`edge_index` conversion, and no message passing -- which is where most of the
per-candidate latency in the diffusion guidance loop actually goes.
"""

import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torch_geometric.utils import dense_to_sparse

from .vqvae_model import TopologyVQVAE, offdiag_index


class MLPProxyRewardModel(nn.Module):
    """
    Structure-blind MLP student for the reward proxy.

    Input:  [ flatten(off-diagonal A) in {0,1}^{N*(N-1)} ; C in R^task_cond_input_dim ]
    Output: reward head -> num_reward_components (utility, cost), matching the
            teacher's output contract and `reward_component_names` so it is a literal
            drop-in for `ProxyRewardModel` anywhere a proxy is used.

    An auxiliary code head (training-only) predicts logits over the structure
    tokenizer's codebook for the VQGraph alignment term.
    """

    def __init__(self,
                 num_nodes: int,
                 task_cond_input_dim: int,
                 num_reward_components: int,
                 num_codes: int = 32,
                 hidden_dim: int = 256,
                 dropout_rate: float = 0.1):
        super(MLPProxyRewardModel, self).__init__()
        self.num_nodes = num_nodes
        self.task_cond_input_dim = task_cond_input_dim
        self.num_reward_components = num_reward_components
        self.num_codes = num_codes
        self.edge_dim = num_nodes * (num_nodes - 1)
        # Set by the experiment driver so composite-reward weighting can order the
        # output columns the same way the teacher's does.
        self.reward_component_names = None

        self.register_buffer("offdiag", offdiag_index(num_nodes), persistent=False)

        self.trunk = nn.Sequential(
            nn.Linear(self.edge_dim + task_cond_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        )
        self.reward_head = nn.Linear(hidden_dim, num_reward_components)
        self.code_head = nn.Linear(hidden_dim, num_codes)

    def _edges(self, adj_matrix):
        """Flatten the off-diagonal entries of (B, N, N) -> (B, N*(N-1))."""
        batch_size = adj_matrix.shape[0]
        return adj_matrix[:, self.offdiag].view(batch_size, self.edge_dim)

    def forward_dense(self, adj_matrix, task_condition, return_code_logits=False):
        """
        Fast path: score a batch of dense adjacency matrices directly.

        Args:
            adj_matrix (torch.Tensor): (B, N, N) in {0,1}.
            task_condition (torch.Tensor): (B, task_cond_input_dim).
        Returns:
            reward (B, num_reward_components), and code logits (B, num_codes) if
            return_code_logits.
        """
        edges = self._edges(adj_matrix.float())
        h = self.trunk(torch.cat([edges, task_condition], dim=1))
        reward = self.reward_head(h)
        if return_code_logits:
            return reward, self.code_head(h)
        return reward

    def forward(self, pyg_batch: Batch) -> torch.Tensor:
        """
        PyG-compatible shim so the student is a literal drop-in for the GNN teacher.
        Densifies `edge_index` back to an adjacency matrix and calls `forward_dense`.
        Prefer `forward_dense` on the hot path -- this exists only for call sites
        that still hand the proxy a PyG Batch.
        """
        from torch_geometric.utils import to_dense_adj

        device = pyg_batch.x.device
        batch_vector = getattr(pyg_batch, "batch", None)
        if batch_vector is None:
            batch_vector = torch.zeros(pyg_batch.x.shape[0], dtype=torch.long, device=device)
        adj = to_dense_adj(
            pyg_batch.edge_index, batch=batch_vector, max_num_nodes=self.num_nodes
        )  # (B, N, N)
        cond = pyg_batch.condition
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        return self.forward_dense(adj, cond)


# --------------------------------------------------------------------------- data

def _static_families(n):
    """The directed families used in Phase-1 data generation, as {0,1} matrices."""
    def zd(m):
        for i in range(n):
            m[i][i] = 0
        return m
    fams = {
        'fully_connected': [[1 if i != j else 0 for j in range(n)] for i in range(n)],
        'chain': [[1 if j == i + 1 else 0 for j in range(n)] for i in range(n)],
        'star': [[1 if i == 0 and j > 0 else 0 for j in range(n)] for i in range(n)],
        'reverse_chain': [[1 if i == j + 1 else 0 for j in range(n)] for i in range(n)],
        'reverse_star': [[1 if j == 0 and i > 0 else 0 for j in range(n)] for i in range(n)],
        'ring': [[1 if j == (i + 1) % n else 0 for j in range(n)] for i in range(n)],
        'empty': zd([[0] * n for _ in range(n)]),
    }
    return {k: zd(v) for k, v in fams.items()}


def _random_topologies(n, rng, num_er=8, num_perturb=6, num_diffusion_like=12):
    """
    A pool of synthetic directed topologies covering the space the two generators
    actually query the proxy over:

      * ER graphs at several densities (broad structural coverage);
      * +/-1-2 edge perturbations of the good families;
      * "diffusion-like" Bernoulli samples of *smoothed* edge-probability matrices
        (probs in [0.2, 0.8]) -- this mimics what the diffusion guider feeds the
        proxy mid-trajectory, which is off-distribution from the clean families and
        is exactly where the student most needs to rank like the teacher.
    """
    mats = []
    offpairs = [(i, j) for i in range(n) for j in range(n) if i != j]

    for _ in range(num_er):
        p = rng.choice([0.1, 0.25, 0.4, 0.6, 0.8])
        m = [[0] * n for _ in range(n)]
        for (i, j) in offpairs:
            if rng.random() < p:
                m[i][j] = 1
        mats.append(m)

    fams = list(_static_families(n).values())
    for _ in range(num_perturb):
        base = [row[:] for row in rng.choice(fams)]
        for _ in range(rng.randint(1, 2)):
            i, j = rng.choice(offpairs)
            base[i][j] = 1 - base[i][j]
        mats.append(base)

    for _ in range(num_diffusion_like):
        m = [[0] * n for _ in range(n)]
        for (i, j) in offpairs:
            prob = rng.uniform(0.2, 0.8)
            m[i][j] = 1 if rng.random() < prob else 0
        mats.append(m)

    return mats


@torch.no_grad()
def _teacher_label(teacher, adj, node_features, cond, device, batch_size=256):
    """
    Label a stack of dense adjacency matrices with the GNN teacher.

    Args:
        adj (torch.Tensor): (M, N, N) in {0,1}.
        node_features (torch.Tensor): (N, F) constant agent-profile features.
        cond (torch.Tensor): (M, cond_dim) per-graph task condition.
    Returns:
        (M, num_reward_components) teacher rewards.
    """
    teacher.eval()
    node_features = node_features.to(device)
    out = []
    for start in range(0, adj.shape[0], batch_size):
        chunk_adj = adj[start:start + batch_size]
        chunk_cond = cond[start:start + batch_size]
        data_list = []
        for a, c in zip(chunk_adj, chunk_cond):
            edge_index, _ = dense_to_sparse(a.to(device))
            data_list.append(Data(
                x=node_features.clone(),
                edge_index=edge_index,
                condition=c.unsqueeze(0).to(device),
            ))
        batch = Batch.from_data_list(data_list).to(device)
        out.append(teacher(batch).cpu())
    return torch.cat(out, dim=0)


def build_synthetic_pool(conditions, node_features, teacher, num_nodes, device,
                         real_graphs=None, real_conditions=None, real_rewards=None,
                         per_cond=100, seed=0, batch_size=256):
    """
    Build the distillation/training pool.

    For every distinct task condition, generate the static families plus a pool of
    synthetic topologies (ER / perturbed / diffusion-like) and, if a teacher is
    given, label all of them with it (zero LLM cost). Optionally fold in the real
    Phase-1 rows with their ground-truth rewards for the hard-label term.

    With `teacher=None` (v2 direct training: the topology-blind GNN teacher exits
    the training path entirely), `teacher_rewards` is all-NaN and the synthetic
    rows only serve the structure tokenizer / code-alignment term; the reward head
    then learns from the real rows alone.

    Args:
        conditions (torch.Tensor): (num_cond, cond_dim) distinct task conditions.
        node_features (torch.Tensor): (N, F) constant node features.
        teacher (ProxyRewardModel | None): trained GNN teacher, or None to skip
            teacher labeling (requires `real_rewards` to infer the component count).
        real_graphs / real_conditions / real_rewards: optional real Phase-1 rows;
            their `true_rewards` populate the hard-label target (NaN elsewhere).
    Returns:
        dict with tensors: adj (M,N,N), cond (M,cond_dim), teacher_rewards (M,comps)
        (all-NaN when teacher is None), true_rewards (M,comps) with NaN where absent.
    """
    rng = random.Random(seed)
    n = num_nodes
    static = list(_static_families(n).values())

    adj_rows, cond_rows, true_rows = [], [], []
    if teacher is not None:
        num_comps = teacher.num_reward_components
    else:
        assert real_rewards is not None, \
            "teacher=None requires real_rewards to infer num_reward_components"
        num_comps = real_rewards.shape[1]

    # Synthetic, teacher-labeled topologies per condition.
    for ci in range(conditions.shape[0]):
        c = conditions[ci]
        mats = [list(map(list, m)) for m in static]
        seen = {tuple(tuple(r) for r in m) for m in mats}
        # Refill with random pools until we hit the target (dedupe within a
        # condition). Cap the target at the number of DISTINCT directed graphs on
        # n nodes (2^(n(n-1))) — for small n (e.g. n=3 -> 64 graphs) per_cond=100
        # is unreachable and the dedupe loop would otherwise never terminate. A
        # stall counter guards the coupon-collector tail of random sampling.
        target = min(per_cond, 2 ** (n * (n - 1)))
        stalled = 0
        while len(mats) < target and stalled < 200:
            added = False
            for m in _random_topologies(n, rng):
                key = tuple(tuple(r) for r in m)
                if key in seen:
                    continue
                seen.add(key)
                mats.append(m)
                added = True
                if len(mats) >= target:
                    break
            stalled = 0 if added else stalled + 1
        for m in mats:
            adj_rows.append(torch.tensor(m, dtype=torch.float))
            cond_rows.append(c)
            true_rows.append(torch.full((num_comps,), float('nan')))

    # Real Phase-1 rows with ground-truth rewards for the hard term.
    if real_graphs is not None:
        for gi in range(len(real_graphs)):
            adj_rows.append(torch.tensor(real_graphs[gi], dtype=torch.float))
            cond_rows.append(real_conditions[gi])
            true_rows.append(real_rewards[gi])

    adj = torch.stack(adj_rows, dim=0)
    cond = torch.stack(cond_rows, dim=0)
    true_rewards = torch.stack(true_rows, dim=0)

    if teacher is not None:
        teacher_rewards = _teacher_label(teacher, adj, node_features, cond, device,
                                         batch_size=batch_size)
    else:
        teacher_rewards = torch.full((adj.shape[0], num_comps), float('nan'))

    return {
        "adj": adj,
        "cond": cond,
        "teacher_rewards": teacher_rewards,
        "true_rewards": true_rewards,
    }


# ----------------------------------------------------------------------- tokenizer

def train_tokenizer(adj, node_features, cond, num_nodes, task_cond_input_dim,
                    condition_dim, num_codes=32, code_dim=32, hidden_dim=128,
                    epochs=100, learning_rate=3e-4, batch_size=64, device='cpu',
                    log_every=25):
    """
    Train a structure tokenizer (reconstruction-only VQ-VAE) over the pool graphs.

    This is part of the *proxy distillation* recipe and is trained regardless of
    which topology generator is selected, so diffusion+MLP does not implicitly
    depend on the VQ-VAE generator being enabled. Larger codebook than the
    generator's (K_tok=32) since it must tokenize arbitrary graphs, not just the
    good families.
    """
    from torch.utils.data import DataLoader, TensorDataset

    n = num_nodes
    offdiag = ~torch.eye(n, dtype=torch.bool)
    ones = adj[:, offdiag].sum().item()
    zeros = adj[:, offdiag].numel() - ones
    pos_weight = zeros / max(ones, 1.0)

    tok = TopologyVQVAE(
        num_nodes=n, node_feature_dim=node_features.shape[-1],
        condition_dim=condition_dim, code_dim=code_dim,
        task_cond_input_dim=task_cond_input_dim, num_codes=num_codes,
        hidden_dim=hidden_dim, pos_weight=pos_weight, device=device,
    ).to(device)

    nf = node_features.unsqueeze(0).expand(adj.shape[0], -1, -1).contiguous()
    ds = TensorDataset(adj, nf, cond)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(tok.parameters(), lr=learning_rate)
    tok.train()
    for epoch in range(epochs):
        tot = 0.0
        for a, x, c in dl:
            a, x, c = a.to(device), x.to(device), c.to(device)
            opt.zero_grad()
            out = tok(a, x, c)
            out["loss"].backward()
            opt.step()
            tot += out["loss"].item()
        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(f"[Tokenizer] epoch {epoch+1}/{epochs} loss={tot/len(dl):.4f}")
    tok.eval()
    print("Structure tokenizer training finished.")
    return tok


@torch.no_grad()
def _soft_code_targets(tokenizer, adj, node_features, cond, tau, device,
                       batch_size=256):
    """q(k|A) = softmax(-||z_e(A) - e_k||^2 / tau) for each graph."""
    tokenizer.eval()
    nf = node_features.to(device)
    out = []
    for start in range(0, adj.shape[0], batch_size):
        a = adj[start:start + batch_size].to(device)
        c = cond[start:start + batch_size].to(device)
        x = nf.unsqueeze(0).expand(a.shape[0], -1, -1)
        z_e = tokenizer.encoder(x, a.float(), c)
        q = tokenizer.quantizer.soft_assign(z_e, tau)
        out.append(q.cpu())
    return torch.cat(out, dim=0)


# ---------------------------------------------------------------------- distillation

def distill_proxy(student, pool, tokenizer=None, epochs=200, learning_rate=1e-3,
                  batch_size=256, lambda_soft=1.0, lambda_hard=0.5, lambda_code=0.1,
                  tau=1.0, device='cpu', log_every=25, node_features=None):
    """
    Train the MLP student:

        L = lambda_soft * MSE(student_reward, teacher_reward)  # teacher-labeled rows
          + lambda_hard * MSE(student_reward, true_reward)     # real rows only
          + lambda_code * KL( q(k|A) || softmax(student_code_logits) )  # if tokenizer

    `lambda_soft=1.0, lambda_hard=0.5` reproduces the original v1 distillation.
    `lambda_soft=0` is the v2 direct-training recipe: the topology-blind teacher's
    labels are per-condition constants, so as the dominant loss term they pull every
    topology's prediction toward the condition mean and blunt the ranking signal the
    hard term is trying to teach -- with 0 the reward head learns from real
    execution outcomes only (pair with a pool built with teacher=None).

    Args:
        pool (dict): output of `build_synthetic_pool`.
        tokenizer (TopologyVQVAE | None): if given, adds the VQGraph code-alignment
            term; if None, plain soft-label + hard-label distillation (ablation D1
            "codes off").
    """
    from torch.utils.data import DataLoader, TensorDataset

    adj = pool["adj"]
    cond = pool["cond"]
    teacher_rewards = pool["teacher_rewards"]
    true_rewards = pool["true_rewards"]
    has_true = ~torch.isnan(true_rewards).any(dim=1)  # (M,)
    has_teacher = ~torch.isnan(teacher_rewards).any(dim=1)  # (M,)
    use_soft = lambda_soft > 0 and bool(has_teacher.any())

    use_codes = tokenizer is not None and lambda_code > 0
    if use_codes:
        assert node_features is not None, "node_features required for code targets"
        code_targets = _soft_code_targets(tokenizer, adj, node_features, cond, tau, device)
    else:
        code_targets = torch.zeros(adj.shape[0], student.num_codes)

    ds = TensorDataset(
        adj, cond, torch.nan_to_num(teacher_rewards, nan=0.0), has_teacher.float(),
        torch.nan_to_num(true_rewards, nan=0.0), has_true.float(), code_targets,
    )
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.Adam(student.parameters(), lr=learning_rate)
    student.to(device).train()

    for epoch in range(epochs):
        tot = soft = hard = code = 0.0
        for a, c, tr, trmask, truer, tmask, ctgt in dl:
            a, c, tr, trmask = a.to(device), c.to(device), tr.to(device), trmask.to(device)
            truer, tmask, ctgt = truer.to(device), tmask.to(device), ctgt.to(device)
            opt.zero_grad()

            if use_codes:
                pred, code_logits = student.forward_dense(a, c, return_code_logits=True)
            else:
                pred = student.forward_dense(a, c)

            loss = torch.tensor(0.0, device=device)

            soft_loss = torch.tensor(0.0, device=device)
            if use_soft and trmask.sum() > 0:
                per = ((pred - tr) ** 2).mean(dim=1)
                soft_loss = (per * trmask).sum() / trmask.sum()
                loss = loss + lambda_soft * soft_loss

            hard_loss = torch.tensor(0.0, device=device)
            if tmask.sum() > 0:
                per = ((pred - truer) ** 2).mean(dim=1)
                hard_loss = (per * tmask).sum() / tmask.sum()
                loss = loss + lambda_hard * hard_loss

            code_loss = torch.tensor(0.0, device=device)
            if use_codes:
                log_p = F.log_softmax(code_logits, dim=1)
                code_loss = F.kl_div(log_p, ctgt, reduction='batchmean')
                loss = loss + lambda_code * code_loss

            if not loss.requires_grad:
                # Batch contributed no active loss term (e.g. lambda_soft=0, codes
                # off, and the batch drew only synthetic rows). Nothing to learn.
                continue
            loss.backward()
            opt.step()
            tot += loss.item(); soft += soft_loss.item()
            hard += float(hard_loss.detach()); code += float(code_loss.detach())
        if (epoch + 1) % log_every == 0 or epoch == 0:
            print(f"[Distill] epoch {epoch+1}/{epochs} loss={tot/len(dl):.4f} "
                  f"soft={soft/len(dl):.4f} hard={hard/len(dl):.4f} code={code/len(dl):.4f}")
    student.eval()
    print("Proxy distillation finished.")
    return student
