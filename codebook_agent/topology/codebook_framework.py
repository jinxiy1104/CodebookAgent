import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torch_geometric.data import Data, Batch
from torch_geometric.utils import dense_to_sparse

from .vqvae_model import TopologyVQVAE
from .code_predictor import CodePredictor, build_soft_targets, soft_cross_entropy
from .proxy_reward_model import ProxyRewardModel


class VQTGFramework:
    """
    Vector-Quantized Topology Generator framework. Drop-in replacement for the
    diffusion-based GTDFramework: same public surface for training and for
    `generate_graphs`, but the 50-step guided reverse process is replaced by
    Code-Predictor -> Top-M decode -> single batched proxy rerank.

    Components:
      - TopologyVQVAE: encoder + EMA codebook + directed decoder.
      - CodePredictor: p(k | C), the conditional prior that removes the need for
        a target topology at inference time.
      - ProxyRewardModel: unchanged; used only for post-hoc reranking of the M
        decoded candidates (no per-step guidance).
    """

    def __init__(self,
                 num_nodes: int,
                 task_cond_input_dim: int,
                 node_feature_dim: int,
                 condition_dim: int,
                 code_dim: int,
                 num_codes: int = 16,
                 vq_hidden_dim: int = 128,
                 commitment_cost: float = 0.25,
                 decay: float = 0.99,
                 dead_code_threshold: int = 50,
                 pos_weight: float = 1.0,
                 use_encoder_condition: bool = False,
                 use_decoder_condition: bool = False,
                 predictor_hidden_dim: int = 256,
                 # Reranking
                 proxy_reward_model: ProxyRewardModel = None,
                 macp_weights: dict = None,
                 top_m: int = 5,
                 samples_per_code: int = 1,
                 rerank_mode: str = 'proxy',
                 device='cpu'):
        self.device = device
        self.num_nodes = num_nodes
        self.node_feature_dim = node_feature_dim
        self.top_m = top_m
        self.samples_per_code = samples_per_code
        self.macp_weights = macp_weights
        # Guidance-ablation switch: 'proxy' scores candidates with the reward
        # proxy (normal operation); 'random' picks a uniform-random candidate
        # (isolates the value of the proxy's ranking from the candidate set);
        # 'none' returns the Top-1 code's decode (generator prior only).
        assert rerank_mode in ('proxy', 'random', 'none')
        self.rerank_mode = rerank_mode

        self.vqvae = TopologyVQVAE(
            num_nodes=num_nodes, node_feature_dim=node_feature_dim, condition_dim=condition_dim,
            code_dim=code_dim, task_cond_input_dim=task_cond_input_dim,
            num_codes=num_codes, hidden_dim=vq_hidden_dim,
            commitment_cost=commitment_cost, decay=decay,
            dead_code_threshold=dead_code_threshold, pos_weight=pos_weight,
            use_encoder_condition=use_encoder_condition,
            use_decoder_condition=use_decoder_condition, device=device,
        ).to(device)

        self.code_predictor = CodePredictor(
            task_cond_input_dim=task_cond_input_dim, num_codes=num_codes,
            hidden_dim=predictor_hidden_dim,
        ).to(device)

        self.proxy_reward_model = proxy_reward_model
        if proxy_reward_model is not None:
            self.proxy_reward_model = proxy_reward_model.to(device)
            self.proxy_reward_model.eval()

    # ------------------------------------------------------------------ training
    def train_vqvae(self, dataloader: DataLoader, epochs: int, learning_rate: float = 3e-4,
                    log_every: int = 20):
        """Train the VQ-VAE. dataloader yields (adj_matrix, node_features, task_condition)."""
        optimizer = optim.Adam(self.vqvae.parameters(), lr=learning_rate)
        self.vqvae.train()
        for epoch in range(epochs):
            tot = rec = com = 0.0
            for adj, nf, cond in dataloader:
                adj, nf, cond = adj.to(self.device), nf.to(self.device), cond.to(self.device)
                optimizer.zero_grad()
                out = self.vqvae(adj, nf, cond)
                out["loss"].backward()
                optimizer.step()
                tot += out["loss"].item(); rec += out["recon_loss"].item(); com += out["commit_loss"].item()
            if (epoch + 1) % log_every == 0 or epoch == 0:
                print(f"[VQ-VAE] epoch {epoch+1}/{epochs} loss={tot/len(dataloader):.4f} "
                      f"recon={rec/len(dataloader):.4f} commit={com/len(dataloader):.4f}")
        self.vqvae.eval()
        print("VQ-VAE training finished.")

    @torch.no_grad()
    def assign_code_labels(self, adj, node_features, task_condition):
        """Assign a codebook index to every training graph (for predictor targets)."""
        self.vqvae.eval()
        return self.vqvae.assign_codes(
            adj.to(self.device), node_features.to(self.device), task_condition.to(self.device)
        ).cpu()

    def train_code_predictor(self, conditions, code_indices, rewards, epochs: int,
                             learning_rate: float = 1e-3, gamma: float = 2.0,
                             use_soft_targets: bool = True, batch_size: int = 32,
                             log_every: int = 20):
        """
        Train p(k | C). With soft targets, rows sharing a task condition are pooled
        into a reward-weighted distribution over codes; otherwise plain CE on the
        per-row code label is used.
        """
        optimizer = optim.Adam(self.code_predictor.parameters(), lr=learning_rate)
        self.code_predictor.train()

        if use_soft_targets:
            uniq_cond, soft = build_soft_targets(
                conditions, code_indices, rewards, self.code_predictor.num_codes, gamma=gamma
            )
            uniq_cond, soft = uniq_cond.to(self.device), soft.to(self.device)
            ds = TensorDataset(uniq_cond, soft)
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
            for epoch in range(epochs):
                tot = 0.0
                for c, y in dl:
                    optimizer.zero_grad()
                    loss = soft_cross_entropy(self.code_predictor(c), y)
                    loss.backward(); optimizer.step(); tot += loss.item()
                if (epoch + 1) % log_every == 0 or epoch == 0:
                    print(f"[Predictor] epoch {epoch+1}/{epochs} soft-CE={tot/len(dl):.4f}")
        else:
            ds = TensorDataset(conditions.to(self.device), code_indices.to(self.device))
            dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
            ce = torch.nn.CrossEntropyLoss()
            for epoch in range(epochs):
                tot = 0.0
                for c, k in dl:
                    optimizer.zero_grad()
                    loss = ce(self.code_predictor(c), k)
                    loss.backward(); optimizer.step(); tot += loss.item()
                if (epoch + 1) % log_every == 0 or epoch == 0:
                    print(f"[Predictor] epoch {epoch+1}/{epochs} CE={tot/len(dl):.4f}")
        self.code_predictor.eval()
        print("Code predictor training finished.")

    # ----------------------------------------------------------------- inference
    def _composite_reward(self, predicted_rewards):
        """Weighted sum of proxy reward components using macp_weights."""
        names = getattr(self.proxy_reward_model, "reward_component_names", None)
        if names is not None:
            weights = [self.macp_weights[n] for n in names]
        else:
            weights = list(self.macp_weights.values())
        w = torch.tensor(weights, device=self.device, dtype=torch.float32).unsqueeze(0)
        return torch.sum(predicted_rewards * w, dim=1)

    @torch.no_grad()
    def generate_graphs(self, num_graphs: int, num_nodes: int,
                        node_features: torch.Tensor, task_condition: torch.Tensor,
                        use_guidance: bool = True):
        """
        Generate one topology per condition. Matches GTDFramework.generate_graphs'
        signature and returns (num_graphs, N, N) binary adjacency matrices.

        Pipeline per graph: predict Top-M codes -> decode each (optionally
        Bernoulli-sampling `samples_per_code` times) -> dedupe candidates ->
        rerank with the proxy (single batched forward) -> pick the best.

        If use_guidance is False or no proxy is set, returns the decode of the
        Top-1 predicted code (predictor-only, no rerank).
        """
        self.vqvae.eval(); self.code_predictor.eval()
        node_features = node_features.to(self.device)
        task_condition = task_condition.to(self.device)

        topm = self.code_predictor.predict_topm(task_condition, self.top_m)  # (num_graphs, M)
        results = torch.zeros(num_graphs, num_nodes, num_nodes, device=self.device)

        rerank = (use_guidance and self.rerank_mode != 'none'
                  and self.proxy_reward_model is not None and self.macp_weights is not None)

        for i in range(num_graphs):
            nf_i = node_features[i:i + 1]           # (1, N, F)
            cond_i = task_condition[i:i + 1]        # (1, cond_in)

            # Build the candidate set from the Top-M codes.
            candidates = {}
            for code_idx in topm[i].tolist():
                idx_tensor = torch.tensor([code_idx], device=self.device)
                n_draws = self.samples_per_code if self.samples_per_code > 1 else 1
                for s in range(n_draws):
                    sample = self.samples_per_code > 1
                    _, binary = self.vqvae.decode_codes(idx_tensor, nf_i, cond_i, sample=sample)
                    key = tuple(binary.int().flatten().tolist())
                    candidates[key] = binary.squeeze(0)

            cand_list = list(candidates.values())  # each (N, N)

            if not rerank or len(cand_list) == 1:
                results[i] = cand_list[0]
                continue

            if self.rerank_mode == 'random':
                results[i] = cand_list[int(torch.randint(len(cand_list), (1,)).item())]
                continue

            # Fast path: a distilled MLP proxy scores dense adjacency directly, so we
            # skip PyG Data/Batch construction entirely for the rerank.
            if hasattr(self.proxy_reward_model, "forward_dense"):
                cand_stack = torch.stack(cand_list, dim=0)             # (num_cand, N, N)
                cond_rep = cond_i.expand(cand_stack.shape[0], -1)      # (num_cand, cond)
                preds = self.proxy_reward_model.forward_dense(cand_stack, cond_rep)
                scores = self._composite_reward(preds)
                results[i] = cand_list[int(torch.argmax(scores).item())]
                continue

            # Single batched proxy evaluation over the deduped candidates (GNN proxy).
            data_list = []
            for adj in cand_list:
                edge_index, _ = dense_to_sparse(adj)
                data_list.append(Data(
                    x=nf_i.squeeze(0).clone(),
                    edge_index=edge_index,
                    condition=cond_i.clone(),
                ))
            batch = Batch.from_data_list(data_list).to(self.device)
            preds = self.proxy_reward_model(batch)                 # (num_cand, comps)
            scores = self._composite_reward(preds)                 # (num_cand,)
            results[i] = cand_list[int(torch.argmax(scores).item())]

        return results
