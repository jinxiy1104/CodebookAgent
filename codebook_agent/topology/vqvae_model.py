import torch
import torch.nn as nn
import torch.nn.functional as F


def offdiag_index(num_nodes, device=None):
    """Boolean (N, N) mask selecting off-diagonal (non-self-loop) entries."""
    return ~torch.eye(num_nodes, dtype=torch.bool, device=device)


class TopologyEncoder(nn.Module):
    """
    Encodes a directed adjacency matrix into a latent vector z_e.

    The whole off-diagonal edge set is fed to an MLP (not just used as an
    attention mask): with tiny graphs and identical agent node-features, the
    adjacency itself is the only informative signal, so it must enter the
    encoder directly for the code to carry topology information. The task
    condition can optionally be concatenated but is off by default because the
    topology, not the task text, is what we want the code to represent.
    """

    def __init__(self,
                 num_nodes: int,
                 condition_dim: int,
                 code_dim: int,
                 task_cond_input_dim: int,
                 hidden_dim: int = 128,
                 use_condition: bool = False,
                 dropout_rate: float = 0.1):
        super(TopologyEncoder, self).__init__()
        self.num_nodes = num_nodes
        self.use_condition = use_condition
        self.edge_dim = num_nodes * (num_nodes - 1)
        self.register_buffer("offdiag", offdiag_index(num_nodes), persistent=False)

        in_dim = self.edge_dim
        if use_condition:
            self.task_cond_projection = nn.Linear(task_cond_input_dim, condition_dim)
            in_dim += condition_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, code_dim),
        )

    def forward(self, node_features, adj_matrix, task_condition):
        batch_size = adj_matrix.shape[0]
        edges = adj_matrix[:, self.offdiag].view(batch_size, self.edge_dim)
        if self.use_condition:
            cond = self.task_cond_projection(task_condition)
            edges = torch.cat([edges, cond], dim=1)
        return self.net(edges)


class VectorQuantizerEMA(nn.Module):
    """
    Vector quantizer with EMA codebook updates (van den Oord et al., 2017 /
    VQ-VAE-2) and dead-code restarts. On small datasets EMA + restarts are much
    more stable than a learned codebook-loss term and combat codebook collapse.
    """

    def __init__(self,
                 num_codes: int,
                 code_dim: int,
                 commitment_cost: float = 0.25,
                 decay: float = 0.99,
                 eps: float = 1e-5,
                 dead_code_threshold: int = 50):
        super(VectorQuantizerEMA, self).__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.commitment_cost = commitment_cost
        self.decay = decay
        self.eps = eps
        self.dead_code_threshold = dead_code_threshold

        embed = torch.randn(num_codes, code_dim)
        self.register_buffer("embedding", embed)
        self.register_buffer("cluster_size", torch.zeros(num_codes))
        self.register_buffer("embed_avg", embed.clone())
        # Batches since each code was last used (for dead-code restart).
        self.register_buffer("idle_steps", torch.zeros(num_codes))

    def _distances(self, z_e):
        # ||z - e||^2 = ||z||^2 - 2 z.e + ||e||^2
        return (
            z_e.pow(2).sum(dim=1, keepdim=True)
            - 2 * z_e @ self.embedding.t()
            + self.embedding.pow(2).sum(dim=1)
        )

    def forward(self, z_e):
        """
        Args:
            z_e (torch.Tensor): (batch_size, code_dim) encoder outputs.
        Returns:
            z_q (torch.Tensor): (batch_size, code_dim) quantized, straight-through.
            indices (torch.Tensor): (batch_size,) selected code indices.
            commit_loss (torch.Tensor): scalar commitment loss.
        """
        distances = self._distances(z_e)
        indices = torch.argmin(distances, dim=1)  # (batch_size,)
        encodings = F.one_hot(indices, self.num_codes).type_as(z_e)  # (B, K)
        z_q = self.embedding[indices]  # (batch_size, code_dim)

        if self.training:
            self._ema_update(z_e, encodings)

        commit_loss = self.commitment_cost * F.mse_loss(z_q.detach(), z_e)

        # Straight-through estimator: gradients flow to the encoder unchanged.
        z_q = z_e + (z_q - z_e).detach()
        return z_q, indices, commit_loss

    @torch.no_grad()
    def _ema_update(self, z_e, encodings):
        code_usage = encodings.sum(dim=0)  # (K,)
        self.cluster_size.mul_(self.decay).add_(code_usage, alpha=1 - self.decay)

        embed_sum = encodings.t() @ z_e  # (K, code_dim)
        self.embed_avg.mul_(self.decay).add_(embed_sum, alpha=1 - self.decay)

        n = self.cluster_size.sum()
        cluster_size = (self.cluster_size + self.eps) / (n + self.num_codes * self.eps) * n
        self.embedding.copy_(self.embed_avg / cluster_size.unsqueeze(1))

        # Track idle codes and restart any that have been unused too long by
        # snapping them onto a randomly chosen encoder output from this batch.
        used = code_usage > 0
        self.idle_steps[used] = 0
        self.idle_steps[~used] += 1
        dead = self.idle_steps >= self.dead_code_threshold
        if dead.any() and z_e.shape[0] > 0:
            num_dead = int(dead.sum().item())
            rand_idx = torch.randint(0, z_e.shape[0], (num_dead,), device=z_e.device)
            restart = z_e[rand_idx]
            self.embedding[dead] = restart
            self.embed_avg[dead] = restart
            self.cluster_size[dead] = 1.0
            self.idle_steps[dead] = 0

    @torch.no_grad()
    def soft_assign(self, z_e, tau=1.0):
        """
        Soft code assignment q(k|z_e) = softmax(-||z_e - e_k||^2 / tau), used as the
        VQGraph structure-token target when distilling the proxy into an MLP.
        """
        return F.softmax(-self._distances(z_e) / tau, dim=1)

    @torch.no_grad()
    def perplexity(self, z_e):
        """Codebook perplexity over a batch: exp(H) of the code-usage histogram."""
        distances = self._distances(z_e)
        indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(indices, self.num_codes).type_as(z_e)
        avg_probs = encodings.mean(dim=0)
        return torch.exp(-torch.sum(avg_probs * torch.log(avg_probs + 1e-10)))


class TopologyDecoder(nn.Module):
    """
    Decodes a quantized topology code (+ optional task condition) into edge
    logits for every ordered pair of agents. Directed: predicts all N*(N-1)
    off-diagonal entries independently and never symmetrizes. Node identity is
    resolved implicitly by the per-position output head, so identical agent
    node-features are not a problem.
    """

    def __init__(self,
                 num_nodes: int,
                 condition_dim: int,
                 code_dim: int,
                 task_cond_input_dim: int,
                 hidden_dim: int = 128,
                 use_condition: bool = False,
                 dropout_rate: float = 0.1):
        super(TopologyDecoder, self).__init__()
        self.num_nodes = num_nodes
        self.use_condition = use_condition
        self.edge_dim = num_nodes * (num_nodes - 1)
        self.register_buffer("offdiag", offdiag_index(num_nodes), persistent=False)

        in_dim = code_dim
        if use_condition:
            self.task_cond_projection = nn.Linear(task_cond_input_dim, condition_dim)
            in_dim += condition_dim

        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self.edge_dim),
        )

    def forward(self, code, node_features, task_condition, return_logits=False):
        """
        Returns edge probabilities (or logits) (batch_size, num_nodes, num_nodes)
        with the diagonal forced to 0 (no self-loops in the output topology).
        """
        batch_size = code.shape[0]
        h = code
        if self.use_condition:
            cond = self.task_cond_projection(task_condition)
            h = torch.cat([h, cond], dim=1)
        edge_logits = self.net(h)  # (batch, edge_dim)

        logits = torch.full((batch_size, self.num_nodes, self.num_nodes), -1e9, device=code.device)
        mask = self.offdiag.unsqueeze(0).expand(batch_size, -1, -1)
        logits = logits.masked_scatter(mask, edge_logits.reshape(-1))

        if return_logits:
            return logits
        return torch.sigmoid(logits)


class TopologyVQVAE(nn.Module):
    """
    Task-conditioned VQ-VAE topology generator. Ties the encoder, EMA vector
    quantizer, and directed decoder together. Its forward computes the training
    loss (weighted BCE reconstruction + commitment); the codebook is updated via
    EMA inside the quantizer, so there is no separate codebook-loss term.
    """

    def __init__(self,
                 num_nodes: int,
                 node_feature_dim: int,
                 condition_dim: int,
                 code_dim: int,
                 task_cond_input_dim: int,
                 num_codes: int = 16,
                 hidden_dim: int = 128,
                 commitment_cost: float = 0.25,
                 decay: float = 0.99,
                 dead_code_threshold: int = 50,
                 pos_weight: float = 1.0,
                 use_encoder_condition: bool = False,
                 use_decoder_condition: bool = False,
                 device: str = 'cpu'):
        super(TopologyVQVAE, self).__init__()
        self.device = device
        self.num_nodes = num_nodes
        self.node_feature_dim = node_feature_dim
        self.num_codes = num_codes
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.register_buffer("offdiag", offdiag_index(num_nodes), persistent=False)

        self.encoder = TopologyEncoder(
            num_nodes=num_nodes, condition_dim=condition_dim, code_dim=code_dim,
            task_cond_input_dim=task_cond_input_dim, hidden_dim=hidden_dim,
            use_condition=use_encoder_condition,
        )
        self.quantizer = VectorQuantizerEMA(
            num_codes=num_codes, code_dim=code_dim,
            commitment_cost=commitment_cost, decay=decay,
            dead_code_threshold=dead_code_threshold,
        )
        self.decoder = TopologyDecoder(
            num_nodes=num_nodes, condition_dim=condition_dim, code_dim=code_dim,
            task_cond_input_dim=task_cond_input_dim, hidden_dim=hidden_dim,
            use_condition=use_decoder_condition,
        )

    def _offdiag_bce(self, logits, target):
        """Weighted BCE-with-logits over off-diagonal (non-self-loop) entries only."""
        batch_size = target.shape[0]
        mask = self.offdiag.unsqueeze(0).expand(batch_size, -1, -1)
        pos_weight = self.pos_weight.to(logits.device)
        return F.binary_cross_entropy_with_logits(
            logits[mask], target[mask], pos_weight=pos_weight
        )

    def forward(self, adj_matrix, node_features, task_condition):
        """
        Args:
            adj_matrix (torch.Tensor): (batch_size, num_nodes, num_nodes) in {0,1}.
            node_features (torch.Tensor): (batch_size, num_nodes, node_feature_dim).
            task_condition (torch.Tensor): (batch_size, task_cond_input_dim).
        Returns:
            dict with keys: loss, recon_loss, commit_loss, indices.
        """
        adj_matrix = adj_matrix.float()
        z_e = self.encoder(node_features, adj_matrix, task_condition)
        z_q, indices, commit_loss = self.quantizer(z_e)
        logits = self.decoder(z_q, node_features, task_condition, return_logits=True)

        recon_loss = self._offdiag_bce(logits, adj_matrix)
        loss = recon_loss + commit_loss
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "commit_loss": commit_loss,
            "indices": indices,
        }

    @torch.no_grad()
    def assign_codes(self, adj_matrix, node_features, task_condition):
        """Return the code index the encoder assigns to each graph (for labeling)."""
        adj_matrix = adj_matrix.float()
        z_e = self.encoder(node_features, adj_matrix, task_condition)
        _, indices, _ = self.quantizer(z_e)
        return indices

    @torch.no_grad()
    def decode_codes(self, indices, node_features, task_condition, sample=False, threshold=0.5):
        """
        Decode explicit code indices into binary adjacency matrices.
        Args:
            indices (torch.Tensor): (batch_size,) code indices.
            sample (bool): if True, Bernoulli-sample edges instead of thresholding
                           (widens the candidate pool for downstream reranking).
        Returns:
            (probs, binary_adj) each (batch_size, num_nodes, num_nodes).
        """
        code = self.quantizer.embedding[indices]
        probs = self.decoder(code, node_features, task_condition, return_logits=False)
        if sample:
            binary = torch.bernoulli(probs)
        else:
            binary = (probs > threshold).float()
        num_nodes = binary.shape[-1]
        diag = torch.eye(num_nodes, device=binary.device).bool().unsqueeze(0)
        binary = binary.masked_fill(diag, 0.0)
        return probs, binary
