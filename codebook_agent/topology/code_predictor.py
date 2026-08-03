import torch
import torch.nn as nn
import torch.nn.functional as F


class CodePredictor(nn.Module):
    """
    Conditional code predictor p_omega(k | C). This is the component that makes
    the VQ-VAE usable at inference time: at test time there is no target topology
    to feed the encoder, so we predict a distribution over codebook indices
    directly from the task condition C, then decode the Top-M codes.
    """

    def __init__(self,
                 task_cond_input_dim: int,
                 num_codes: int,
                 hidden_dim: int = 256,
                 dropout_rate: float = 0.1):
        super(CodePredictor, self).__init__()
        self.num_codes = num_codes
        self.net = nn.Sequential(
            nn.Linear(task_cond_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, num_codes),
        )

    def forward(self, task_condition):
        """Return code logits (batch_size, num_codes)."""
        return self.net(task_condition)

    @torch.no_grad()
    def predict_topm(self, task_condition, m):
        """Return the Top-M code indices (batch_size, m) for each condition."""
        logits = self.forward(task_condition)
        m = min(m, self.num_codes)
        return torch.topk(logits, m, dim=1).indices


def build_soft_targets(conditions, code_indices, rewards, num_codes, gamma=2.0, tol=1e-6):
    """
    Build reward-weighted soft targets y_k(C) over codes, grouping rows that share
    the same condition C. Keeps multiple valid topologies per task alive instead
    of collapsing to a single hard label.

        y_k(C) ∝ Σ_{j: C_j=C, k_j=k} exp(gamma * R_j)

    Args:
        conditions (torch.Tensor): (num_rows, cond_dim).
        code_indices (torch.Tensor): (num_rows,) code assigned to each row.
        rewards (torch.Tensor): (num_rows,) scalar reward R_j per row.
        num_codes (int): codebook size K.
        gamma (float): reward temperature.
    Returns:
        unique_conditions (torch.Tensor): (num_unique, cond_dim).
        soft_targets (torch.Tensor): (num_unique, num_codes), rows sum to 1.
    """
    num_rows = conditions.shape[0]
    weights = torch.exp(gamma * rewards)

    # Group rows by (approximately) identical condition vectors.
    unique_rows = []
    group_ids = torch.full((num_rows,), -1, dtype=torch.long)
    for i in range(num_rows):
        assigned = -1
        for gid, rep in enumerate(unique_rows):
            if torch.allclose(conditions[i], rep, atol=tol):
                assigned = gid
                break
        if assigned < 0:
            assigned = len(unique_rows)
            unique_rows.append(conditions[i])
        group_ids[i] = assigned

    num_unique = len(unique_rows)
    soft = torch.zeros(num_unique, num_codes)
    for i in range(num_rows):
        soft[group_ids[i], code_indices[i]] += weights[i]
    soft = soft / soft.sum(dim=1, keepdim=True).clamp_min(1e-12)
    unique_conditions = torch.stack(unique_rows, dim=0)
    return unique_conditions, soft


def soft_cross_entropy(logits, soft_targets):
    """Cross-entropy against a soft target distribution."""
    log_probs = F.log_softmax(logits, dim=1)
    return -(soft_targets * log_probs).sum(dim=1).mean()
