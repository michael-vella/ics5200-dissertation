"""Matching Networks adapted from Daniel Vella's Matching Nets.ipynb."""

import torch
from torch import nn
from torch.nn import functional as F

from few_shot import EpisodeResult, FewShotNetwork, run_experiment


def attention_read(keys: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
    # Vella's cos() uses one denominator for both complete matrices.
    scale = keys.norm() * memory.norm() + torch.finfo(torch.float32).eps
    weights = F.softmax((keys @ memory.T) / scale, dim=-1)
    return weights @ memory


class ResiLSTMEmbedding(nn.Module):
    """Refine support and query embeddings with three residual attention steps."""

    def __init__(self, n_support: int, n_feat: int = 128, max_depth: int = 3):
        super().__init__()
        self.max_depth = max_depth
        self.support_lstm = nn.LSTMCell(2 * n_feat, n_feat)
        self.q_init = nn.Parameter(torch.zeros(n_support, n_feat))
        self.support_states_init_h = nn.Parameter(torch.zeros(n_support, n_feat))
        self.support_states_init_c = nn.Parameter(torch.zeros(n_support, n_feat))
        self.query_lstm = nn.LSTMCell(2 * n_feat, n_feat)

    def forward(self, support: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        memory = support
        q = self.q_init
        p = torch.zeros_like(query)
        support_state = (self.support_states_init_h, self.support_states_init_c)
        query_state = (p, p)

        # The notebook reuses the initial cell states at every depth. Only
        # q, p and the support read are fed forward into the next step.
        for _ in range(self.max_depth):
            support_read = attention_read(memory + q, support)
            query_read = attention_read(query + p, memory)
            q, _ = self.support_lstm(torch.cat((q, support_read), dim=1), support_state)
            p, _ = self.query_lstm(torch.cat((p, query_read), dim=1), query_state)
            memory = support_read

        return support + q, query + p


class MatchingNetwork(FewShotNetwork):
    experiment_name = "matching_network"
    default_episodes = 5000

    def __init__(self, encoder: nn.Module, embedding_size: int, n_support: int):
        super().__init__(encoder, embedding_size, n_support)
        self.context = ResiLSTMEmbedding(n_support, embedding_size)

    def forward(self, support, query, support_labels, chunk_size=None):
        """Return two raw class scores per query, summing cosine votes by label."""
        support, query = self.context(support, query)
        labels = F.one_hot(support_labels, num_classes=2).to(support.dtype)
        support = F.normalize(support, dim=1, eps=1e-8)
        # Chunk only after contextualisation to preserve the global attention scale.
        chunks = query.split(chunk_size) if chunk_size is not None else (query,)
        return torch.cat([
            (F.normalize(chunk, dim=1, eps=1e-8) @ support.T) @ labels
            for chunk in chunks
        ])

    def score_episode(self, support, query, support_df, query_df, chunk_size=None):
        labels = torch.as_tensor(support_df["y"].to_numpy(copy=True), dtype=torch.long, device=support.device)
        targets = query_df["y"].to_numpy(dtype="int64", copy=True)
        logits = self(support, query, labels, chunk_size)
        loss = None
        if self.training:
            query_labels = torch.as_tensor(targets, device=query.device)
            loss = F.mse_loss(logits, F.one_hot(query_labels, num_classes=2).to(logits.dtype))
        scores = logits.detach().cpu().numpy()
        return EpisodeResult(targets, scores[:, 1], scores.argmax(axis=1), loss)


if __name__ == "__main__":
    run_experiment(MatchingNetwork)
