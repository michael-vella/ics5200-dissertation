"""Matching Networks adapted from Daniel Vella's Matching Nets.ipynb."""

import torch
from torch import nn
from torch.nn import functional as F

from few_shot import EpisodeResult, FewShotNetwork, SupportEmbedding, attention_read, run_experiment


class ResiLSTMEmbedding(SupportEmbedding):
    """Refine support and query embeddings with three residual attention steps."""

    def __init__(self, n_support: int, n_feat: int = 128, max_depth: int = 3):
        super().__init__(n_support, n_feat, max_depth)
        self.query_lstm = nn.LSTMCell(2 * n_feat, n_feat)

    def forward(self, support: torch.Tensor, query: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        support, memories = super().forward(support)
        p = torch.zeros_like(query)
        query_state = (p, p)
        for memory in memories:
            query_read = attention_read(query + p, memory)
            p, _ = self.query_lstm(torch.cat((p, query_read), dim=1), query_state)
        return support, query + p


class MatchingNetwork(FewShotNetwork):
    experiment_name = "matching_network"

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
