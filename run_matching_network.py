"""Matching Networks adapted from Daniel Vella's Matching Nets.ipynb."""

import torch
from torch import nn
from torch.nn import functional as F

from few_shot import EpisodeResult, FewShotNetwork, ResiLSTMEmbedding, run_experiment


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
