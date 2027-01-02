"""Prototypical Networks adapted from Daniel Vella's Prototypical Nets notebooks."""

import torch
from torch import nn
from torch.nn import functional as F

from few_shot import EpisodeResult, FewShotNetwork, ResiLSTMEmbedding, run_experiment


class PrototypicalNetwork(FewShotNetwork):
    experiment_name = "prototypical_network"
    default_lr_patience = 300

    def __init__(self, encoder: nn.Module, embedding_size: int, n_support: int):
        super().__init__(encoder, embedding_size, n_support)
        self.context = ResiLSTMEmbedding(n_support, embedding_size)

    def forward(self, support, query, support_labels, chunk_size=None):
        """Return log probabilities ordered inactive then active."""
        # Attention uses the norm of the entire query matrix, so chunk only distances.
        support, query = self.context(support, query)
        prototypes = torch.stack([
            support[support_labels == label].mean(dim=0) for label in (0, 1)
        ])

        chunks = query.split(chunk_size) if chunk_size is not None else (query,)
        distances = torch.cat([
            (chunk[:, None, :] - prototypes).square().sum(dim=-1) for chunk in chunks
        ])
        return F.log_softmax(-distances, dim=1)

    def score_episode(self, support, query, support_df, query_df, chunk_size=None):
        labels = torch.as_tensor(support_df["y"].to_numpy(copy=True), dtype=torch.long, device=support.device)
        targets = query_df["y"].to_numpy(dtype="int64", copy=True)
        log_probs = self(support, query, labels, chunk_size)
        loss = None
        if self.training:
            loss = F.nll_loss(log_probs, torch.as_tensor(targets, device=query.device))
        scores = log_probs.detach().cpu().numpy()
        return EpisodeResult(targets, scores[:, 1], scores.argmax(axis=1), loss)


if __name__ == "__main__":
    run_experiment(PrototypicalNetwork)
