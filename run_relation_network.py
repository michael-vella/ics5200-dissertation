"""Relation Networks adapted from Daniel Vella's Relation Nets.ipynb."""

import torch
from torch import nn
from torch.nn import functional as F

from few_shot import EpisodeResult, FewShotNetwork, SupportEmbedding, run_experiment


class RelationNetwork(FewShotNetwork):
    experiment_name = "relation_network"
    default_episodes = 10000

    def __init__(self, encoder: nn.Module, embedding_size: int, n_support: int):
        super().__init__(encoder, embedding_size, n_support)
        self.context = SupportEmbedding(n_support, embedding_size)
        self.relation = nn.Sequential(
            nn.Linear(2 * embedding_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
        )

    def forward(self, support, query, support_labels, chunk_size=None):
        """Return one logit per query and class, ordered inactive then active."""
        support, _ = self.context(support)
        labels = F.one_hot(support_labels, num_classes=2).to(support.dtype)
        class_sums = labels.T @ support

        # Both notebook paths pair refined support sums with the original queries.
        chunks = query.split(chunk_size) if chunk_size is not None else (query,)
        logits = []
        for chunk in chunks:
            pairs = torch.cat((
                class_sums.expand(len(chunk), -1, -1),
                chunk[:, None, :].expand(-1, 2, -1),
            ), dim=-1)
            logits.append(self.relation(pairs).squeeze(-1))
        return torch.cat(logits)

    def score_episode(self, support, query, support_df, query_df, chunk_size=None):
        labels = torch.as_tensor(support_df["y"].to_numpy(copy=True), dtype=torch.long, device=support.device)
        targets = query_df["y"].to_numpy(dtype="int64", copy=True)
        logits = self(support, query, labels, chunk_size)
        loss = None
        if self.training:
            query_labels = torch.as_tensor(targets, device=query.device)
            one_hot = F.one_hot(query_labels, num_classes=2).to(logits.dtype)
            loss = F.binary_cross_entropy_with_logits(logits, one_hot)
        scores = logits.detach().sigmoid().cpu().numpy()
        return EpisodeResult(targets, scores[:, 1], scores.argmax(axis=1), loss)


if __name__ == "__main__":
    run_experiment(RelationNetwork)
