import numpy as np
import torch
import torch.nn as nn

from few_shot import EpisodeResult, FewShotNetwork, RoundEntry, run_experiment


class PairRoundEntry(RoundEntry):
    pair_count: int
    positive_pair_count: int


class SiameseNetwork(FewShotNetwork):
    """
    Siamese network for few-shot ligand-based virtual screening.

    A single (shared weight) encoder embeds both molecules of a pair; the L1
    distance between the two embeddings is passed through a linear layer that
    outputs the logit of the two molecules belonging to the same (active) class.

    The twin towers are not evaluated separately per pair: because the encoder
    processes each molecule independently, every molecule of an episode is
    embedded exactly once and the pair head is then applied to the broadcast
    distances. This is mathematically identical to encoding each pair twice and
    makes the all-pairs test episodes tractable.
    """

    experiment_name = "siamese_network"
    default_episodes = 10000
    round_type = PairRoundEntry

    def __init__(self, encoder: nn.Module, embedding_size: int = 128, n_support: int = 0) -> None:
        """
        Initialises the SiameseNetwork.

        Args:
            encoder (nn.Module): Molecular encoder shared by both twins.
            embedding_size (int): Dimensionality of the embeddings the encoder produces.
        """
        super().__init__(encoder, embedding_size, n_support)
        self.out = nn.Linear(embedding_size, 1)

    def forward(self, support_embeddings: torch.Tensor, query_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Scores every (support, query) pair from their embeddings.

        Args:
            support_embeddings (torch.Tensor): Support embeddings of shape (n_support, embedding_size).
            query_embeddings (torch.Tensor): Query embeddings of shape (n_query, embedding_size).

        Returns:
            torch.Tensor: Flat tensor of n_support * n_query logits, ordered
                support-major (all queries for the first support molecule first),
                matching the pair target ordering from `score_episode`.
        """
        distance = torch.abs(support_embeddings.unsqueeze(1) - query_embeddings.unsqueeze(0))

        return self.out(distance).reshape(-1)

    def score_episode(self, support, query, support_df, query_df, chunk_size=None):
        support_y = support_df["y"].to_numpy(dtype=np.int16)
        query_y = query_df["y"].to_numpy(dtype=np.int16)
        targets = ((support_y[:, None] == 1) & (query_y[None, :] == 1)).astype(np.float32).reshape(-1)
        if chunk_size is None:
            logits = self(support, query)
        else:
            logits = score_pairs(self, support, query, chunk_size)
        loss = None
        if self.training:
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, torch.as_tensor(targets, device=logits.device)
            )
        scores = torch.sigmoid(logits).detach().cpu().numpy()
        return EpisodeResult(
            targets, scores, scores >= 0.5, loss,
            {"pair_count": int(targets.size), "positive_pair_count": int(targets.sum())},
        )


def score_pairs(
    model: SiameseNetwork,
    support_embeddings: torch.Tensor,
    query_embeddings: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """
    Scores every (support, query) pair, in chunks over the query set.

    Test episodes pair a support set with every remaining molecule of a target, so
    the broadcast distance tensor is materialised one chunk of queries at a time to
    bound memory use. The returned ordering matches the pair targets from
    `create_episode`.

    Args:
        model (SiameseNetwork): The Siamese network scoring the pairs.
        support_embeddings (torch.Tensor): Support embeddings of shape (n_support, embedding_size).
        query_embeddings (torch.Tensor): Query embeddings of shape (n_query, embedding_size).
        chunk_size (int): Maximum number of queries scored at once.

    Returns:
        torch.Tensor: Flat tensor of n_support * n_query logits, ordered support-major.
    """
    n_support = support_embeddings.shape[0]
    chunks = []
    for start in range(0, query_embeddings.shape[0], chunk_size):
        logits = model(support_embeddings, query_embeddings[start:start + chunk_size])
        chunks.append(logits.reshape(n_support, -1))

    return torch.cat(chunks, dim=1).reshape(-1)


if __name__ == "__main__":
    run_experiment(SiameseNetwork)
