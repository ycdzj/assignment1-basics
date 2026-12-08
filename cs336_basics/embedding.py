import torch


class Embedding(torch.nn.Module):
    def __init__(
        self, num_embeddings: int, embedding_dim: int, device=None, dtype=None
    ):
        super().__init__()
        w = torch.empty(
            num_embeddings, embedding_dim, device=device, dtype=dtype
        )
        torch.nn.init.trunc_normal_(w, mean=0, std=1, a=-3, b=3)
        self.weight = torch.nn.Parameter(w)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.weight[token_ids]
