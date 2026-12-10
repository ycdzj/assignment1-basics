import torch
from jaxtyping import Float


class RMSNorm(torch.nn.Module):
    def __init__(
        self, d_model: int, eps: float = 1e-5, device=None, dtype=None
    ):
        super().__init__()
        w = torch.ones(d_model, device=device, dtype=dtype)
        self.weight = torch.nn.Parameter(w)
        self.eps = eps

    def forward(
        self, x: Float[torch.Tensor, "... d_model"]
    ) -> Float[torch.Tensor, "... d_model"]:
        y = x.to(torch.float32).square().mean(dim=-1, keepdim=True).to(x.dtype)
        y = torch.sqrt(y + self.eps)

        return (x * self.weight) / y
