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
        self, x: Float[torch.Tensor, "... seq_len d_model"]
    ) -> Float[torch.Tensor, "... seq_len d_model"]:
        in_dtype = x.dtype
        x = x.to(torch.float32)
        mean_sq = (x * x).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(mean_sq + self.eps)
        x = (x * self.weight) / rms
        return x.to(in_dtype)
