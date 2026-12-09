from math import sqrt

import torch
from einops import einsum
from jaxtyping import Float


class Linear(torch.nn.Module):
    def __init__(self, d_in: int, d_out: int, device=None, dtype=None):
        super().__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(d_out, d_in, device=device, dtype=dtype)
        )
        std = sqrt(2 / (d_in + d_out))
        torch.nn.init.trunc_normal_(
            self.weight,
            mean=0,
            std=std,
            a=-3 * std,
            b=3 * std,
        )

    def forward(
        self, x: Float[torch.Tensor, "... d_in"]
    ) -> Float[torch.Tensor, "... d_out"]:
        return einsum(x, self.weight, "... d_in, d_out d_in -> ... d_out")
