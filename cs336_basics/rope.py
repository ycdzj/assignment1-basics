import torch
from jaxtyping import Float, Int


class RoPE(torch.nn.Module):
    sin: torch.Tensor
    cos: torch.Tensor

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        inv_freq = theta ** (-torch.arange(0, d_k, 2, device=device) / d_k)
        positions = torch.arange(
            max_seq_len, dtype=torch.float32, device=device
        )
        angles = positions[:, None] * inv_freq[None, :]
        cos = torch.cos(angles)
        sin = torch.sin(angles)
        self.register_buffer("sin", sin, persistent=False)
        self.register_buffer("cos", cos, persistent=False)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_k"],
        token_positions: Int[torch.Tensor, "... seq_len"],
    ) -> Float[torch.Tensor, "... seq_len d_k"]:
        sin = self.sin[token_positions]
        cos = self.cos[token_positions]
        even = x[..., 0::2]
        odd = x[..., 1::2]
        rot_even = even * cos - odd * sin
        rot_odd = even * sin + odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
