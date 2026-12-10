import torch
from jaxtyping import Float

from cs336_basics.multihead_attention import MultiHeadSelfAttention
from cs336_basics.rmsnorm import RMSNorm
from cs336_basics.swiglu import SwiGLU


class TransformerBlock(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        max_seq_len: int,
        theta: float,
        device=None,
    ):
        super().__init__()
        self.ln1 = RMSNorm(d_model, device=device)
        self.attn = MultiHeadSelfAttention(
            d_model, num_heads, max_seq_len, theta, device
        )
        self.ln2 = RMSNorm(d_model, device=device)
        self.ffn = SwiGLU(d_model, d_ff, device=device)

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],
    ) -> Float[torch.Tensor, "... seq_len d_model"]:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x
