import torch
from einops import rearrange
from jaxtyping import Float, Int

from cs336_basics.attention import scaled_dot_product_attention
from cs336_basics.linear import Linear
from cs336_basics.rope import RoPE


class MultiHeadSelfAttention(torch.nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int | None = None,
        theta: float | None = None,
        device=None,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        assert d_model % num_heads == 0
        self.q_proj = Linear(d_model, d_model, device=device)
        self.k_proj = Linear(d_model, d_model, device=device)
        self.v_proj = Linear(d_model, d_model, device=device)
        self.output_proj = Linear(d_model, d_model, device=device)
        if max_seq_len is not None and theta is not None:
            self.rope = RoPE(theta, self.d_k, max_seq_len, device=device)
        else:
            self.rope = None

    def forward(
        self,
        x: Float[torch.Tensor, "... seq_len d_model"],
        token_positions: Int[torch.Tensor, "... seq_len"] | None = None,
    ) -> Float[torch.Tensor, "... seq_len d_model"]:
        seq_len = x.shape[-2]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = rearrange(
            q, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads
        )
        k = rearrange(
            k, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads
        )
        v = rearrange(
            v, "... seq_len (h d_k) -> ... h seq_len d_k", h=self.num_heads
        )

        if self.rope is not None:
            if token_positions is None:
                token_positions = torch.arange(seq_len, device=x.device)
            token_positions = rearrange(
                token_positions, "... seq_len -> ... 1 seq_len"
            )
            q = self.rope(q, token_positions)
            k = self.rope(k, token_positions)

        mask = torch.tril(
            torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device)
        )

        attn = scaled_dot_product_attention(q, k, v, mask)
        attn = rearrange(attn, "... h seq_len d_k -> ... seq_len (h d_k)")
        return self.output_proj(attn)
