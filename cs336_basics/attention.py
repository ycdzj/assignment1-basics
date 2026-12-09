import torch
from einops import einsum
from jaxtyping import Bool, Float

from cs336_basics.softmax import softmax


def scaled_dot_product_attention(
    q: Float[torch.Tensor, "... queries d_k"],
    k: Float[torch.Tensor, "... keys d_k"],
    v: Float[torch.Tensor, "... keys d_v"],
    mask: Bool[torch.Tensor, "... queries keys"] | None = None,
) -> Float[torch.Tensor, "... queries d_v"]:
    d_k = q.shape[-1]
    qk = einsum(q, k, "... queries d_k, ... keys d_k -> ... queries keys")
    if mask is not None:
        qk = qk.masked_fill(~mask, -torch.inf)
    qk = softmax(qk / (d_k**0.5), dim=-1)
    return einsum(qk, v, "... queries keys, ... keys d_v -> ... queries d_v")
