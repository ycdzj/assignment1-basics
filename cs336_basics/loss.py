import torch
from einops import rearrange
from jaxtyping import Float, Int


def cross_entropy(
    logits: Float[torch.Tensor, "... vocab_size"],
    targets: Int[torch.Tensor, "..."],
) -> Float[torch.Tensor, ""]:
    targets = rearrange(targets, "... -> ... 1")
    # log_probs = log(softmax(logits))
    log_probs = logits - logits.logsumexp(dim=-1, keepdim=True)
    target_log_probs = log_probs.gather(-1, targets)
    target_log_probs = rearrange(target_log_probs, "... 1 -> ...")
    loss = -target_log_probs.mean()
    return loss
