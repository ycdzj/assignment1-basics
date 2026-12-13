import math
from collections.abc import Iterable

import torch


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
    ):
        defaults = {
            "lr": lr,
            "betas": betas,
            "eps": eps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if p not in self.state:
                    self.state[p] = {
                        "t": 0,
                        "m": torch.zeros(*p.shape, device=p.device),
                        "v": torch.zeros(*p.shape, device=p.device),
                    }
                with torch.no_grad():
                    t = self.state[p]["t"]
                    m = self.state[p]["m"]
                    v = self.state[p]["v"]

                    t += 1
                    p -= lr * weight_decay * p
                    m = beta1 * m + (1 - beta1) * p.grad
                    v = beta2 * v + (1 - beta2) * p.grad.square()
                    alpha = lr * (1 - beta2**t) ** 0.5 / (1 - beta1**t)
                    p -= alpha * m / (v.sqrt() + eps)

                    self.state[p] = {"t": t, "m": m, "v": v}
        return loss


def cosine_lr(
    it: int, max_lr: float, min_lr: float, warmup_it: int, cosine_it: int
) -> float:
    if it < warmup_it:
        return it / warmup_it * max_lr
    if it <= cosine_it:
        p = (it - warmup_it) / (cosine_it - warmup_it)
        return min_lr + 0.5 * (1 + math.cos(p * math.pi)) * (max_lr - min_lr)
    return min_lr


def clip_gradients(
    parameters: Iterable[torch.nn.Parameter], max_l2_norm: float
):
    grads = []
    for p in parameters:
        if p.grad is None:
            continue
        grads.append(p.grad)
    norm = torch.nn.utils.get_total_norm(grads, norm_type=2)
    if norm > max_l2_norm:
        for grad in grads:
            grad *= max_l2_norm / norm
