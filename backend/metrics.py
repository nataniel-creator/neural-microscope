import torch


def entropy(logits: torch.Tensor) -> float:
    """Shannon entropy in nats of the distribution defined by a 1-D logit vector."""
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    return -(log_probs.exp() * log_probs).nan_to_num().sum().item()


def top_k(logits: torch.Tensor, k: int) -> list[tuple[int, float]]:
    probs = torch.softmax(logits.float(), dim=-1)
    values, indices = probs.topk(min(k, probs.numel()))
    return list(zip(indices.tolist(), values.tolist()))


def l2_norm(vector: torch.Tensor) -> float:
    return torch.linalg.vector_norm(vector.float()).item()
