import torch


def cross_entropy_loss(logits, targets):
    logits = logits.view(-1, logits.size(-1))
    targets = targets.view(-1)
    return torch.nn.functional.cross_entropy(logits, targets)
