import os
import random

import numpy as np
import torch
from torch import nn

GROUP_NAMES = ["excluded", "last", "answer_cue", "first", "image_gate", "query_image", "question_text", "prefix_text"]
GROUP = {name: index for index, name in enumerate(GROUP_NAMES)}
READOUT_GROUPS = ("last", "answer_cue")
VECTOR_OF_GROUP = [0] + [1 if name in READOUT_GROUPS else 2 for name in GROUP_NAMES[1:]]
VECTOR_NAMES = ["readout", "context"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def vector_assignment(groups):
    table = torch.tensor(VECTOR_OF_GROUP, dtype=torch.long, device=groups.device)
    return table[groups]


def count_scale(assignment):
    width = int(assignment.max().item()) + 1
    counts = torch.zeros((assignment.shape[0], width), dtype=torch.float32, device=assignment.device)
    counts.scatter_add_(1, assignment, torch.ones(assignment.shape, dtype=torch.float32, device=assignment.device))
    return counts.gather(1, assignment).clamp_min(1.0).rsqrt()


def stave_delta(W, assignment):
    V = torch.cat([W.new_zeros(1, W.shape[1]), W], dim=0)
    assignment = assignment.to(V.device)
    active = (assignment > 0).unsqueeze(-1).to(V.dtype)
    scale = count_scale(assignment).unsqueeze(-1).to(V.dtype)
    return V[assignment] * active * scale


def inject(E, W, assignment):
    if E.dim() != 3 or tuple(assignment.shape) != tuple(E.shape[:2]) or W.shape != (2, E.shape[-1]):
        raise ValueError(f"shape mismatch E {tuple(E.shape)} W {tuple(W.shape)} assignment {tuple(assignment.shape)}")
    delta = stave_delta(W.to(E.device), assignment.to(E.device))
    return E + delta.to(E.dtype)


class STAVEVectors(nn.Module):
    def __init__(self, d, device=None):
        super().__init__()
        self.W = nn.Parameter(torch.zeros((2, d), dtype=torch.float32, device=device))

    def matrix(self):
        return self.W


def assert_frozen(model):
    for p in model.parameters():
        p.requires_grad_(False)
    trainable = sum(int(p.requires_grad) for p in model.parameters())
    if trainable:
        raise RuntimeError(f"backbone has {trainable} trainable tensors")


def save_vectors(path, W, **meta):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(dict(W=W.detach().to(torch.float32).cpu(), vector_names=VECTOR_NAMES, **meta), path)


def load_vectors(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    return blob["W"].to(torch.float32), blob
