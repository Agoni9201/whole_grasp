"""Tensor operations shared by training and inference."""
import torch


def clip_norm(vectors, c_max):
    norms = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    return vectors * (c_max / norms.clamp_min(c_max))
