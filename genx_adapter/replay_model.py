"""Load the pinned View80 inference export."""
from pathlib import Path
import hashlib

import torch
from torch import nn

from .model import AdapterConfig, ConditionalResMLP
from .experiment import VIEW80_SHA


class _JointCondition(nn.Module):
    def __init__(self, original, width):
        super().__init__()
        self.original = original
        self.register_buffer("mean", torch.zeros(7))
        self.register_buffer("scale", torch.ones(7))
        self.branch = nn.Sequential(nn.Linear(13, 64), nn.SiLU(), nn.Linear(64, width))

    def forward(self, features):
        joints = (features[..., 535:542] - self.mean) / self.scale
        # view80 was trained with the six FK channels disabled.
        codes = torch.cat((joints, torch.zeros_like(joints[..., :6])), dim=-1)
        return self.original(features) + self.branch(codes)


class _ViewAdapter(ConditionalResMLP):
    def __init__(self, config):
        super().__init__(config)
        self.condition_proj = _JointCondition(self.condition_proj, config.condition_dim)
        # Keep all frozen buffers and require a strict state_dict match.
        self.relative = nn.Module()
        shapes = dict(limits=(7, 2), zero=(7, 3, 3), linear=(7, 3, 3), quad=(7, 3, 3),
                      tip=(3, 3), asset_tcp=(3, 3), alpha=(20,), clip=())
        for name, shape in shapes.items():
            self.relative.register_buffer(name, torch.empty(shape))


def load_view80(path):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != VIEW80_SHA:
        raise ValueError("View80 checkpoint SHA-256 mismatch")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if obj["format"] != "fkbranch-v1" or obj.get("enabled") is not False:
        raise ValueError("Expected view80 with the FK features disabled")
    meta = obj["metadata"]
    net = _ViewAdapter(AdapterConfig(**obj["architecture"]))
    net.load_state_dict(obj["state_dict"], strict=True)
    if not (net.condition_proj.scale > 0).all():
        raise ValueError("Invalid joint scale")
    if (meta["epoch"] != 80 or meta["features"].get("use_recorded_table_plane") is not True
            or net.config.scene_dim != 596 or sum(w.numel() for w in net.parameters()) != 709638):
        raise ValueError("View80 feature or architecture mismatch")
    return net.eval().requires_grad_(False), meta
