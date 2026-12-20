"""The adapter is loadable with PyTorch alone."""
from dataclasses import asdict, dataclass
import math
from pathlib import Path

import torch
from torch import nn


@dataclass(frozen=True)
class AdapterConfig:
    hidden_dim: int = 256
    condition_dim: int = 128
    num_blocks: int = 3
    scene_dim: int = 551
    time_dim: int = 64
    pose_dim: int = 6


class FiLMBlock(nn.Module):
    def __init__(self, width, condition_dim):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(condition_dim, 2 * width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, state, condition):
        gamma, beta = self.film(condition).chunk(2, dim=-1)
        return state + self.mlp((1 + gamma) * self.norm(state) + beta)


class ConditionalResMLP(nn.Module):
    def __init__(self, config=AdapterConfig()):
        super().__init__()
        self.config = config
        self.state_proj = nn.Linear(config.pose_dim * 2, config.hidden_dim)
        self.condition_proj = nn.Sequential(
            nn.Linear(config.scene_dim + config.time_dim, config.condition_dim),
            nn.SiLU(),
            nn.Linear(config.condition_dim, config.condition_dim),
        )
        self.blocks = nn.ModuleList(
            FiLMBlock(config.hidden_dim, config.condition_dim) for _ in range(config.num_blocks)
        )
        self.output_proj = nn.Linear(config.hidden_dim, config.pose_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(self, x_t, eps_base, timestep, scene):
        half = self.config.time_dim // 2
        frequencies = torch.exp(-math.log(10_000) * torch.arange(
            half, dtype=x_t.dtype, device=x_t.device) / (half - 1))
        times = torch.broadcast_to(timestep.to(x_t), x_t.shape[:-1])
        phase = times[..., None] * frequencies
        condition = self.condition_proj(torch.cat((scene, phase.sin(), phase.cos()), dim=-1))
        state = self.state_proj(torch.cat((x_t, eps_base), dim=-1))
        for block in self.blocks:
            state = block(state, condition)
        return self.output_proj(state)

    def save(self, path, metadata):
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({
            "format": "genx-film-resmlp-v1", "architecture": asdict(self.config),
            "metadata": metadata, "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }, temporary)
        temporary.replace(path)


def load_adapter(path, expected_genx=None):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle["format"] != "genx-film-resmlp-v1":
        raise ValueError("unsupported Adapter format")
    metadata = bundle["metadata"]
    if expected_genx is not None and metadata["genx"] != expected_genx:
        raise ValueError("Adapter GenX identity or Scheduler configuration mismatch")
    adapter = ConditionalResMLP(AdapterConfig(**bundle["architecture"]))
    adapter.load_state_dict(bundle["state_dict"], strict=True)
    return adapter.eval(), metadata
