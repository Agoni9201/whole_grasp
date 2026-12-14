"""The adapter is loadable with PyTorch alone."""
from dataclasses import asdict, dataclass, replace
import math
from pathlib import Path

import torch
from torch import nn


ANCHOR_PART_SIZES = (12, 12, 8)
ANCHOR_FEATURE_DIM = 11


@dataclass(frozen=True)
class AdapterConfig:
    hidden_dim: int = 256
    condition_dim: int = 128
    num_blocks: int = 3
    scene_dim: int = 551
    time_dim: int = 64
    pose_dim: int = 6
    dropout: float = 0.0
    obj_dropout: float = 0.0
    local_geo_dim: int = 0
    local_geo_normalized: bool = False
    local_geo_query_s1: bool = False
    local_geo_pool: str = "part_pool"


class LocalGeometryEncoder(nn.Module):
    def __init__(self, output_dim, *, normalized=False, pool="part_pool"):
        super().__init__()
        self.pool = pool
        if pool == "flatten":
            self.anchor_mlp = nn.Sequential(nn.Linear(ANCHOR_FEATURE_DIM, 32), nn.SiLU())
            self.flatten_proj = nn.Linear(sum(ANCHOR_PART_SIZES) * 32, output_dim)
        elif pool == "part_pool":
            self.anchor_mlp = nn.Sequential(nn.Linear(ANCHOR_FEATURE_DIM, 64), nn.SiLU(),
                                            nn.Linear(64, 64), nn.SiLU())
            self.parts_proj = nn.Linear(len(ANCHOR_PART_SIZES) * 128, output_dim)
        else:
            raise ValueError(f"Unknown local geometry pooling: {pool}")
        self.embedding_norm = nn.LayerNorm(output_dim) if normalized else nn.Identity()

    def forward(self, anchors):
        if anchors.shape[-2:] != (sum(ANCHOR_PART_SIZES), ANCHOR_FEATURE_DIM):
            raise ValueError("Expected 32 anchors with 11 features each")
        encoded = self.anchor_mlp(anchors)
        if self.pool == "flatten":
            return self.embedding_norm(self.flatten_proj(encoded.flatten(-2)))
        parts = encoded.split(ANCHOR_PART_SIZES, dim=-2)
        pooled = [stat for part in parts for stat in (part.amax(dim=-2), part.mean(dim=-2))]
        return self.embedding_norm(self.parts_proj(torch.cat(pooled, dim=-1)))


class FiLMBlock(nn.Module):
    def __init__(self, width, condition_dim, dropout=0.0):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.film = nn.Linear(condition_dim, 2 * width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
        self.drop = nn.Dropout(dropout)

    def forward(self, state, condition):
        gamma, beta = self.film(condition).chunk(2, dim=-1)
        return state + self.drop(self.mlp((1 + gamma) * self.norm(state) + beta))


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
        self.obj_drop = nn.Dropout(config.obj_dropout)
        self.cond_drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            FiLMBlock(config.hidden_dim, config.condition_dim, config.dropout) for _ in range(config.num_blocks)
        )
        self.output_proj = nn.Linear(config.hidden_dim, config.pose_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
        if config.local_geo_dim:
            self.local_geo_encoder = LocalGeometryEncoder(config.local_geo_dim,
                                                          normalized=config.local_geo_normalized,
                                                          pool=config.local_geo_pool)
            self.local_geo_proj = nn.Linear(config.local_geo_dim, config.hidden_dim)
            if config.local_geo_normalized:
                nn.init.normal_(self.local_geo_proj.weight, std=.02)
            else:
                nn.init.zeros_(self.local_geo_proj.weight)
            nn.init.zeros_(self.local_geo_proj.bias)

    def forward(self, x_t, eps_base, timestep, scene, local_features=None, *,
                global_only=False, report_local_state=False):
        half = self.config.time_dim // 2
        frequencies = torch.exp(-math.log(10_000) * torch.arange(
            half, dtype=x_t.dtype, device=x_t.device) / (half - 1))
        times = torch.broadcast_to(timestep.to(x_t), x_t.shape[:-1])
        phase = times[..., None] * frequencies
        if self.training and self.config.obj_dropout > 0:
            scene = torch.cat((self.obj_drop(scene[..., :512]), scene[..., 512:]), dim=-1)
        condition = self.cond_drop(self.condition_proj(torch.cat((scene, phase.sin(), phase.cos()), dim=-1)))
        state = self.state_proj(torch.cat((x_t, eps_base), dim=-1))
        ratio = None
        if self.config.local_geo_dim and not global_only:
            if local_features is None or local_features.shape[:-2] != x_t.shape[:-1]:
                raise ValueError("B1 needs a local anchor feature tensor for each pose")
            local_state = self.local_geo_proj(self.local_geo_encoder(local_features))
            if report_local_state:
                ratio = local_state.norm(dim=-1) / state.norm(dim=-1).clamp_min(1e-8)
            state = state + local_state
        for block in self.blocks:
            state = block(state, condition)
        residual = self.output_proj(state)
        return (residual, ratio) if report_local_state else residual

    def with_local_geometry(self, *, local_geo_query_s1=False, local_geo_pool="part_pool"):
        """Initialize B1 with exactly the same global weights as this adapter."""
        if self.config.local_geo_dim:
            raise ValueError("Expected a global-only adapter")
        source = self.state_proj.weight
        config = replace(self.config, local_geo_dim=128, local_geo_normalized=True,
                         local_geo_query_s1=local_geo_query_s1, local_geo_pool=local_geo_pool)
        model = ConditionalResMLP(config).to(source)
        state = model.state_dict()
        state.update(self.state_dict())
        model.load_state_dict(state, strict=True)
        return model.train(self.training)

    def save(self, path, metadata):
        path = Path(path)
        temporary = path.with_suffix(path.suffix + ".tmp")
        architecture = asdict(self.config)
        if not self.config.local_geo_dim:
            del architecture["local_geo_dim"]
        if not self.config.local_geo_normalized:
            del architecture["local_geo_normalized"]
        if not self.config.local_geo_query_s1:
            del architecture["local_geo_query_s1"]
        if self.config.local_geo_pool == "part_pool":
            del architecture["local_geo_pool"]
        torch.save({
            "format": "genx-film-resmlp-v1", "architecture": architecture,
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
