"""Load shared grasp generation and execution parameters from config/grasp_config.yaml."""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = ROOT / "config/grasp_config.yaml"

_GRASP_MODELS = (
    "graspgenx",
    "graspgenx_guided",
    "stage1",
    "stage1_guided",
    "stage2",
    "stage2_guided",
    "heuristic",
    # Backward-compatible aliases
    "adapter",
    "adapter_guided",
)

_DEFAULTS = {
    "grasp_model": "stage2_guided",
    "stage1_ckpt": "../genx_adapter/outputs/stage1_1201_run01/best.pt",
    "stage2_ckpt": "../genx_adapter/outputs/stage2_1201_run01/best.pt",
    "adapter_ckpt": None,
    "residual_strength": 1.0,
    "stage1_guided_residual_s_min": 5,
    "guidance_scale": 3.0,
    "count": 32,
    "passes": 1,
    "topk": 32,
    "seed": 42,
    "filter_mode": "table_only",
    "table_margin_m": -0.015,
    "repair_budget": 0,
    "hold_pose": "hardware",
    "center_view_first": False,
    "vlm": {
        "api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model_name": "qwen3.5-flash",
        "api_key": "",
        "timeout_s": 15.0,
    },
}


def resolve_grasp_model(cfg: dict) -> dict:
    """Map grasp_model selector to effective (framework_generator, closed_loop_generator, ckpt, strength, guidance_scale)."""
    mode = str(cfg.get("grasp_model", "stage2_guided")).strip()
    if mode not in _GRASP_MODELS:
        raise ValueError(f"Unsupported grasp_model {mode!r}; expected one of {_GRASP_MODELS}")
    if mode == "heuristic":
        return dict(
            grasp_model=mode,
            framework_generator="heuristic",
            closed_loop_generator="geometric_topdown",
            adapter_ckpt=None,
            residual_strength=0.0,
            guidance_scale=0.0,
        )
    if mode == "graspgenx":
        return dict(
            grasp_model=mode,
            framework_generator="graspgenx",
            closed_loop_generator="E0",
            adapter_ckpt=None,
            residual_strength=0.0,
            guidance_scale=0.0,
        )
    if mode == "graspgenx_guided":
        return dict(
            grasp_model=mode,
            framework_generator="graspgenx",
            closed_loop_generator="E0",
            adapter_ckpt=None,
            residual_strength=0.0,
            guidance_scale=float(cfg["guidance_scale"]),
        )
    if mode in ("stage1", "adapter"):
        ckpt = cfg["stage1_ckpt"] if mode == "stage1" else (cfg.get("_explicit_adapter_ckpt") or cfg["stage1_ckpt"])
        return dict(
            grasp_model=mode,
            framework_generator="adapter",
            closed_loop_generator="E2",
            adapter_ckpt=ckpt,
            residual_strength=float(cfg["residual_strength"]),
            guidance_scale=0.0,
        )
    if mode == "stage1_guided":
        return dict(
            grasp_model=mode,
            framework_generator="adapter",
            closed_loop_generator="E2",
            adapter_ckpt=cfg["stage1_ckpt"],
            residual_strength=float(cfg["residual_strength"]),
            guidance_scale=float(cfg["guidance_scale"]),
        )
    if mode == "stage2":
        return dict(
            grasp_model=mode,
            framework_generator="adapter",
            closed_loop_generator="E2",
            adapter_ckpt=cfg["stage2_ckpt"],
            residual_strength=float(cfg["residual_strength"]),
            guidance_scale=0.0,
        )
    ckpt = cfg["stage2_ckpt"] if mode == "stage2_guided" else (cfg.get("_explicit_adapter_ckpt") or cfg["stage2_ckpt"])
    return dict(
        grasp_model=mode,
        framework_generator="adapter",
        closed_loop_generator="E2",
        adapter_ckpt=ckpt,
        residual_strength=float(cfg["residual_strength"]),
        guidance_scale=float(cfg["guidance_scale"]),
    )


def _resolve_path(value: Path | str) -> Path:
    p = Path(str(value))
    return p if p.is_absolute() else (ROOT / p).resolve()


def guided_residual_s_min(cfg: dict, checkpoint, guidance_scale: float) -> int:
    """Select the guided Stage 1 schedule after checkpoint and scale overrides."""
    if not checkpoint or not guidance_scale:
        return 0

    def weights(path):
        path = Path(path).resolve()
        return path / "best.pt" if path.is_dir() else path

    if weights(checkpoint) != weights(cfg["stage1_ckpt"]):
        return 0
    return cfg["stage1_guided_residual_s_min"]


def load_grasp_config(path: Path | str | None = None) -> dict:
    cfg_path = DEFAULT_CONFIG_PATH if path is None else Path(path)
    if not cfg_path.is_absolute():
        cfg_path = (ROOT / cfg_path).resolve()
    data = dict(_DEFAULTS)
    explicit_adapter = None
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected YAML mapping in {cfg_path}")
        if loaded.get("adapter_ckpt") is not None:
            explicit_adapter = _resolve_path(loaded["adapter_ckpt"])
        data.update({k: v for k, v in loaded.items() if v is not None})
    elif path is not None:
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    data["stage1_ckpt"] = _resolve_path(data["stage1_ckpt"])
    data["stage2_ckpt"] = _resolve_path(data["stage2_ckpt"])
    data["_explicit_adapter_ckpt"] = explicit_adapter
    data["residual_strength"] = float(data["residual_strength"])
    cutoff = data["stage1_guided_residual_s_min"]
    if type(cutoff) is not int or not 0 <= cutoff < 20:
        raise ValueError("stage1_guided_residual_s_min must be an integer from 0 to 19")
    data["guidance_scale"] = float(data["guidance_scale"])
    data["count"] = int(data["count"])
    data["passes"] = int(data["passes"])
    data["topk"] = int(data["topk"])
    data["seed"] = int(data["seed"])
    data["table_margin_m"] = float(data["table_margin_m"])
    data["repair_budget"] = int(data["repair_budget"])
    data["center_view_first"] = bool(data["center_view_first"])
    vlm_raw = data.get("vlm") if isinstance(data.get("vlm"), dict) else {}
    vlm = dict(_DEFAULTS["vlm"])
    vlm.update({k: v for k, v in vlm_raw.items() if v is not None})
    vlm["api_base"] = os.environ.get("VLM_API_BASE") or str(vlm["api_base"]).strip()
    vlm["model_name"] = os.environ.get("VLM_MODEL_NAME") or str(vlm["model_name"]).strip()
    vlm["api_key"] = (
        os.environ.get("VLM_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or str(vlm["api_key"]).strip()
    )
    vlm["timeout_s"] = float(vlm["timeout_s"])
    data["vlm"] = vlm
    data["config_path"] = cfg_path

    if not np.isfinite(data["residual_strength"]) or data["residual_strength"] < 0:
        raise ValueError("residual_strength must be finite and nonnegative")
    if not np.isfinite(data["guidance_scale"]) or data["guidance_scale"] < 0:
        raise ValueError("guidance_scale must be finite and nonnegative")
    if min(data["count"], data["passes"], data["topk"]) < 1:
        raise ValueError("count, passes, and topk must be positive integers")
    resolved = resolve_grasp_model(data)
    data["resolved_model"] = resolved
    data["adapter_ckpt"] = resolved["adapter_ckpt"] or explicit_adapter or data["stage2_ckpt"]
    return data
