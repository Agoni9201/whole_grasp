"""Immutable experiment arms. Safe to import without PyTorch or robot libraries."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    checkpoint: str | None
    strength: float
    cutoff: int
    protect: bool


LEGACY_MODELS = ("E0", "E1", "E2", "E3")
PROFILES = {
    "View80": Profile("view80", .5, 0, True),
    "B1Protected": Profile(None, 0., 0, True),
    "A0": Profile("stage1_1207_reg", .5, 5, False),
}
ADAPTER_MODELS = (*LEGACY_MODELS, "B0", "B1", "B2", "B3_global", "B3_local", "Ours", *PROFILES)
GUIDED_MODELS = ("B1", "Ours", *PROFILES)
SDF_MODELS = (*GUIDED_MODELS, "B3_local")

VIEW80_SHA = "7134e870fe56102caab3578bfd87fef63a7b92c2d4a9c8d29ac9d72b60d8ecec"
A0_SHA = "8263b9d4454a161b5890dc8ede28d026fc852d9c0b06397a035dc19b055e6d33"


def check_result(name, info):
    """Refuse a stale worker, a different arm, or a partial denoising pass."""
    profile = PROFILES[name]
    digest = {"View80": VIEW80_SHA, "A0": A0_SHA, "B1Protected": None}[name]
    residual = list(range(19, profile.cutoff - 1, -1)) if profile.strength else []
    projection = [4, 3, 2, 1, 0] if profile.protect else []
    if (not isinstance(info, dict) or info.get("model") != name or "checkpoint_sha256" not in info
            or info["checkpoint_sha256"] != digest or info.get("lambda_position") != profile.strength
            or info.get("lambda_rotation") != profile.strength or info.get("applied_steps") != 40
            or info.get("guided_steps") != 24 or info.get("residual_steps") != len(residual)*2
            or len(info.get("passes", [])) != 2):
        raise ValueError("GenX experiment identity or step count mismatch")
    for row in info["passes"]:
        if (row.get("timesteps") != list(range(19, -1, -1))
                or row.get("residual_timesteps") != residual
                or row.get("j15_timesteps") != list(range(16, 4, -1))
                or [r["step"] for r in row["table_projection"]] != projection):
            raise ValueError("GenX experiment schedule mismatch")
