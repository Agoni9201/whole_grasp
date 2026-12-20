"""Cold-load an exported Adapter and verify a recorded inference batch on CPU."""
import argparse
import json
from pathlib import Path
import sys

import torch

from .model import load_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--allow-zero-output", action="store_true",
                        help="Permit a best-epoch-0 zero Adapter; still verify exact reload behavior.")
    args = parser.parse_args()
    adapter, metadata = load_adapter(args.weights)
    probe = torch.load(args.probe, map_location="cpu", weights_only=True)
    with torch.inference_mode():
        result = adapter(*probe["inputs"])
        torch.testing.assert_close(result, probe["expected"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(
            adapter(*(value[None] for value in probe["inputs"]))[0], result, atol=1e-6, rtol=1e-6
        )
    nonzero = bool(torch.count_nonzero(result))
    if (not nonzero and not args.allow_zero_output) or "graspgenx" in sys.modules:
        raise RuntimeError("expected a nonzero prediction from the independently loaded Adapter")
    print(json.dumps({
        "device": "cpu", "genx_imported": False, "training_targets": len(metadata["training_targets"]),
        "output_shape": list(result.shape), "max_abs_error": float((result - probe["expected"]).abs().max()),
        "nonzero_output": nonzero,
        "atol": 1e-5, "rtol": 1e-5,
    }, indent=2))


if __name__ == "__main__":
    main()
