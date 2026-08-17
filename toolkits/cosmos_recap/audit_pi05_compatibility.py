#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audit StarVLA PI0.5 keys and shapes against RLinf's native OpenPI model."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("model/pi05_true_base_starvla"),
    )
    parser.add_argument("--variant", default="fp32")
    parser.add_argument("--config-name", default="pi05_libero")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/cosmos_recap_phase1_20260810/pi05_native_compatibility.json"
        ),
    )
    return parser.parse_args()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> None:
    """Build the RLinf model on meta device and compare all key shapes."""

    args = parse_args()
    import torch
    import transformers

    from rlinf.data.cosmos_recap import (
        audit_state_dict_compatibility,
        pi05_checkpoint_shapes,
        require_state_dict_compatibility,
    )
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0Config,
        OpenPi0ForRLActionPrediction,
    )

    train_config = get_openpi_config(args.config_name)
    model_config = OpenPi0Config(**train_config.model.__dict__)
    with torch.device("meta"):
        model = OpenPi0ForRLActionPrediction(model_config)
    model_shapes = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    checkpoint_shapes = pi05_checkpoint_shapes(
        args.checkpoint,
        checkpoint_format="starvla_pi05",
        variant=args.variant,
    )
    compatibility = audit_state_dict_compatibility(model_shapes, checkpoint_shapes)
    require_state_dict_compatibility(compatibility)
    payload = {
        "status": "compatible",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_format": "starvla_pi05",
        "checkpoint_variant": args.variant,
        "openpi_config": args.config_name,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "compatibility": compatibility,
    }
    _atomic_write_json(args.output, payload)
    print(
        f"PI0.5 compatibility: {compatibility['matched_keys']}/"
        f"{compatibility['model_keys']} exact key/shape matches"
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
