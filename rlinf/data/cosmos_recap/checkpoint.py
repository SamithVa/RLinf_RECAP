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

"""Checkpoint inspection and key conversion for StarVLA PI0.5 exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, TypeVar

TensorT = TypeVar("TensorT")

_STARVLA_TO_OPENPI_PREFIXES = (
    ("vlm.model.model.", "paligemma_with_expert.paligemma.model."),
    ("vlm.model.", "paligemma_with_expert.paligemma."),
    ("action_head.gemma_expert.", "paligemma_with_expert.gemma_expert."),
    ("action_head.action_in_proj.", "action_in_proj."),
    ("action_head.action_out_proj.", "action_out_proj."),
    ("action_head.state_proj.", "state_proj."),
    ("action_head.action_time_mlp_in.", "action_time_mlp_in."),
    ("action_head.action_time_mlp_out.", "action_time_mlp_out."),
    ("action_head.time_mlp_in.", "time_mlp_in."),
    ("action_head.time_mlp_out.", "time_mlp_out."),
)


def resolve_pi05_checkpoint(path: str | Path, *, variant: str = "fp32") -> Path:
    """Resolve a PI0.5 safetensors file from native or StarVLA layouts."""

    checkpoint = Path(path).expanduser().resolve()
    if checkpoint.is_file():
        return checkpoint
    candidates = (
        checkpoint / "model.safetensors",
        checkpoint / variant / "model.safetensors",
        checkpoint / "fp32" / "model.safetensors",
        checkpoint / "bfloat16" / "model.safetensors",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No PI0.5 model.safetensors found under {checkpoint}; checked {candidates}"
    )


def convert_starvla_pi05_key_to_openpi(key: str) -> str:
    """Convert one StarVLA PI0.5 tensor key back to OpenPI naming."""

    clean_key = str(key)
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "module.", "_orig_mod."):
            if clean_key.startswith(prefix):
                clean_key = clean_key[len(prefix) :]
                changed = True
    for source, target in _STARVLA_TO_OPENPI_PREFIXES:
        if clean_key.startswith(source):
            return target + clean_key[len(source) :]
    raise ValueError(f"Unsupported StarVLA PI0.5 checkpoint key: {key}")


def convert_starvla_pi05_state_dict(
    state_dict: Mapping[str, TensorT],
) -> dict[str, TensorT]:
    """Convert a complete StarVLA PI0.5 state dict without copying tensors."""

    converted: dict[str, TensorT] = {}
    for key, tensor in state_dict.items():
        converted_key = convert_starvla_pi05_key_to_openpi(key)
        if converted_key in converted:
            raise ValueError(f"Duplicate OpenPI key after conversion: {converted_key}")
        converted[converted_key] = tensor
    return converted


def load_pi05_state_dict(
    path: str | Path,
    *,
    checkpoint_format: str = "auto",
    variant: str = "fp32",
) -> dict[str, Any]:
    """Load a native or StarVLA PI0.5 checkpoint with native OpenPI keys.

    Args:
        path: Safetensors file or checkpoint directory.
        checkpoint_format: ``native``, ``starvla_pi05``, or ``auto``.
        variant: Preferred StarVLA precision subdirectory.

    Returns:
        CPU state dict whose keys follow native OpenPI naming.
    """

    try:
        from safetensors.torch import load_file
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("safetensors is required to load PI0.5 checkpoints") from exc

    allowed_formats = {"auto", "native", "starvla_pi05"}
    if checkpoint_format not in allowed_formats:
        raise ValueError(
            f"checkpoint_format must be one of {sorted(allowed_formats)}, "
            f"got {checkpoint_format!r}"
        )
    checkpoint = resolve_pi05_checkpoint(path, variant=variant)
    state_dict = load_file(str(checkpoint), device="cpu")
    if not state_dict:
        raise ValueError(f"PI0.5 checkpoint contains no tensors: {checkpoint}")
    prefixes = {key.split(".", maxsplit=1)[0] for key in state_dict}
    detected_format = (
        "starvla_pi05" if prefixes.issubset({"vlm", "action_head"}) else "native"
    )
    if checkpoint_format != "auto" and checkpoint_format != detected_format:
        raise ValueError(
            f"PI0.5 checkpoint format mismatch for {checkpoint}: "
            f"configured={checkpoint_format}, detected={detected_format}"
        )
    if detected_format == "starvla_pi05":
        return convert_starvla_pi05_state_dict(state_dict)
    return state_dict


def audit_state_dict_compatibility(
    model_state_dict: Mapping[str, Any],
    checkpoint_state_dict: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare checkpoint keys and tensor shapes without modifying a model."""

    model_keys = set(model_state_dict)
    checkpoint_keys = set(checkpoint_state_dict)
    common_keys = model_keys & checkpoint_keys
    shape_mismatches = []

    def value_shape(value: Any) -> tuple[int, ...]:
        shape = value if isinstance(value, (tuple, list)) else value.shape
        return tuple(int(dimension) for dimension in shape)

    for key in sorted(common_keys):
        model_shape = value_shape(model_state_dict[key])
        checkpoint_shape = value_shape(checkpoint_state_dict[key])
        if model_shape != checkpoint_shape:
            shape_mismatches.append(
                {
                    "key": key,
                    "model_shape": list(model_shape),
                    "checkpoint_shape": list(checkpoint_shape),
                }
            )
    return {
        "model_keys": len(model_keys),
        "checkpoint_keys": len(checkpoint_keys),
        "matched_keys": len(common_keys) - len(shape_mismatches),
        "missing_keys": sorted(model_keys - checkpoint_keys),
        "unexpected_keys": sorted(checkpoint_keys - model_keys),
        "shape_mismatches": shape_mismatches,
    }


def require_state_dict_compatibility(report: Mapping[str, Any]) -> None:
    """Raise when a state-dict compatibility report is not an exact match."""

    failure_fields = ("missing_keys", "unexpected_keys", "shape_mismatches")
    failures = {field: report[field] for field in failure_fields if report.get(field)}
    if failures:
        raise RuntimeError(
            f"PI0.5 checkpoint is incompatible with RLinf OpenPI: {failures}"
        )


def pi05_checkpoint_shapes(
    path: str | Path,
    *,
    checkpoint_format: str = "auto",
    variant: str = "fp32",
) -> dict[str, tuple[int, ...]]:
    """Read native OpenPI key/shape pairs without materializing tensors."""

    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError(
            "safetensors is required to inspect PI0.5 checkpoints"
        ) from exc

    allowed_formats = {"auto", "native", "starvla_pi05"}
    if checkpoint_format not in allowed_formats:
        raise ValueError(
            f"checkpoint_format must be one of {sorted(allowed_formats)}, "
            f"got {checkpoint_format!r}"
        )
    checkpoint = resolve_pi05_checkpoint(path, variant=variant)
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        prefixes = {key.split(".", maxsplit=1)[0] for key in keys}
        detected_format = (
            "starvla_pi05"
            if prefixes.issubset({"vlm", "action_head"})
            else "native"
        )
        if checkpoint_format != "auto" and checkpoint_format != detected_format:
            raise ValueError(
                f"PI0.5 checkpoint format mismatch for {checkpoint}: "
                f"configured={checkpoint_format}, detected={detected_format}"
            )
        shapes = {}
        for key in keys:
            native_key = (
                convert_starvla_pi05_key_to_openpi(key)
                if detected_format == "starvla_pi05"
                else key
            )
            if native_key in shapes:
                raise ValueError(f"Duplicate OpenPI key after conversion: {native_key}")
            shapes[native_key] = tuple(handle.get_slice(key).get_shape())
    return shapes


def inspect_pi05_checkpoint(
    path: str | Path, *, variant: str = "fp32"
) -> dict[str, Any]:
    """Inspect a PI0.5 safetensors header without materializing tensors."""

    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError(
            "safetensors is required to inspect PI0.5 checkpoints"
        ) from exc

    checkpoint = resolve_pi05_checkpoint(path, variant=variant)
    with safe_open(str(checkpoint), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        metadata = handle.metadata()
    prefix_counts: dict[str, int] = {}
    for key in keys:
        prefix = key.split(".", maxsplit=1)[0]
        prefix_counts[prefix] = prefix_counts.get(prefix, 0) + 1
    is_starvla = set(prefix_counts).issubset({"vlm", "action_head"})
    conversion_errors = []
    if is_starvla:
        for key in keys:
            try:
                convert_starvla_pi05_key_to_openpi(key)
            except ValueError as exc:
                conversion_errors.append(str(exc))
    return {
        "path": str(checkpoint),
        "size_bytes": checkpoint.stat().st_size,
        "tensor_count": len(keys),
        "prefix_counts": dict(sorted(prefix_counts.items())),
        "metadata": metadata,
        "format": "starvla_pi05" if is_starvla else "openpi_or_unknown",
        "conversion_errors": conversion_errors,
    }
