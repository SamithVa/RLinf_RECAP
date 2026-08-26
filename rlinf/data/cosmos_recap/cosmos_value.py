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

"""Frozen Cosmos Policy value inference for the isolated Cosmos runtime.

Cosmos Policy and the OpenPI/OPD stack require incompatible Torch and
Transformers versions.  This module therefore has no eager Cosmos or Torch
imports: it can be inspected and unit-tested from the main RLinf environment,
while :class:`CosmosValueAdapter` is loaded inside the dedicated Cosmos Python
interpreter.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

COSMOS_LIBERO_ACTION_SHAPE = (16, 7)
COSMOS_LIBERO_FUTURE_VISUAL_SHAPE = (16, 2, 28, 28)
COSMOS_LIBERO_PROPRIO_SHAPE = (9,)
COSMOS_TOKENIZER_URI = (
    "hf://nvidia/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth"
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CosmosValuePaths:
    """Resolved local files required by frozen Cosmos LIBERO inference."""

    policy_checkpoint: Path
    dataset_statistics: Path
    text_embeddings: Path
    tokenizer_checkpoint: Path

    @classmethod
    def from_local_assets(
        cls,
        policy_dir: str | Path,
        base_model_dir: str | Path,
    ) -> "CosmosValuePaths":
        """Resolve the released local Cosmos Policy and tokenizer assets.

        Args:
            policy_dir: Local ``Cosmos-Policy-LIBERO-Predict2-2B`` directory.
            base_model_dir: Local ``Cosmos-Predict2-2B-Video2World`` directory.

        Returns:
            Validated, absolute asset paths.
        """

        policy_root = Path(policy_dir).expanduser().resolve()
        base_root = Path(base_model_dir).expanduser().resolve()
        paths = cls(
            policy_checkpoint=(policy_root / "Cosmos-Policy-LIBERO-Predict2-2B.pt"),
            dataset_statistics=policy_root / "libero_dataset_statistics.json",
            text_embeddings=policy_root / "libero_t5_embeddings.pkl",
            tokenizer_checkpoint=base_root / "tokenizer" / "tokenizer.pth",
        )
        paths.validate()
        return paths

    def validate(self) -> None:
        """Require every asset to be a non-empty local file."""

        for name, raw_path in asdict(self).items():
            path = Path(raw_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Cosmos {name} is missing: {path}")
            if path.stat().st_size <= 0:
                raise ValueError(f"Cosmos {name} is empty: {path}")

    def to_dict(self) -> dict[str, str]:
        """Return JSON-serializable absolute paths."""

        return {
            name: str(Path(path).expanduser().absolute())
            for name, path in asdict(self).items()
        }


@dataclass(frozen=True)
class CosmosValuePrediction:
    """Validated result of one frozen Cosmos LIBERO joint prediction."""

    raw_value: float
    value: float
    actions: np.ndarray
    future_visual_latent: np.ndarray | None
    seed: int


@dataclass(frozen=True)
class CosmosWorldPilotPrediction:
    """Paired World Pilot output without a decoded or transported value."""

    actions: np.ndarray
    future_visual_latent: np.ndarray
    seed: int


def validate_cosmos_value_inputs(
    primary_image: np.ndarray,
    wrist_image: np.ndarray,
    proprio: np.ndarray,
    task_description: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Validate and canonicalize one Cosmos LIBERO observation.

    Args:
        primary_image: Third-person RGB image as ``uint8`` HWC.
        wrist_image: Wrist-camera RGB image as ``uint8`` HWC.
        proprio: Cosmos state ``[gripper2, xyz, quat_xyzw]``.
        task_description: Exact LIBERO language instruction.

    Returns:
        Contiguous image/state arrays and stripped task text.
    """

    images = []
    for name, image in (
        ("primary_image", primary_image),
        ("wrist_image", wrist_image),
    ):
        array = np.asarray(image)
        if array.ndim != 3 or array.shape[2] != 3:
            raise ValueError(
                f"{name} must have HWC RGB shape [H, W, 3], got {array.shape}"
            )
        if array.dtype != np.uint8:
            raise TypeError(f"{name} must use uint8 pixels, got {array.dtype}")
        images.append(np.ascontiguousarray(array))

    state = np.asarray(proprio, dtype=np.float32)
    if state.shape != COSMOS_LIBERO_PROPRIO_SHAPE:
        raise ValueError(
            "Cosmos LIBERO proprio must have shape "
            f"{COSMOS_LIBERO_PROPRIO_SHAPE}, got {state.shape}"
        )
    if not np.isfinite(state).all():
        raise ValueError("Cosmos LIBERO proprio contains non-finite values")

    task = str(task_description).strip()
    if not task:
        raise ValueError("Cosmos task_description must be non-empty")
    return images[0], images[1], np.ascontiguousarray(state), task


def validate_cosmos_value_batch(
    primary_images: np.ndarray,
    wrist_images: np.ndarray,
    proprios: np.ndarray,
    task_descriptions: list[str] | tuple[str, ...],
    seeds: np.ndarray | list[int] | tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    """Validate a homogeneous batch transported to a Cosmos value worker.

    Args:
        primary_images: Batched third-person RGB images as ``uint8`` BHWC.
        wrist_images: Batched wrist RGB images as ``uint8`` BHWC.
        proprios: Batched Cosmos 9-D states.
        task_descriptions: One task instruction per observation.
        seeds: One deterministic diffusion seed per observation.

    Returns:
        Contiguous arrays, canonical task strings, and ``int64`` seeds.
    """

    primary_batch = np.asarray(primary_images)
    wrist_batch = np.asarray(wrist_images)
    state_batch = np.asarray(proprios, dtype=np.float32)
    if primary_batch.ndim != 4 or primary_batch.shape[-1] != 3:
        raise ValueError(
            "primary_images must have BHWC RGB shape [B, H, W, 3], got "
            f"{primary_batch.shape}"
        )
    if wrist_batch.ndim != 4 or wrist_batch.shape[-1] != 3:
        raise ValueError(
            "wrist_images must have BHWC RGB shape [B, H, W, 3], got "
            f"{wrist_batch.shape}"
        )
    batch_size = int(primary_batch.shape[0])
    if batch_size < 1:
        raise ValueError("Cosmos value batch must contain at least one sample")
    if wrist_batch.shape[0] != batch_size:
        raise ValueError("primary_images and wrist_images batch sizes differ")
    if state_batch.shape != (batch_size, *COSMOS_LIBERO_PROPRIO_SHAPE):
        raise ValueError(
            f"proprios must have shape {(batch_size, 9)}, got {state_batch.shape}"
        )
    tasks = tuple(str(task).strip() for task in task_descriptions)
    if len(tasks) != batch_size:
        raise ValueError(
            f"Expected {batch_size} task descriptions, received {len(tasks)}"
        )
    seed_batch = np.asarray(seeds, dtype=np.int64)
    if seed_batch.shape != (batch_size,):
        raise ValueError(
            f"seeds must have shape {(batch_size,)}, got {seed_batch.shape}"
        )
    for index in range(batch_size):
        validate_cosmos_value_inputs(
            primary_batch[index],
            wrist_batch[index],
            state_batch[index],
            tasks[index],
        )
        seed = int(seed_batch[index])
        if not 0 <= seed < 2**32:
            raise ValueError(f"seed[{index}] must be in [0, 2**32), got {seed}")
    return (
        np.ascontiguousarray(primary_batch),
        np.ascontiguousarray(wrist_batch),
        np.ascontiguousarray(state_batch),
        tasks,
        np.ascontiguousarray(seed_batch),
    )


class CosmosValueAdapter:
    """Load frozen Cosmos Policy and return its joint value/visual prediction.

    The upstream Cosmos LIBERO helper uses ``.cuda()`` internally, so the
    desired physical GPU must be selected with ``CUDA_VISIBLE_DEVICES`` before
    this process starts. The adapter then uses logical CUDA device zero.
    """

    def __init__(
        self,
        paths: CosmosValuePaths,
        *,
        num_denoising_steps: int = 5,
        deterministic_tokenizer: bool = True,
    ) -> None:
        """Initialize an unloaded adapter.

        Args:
            paths: Validated local checkpoint, statistics, embeddings, and VAE.
            num_denoising_steps: Joint Cosmos diffusion steps per prediction.
            deterministic_tokenizer: Enable the fork's deterministic VAE encode
                mode. This must only be used for inference.
        """

        paths.validate()
        if num_denoising_steps < 1:
            raise ValueError("num_denoising_steps must be positive")
        self.paths = paths
        self.num_denoising_steps = int(num_denoising_steps)
        self.deterministic_tokenizer = bool(deterministic_tokenizer)
        self.config: Any | None = None
        self.model: Any | None = None
        self.dataset_statistics: dict[str, np.ndarray] | None = None
        self.load_seconds: float | None = None
        self.parameter_count: int | None = None
        self.available_tasks: frozenset[str] = frozenset()
        self._get_action: Any | None = None
        self._extract_value: Any | None = None

    @property
    def is_loaded(self) -> bool:
        """Return whether the checkpoint and inference helpers are ready."""

        return self.model is not None

    def load(self) -> None:
        """Load all local assets into the current CUDA process exactly once."""

        if self.is_loaded:
            return
        self.paths.validate()
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        if self.deterministic_tokenizer:
            os.environ["DETERMINISTIC"] = "true"

        try:
            import torch
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise ImportError(
                "Torch is required in the isolated Cosmos environment"
            ) from exc
        if not torch.cuda.is_available():
            raise RuntimeError("Cosmos value inference requires a CUDA GPU")

        # RLinf registers a binary ``subtract`` resolver at package import,
        # while Cosmos registers a variadic resolver with the same semantics
        # during its own import. Cosmos does not request replacement, so clear
        # only that overlapping name inside this dedicated inference process.
        # The Cosmos replacement remains compatible with RLinf's two-argument
        # expressions and avoids changing either framework's source defaults.
        from omegaconf import OmegaConf

        if OmegaConf.has_resolver("subtract"):
            OmegaConf.clear_resolver("subtract")

        try:
            from cosmos_policy._src.imaginaire.utils import checkpoint_db
            from cosmos_policy.experiments.robot import cosmos_utils
            from cosmos_policy.tokenizers import wan2pt1 as wan2pt1_tokenizer
        except ImportError as exc:  # pragma: no cover - runtime dependency
            raise ImportError(
                "cosmos-policy is unavailable; run this adapter with the "
                "dedicated Cosmos interpreter"
            ) from exc

        # Keep Hugging Face snapshot filenames: Cosmos selects the loader from
        # the .pt/.pth suffix, which is absent from extensionless blob targets.
        checkpoint = str(self.paths.policy_checkpoint.absolute())
        tokenizer = str(self.paths.tokenizer_checkpoint.absolute())
        config = SimpleNamespace(
            config="cosmos_predict2_2b_480p_libero__inference_only",
            config_file="cosmos_policy/config/config.py",
            ckpt_path=checkpoint,
            suite="libero",
            use_wrist_image=True,
            num_wrist_images=1,
            use_third_person_image=True,
            num_third_person_images=1,
            use_proprio=True,
            normalize_proprio=True,
            chunk_size=COSMOS_LIBERO_ACTION_SHAPE[0],
            unnormalize_actions=False,
            use_variance_scale=False,
            trained_with_image_aug=True,
            use_jpeg_compression=False,
            mask_current_state_action_for_value_prediction=False,
        )

        cosmos_utils.init_t5_text_embeddings_cache(
            str(self.paths.text_embeddings.resolve())
        )
        available_tasks = frozenset(cosmos_utils.t5_text_embeddings_cache)
        if not available_tasks:
            raise RuntimeError("Local Cosmos T5 embedding cache contains no tasks")

        original_get_checkpoint_path = checkpoint_db.get_checkpoint_path
        original_resolve_checkpoint_path = wan2pt1_tokenizer.resolve_checkpoint_path

        def resolve_registered_checkpoint(uri: str) -> str:
            if uri.startswith("hf://"):
                return uri
            return original_get_checkpoint_path(uri)

        def resolve_tokenizer_locally(
            uri: str,
            cache_dir: str | None = None,
        ) -> str:
            if uri == COSMOS_TOKENIZER_URI:
                return tokenizer
            if uri.startswith("hf://"):
                raise RuntimeError(
                    "Cosmos attempted an undeclared network asset lookup while "
                    f"offline: {uri}"
                )
            return original_resolve_checkpoint_path(uri, cache_dir=cache_dir)

        checkpoint_db.get_checkpoint_path = resolve_registered_checkpoint
        wan2pt1_tokenizer.resolve_checkpoint_path = resolve_tokenizer_locally
        load_started = time.perf_counter()
        try:
            model, _ = cosmos_utils.get_model(config)
            torch.cuda.synchronize()
        finally:
            checkpoint_db.get_checkpoint_path = original_get_checkpoint_path
            wan2pt1_tokenizer.resolve_checkpoint_path = original_resolve_checkpoint_path

        if int(model.config.state_t) != 9:
            raise RuntimeError(
                f"Expected Cosmos LIBERO state_t=9, got {model.config.state_t}"
            )
        if int(model.config.min_num_conditional_frames) != 4:
            raise RuntimeError(
                "Expected four Cosmos LIBERO conditional frames, got "
                f"{model.config.min_num_conditional_frames}"
            )
        dataset_statistics = cosmos_utils.load_dataset_stats(
            str(self.paths.dataset_statistics.resolve())
        )
        expected_statistics = {
            "actions_min": (7,),
            "actions_max": (7,),
            "proprio_min": (9,),
            "proprio_max": (9,),
        }
        for name, expected_shape in expected_statistics.items():
            if name not in dataset_statistics:
                raise RuntimeError(f"Cosmos dataset statistics omit {name!r}")
            if dataset_statistics[name].shape != expected_shape:
                raise RuntimeError(
                    f"Cosmos statistic {name!r} has shape "
                    f"{dataset_statistics[name].shape}, expected {expected_shape}"
                )

        self.config = config
        self.model = model
        self.dataset_statistics = dataset_statistics
        self.available_tasks = available_tasks
        self._get_action = cosmos_utils.get_action
        self._extract_value = cosmos_utils.extract_value_from_latent_sequence
        self.load_seconds = time.perf_counter() - load_started
        self.parameter_count = sum(
            parameter.numel() for parameter in model.parameters()
        )
        logger.info(
            "Loaded frozen Cosmos LIBERO value model with %d parameters in %.2fs",
            self.parameter_count,
            self.load_seconds,
        )

    def predict(
        self,
        *,
        primary_image: np.ndarray,
        wrist_image: np.ndarray,
        proprio: np.ndarray,
        task_description: str,
        seed: int,
        include_future_visual_latent: bool = True,
    ) -> CosmosValuePrediction:
        """Run one joint Cosmos sample and extract its frozen value estimate.

        Args:
            primary_image: Third-person RGB image as ``uint8`` HWC.
            wrist_image: Wrist-camera RGB image as ``uint8`` HWC.
            proprio: Cosmos state ``[gripper2, xyz, quat_xyzw]``.
            task_description: Exact task present in the local T5 cache.
            seed: Deterministic diffusion seed.
            include_future_visual_latent: Return future wrist and primary latent
                frames for later RECAP conditioning.

        Returns:
            Validated action, raw/normalized value, and optional visual latent.
        """

        if not self.is_loaded:
            raise RuntimeError("Call CosmosValueAdapter.load() before predict()")
        primary, wrist, state, task = validate_cosmos_value_inputs(
            primary_image,
            wrist_image,
            proprio,
            task_description,
        )
        if task not in self.available_tasks:
            raise ValueError(
                "Task is absent from the local Cosmos T5 cache; refusing an "
                f"offline text-encoder lookup: {task!r}"
            )
        if not 0 <= int(seed) < 2**32:
            raise ValueError(f"seed must be in [0, 2**32), got {seed}")

        import torch

        prediction = self._get_action(
            cfg=self.config,
            model=self.model,
            dataset_stats=self.dataset_statistics,
            obs={
                "primary_image": primary,
                "wrist_image": wrist,
                "proprio": state,
            },
            task_label_or_embedding=task,
            seed=int(seed),
            randomize_seed=False,
            num_denoising_steps_action=self.num_denoising_steps,
            generate_future_state_and_value_in_parallel=False,
            batch_size=1,
        )
        generated = prediction.get("generated_latent")
        if not isinstance(generated, torch.Tensor) or generated.ndim != 5:
            raise RuntimeError("Cosmos did not return a rank-five generated latent")
        expected_prefix = (1, 16, 9)
        if tuple(generated.shape[:3]) != expected_prefix:
            raise RuntimeError(
                f"Cosmos latent begins with {tuple(generated.shape[:3])}, "
                f"expected {expected_prefix}"
            )
        if tuple(generated.shape[3:]) != (28, 28):
            raise RuntimeError(
                f"Cosmos latent spatial shape is {tuple(generated.shape[3:])}, "
                "expected (28, 28)"
            )

        indices = prediction.get("latent_indices", {})
        expected_indices = {
            "action_latent_idx": 4,
            "future_proprio_latent_idx": 5,
            "future_wrist_image_latent_idx": 6,
            "future_image_latent_idx": 7,
            "value_latent_idx": 8,
        }
        for name, expected in expected_indices.items():
            actual = int(indices.get(name, -1))
            if actual != expected:
                raise RuntimeError(
                    f"Cosmos LIBERO latent index {name}={actual}, expected {expected}"
                )

        value_index = torch.full(
            (1,),
            expected_indices["value_latent_idx"],
            dtype=torch.int64,
            device=generated.device,
        )
        raw_tensor = self._extract_value(generated, value_index)[0].float()
        raw_value = float(raw_tensor.cpu())
        value = float(torch.clamp((raw_tensor + 1.0) / 2.0, 0.0, 1.0).cpu())
        actions = np.asarray(prediction.get("actions"), dtype=np.float32)
        if actions.shape != COSMOS_LIBERO_ACTION_SHAPE:
            raise RuntimeError(
                f"Cosmos actions have shape {actions.shape}, "
                f"expected {COSMOS_LIBERO_ACTION_SHAPE}"
            )

        future_visual_latent = None
        if include_future_visual_latent:
            visual_indices = [
                expected_indices["future_wrist_image_latent_idx"],
                expected_indices["future_image_latent_idx"],
            ]
            future_visual_latent = generated[0, :, visual_indices].float().cpu().numpy()
            if future_visual_latent.shape != COSMOS_LIBERO_FUTURE_VISUAL_SHAPE:
                raise RuntimeError(
                    "Cosmos future visual latent has shape "
                    f"{future_visual_latent.shape}, expected "
                    f"{COSMOS_LIBERO_FUTURE_VISUAL_SHAPE}"
                )

        if not np.isfinite(raw_value) or not np.isfinite(value):
            raise RuntimeError("Cosmos produced a non-finite value")
        if not np.isfinite(actions).all():
            raise RuntimeError("Cosmos produced non-finite actions")
        if (
            future_visual_latent is not None
            and not np.isfinite(future_visual_latent).all()
        ):
            raise RuntimeError("Cosmos produced a non-finite future visual latent")
        if not 0.0 <= value <= 1.0:
            raise RuntimeError(f"Normalized Cosmos value is outside [0, 1]: {value}")

        return CosmosValuePrediction(
            raw_value=raw_value,
            value=value,
            actions=np.ascontiguousarray(actions),
            future_visual_latent=(
                np.ascontiguousarray(future_visual_latent)
                if future_visual_latent is not None
                else None
            ),
            seed=int(seed),
        )

    def predict_world_pilot(
        self,
        *,
        primary_image: np.ndarray,
        wrist_image: np.ndarray,
        proprio: np.ndarray,
        task_description: str,
        seed: int,
    ) -> CosmosWorldPilotPrediction:
        """Run one WAM sample and return only its paired latent/action output.

        This path deliberately does not call ``extract_value_from_latent_sequence``
        and does not construct a scalar value.  The Cosmos model still emits its
        joint latent internally, but the value channel is neither decoded by the
        adapter nor included in the IPC response/cache contract.
        """

        if not self.is_loaded:
            raise RuntimeError(
                "Call CosmosValueAdapter.load() before predict_world_pilot()"
            )
        primary, wrist, state, task = validate_cosmos_value_inputs(
            primary_image,
            wrist_image,
            proprio,
            task_description,
        )
        if task not in self.available_tasks:
            raise ValueError(
                "Task is absent from the local Cosmos T5 cache; refusing an "
                f"offline text-encoder lookup: {task!r}"
            )
        if not 0 <= int(seed) < 2**32:
            raise ValueError(f"seed must be in [0, 2**32), got {seed}")

        import torch

        prediction = self._get_action(
            cfg=self.config,
            model=self.model,
            dataset_stats=self.dataset_statistics,
            obs={
                "primary_image": primary,
                "wrist_image": wrist,
                "proprio": state,
            },
            task_label_or_embedding=task,
            seed=int(seed),
            randomize_seed=False,
            num_denoising_steps_action=self.num_denoising_steps,
            generate_future_state_and_value_in_parallel=False,
            batch_size=1,
        )
        generated = prediction.get("generated_latent")
        if not isinstance(generated, torch.Tensor) or tuple(generated.shape) != (
            1,
            16,
            9,
            28,
            28,
        ):
            actual = (
                tuple(generated.shape) if isinstance(generated, torch.Tensor) else None
            )
            raise RuntimeError(
                f"Cosmos World Pilot latent has shape {actual}; expected (1,16,9,28,28)"
            )
        indices = prediction.get("latent_indices", {})
        expected_indices = {
            "action_latent_idx": 4,
            "future_wrist_image_latent_idx": 6,
            "future_image_latent_idx": 7,
        }
        for name, expected in expected_indices.items():
            if int(indices.get(name, -1)) != expected:
                raise RuntimeError(
                    f"Cosmos LIBERO latent index {name}={indices.get(name)!r}; "
                    f"expected {expected}"
                )
        actions = np.asarray(prediction.get("actions"), dtype=np.float32)
        if actions.shape != COSMOS_LIBERO_ACTION_SHAPE:
            raise RuntimeError(
                f"Cosmos actions have shape {actions.shape}; expected {COSMOS_LIBERO_ACTION_SHAPE}"
            )
        latent = generated[0, :, [6, 7]].float().cpu().numpy()
        if latent.shape != COSMOS_LIBERO_FUTURE_VISUAL_SHAPE:
            raise RuntimeError(
                f"Cosmos future visual latent has shape {latent.shape}; "
                f"expected {COSMOS_LIBERO_FUTURE_VISUAL_SHAPE}"
            )
        if not np.isfinite(actions).all() or not np.isfinite(latent).all():
            raise RuntimeError("Cosmos World Pilot output contains non-finite values")
        return CosmosWorldPilotPrediction(
            actions=np.ascontiguousarray(actions),
            future_visual_latent=np.ascontiguousarray(latent),
            seed=int(seed),
        )

    def close(self) -> None:
        """Release model references and return cached CUDA blocks to PyTorch."""

        self.config = None
        self.model = None
        self.dataset_statistics = None
        self.available_tasks = frozenset()
        self._get_action = None
        self._extract_value = None
        try:
            import torch
        except ImportError:  # pragma: no cover - runtime dependency
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


__all__ = [
    "COSMOS_LIBERO_ACTION_SHAPE",
    "COSMOS_LIBERO_FUTURE_VISUAL_SHAPE",
    "COSMOS_LIBERO_PROPRIO_SHAPE",
    "CosmosValueAdapter",
    "CosmosValuePaths",
    "CosmosValuePrediction",
    "CosmosWorldPilotPrediction",
    "validate_cosmos_value_batch",
    "validate_cosmos_value_inputs",
]
