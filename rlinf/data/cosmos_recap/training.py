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

"""Frame-aligned Cosmos rollout dataset for RLinf RECAP/CFG training."""

from __future__ import annotations

import bisect
import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import normalize_task_description
from .libero import (
    openpi_actions_from_cosmos_rollout,
    openpi_images_from_cosmos_rollout,
    openpi_state_from_cosmos_proprio,
)
from .rollouts import (
    COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS,
    CosmosRolloutEpisode,
    cosmos_advantage_sidecar_path,
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    decode_cosmos_rollout_jpeg,
    read_cosmos_rollout_episodes,
    validate_cosmos_rollout_cache,
)


@dataclass(frozen=True)
class CosmosReCapTrainingEpisode:
    """One validated source/cache/advantage triple."""

    source: CosmosRolloutEpisode
    cache_path: Path
    advantage_path: Path
    split: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_outcomes(outcome: str) -> set[bool] | None:
    if outcome == "all":
        return None
    if outcome == "success":
        return {True}
    if outcome == "failure":
        return {False}
    raise ValueError(f"outcome must be all/success/failure, got {outcome!r}")


class CosmosReCapRolloutDataset:
    """Read raw LIBERO rollouts with frozen Cosmos and RECAP annotations.

    The dataset returns the raw key contract consumed by RLinf's existing
    OpenPI LIBERO transforms. It never runs Cosmos inference in DataLoader
    workers; future latents, values, and advantages must already be complete.
    ``cosmos_value_override=0.5`` reproduces StarVLA's Cosmos-only neutral
    value ablation while retaining the future visual latents.
    """

    def __init__(
        self,
        *,
        source_dir: str | Path,
        cache_dir: str | Path,
        advantage_dir: str | Path,
        advantage_tag: str,
        action_horizon: int,
        suite: str = "libero_10",
        outcome: str = "all",
        episode_split: str = "train",
        task_ids: list[int] | tuple[int, ...] | None = None,
        episode_ids: list[int] | tuple[int, ...] | None = None,
        source_names: list[str] | tuple[str, ...] | None = None,
        task_description: str | None = None,
        include_cosmos: bool = True,
        cosmos_value_override: float | None = None,
        verify_cache_sha256: bool = True,
        max_open_files: int = 8,
        max_episodes: int = 0,
    ) -> None:
        self.source_dir = Path(source_dir).expanduser().resolve()
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.advantage_dir = Path(advantage_dir).expanduser().resolve()
        self.advantage_tag = str(advantage_tag)
        self.action_horizon = int(action_horizon)
        self.suite = str(suite)
        self.outcome = str(outcome)
        self.episode_split = str(episode_split)
        self.task_description = (
            normalize_task_description(task_description)
            if task_description is not None
            else None
        )
        self.include_cosmos = bool(include_cosmos)
        self.cosmos_value_override = (
            None if cosmos_value_override is None else float(cosmos_value_override)
        )
        self.verify_cache_sha256 = bool(verify_cache_sha256)
        self.max_open_files = int(max_open_files)
        self._open_files: OrderedDict[Path, Any] = OrderedDict()

        if not self.advantage_tag or "/" in self.advantage_tag:
            raise ValueError("advantage_tag must be a non-empty path component")
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if self.episode_split not in {"all", "train", "validation"}:
            raise ValueError(
                "episode_split must be all/train/validation, "
                f"got {self.episode_split!r}"
            )
        if self.max_open_files < 1:
            raise ValueError("max_open_files must be positive")
        if max_episodes < 0:
            raise ValueError("max_episodes must be non-negative")
        if self.cosmos_value_override is not None:
            if not self.include_cosmos:
                raise ValueError("cosmos_value_override requires include_cosmos=true")
            if not 0.0 <= self.cosmos_value_override <= 1.0:
                raise ValueError("cosmos_value_override must be between 0 and 1")

        self.dataset_fingerprint = cosmos_rollout_fingerprint(self.source_dir)
        selected = read_cosmos_rollout_episodes(
            self.source_dir,
            suites={self.suite},
            task_ids=set(task_ids) if task_ids else None,
            episode_ids=set(episode_ids) if episode_ids else None,
            outcomes=_normalize_outcomes(self.outcome),
            source_names=set(source_names) if source_names else None,
        )
        if self.task_description is not None:
            # Filter before cache/sidecar validation.  A suite contains many
            # tasks, and validating every HDF5 artifact before applying the
            # task description needlessly scans unrelated data and can exhaust
            # memory on a shared training host.
            selected = [
                episode
                for episode in selected
                if normalize_task_description(episode.task_description)
                == self.task_description
            ]
        self.episodes = self._validate_episodes(selected)
        if max_episodes:
            self.episodes = self.episodes[:max_episodes]
        if not self.episodes:
            raise RuntimeError("No complete Cosmos RECAP training episodes matched")
        self._cumulative_frames = np.cumsum(
            [episode.source.num_frames for episode in self.episodes],
            dtype=np.int64,
        )

    @staticmethod
    def _import_h5py():
        try:
            import h5py
        except ImportError as exc:  # pragma: no cover - explicit runtime dependency
            raise ImportError("h5py is required for Cosmos RECAP training") from exc
        return h5py

    def _validate_episodes(
        self,
        episodes: list[CosmosRolloutEpisode],
    ) -> list[CosmosReCapTrainingEpisode]:
        h5py = self._import_h5py()
        validated = []
        for episode in episodes:
            cache_path = cosmos_rollout_cache_path(self.cache_dir, episode.path)
            if not cache_path.is_file():
                raise FileNotFoundError(
                    f"Complete Cosmos cache is missing: {cache_path}"
                )
            validate_cosmos_rollout_cache(
                cache_path,
                episode=episode,
                dataset_fingerprint=self.dataset_fingerprint,
            )
            advantage_path = cosmos_advantage_sidecar_path(
                self.advantage_dir,
                self.advantage_tag,
                episode.path,
            )
            if not advantage_path.is_file():
                raise FileNotFoundError(
                    f"RECAP advantage sidecar is missing: {advantage_path}"
                )
            with h5py.File(advantage_path, "r") as sidecar:
                schema = str(sidecar.attrs.get("schema_version", ""))
                if schema not in COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS:
                    raise ValueError(
                        f"Unsupported advantage schema {schema!r}: {advantage_path}"
                    )
                expected_attrs = {
                    "dataset_fingerprint": self.dataset_fingerprint,
                    "source_episode": episode.path.name,
                    "suite": episode.suite,
                    "task_id": episode.task_id,
                    "episode_id": episode.episode_id,
                    "success": episode.success,
                    "task_description": episode.task_description,
                }
                for name, expected in expected_attrs.items():
                    actual = sidecar.attrs.get(name)
                    if actual != expected:
                        raise ValueError(
                            f"Advantage identity mismatch: {name}={actual!r}, "
                            f"expected {expected!r}: {advantage_path}"
                        )
                split = str(sidecar.attrs.get("split", ""))
                if split not in {"train", "validation"}:
                    raise ValueError(
                        f"Invalid advantage split {split!r}: {advantage_path}"
                    )
                if self.episode_split != "all" and split != self.episode_split:
                    continue
                expected_shape = (episode.num_frames,)
                for name in (
                    "advantage",
                    "advantage_continuous",
                    "cosmos_value",
                ):
                    actual_shape = sidecar[name].shape if name in sidecar else None
                    if actual_shape != expected_shape:
                        raise ValueError(
                            f"Advantage {name} has shape {actual_shape}; "
                            f"expected {expected_shape}: {advantage_path}"
                        )
                if self.verify_cache_sha256:
                    expected_sha = str(sidecar.attrs.get("cosmos_cache_sha256", ""))
                    actual_sha = _sha256(cache_path)
                    if actual_sha != expected_sha:
                        raise ValueError(
                            "Advantage/cache SHA-256 mismatch: "
                            f"{advantage_path} -> {cache_path}"
                        )
                with h5py.File(cache_path, "r") as cache:
                    cache_values = np.asarray(cache["value"], dtype=np.float32)
                sidecar_values = np.asarray(
                    sidecar["cosmos_value"],
                    dtype=np.float32,
                )
                if not np.array_equal(cache_values, sidecar_values):
                    raise ValueError(
                        f"Advantage values do not match Cosmos cache: {advantage_path}"
                    )
            validated.append(
                CosmosReCapTrainingEpisode(
                    source=episode,
                    cache_path=cache_path,
                    advantage_path=advantage_path,
                    split=split,
                )
            )
        return validated

    def __len__(self) -> int:
        return int(self._cumulative_frames[-1])

    def _resolve_index(
        self,
        index: int,
    ) -> tuple[CosmosReCapTrainingEpisode, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_index = bisect.bisect_right(self._cumulative_frames, index)
        episode_start = (
            0 if episode_index == 0 else int(self._cumulative_frames[episode_index - 1])
        )
        return self.episodes[episode_index], index - episode_start

    def _get_file(self, path: Path):
        handle = self._open_files.pop(path, None)
        if handle is None:
            handle = self._import_h5py().File(path, "r")
        self._open_files[path] = handle
        while len(self._open_files) > self.max_open_files:
            _, old_handle = self._open_files.popitem(last=False)
            old_handle.close()
        return handle

    def _action_chunk(self, source, frame_index: int) -> np.ndarray:
        stop = min(frame_index + self.action_horizon, source["actions"].shape[0])
        actions = np.asarray(
            source["actions"][frame_index:stop],
            dtype=np.float32,
        )
        if actions.shape[0] < self.action_horizon:
            actions = np.concatenate(
                [
                    actions,
                    np.repeat(
                        actions[-1:],
                        self.action_horizon - actions.shape[0],
                        axis=0,
                    ),
                ],
                axis=0,
            )
        # Convert before OpenPI's Normalize transform.  The inherited
        # few-shot statistics describe a binary ``1=open, 0=closed`` gripper,
        # whereas the Cosmos rollout stores physical ``-1=open, +1=closed``
        # commands.
        return openpi_actions_from_cosmos_rollout(actions)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._resolve_index(index)
        source = self._get_file(episode.source.path)
        sidecar = self._get_file(episode.advantage_path)
        state = openpi_state_from_cosmos_proprio(
            np.asarray(source["proprio"][frame_index], dtype=np.float32)
        )
        primary, wrist = openpi_images_from_cosmos_rollout(
            decode_cosmos_rollout_jpeg(source["primary_images_jpeg"][frame_index]),
            decode_cosmos_rollout_jpeg(source["wrist_images_jpeg"][frame_index]),
        )
        sample: dict[str, Any] = {
            "image": primary,
            "wrist_image": wrist,
            "state": state,
            "actions": self._action_chunk(source, frame_index),
            "prompt": episode.source.task_description,
            "advantage": bool(sidecar["advantage"][frame_index]),
            "advantage_continuous": np.float32(
                sidecar["advantage_continuous"][frame_index]
            ),
        }
        if self.include_cosmos:
            cache = self._get_file(episode.cache_path)
            sample["cosmos_future_latent"] = np.asarray(
                cache["future_visual_latent"][frame_index],
                dtype=np.float16,
            )
            value = (
                cache["value"][frame_index]
                if self.cosmos_value_override is None
                else self.cosmos_value_override
            )
            sample["cosmos_value"] = np.float32(value)
        return sample

    def close(self) -> None:
        """Close all process-local HDF5 handles."""

        for handle in self._open_files.values():
            handle.close()
        self._open_files.clear()

    def __getstate__(self):
        self.close()
        state = self.__dict__.copy()
        state["_open_files"] = OrderedDict()
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class PreserveCosmosReCapFieldsDataset:
    """Apply OpenPI transforms while retaining RECAP/Cosmos annotations."""

    def __init__(self, dataset: Any, transforms: list[Any], *, include_cosmos: bool):
        self._dataset = dataset
        self._transforms = tuple(transforms)
        self._include_cosmos = bool(include_cosmos)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._dataset[index]
        preserved = {
            "advantage": sample["advantage"],
            "advantage_continuous": sample["advantage_continuous"],
            # TokenizePrompt consumes ``prompt``.  Keep the original text for
            # the native model's positive RECAP suffix and evaluation logs.
            "prompt": sample["prompt"],
        }
        if self._include_cosmos:
            preserved["cosmos_future_latent"] = sample["cosmos_future_latent"]
            preserved["cosmos_value"] = sample["cosmos_value"]
        transformed = sample
        for transform in self._transforms:
            transformed = transform(transformed)
        transformed.update(preserved)
        return transformed


class CosmosReCapDataLoaderImpl:
    """OpenPI-style loader that keeps RECAP/Cosmos fields beside Observation."""

    def __init__(self, data_config: Any, torch_loader: Any) -> None:
        self._data_config = data_config
        self._torch_loader = torch_loader

    def data_config(self) -> Any:
        return self._data_config

    @property
    def torch_loader(self) -> Any:
        return self._torch_loader

    @property
    def dataset(self) -> Any:
        return self._torch_loader.dataset

    def __len__(self) -> int:
        return len(self._torch_loader)

    def set_epoch(self, epoch: int) -> None:
        sampler = getattr(self._torch_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    def __iter__(self):
        from openpi.models import model as openpi_model

        for batch in self._torch_loader:
            # Observation.from_dict intentionally ignores the sidecar keys;
            # they remain available to the OpenPI subclass in ``extras``.
            observation = openpi_model.Observation.from_dict(batch)
            extras = {
                key: batch[key]
                for key in (
                    "advantage",
                    "advantage_continuous",
                    "cosmos_future_latent",
                    "cosmos_value",
                    "prompt",
                )
                if key in batch
            }
            yield observation, batch["actions"], extras


def build_openpi_cosmos_recap_dataloader(
    cfg: Any,
    *,
    world_size: int,
    rank: int,
) -> tuple[CosmosReCapDataLoaderImpl, Any]:
    """Build the task-7 Cosmos/RECAP loader using native OpenPI transforms.

    ``include_cosmos`` is deliberately controlled by the arm configuration so
    the baseline and RECAP-only ablations cannot accidentally consume teacher
    fields.  All four arms still share the exact same source/cache/sidecar
    episode selection.
    """

    import openpi.transforms as transforms
    import torch
    from torch.utils.data import DataLoader

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    data_cfg = cfg.data
    arm_cfg = cfg.actor.model.openpi.cosmos_recap
    data_path = data_cfg.cosmos_recap
    include_cosmos = bool(arm_cfg.use_cosmos_tokens)
    config = get_openpi_config(
        cfg.actor.model.openpi.config_name,
        model_path=cfg.actor.model.model_path,
        batch_size=int(cfg.actor.micro_batch_size) * int(world_size),
        data_kwargs=cfg.actor.model.get("openpi_data"),
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    norm_stats = data_config.norm_stats
    if norm_stats is None:
        raise ValueError("Native OpenPI normalization statistics are required")

    base_dataset = CosmosReCapRolloutDataset(
        source_dir=data_path.source_dir,
        cache_dir=data_path.cache_dir,
        advantage_dir=data_path.advantage_dir,
        advantage_tag=data_path.advantage_tag,
        action_horizon=int(config.model.action_horizon),
        suite=str(data_path.get("suite", "libero_10")),
        outcome=str(data_path.get("outcome", "all")),
        episode_split=str(data_path.get("episode_split", "train")),
        task_ids=list(data_path.get("task_ids", [7])),
        episode_ids=(
            list(data_path.get("episode_ids"))
            if data_path.get("episode_ids") is not None
            else None
        ),
        source_names=(
            list(data_path.get("source_names"))
            if data_path.get("source_names") is not None
            else None
        ),
        task_description=data_path.get("task_description"),
        include_cosmos=include_cosmos,
        cosmos_value_override=(
            data_path.get("cosmos_value_override") if include_cosmos else None
        ),
        verify_cache_sha256=bool(data_path.get("verify_cache_sha256", True)),
        max_open_files=int(data_path.get("max_open_files", 8)),
        max_episodes=int(data_path.get("max_episodes", 0)),
    )
    transformed_dataset = PreserveCosmosReCapFieldsDataset(
        base_dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats,
                use_quantiles=data_config.use_quantile_norm,
            ),
            *data_config.model_transforms.inputs,
        ],
        include_cosmos=include_cosmos,
    )

    sampler = None
    local_batch_size = int(cfg.actor.micro_batch_size)
    if torch.distributed.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            transformed_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(cfg.actor.get("seed", 0)),
            drop_last=True,
        )
        local_batch_size = int(cfg.actor.global_batch_size) // int(world_size)
        # The worker's gradient accumulation is based on micro_batch_size;
        # each rank must therefore receive that size, not global_batch_size.
        local_batch_size = int(cfg.actor.micro_batch_size)
    elif not bool(data_cfg.get("shuffle", True)):
        sampler = torch.utils.data.SequentialSampler(transformed_dataset)

    torch_loader = DataLoader(
        transformed_dataset,
        batch_size=local_batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=int(data_cfg.get("num_workers", 0)),
        drop_last=True,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
        persistent_workers=int(data_cfg.get("num_workers", 0)) > 0,
    )
    return CosmosReCapDataLoaderImpl(data_config, torch_loader), data_config


__all__ = [
    "CosmosReCapRolloutDataset",
    "CosmosReCapTrainingEpisode",
    "CosmosReCapDataLoaderImpl",
    "build_openpi_cosmos_recap_dataloader",
    "PreserveCosmosReCapFieldsDataset",
]
