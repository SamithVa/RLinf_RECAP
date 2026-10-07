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

"""Data contracts and pure RECAP math for Cosmos-conditioned pipelines."""

from .advantages import (
    IsotonicModel,
    NStepAdvantage,
    compute_n_step_advantage,
    compute_n_step_advantage_from_dense_rewards,
    compute_raw_progress_advantage,
    compute_task_threshold,
    fit_isotonic_increasing,
    make_advantage_labels,
    make_dense_rewards_from_targets,
    make_evo_normalized_targets,
    make_exact_top_fraction_labels,
    make_rewards_and_returns,
    normalize_minus_one_zero,
    stable_episode_split,
)
from .cache import (
    COMPATIBLE_COSMOS_CACHE_SCHEMAS,
    COSMOS_CACHE_SCHEMA_VERSION,
    commit_cosmos_cache_batch,
    cosmos_cache_path,
    make_action_chunk,
    select_pending_cache_frames,
    stable_sample_seed,
    validate_cosmos_cache,
)
from .checkpoint import (
    audit_state_dict_compatibility,
    convert_starvla_pi05_key_to_openpi,
    convert_starvla_pi05_state_dict,
    inspect_pi05_checkpoint,
    load_pi05_state_dict,
    pi05_checkpoint_shapes,
    require_state_dict_compatibility,
    resolve_pi05_checkpoint,
)
from .contracts import (
    LIBERO_SUITES,
    CosmosEpisodeIdentity,
    LeRobotV3Episode,
    LiberoTaskMapping,
    build_libero_task_mapping,
    normalize_task_description,
    parse_cosmos_episode_filename,
    read_lerobot_v3_episodes,
)
from .cosmos_value import (
    COSMOS_LIBERO_ACTION_SHAPE,
    COSMOS_LIBERO_FUTURE_VISUAL_SHAPE,
    COSMOS_LIBERO_PROPRIO_SHAPE,
    CosmosValueAdapter,
    CosmosValuePaths,
    CosmosValuePrediction,
    validate_cosmos_value_batch,
    validate_cosmos_value_inputs,
)
from .lerobot_io import PackedLeRobotV3FrameReader, read_openpi_episode_states
from .lerobot_training import CosmosLeRobotTrainingDataset
from .libero import (
    axis_angle_to_quat_xyzw,
    cosmos_proprio_from_openpi_state,
    openpi_actions_from_cosmos_rollout,
    openpi_images_from_cosmos_rollout,
    openpi_state_from_cosmos_proprio,
    openpi_world_pilot_actions_from_cosmos_rollout,
    quat_xyzw_to_axis_angle,
)
from .normalization import compute_lerobot_v3_norm_stats, lerobot_v3_fingerprint
from .rollouts import (
    COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS,
    COMPATIBLE_COSMOS_ROLLOUT_CACHE_SCHEMAS,
    COSMOS_ADVANTAGE_SCHEMA_VERSION,
    COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
    CosmosRolloutEpisode,
    cosmos_advantage_sidecar_path,
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    decode_cosmos_rollout_jpeg,
    read_cosmos_rollout_episodes,
    validate_cosmos_rollout_cache,
)
from .training import (
    CosmosReCapDataLoaderImpl,
    CosmosReCapRolloutDataset,
    CosmosReCapTrainingEpisode,
    PreserveCosmosReCapFieldsDataset,
    build_openpi_cosmos_recap_dataloader,
)

__all__ = [
    "COMPATIBLE_COSMOS_CACHE_SCHEMAS",
    "COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS",
    "COMPATIBLE_COSMOS_ROLLOUT_CACHE_SCHEMAS",
    "COSMOS_ADVANTAGE_SCHEMA_VERSION",
    "COSMOS_CACHE_SCHEMA_VERSION",
    "COSMOS_LIBERO_ACTION_SHAPE",
    "COSMOS_LIBERO_FUTURE_VISUAL_SHAPE",
    "COSMOS_LIBERO_PROPRIO_SHAPE",
    "COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION",
    "LIBERO_SUITES",
    "CosmosEpisodeIdentity",
    "CosmosRolloutEpisode",
    "CosmosReCapRolloutDataset",
    "CosmosReCapTrainingEpisode",
    "CosmosReCapDataLoaderImpl",
    "CosmosLeRobotTrainingDataset",
    "CosmosValueAdapter",
    "CosmosValuePaths",
    "CosmosValuePrediction",
    "IsotonicModel",
    "LeRobotV3Episode",
    "LiberoTaskMapping",
    "NStepAdvantage",
    "PackedLeRobotV3FrameReader",
    "PreserveCosmosReCapFieldsDataset",
    "build_openpi_cosmos_recap_dataloader",
    "audit_state_dict_compatibility",
    "axis_angle_to_quat_xyzw",
    "build_libero_task_mapping",
    "compute_lerobot_v3_norm_stats",
    "compute_n_step_advantage",
    "compute_n_step_advantage_from_dense_rewards",
    "compute_raw_progress_advantage",
    "compute_task_threshold",
    "commit_cosmos_cache_batch",
    "cosmos_cache_path",
    "cosmos_advantage_sidecar_path",
    "cosmos_proprio_from_openpi_state",
    "cosmos_rollout_cache_path",
    "cosmos_rollout_fingerprint",
    "convert_starvla_pi05_key_to_openpi",
    "convert_starvla_pi05_state_dict",
    "fit_isotonic_increasing",
    "decode_cosmos_rollout_jpeg",
    "inspect_pi05_checkpoint",
    "lerobot_v3_fingerprint",
    "load_pi05_state_dict",
    "make_action_chunk",
    "make_advantage_labels",
    "make_dense_rewards_from_targets",
    "make_evo_normalized_targets",
    "make_exact_top_fraction_labels",
    "make_rewards_and_returns",
    "normalize_minus_one_zero",
    "normalize_task_description",
    "openpi_actions_from_cosmos_rollout",
    "openpi_images_from_cosmos_rollout",
    "openpi_world_pilot_actions_from_cosmos_rollout",
    "openpi_state_from_cosmos_proprio",
    "parse_cosmos_episode_filename",
    "pi05_checkpoint_shapes",
    "quat_xyzw_to_axis_angle",
    "read_lerobot_v3_episodes",
    "read_cosmos_rollout_episodes",
    "read_openpi_episode_states",
    "require_state_dict_compatibility",
    "resolve_pi05_checkpoint",
    "stable_sample_seed",
    "stable_episode_split",
    "select_pending_cache_frames",
    "validate_cosmos_cache",
    "validate_cosmos_rollout_cache",
    "validate_cosmos_value_batch",
    "validate_cosmos_value_inputs",
]
