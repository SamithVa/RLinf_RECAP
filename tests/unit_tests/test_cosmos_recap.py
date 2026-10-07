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

"""Unit tests for the dependency-light Cosmos RECAP migration layer."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rlinf.data.cosmos_recap import (
    COSMOS_ADVANTAGE_SCHEMA_VERSION,
    COSMOS_CACHE_SCHEMA_VERSION,
    COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
    CosmosReCapRolloutDataset,
    LeRobotV3Episode,
    PackedLeRobotV3FrameReader,
    audit_state_dict_compatibility,
    build_libero_task_mapping,
    commit_cosmos_cache_batch,
    compute_lerobot_v3_norm_stats,
    compute_n_step_advantage,
    compute_n_step_advantage_from_dense_rewards,
    compute_raw_progress_advantage,
    compute_task_threshold,
    convert_starvla_pi05_key_to_openpi,
    convert_starvla_pi05_state_dict,
    cosmos_advantage_sidecar_path,
    cosmos_cache_path,
    cosmos_proprio_from_openpi_state,
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    decode_cosmos_rollout_jpeg,
    fit_isotonic_increasing,
    load_pi05_state_dict,
    make_action_chunk,
    make_advantage_labels,
    make_dense_rewards_from_targets,
    make_evo_normalized_targets,
    make_exact_top_fraction_labels,
    make_rewards_and_returns,
    normalize_task_description,
    openpi_actions_from_cosmos_rollout,
    openpi_images_from_cosmos_rollout,
    openpi_state_from_cosmos_proprio,
    parse_cosmos_episode_filename,
    pi05_checkpoint_shapes,
    read_cosmos_rollout_episodes,
    read_lerobot_v3_episodes,
    require_state_dict_compatibility,
    resolve_pi05_checkpoint,
    select_pending_cache_frames,
    stable_episode_split,
    stable_sample_seed,
    validate_cosmos_cache,
    validate_cosmos_rollout_cache,
)
from rlinf.data.cosmos_recap.isolation import quarantine_file


def _episode_name(task_id: int, episode_id: int, success: bool) -> str:
    return (
        "episode_data--suite=libero_10--seed=0"
        f"--task={task_id}--ep={episode_id}--success={success}--regen_demo.hdf5"
    )


def test_parse_episode_identity_and_normalize_description():
    identity = parse_cosmos_episode_filename(_episode_name(8, 42, False))

    assert identity.suite == "libero_10"
    assert identity.task_id == 8
    assert identity.episode_id == 42
    assert identity.success is False
    assert normalize_task_description("  Put BOTH mugs_on—stove! ") == (
        "put both mugs on stove"
    )


def test_episode_filename_parser_is_strict():
    with pytest.raises(ValueError, match="Unsupported Cosmos episode filename"):
        parse_cosmos_episode_filename("task=8--ep=42--success=True.hdf5")


def test_openpi_images_from_cosmos_rollout_flips_only_width_axis():
    primary = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    wrist = primary + 32
    original_primary = primary.copy()
    original_wrist = wrist.copy()

    converted_primary, converted_wrist = openpi_images_from_cosmos_rollout(
        primary,
        wrist,
    )

    np.testing.assert_array_equal(converted_primary, primary[:, ::-1])
    np.testing.assert_array_equal(converted_wrist, wrist[:, ::-1])
    np.testing.assert_array_equal(primary, original_primary)
    np.testing.assert_array_equal(wrist, original_wrist)
    assert converted_primary.flags.c_contiguous
    assert converted_wrist.flags.c_contiguous


def test_openpi_actions_from_cosmos_rollout_maps_only_gripper():
    actions = np.asarray(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, -1.0],
            [-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, 1.0],
        ],
        dtype=np.float32,
    )
    original = actions.copy()

    converted = openpi_actions_from_cosmos_rollout(actions)

    np.testing.assert_array_equal(converted[:, :6], actions[:, :6])
    np.testing.assert_array_equal(converted[:, -1], [1.0, 0.0])
    np.testing.assert_array_equal(actions, original)
    assert converted.flags.c_contiguous


@pytest.mark.parametrize("gripper", [0.0, 0.25, -0.5, 2.0, np.nan])
def test_openpi_actions_from_cosmos_rollout_rejects_invalid_gripper(gripper):
    action = np.zeros((1, 7), dtype=np.float32)
    action[0, -1] = gripper

    with pytest.raises(ValueError, match="non-finite|signed -1/\\+1"):
        openpi_actions_from_cosmos_rollout(action)


def test_task_mapping_joins_by_text_instead_of_numeric_id(tmp_path):
    h5py = pytest.importorskip("h5py")
    parquet = pytest.importorskip("pyarrow.parquet")
    arrow = pytest.importorskip("pyarrow")

    cosmos_root = tmp_path / "cosmos"
    episode_dir = cosmos_root / "all_episodes"
    episode_dir.mkdir(parents=True)
    for task_id, description in ((0, "Task B"), (1, "Task A")):
        path = episode_dir / _episode_name(task_id, task_id, True)
        with h5py.File(path, "w") as episode:
            episode.attrs["task_description"] = description

    lerobot_root = tmp_path / "lerobot"
    metadata_dir = lerobot_root / "libero_10" / "meta"
    metadata_dir.mkdir(parents=True)
    parquet.write_table(
        arrow.table(
            {
                "task_index": [0, 1],
                "task": ["Task A", "Task B"],
            }
        ),
        metadata_dir / "tasks.parquet",
    )

    mapping = build_libero_task_mapping(
        cosmos_root,
        lerobot_root,
        suites=("libero_10",),
    )

    assert [(item.cosmos_task_id, item.lerobot_task_id) for item in mapping] == [
        (0, 1),
        (1, 0),
    ]


def test_lerobot_v3_norm_stats_match_openpi_schema(tmp_path):
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")

    dataset_dir = tmp_path / "libero_10"
    metadata_dir = dataset_dir / "meta"
    episode_dir = metadata_dir / "episodes" / "chunk-000"
    data_dir = dataset_dir / "data" / "chunk-000"
    episode_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    (metadata_dir / "info.json").write_text(
        json.dumps(
            {
                "total_tasks": 2,
                "total_episodes": 2,
                "total_frames": 3,
                "data_path": (
                    "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
                ),
                "video_path": (
                    "videos/{video_key}/chunk-{chunk_index:03d}/"
                    "file-{file_index:03d}.mp4"
                ),
            }
        ),
        encoding="utf-8",
    )
    parquet.write_table(
        arrow.table({"task_index": [0, 1], "task": ["Task A", "Task B"]}),
        metadata_dir / "tasks.parquet",
    )
    parquet.write_table(
        arrow.table(
            {
                "episode_index": [0, 1],
                "tasks": [["Task A"], ["Task B"]],
                "length": [2, 1],
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 0],
                "dataset_from_index": [0, 2],
                "dataset_to_index": [2, 3],
                "videos/observation.images.image/chunk_index": [0, 0],
                "videos/observation.images.image/file_index": [0, 0],
                "videos/observation.images.image/from_timestamp": [0.0, 0.1],
                "videos/observation.images.image/to_timestamp": [0.1, 0.15],
                "videos/observation.images.wrist_image/chunk_index": [0, 0],
                "videos/observation.images.wrist_image/file_index": [0, 0],
                "videos/observation.images.wrist_image/from_timestamp": [0.0, 0.1],
                "videos/observation.images.wrist_image/to_timestamp": [0.1, 0.15],
            }
        ),
        episode_dir / "file-000.parquet",
    )
    states = np.asarray(
        [
            np.arange(8),
            np.arange(8) + 2,
            np.arange(8) + 10,
        ],
        dtype=np.float32,
    )
    actions = np.asarray(
        [
            np.arange(7),
            np.arange(7) + 4,
            np.arange(7) + 20,
        ],
        dtype=np.float32,
    )
    parquet.write_table(
        arrow.table(
            {
                "observation.state": states.tolist(),
                "action": actions.tolist(),
                "episode_index": [0, 0, 1],
                "task_index": [0, 0, 1],
            }
        ),
        data_dir / "file-000.parquet",
    )
    for video_key in (
        "observation.images.image",
        "observation.images.wrist_image",
    ):
        video_path = dataset_dir / "videos" / video_key / "chunk-000" / "file-000.mp4"
        video_path.parent.mkdir(parents=True)
        video_path.touch()

    result = compute_lerobot_v3_norm_stats(dataset_dir, task_indices=[0])

    assert result["num_transitions"] == 2
    assert result["num_trajectories"] == 1
    assert result["task_indices"] == [0]
    np.testing.assert_allclose(result["norm_stats"]["state"]["mean"], np.arange(8) + 1)
    np.testing.assert_allclose(
        result["norm_stats"]["actions"]["mean"], np.arange(7) + 2
    )
    assert len(result["dataset_fingerprint"]) == 64
    episodes = read_lerobot_v3_episodes(dataset_dir)
    assert [
        (episode.episode_index, episode.task_id, episode.length) for episode in episodes
    ] == [
        (0, 0, 2),
        (1, 1, 1),
    ]


def test_libero_state_contract_round_trips_openpi_and_cosmos():
    state = np.asarray([0.1, -0.2, 0.3, 0.2, -0.1, 0.05, 0.04, -0.04])

    proprio = cosmos_proprio_from_openpi_state(state)

    assert proprio.shape == (9,)
    np.testing.assert_allclose(
        openpi_state_from_cosmos_proprio(proprio),
        state,
        atol=1e-6,
    )


def test_cosmos_cache_contract_and_action_chunk(tmp_path):
    h5py = pytest.importorskip("h5py")
    actions = np.arange(21, dtype=np.float32).reshape(3, 7)
    chunk, valid = make_action_chunk(actions, 2, chunk_size=3)
    assert valid == 1
    np.testing.assert_array_equal(chunk, np.repeat(actions[2:3], 3, axis=0))
    assert stable_sample_seed(195, "libero_10/episode-0", 2) == stable_sample_seed(
        195,
        "libero_10/episode-0",
        2,
    )

    path = cosmos_cache_path(tmp_path, "libero_10", 3)
    partial = cosmos_cache_path(tmp_path, "libero_10", 3, partial=True)
    assert path.name == "episode-000003.cosmos-visual-value.hdf5"
    assert partial.name == "episode-000003.partial.hdf5"
    path.parent.mkdir(parents=True)
    with h5py.File(path, "w") as cache:
        cache.attrs["schema_version"] = COSMOS_CACHE_SCHEMA_VERSION
        cache.attrs["dataset_fingerprint"] = "fingerprint"
        cache.attrs["suite"] = "libero_10"
        cache.attrs["episode_index"] = 3
        cache.attrs["num_frames"] = 2
        cache.create_dataset(
            "future_visual_latent",
            data=np.zeros((2, 16, 2, 28, 28), dtype=np.float16),
        )
        cache.create_dataset("value", data=np.asarray([-0.5, -0.25], dtype=np.float32))
        cache.create_dataset("sample_seed", data=np.asarray([1, 2], dtype=np.int64))
        cache.create_dataset("episode_index", data=np.asarray([3, 3], dtype=np.int32))
        cache.create_dataset("frame_index", data=np.asarray([0, 1], dtype=np.int32))
        cache.create_dataset("completed", data=np.asarray([True, True]))

    report = validate_cosmos_cache(
        path,
        dataset_fingerprint="fingerprint",
        suite="libero_10",
        episode_index=3,
        num_frames=2,
    )
    assert report["completed_frames"] == 2
    assert report["value_min"] == -0.5


def test_cosmos_cache_batch_commit_is_durable_and_idempotent(tmp_path):
    h5py = pytest.importorskip("h5py")
    path = tmp_path / "partial.hdf5"
    with h5py.File(path, "w") as cache:
        cache.attrs["num_frames"] = 4
        cache.create_dataset(
            "future_visual_latent",
            shape=(4, 16, 2, 28, 28),
            dtype=np.float16,
        )
        cache.create_dataset("value", shape=(4,), dtype=np.float32)
        cache.create_dataset("raw_value", shape=(4,), dtype=np.float32)
        cache.create_dataset("sample_seed", shape=(4,), dtype=np.int64)
        cache.create_dataset("completed", shape=(4,), dtype=np.bool_)
        commit_cosmos_cache_batch(
            cache,
            frame_indices=np.asarray([0, 1]),
            future_visual_latents=np.ones((2, 16, 2, 28, 28), dtype=np.float32),
            values=np.asarray([0.25, 0.75], dtype=np.float32),
            raw_values=np.asarray([-0.5, 0.5], dtype=np.float32),
            sample_seeds=np.asarray([11, 12], dtype=np.int64),
        )

    with h5py.File(path, "r") as cache:
        completed = np.asarray(cache["completed"], dtype=np.bool_)
        np.testing.assert_array_equal(completed, [True, True, False, False])
        np.testing.assert_array_equal(
            select_pending_cache_frames(completed, max_frames=3),
            [2],
        )
        np.testing.assert_array_equal(
            select_pending_cache_frames(completed, max_frames=2),
            [],
        )
        np.testing.assert_array_equal(cache["sample_seed"][:2], [11, 12])


def test_cosmos_rollout_cache_keeps_source_outcome_identity(tmp_path):
    h5py = pytest.importorskip("h5py")
    source_dir = tmp_path / "rollouts" / "all_episodes"
    source_dir.mkdir(parents=True)
    source_path = source_dir / _episode_name(8, 42, False)
    jpeg_dtype = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(source_path, "w") as source:
        source.attrs["success"] = False
        source.attrs["task_description"] = "put both moka pots on the stove"
        source.create_dataset("actions", data=np.zeros((2, 7)))
        source.create_dataset("proprio", data=np.zeros((2, 9)))
        for name in ("primary_images_jpeg", "wrist_images_jpeg"):
            dataset = source.create_dataset(name, shape=(2,), dtype=jpeg_dtype)
            dataset[0] = np.asarray([1, 2], dtype=np.uint8)
            dataset[1] = np.asarray([3, 4], dtype=np.uint8)

    episodes = read_cosmos_rollout_episodes(tmp_path / "rollouts")
    episode = episodes[0]
    fingerprint = cosmos_rollout_fingerprint(tmp_path / "rollouts")
    cache_path = cosmos_rollout_cache_path(tmp_path / "cache", source_path)
    cache_path.parent.mkdir(parents=True)
    with h5py.File(cache_path, "w") as cache:
        cache.attrs["schema_version"] = COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION
        cache.attrs["source_episode"] = source_path.name
        cache.attrs["dataset_fingerprint"] = fingerprint
        cache.attrs["suite"] = "libero_10"
        cache.attrs["task_id"] = 8
        cache.attrs["episode_id"] = 42
        cache.attrs["success"] = False
        cache.attrs["task_description"] = episode.task_description
        cache.attrs["num_frames"] = 2
        cache.create_dataset(
            "future_visual_latent",
            data=np.zeros((2, 16, 2, 28, 28), dtype=np.float16),
        )
        cache.create_dataset("value", data=np.asarray([0.1, 0.2]))
        cache.create_dataset("raw_value", data=np.asarray([-0.8, -0.6]))
        cache.create_dataset("sample_seed", data=np.asarray([11, 12]))
        cache.create_dataset("frame_index", data=np.arange(2))
        cache.create_dataset("completed", data=np.ones(2, dtype=np.bool_))

    report = validate_cosmos_rollout_cache(
        cache_path,
        episode=episode,
        dataset_fingerprint=fingerprint,
    )
    assert episode.success is False
    assert report["completed_frames"] == 2

    # Released Cosmos-Policy v3 caches omit the redundant fingerprint,
    # raw-value, and frame-index fields but add the predicted action chunk.
    with h5py.File(cache_path, "w") as cache:
        cache.attrs["schema_version"] = "starvla.cosmos-libero-visual-value.v3"
        cache.attrs["source_episode"] = source_path.name
        cache.attrs["suite"] = "libero_10"
        cache.attrs["task_id"] = 8
        cache.attrs["episode_id"] = 42
        cache.attrs["success"] = False
        cache.attrs["task_description"] = episode.task_description
        cache.attrs["num_frames"] = 2
        cache.create_dataset(
            "future_visual_latent",
            data=np.zeros((2, 16, 2, 28, 28), dtype=np.float16),
        )
        cache.create_dataset("predicted_action", data=np.zeros((2, 16, 7)))
        cache.create_dataset("value", data=np.asarray([0.1, 0.2]))
        cache.create_dataset("sample_seed", data=np.asarray([11, 12]))
        cache.create_dataset("completed", data=np.ones(2, dtype=np.bool_))

    report = validate_cosmos_rollout_cache(
        cache_path,
        episode=episode,
        dataset_fingerprint=fingerprint,
    )
    assert report["schema_version"] == "starvla.cosmos-libero-visual-value.v3"


def test_corrupt_cosmos_episode_is_isolated_when_requested(tmp_path):
    h5py = pytest.importorskip("h5py")
    source_dir = tmp_path / "rollouts" / "all_episodes"
    source_dir.mkdir(parents=True)
    good_path = source_dir / _episode_name(0, 0, True)
    with h5py.File(good_path, "w") as source:
        source.attrs["success"] = True
        source.attrs["task_description"] = "put the mug on the stove"
        source.create_dataset("actions", data=np.zeros((2, 7)))
        source.create_dataset("proprio", data=np.zeros((2, 9)))
        source.create_dataset(
            "primary_images_jpeg",
            shape=(2,),
            dtype=h5py.vlen_dtype(np.dtype("uint8")),
        )
        source.create_dataset(
            "wrist_images_jpeg",
            shape=(2,),
            dtype=h5py.vlen_dtype(np.dtype("uint8")),
        )

    bad_path = source_dir / _episode_name(1, 1, False)
    with h5py.File(bad_path, "w") as source:
        source.attrs["success"] = False
        source.attrs["task_description"] = "bad episode"
        source.create_dataset("actions", data=np.zeros((2, 6)))

    rejected: list[dict[str, object]] = []
    episodes = read_cosmos_rollout_episodes(
        source_dir,
        continue_on_error=True,
        rejected_episodes=rejected,
    )

    assert [episode.path for episode in episodes] == [good_path.resolve()]
    assert len(rejected) == 1
    assert rejected[0]["path"] == str(bad_path)
    assert rejected[0]["status"] == "isolated"
    with pytest.raises(ValueError, match=r"expected \(2, 7\)"):
        read_cosmos_rollout_episodes(source_dir)


def test_quarantine_file_is_non_consumable_and_non_overwriting(tmp_path):
    source = tmp_path / "cache" / "libero_10" / "episode.hdf5"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"corrupt")

    first = quarantine_file(
        source, tmp_path / "quarantine", relative_to=tmp_path / "cache"
    )
    assert first == tmp_path / "quarantine" / "libero_10" / "episode.hdf5.invalid"
    assert first.read_bytes() == b"corrupt"
    assert not source.exists()

    source.write_bytes(b"corrupt-again")
    second = quarantine_file(
        source, tmp_path / "quarantine", relative_to=tmp_path / "cache"
    )
    assert second == (tmp_path / "quarantine" / "libero_10" / "episode.hdf5.invalid.1")
    assert second.read_bytes() == b"corrupt-again"


def test_corrupt_packed_video_is_dropped_after_decode_failure(tmp_path):
    pytest.importorskip("av")
    dataset_dir = tmp_path / "libero_10"
    (dataset_dir / "meta").mkdir(parents=True)
    (dataset_dir / "meta" / "info.json").write_text(
        json.dumps({"fps": 10.0}),
        encoding="utf-8",
    )
    bad_video = dataset_dir / "videos" / "bad.mp4"
    bad_video.parent.mkdir(parents=True)
    bad_video.write_bytes(b"not an mp4")
    episode = LeRobotV3Episode(
        suite="libero_10",
        episode_index=0,
        length=1,
        task_id=0,
        task_description="bad video",
        data_path=dataset_dir / "data.parquet",
        dataset_from_index=0,
        dataset_to_index=1,
        primary_video_path=bad_video,
        primary_from_timestamp=0.0,
        primary_to_timestamp=0.1,
        wrist_video_path=bad_video,
        wrist_from_timestamp=0.0,
        wrist_to_timestamp=0.1,
    )
    reader = PackedLeRobotV3FrameReader(dataset_dir)
    try:
        with pytest.raises(Exception):  # PyAV exception type varies by version.
            reader.read(episode, 0, "primary")
        reader.invalidate(bad_video)
        assert not reader._containers
    finally:
        reader.close()


def test_bad_lerobot_episode_metadata_is_isolated(tmp_path):
    pa = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    dataset_dir = tmp_path / "libero_10"
    meta_dir = dataset_dir / "meta"
    episode_dir = meta_dir / "episodes" / "chunk-000"
    data_dir = dataset_dir / "data" / "chunk-000"
    video_dir = dataset_dir / "videos"
    episode_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    for camera in ("observation.images.image", "observation.images.wrist_image"):
        (video_dir / camera / "chunk-000").mkdir(parents=True)
    (meta_dir / "info.json").write_text(
        json.dumps(
            {
                "fps": 10.0,
                "total_episodes": 2,
                "total_frames": 2,
                "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
            }
        ),
        encoding="utf-8",
    )
    parquet.write_table(
        pa.table({"task_index": [0], "task": ["Task A"]}),
        meta_dir / "tasks.parquet",
    )
    parquet.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "tasks": [["Task A"], ["Task A"]],
                "length": [1, 1],
                "data/chunk_index": [0, 0],
                "data/file_index": [0, 1],
                "dataset_from_index": [0, 1],
                "dataset_to_index": [1, 2],
                "videos/observation.images.image/chunk_index": [0, 0],
                "videos/observation.images.image/file_index": [0, 1],
                "videos/observation.images.image/from_timestamp": [0.0, 0.0],
                "videos/observation.images.image/to_timestamp": [0.1, 0.1],
                "videos/observation.images.wrist_image/chunk_index": [0, 0],
                "videos/observation.images.wrist_image/file_index": [0, 1],
                "videos/observation.images.wrist_image/from_timestamp": [0.0, 0.0],
                "videos/observation.images.wrist_image/to_timestamp": [0.1, 0.1],
            }
        ),
        episode_dir / "file-000.parquet",
    )
    (data_dir / "file-000.parquet").touch()
    (video_dir / "observation.images.image" / "chunk-000" / "file-000.mp4").touch()
    (
        video_dir / "observation.images.wrist_image" / "chunk-000" / "file-000.mp4"
    ).touch()

    rejected: list[dict[str, object]] = []
    episodes = read_lerobot_v3_episodes(
        dataset_dir,
        continue_on_error=True,
        rejected_episodes=rejected,
    )

    assert [episode.episode_index for episode in episodes] == [0]
    assert any(
        issue.get("episode_index") == 1 and issue.get("status") == "isolated"
        for issue in rejected
    )


def test_cosmos_recap_training_dataset_keeps_frame_alignment(tmp_path):
    import hashlib
    import io

    h5py = pytest.importorskip("h5py")
    image_module = pytest.importorskip("PIL.Image")

    source_root = tmp_path / "rollouts"
    source_dir = source_root / "all_episodes"
    source_dir.mkdir(parents=True)
    source_path = source_dir / _episode_name(8, 42, False)
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    image[..., 0] = np.arange(8, dtype=np.uint8)[None, :] * 30
    image[..., 1] = np.arange(8, dtype=np.uint8)[:, None] * 20
    image[..., 2] = 127
    encoded = io.BytesIO()
    image_module.fromarray(image).save(encoded, format="JPEG")
    jpeg = np.frombuffer(encoded.getvalue(), dtype=np.uint8)
    jpeg_dtype = h5py.vlen_dtype(np.dtype("uint8"))
    proprio = np.tile(
        np.asarray([0.1, 0.2, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]),
        (3, 1),
    )
    with h5py.File(source_path, "w") as source:
        source.attrs["success"] = False
        source.attrs["task_description"] = "put both moka pots on the stove"
        actions = np.arange(21, dtype=np.float32).reshape(3, 7)
        actions[:, -1] = [-1.0, 1.0, -1.0]
        source.create_dataset("actions", data=actions)
        source.create_dataset("proprio", data=proprio)
        for name in ("primary_images_jpeg", "wrist_images_jpeg"):
            dataset = source.create_dataset(name, shape=(3,), dtype=jpeg_dtype)
            for index in range(3):
                dataset[index] = jpeg

    episode = read_cosmos_rollout_episodes(source_root)[0]
    fingerprint = cosmos_rollout_fingerprint(source_root)
    cache_path = cosmos_rollout_cache_path(tmp_path / "cache", source_path)
    cache_path.parent.mkdir(parents=True)
    values = np.asarray([0.1, 0.2, 0.3], dtype=np.float32)
    with h5py.File(cache_path, "w") as cache:
        cache.attrs["schema_version"] = COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION
        cache.attrs["source_episode"] = source_path.name
        cache.attrs["dataset_fingerprint"] = fingerprint
        cache.attrs["suite"] = episode.suite
        cache.attrs["task_id"] = episode.task_id
        cache.attrs["episode_id"] = episode.episode_id
        cache.attrs["success"] = episode.success
        cache.attrs["task_description"] = episode.task_description
        cache.attrs["num_frames"] = episode.num_frames
        future_latents = np.zeros((3, 16, 2, 28, 28), dtype=np.float16)
        future_latents[2, 0, 0, 0] = np.arange(28, dtype=np.float16)
        cache.create_dataset("future_visual_latent", data=future_latents)
        cache.create_dataset("value", data=values)
        cache.create_dataset("raw_value", data=values * 2 - 1)
        cache.create_dataset("sample_seed", data=np.arange(3))
        cache.create_dataset("frame_index", data=np.arange(3))
        cache.create_dataset("completed", data=np.ones(3, dtype=np.bool_))
    cache_sha256 = hashlib.sha256(cache_path.read_bytes()).hexdigest()

    advantage_path = cosmos_advantage_sidecar_path(
        tmp_path / "advantages",
        "recap_test",
        source_path,
    )
    advantage_path.parent.mkdir(parents=True)
    with h5py.File(advantage_path, "w") as sidecar:
        sidecar.attrs["schema_version"] = COSMOS_ADVANTAGE_SCHEMA_VERSION
        sidecar.attrs["dataset_fingerprint"] = fingerprint
        sidecar.attrs["source_episode"] = source_path.name
        sidecar.attrs["suite"] = episode.suite
        sidecar.attrs["task_id"] = episode.task_id
        sidecar.attrs["episode_id"] = episode.episode_id
        sidecar.attrs["success"] = episode.success
        sidecar.attrs["task_description"] = episode.task_description
        sidecar.attrs["split"] = "train"
        sidecar.attrs["cosmos_cache_sha256"] = cache_sha256
        sidecar.create_dataset("cosmos_value", data=values)
        sidecar.create_dataset("advantage", data=[True, False, True])
        sidecar.create_dataset(
            "advantage_continuous",
            data=[0.5, -0.1, 0.2],
        )

    dataset = CosmosReCapRolloutDataset(
        source_dir=source_root,
        cache_dir=tmp_path / "cache",
        advantage_dir=tmp_path / "advantages",
        advantage_tag="recap_test",
        action_horizon=4,
        episode_ids=[42],
    )
    sample = dataset[2]

    assert len(dataset) == 3
    assert sample["image"].shape == (8, 8, 3)
    decoded_image = decode_cosmos_rollout_jpeg(jpeg)
    np.testing.assert_array_equal(sample["image"], decoded_image[:, ::-1])
    np.testing.assert_array_equal(sample["wrist_image"], decoded_image[:, ::-1])
    np.testing.assert_allclose(
        sample["state"],
        [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.1, 0.2],
    )
    np.testing.assert_array_equal(
        sample["actions"],
        np.repeat(
            np.asarray([[14, 15, 16, 17, 18, 19, 1]], dtype=np.float32),
            4,
            axis=0,
        ),
    )
    np.testing.assert_array_equal(
        sample["cosmos_future_latent"],
        future_latents[2],
    )
    assert sample["cosmos_value"] == pytest.approx(0.3)
    assert sample["advantage"] is True
    assert sample["advantage_continuous"] == pytest.approx(0.2)


def test_starvla_checkpoint_key_conversion_and_resolution(tmp_path):
    checkpoint = tmp_path / "checkpoint" / "fp32" / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()

    assert resolve_pi05_checkpoint(tmp_path / "checkpoint") == checkpoint
    assert (
        convert_starvla_pi05_key_to_openpi("module.vlm.model.model.layers.0.weight")
        == "paligemma_with_expert.paligemma.model.layers.0.weight"
    )
    marker = object()
    converted = convert_starvla_pi05_state_dict(
        {
            "action_head.action_in_proj.weight": marker,
            "action_head.gemma_expert.layers.0.weight": marker,
        }
    )
    assert converted == {
        "action_in_proj.weight": marker,
        "paligemma_with_expert.gemma_expert.layers.0.weight": marker,
    }


def test_starvla_checkpoint_loader_requires_exact_native_compatibility(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    checkpoint = tmp_path / "checkpoint" / "fp32" / "model.safetensors"
    checkpoint.parent.mkdir(parents=True)
    safetensors.save_file(
        {
            "action_head.action_in_proj.weight": torch.zeros(2, 3),
            "action_head.time_mlp_out.bias": torch.ones(4),
        },
        checkpoint,
    )

    state_dict = load_pi05_state_dict(
        tmp_path / "checkpoint",
        checkpoint_format="starvla_pi05",
    )
    assert set(state_dict) == {"action_in_proj.weight", "time_mlp_out.bias"}
    assert pi05_checkpoint_shapes(
        tmp_path / "checkpoint",
        checkpoint_format="starvla_pi05",
    ) == {
        "action_in_proj.weight": (2, 3),
        "time_mlp_out.bias": (4,),
    }
    report = audit_state_dict_compatibility(
        {
            "action_in_proj.weight": torch.empty(2, 3),
            "time_mlp_out.bias": torch.empty(4),
        },
        state_dict,
    )
    require_state_dict_compatibility(report)
    incompatible = audit_state_dict_compatibility(
        {"action_in_proj.weight": torch.empty(3, 2)},
        state_dict,
    )
    with pytest.raises(RuntimeError, match="incompatible with RLinf OpenPI"):
        require_state_dict_compatibility(incompatible)


def test_recap_reward_calibration_and_fixed_n_step_fixture():
    success_rewards, success_returns = make_rewards_and_returns(4, success=True)
    failure_rewards, failure_returns = make_rewards_and_returns(3, success=False)
    np.testing.assert_array_equal(success_rewards, [-1.0, -1.0, -1.0, 0.0])
    np.testing.assert_array_equal(success_returns, [-3.0, -2.0, -1.0, 0.0])
    np.testing.assert_array_equal(failure_rewards, [-1.0, -1.0, -300.0])
    np.testing.assert_array_equal(failure_returns, [-302.0, -301.0, -300.0])

    model = fit_isotonic_increasing(
        np.asarray([0.0, 1.0, 2.0, 3.0]),
        np.asarray([-1.0, -0.5, -0.75, 0.0]),
    )
    np.testing.assert_allclose(model.block_max_x, [0.0, 2.0, 3.0])
    np.testing.assert_allclose(model.block_values, [-1.0, -0.625, 0.0])
    np.testing.assert_allclose(
        model.predict(np.asarray([-2.0, 0.5, 1.5, 4.0])),
        [-1.0, -0.625, -0.625, 0.0],
    )

    result = compute_n_step_advantage(
        success_rewards,
        success_returns,
        np.asarray([-0.8, -0.6, -0.4, -0.2]),
        lookahead=2,
        gamma=1.0,
        return_min=-10.0,
        return_max=0.0,
    )
    np.testing.assert_allclose(result.continuous, [0.2, 0.2, 0.3, 0.2], atol=1e-6)
    np.testing.assert_allclose(result.value_next, [-0.4, -0.2, 0.0, 0.0])
    np.testing.assert_allclose(result.reward_sum_raw, [-2.0, -2.0, -1.0, 0.0])
    np.testing.assert_array_equal(result.num_valid_rewards, [2, 2, 2, 1])


def test_evo_task_relative_targets_and_dense_rewards():
    success_targets = make_evo_normalized_targets(
        3,
        success=True,
        task_max_frames=3,
    )
    failure_targets = make_evo_normalized_targets(
        2,
        success=False,
        task_max_frames=3,
    )

    np.testing.assert_allclose(success_targets, [-2 / 6, -1 / 6, 0.0])
    np.testing.assert_allclose(failure_targets, [-4 / 6, -3 / 6])
    np.testing.assert_allclose(
        make_dense_rewards_from_targets(success_targets),
        [-1 / 6, -1 / 6, 0.0],
    )
    np.testing.assert_allclose(
        make_dense_rewards_from_targets(failure_targets),
        [-1 / 6, -3 / 6],
        atol=1e-7,
    )


@pytest.mark.parametrize("success", [False, True])
def test_evo_dense_advantage_is_zero_for_perfect_values(success):
    targets = make_evo_normalized_targets(
        5,
        success=success,
        task_max_frames=6,
    )
    result = compute_n_step_advantage_from_dense_rewards(
        make_dense_rewards_from_targets(targets),
        targets,
        lookahead=3,
    )

    np.testing.assert_allclose(result.continuous, 0.0, atol=1e-7)
    np.testing.assert_array_equal(result.num_valid_rewards, [3, 3, 3, 2, 1])


@pytest.mark.parametrize(("success", "terminal"), [(True, 1.0), (False, 0.0)])
def test_raw_progress_advantage_bootstraps_outcome_terminal(success, terminal):
    raw = np.array([0.1, 0.3, 0.6, 0.8], dtype=np.float32)

    result = compute_raw_progress_advantage(raw, success=success, lookahead=2)

    np.testing.assert_allclose(result.value_next, [0.6, 0.8, terminal, terminal])
    np.testing.assert_allclose(
        result.continuous, [0.5, 0.5, terminal - 0.6, terminal - 0.8], atol=1e-7
    )
    np.testing.assert_array_equal(result.num_valid_rewards, [2, 2, 2, 1])


def test_raw_progress_advantage_ranks_stalling_below_progress():
    progressing = np.linspace(0.1, 0.9, 40, dtype=np.float32)
    stalled = np.full(40, 0.9, dtype=np.float32)

    moving = compute_raw_progress_advantage(progressing, success=True, lookahead=8)
    stuck = compute_raw_progress_advantage(stalled, success=False, lookahead=8)

    assert moving.continuous[:32].min() > stuck.continuous[:32].max()
    assert stuck.continuous[-1] < 0.0


def test_evo_failure_terminal_does_not_create_positive_advantage_jump():
    targets = make_evo_normalized_targets(
        528,
        success=False,
        task_max_frames=528,
    )
    calibrated = np.full(528, -0.428085, dtype=np.float32)
    result = compute_n_step_advantage_from_dense_rewards(
        make_dense_rewards_from_targets(targets),
        calibrated,
        lookahead=16,
    )

    assert targets[-1] == pytest.approx(-0.5)
    assert np.all(result.continuous[-16:] < 0.0)


def test_evo_targets_validate_task_scale():
    with pytest.raises(ValueError, match="at least num_frames"):
        make_evo_normalized_targets(4, success=True, task_max_frames=3)
    with pytest.raises(ValueError, match="finite and non-negative"):
        make_evo_normalized_targets(
            4,
            success=False,
            task_max_frames=4,
            failure_coef=-1.0,
        )


def test_recap_threshold_and_labels_preserve_starvla_semantics():
    threshold = compute_task_threshold(
        [np.asarray([0.0, 1.0, 2.0, 3.0])],
        [np.asarray([-100.0])],
        positive_fraction=0.5,
    )
    assert threshold == 1.5
    np.testing.assert_array_equal(
        make_advantage_labels(
            np.asarray([0.0, 1.0, 2.0, 3.0]),
            success=False,
            threshold=threshold,
        ),
        [False, False, True, True],
    )
    np.testing.assert_array_equal(
        make_advantage_labels(
            np.asarray([-100.0, -200.0]),
            success=True,
            threshold=threshold,
        ),
        [True, True],
    )


def test_recap_top_fraction_labels_ignore_episode_outcome():
    threshold = compute_task_threshold(
        [np.asarray([100.0, 200.0])],
        [np.asarray([0.0, 1.0]), np.asarray([2.0, 3.0])],
        positive_fraction=0.5,
        label_rule="top_fraction",
    )
    assert threshold == 1.5
    expected = [False, False, True, True]
    for success in (False, True):
        np.testing.assert_array_equal(
            make_advantage_labels(
                np.asarray([0.0, 1.0, 2.0, 3.0]),
                success=success,
                threshold=threshold,
                label_rule="top_fraction",
            ),
            expected,
        )


def test_recap_exact_top_fraction_breaks_threshold_ties_deterministically():
    values = np.asarray([2.0, 1.0, 1.0, 1.0, 0.0])
    labels = make_exact_top_fraction_labels(
        values,
        positive_fraction=0.4,
        tie_breaker=np.asarray([0, 30, 10, 20, 0]),
    )

    np.testing.assert_array_equal(labels, [True, False, True, False, False])
    assert labels.sum() == 2


def test_calibration_split_is_stable():
    first = stable_episode_split(
        "episode-42.hdf5",
        seed=42,
        validation_fraction=0.2,
    )
    second = stable_episode_split(
        "episode-42.hdf5",
        seed=42,
        validation_fraction=0.2,
    )
    assert first == second
    assert first in {"train", "validation"}
