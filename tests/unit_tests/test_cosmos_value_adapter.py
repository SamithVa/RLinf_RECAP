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

"""Unit tests for the dependency-light Cosmos value adapter contract."""

from __future__ import annotations

import socket

import numpy as np
import pytest

from rlinf.data.cosmos_recap import (
    CosmosValueAdapter,
    CosmosValuePaths,
    validate_cosmos_value_batch,
    validate_cosmos_value_inputs,
)
from rlinf.data.cosmos_recap.ipc import receive_message, send_message


def _make_local_assets(tmp_path) -> tuple:
    policy_dir = tmp_path / "policy"
    base_model_dir = tmp_path / "base"
    policy_dir.mkdir()
    (base_model_dir / "tokenizer").mkdir(parents=True)
    for path in (
        policy_dir / "Cosmos-Policy-LIBERO-Predict2-2B.pt",
        policy_dir / "libero_dataset_statistics.json",
        policy_dir / "libero_t5_embeddings.pkl",
        base_model_dir / "tokenizer" / "tokenizer.pth",
    ):
        path.write_bytes(b"test")
    return policy_dir, base_model_dir


def test_cosmos_value_paths_require_complete_local_assets(tmp_path):
    policy_dir, base_model_dir = _make_local_assets(tmp_path)

    paths = CosmosValuePaths.from_local_assets(policy_dir, base_model_dir)

    assert paths.policy_checkpoint.is_absolute()
    assert paths.tokenizer_checkpoint.name == "tokenizer.pth"
    assert set(paths.to_dict()) == {
        "policy_checkpoint",
        "dataset_statistics",
        "text_embeddings",
        "tokenizer_checkpoint",
    }
    paths.text_embeddings.unlink()
    with pytest.raises(FileNotFoundError, match="text_embeddings"):
        paths.validate()


def test_cosmos_value_paths_preserve_snapshot_filename(tmp_path):
    policy_dir, base_model_dir = _make_local_assets(tmp_path)
    blob = tmp_path / "extensionless_blob"
    blob.write_bytes(b"test")
    tokenizer = base_model_dir / "tokenizer" / "tokenizer.pth"
    tokenizer.unlink()
    tokenizer.symlink_to(blob)

    paths = CosmosValuePaths.from_local_assets(policy_dir, base_model_dir)

    assert paths.to_dict()["tokenizer_checkpoint"].endswith("tokenizer.pth")


def test_cosmos_value_input_contract_is_strict_and_contiguous():
    primary = np.zeros((256, 256, 3), dtype=np.uint8)[:, ::-1]
    wrist = np.ones((128, 192, 3), dtype=np.uint8)
    proprio = np.arange(9, dtype=np.float64)

    canonical = validate_cosmos_value_inputs(
        primary,
        wrist,
        proprio,
        "  put the bowl on the plate  ",
    )

    assert canonical[0].flags.c_contiguous
    assert canonical[1].flags.c_contiguous
    assert canonical[2].dtype == np.float32
    assert canonical[3] == "put the bowl on the plate"
    with pytest.raises(TypeError, match="uint8"):
        validate_cosmos_value_inputs(
            primary.astype(np.float32), wrist, proprio, "task"
        )
    with pytest.raises(ValueError, match="shape"):
        validate_cosmos_value_inputs(primary, wrist, proprio[:8], "task")


def test_cosmos_value_adapter_requires_explicit_load(tmp_path):
    policy_dir, base_model_dir = _make_local_assets(tmp_path)
    paths = CosmosValuePaths.from_local_assets(policy_dir, base_model_dir)
    adapter = CosmosValueAdapter(paths, num_denoising_steps=1)

    assert adapter.is_loaded is False
    with pytest.raises(RuntimeError, match=r"load\(\)"):
        adapter.predict(
            primary_image=np.zeros((2, 2, 3), dtype=np.uint8),
            wrist_image=np.zeros((2, 2, 3), dtype=np.uint8),
            proprio=np.zeros(9, dtype=np.float32),
            task_description="task",
            seed=1,
        )
    with pytest.raises(ValueError, match="positive"):
        CosmosValueAdapter(paths, num_denoising_steps=0)


def test_cosmos_value_batch_contract_requires_aligned_samples():
    primary = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    wrist = np.ones((2, 6, 6, 3), dtype=np.uint8)
    proprios = np.zeros((2, 9), dtype=np.float32)

    batch = validate_cosmos_value_batch(
        primary,
        wrist,
        proprios,
        ["task a", "task b"],
        [1, 2],
    )

    assert batch[0].flags.c_contiguous
    assert batch[3] == ("task a", "task b")
    assert batch[4].dtype == np.int64
    with pytest.raises(ValueError, match="task descriptions"):
        validate_cosmos_value_batch(
            primary,
            wrist,
            proprios,
            ["task a"],
            [1, 2],
        )
    with pytest.raises(ValueError, match=r"seed\[1\]"):
        validate_cosmos_value_batch(
            primary,
            wrist,
            proprios,
            ["task a", "task b"],
            [1, -1],
        )


def test_cosmos_ipc_round_trips_numpy_with_portable_protocol():
    sender, receiver = socket.socketpair()
    payload = {
        "values": np.asarray([0.25, 0.75], dtype=np.float32),
        "tasks": ("task a", "task b"),
    }
    try:
        send_message(sender, payload)
        restored = receive_message(receiver)
    finally:
        sender.close()
        receiver.close()

    np.testing.assert_array_equal(restored["values"], payload["values"])
    assert restored["tasks"] == payload["tasks"]
