# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import pytest

from toolkits.cosmos_recap.cache_cosmos_lerobot import (
    _prepare_cosmos_image_batch,
)


def test_prepare_cosmos_image_batch_reverses_width_axis() -> None:
    images = np.arange(1 * 2 * 3 * 1).reshape(1, 2, 3, 1)

    prepared = _prepare_cosmos_image_batch(
        images,
        reverse_openpi_horizontal_flip=True,
    )

    np.testing.assert_array_equal(prepared, images[:, :, ::-1, :])
    assert prepared.flags.c_contiguous


def test_prepare_cosmos_image_batch_rejects_non_bhwc_input() -> None:
    with pytest.raises(ValueError, match="Expected a BHWC image batch"):
        _prepare_cosmos_image_batch(
            np.zeros((2, 3, 4), dtype=np.uint8),
            reverse_openpi_horizontal_flip=False,
        )
