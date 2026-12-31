#!/usr/bin/env python

# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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
"""Compatibility coverage for RLinf's LeRobot dataset call patterns."""

import numpy as np
import pytest
import torch
from datasets.features import Value

pytest.importorskip("datasets", reason="datasets is required (install lerobot[dataset])")

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tests.fixtures.constants import DEFAULT_FPS, DUMMY_REPO_ID

pytestmark = pytest.mark.dataset

RLINF_FEATURES = {
    "state": {"dtype": "float32", "shape": (4,), "names": ["state"]},
    "actions": {"dtype": "float32", "shape": (3,), "names": ["actions"]},
    "done": {"dtype": "bool", "shape": (1,), "names": ["done"]},
    "is_success": {"dtype": "bool", "shape": (1,), "names": ["is_success"]},
    "image": {"dtype": "image", "shape": [8, 8, 3], "names": ["height", "width", "channel"]},
}


def _rlinf_frame(task: str = "pick the cube", success: bool = False) -> dict:
    return {
        "task": task,
        "state": np.arange(4, dtype=np.float32),
        "actions": np.ones(3, dtype=np.float32),
        "done": np.array([False], dtype=bool),
        "is_success": np.array([success], dtype=bool),
        "image": np.zeros((8, 8, 3), dtype=np.uint8),
    }


def test_legacy_common_datasets_imports():
    from lerobot.common.datasets.compute_stats import (
        auto_downsample_height_width,
        compute_episode_stats,
        get_feature_stats,
        sample_indices,
    )
    from lerobot.common.datasets.lerobot_dataset import (
        CODEBASE_VERSION,
        LeRobotDataset as LegacyLeRobotDataset,
        LeRobotDatasetMetadata as LegacyMetadata,
    )
    from lerobot.common.datasets.utils import get_hf_features_from_features, hf_transform_to_torch
    from lerobot.datasets.utils import hf_transform_to_torch as current_hf_transform

    assert LegacyLeRobotDataset is LeRobotDataset
    assert LegacyMetadata.__name__ == "LeRobotDatasetMetadata"
    assert CODEBASE_VERSION == "v3.0"
    assert callable(compute_episode_stats)
    assert callable(get_feature_stats)
    assert callable(sample_indices)
    assert callable(auto_downsample_height_width)
    assert callable(get_hf_features_from_features)
    assert hf_transform_to_torch is current_hf_transform


def test_rlinf_writer_records_v3_dataset(tmp_path):
    """Replay the LeRobotDatasetWriter create / add_frame / finalize sequence."""
    root = tmp_path / "rlinf_ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        robot_type="franka_panda",
        fps=DEFAULT_FPS,
        features=RLINF_FEATURES,
        root=root,
        use_videos=False,
        image_writer_threads=2,
        image_writer_processes=0,
    )

    assert dataset.episode_buffer is not None
    assert dataset.episode_buffer["size"] == 0
    assert dataset.image_writer is not None
    assert isinstance(dataset.hf_features["done"], Value)
    assert not hasattr(dataset, "_save_episode_table")

    for _ in range(3):
        frame = _rlinf_frame()
        dataset.add_frame(frame)
        dataset.image_writer.wait_until_done()

    episode_buffer = dataset.episode_buffer
    size = episode_buffer["size"]
    episode_buffer["is_success"] = [np.array([True], dtype=bool) for _ in range(size)]
    episode_buffer["done"][-1] = np.array([True], dtype=bool)
    for name, feature in dataset.hf_features.items():
        if not isinstance(feature, Value) or name not in episode_buffer:
            continue
        values = episode_buffer[name]
        if not isinstance(values, list):
            continue
        episode_buffer[name] = [
            value.item() if isinstance(value, np.ndarray) and value.size == 1 else value for value in values
        ]

    dataset.save_episode()
    dataset.image_writer.wait_until_done()
    dataset.image_writer.stop()
    dataset.image_writer = None
    dataset.finalize()
    dataset.episode_buffer = None
    dataset.hf_dataset = None

    loaded = LeRobotDataset(DUMMY_REPO_ID, root=root)
    assert loaded.num_episodes == 1
    assert loaded.num_frames == 3
    assert list(loaded.meta.episodes["dataset_from_index"]) == [0]
    assert list(loaded.meta.episodes["dataset_to_index"]) == [3]
    assert loaded.meta.tasks[0] == "pick the cube"
    assert loaded.meta.get_task_index("pick the cube") == 0
    sample = loaded[0]
    assert sample["task"] == "pick the cube"
    assert tuple(sample["image"].shape) == (3, 8, 8)
    assert bool(loaded[2]["done"])
    assert bool(loaded[2]["is_success"])

    loaded.hf_dataset = loaded.hf_dataset
    assert len(loaded.hf_dataset) == 3
    timestamps = loaded.hf_dataset.select_columns("timestamp").with_format(None)["timestamp"]
    assert len(timestamps) == 3


def test_metadata_legacy_task_and_save_episode_apis(tmp_path):
    from lerobot.common.datasets.compute_stats import compute_episode_stats
    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    root = tmp_path / "legacy_meta"
    meta = LeRobotDatasetMetadata.create(
        repo_id=DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        features={"state": {"dtype": "float32", "shape": (2,), "names": None}},
        root=root,
        use_videos=False,
    )

    assert meta.get_task_index("stack blocks") is None
    meta.add_task("stack blocks")
    assert meta.get_task_index("stack blocks") == 0
    assert meta.tasks[0] == "stack blocks"

    columns = {
        "state": np.zeros((2, 2), dtype=np.float32),
        "index": np.arange(2, dtype=np.int64),
        "frame_index": np.arange(2, dtype=np.int64),
        "episode_index": np.zeros(2, dtype=np.int64),
        "task_index": np.zeros(2, dtype=np.int64),
        "timestamp": np.arange(2, dtype=np.float32) / DEFAULT_FPS,
    }
    stats = compute_episode_stats(columns, meta.features)
    meta.save_episode(0, 2, ["stack blocks"], stats)
    meta.finalize()

    reloaded = LeRobotDatasetMetadata(DUMMY_REPO_ID, root=root)
    assert reloaded.total_episodes == 1
    assert reloaded.tasks[0] == "stack blocks"


def test_openpi_and_diffusion_read_paths(tmp_path):
    root = tmp_path / "read_ds"
    dataset = LeRobotDataset.create(
        repo_id=DUMMY_REPO_ID,
        fps=DEFAULT_FPS,
        features={
            "state": {"dtype": "float32", "shape": (2,), "names": None},
            "action": {"dtype": "float32", "shape": (2,), "names": None},
        },
        root=root,
        use_videos=False,
    )
    for i in range(4):
        dataset.add_frame(
            {
                "task": "open the drawer",
                "state": torch.tensor([i, i + 1], dtype=torch.float32),
                "action": torch.tensor([0.1, 0.2], dtype=torch.float32),
            }
        )
    dataset.save_episode()
    dataset.finalize()

    loaded = LeRobotDataset(
        DUMMY_REPO_ID,
        root=root,
        delta_timestamps={"action": [0.0, 1.0 / DEFAULT_FPS]},
    )
    assert loaded.meta.fps == DEFAULT_FPS
    tasks = loaded.meta.tasks
    prompt = str(tasks.iloc[0].name) if "task" not in tasks.columns else None
    assert loaded.meta.tasks[0] == "open the drawer"
    assert prompt == "open the drawer" or loaded.meta.get_task_index("open the drawer") == 0

    episode_indices = loaded.hf_dataset["episode_index"]
    assert int(episode_indices[0]) == 0
    sample = loaded[0]
    assert sample["action"].shape[0] == 2
    assert "action_is_pad" in sample
