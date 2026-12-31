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

"""Legacy import path for dataset helpers that moved out of ``lerobot.datasets.utils``."""

from lerobot.datasets.feature_utils import get_hf_features_from_features
from lerobot.datasets.io_utils import (
    cast_stats_to_numpy,
    hf_transform_to_torch,
    load_episodes,
    load_info,
    load_stats,
    load_tasks,
    write_info,
    write_stats,
    write_tasks,
)
from lerobot.datasets.utils import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_DATA_PATH,
    check_version_compatibility,
    get_safe_version,
    is_valid_version,
)

__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_DATA_PATH",
    "cast_stats_to_numpy",
    "check_version_compatibility",
    "get_hf_features_from_features",
    "get_safe_version",
    "hf_transform_to_torch",
    "is_valid_version",
    "load_episodes",
    "load_info",
    "load_stats",
    "load_tasks",
    "write_info",
    "write_stats",
    "write_tasks",
]
