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

"""Compatibility package for callers that still import ``lerobot.common.datasets``.

LeRobot 0.2 moved dataset APIs to ``lerobot.datasets``. Downstream stacks such as
RLinf still try the pre-0.2 layout as a fallback, and a few helpers import the
legacy modules directly. These shims re-export the 0.7.1 implementations.
"""

from lerobot.common.datasets.lerobot_dataset import (
    CODEBASE_VERSION,
    LeRobotDataset,
    LeRobotDatasetMetadata,
)

__all__ = [
    "CODEBASE_VERSION",
    "LeRobotDataset",
    "LeRobotDatasetMetadata",
]
