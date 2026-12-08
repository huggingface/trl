# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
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

import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version
from scripts.generate_tiny_models._common import _transformers_floor_from_pyproject


REPO_ROOT = Path(__file__).parent.parent


def test_transformers_floor_from_pyproject():
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirement = next(
        Requirement(dep) for dep in pyproject["project"]["dependencies"] if Requirement(dep).name == "transformers"
    )
    expected = next(spec.version for spec in requirement.specifier if spec.operator == ">=")
    assert Version(_transformers_floor_from_pyproject()) == Version(expected)
