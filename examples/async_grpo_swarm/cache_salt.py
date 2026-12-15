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

"""
Salt every model call with the policy version, as TRL's own rollouts do (`cache_salt` in `AsyncRolloutLoop`): with
prefix caching on, vLLM keeps its cache across weight syncs, so without a salt a turn after a sync attends to prefix KV
computed by older weights. The capture server runs in the rollout worker's process, so it reads the loop's version.
"""

from openenv.core.harness.capture import upstream as capture_upstream

from trl.experimental.async_grpo import openenv_harness


_loop = None
_init = openenv_harness._HarnessRolloutLoop.__init__


def init(self, *args, **kwargs):
    global _loop
    _init(self, *args, **kwargs)
    _loop = self


_prepare_request = capture_upstream.prepare_request


def prepare_request(request, **kwargs):
    request = _prepare_request(request, **kwargs)
    request["cache_salt"] = f"v{_loop.model_version}"
    return request


openenv_harness._HarnessRolloutLoop.__init__ = init
capture_upstream.prepare_request = prepare_request
