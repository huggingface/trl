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
Pin each team member to one vLLM data-parallel engine: with DP > 1, vLLM balances every request on its own,
so an agent's next turn often lands on an engine without its prefix cached. Members get engines round-robin, so a
team's agents spread over the engines. Every member's calls go through OpenEnv's capture server, which pools one
client per upstream: a member's upstream carries its engine as its API key (vLLM runs without one), and the client
sends it as vLLM's `X-data-parallel-rank` header.
"""

import dataclasses
import itertools
import os

from openenv.core.harness.capture import upstream as capture_upstream
from openenv.harbor.swarm.capture import TeamCapture


ENGINES = int(os.environ.get("PIN_ENGINES", 0))
_next = itertools.count()
_engine = {}


def upstream_for(self, member):
    key = (self.team_id, member.name)
    if key not in _engine:
        _engine[key] = next(_next) % ENGINES
    return dataclasses.replace(self.default, api_key=f"dp{_engine[key]}")


_auth_headers = capture_upstream.auth_headers


def auth_headers(api_key, header="Authorization"):
    headers = _auth_headers(api_key, header)
    if api_key and api_key.startswith("dp"):
        headers["X-data-parallel-rank"] = api_key[2:]
    return headers


if ENGINES:
    TeamCapture.upstream_for = upstream_for
    capture_upstream.auth_headers = auth_headers
