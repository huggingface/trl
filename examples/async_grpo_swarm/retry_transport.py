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
Retry model calls that fail at the connection level: a client reusing a kept-alive connection the server has
just closed gets a ReadError / RemoteProtocolError / ConnectError, and both hops of a model call (the member's runtime
to OpenEnv's capture server, the capture server to vLLM) fail the whole team on the first one. A retried call is a new
sample of the same request, so training is unaffected.

The capture server also waits 4 min instead of 15 for vLLM and retries a timeout up to twice: in our runs every request
vLLM served took < 2 min, while up to 2/3 of the teams failed on calls vLLM never saw that hung the full 15 min. The
member's runtime still waits 15 min, longer than three attempts.
"""

import asyncio
import logging

import httpx
from openenv.core.harness.capture.upstream import InferenceClient
from openenv.harbor.swarm.runtimes import ToolLoopRuntime


ATTEMPTS = 10
logger = logging.getLogger(__name__)


ENGINE_TIMEOUT_S = 240
ENGINE_TIMEOUT_ATTEMPTS = 3


def retrying(post, timeout_attempts=1):
    async def post_with_retries(*args, **kwargs):
        timeouts = 0
        for attempt in range(1, ATTEMPTS + 1):
            try:
                return await post(*args, **kwargs)
            except httpx.RequestError as exc:
                timeouts += isinstance(exc, httpx.TimeoutException)
                if timeouts == timeout_attempts or attempt == ATTEMPTS:
                    raise
                logger.warning("model call: %s; retry %d/%d", type(exc).__name__, attempt, ATTEMPTS - 1)
                await asyncio.sleep(min(0.5 * 2 ** (attempt - 1), 8))

    return post_with_retries


# capture server -> vLLM: InferenceClient turns httpx errors into "could not reach engine" right after the post, so
# retry the client's post itself.
InferenceClient._LIVENESS_TIMEOUT_S = ENGINE_TIMEOUT_S
_get_client = InferenceClient._get_client


async def get_client(self):
    client = await _get_client(self)
    if not getattr(client, "_retrying", False):
        client.post = retrying(client.post, ENGINE_TIMEOUT_ATTEMPTS)
        client._retrying = True
    return client


InferenceClient._get_client = get_client

# member runtime -> capture server
_init = ToolLoopRuntime.__init__


def init(self, *args, **kwargs):
    _init(self, *args, **kwargs)
    if not getattr(self.http, "_retrying", False):
        self.http.post = retrying(self.http.post)
        self.http._retrying = True


ToolLoopRuntime.__init__ = init
