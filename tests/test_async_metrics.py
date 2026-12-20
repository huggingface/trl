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

import asyncio
import multiprocessing as mp
import threading

import pytest

from trl.trainer._async_metrics import MetricsClient, register_metrics_reader


def test_delayed_snapshot_is_retried_once():
    parent, child = mp.Pipe()
    with parent, child:
        client = MetricsClient(parent)
        assert client.get(timeout=0) == {}
        assert client.get(timeout=0) == {}
        assert child.poll(1)
        assert child.recv_bytes() == b""
        assert not child.poll()
        child.send({"reward": (3.0, 4)})
        assert client.get(timeout=1) == {"reward": (3.0, 4)}
        assert not child.poll()
        assert client.get(timeout=0) == {}
        assert child.poll(1)
        assert child.recv_bytes() == b""
        child.close()
        with pytest.raises(EOFError):
            client.get(timeout=1)


def test_rollouts_continue_while_a_large_snapshot_waits_for_the_trainer():
    async def run():
        parent, child = mp.Pipe()
        with parent, child:
            loop = asyncio.get_running_loop()
            progress = threading.Event()
            snapshot = {f"tool/{i}/call_count": i for i in range(50000)}

            def collect():
                loop.call_soon(progress.set)
                return snapshot

            register_metrics_reader(loop, child, collect)
            client = MetricsClient(parent)
            assert client.get(timeout=0) == {}

            def drain():
                advanced = progress.wait(timeout=5)
                received = client.get(timeout=5)
                assert advanced
                return received

            assert await asyncio.to_thread(drain) == snapshot

    asyncio.run(run())
