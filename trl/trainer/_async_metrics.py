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

"""Local request/reply transport for the async trainers' rollout metrics."""

import asyncio
import logging
import os
from collections.abc import Callable
from multiprocessing.connection import Connection


logger = logging.getLogger(__name__)
Snapshot = dict[str, float | tuple[float, float]]


def register_metrics_reader(
    loop: asyncio.AbstractEventLoop, connection: Connection, collect: Callable[[], Snapshot]
) -> None:
    """Take each snapshot on the rollout loop and let its executor handle the potentially blocking write."""

    def close() -> None:
        if not connection.closed:
            if os.name != "nt":
                loop.remove_reader(connection.fileno())
            connection.close()

    def on_sent(future: asyncio.Future) -> None:
        if future.cancelled() or future.exception() is None:
            return
        close()
        if not isinstance(future.exception(), (BrokenPipeError, ConnectionResetError)):
            logger.error("Failed to send rollout metrics.", exc_info=future.exception())

    def on_request() -> None:
        try:
            connection.recv_bytes()
        except (EOFError, OSError):
            close()
            return
        try:
            loop.run_in_executor(None, connection.send, collect()).add_done_callback(on_sent)
        except Exception:
            close()
            raise

    if os.name == "nt":

        def poll() -> None:
            if not connection.closed and connection.poll():
                on_request()
            if not connection.closed:
                loop.call_later(0.01, poll)

        loop.call_soon(poll)
    else:
        loop.add_reader(connection.fileno(), on_request)


class MetricsClient:
    """Keep at most one snapshot in flight, even if the worker misses a log."""

    def __init__(self, connection: Connection):
        self.connection = connection
        self.pending = False

    def get(self, timeout: float) -> Snapshot:
        if not self.pending:
            self.connection.send_bytes(b"")
            self.pending = True
        if not self.connection.poll(timeout):
            logger.warning("Rollout metrics are delayed. Retrying the pending snapshot at the next training log.")
            return {}
        self.pending = False
        return self.connection.recv()
