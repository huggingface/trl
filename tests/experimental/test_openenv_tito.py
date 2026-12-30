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

"""Captured contexts and eligible sampled tokens must survive trainer ingestion exactly."""

import asyncio
import dataclasses
import itertools
import json
import multiprocessing as mp
import os
import queue
import random
import socket
import threading
import time
from collections import defaultdict
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
import torch
from accelerate import PartialState
from datasets import Dataset
from transformers import AutoTokenizer
from transformers.testing_utils import torch_device


pytest.importorskip("openenv.core.harness.training")

from openenv.core.harness import (
    HarnessRolloutResult,
    MCPHarnessAdapter,
    ToolResult,
    ToolTraceEntry,
    TrainingTrace,
    VerifyResult,
)
from openenv.core.harness.capture import CaptureServer, to_training_trace
from openenv.core.harness.capture.export import export_session

from trl import AsyncGRPOConfig
from trl.experimental.async_grpo import openenv_harness
from trl.trainer import async_grpo_trainer
from trl.trainer.async_grpo_trainer import Rollout, TurnRecord, _chain_to_sequences, _SampleBuilder

from .. import test_async_grpo_trainer
from ..testing_utils import is_ampere_or_newer


VLLM_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
make_vllm_server = test_async_grpo_trainer.make_vllm_server  # the fixture, found by pytest in this module


def entry(prompt, completion, logprobs, mask=None):
    return {
        "prompt_token_ids": prompt,
        "completion_token_ids": completion,
        "per_token_logps": logprobs,
        "loss_mask": mask if mask is not None else [0] * len(prompt) + [1] * len(completion),
    }


def convert(entries):
    for index, row in enumerate(entries):
        row.setdefault("metadata", {})["node_id"] = str(index)
    return openenv_harness._turns_from_training_trace(TrainingTrace.from_entries(entries))


def test_lossless_capture_preserves_rewritten_tail_and_partial_mask():
    entries = [
        entry([1, 2], [3, 4, 5], [-0.1, -0.2, -0.3], [0, 0, 1, 0, 1]),
        entry([1, 2, 3, 4, 99, 6], [7], [-0.4], [0, 0, 0, 0, 0, 0, 1]),
    ]
    turns = convert(entries)
    rows, drifts = _chain_to_sequences(Rollout([], [], turns))
    assert len(rows) == 2 and drifts == [1]
    assert rows[0].input_ids.tolist() == [1, 2, 3, 4, 5]
    assert rows[0].completion_mask.tolist() == [0, 0, 1, 0, 1]
    assert rows[0].old_log_probs[-3:].tolist() == pytest.approx([-0.1, -0.2, -0.3])
    assert rows[1].input_ids.tolist() == [1, 2, 3, 4, 99, 6, 7]
    assert rows[1].completion_mask.tolist() == [0, 0, 0, 0, 0, 0, 1]
    assert sum(sum(row.completion_mask) for row in rows) == 3


@pytest.mark.parametrize("logprobs", [[], None, [float("nan")], [float("inf")], [0.1], [True]])
def test_missing_or_invalid_sample_logprobs_cannot_be_filled_with_zeros(logprobs):
    with pytest.raises(ValueError):
        convert([entry([1], [2], logprobs)])


@pytest.mark.parametrize("mask,logprobs", [(1, None), (1, []), ([1, 0], [-0.1]), (0, [])])
def test_builder_rejects_misaligned_arrays_before_mutation(mask, logprobs):
    builder = _SampleBuilder("rollout")
    with pytest.raises(ValueError):
        builder._append([2], mask=mask, logprobs=logprobs)
    assert builder.tokens == builder.loss_mask == builder.logprobs == []


@pytest.mark.parametrize("mask", [[1, 1], [0], [0, 2], [0, True]])
def test_consumer_rejects_invalid_full_masks(mask):
    with pytest.raises(ValueError):
        convert([entry([1], [2], [-0.1], mask)])


@pytest.mark.parametrize("adapter", [None, MCPHarnessAdapter()])
def test_agent_owned_loop_gets_the_training_sampling(make_loop, adapter):
    factory_calls = []
    make_loop(factory_builder=lambda **kwargs: factory_calls.append(kwargs), harness_adapter=adapter)
    if adapter is not None:
        assert factory_calls == [{}]
    else:
        assert factory_calls == [{"sampling": openenv_harness.training_sampling({"temperature": 0.8})}]


class ServerInfoHandler(BaseHTTPRequestHandler):
    """The `/server_info` of a vLLM server started with `--logprobs-mode processed_logprobs`."""

    def do_GET(self):
        body = json.dumps({"vllm_config": {"model_config": {"logprobs_mode": "processed_logprobs"}}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def vllm_server_url():
    # The loop checks the server's logprobs mode before its first rollout (#8624)
    server = ThreadingHTTPServer(("127.0.0.1", 0), ServerInfoHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def make_loop(vllm_server_url):
    PartialState()
    loops = []

    def make(factory=None, *, factory_builder=None, **kwargs):
        config_fields = {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
        config_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in config_fields}
        config_kwargs.setdefault("temperature", 0.8)
        config_kwargs.setdefault("vllm_server_base_url", vllm_server_url)
        config_kwargs.setdefault("score_centering", False)
        config = AsyncGRPOConfig(
            max_completion_length=32,
            max_concurrent_rollouts=8,
            report_to="none",
            **config_kwargs,
        )
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        loop = openenv_harness._HarnessRolloutLoop(
            config=config,
            harness_session_factory=factory_builder or (lambda **kwargs: factory),
            model_name="test",
            dataset=[{"prompt": [{"role": "user", "content": "task"}]}],
            reward_funcs=[],
            processing_class=tokenizer,
            eos_token_ids=[0],
            rollout_buffer=queue.Queue(),
            model_version_value=mp.Value("i", 0),
            token_allowance=mp.Value("q", 10**12),
            heartbeat_value=mp.Value("d", 0.0),
            failed_event=threading.Event(),
            exception_info_queue=queue.Queue(),
            metrics_queue=queue.Queue(),
            **kwargs,
        )
        loops.append(loop)
        return loop

    yield make
    for loop in loops:
        loop._session_pool.shutdown(wait=True)
        loop._loop.close()


def captured_entry():
    row = entry([1], [2, 3], [-0.1, -0.2], [0, 1, 0])
    row.update(
        request={"messages": [{"role": "user", "content": "task"}]},
        response={"choices": [{"message": {"role": "assistant", "content": "answer"}}]},
        metadata={"node_id": "0", "sampling_params": openenv_harness.training_sampling({"temperature": 0.8})},
    )
    return row


class Session:
    def __init__(self, row):
        self.row = row
        self.closed = threading.Event()

    def wait_for_completion(self):
        return 0

    def fetch_training_trace(self):
        row = {**self.row, "metadata": {**self.row.get("metadata", {}), "node_id": "0"}}
        return TrainingTrace.from_entries([row])

    def verify(self, completion):
        return VerifyResult(env_reward=0.25)

    def close(self):
        self.closed.set()


_capture_lock = threading.Lock()


class CaptureSession:
    """An agent that chats twice with the model through OpenEnv's capture proxy, sending its first answer back."""

    def __init__(self, server, prompt, sampling, marker_dir):
        self.server = server
        self.prompt = prompt
        self.marker_dir = marker_dir
        self.capture = server.registry.create(purpose="train", sampling=sampling)
        self.closed = threading.Event()

    def wait_for_completion(self):
        messages = list(self.prompt)
        for _ in range(2):
            response = requests.post(
                f"http://127.0.0.1:{self.server.port}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.capture.session_id}"},
                json={"model": VLLM_MODEL, "messages": messages, "max_tokens": 16},
                timeout=60,
            )
            response.raise_for_status()
            answer = response.json()["choices"][0]["message"]["content"]
            messages += [{"role": "assistant", "content": answer}, {"role": "user", "content": "Go on."}]
        if self.marker_dir is not None:
            open(os.path.join(self.marker_dir, "started"), "w").close()
            self.closed.wait(600)
        return 0

    def fetch_training_trace(self):
        document = export_session(self.capture, include_messages=True, capture_level="tokens")
        return to_training_trace(self.capture.graph, document)

    def verify(self, completion):
        return VerifyResult(env_reward=1.0)

    def close(self):
        self.server.registry.delete(self.capture.session_id)
        self.closed.set()
        if self.marker_dir is not None:
            open(os.path.join(self.marker_dir, "closed"), "w").close()


class CaptureSessionFactory:
    """Starts OpenEnv's capture proxy in front of vLLM on the first `create` of each process it is pickled into. With
    `marker_dir`, each agent then waits until its session is closed, like an agent waiting on a sandbox."""

    def __init__(self, llm_url, model, marker_dir=None, sampling=None):
        self.llm_url = llm_url
        self.model = model
        self.marker_dir = marker_dir
        self.sampling = sampling
        self.server = None

    def create(self, prompt, **kwargs):
        with _capture_lock:
            if self.server is None:
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                self.server = CaptureServer(llm_url=self.llm_url, model=self.model, port=port)
                self.server.start()
        return CaptureSession(self.server, prompt, self.sampling, self.marker_dir)


def random_reward(outcome):
    return random.random()


def make_harness_trainer(tmp_path, vllm_server_url, factory, session_processes):
    return openenv_harness.HarnessAsyncGRPOTrainer(
        model=VLLM_MODEL,
        harness_session_factory=factory,
        args=AsyncGRPOConfig(
            output_dir=str(tmp_path / "out"),
            num_generations=2,
            max_steps=1,
            max_concurrent_rollouts=4,
            temperature=0.8,
            score_centering=False,
            vllm_server_base_url=vllm_server_url,
            report_to="none",
        ),
        train_dataset=Dataset.from_dict({"prompt": [[{"role": "user", "content": "Count to ten."}]] * 4}),
        rollout_reward_fn=random_reward,
        session_processes=session_processes,
    )


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
@pytest.mark.parametrize("session_processes", [pytest.param(0, id="threads"), pytest.param(2, id="processes")])
def test_harness_trainer_with_vllm_produces_samples_from_sessions(tmp_path, make_vllm_server, session_processes):
    server = make_vllm_server(VLLM_MODEL)
    factory = partial(CaptureSessionFactory, server.url, VLLM_MODEL)
    trainer = make_harness_trainer(tmp_path, server.url, factory, session_processes)
    prompt_ids = trainer.processing_class.apply_chat_template(
        [{"role": "user", "content": "Count to ten."}], add_generation_prompt=True, tokenize=True, return_dict=False
    )
    trainer.rollout_worker.start()
    try:
        samples = [trainer.rollout_queue.get(timeout=120) for _ in range(4)]
    finally:
        trainer.rollout_worker.stop()
    for sample in samples:
        assert not isinstance(sample, int), "every rollout of a group failed"
        trained = sample.completion_mask.astype(bool)
        assert trained.any()
        assert sample.input_ids[: len(prompt_ids)].tolist() == prompt_ids
        assert not trained[: len(prompt_ids)].any()
        assert (sample.old_log_probs[trained] <= 0).all() and (sample.old_log_probs[trained] < 0).any()
        assert (sample.old_log_probs[~trained] == 0).all()


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
def test_harness_trainer_closes_sessions_in_session_processes_on_stop(tmp_path, make_vllm_server):
    server = make_vllm_server(VLLM_MODEL)
    factory = partial(CaptureSessionFactory, server.url, VLLM_MODEL, str(tmp_path))
    trainer = make_harness_trainer(tmp_path, server.url, factory, session_processes=2)
    trainer.rollout_worker.start()
    deadline = time.monotonic() + 120
    while not (tmp_path / "started").exists():
        assert time.monotonic() < deadline, "no session started"
        time.sleep(0.5)
    t0 = time.monotonic()
    trainer.rollout_worker.stop()
    assert time.monotonic() - t0 < 15
    assert (tmp_path / "closed").exists()


def test_loop_owning_capture_rejects_truncated_sampling(make_loop):
    with pytest.raises(ValueError, match="candidate set"):
        make_loop(top_p=0.95, top_k=512)


def test_loop_owning_capture_rejects_score_centering(make_loop):
    with pytest.raises(ValueError, match="score_centering"):
        make_loop(score_centering=True)


@pytest.mark.parametrize("temperature", [0.3, 0.8, 1.2])
def test_worker_supplies_factory_sampling_before_session_start(make_loop, monkeypatch, temperature):
    harness = pytest.importorskip("harbor_env.harness")
    policy = openenv_harness.training_sampling({"temperature": temperature})
    row = captured_entry()
    # Token ingestion no longer depends on redundant policy metadata.
    row.pop("metadata")
    session = Session(row)
    construct_session = MagicMock(return_value=session)
    monkeypatch.setattr(harness, "HarborSession", construct_session)
    monkeypatch.setattr(harness.HarborSessionFactory, "new_client", lambda self: MagicMock())
    builder = partial(harness.HarborSessionFactory, "http://unused", sampling={"temperature": 1.0})
    loop = make_loop(factory_builder=builder, temperature=temperature)
    assert loop._factory.sampling == policy
    loop._factory._tasks = [{"instruction": "task", "index": 0}]
    loop._factory._by_instruction = {harness.instruction_id("task"): 0}
    result, _ = loop._run_session([{"role": "user", "content": "task"}])
    assert construct_session.call_args.kwargs["sampling"] == policy
    assert result != loop._EMPTY_ROLLOUT
    assert session.closed.is_set()


@pytest.mark.parametrize("field,value", [("prompt_token_ids", []), ("per_token_logps", []), ("loss_mask", [1, 1, 1])])
def test_invalid_capture_reaches_worker_failure_channel(make_loop, field, value):
    row = captured_entry()
    row[field] = value
    session = Session(row)
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: session))
    with pytest.raises(openenv_harness.CaptureContractError):
        loop._run()
    assert loop._failed_event.is_set()
    name, message, traceback = loop._exception_info_queue.get_nowait()
    assert name == "CaptureContractError" and message and "fetch_training_trace" in traceback
    assert session.closed.is_set()
    assert loop.rollout_buffer.empty()


def test_producer_validation_error_is_fatal(make_loop):
    session = Session(captured_entry())
    session.fetch_training_trace = MagicMock(
        side_effect=ValueError("cannot train a capture with fatal validation findings")
    )
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: session))
    with pytest.raises(openenv_harness.CaptureContractError, match="fatal validation"):
        loop._run_session([])
    assert session.closed.is_set()


@pytest.mark.parametrize("phase", ["create", "wait_for_completion", "fetch_training_trace", "verify"])
def test_transport_failures_remain_unscorable(make_loop, phase):
    session = Session(captured_entry())
    factory = SimpleNamespace(create=lambda *args, **kwargs: session)
    target = factory if phase == "create" else session
    setattr(target, phase, MagicMock(side_effect=ConnectionError("sandbox unavailable")))
    loop = make_loop(factory)
    assert loop._run_session([]) == (loop._EMPTY_ROLLOUT, None)
    if phase != "create":
        assert session.closed.is_set()


def test_persistent_session_failures_stop_the_worker(make_loop):
    def create(*args, **kwargs):
        raise ConnectionError("harness server unavailable")

    loop = make_loop(SimpleNamespace(create=create), max_session_backoff_s=0)
    with pytest.raises(RuntimeError, match="harness sessions in a row were unscorable"):
        loop._run()
    assert loop._failed_event.is_set()
    # Only the ids of dropped groups, no samples
    assert all(isinstance(item, int) for item in loop.rollout_buffer.queue)


def test_timeout_preserves_verifier_reward_and_tokens(make_loop):
    session = Session(captured_entry())
    session.wait_for_completion = MagicMock(side_effect=TimeoutError("agent budget"))
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: session))
    result, _ = loop._run_session([])
    rows, _ = _chain_to_sequences(result)
    assert result.reward == 0.25
    assert rows[0].input_ids.tolist() == [1, 2, 3]
    assert rows[0].completion_mask.tolist() == [0, 1, 0]


def test_capture_error_closes_other_inflight_sessions(make_loop):
    started = threading.Event()
    blocking = Session(captured_entry())
    released = []

    def wait():
        started.set()
        released.append(blocking.closed.wait(3))

    blocking.wait_for_completion = wait
    blocking.close = MagicMock(side_effect=blocking.close)
    broken = Session(captured_entry())
    broken.row["prompt_token_ids"] = []

    def wait_then_exit_cleanly():
        started.wait(3)
        # A capture rejected after a non-zero exit is unscorable, not fatal
        return 0

    broken.wait_for_completion = wait_then_exit_cleanly
    sessions = iter([blocking, broken])
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: next(sessions)))
    with pytest.raises(openenv_harness.CaptureContractError):
        loop._run()
    assert blocking.closed.is_set() and broken.closed.is_set()
    assert released == [True]
    blocking.close.assert_called_once()
    assert loop._stop_event.is_set()


class SandboxSession(Session):
    """An agent that runs until its sandbox is closed, then fails like a remote sandbox closed under it."""

    def __init__(self, row, started):
        super().__init__(row)
        self.started = started

    def wait_for_completion(self):
        self.started.set()
        self.closed.wait(10)
        raise ConnectionError("sandbox closed")


class SandboxSessionFactory:
    def __init__(self):
        self.started = threading.Event()
        self.sessions = []

    def create(self, prompt, **kwargs):
        session = SandboxSession(captured_entry(), self.started)
        self.sessions.append(session)
        return session


def test_sessions_closed_on_stop_are_dropped_without_a_warning(make_loop, caplog):
    factory = SandboxSessionFactory()
    loop = make_loop(factory)
    stop_event = mp.Event()
    async_grpo_trainer._spawn_stop_watcher(loop, stop_event)
    worker = threading.Thread(target=loop._run)
    with caplog.at_level("WARNING"):
        worker.start()
        assert factory.started.wait(10)
        stop_event.set()
        worker.join(10)
    assert not worker.is_alive()
    assert all(session.closed.is_set() for session in factory.sessions)
    # Only the ids of dropped groups, no samples
    assert all(isinstance(item, int) for item in loop.rollout_buffer.queue)
    assert "harness rollout failed" not in caplog.text


def test_concurrent_correctness_metrics_stay_on_event_loop(make_loop):
    owner = threading.get_ident()

    class Rates(defaultdict):
        def __getitem__(self, key):
            assert threading.get_ident() == owner, "metric accumulator accessed from a session thread"
            return super().__getitem__(key)

    loop = make_loop(
        SimpleNamespace(create=lambda *args, **kwargs: Session(captured_entry())),
        rollout_reward_fn=lambda outcome: outcome.env_reward + 0.3,
    )
    loop._rates = Rates(lambda: [0.0, 0.0])

    async def run():
        return await asyncio.gather(*(loop.generate_one([], [], group_id=i) for i in range(32)))

    results = asyncio.run(run())
    assert all(result.reward == 0.55 and result.turns for result in results)
    loop._push_metrics({})  # in a run, the generate loop pushes after each rollout
    metrics = [loop._metrics_queue.get_nowait()]
    assert sum(item["rollout/correctness_mean"][0] for item in metrics) == 8.0
    assert sum(item["rollout/correctness_mean"][1] for item in metrics) == 32


def test_white_box_tool_metrics_reach_the_queue_per_tool(make_loop, monkeypatch):
    """The adapter runs the tools between two model turns; that gap is logged as their latency, by name."""
    call = {"type": "function", "function": {"name": "bash", "arguments": {}}}
    replies = iter([{"role": "assistant", "tool_calls": [call, {**call, "function": {"name": "edit"}}]}, {}])
    monkeypatch.setattr(openenv_harness, "parse_response", lambda *args, **kwargs: next(replies))

    class Adapter:
        def run_white_box(self, step, session, limits):
            trace = []
            for tc in step([{"role": "user", "content": "task"}], [], {}).response.tool_calls:
                time.sleep(0.02)
                trace.append(ToolTraceEntry(tc.name, tc.args, ToolResult(error="boom" if tc.name == "edit" else None)))
            step([{"role": "user", "content": "task"}], [], {})
            return HarnessRolloutResult(messages=[{"role": "assistant", "content": "done"}], tool_trace=trace)

    loop = make_loop(
        SimpleNamespace(create=lambda *args, **kwargs: Session(captured_entry())), harness_adapter=Adapter()
    )

    async def generate_one_turn(prompt_ids):
        return TurnRecord(prompt_ids, [2, 3], [-0.1, -0.2])

    loop.generate_one_turn = generate_one_turn
    result = loop._loop.run_until_complete(loop.generate_one([], [], group_id=0))
    assert (result.tool_call_count, result.tool_failure_count) == (2, 1)
    loop._push_metrics({})  # in a run, the generate loop pushes after each rollout
    payload = loop._metrics_queue.get_nowait()
    assert payload["tools/bash/call_count"] == 1 and payload["tools/edit/call_count"] == 1
    assert payload["tools/edit/failure_count"] == 1 and "tools/bash/failure_count" not in payload
    assert payload["tools/latency_s"][1] == 2 and payload["tools/latency_s"][0] >= 0.04
    assert payload["tools/bash/latency_s"][1] == 1 and payload["tools/edit/latency_s"][0] >= 0.02


def test_loop_owning_tool_counts_resolve_names_through_call_ids(make_loop):
    """Captured tool results carry `tool_call_id`, not a name; failures still land on the right tool."""
    row = captured_entry()
    row["request"]["messages"] = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "a", "function": {"name": "bash"}}, {"id": "b", "function": {"name": "edit"}}],
        },
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {"role": "tool", "tool_call_id": "b", "content": "Traceback: boom"},
    ]
    row["response"]["choices"][0]["message"]["tool_calls"] = [{"id": "c", "function": {"name": "bash"}}]
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: Session(row)))
    result = loop._loop.run_until_complete(loop.generate_one([], [], group_id=0))
    assert (result.tool_call_count, result.tool_failure_count) == (1, 1)
    loop._push_metrics({})  # in a run, the generate loop pushes after each rollout
    payload = loop._metrics_queue.get_nowait()
    assert payload["tools/bash/call_count"] == 1 and payload["tools/edit/failure_count"] == 1
    assert "tools/latency_s" not in payload


def test_harness_worker_produces_scored_training_samples(make_loop):
    indices = itertools.count()

    def create(*args, **kwargs):
        reward = float(next(indices) % 2)
        session = Session(captured_entry())
        session.verify = lambda completion: VerifyResult(env_reward=reward)
        return session

    loop = make_loop(SimpleNamespace(create=create))

    async def run():
        runner = asyncio.create_task(loop._run_loops(loop._stop_event))

        async def wait_for_group():
            while loop.rollout_buffer.qsize() < 8:
                if runner.done():
                    await runner
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_group(), timeout=5)
        finally:
            loop._stop_event.set()
            await asyncio.wait_for(runner, timeout=5)

    loop._loop.run_until_complete(run())
    rows = [loop.rollout_buffer.get_nowait() for _ in range(8)]
    assert {row.group_id for row in rows} == {0}
    assert all(row.input_ids.tolist() == [1, 2, 3] and row.completion_mask.tolist() == [0, 1, 0] for row in rows)
    assert all(row.old_log_probs.tolist() == pytest.approx([0.0, -0.1, -0.2]) for row in rows)
    assert min(row.advantage for row in rows) < 0 < max(row.advantage for row in rows)


class TraceSession(Session):
    def fetch_training_trace(self):
        return TrainingTrace.from_entries(self.row)


class TraceSessionFactory:
    def __init__(self, rows):
        self.rows = rows

    def create(self, prompt, **kwargs):
        return TraceSession(self.rows)


@pytest.mark.parametrize("session_processes", [pytest.param(0, id="threads"), pytest.param(2, id="processes")])
def test_harness_worker_keeps_a_fork_that_regrows_the_previous_row_apart(make_loop, session_processes):
    rows = []
    for node_id, prompt, completion, logprobs, mask in [
        ("0", [1], [2], [-0.1], [0, 1]),
        ("1", [1], [2], [-0.2], [0, 0]),
        ("2", [1, 2, 5], [6], [-0.3], [0, 0, 0, 1]),
    ]:
        row = {**captured_entry(), **entry(prompt, completion, logprobs, mask)}
        row["metadata"] = {**row["metadata"], "node_id": node_id}
        rows.append(row)
    loop = make_loop(TraceSessionFactory(rows), rollout_reward_fn=random_reward, session_processes=session_processes)

    async def run():
        runner = asyncio.create_task(loop._run_loops(loop._stop_event))

        async def wait_for_group():
            while loop.rollout_buffer.qsize() < 16:
                if runner.done():
                    await runner
                await asyncio.sleep(0.01)

        try:
            await asyncio.wait_for(wait_for_group(), timeout=60)
        finally:
            loop._stop_event.set()
            await asyncio.wait_for(runner, timeout=30)

    loop._loop.run_until_complete(run())
    samples = [loop.rollout_buffer.get_nowait() for _ in range(16)]
    assert {(tuple(s.input_ids.tolist()), tuple(s.completion_mask.tolist())) for s in samples} == {
        ((1, 2), (0, 1)),
        ((1, 2, 5, 6), (0, 0, 0, 1)),
    }


@pytest.mark.parametrize("session_processes", [pytest.param(0, id="threads"), pytest.param(2, id="processes")])
def test_harness_worker_logs_rollout_metrics_without_trained_tokens(make_loop, session_processes):
    row = {**captured_entry(), **entry([1], [2, 3], [-0.1, -0.2], [0, 0, 0])}
    loop = make_loop(TraceSessionFactory([row]), rollout_reward_fn=random_reward, session_processes=session_processes)

    async def run():
        runner = asyncio.create_task(loop._run_loops(loop._stop_event))

        async def wait_for_rollout_metrics():
            while True:
                if runner.done():
                    await runner
                while not loop._metrics_queue.empty():
                    payload = loop._metrics_queue.get_nowait()
                    if "rollout/duration_s" in payload:
                        return payload
                await asyncio.sleep(0.01)

        try:
            return await asyncio.wait_for(wait_for_rollout_metrics(), timeout=60)
        finally:
            loop._stop_event.set()
            await asyncio.wait_for(runner, timeout=30)

    payload = loop._loop.run_until_complete(run())
    assert payload["completions/max_length"] == 2
    assert payload["rollout/turns_max"] == 1
    assert payload["rollout/samples_per_rollout"] == (0, 1)


def test_harbor_producer_defaults_and_partial_masks_round_trip():
    harness = pytest.importorskip("harbor_env.harness")
    from openenv.harbor.contract import to_training_trace
    from openenv.harbor.models import HarborRolloutResult, HarborTurn

    factory = harness.HarborSessionFactory("http://unused", sampling={"temperature": 0.8, "top_p": 1.0, "top_k": -1})
    result = HarborRolloutResult(
        turns=[
            HarborTurn(
                turn=0,
                node_id="call-0",
                prompt_token_ids=[10, 11],
                completion_token_ids=[12, 13, 14],
                per_token_logps=[-0.1, -0.2, -0.3],
                loss_mask=[0, 0, 1, 0, 1],
                request_messages=[{"role": "user", "content": "task"}],
                sampling_params=factory.sampling,
            )
        ]
    )
    policy = openenv_harness.training_sampling(
        {"temperature": 0.8, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.0}
    )
    trace = to_training_trace(result)
    assert factory.sampling == policy
    turns = openenv_harness._turns_from_training_trace(trace)
    rows, _ = _chain_to_sequences(Rollout([], [], turns))
    assert rows[0].input_ids.tolist() == [10, 11, 12, 13, 14]
    assert rows[0].completion_mask.tolist() == [0, 0, 1, 0, 1]
    assert rows[0].old_log_probs[-3:].tolist() == pytest.approx([-0.1, -0.2, -0.3])


def test_reconciliation_error_reaches_worker_failure_channel(make_loop, monkeypatch):
    session = Session(captured_entry())
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: session))
    monkeypatch.setattr(
        async_grpo_trainer, "_chain_to_sequences", MagicMock(side_effect=ValueError("invalid training sequence"))
    )
    with pytest.raises(ValueError, match="invalid training sequence"):
        loop._run()
    assert loop._failed_event.is_set()
    assert session.closed.is_set()
    assert loop.rollout_buffer.empty()


@pytest.mark.parametrize("reward", [None, 0.0, 1.0])
def test_harbor_session_to_worker_preserves_masks_and_outcome(make_loop, reward):
    HarborSession = pytest.importorskip("harbor_env.harness").HarborSession
    from openenv.harbor.models import HarborRolloutResult, HarborTurn

    turns = [
        HarborTurn(
            turn=0,
            node_id="a",
            prompt_token_ids=[10],
            completion_token_ids=[11, 12],
            per_token_logps=[-0.1, -0.2],
            loss_mask=[0, 1, 0],
            request_messages=[{"role": "user", "content": "task"}],
            tool_calls=[{"name": "bash", "arguments": "{}"}],
        ),
        HarborTurn(
            turn=1,
            node_id="b",
            prompt_token_ids=[20],
            completion_token_ids=[21],
            per_token_logps=[-0.3],
            loss_mask=[0, 0],
            trainable=False,
            request_messages=[{"role": "user", "content": "task"}],
            tool_calls=[{"name": "bash", "arguments": "{}"}],
        ),
        HarborTurn(turn=2, node_id="title", role="auxiliary"),
        HarborTurn(turn=3, node_id="retry", discarded=True),
    ]
    result = HarborRolloutResult.model_validate_json(HarborRolloutResult(turns=turns, reward=reward).model_dump_json())
    env = MagicMock()
    env.run_rollout.return_value = result
    session = HarborSession(
        env=env,
        split="tasks",
        task_index=0,
        instruction="task",
        harness="opencode",
        sandbox="docker",
        llm_url="http://unused",
        model="test",
        owns_env=True,
    )
    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: session))
    actual, _ = loop._run_session([])
    assert actual.reward == reward
    assert actual.tool_call_count == 2  # Usage includes the zero-masked agent call.
    rows, _ = _chain_to_sequences(actual)
    assert len(rows) == 1
    assert rows[0].input_ids.tolist() == [10, 11, 12]
    assert rows[0].completion_mask.tolist() == [0, 1, 0]
    assert rows[0].old_log_probs.tolist() == pytest.approx([0.0, -0.1, -0.2])
    env.close.assert_called_once()


def test_shared_prefix_is_supervised_once_across_both_branches():
    from openenv.core.harness.capture.contract import to_training_trace
    from openenv.core.harness.capture.graph import RolloutGraph, TurnNode

    graph = RolloutGraph()
    for node_id, prompt, output in [("root", [1], [2]), ("left", [1, 2], [3]), ("right", [1, 2], [4])]:
        graph.add_turn(TurnNode(node_id=node_id, prompt_ids=prompt, sampled_ids=output, sampled_logprobs=[-0.1]))
    document = {
        "sequences": [
            {"role": "agent", "node_ids": ["root", "left"], "loss_mask": [0, 1, 1]},
            {"role": "agent", "node_ids": ["root", "right"], "loss_mask": [0, 1, 1]},
        ]
    }
    turns = openenv_harness._turns_from_training_trace(to_training_trace(graph, document))
    rows, _ = _chain_to_sequences(Rollout([], [], turns))
    supervised = [
        token for row in rows for token, mask in zip(row.input_ids, row.completion_mask, strict=True) if mask
    ]
    assert supervised == [2, 3, 4]


def test_legacy_session_fails_before_starting_agent(make_loop):
    session = SimpleNamespace(wait_for_completion=MagicMock(), fetch_proxy_trace=MagicMock(), close=MagicMock())

    # Sessions must be hashable because the worker tracks them for shutdown.
    class LegacySession:
        wait_for_completion = session.wait_for_completion
        fetch_proxy_trace = session.fetch_proxy_trace
        close = session.close

    loop = make_loop(SimpleNamespace(create=lambda *args, **kwargs: LegacySession()))
    with pytest.raises(openenv_harness.CaptureContractError, match="fetch_training_trace"):
        loop._run_session([])
    session.wait_for_completion.assert_not_called()
    session.close.assert_called_once()
