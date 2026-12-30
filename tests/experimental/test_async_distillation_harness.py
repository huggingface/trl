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

import json
import multiprocessing as mp
import queue
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import torch
from accelerate import PartialState
from datasets import Dataset
from transformers import AutoTokenizer
from transformers.testing_utils import torch_device


pytest.importorskip("openenv.core.harness.training")
pytest.importorskip("aiohttp")

from openenv.core.harness import TrainingTrace, VerifyResult

from trl.experimental.async_distillation import AsyncDistillationConfig, openenv_harness
from trl.experimental.async_distillation import async_distillation_trainer as async_distillation_trainer_module
from trl.experimental.async_distillation.async_rollout_worker import _spawn_stop_watcher

from .. import test_async_grpo_trainer
from ..testing_utils import is_ampere_or_newer
from . import test_openenv_tito


VLLM_MODEL = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
TEACHER_TOP_K = 4
TEACHER_TOKEN = 100
make_vllm_server = test_async_grpo_trainer.make_vllm_server  # the fixture, found by pytest in this module


def entry(node_id, prompt, completion, mask=None):
    return {
        "prompt_token_ids": prompt,
        "completion_token_ids": completion,
        "per_token_logps": [-0.1] * len(completion),
        "loss_mask": mask if mask is not None else [0] * len(prompt) + [1] * len(completion),
        "request": {"messages": [{"role": "user", "content": "task"}]},
        "response": {"choices": [{"message": {"role": "assistant", "content": "answer"}}]},
        "metadata": {"node_id": node_id},
    }


# The second turn extends the first: its prompt is the first turn's prompt and completion, then a tool result (5)
EXTENDING_TURNS = [entry("0", [1, 2], [3, 4], [0, 0, 1, 0]), entry("1", [1, 2, 3, 4, 5], [6, 7])]
# The second turn rewrites the history (context compaction), so it starts a new sequence
REWRITTEN_TURNS = [entry("0", [1, 2], [3, 4]), entry("1", [1, 9, 5], [6])]


class Session:
    """A remote agent session that replays a captured trace."""

    def __init__(self, entries):
        self.entries = entries
        self.closed = threading.Event()

    def wait_for_completion(self):
        return 0

    def fetch_training_trace(self):
        return TrainingTrace.from_entries(self.entries)

    def verify(self, completion):
        return VerifyResult(env_reward=0.25)

    def close(self):
        self.closed.set()


class SessionFactory:
    """Every session replays `entries`. With `entries=None`, the harness server is unreachable."""

    def __init__(self, entries, sampling=None):
        self.entries = entries
        self.sampling = sampling
        self.prompts = []

    def create(self, prompt, **kwargs):
        if self.entries is None:
            raise ConnectionError("harness server unreachable")
        self.prompts.append(prompt)
        return Session(self.entries)


class TimedOutSession(Session):
    """An agent that ran out of its time budget after the captured turns."""

    def wait_for_completion(self):
        raise TimeoutError("agent budget")


class FailedSession(Session):
    """An agent that exited non-zero, leaving a capture that is not trainable."""

    def wait_for_completion(self):
        return 1


class SequenceFactory:
    """Hands out `sessions` in order, then sessions that replay `EXTENDING_TURNS`."""

    def __init__(self, sessions, sampling=None):
        self.sessions = iter(sessions)

    def create(self, prompt, **kwargs):
        return next(self.sessions, None) or Session(EXTENDING_TURNS)


class SlowFailingFactory:
    """The harness server takes a while to answer, then fails. Records how many sessions were being created at once."""

    def __init__(self, sampling=None):
        self.lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0

    def create(self, prompt, **kwargs):
        with self.lock:
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        time.sleep(0.1)
        with self.lock:
            self.in_flight -= 1
        raise ConnectionError("harness server unreachable")


class SandboxSession(Session):
    """An agent that runs until its sandbox is closed, then fails like a remote sandbox closed under it."""

    def __init__(self, entries, started):
        super().__init__(entries)
        self.started = started

    def wait_for_completion(self):
        self.started.set()
        self.closed.wait(10)
        raise ConnectionError("sandbox closed")


class SandboxSessionFactory:
    def __init__(self, sampling=None):
        self.started = threading.Event()
        self.sessions = []

    def create(self, prompt, **kwargs):
        session = SandboxSession(EXTENDING_TURNS, self.started)
        self.sessions.append(session)
        return session


class TeacherHandler(BaseHTTPRequestHandler):
    """A vLLM teacher that scores each position with a single candidate, token `TEACHER_TOKEN + position`."""

    def do_GET(self):
        self.reply({"data": [{"id": "teacher", "max_model_len": 1000}]})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append(payload)
        positions = [{str(TEACHER_TOKEN + i): {"logprob": -0.5, "rank": 1}} for i in range(len(payload["prompt"]))]
        self.reply({"choices": [{"prompt_logprobs": positions}]})

    def reply(self, payload):
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


@pytest.fixture
def teacher_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), TeacherHandler)
    server.requests = []
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


ROW = {"prompt": [{"role": "user", "content": "task"}], "environment": "data", "teacher_id": "data"}


@pytest.fixture
def make_loop(teacher_server):
    PartialState()

    def make(harness_session_factory, teacher_ids=("data",), rows=(ROW,), max_concurrent_rollouts=2, **kwargs):
        tokenizer = AutoTokenizer.from_pretrained(VLLM_MODEL)
        return openenv_harness._HarnessRolloutLoop(
            harness_session_factory=harness_session_factory,
            model_name="test",
            dataset=Dataset.from_list(list(rows)),
            processing_class=tokenizer,
            eos_token_ids=[tokenizer.eos_token_id],
            rollout_buffer=queue.Queue(),
            model_version_value=mp.Value("i", 0),
            token_allowance=mp.Value("q", 10**12),
            heartbeat_value=mp.Value("d", 0.0),
            failed_event=threading.Event(),
            exception_info_queue=queue.Queue(),
            metrics_queue=queue.Queue(),
            max_concurrent_rollouts=max_concurrent_rollouts,
            teacher_server_urls=dict.fromkeys(teacher_ids, teacher_server.url),
            teacher_top_k=TEACHER_TOP_K,
            vllm_server_timeout=30,
            **kwargs,
        )

    return make


def run(loop, num_samples):
    """Run the loop in a thread until it queued `num_samples` samples, stop it, and return them."""
    stop_event = mp.Event()
    _spawn_stop_watcher(loop, stop_event)
    worker = threading.Thread(target=loop.run)
    worker.start()
    try:
        samples = [loop.rollout_buffer.get(timeout=30) for _ in range(num_samples)]
    finally:
        stop_event.set()
        worker.join(30)
    assert not worker.is_alive()
    return samples


def test_extending_turns_become_one_sample_scored_once(make_loop, teacher_server):
    loop = make_loop(partial(SessionFactory, EXTENDING_TURNS))
    sample = run(loop, 1)[0]
    # The tool result (5) and the first turn's untrained token (4) stay context, and both completions keep their
    # positions
    assert sample.input_ids.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert sample.completion_mask.tolist() == [0, 0, 1, 0, 0, 1, 1]
    assert sample.teacher_id == "data"
    # One teacher call per sequence, which scores from the first trained position on
    assert all(payload["prompt"] == [1, 2, 3, 4, 5, 6, 7] for payload in teacher_server.requests)
    assert teacher_server.requests[0]["model"] == "teacher"
    assert (sample.teacher_topk_ids[:2] == -1).all()
    # Each position keeps the candidates the teacher gave for that position
    assert sample.teacher_topk_ids[2:, 0].tolist() == [TEACHER_TOKEN + i for i in range(2, 7)]


def test_rewritten_history_gives_one_sample_per_sequence(make_loop):
    loop = make_loop(partial(SessionFactory, REWRITTEN_TURNS))
    samples = run(loop, 2)
    # Both sequences of a rollout reach the queue, under that rollout's prompt id
    assert [sample.input_ids.tolist() for sample in samples] == [[1, 2, 3, 4], [1, 9, 5, 6]]
    assert [sample.completion_mask.tolist() for sample in samples] == [[0, 0, 1, 1], [0, 0, 0, 1]]
    assert samples[0].prompt_id == samples[1].prompt_id


def test_each_environment_uses_its_own_factory(make_loop):
    factories = {"data": partial(SessionFactory, EXTENDING_TURNS), "code": partial(SessionFactory, REWRITTEN_TURNS)}
    loop = make_loop(
        factories, teacher_ids=("data", "code"), rows=[{**ROW, "environment": "code", "teacher_id": "code"}]
    )
    samples = run(loop, 2)
    # The sessions of the `code` factory replay the rewritten history
    assert [sample.input_ids.tolist() for sample in samples] == [[1, 2, 3, 4], [1, 9, 5, 6]]
    assert [sample.teacher_id for sample in samples] == ["code", "code"]


def test_agent_owned_loop_gets_the_training_sampling(make_loop):
    loop = make_loop(partial(SessionFactory, EXTENDING_TURNS), temperature=0.8)
    assert loop._factory.sampling == openenv_harness.training_sampling({"temperature": 0.8})


def test_loop_owning_capture_rejects_truncated_sampling(make_loop):
    with pytest.raises(ValueError, match="full vocabulary"):
        make_loop(partial(SessionFactory, EXTENDING_TURNS), top_p=0.95, top_k=512)


def test_invalid_capture_reaches_worker_failure_channel(make_loop):
    entries = [{**EXTENDING_TURNS[0], "loss_mask": [1, 1, 1, 1]}]
    loop = make_loop(partial(SessionFactory, entries))
    with pytest.raises(openenv_harness.CaptureContractError):
        loop.run()
    assert loop._failed_event.is_set()
    name, message, traceback = loop._exception_info_queue.get_nowait()
    assert name == "CaptureContractError" and message and "fetch_training_trace" in traceback
    assert loop.rollout_buffer.empty()


def test_persistent_session_failures_stop_the_worker(make_loop):
    loop = make_loop(partial(SessionFactory, None), max_session_failures_per_slot=1, max_session_backoff_s=0)
    # 1 failure per slot x 2 slots
    with pytest.raises(RuntimeError, match="2 harness sessions in a row were unscorable"):
        loop.run()
    assert loop._failed_event.is_set()
    assert loop.rollout_buffer.empty()


def test_failures_from_the_start_run_concurrently(make_loop):
    factory = SlowFailingFactory()
    loop = make_loop(
        lambda sampling: factory,
        max_concurrent_rollouts=4,
        max_session_failures_per_slot=2,
        max_session_backoff_s=0.05,
    )
    with pytest.raises(RuntimeError, match="harness sessions in a row were unscorable"):
        loop.run()
    # A failed session yields no tokens, which must not hold the other slots back as if no rollout had finished
    assert factory.max_in_flight > 1
    assert loop._tokens_per_rollout == 0


def test_timed_out_session_trains_its_captured_turns(make_loop):
    loop = make_loop(partial(SequenceFactory, [TimedOutSession(EXTENDING_TURNS)]))
    sample = run(loop, 1)[0]
    assert sample.input_ids.tolist() == [1, 2, 3, 4, 5, 6, 7]
    assert sample.completion_mask.tolist() == [0, 0, 1, 0, 0, 1, 1]
    payloads = []
    while not loop._metrics_queue.empty():
        payloads.append(loop._metrics_queue.get_nowait())
    timed_out = [payload["rollout/timed_out_frac"] for payload in payloads if "rollout/timed_out_frac" in payload]
    assert sum(num for num, _ in timed_out) == 1


def test_failed_agent_with_untrainable_capture_is_dropped(make_loop, caplog):
    untrainable = [{**EXTENDING_TURNS[0], "loss_mask": [1, 1, 1, 1]}]
    sessions = [Session(EXTENDING_TURNS), FailedSession(untrainable)]
    loop = make_loop(partial(SequenceFactory, sessions), max_session_backoff_s=0)
    with caplog.at_level("WARNING"):
        samples = run(loop, 2)
    # The capture would stop the worker after a successful agent, after a failed one it is dropped
    assert not loop._failed_event.is_set()
    assert "capture of failed rollout (exit code 1) rejected" in caplog.text
    assert [sample.input_ids.tolist() for sample in samples] == [[1, 2, 3, 4, 5, 6, 7]] * 2
    # The dropped rollout does not lower the tokens per rollout
    assert loop._tokens_per_rollout == 7


@pytest.mark.parametrize(
    "factories, row, match",
    [
        pytest.param(None, {**ROW, "teacher_id": "math"}, "teacher_id='math'", id="unknown-teacher"),
        pytest.param(None, {"prompt": ROW["prompt"]}, "teacher_id=None", id="missing-teacher"),
        pytest.param(("data", "code"), {**ROW, "environment": "math"}, "environment='math'", id="unknown-environment"),
        pytest.param(
            ("data", "code"),
            {"prompt": ROW["prompt"], "teacher_id": "data"},
            "environment=None",
            id="missing-environment",
        ),
    ],
)
def test_misconfigured_row_fails_before_its_session(make_loop, factories, row, match):
    factory = SessionFactory(EXTENDING_TURNS)
    if factories is None:
        harness_session_factory = lambda sampling: factory  # noqa: E731
    else:
        harness_session_factory = {name: (lambda sampling: factory) for name in factories}
    loop = make_loop(harness_session_factory, teacher_ids=("data", "code"), rows=[row])
    with pytest.raises(ValueError, match=match):
        loop.run()
    assert factory.prompts == []


def test_sessions_closed_on_stop_are_dropped_without_a_warning(make_loop, caplog):
    loop = make_loop(SandboxSessionFactory)
    factory = loop._factory
    stop_event = mp.Event()
    _spawn_stop_watcher(loop, stop_event)
    worker = threading.Thread(target=loop.run)
    with caplog.at_level("WARNING"):
        worker.start()
        assert factory.started.wait(10)
        stop_event.set()
        worker.join(10)
    assert not worker.is_alive()
    assert all(session.closed.is_set() for session in factory.sessions)
    assert loop.rollout_buffer.empty()
    assert "harness rollout failed" not in caplog.text


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
def test_harness_trainer_with_vllm_produces_samples_from_sessions(
    tmp_path, make_vllm_server, teacher_server, monkeypatch
):
    server = make_vllm_server(VLLM_MODEL)
    monkeypatch.setattr(
        async_distillation_trainer_module,
        "WeightTransferClient",
        partial(test_async_grpo_trainer.InProcessWeightTransferClient, server),
    )
    factory = partial(test_openenv_tito.CaptureSessionFactory, server.url, VLLM_MODEL)
    trainer = openenv_harness.HarnessAsyncDistillationTrainer(
        model=VLLM_MODEL,
        harness_session_factory=factory,
        args=AsyncDistillationConfig(
            output_dir=str(tmp_path / "out"),
            max_steps=1,
            max_concurrent_rollouts=4,
            vllm_server_base_url=server.url,
            teacher_server_urls={"default": teacher_server.url},
            teacher_top_k=TEACHER_TOP_K,
            report_to="none",
        ),
        train_dataset=Dataset.from_dict({"prompt": [[{"role": "user", "content": "Count to ten."}]] * 4}),
    )
    prompt_ids = trainer.processing_class.apply_chat_template(
        [{"role": "user", "content": "Count to ten."}], add_generation_prompt=True, tokenize=True, return_dict=False
    )
    trainer.rollout_worker.start()
    try:
        samples = [trainer.rollout_queue.get(timeout=120) for _ in range(4)]
    finally:
        trainer.rollout_worker.stop()
    for sample in samples:
        trained = sample.completion_mask.astype(bool)
        assert trained.any()
        assert sample.input_ids[: len(prompt_ids)].tolist() == prompt_ids
        assert not trained[: len(prompt_ids)].any()
        assert sample.teacher_id == "default"
        # The teacher scored every position from the first trained token on, and nothing before it
        start = trained.argmax()
        assert (sample.teacher_topk_ids[:start] == -1).all()
        assert sample.teacher_topk_ids[start:, 0].tolist() == [
            TEACHER_TOKEN + i for i in range(start, len(sample.input_ids))
        ]
