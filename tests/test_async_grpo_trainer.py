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
import contextlib
import copy
import dataclasses
import functools
import itertools
import json
import math
import multiprocessing as mp
import os
import queue
import select
import socket
import threading
import time
from collections import OrderedDict, defaultdict
from collections.abc import Callable
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import MethodType, SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
import pytest
import torch
import transformers
from accelerate import PartialState
from accelerate.utils.memory import release_memory
from datasets import Dataset, DatasetDict, load_dataset
from huggingface_hub import hf_hub_download
from packaging.version import Version
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
)
from transformers.testing_utils import torch_device
from transformers.utils import is_peft_available


pytest.importorskip("transformers", minversion="5.2.0")
pytest.importorskip("requests")  # the trainer talks to the vLLM server through it

from trl import AsyncGRPOConfig, AsyncGRPOTrainer
from trl.chat_template_utils import _SUPPORTS_RESPONSE_TEMPLATE
from trl.generation import weight_transfer as weight_transfer_module
from trl.generation.weight_transfer import WeightTransferClient
from trl.kernels.tree_indexed_attention import (
    tree_prepare_compression_groups,
    tree_select_compression_indices,
    tree_select_indexer_tokens,
    tree_shift_right_ignore_eos,
)
from trl.trainer import async_grpo_trainer as async_grpo_trainer_module
from trl.trainer.async_grpo_trainer import (
    TREE_ATTENTION,
    AsyncRolloutLoop,
    AsyncRolloutWorker,
    DataCollatorForRollout,
    Rollout,
    RolloutGroup,
    RolloutQueueDataset,
    RolloutSample,
    TokenBudgetBatcher,
    TrainingSequence,
    TreeRow,
    TurnRecord,
    _chain_to_sequences,
    _common_prefix_len,
    _iter_vllm_named_params,
    _MetricWindow,
    _reduce_metric,
    _spawn_stop_watcher,
    patch_tree_ops,
    round_lora_rank,
    save_lora_adapter,
    select_adapter_sync,
    unpad_tree,
    validate_lora_for_vllm_sync,
)
from trl.trainer.base_trainer import _BaseTrainer

from .testing_utils import (
    TrlTestCase,
    is_ampere_or_newer,
    is_bf16_supported,
    require_bitsandbytes,
    require_peft,
    require_response_parsing,
    require_torch_accelerator,
    require_triton,
    require_vllm,
)


if is_peft_available():
    import peft
    from peft import LoraConfig, PrefixTuningConfig, get_peft_model


# Tree packing refuses gated DeltaNet layers (Qwen3.5) before transformers 5.15 (see #8406)
_GATED_DELTANET_BEFORE_5_15 = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.15.0"),
    reason="Tree packing of gated DeltaNet layers requires transformers>=5.15.0",
)
_LFM2_CONV_BEFORE_5_22 = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.22.0"),
    reason="Tree packing of LFM2's short convolution layers requires transformers>=5.22.0",
)
_INDEXED_ATTENTION_BEFORE_5_27 = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.27.0"),
    reason="Tree packing of indexed attention layers requires transformers>=5.27.0",
)
_INKLING2_BEFORE_5_27_1 = pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.27.1"),
    reason="Tree packing of Inkling 2 requires transformers>=5.27.1",
)


# The reward functions, tools and environments of the tests are module-level: the rollout worker runs them in a
# spawned process, which unpickles them by import path.
def multiply_tool(a: int, b: int) -> int:
    """
    Multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    return a * b


async def async_multiply_tool(a: int, b: int) -> int:
    """
    Asynchronously multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    return a * b


def unique_letters_reward(completions, **kwargs):
    """Reward function that rewards completions with more unique letters."""
    return [float(len(set(completion[0]["content"]))) for completion in completions]


async def async_unique_letters_reward(completions, **kwargs):
    """Async Reward function that rewards completions with more unique letters."""
    return [float(len(set(completion[0]["content"]))) for completion in completions]


class AsyncCallableReward:
    """Async reward function written as a callable class."""

    async def __call__(self, completions, **kwargs):
        return [float(completion[0]["content"].count(" ")) for completion in completions]


def distance_to_value_reward(completions, some_values, **kwargs):
    """Reward function that rewards completions with lengths closer to the values in some_values."""
    return [
        float(abs(len(completion[0]["content"]) - value))
        for completion, value in zip(completions, some_values, strict=True)
    ]


def wrong_length_reward(completions, **kwargs):
    return [1.0]  # too few: one reward is expected per completion


def first_none_reward(completions, **kwargs):
    # None for the first completion of each group only: a group whose rewards are all None is dropped, and with every
    # group dropped no step completes
    return [None] + [float(i) for i in range(1, len(completions))]


def str_length_reward(completions, **kwargs):
    """Reward function that rewards longer completions, whatever their format."""
    return [float(len(str(completion))) for completion in completions]


def lookup_tool(query: str) -> list:
    """
    Looks up the items matching a query.

    Args:
        query: What to look up.

    Returns:
        The matching items, as text content blocks.
    """
    return [{"type": "text", "text": "crate"}]


def screenshot_tool() -> str:
    """Simple text-returning tool."""
    return "The image shows a red square."


def screenshot_image_tool() -> list:
    """
    Takes a screenshot and returns it.

    Returns:
        A list of content blocks with the screenshot image.
    """
    from PIL import Image as PILImage

    img = PILImage.new("RGB", (64, 64), color="red")
    return [{"type": "image", "image": img}, {"type": "text", "text": "Here is the screenshot"}]


def record(key: str, value):
    """Append `value` under `key` to the file `TRL_TEST_RECORD` names.

    Tools and environments run in the rollout worker's process, so they report what they see through a file rather than
    through the test's variables.
    """
    with open(os.environ["TRL_TEST_RECORD"], "a") as f:
        f.write(json.dumps([key, value]) + "\n")


def recorded(path: str) -> dict[str, list]:
    """Read back what [`record`] wrote to `path`, as `{key: [value, ...]}`."""
    records = defaultdict(list)
    with open(path) as f:
        for line in f:
            key, value = json.loads(line)
            records[key].append(value)
    return records


class ScriptedTurns:
    """A [`TransformersVLLMServer`] script that answers each prompt with a completion written as text.

    The k-th first turn of a prompt gets `first_turns[k % len(first_turns)]`, and a turn after a tool result gets
    `after_tool`.

    Args:
        tokenizer ([`~transformers.PreTrainedTokenizerBase`]):
            Tokenizer of the served model.
        first_turns (`list[str]` or `Callable[[str], list[str]]`):
            Completions of the first turn, or a function of the prompt's text returning them.
        after_tool (`str`, *optional*, defaults to `"Done!<|im_end|>"`):
            Completion of a turn after a tool result.
        tool_response_marker (`str`, *optional*, defaults to `"<tool_response>"`):
            Text the chat template renders a tool result with, which tells the turns apart.

    Attributes:
        turns_after_tool (`int`):
            Number of turns answered after a tool result.
    """

    def __init__(self, tokenizer, first_turns, after_tool="Done!<|im_end|>", tool_response_marker="<tool_response>"):
        self.tokenizer = tokenizer
        self.first_turns = first_turns
        self.after_tool = after_tool
        self.tool_response_marker = tool_response_marker
        self.seen = defaultdict(int)
        self.turns_after_tool = 0

    def __call__(self, prompt_ids: list[int]) -> list[int]:
        prompt = self.tokenizer.decode(prompt_ids)
        if self.tool_response_marker in prompt:
            self.turns_after_tool += 1
            text = self.after_tool
        else:
            first_turns = self.first_turns(prompt) if callable(self.first_turns) else self.first_turns
            text = first_turns[self.seen[prompt] % len(first_turns)]
            self.seen[prompt] += 1
        return self.tokenizer(text, add_special_tokens=False).input_ids


class CounterEnvironment:
    def reset(self, **kwargs):
        record("reset_counter", kwargs)
        return "Count."

    def increment(self, step: int) -> int:
        """
        Increment the internal counter.

        Args:
            step: Value to add to the counter.

        Returns:
            The updated counter value.
        """
        record("increment", step)
        return step


class EchoEnvironment:
    def reset(self, **kwargs):
        record("reset_echo", kwargs)
        return "Echo."

    def shout(self, text: str) -> str:
        """
        Shout the given text.

        Args:
            text: Text to shout.

        Returns:
            The text in upper case.
        """
        record("shout", text)
        return text.upper()


class ZipEnvironment:
    def reset(self, **kwargs):
        return "Give the zip code."

    def submit(self, answer: str) -> str:
        """
        Submit the zip code.

        Args:
            answer: The zip code.

        Returns:
            A confirmation.
        """
        record("zip", answer)
        return "ok"


class CountEnvironment:
    def reset(self, **kwargs):
        return "Count."

    def submit(self, answer: int) -> str:
        """
        Submit the count.

        Args:
            answer: The count.

        Returns:
            A confirmation.
        """
        record("count", answer)
        return "ok"


class IncrementEnvironment:
    def reset(self, **kwargs):
        self._counter = 0

    def increment(self, step: int) -> int:
        """
        Increment the internal counter.

        Args:
            step: Value to add to the counter.

        Returns:
            The updated counter value.
        """
        self._counter += step
        return self._counter


class IncrementRewardEnvironment(IncrementEnvironment):
    def get_reward(self) -> float:
        return float(self._counter)


class PropertyEnvironment:
    def __init__(self):
        self.is_reset = False

    def reset(self, **kwargs):
        self.is_reset = True

    @property
    def reward(self) -> float:
        if self.is_reset:
            raise RuntimeError("`reward` must not be evaluated while discovering tools")
        return 0.0

    def echo(self, text: str) -> str:
        """
        Echo the text back.

        Args:
            text: Text to echo.

        Returns:
            The text, unchanged.
        """
        return text


class ScoredEnvironment:  # owns its reward
    def reset(self, **kwargs): ...

    def act(self, x: int) -> int:
        """
        Act.

        Args:
            x: A value.

        Returns:
            The value.
        """
        return x

    def get_reward(self) -> float:
        return 1.0


class GuessTheWordEnvironment:
    def reset(self, **kwargs):
        return "Guess the 5-letter word."  # the env owns the data and returns the prompt


class _StubRolloutWorker:
    """Minimal rollout worker stub for testing the trainer in isolation."""

    def __init__(
        self,
        config,
        *,
        dataset,
        processing_class,
        samples_per_weight_sync: int = 10,
        fork_k: int = 1,
        drop_every: int = 0,
        **kwargs,
    ):
        self.rollout_buffer = queue.Queue()
        self.token_allowance = mp.Value("q", 0)
        self._loop_kwargs = {"dataset_start_index": 0, **kwargs}
        self._candidate_sets = config.top_k > 0
        self._samples_per_weight_sync = samples_per_weight_sync
        self._model_version = 0
        self._fork_k = fork_k
        self._drop_every = drop_every
        self._model = None
        self._sample_iter = self._make_sample_iter(processing_class, dataset, config.num_generations)

    def _sample(self, tokenizer, ids, n_prompt):
        """The sampler is the initial model: per completion token its log-prob, candidate set and top log-probs."""
        if self._model is None:
            config = AutoConfig.from_pretrained(tokenizer.name_or_path)
            loader = AutoModelForImageTextToText if config.get_text_config() is not config else AutoModelForCausalLM
            self._model = loader.from_pretrained(tokenizer.name_or_path)
        with torch.no_grad():
            log_p = self._model(torch.tensor([ids])).logits[0, n_prompt - 1 : -1].float().log_softmax(-1)
        old_log_probs, sampling_mask, sampler_ids, sampler_log_probs = (
            [0.0] * n_prompt,
            [[] for _ in range(n_prompt)],
            [[-1, -1]] * n_prompt,
            [[-math.inf, -math.inf]] * n_prompt,
        )
        for token, row in zip(ids[n_prompt:], log_p, strict=True):
            candidates = [token, (token + 1) % len(row), (token + 2) % len(row)] if self._candidate_sets else []
            if candidates:  # a top-k sampler: the token and the two next ids, renormalized over them
                row = torch.full_like(row, -math.inf).index_put_(
                    (torch.tensor(candidates),), row[candidates].log_softmax(-1)
                )
            top = row.topk(2)
            old_log_probs.append(row[token].item())
            sampling_mask.append(candidates)
            sampler_ids.append(top.indices.tolist())
            sampler_log_probs.append(top.values.tolist())
        return old_log_probs, sampling_mask, np.array(sampler_ids), np.array(sampler_log_probs, dtype=np.float32)

    def _make_sample_iter(self, tokenizer, dataset, num_generations):
        for group_id, row in enumerate(itertools.cycle(dataset)):
            if self._drop_every and group_id % self._drop_every == 0:
                yield group_id  # a zero-advantage group: the worker sends only its id
                continue
            completions = [
                [{"role": "assistant", "content": f"{row['completion'][0]['content']} {idx}"}]
                for idx in range(num_generations)
            ]
            prompt_completions = [row["prompt"] + completion for completion in completions]
            prompt_ids = tokenizer.apply_chat_template(
                row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False
            )
            prompt_completion_ids = tokenizer.apply_chat_template(
                prompt_completions, tokenize=True, add_generation_prompt=False, return_dict=False
            )
            rewards = np.arange(num_generations, dtype=float)  # distinct rewards, so the advantages are finite
            advantages = (rewards - rewards.mean()) / rewards.std()
            for idx in range(num_generations):
                completion_ids = prompt_completion_ids[idx][len(prompt_ids) :]
                old_log_probs, sampling_mask, sampler_ids, sampler_log_probs = self._sample(
                    tokenizer, prompt_ids + completion_ids, len(prompt_ids)
                )
                sample = RolloutSample(
                    prompt=row["prompt"],
                    completion=completions[idx],
                    input_ids=np.array(prompt_ids + completion_ids, dtype=np.int64),
                    completion_mask=np.array([0] * len(prompt_ids) + [1] * len(completion_ids), dtype=np.int64),
                    old_log_probs=np.array(old_log_probs, dtype=np.float32),
                    sampling_mask=np.fromiter(itertools.chain.from_iterable(sampling_mask), dtype=np.int64),
                    sampling_mask_counts=np.fromiter(map(len, sampling_mask), dtype=np.int64),
                    sampler_ids=sampler_ids,
                    sampler_log_probs=sampler_log_probs,
                    advantage=float(advantages[idx]),
                    model_version=self._model_version,
                    group_id=group_id,
                    metrics={"reward": float(rewards[idx]), "reward_group_std": float(rewards.std())},
                )
                # fork_k rows per generation, all sharing this group_id: mimics message-mode forking a
                # conversation into several training rows. Only the shared group_id matters for the epoch
                # count, so identical duplicates are enough here (row shapes are covered by the reconciler tests).
                for _ in range(self._fork_k):
                    yield sample

    def _fill_queue(self):
        for _ in range(self._samples_per_weight_sync):
            self.rollout_buffer.put(next(self._sample_iter))

    def start(self):
        self._fill_queue()

    def update_model_version(self, model_version):
        self._model_version = model_version
        self._fill_queue()

    def stop(self):
        pass

    def get_metrics(self, timeout):
        return {}

    def check_health(self, stale_after_s):
        pass


@pytest.fixture
def stub_rollout_worker(monkeypatch):
    monkeypatch.setattr(async_grpo_trainer_module, "AsyncRolloutWorker", _StubRolloutWorker)


class _StubWeightTransfer:
    """No-op weight transfer for testing the trainer without a real vLLM server."""

    def __init__(self, **kwargs):
        pass

    def init_weight_transfer(self):
        pass

    def pause(self):
        pass

    def send_weights(self, iterator):
        for _ in iterator:  # drain the param stream like the real client does
            pass

    def resume(self):
        pass

    def destroy(self):
        pass


class TransformersVLLMServer:
    """Answers the vLLM endpoints the rollout worker and OpenEnv's capture proxy call, generating with transformers,
    and takes the trainer's weight syncs.

    `vllm serve` takes minutes to start and an accelerator of its own. This server loads the model in seconds and
    shares the trainer's accelerator. It listens on a local port from a thread of the test process, so the rollout
    worker, which runs in a spawned child process, reaches it over HTTP like the real server.

    The trainer's weight syncs reach it through [`InProcessWeightTransferClient`], which the `make_vllm_server` fixture
    hands the trainer in place of [`WeightTransferClient`]. Its adapter syncs reach it over HTTP: it keeps the adapters
    as vLLM does, but generates without them.

    Args:
        model_id (`str`):
            The model to serve, the trainer's.
        logprobs_mode (`str`, *optional*, defaults to `"processed_logprobs"`):
            Whether to report the sampling distribution or the raw policy log-probabilities.

    Attributes:
        script (`Callable[[list[int]], list[int]]`, *optional*):
            Set it to answer each request with the completion `script(prompt_ids)` returns instead of sampling one, for
            the tests whose rollouts must follow a fixed path, like a tool call.
        lora_config (`dict`, *optional*):
            What `/server_info` reports under `lora_config`. Set it before the trainer is built: the trainer reads it
            to choose between syncing the adapter and syncing the merged weights. `None` is a server started without
            `--enable-lora`, which also has no `/v1/load_lora_adapter`.
        loaded (`OrderedDict[str, str]`):
            Adapter name to path, oldest first. This is the LRU order vLLM's `LRUCacheLoRAModelManager` evicts in.
        evicted (`list[str]`):
            Adapters silently dropped because a load arrived with `loaded` already at `max_loras`. A real server does
            exactly this rather than reject the load, which is why `select_adapter_sync` sizes `--max-loras` for it.
        paused (`bool`):
            Whether `/pause` has been called more recently than `/resume`.
        on_load (`Callable[[str, str], None]`, *optional*):
            Called as `on_load(name, path)` the moment a load is accepted, before the response is returned: the one
            place a test can observe the trainer's state at load time.
        on_unload (`Callable[[str], None]`, *optional*):
            Called as `on_unload(name)` when an unload arrives, before the adapter is dropped: the one place a test can
            observe the trainer's state at unload time.
    """

    def __init__(self, model_id: str, logprobs_mode: str = "processed_logprobs"):
        self.model_id = model_id
        self.logprobs_mode = logprobs_mode
        self.generation_requests = 0
        config = AutoConfig.from_pretrained(model_id)
        loader = AutoModelForImageTextToText if config.get_text_config() is not config else AutoModelForCausalLM
        self.model = loader.from_pretrained(model_id, dtype=torch.bfloat16).to(torch_device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.script = None
        self.lora_config = None
        self.loaded: OrderedDict[str, str] = OrderedDict()
        self.evicted: list[str] = []
        self.paused = False
        self.on_load = None
        self.on_unload = None
        # As `vllm serve --max-model-len 512`. The trainer sizes its micro-batches from it, and at the model's context
        # length, one would wait for about a thousand samples
        self.max_model_len = 512
        self.generate_lock = threading.Lock()  # the requests share one model
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        # `server_close` then joins the request threads: one still generating when the process exits aborts it
        self.httpd.daemon_threads = False
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def get(self, path: str) -> tuple[int, object]:
        if path == "/health":
            return 200, {}
        if path == "/v1/models":
            return 200, {"data": [{"id": self.model_id, "max_model_len": self.max_model_len}]}
        if path == "/metrics":
            # No KV cache bounds this server, so it reports room for 1024 requests at full length
            return 200, "\n".join(
                [
                    f'vllm:cache_config_info{{kv_cache_size_tokens="{1024 * self.max_model_len}"}} 1.0',
                    'vllm:kv_cache_usage_perc{engine="0"} 0.0',
                    'vllm:num_requests_running{engine="0"} 0.0',
                    'vllm:num_requests_waiting{engine="0"} 0.0',
                    'vllm:num_preemptions_total{engine="0"} 0.0',
                ]
            )
        # With top-k or top-p, the worker first checks that the server returns the candidate set of each sampled token
        if path == "/version":
            # vLLM >= 0.28 returns it; the generate log-probs below take the shape of vLLM >= 0.32
            return 200, {"version": "0.33.0"}
        if path == "/server_info":
            return 200, {
                "vllm_config": {
                    "model_config": {"return_sampling_mask": True, "logprobs_mode": self.logprobs_mode},
                    "lora_config": self.lora_config,
                    "parallel_config": {"data_parallel_size": 1},
                }
            }
        if path == "/inference/v1/generate":
            # Registered as POST only, so a GET answers 405, as both the Python and the Rust frontend do
            return 405, {"detail": "Method Not Allowed"}
        return 404, {"detail": "Not Found"}

    def post(self, path: str, body: dict) -> tuple[int, object]:
        if path in ("/v1/completions", "/v1/chat/completions", "/inference/v1/generate"):
            self.generation_requests += 1
        if path == "/v1/completions":
            completion_ids, logprobs, _ = self.generate(body["prompt"], body)
            top = logprobs.topk(body["logprobs"])
            return 200, {
                "choices": [
                    {
                        "token_ids": completion_ids.tolist(),
                        "logprobs": {
                            "token_logprobs": logprobs.gather(-1, completion_ids[:, None]).squeeze(-1).tolist(),
                            "top_logprobs": [
                                {f"token_id:{i}": logprob for i, logprob in zip(ids, values, strict=True)}
                                for ids, values in zip(top.indices.tolist(), top.values.tolist(), strict=True)
                            ],
                        },
                    }
                ]
            }
        if path == "/v1/chat/completions":
            prompt_ids = self.tokenizer.apply_chat_template(
                body["messages"], add_generation_prompt=True, tokenize=True, return_dict=False
            )
            completion_ids, logprobs, _ = self.generate(prompt_ids, body)
            return 200, {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": self.tokenizer.decode(completion_ids, skip_special_tokens=True),
                        },
                        # With `logprobs=True` and `top_logprobs=0`, as OpenEnv's capture proxy asks
                        "logprobs": {
                            "content": [
                                {"logprob": logprob}
                                for logprob in logprobs.gather(-1, completion_ids[:, None]).squeeze(-1).tolist()
                            ]
                        },
                        "finish_reason": "length" if len(completion_ids) == body["max_tokens"] else "stop",
                        "token_ids": completion_ids.tolist(),
                    }
                ],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(completion_ids),
                    "total_tokens": len(prompt_ids) + len(completion_ids),
                },
                "prompt_token_ids": prompt_ids,
            }
        if path == "/inference/v1/generate":
            completion_ids, logprobs, sampling_logprobs = self.generate(body["token_ids"], body["sampling_params"])
            top = logprobs.topk(body["sampling_params"]["logprobs"])
            return 200, {
                "choices": [
                    {
                        "token_ids": completion_ids.tolist(),
                        "logprobs": {
                            "content": [
                                {
                                    "logprob": logprob,
                                    # The shape vLLM >= 0.32 returns (vllm-project/vllm#58181)
                                    "top_logprobs": [
                                        {"token_id": i, "logprob": value}
                                        for i, value in zip(ids, values, strict=True)
                                        if value > -math.inf
                                    ],
                                }
                                for logprob, ids, values in zip(
                                    logprobs.gather(-1, completion_ids[:, None]).squeeze(-1).tolist(),
                                    top.indices.tolist(),
                                    top.values.tolist(),
                                    strict=True,
                                )
                            ]
                        },
                        # The candidate set of each token: the ids the truncation kept
                        "sampling_mask": [row.isfinite().nonzero().squeeze(-1).tolist() for row in sampling_logprobs],
                    }
                ]
            }
        if path == "/pause":
            self.paused = True
            return 200, {}
        if path == "/resume":
            self.paused = False
            return 200, {}
        # Without `--enable-lora` (and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=1`) the adapter endpoints are not registered
        if path == "/v1/load_lora_adapter" and self.lora_config is not None:
            return self.load_lora_adapter(body["lora_name"], body["lora_path"], body.get("load_inplace", False))
        if path == "/v1/unload_lora_adapter" and self.lora_config is not None:
            if self.on_unload is not None:
                self.on_unload(body["lora_name"])
            self.loaded.pop(body["lora_name"], None)
            return 200, "Success"
        return 404, {"detail": "Not Found"}

    def load_lora_adapter(self, name: str, path: str, load_inplace: bool) -> tuple[int, object]:
        # `_check_load_lora_adapter_request`: a repeated name is rejected unless the caller asked to load in place.
        if name in self.loaded and not load_inplace:
            return 400, {
                "error": {
                    "message": f"The lora adapter '{name}' has already been loaded. If you want to load the adapter "
                    "in place, set 'load_inplace' to True.",
                    "type": "InvalidUserInput",
                }
            }
        # `add_lora` validates eagerly: the engine reads the directory before the request is answered, so a path the
        # server cannot see is a 404 here, not a 200 followed by an engine death.
        if not os.path.isfile(os.path.join(path, "adapter_config.json")):
            return 404, {"error": {"message": f"Loading lora {name} failed: No adapter found for {path}"}}
        # `LRUCacheLoRAModelManager.add_adapter`: at capacity the oldest adapter is removed, silently.
        if name not in self.loaded and len(self.loaded) >= self.lora_config["max_loras"]:
            self.evicted.append(self.loaded.popitem(last=False)[0])
        self.loaded.pop(name, None)  # re-insert at the end: a load touches the LRU order
        self.loaded[name] = path
        if self.on_load is not None:
            self.on_load(name, path)
        return 200, f"Success: LoRA adapter '{name}' added successfully."

    def generate(
        self, prompt_ids: list[int], sampling_params: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a completion of `prompt_ids`.

        Returns:
            `tuple[torch.Tensor, torch.Tensor, torch.Tensor]`:
                The completion's token ids and per-position vocabulary log-probabilities, before or after sampling
                transformations according to `logprobs_mode`, and the log-probabilities of the sampling distribution.
        """
        prompt_ids = torch.tensor([prompt_ids], device=self.model.device)
        if self.script is not None:
            with torch.no_grad():
                completion_ids = torch.tensor(self.script(prompt_ids[0].tolist()), device=self.model.device)
                logits = self.model(torch.cat([prompt_ids[0], completion_ids])[None]).logits[
                    0, prompt_ids.shape[1] - 1 : -1
                ]
            temperature = sampling_params["temperature"] if self.logprobs_mode == "processed_logprobs" else 1.0
            logprobs = (logits.float() / temperature).log_softmax(-1)
            return completion_ids, logprobs, logprobs
        output = self.model.generate(
            prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            do_sample=True,
            max_new_tokens=min(sampling_params["max_tokens"], self.max_model_len - prompt_ids.shape[1]),
            temperature=sampling_params["temperature"],
            top_p=sampling_params["top_p"],
            top_k=max(sampling_params["top_k"], 0),  # vLLM also disables it with -1
            min_p=sampling_params.get("min_p"),
            repetition_penalty=sampling_params["repetition_penalty"],
            output_scores=True,
            return_dict_in_generate=True,
        )
        completion_ids = output.sequences[0, prompt_ids.shape[1] :]
        logprobs = torch.cat(output.scores).float().log_softmax(-1)
        if self.logprobs_mode == "raw_logprobs":
            # Sampling still uses temperature, but a raw-logprobs server reports the unmodified policy distribution.
            with torch.no_grad():
                logits = self.model(output.sequences).logits[0, prompt_ids.shape[1] - 1 : -1]
            return completion_ids, logits.float().log_softmax(-1), logprobs
        return completion_ids, logprobs, logprobs

    def _handler(self):
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.reply(*server.get(urlsplit(self.path).path))

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with server.generate_lock:
                    # As vLLM, skip a request whose client has disconnected (#8378)
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                        return
                    status, payload = server.post(urlsplit(self.path).path, json.loads(body or "{}"))
                # The client can also disconnect while the server generates (#8378)
                with contextlib.suppress(BrokenPipeError):
                    self.reply(status, payload)

            def reply(self, status, payload):
                is_text = isinstance(payload, str)
                data = (payload if is_text else json.dumps(payload)).encode()
                self.send_response(status)
                self.send_header("Content-Type", "text/plain" if is_text else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format, *args):
                pass  # one line per request otherwise

        return Handler


class InProcessWeightTransferClient:
    """Copies the trainer's weight syncs into a [`TransformersVLLMServer`]'s model, in place of [`WeightTransferClient`],
    which streams them to vLLM over NCCL and so needs vLLM installed and one device per rank.

    It takes the arguments of [`WeightTransferClient`], so the trainer builds it the same way, and checks each weight
    it receives against the manifest the trainer declared. Like vLLM, it takes the weights in their checkpoint layout,
    and loads them as transformers loads a checkpoint. Unlike vLLM, it also accepts them under their transformers
    names, which `test_weight_sync_streams_every_weight` checks against the checkpoint.
    """

    def __init__(self, server: TransformersVLLMServer, *, vllm_client, weight_update_info, compute_dtype=None):
        assert vllm_client.server_url == server.url
        self.server = server
        self.shapes = dict(zip(weight_update_info["names"], weight_update_info["shapes"], strict=True))
        self.weights = server.model.state_dict()  # parameters and persistent buffers, sharing storage

    def init_weight_transfer(self):
        pass

    def pause(self):
        pass  # `send_weights` holds the generation lock instead

    def send_weights(self, iterator):
        received = {}
        for name, tensor in iterator:
            assert list(tensor.shape) == self.shapes[name], f"{name} does not match the manifest"
            received[name] = tensor.clone()
        model = self.server.model
        config = copy.deepcopy(model.config)
        config.quantization_config = None  # the trainer sends quantized models dequantized
        loaded, loading_info = type(model).from_pretrained(
            None, config=config, state_dict=received, dtype=model.dtype, output_loading_info=True
        )
        assert not loading_info["missing_keys"] and not loading_info["unexpected_keys"], loading_info
        with self.server.generate_lock, torch.no_grad():
            for name, tensor in loaded.state_dict().items():
                self.weights[name].copy_(tensor)

    def resume(self):
        pass

    def destroy(self):
        pass


@pytest.fixture
def make_vllm_server(monkeypatch):
    """Starts a [`TransformersVLLMServer`], as `vllm serve <model_id>` would. The trainer's rollout worker generates
    from it, and the trainer's weight syncs go to it through an [`InProcessWeightTransferClient`].

    Call it with the model id. The server shuts down when the test ends.
    """
    servers = []

    def make(model_id: str, logprobs_mode: str = "processed_logprobs") -> TransformersVLLMServer:
        server = TransformersVLLMServer(model_id, logprobs_mode=logprobs_mode)
        servers.append(server)
        monkeypatch.setattr(
            async_grpo_trainer_module, "WeightTransferClient", functools.partial(InProcessWeightTransferClient, server)
        )
        return server

    yield make
    for server in servers:
        server.close()


@pytest.fixture
def stub_weight_transfer(monkeypatch):
    monkeypatch.setattr(async_grpo_trainer_module, "WeightTransferClient", _StubWeightTransfer)


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
class TestAsyncGRPOTrainer(TrlTestCase):
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_init_minimal(self):
        # Test that AsyncGRPOTrainer can be instantiated with only model, reward function and train_dataset
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            train_dataset=dataset,
        )

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_init_stops_on_chat_template_end_of_turn_token(self):
        # Gemma's generation config and tokenizer stop only on <eos> (1), not on the template's <end_of_turn> (#8566)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-GemmaForCausalLM",
            reward_funcs=str_length_reward,
            train_dataset=dataset,
        )
        assert trainer.eos_token_ids == [1, 107]
        assert trainer.model.generation_config.eos_token_id == [1, 107]

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                id="beam",
                marks=pytest.mark.skip(
                    reason="Too slow on the stand-in vLLM server: a step takes over a minute, and the epoch does not end "
                    "within 20 minutes"
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", id="cohere2"),
            pytest.param("trl-internal-testing/tiny-CohereForCausalLM", id="cohere"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma2ForCausalLM",
                id="gemma2",
                marks=[
                    pytest.mark.skipif(
                        torch.version.hip is not None, reason="The AITER kernel used on ROCm has no softcap"
                    ),
                    pytest.mark.skipif(
                        torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10,
                        reason="The FlashAttention-4 kernel used on Blackwell fails with softcap",
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", id="gemma"),
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-GptOssForCausalLM",
                id="gpt-oss",
                marks=pytest.mark.xfail(
                    raises=ValueError, reason="Attention sinks are not supported (#8231)", strict=True
                ),
            ),
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", id="granite-moe"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", id="granite-moe-hybrid"),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", id="lfm2", marks=_LFM2_CONV_BEFORE_5_22),
            pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM-2.5", id="lfm2.5", marks=_LFM2_CONV_BEFORE_5_22),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", id="lfm2.5-moe", marks=_LFM2_CONV_BEFORE_5_22
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm3ForCausalLM",
                id="lfm3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="LFM3 was introduced in transformers-5.23.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", id="llama3"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5", id="minicpm5"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", id="tinyllama"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", id="mistral0.1"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", id="mistral0.2"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", id="mistral0.3"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", id="mistral-nemo"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning", id="nemotron3.5-lightning"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-nano", id="nemotron3-nano"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-super", id="nemotron3-super"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-ultra", id="nemotron3-ultra"),
            pytest.param("trl-internal-testing/tiny-Olmo3ForCausalLM", id="olmo3"),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", id="phi3"),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", id="phi3.5"),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", id="phimoe"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", id="qwen2"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", id="qwen2-r1-distill"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM", id="qwen3"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                id="qwen3-coder-next",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", id="smollm3"),
        ],
    )
    def test_train(self, model_id, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        server = make_vllm_server(model_id)

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}
        previous_served_params = {n: param.clone() for n, param in server.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        logged = trainer.state.log_history[0]
        for key in [
            "sampling/importance_sampling_ratio/min",
            "sampling/importance_sampling_ratio/mean",
            "sampling/importance_sampling_ratio/max",
            "sampling/sampling_logp_difference/mean",
            "sampling/sampling_logp_difference/max",
        ]:
            assert key in logged
        assert logged["num_tokens"] > 0
        assert trainer.rollout_worker.token_allowance.value > trainer._rollout_dataset.consumed_tokens > 0

        # MoE models log the load-balancing auxiliary loss (on by default), at every step: the last entry is the run's
        # summary
        if trainer.aux_loss_enabled:
            assert trainer.state.log_history[-2]["aux_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # Laguna: the router bias only picks which experts run, so the loss sends it no gradient
            if model_id == "trl-internal-testing/tiny-LagunaForCausalLM" and "e_score_correction_bias" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

        # Check that the weight syncs reached the server
        for n, param in previous_served_params.items():
            if model_id == "trl-internal-testing/tiny-LagunaForCausalLM" and "e_score_correction_bias" in n:
                continue  # never trained, so it stays at its initial value on the server too
            assert not torch.equal(param, server.model.get_parameter(n)), (
                f"Parameter {n} was not synced to the server."
            )

    @pytest.mark.parametrize(
        "model_id, expect_coef, expect_aux_loss",
        [
            # MoE whose forward returns an auxiliary loss: the architecture's own coefficient is applied
            pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", 0.01, True, id="granite-moe-hybrid"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", 0.001, True, id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", 0.001, True, id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                0.001,
                True,
                id="qwen3-coder-next",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                0.001,
                True,
                id="qwen3.6-moe",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                0.001,
                True,
                id="qwen4-exp",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                0.001,
                True,
                id="qwen4-moe",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            # MoE that balances its experts with a router bias: it declares no coefficient, so the term stays off
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                0.0,
                False,
                id="beam",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM", 0.0, False, id="deepseek-v3"),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", 0.0, False, id="deepseek-v3-0528"),
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", 0.0, False, id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                0.0,
                False,
                id="inkling2",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                0.0,
                False,
                id="inkling2-loop",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                0.0,
                False,
                id="lfm2.5-moe",
                marks=_LFM2_CONV_BEFORE_5_22,
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                0.0,
                False,
                id="muse-spark",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning", 0.0, False, id="nemotron3.5-lightning"
            ),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-nano", 0.0, False, id="nemotron3-nano"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-super", 0.0, False, id="nemotron3-super"),
            pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-ultra", 0.0, False, id="nemotron3-ultra"),
            # MoE whose config sets a zero coefficient: the term stays off
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", 0.0, False, id="granite-moe"),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                0.0,
                False,
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", 0.0, False, id="phimoe"),
            # MoE that returns no router logits: there is no term to weight
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                0.0,
                False,
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            # Dense model: no coefficient to inherit
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", 0.0, False, id="qwen2.5"),
        ],
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_router_aux_loss_coef_defaults_to_the_architecture(self, model_id, expect_coef, expect_aux_loss):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train[:2]")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = AsyncGRPOTrainer(
            model=model_id, reward_funcs=str_length_reward, args=training_args, train_dataset=dataset
        )

        assert trainer.router_aux_loss_coef == expect_coef
        assert trainer.aux_loss_enabled == expect_aux_loss

    def test_router_aux_loss_coef_fails_without_router_logits(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train[:2]")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, router_aux_loss_coef=0.5, report_to="none")

        # Dense model: no `output_router_logits` on its config, so there is nothing to compute the term from
        with pytest.raises(ValueError, match="not a Mixture-of-Experts model"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
            )

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_router_aux_loss_coef_explicit_value_overrides_the_architecture(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train[:2]")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, router_aux_loss_coef=0.5, report_to="none")

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        assert trainer.router_aux_loss_coef == 0.5
        assert trainer.aux_loss_enabled

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_trust_remote_code(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        model_id = "trl-internal-testing/tiny-RemoteForCausalLM"

        with pytest.raises(ValueError, match="custom code"):
            AsyncGRPOTrainer(
                model=model_id,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none"),
                reward_funcs=str_length_reward,
                train_dataset=dataset,
            )

        trainer = AsyncGRPOTrainer(
            model=model_id,
            args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none", trust_remote_code=True),
            reward_funcs=str_length_reward,
            train_dataset=dataset,
        )
        assert type(trainer.model).__name__ == "RemoteForCausalLM"

    @pytest.mark.parametrize(
        ("key", "value"),
        [("attn_implementation", "eager"), ("device_map", "auto")],
        ids=["attn_implementation", "device_map"],
    )
    def test_init_rejects_model_init_kwargs_set_by_the_trainer(self, key, value):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        with pytest.raises(ValueError, match=key):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, model_init_kwargs={key: value}, report_to="none"),
                reward_funcs=str_length_reward,
                train_dataset=dataset,
            )

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_logps_match_plain_forward(self):
        # The fused LM head scores the completion tokens like a plain forward of the model, at the sampling temperature
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            bf16=False,  # compare in full precision
            temperature=0.7,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        # One unpacked sequence, so the plain attention of the reference forward serves both
        trainer.model.set_attn_implementation("sdpa")
        input_ids = torch.randint(0, trainer.model.config.vocab_size, (1, 16), device=trainer.accelerator.device)
        shift_labels = torch.cat([input_ids[:, 1:], torch.full_like(input_ids[:, :1], -100)], dim=1)

        with torch.no_grad():
            outputs = trainer.model(input_ids=input_ids, shift_labels=shift_labels, fused_lm_head=True)
            logits = trainer.model(input_ids=input_ids).logits[:, :-1] / 0.7
        ref_logps = logits.log_softmax(-1)

        expected_logps = ref_logps.gather(-1, input_ids[:, 1:, None]).squeeze(-1)
        expected_entropies = -(ref_logps.exp() * ref_logps).sum(-1)
        torch.testing.assert_close(outputs.log_probs[:, :-1], expected_logps, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(outputs.entropy[:, :-1], expected_entropies, atol=1e-4, rtol=1e-4)

    @pytest.mark.skipif(not is_bf16_supported(), reason="test requires bf16 support")
    def test_logps_use_mixed_precision(self, make_vllm_server):
        # Without autocast, the backbone would silently run in fp32 under bf16 training
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            bf16=True,
            per_device_train_batch_size=2,  # reduce the batch size to reduce memory usage
            num_generations=2,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        projection = next(module for name, module in trainer.model.named_modules() if name.endswith("q_proj"))
        projection_dtypes = []

        def record_projection_dtype(_module, _args, output):
            projection_dtypes.append(output.dtype)

        with projection.register_forward_hook(record_projection_dtype):
            trainer.train()

        assert projection_dtypes  # the hook fired at all
        assert set(projection_dtypes) == {torch.bfloat16}

        release_memory(trainer.model, trainer)

    def test_train_with_iterable_dataset(self, make_vllm_server):
        # Iterable (streaming) datasets have no length, so `max_steps` is required.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train", streaming=True)

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            max_steps=4,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("train_dataset_type", ["dataset", "iterable_dataset", "none", "unsupported_dataset_dict"])
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_init_with_train_dataset(self, train_dataset_type):
        streaming = "iterable" in train_dataset_type
        if train_dataset_type == "none":
            train_dataset = None
        else:
            train_dataset = load_dataset(
                "trl-internal-testing/zen", "conversational_prompt_only", split="train", streaming=streaming
            )
            if train_dataset_type == "unsupported_dataset_dict":
                # `DatasetDict` is representative of any unsupported type here; not exhaustive
                train_dataset = DatasetDict({"train": train_dataset})

        # Iterable (streaming) datasets have no length, so `max_steps` is required.
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, max_steps=4 if streaming else -1, report_to="none")

        if train_dataset_type == "none":
            with pytest.raises(ValueError, match="`train_dataset` is required"):
                AsyncGRPOTrainer(
                    model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                    reward_funcs=str_length_reward,
                    args=training_args,
                    train_dataset=train_dataset,
                )
        elif train_dataset_type == "unsupported_dataset_dict":
            with pytest.raises(TypeError, match="`train_dataset` must be a `Dataset` or `IterableDataset`"):
                AsyncGRPOTrainer(
                    model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                    reward_funcs=str_length_reward,
                    args=training_args,
                    train_dataset=train_dataset,
                )
        else:
            trainer = AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=train_dataset,
            )
            assert trainer.train_dataset is train_dataset

    def test_train_model(self, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32", attn_implementation="eager"
        )
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model, reward_funcs=str_length_reward, args=training_args, train_dataset=dataset
        )
        # The instance is trained in place, with its attention swapped for tree attention
        assert trainer.model is model
        assert trainer.model.config._attn_implementation == TREE_ATTENTION

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_model_dtype(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            model_init_kwargs={"dtype": torch.float16},
            learning_rate=1e-3,  # smaller fp16 updates round to zero
            max_steps=1,  # later steps can collapse the model and hang training (#8420)
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # Check the torch dtype
            assert new_param.dtype == torch.float16
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_raises_when_every_group_is_dropped(self, make_vllm_server):
        # Equal rewards drop every group (#8423)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=constant_reward,
            args=training_args,
            train_dataset=dataset,
        )

        with pytest.raises(RuntimeError, match="Rollout worker child has failed") as excinfo:
            trainer.train()
        assert f"The last {len(dataset)} generated groups were all dropped" in str(excinfo.value.__cause__)

    def test_train_with_a_filter_rejecting_most_prompts(self, make_vllm_server):
        # Prompts rejected by `filter_prompt` are not dropped groups (#8423)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            max_steps=2,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = _FirstRowOnlyTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()

        assert trainer.state.global_step == 2

    @require_peft
    def test_peft_init_is_seeded(self, make_vllm_server):
        # Two trainers with the same seed start from the same adapter weights
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        server = make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        adapters = []
        for global_seed in range(2):
            torch.manual_seed(global_seed)  # a different global RNG state, as in two separate runs
            trainer = AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, vllm_server_base_url=server.url, report_to="none"),
                train_dataset=dataset,
                peft_config=LoraConfig(),
            )
            adapters.append({n: p.clone() for n, p in trainer.model.named_parameters() if "lora_A" in n})

        assert adapters[0]
        for n, param in adapters[0].items():
            assert torch.equal(param, adapters[1][n]), f"Parameter {n} differs between the two trainers."

    def test_quantization_config_with_instantiated_model_raises(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="your model is already instantiated"):
            AsyncGRPOTrainer(
                model=model,
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            )

    def test_quantization_config_set_twice_raises(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        quantization_config = BitsAndBytesConfig(load_in_4bit=True)
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir, model_init_kwargs={"quantization_config": quantization_config}, report_to="none"
        )
        with pytest.raises(ValueError, match="only one place"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
                quantization_config=quantization_config,
            )

    @pytest.mark.parametrize(
        ("compute_dtype", "adapter_dtype"),
        [
            pytest.param(torch.bfloat16, torch.bfloat16, id="bf16"),
            pytest.param(torch.float16, torch.float32, id="fp16"),
        ],
    )
    @require_peft
    @require_bitsandbytes
    def test_train_peft_and_quantization(self, compute_dtype, adapter_dtype, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            fp16=compute_dtype == torch.float16,
            max_steps=8,  # a few steps are enough for every parameter to change
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",  # identifier, so that the trainer quantizes it
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            quantization_config=quantization_config,
            peft_config=LoraConfig(),
        )

        # Check that the trainer applied the quantization config when loading the model
        assert trainer.model.is_loaded_in_4bit

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed, and that they are in bfloat16 in bf16, as recommended by the QLoRA
        # paper, and in float32 in fp16. The base model params are not checked: bitsandbytes casts the biases of a
        # Linear4bit in-place during the forward pass, so some of them change in a way that is unrelated to training.
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if "lora" in n:  # We expect the peft params to be different
                assert param.dtype == adapter_dtype, f"Parameter {n} is not in {adapter_dtype}."
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    def test_train_peft_config(self, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("target_modules", [["q_proj", "v_proj", "lm_head"], r".*_head$"])
    @require_peft
    def test_peft_lm_head_allowed(self, target_modules, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        # `ensure_weight_tying=True` silences PEFT's weight-tying warning fired when lm_head is in the adapter on a
        # model with untied embeddings; once tying respects `tie_word_embeddings`, the flag itself warns that no tied
        # modules were found, so it must only be set on the affected range.
        # - Introduced in PEFT 0.19.0 (peft#2879); fixed on main, unreleased as of 0.19.2.dev0 (peft#3171)
        needs_ensure_weight_tying = Version("0.19.0") <= Version(peft.__version__) < Version("0.20.0")
        lora_config = LoraConfig(
            target_modules=target_modules,
            **({"ensure_weight_tying": True} if needs_ensure_weight_tying else {}),
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=lora_config,
        )
        lm_head = trainer.model.get_output_embeddings()
        assert any("lora_A" in n for n, _ in lm_head.named_parameters())
        assert any("lora_B" in n for n, _ in lm_head.named_parameters())

    @require_peft
    def test_peft_modules_to_save_lm_head_allowed(self, make_vllm_server):
        # `modules_to_save=["lm_head"]` makes the head a fully trained copy (ModulesToSaveWrapper, not a tuner layer),
        # so `lm_head.weight` resolves to the trained weight and the chunked projection trains it correctly.
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        # `ensure_weight_tying=True` silences PEFT's weight-tying warning fired when lm_head is in the adapter on a
        # model with untied embeddings; once tying respects `tie_word_embeddings`, the flag itself warns that no tied
        # modules were found, so it must only be set on the affected range.
        # - Introduced in PEFT 0.19.0 (peft#2879); fixed on main, unreleased as of 0.19.2.dev0 (peft#3171)
        needs_ensure_weight_tying = Version("0.19.0") <= Version(peft.__version__) < Version("0.20.0")
        peft_config = LoraConfig(
            target_modules=["q_proj", "v_proj"],
            modules_to_save=["lm_head"],
            **({"ensure_weight_tying": True} if needs_ensure_weight_tying else {}),
        )
        # Must construct without raising
        AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=peft_config,
        )

    @require_peft
    def test_peft_prompt_learning_raises(self):
        # Prompt-learning adds virtual tokens rather than weights, which the weight sync cannot carry to the vLLM server
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        with pytest.raises(ValueError, match="Prompt-learning"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
                peft_config=PrefixTuningConfig(num_virtual_tokens=4, task_type="CAUSAL_LM"),
            )

    @require_peft
    def test_train_peft_model(self, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        lora_config = LoraConfig()
        model = get_peft_model(model, lora_config)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    def test_train_moe_peft_model(self, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM", dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        lora_config = LoraConfig(target_parameters=["mlp.experts.down_proj", "mlp.experts.gate_up_proj"])
        model = get_peft_model(model, lora_config)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    # In practice, this test is the same as `test_train_peft_config`, since gradient checkpointing is enabled by
    # default in `AsyncGRPOTrainer`. We keep it as a regression guard: the assert fails if the default ever changes.
    @require_peft
    def test_train_peft_with_gradient_checkpointing(self, make_vllm_server):
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        assert training_args.gradient_checkpointing
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_torch_accelerator
    def test_train_with_fp16(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            fp16=True,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_multiple_reward_funcs(self, make_vllm_server):
        # Test that AsyncGRPOTrainer can be instantiated with multiple reward functions
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=[str_length_reward, unique_letters_reward],
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_sync_and_async_reward_funcs(self, make_vllm_server):
        # Test that AsyncGRPOTrainer can be instantiated with multiple reward functions, one of which is async, in both
        # the function and the callable class form.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=[str_length_reward, constant_reward, async_unique_letters_reward, AsyncCallableReward()],
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_multiple_reward_funcs_with_None_output(self, make_vllm_server):
        """Test that a valid math reward function is processed correctly while the code reward function returns None."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=[str_length_reward, all_none_reward],  # One applicable, one non applicable
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {
            n: param.clone() for n, param in trainer.model.named_parameters() if param.requires_grad
        }

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_reward_func_additional_column(self, make_vllm_server):
        # Test if trainer can handle reward function that rely on additional columns in the dataset
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        # Add a column to the dataset (dummy example, the column could be anything)
        some_values = list(range(len(dataset)))
        dataset = dataset.add_column("some_values", some_values)

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=distance_to_value_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_reward_func_wrong_number_of_rewards(self, make_vllm_server):
        # A reward function that returns the wrong number of rewards should raise a clear error instead of silently
        # broadcasting (when it returns a single value) or failing later with an opaque shape error.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=wrong_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        # The rollout worker scores in a child process: the trainer raises its error as the cause of its own
        with pytest.raises(RuntimeError, match="Rollout worker child has failed") as excinfo:
            trainer.train()
        assert "returned 1 rewards" in str(excinfo.value.__cause__)

    def test_train_with_gradient_checkpointing(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        assert training_args.gradient_checkpointing
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_gradient_accumulation(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            gradient_accumulation_steps=2,  # accumulate over 2 micro-batches
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_loss_normalizes_by_num_items_in_batch(self):
        # When `num_items_in_batch` is passed (as under gradient accumulation), the loss must be reduced as
        # sum / num_items_in_batch rather than the local per-microbatch mean.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            # Tree attention runs on FlashAttention, which needs half precision
            args=AsyncGRPOConfig(output_dir=self.tmp_dir, dtype="bfloat16", report_to="none"),
            train_dataset=dataset,
        )
        trainer.current_gradient_accumulation_steps = 1

        sample = _tree_sample(list(range(1, 13)), n_prompt=8, advantage=1.0)
        sample["old_log_probs"][8:] = -12.0  # near the tiny model's own log-probs, so no token is masked
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row([sample])]])
        batch = {key: value.to(trainer.accelerator.device) for key, value in batch.items()}

        # Number of valid (non-masked) completion tokens in the local batch.
        num_valid = batch["global_n_tokens"][0]

        trainer.model.eval()
        with torch.no_grad():
            loss_mean = trainer.compute_loss(trainer.model, batch)  # num_items_in_batch=None -> local mean
            loss_global = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid)
            loss_double = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid * 2)

        # With num_items_in_batch equal to the local valid-token count, sum/N equals the local mean.
        torch.testing.assert_close(loss_global, loss_mean, rtol=1e-4, atol=1e-6)
        # Doubling the global count exactly halves the loss (sum / num_items is linear in 1/num_items).
        torch.testing.assert_close(loss_double, loss_mean / 2, rtol=1e-4, atol=1e-6)

    @pytest.mark.usefixtures("stub_weight_transfer")
    @pytest.mark.parametrize("advantage", [1.0, -1.0])
    @pytest.mark.parametrize("score_centering", [False, True])
    def test_loss_masked_overflow_has_finite_gradients(self, advantage, score_centering):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir, dtype="bfloat16", report_to="none", score_centering=score_centering
            ),
            train_dataset=dataset,
        )
        trainer.current_gradient_accumulation_steps = 1
        sample = _tree_sample(list(range(1, 13)), n_prompt=8, advantage=advantage)
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row([sample])]])
        batch = {key: value.to(trainer.accelerator.device) for key, value in batch.items()}
        # Match the sampler log-probs to the policy for all but one token, so some tokens contribute to the loss.
        captured = []

        def capture_log_probs(_module, _inputs, outputs):
            captured.append(outputs.log_probs)
            if outputs.log_probs.requires_grad:
                outputs.log_probs.retain_grad()

        with trainer.model.register_forward_hook(capture_log_probs):
            with torch.no_grad():
                trainer.compute_loss(trainer.model, batch)
            selected = batch["token_index"] >= 0
            token_index = batch["token_index"][selected]
            old_log_probs = captured.pop().flatten()[token_index].detach().clone()
            old_log_probs[0] = -1000.0
            batch["old_log_probs"][selected] = old_log_probs
            trainer._metrics["train"].clear()
            loss = trainer.compute_loss(trainer.model, batch)

        assert torch.isfinite(loss)
        metrics = trainer._metrics["train"]
        assert math.isfinite(metrics["sampling/importance_sampling_ratio/max"][-1])
        assert math.isfinite(metrics["sampling/importance_sampling_ratio/mean"][-1])
        assert 0 < metrics["sampling/masked_mean"][-1] < 1
        loss.backward()
        grads = [param.grad for param in trainer.model.parameters() if param.grad is not None]
        assert grads and all(torch.isfinite(grad).all() for grad in grads)
        token_log_probs = captured[0].flatten()[token_index].detach()
        ratio = (token_log_probs - old_log_probs).exp()
        unmasked = (ratio >= trainer.args.vllm_importance_sampling_clip_min) & (
            ratio <= trainer.args.vllm_importance_sampling_clip_max
        )
        token_grads = captured[0].grad.flatten()[token_index]
        assert (token_grads[unmasked] != 0).any()

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_loss_weighs_every_token_of_the_step_equally(self):
        # Two micro-batches of different sizes accumulate into one step: every token weighs the same, as in one batch
        # holding them all, rather than each micro-batch's mean weighing the same
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            # Tree attention runs on FlashAttention, which needs half precision
            args=AsyncGRPOConfig(output_dir=self.tmp_dir, dtype="bfloat16", report_to="none"),
            train_dataset=dataset,
        )
        short = _tree_sample(list(range(1, 11)), n_prompt=8, advantage=1.0)
        long = _tree_sample(list(range(1, 21)), n_prompt=8, advantage=-1.0)
        collator = DataCollatorForRollout(pad_token_id=0)
        batches = []
        for sample in (short, long):
            sample["old_log_probs"][8:] = -12.0  # near the tiny model's own log-probs, so no token is masked
            batch = collator([[_tree_row([sample])]])
            batches.append({key: value.to(trainer.accelerator.device) for key, value in batch.items()})

        batches, num_items_in_batch = trainer.get_batch_samples(iter(batches), 2, trainer.accelerator.device)
        counts = [batch["global_n_tokens"][0] for batch in batches]
        assert num_items_in_batch == sum(counts)

        trainer.model.eval()
        with torch.no_grad():
            step_loss = sum(
                trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_items_in_batch) for batch in batches
            )
            # Alone, each micro-batch is its own window: its loss is the mean over its tokens
            means = [trainer.compute_loss(trainer.model, batch) for batch in batches]
        expected = sum(mean * count for mean, count in zip(means, counts, strict=True)) / sum(counts)
        torch.testing.assert_close(step_loss, expected, rtol=1e-4, atol=1e-6)

    def test_train_vllm_top_k(self, make_vllm_server):
        """Test that with top_k, the log-probs are normalized over the candidate set vLLM sampled from."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            logging_steps=1,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen3ForCausalLM").url,
            report_to="none",
            top_k=10,
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        # The model is near uniform, so over the full vocabulary its log-probs would be
        # ~log(vocab_size / top_k) ≈ 9.6 lower. The first step trains on samples from the initial weights.
        assert trainer.state.log_history[0]["sampling/sampling_logp_difference/mean"] < 0.1

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("sampling_kwargs", [{"top_p": 0.9}, {"min_p": 0.05}])
    def test_vllm_top_p_and_min_p_require_top_k(self, sampling_kwargs):
        with pytest.raises(ValueError, match="top_k"):
            AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none", **sampling_kwargs)

    def test_warning_raised_all_rewards_none(self, make_vllm_server, capfd):
        """Test that a proper warning is raised when all rewards are None."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=first_none_reward,
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()

        # The rollout worker scores in a child process, which logs to the stderr it inherits
        expected_warning = "All reward functions returned `None` for the following kwargs:"
        assert expected_warning in capfd.readouterr().err

    def test_train_num_generations_larger_than_batch_size(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            num_generations=6,  # the number of generations is larger than the batch size, but
            gradient_accumulation_steps=2,  # gradient accumulation should allow that
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_chat_template_kwargs(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen3ForCausalLM").url,
            report_to="none",
            chat_template_kwargs={"enable_thinking": False},
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("tools", [[multiply_tool], [async_multiply_tool]])
    @require_response_parsing
    def test_train_with_tools(self, tools: list[Callable], make_vllm_server):
        # In this test, we define a simple tool that multiplies two integers. Regardless of the input prompt,
        # the model will generate 3 completions, 2 of which will be valid tool calls. Among the 2 tool calls, one will
        # succeed and the other will fail (because of a wrong argument name).

        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=128,
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=tools,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}
        tool_name = tools[0].__name__

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                f'<tool_call>\n{{"name": "{tool_name}", "arguments": {{"a": 3, "b": 4}}}}\n</tool_call><|im_end|>',
                # an invalid tool call with wrong argument name
                f'<tool_call>\n{{"name": "{tool_name}", "arguments": {{"a": 3, "c": 4}}}}\n</tool_call><|im_end|>',
                "I don't know any tool<|im_end|>",
            ],
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # Tool metrics are logged only by the steps that scored a group. The first one comes before a repeated prompt can
        # shift the scripted turns
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] is not None
        assert logged["tools/call_frequency"] == pytest.approx(2 / 3)
        assert logged["tools/failure_frequency"] is not None
        assert logged["tools/failure_frequency"] == pytest.approx(1 / 2)

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.xfail(raises=FileNotFoundError, reason="Completions are not saved to parquet", strict=True)
    @require_response_parsing
    def test_train_with_tools_log_completions(self, make_vllm_server):
        # The logged completions mix types within a field: the tool returns content blocks while assistant content is
        # a string, and `query` is a string in one call and a list in the other. The completions table must still be
        # written (#7674).
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=128,
            max_steps=1,
            logging_steps=1,
            log_completions=True,
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[lookup_tool],
        )

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[  # two tool calls, then a text answer
                '<tool_call>\n{"name": "lookup_tool", "arguments": {"query": "crate"}}\n</tool_call><|im_end|>',
                '<tool_call>\n{"name": "lookup_tool", "arguments": {"query": ["crate"]}}\n</tool_call><|im_end|>',
                "No tool needed.<|im_end|>",
            ],
        )
        trainer.train()

        completions = Dataset.from_parquet(os.path.join(self.tmp_dir, "completions", "completions_00001.parquet"))
        assert completions.num_rows == 3
        tool_messages = [message for row in completions["completion"] for message in row if message["role"] == "tool"]
        assert [message["content"] for message in tool_messages] == [[{"type": "text", "text": "crate"}]] * 2

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.13.0"),
        reason="Tool parsing relies on the legacy jmespath-based `response_schema` parser below transformers 5.13.0",
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_tools_without_jmespath(self):
        # jmespath is only used by the legacy `response_schema` parser (transformers < 5.13); the new-style
        # `response_template` parser doesn't need it. The guard must therefore not fire on newer transformers, where
        # jmespath is never imported. Guards against an over-broad regression: none of the openenv examples install
        # jmespath, so a spurious guard breaks them before training starts.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with patch("trl.trainer.async_grpo_trainer.is_jmespath_available", return_value=False):
            AsyncGRPOTrainer(  # must construct without raising
                model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
                tools=[multiply_tool],
            )

    @require_response_parsing
    def test_train_with_multiple_environments(self, make_vllm_server, monkeypatch):
        # When `environment_factory` is a dict, each rollout selects its environment via its `environment` field, and
        # only that environment's tools are exposed. Here we build a dataset with both environments and check that a
        # tool call from a "counter" example dispatches to the CounterEnvironment's `increment`, while a tool call
        # from an "echo" example dispatches to the EchoEnvironment's `shout`.
        dataset = Dataset.from_dict({"environment": ["counter", "echo"] * 8})
        record_path = os.path.join(self.tmp_dir, "record.jsonl")
        monkeypatch.setenv("TRL_TEST_RECORD", record_path)

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=4,  # 2 prompts x 2 generations, so a batch mixes both environments
            num_generations=2,
            max_concurrent_rollouts=2,  # one group at a time, so that each group gets the 2 scripted first turns
            vllm_server_base_url=server.url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            environment_factory={"counter": CounterEnvironment, "echo": EchoEnvironment},
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=lambda prompt: (
                [
                    # counter example: valid `increment` tool call (only CounterEnvironment exposes it)
                    '<tool_call>\n{"name": "increment", "arguments": {"step": 1}}\n</tool_call><|im_end|>',
                    # counter example: no tool call (gives reward variance within the group)
                    "I won't<|im_end|>",
                ]
                if "Count." in prompt
                else [
                    # echo example: valid `shout` tool call (only EchoEnvironment exposes it)
                    '<tool_call>\n{"name": "shout", "arguments": {"text": "hi"}}\n</tool_call><|im_end|>',
                    # echo example: no tool call
                    "Done!<|im_end|>",
                ]
            ),
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # The tool call from the counter example ran `increment` (defined only on CounterEnvironment) and the one from
        # the echo example ran `shout` (defined only on EchoEnvironment): each rollout dispatched to its own tools.
        records = recorded(record_path)
        assert records["increment"]
        assert records["shout"]
        # Half of the rollouts issued a tool call, and every call succeeded. Tool metrics are logged only by the steps
        # that scored a group
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] == pytest.approx(2 / 4)
        assert logged["tools/failure_frequency"] == pytest.approx(0.0)
        # Both environments were selected and reset, and `environment` is a control field not forwarded to `reset`.
        assert records["reset_counter"] and records["reset_echo"]
        assert all("environment" not in kwargs for kwargs in records["reset_counter"] + records["reset_echo"])
        # Each rollout is shown only the tool of its own environment
        prompts = list(server.script.seen)
        assert all(("increment" in prompt) == ("Count." in prompt) for prompt in prompts)
        assert all(("shout" in prompt) == ("Echo." in prompt) for prompt in prompts)

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_response_parsing
    def test_train_with_multiple_environments_same_tool_name(self, make_vllm_server, monkeypatch):
        # Two environments expose a `submit` tool with different argument types. Each tool call must be parsed with the
        # schema of its own environment's `submit`: the zip code stays the string "42", the count is the integer 42.
        dataset = Dataset.from_dict({"environment": ["zip", "count"] * 8})
        record_path = os.path.join(self.tmp_dir, "record.jsonl")
        monkeypatch.setenv("TRL_TEST_RECORD", record_path)

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=4,  # 2 prompts x 2 generations, so a batch mixes both environments
            num_generations=2,
            max_concurrent_rollouts=2,  # one group at a time, so that each group gets the 2 scripted first turns
            vllm_server_base_url=server.url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            environment_factory={"zip": ZipEnvironment, "count": CountEnvironment},
        )

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=lambda prompt: (
                [
                    '<tool_call>\n{"name": "submit", "arguments": {"answer": "42"}}\n</tool_call><|im_end|>',
                    "I won't<|im_end|>",
                ]
                if "zip code" in prompt
                else [
                    '<tool_call>\n{"name": "submit", "arguments": {"answer": 42}}\n</tool_call><|im_end|>',
                    "Done!<|im_end|>",
                ]
            ),
        )
        trainer.train()

        records = recorded(record_path)
        assert records["zip"] and all(answer == "42" for answer in records["zip"])
        assert records["count"] and all(answer == 42 for answer in records["count"])

    @require_response_parsing
    def test_train_with_unknown_environment_raises(self, make_vllm_server):
        # With a dict `environment_factory`, an example whose `environment` field doesn't match any configured
        # environment should fail with a clear error rather than a bare KeyError mid-rollout.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        dataset = dataset.map(lambda example: {"environment": "unknown"})

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM").url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            environment_factory={"counter": CounterEnvironment},
        )

        # The rollout worker runs in a child process: the trainer raises its error as the cause of its own
        with pytest.raises(RuntimeError, match="Rollout worker child has failed") as excinfo:
            trainer.train()
        assert "not among the environments" in str(excinfo.value.__cause__)

    @require_response_parsing
    def test_train_with_environment_factory(self, make_vllm_server):
        # In this test, we define a simple tool that increments an internal counter. Regardless of the input prompt,
        # the model will generate 3 completions, 2 of which will be valid tool calls. Among the 2 tool calls, one will
        # succeed and the other will fail (because `reset` is not exposed as a tool).
        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_steps=5,  # required with environment_factory
            # Without a dataset, every rollout has the same prompt: run one group at a time, so that each group gets
            # the 3 scripted first turns
            max_concurrent_rollouts=3,
            vllm_server_base_url=server.url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            environment_factory=IncrementEnvironment,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                '<tool_call>\n{"name": "increment", "arguments": {"step": 1}}\n</tool_call><|im_end|>',
                # a call to `reset`, which is not exposed as a tool
                '<tool_call>\n{"name": "reset", "arguments": {"step": 2}}\n</tool_call><|im_end|>',
                "I won't increment<|im_end|>",
            ],
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # Tool metrics are logged only by the steps that scored a group. The first one comes before a repeated prompt can
        # shift the scripted turns
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] is not None
        assert logged["tools/call_frequency"] == pytest.approx(2 / 3)
        assert logged["tools/failure_frequency"] is not None
        assert logged["tools/failure_frequency"] == pytest.approx(1 / 2)

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_response_parsing
    def test_tool_discovery_does_not_evaluate_environment_properties(self, make_vllm_server):
        # Tool discovery must list the environment's methods on its class. `inspect.getmembers` calls `getattr` on
        # every name before applying the predicate, so listing the instance evaluates its properties, and a property
        # may be expensive or have side effects (a Harbor env scores the rollout from one). Here `reward` is inert on
        # a fresh instance and raises once the environment has been reset: the first batch resets the pooled
        # instances, so a second batch that listed the instance would raise before generating anything.
        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_steps=2,  # the first batch resets the pooled instances, the second re-lists their tools
            vllm_server_base_url=server.url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            # Never reads `environments`, so nothing but tool discovery can touch the `reward` property
            reward_funcs=str_length_reward,
            args=training_args,
            environment_factory=PropertyEnvironment,
        )

        # No tool call, so one generation round per rollout. Distinct-length completions within the group give reward
        # variance, so advantages are non-zero.
        server.script = ScriptedTurns(
            trainer.processing_class, first_turns=["I won't increment<|im_end|>", "I won't increment it<|im_end|>"]
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

    @require_response_parsing
    def test_train_with_environment_owned_reward(self, make_vllm_server):
        # Same setup as `test_train_with_environment_factory`, but the environment owns the reward via a `get_reward`
        # method and no `reward_funcs` is passed. The reward equals the final counter, so the 3 generations
        # (counters 1, 0, 0) get rewards 1.0, 0.0, 0.0.
        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_steps=5,  # required with environment_factory
            # Without a dataset, every rollout has the same prompt: run one group at a time, so that each group gets
            # the 3 scripted first turns
            max_concurrent_rollouts=3,
            vllm_server_base_url=server.url,
            report_to="none",
        )

        # No `reward_funcs`: the reward is supplied entirely by the environment.
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            args=training_args,
            environment_factory=IncrementRewardEnvironment,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                '<tool_call>\n{"name": "increment", "arguments": {"step": 1}}\n</tool_call><|im_end|>',
                # a call to `get_reward`, which is not exposed as a tool
                '<tool_call>\n{"name": "get_reward", "arguments": {}}\n</tool_call><|im_end|>',
                "I won't increment<|im_end|>",
            ],
        )
        trainer.train()

        # The environment-owned reward is logged like any reward func, under the env class name. Counters are 1, 0, 0
        # -> rewards 1.0, 0.0, 0.0. It is the sole reward source, with weight 1. Reward metrics are logged only by the
        # steps that scored a group. The first one comes before a repeated prompt can shift the scripted turns
        logged = next(log for log in trainer.state.log_history if "reward" in log)
        assert logged["rewards/IncrementRewardEnvironment/mean"] == pytest.approx(1 / 3)
        assert logged["reward"] == pytest.approx(1 / 3)
        # `increment` is a tool, and `get_reward` is not: of the two calls, only the second one fails
        assert logged["tools/failure_frequency"] == pytest.approx(1 / 2)

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.xfail(raises=TypeError, reason="`reward_weights` is not supported", strict=True)
    @require_response_parsing
    def test_environment_owned_reward_coexists_with_reward_funcs(self):
        # When both `reward_funcs` and an environment-owned `get_reward` are present, `get_reward` is appended as an
        # extra reward source (weight 1) after the trainer-owned reward functions.
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_steps=5,  # required with environment_factory
            reward_weights=[0.5],  # weight only applies to the trainer-owned reward func
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            environment_factory=IncrementRewardEnvironment,
        )

        # The env-owned reward is appended after the trainer-owned reward func (logged under the env class name), with
        # a fixed weight of 1.
        assert trainer.reward_func_names == ["str_length_reward", "IncrementRewardEnvironment"]
        assert trainer.reward_weights.tolist() == [0.5, 1.0]
        assert len(trainer.reward_funcs) == 2
        # `get_reward` is not exposed as a tool; `increment` is.
        tool_names = [tool.__name__ for tool in trainer.tools]
        assert "increment" in tool_names
        assert "get_reward" not in tool_names

    @require_response_parsing
    def test_environment_owned_reward_mixed_environments(self, make_vllm_server):
        # With a dict `environment_factory`, only some environments may own their reward via `get_reward`. Each such
        # env *class* contributes one reward column (named after its class); a rollout is scored only when its
        # environment is that class, so mixing a reward-owning env with a plain one must not raise. Reward columns are
        # deduplicated by class: two names mapping to the same `get_reward` class share a single column (no
        # double-counting).

        # A dict `environment_factory` routes each example via its `environment` column, so a dataset is required.
        dataset = Dataset.from_dict(
            {
                "prompt": [[{"role": "user", "content": "Play."}]] * 3,
                "environment": ["scored", "scored2", "plain"],
            }
        )

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=9,  # one generation batch holds the 3 environments
            num_generations=3,  # reduce the number of generations to reduce memory usage
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            # `scored` and `scored2` both build `ScoredEnvironment`, so they must collapse to a single reward column.
            environment_factory={
                "scored": ScoredEnvironment,
                "scored2": ScoredEnvironment,
                "plain": IncrementEnvironment,
            },
        )

        # No tool call. Distinct-length completions within the group give reward variance, so advantages are non-zero.
        server.script = ScriptedTurns(
            trainer.processing_class, first_turns=["I won't increment<|im_end|>", "I won't increment it<|im_end|>"]
        )
        trainer.train()

        # Only `ScoredEnvironment` owns a reward, and despite two names mapping to it, a single (deduplicated) env-reward
        # column is logged after the trainer-owned reward func. It scores only the rollouts bound to
        # `ScoredEnvironment`: an `IncrementEnvironment` rollout is left out instead of raising. Reward metrics are logged
        # only by the steps that scored a group, so the columns are gathered over the whole log
        logs = [log for log in trainer.state.log_history if "reward" in log]
        reward_columns = {key for log in logs for key in log if key.startswith("rewards/") and key.endswith("/mean")}
        assert reward_columns == {"rewards/str_length_reward/mean", "rewards/ScoredEnvironment/mean"}
        scored = [log["rewards/ScoredEnvironment/mean"] for log in logs if "rewards/ScoredEnvironment/mean" in log]
        assert scored and all(mean == 1.0 for mean in scored)

    def test_no_reward_source_raises(self):
        # `reward_funcs` is optional, but a reward must come from somewhere: with neither `reward_funcs` nor an
        # environment-owned `get_reward`, construction fails fast instead of training on an all-zero reward.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="No reward source provided"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen3ForCausalLM",
                args=training_args,
                train_dataset=dataset,
            )

    def test_dataset_required_without_environment(self):
        # The data has to come from somewhere: an external `train_dataset`, or an environment that owns it. With
        # neither, construction fails fast.
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="`train_dataset` is required"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen3ForCausalLM",
                reward_funcs=str_length_reward,
                args=training_args,
            )

    def test_remove_unused_columns_raises(self):
        # Every dataset column is passed to the reward functions, so unneeded columns are removed from the dataset,
        # not by the trainer
        with pytest.raises(ValueError, match="remove_unused_columns"):
            AsyncGRPOConfig(output_dir=self.tmp_dir, remove_unused_columns=True)

    @require_response_parsing
    def test_environment_owned_data_requires_max_steps(self):
        # When the environment owns the data and no external `train_dataset` is provided, `max_steps` must set the
        # training length.
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")  # max_steps unset
        with pytest.raises(ValueError, match="max_steps"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen3ForCausalLM",
                reward_funcs=str_length_reward,
                args=training_args,
                environment_factory=GuessTheWordEnvironment,
            )

    @require_response_parsing
    def test_multiple_environments_without_dataset_raises(self):
        # Multiple environments (a `dict` factory) need a `train_dataset` with an `environment` column to route each
        # example. Without one, there is no per-rollout selector, so construction fails fast with a clear message.
        class EnvA:
            def reset(self, **kwargs): ...

        class EnvB:
            def reset(self, **kwargs): ...

        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, max_steps=1, report_to="none")
        with pytest.raises(ValueError, match="requires a `train_dataset`"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen3ForCausalLM",
                reward_funcs=str_length_reward,
                args=training_args,
                environment_factory={"a": EnvA, "b": EnvB},
            )

    @require_response_parsing
    def test_train_with_environment_owned_data(self, make_vllm_server):
        # The environment owns the data — no external `train_dataset` is needed. `reset()` returns the prompt, and
        # `max_steps` drives the training loop. A placeholder dataset is built internally.
        server = make_vllm_server("trl-internal-testing/tiny-Qwen3ForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_steps=5,  # the environment owns the data, so `max_steps` sets the training length
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=server.url,
            report_to="none",
        )

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            environment_factory=GuessTheWordEnvironment,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        # Distinct-length completions within the group give reward variance, so advantages are non-zero.
        server.script = ScriptedTurns(
            trainer.processing_class, first_turns=["DoneDone!<|im_end|>", "DoneDoneDone!<|im_end|>"]
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_response_parsing
    def test_train_with_malformed_tool_calls(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=128,
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[multiply_tool],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                '<tool_call>\n{"arguments": {"a": 3, "b": 4}}\n</tool_call><|im_end|>',
                '<toolcall>\n{"arguments": {"a": 3, "b": 4}}\n</toolcall><|im_end|>',
                '<tool_call>\n{"arguments": {a: 3, b: 4}}\n</tool_call><|im_end|>',
            ],
        )
        trainer.train()

        # No malformed call is run as a tool, so no rollout has a second turn
        assert server.script.turns_after_tool == 0
        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_init_auto_processing_class_uses_model_revision(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                report_to="none",
                model_init_kwargs={"revision": "8913f5819566"},
            ),
            train_dataset=dataset,
        )
        # This revision's chat template is 2558 chars; the one on `main` is 2507. Comparing the length is enough to
        # catch the tokenizer being loaded from the default branch instead of the pinned revision.
        assert len(trainer.processing_class.chat_template) == 2558

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_pad_token_id_synced_with_model_config(self):
        # This model's tokenizer has no pad token, so the trainer falls back to the eos token. The model configs must
        # follow: otherwise `Trainer` realigns them at train time and reports it as a change the user did not make.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-MistralForCausalLM-0.2",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        pad_token_id = trainer.processing_class.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_tag_added(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            train_dataset=dataset,
        )

        for tag in ["async-grpo", "trl"]:
            assert tag in trainer.model.model_tags

    @require_peft
    def test_tag_added_peft(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
                report_to="none",
            ),
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        for tag in ["async-grpo", "trl"]:
            assert tag in trainer.model.model_tags

    @pytest.mark.parametrize(
        "trainer_cls, topic",
        [
            (AsyncGRPOTrainer, "trl/AsyncGRPOTrainer"),
            # A subclass, like a copy of the trainer's code, keeps its `_name`
            (type("MyAsyncGRPOTrainer", (AsyncGRPOTrainer,), {}), "trl/AsyncGRPOTrainer"),
            (type("MyAsyncGRPOTrainer", (AsyncGRPOTrainer,), {"_name": "My AsyncGRPO"}), "trl/other"),
        ],
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_telemetry_topic(self, trainer_cls, topic, monkeypatch):
        # Telemetry is off in CI, and `send_telemetry` would reach the Hub
        monkeypatch.delenv("CI", raising=False)
        sent = []
        monkeypatch.setattr("trl.trainer.base_trainer.send_telemetry", lambda **kwargs: sent.append(kwargs))
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer_cls(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        assert [kwargs["topic"] for kwargs in sent] == [topic]

    def _train_one_step_and_save(self, peft_config=None, **config_kwargs):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            max_steps=1,
            save_steps=1,
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            report_to="none",
            **config_kwargs,
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=peft_config,
        )
        trainer.train()
        return trainer

    @pytest.mark.skipif(not is_bf16_supported(), reason="test requires bf16 support")
    @pytest.mark.usefixtures("stub_rollout_worker", "stub_weight_transfer")
    def test_checkpoint_keeps_master_dtype_without_fsdp(self):
        trainer = self._train_one_step_and_save()

        assert trainer.model.dtype == torch.float32
        checkpoint = os.path.join(self.tmp_dir, "checkpoint-1")
        with safe_open(os.path.join(checkpoint, "model.safetensors"), "pt") as f:
            assert {f.get_slice(key).get_dtype() for key in f.keys()} == {"F32"}
        with open(os.path.join(checkpoint, "config.json")) as f:
            assert json.load(f)["dtype"] == "float32"
        reloaded = AutoModelForCausalLM.from_pretrained(checkpoint, dtype="auto")
        for name, param in trainer.model.named_parameters():
            assert torch.equal(reloaded.get_parameter(name).to(param.device), param)

    @require_peft
    @pytest.mark.skipif(not is_bf16_supported(), reason="test requires bf16 support")
    @pytest.mark.usefixtures("stub_rollout_worker")
    def test_adapter_checkpoint_keeps_master_dtype_without_fsdp(self, make_vllm_server):
        from peft import LoraConfig

        self._train_one_step_and_save(
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=8),
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5").url,
        )

        checkpoint = os.path.join(self.tmp_dir, "checkpoint-1")
        with safe_open(os.path.join(checkpoint, "adapter_model.safetensors"), "pt") as f:
            assert {f.get_slice(key).get_dtype() for key in f.keys()} == {"F32"}

    @pytest.mark.skipif("TRL_TEST_FSDP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    @pytest.mark.usefixtures("stub_rollout_worker", "stub_weight_transfer")
    def test_fsdp_checkpoint_body(self):
        self.tmp_dir = os.environ["TRL_TEST_FSDP_OUTPUT_DIR"]
        trainer = self._train_one_step_and_save(fsdp=True)
        assert trainer.is_fsdp_enabled

    @pytest.mark.skipif("TRL_TEST_EP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_train_expert_parallel_body(self, monkeypatch):
        from transformers.distributed import DistributedConfig

        monkeypatch.setattr(
            async_grpo_trainer_module, "AsyncRolloutWorker", partial(_StubRolloutWorker, samples_per_weight_sync=30)
        )
        world_size = int(os.environ["WORLD_SIZE"])
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=os.environ["TRL_TEST_EP_OUTPUT_DIR"],
            model_init_kwargs={
                "dtype": "bfloat16",
                "distributed_config": DistributedConfig(fsdp_size=world_size, ep_size=world_size),
            },
            learning_rate=0.1,
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            save_only_model=True,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        experts = trainer.model.get_parameter("model.language_model.layers.0.mlp.experts.gate_up_proj")
        assert experts.to_local().shape[0] == experts.shape[0] // world_size
        previous = {n: p.full_tensor().clone() for n, p in trainer.model.named_parameters() if p.requires_grad}

        trainer.train()

        for name, param in previous.items():
            assert not torch.equal(param, trainer.model.get_parameter(name).full_tensor()), f"{name} has not changed."

    @require_peft
    @pytest.mark.skipif("TRL_TEST_EP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    def test_train_expert_parallel_lora_body(self, make_vllm_server, monkeypatch):
        from peft import LoraConfig
        from transformers.distributed import DistributedConfig

        monkeypatch.setattr(
            async_grpo_trainer_module, "AsyncRolloutWorker", partial(_StubRolloutWorker, samples_per_weight_sync=30)
        )
        world_size = int(os.environ["WORLD_SIZE"])
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=os.environ["TRL_TEST_EP_OUTPUT_DIR"],
            model_init_kwargs={
                "dtype": "bfloat16",
                "distributed_config": DistributedConfig(fsdp_size=world_size, ep_size=world_size),
            },
            learning_rate=0.1,
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            save_only_model=True,
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM").url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"]),
        )
        previous = {n: p.clone() for n, p in trainer.model.named_parameters() if p.requires_grad}

        trainer.train()

        for name, param in previous.items():
            assert not torch.equal(param, trainer.model.get_parameter(name)), f"{name} has not changed."

    @require_peft
    @pytest.mark.skipif("TRL_TEST_EP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
    def test_expert_parallel_merged_sync_sends_merged_lora_weights_body(self, make_vllm_server, monkeypatch):
        # Sharded at load, the base weights are DTensors next to plain LoRA weights, so the merge goes through
        # `implicit_replication`
        from peft import LoraConfig
        from peft.tuners.lora import LoraLayer
        from transformers.distributed import DistributedConfig

        sent = {}

        class _RecordingWeightTransfer(_StubWeightTransfer):
            def send_weights(self, iterator):
                sent.update((name, tensor.clone()) for name, tensor in iterator)

        monkeypatch.setattr(async_grpo_trainer_module, "AsyncRolloutWorker", _StubRolloutWorker)
        server_url = make_vllm_server("trl-internal-testing/tiny-Qwen3MoeForCausalLM").url
        monkeypatch.setattr(async_grpo_trainer_module, "WeightTransferClient", _RecordingWeightTransfer)
        world_size = int(os.environ["WORLD_SIZE"])
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=os.environ["TRL_TEST_EP_OUTPUT_DIR"],
            model_init_kwargs={
                "dtype": "bfloat16",
                "distributed_config": DistributedConfig(fsdp_size=world_size, ep_size=world_size),
            },
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            save_only_model=True,
            vllm_server_base_url=server_url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            # Non-zero adapters, so that the merged weights differ from the base ones
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], init_lora_weights=False),
        )
        lora_layers = {
            name.removeprefix("base_model.model.") + ".weight": module
            for name, module in trainer.model.named_modules()
            if isinstance(module, LoraLayer)
        }
        base_weights = {name: module.get_base_layer().weight.full_tensor() for name, module in lora_layers.items()}
        trainer._sync_weight()

        for name, module in lora_layers.items():
            # vLLM gets the base weight with the adapter merged in, and the training model keeps its base weight
            if trainer.accelerator.is_main_process:
                expected = base_weights[name] + module.get_delta_weight("default")
                assert torch.equal(sent[name], expected.to(sent[name].dtype)), name
            torch.testing.assert_close(
                module.get_base_layer().weight.full_tensor(),
                base_weights[name],
                rtol=0,
                atol=0,
                msg=f"Parameter {name} has changed.",
            )

    @pytest.mark.parametrize(
        ("temperature", "logprobs_mode", "top_k", "score_centering"),
        [
            (0.7, "processed_logprobs", 0, True),
            (0.7, "raw_logprobs", 0, True),
            (1.0, "raw_logprobs", 0, True),
            (1.0, "processed_logprobs", 3, True),
            (1.0, "raw_logprobs", 3, True),
            (0.7, "raw_logprobs", 0, False),  # the importance sampling ratio needs them too (#8555)
        ],
    )
    def test_checks_sampler_logprobs(self, temperature, logprobs_mode, top_k, score_centering, make_vllm_server):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        server = make_vllm_server(model_id, logprobs_mode=logprobs_mode)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                dtype="bfloat16",
                temperature=temperature,
                top_k=top_k,
                score_centering=score_centering,
                num_generations=2,
                max_concurrent_rollouts=2,
                max_completion_length=8,
                token_budget=128,
                max_steps=1,
                save_strategy="no",
                vllm_server_base_url=server.url,
                vllm_server_timeout=5.0,
            ),
            train_dataset=dataset,
        )
        if (temperature != 1.0 or top_k > 0) and logprobs_mode == "raw_logprobs":
            # The server reports a different distribution from the one it samples; reject it before collecting data.
            with pytest.raises(RuntimeError, match="Rollout worker child") as excinfo:
                trainer.train()
            assert "processed_logprobs" in str(excinfo.value.__cause__)
            assert server.generation_requests == 0
        else:
            trainer.train()
            assert trainer.state.global_step == 1
            assert server.generation_requests > 0
            assert math.isfinite(trainer.state.log_history[-1]["train_loss"])

    @pytest.mark.parametrize(
        "correction",
        [{}, {"top_k": 3}, {"score_centering": False}],
    )
    @pytest.mark.usefixtures("stub_rollout_worker", "stub_weight_transfer")
    def test_train_off_policy_correction(self, correction, peft_config=None):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            report_to="none",
            **correction,
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=peft_config,
        )
        previous_trainable_params = {
            n: param.clone() for n, param in trainer.model.named_parameters() if param.requires_grad
        }

        trainer.train()

        logs = trainer.state.log_history
        assert logs[-1]["train_loss"] is not None
        steps = [log for log in logs if "sampling/masked_mean" in log]
        assert steps and all(0 <= log["sampling/masked_mean"] <= 1 for log in steps)
        if training_args.score_centering:
            assert all(0 < log["sampling/sampler_mass"] <= 1 for log in steps)
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.usefixtures("stub_weight_transfer")
    @pytest.mark.parametrize("advantage", [-1.0, 1.0])
    @pytest.mark.parametrize(
        ("top_k", "num_sampler_logprobs", "tail_mass", "sampler_tail_mass"),
        [
            pytest.param(0, 2, 2e-2, 2e-4, id="unfiltered"),
            pytest.param(0, 2, 2e-6, 2e-8, id="small-sampler-tail"),
            pytest.param(0, 2, 6e-7, 1.5e-6, id="small-policy-tail"),
            pytest.param(4, 4, None, None, id="full-support"),
        ],
    )
    def test_constant_advantage_has_zero_expected_gradient(
        self, advantage, top_k, num_sampler_logprobs, tail_mass, sampler_tail_mass
    ):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                bf16=False,
                top_k=top_k,
                num_sampler_logprobs=num_sampler_logprobs,
                max_steps=1,
            ),
            train_dataset=dataset,
        )
        trainer.current_gradient_accumulation_steps = 1
        model = trainer.model
        # A single unforked sequence has the same attention under SDPA and tree attention; fp32 resolves the tiny tails.
        model.set_attn_implementation("sdpa")
        # Untie the head so setting its logits leaves the prompt's hidden state unchanged.
        model.config.tie_word_embeddings = False
        model.resize_token_embeddings(5 if top_k else 4, mean_resizing=False)
        model.eval()
        if top_k:
            # The fifth token has positive trainer mass but zero sampler mass; replay must exclude it from normalization.
            p = torch.tensor([0.108, 0.162, 0.315, 0.315, 0.1], device=torch_device)
            q = torch.tensor([0.6, 0.2, 0.19, 0.01, 0.0], device=torch_device)
        else:
            # Keep q proportional to p on the tail so centering is exact under the estimator's tail assumption.
            # The entire tail lies outside the masked-IS bounds, so its retained mass should be zero.
            p = torch.tensor([0.6, 0.4 - tail_mass, tail_mass / 2, tail_mass / 2], device=torch_device)
            q = torch.tensor(
                [0.6, 0.4 - sampler_tail_mass, sampler_tail_mass / 2, sampler_tail_mass / 2], device=torch_device
            )
        with torch.no_grad():
            hidden = model.base_model(input_ids=torch.tensor([[1]], device=torch_device)).last_hidden_state[0, 0]
            model.get_output_embeddings().weight.copy_(p.log()[:, None] * hidden / hidden.square().sum())
            torch.testing.assert_close(
                model(input_ids=torch.tensor([[1]], device=torch_device)).logits[0, 0].softmax(-1), p
            )

        # A reward determined by the prefix makes the advantage independent of this token, even when other group
        # members have different rewards. Sum the exact sampler expectation to isolate systematic gradient drift.
        collator = DataCollatorForRollout(pad_token_id=0)
        expected_loss = 0.0
        for token_id, probability in enumerate(q):
            if probability == 0:
                continue
            sample = _tree_sample([1, token_id], n_prompt=1, advantage=advantage)
            sample["old_log_probs"][1] = probability.log().item()
            if top_k:
                sample["sampling_mask"] = np.arange(4, dtype=np.int64)
                sample["sampling_mask_counts"][1] = 4
            sample["sampler_ids"] = np.array([[-1] * num_sampler_logprobs, list(range(num_sampler_logprobs))])
            sample["sampler_log_probs"] = np.array(
                [[-np.inf] * num_sampler_logprobs, q[:num_sampler_logprobs].log().tolist()], dtype=np.float32
            )
            batch = {key: value.to(torch_device) for key, value in collator([[_tree_row([sample])]]).items()}
            expected_loss = expected_loss + probability * trainer.compute_loss(model, batch)
        expected_loss.backward()

        # Since z_v = w_v @ hidden, grad(w_v) @ hidden / ||hidden||^2 recovers grad(z_v) for this prompt.
        gradient = model.get_output_embeddings().weight.grad @ hidden / hidden.square().sum()
        torch.testing.assert_close(gradient, torch.zeros_like(gradient), atol=2e-7, rtol=0)

    @require_peft
    @pytest.mark.usefixtures("stub_rollout_worker")
    def test_train_score_centering_with_lora(self, make_vllm_server):
        from peft import LoraConfig

        server = make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        self.test_train_off_policy_correction(
            {"vllm_server_base_url": server.url}, peft_config=LoraConfig(target_modules=["q_proj", "v_proj"], r=8)
        )

    @pytest.mark.usefixtures("stub_rollout_worker", "stub_weight_transfer")
    def test_resume_from_checkpoint(self):
        # Checks that ignore_data_skip is True and that resume doesn't crash. The rollout-state file itself is
        # covered by TestRolloutStateCheckpoint.
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,
            num_generations=3,
            max_steps=2,
            save_steps=1,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            report_to="none",
        )

        # First run: train for 2 steps, which saves a checkpoint at step 1.
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        assert trainer.args.ignore_data_skip is True
        trainer.train()

        # Second run: resume from the step-1 checkpoint.
        checkpoint_dir = os.path.join(self.tmp_dir, "checkpoint-1")
        assert os.path.isfile(os.path.join(checkpoint_dir, "trainer_state.json"))

        training_args2 = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=3,
            num_generations=3,
            max_steps=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            report_to="none",
        )
        trainer2 = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args2,
            train_dataset=dataset,
        )
        assert trainer2.args.ignore_data_skip is True
        trainer2.train(resume_from_checkpoint=checkpoint_dir)


def _vision_parameter_names(model) -> set[str]:
    """Names of the parameters belonging to a vision-language model's vision tower.

    Located through the vision config, since module names differ across architectures (`visual` for Qwen-VL,
    `vision_tower` for Gemma 3, `vision_model` for SmolVLM).
    """
    vision_config = model.config.vision_config
    return {
        f"{module_name}.{parameter_name}"
        for module_name, module in model.named_modules()
        if isinstance(module, PreTrainedModel) and module.config is vision_config
        for parameter_name, _ in module.named_parameters()
    }


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
class TestAsyncGRPOTrainerVLM(TrlTestCase):
    """Text-only training on vision-language checkpoints. The vision tower is loaded (so parameter names match the
    vLLM server) but frozen, since the dataset carries no images."""

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=_LFM2_CONV_BEFORE_5_22,
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param("trl-internal-testing/tiny-Mistral3ForConditionalGeneration", id="mistral3"),
            pytest.param(
                "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
                id="muse-glimmer",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                id="muse-spark",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
                id="qwen3.8",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                id="qwen4-exp",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                id="qwen4-moe",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm"),
        ],
    )
    @pytest.mark.xfail(raises=ValueError, reason="Images are not supported", strict=True)
    def test_train_vlm(self, model_id, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            # note: num_generations=2 is only suitable for CI testing; production training should use more generations
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server(model_id).url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=[
                    _INKLING2_BEFORE_5_27_1,
                    pytest.mark.xfail(
                        raises=RuntimeError,
                        reason="The tiny model's random completions never open an answer, so they all parse to the same "
                        "empty one, get the same reward and leave nothing to learn",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=[
                    _INKLING2_BEFORE_5_27_1,
                    pytest.mark.xfail(
                        raises=RuntimeError,
                        reason="The tiny model's random completions never open an answer, so they all parse to the same "
                        "empty one, get the same reward and leave nothing to learn",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=_LFM2_CONV_BEFORE_5_22,
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param(
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.18.0"),
                        reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                    ),
                    pytest.mark.xfail(
                        Version("5.24.0") <= Version(transformers.__version__) < Version("5.28.0")
                        and not Version(transformers.__version__).is_devrelease,
                        raises=TypeError,
                        reason="transformers 5.24 to 5.27 fail the MiniCPM-V 4.7 forward on the router logits of its MoE backbone, "
                        "fixed in huggingface/transformers#51943",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-Mistral3ForConditionalGeneration", id="mistral3"),
            pytest.param(
                "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
                id="muse-glimmer",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.15.0"),
                        reason="Muse Glimmer was introduced in transformers-5.15.0",
                    ),
                    pytest.mark.xfail(
                        raises=RuntimeError,
                        reason="The tiny model's random completions never open an answer, so they all parse to the same "
                        "empty one, get the same reward and leave nothing to learn",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                id="muse-spark",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.20.0"),
                        reason="Muse Spark Open was introduced in transformers-5.20.0",
                    ),
                    pytest.mark.xfail(
                        raises=RuntimeError,
                        reason="The tiny model's random completions never open an answer, so they all parse to the same "
                        "empty one, get the same reward and leave nothing to learn",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
                id="qwen3.8",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                id="qwen4-exp",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                id="qwen4-moe",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm"),
        ],
    )
    def test_train_vlm_text_only_data(self, model_id, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server(model_id).url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the trainable params have changed and the frozen ones (vision tower, projector) have not
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if not new_param.requires_grad:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Qwen4-Exp and Qwen4: the QSA indexer only picks which tokens attention reads, so the loss sends it no
            # gradient. Assert it stays frozen.
            elif (
                model_id
                in (
                    "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                    "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                )
                and ".indexer." in n
            ):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_vision_dataset_with_text_model_raises(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_only", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="vision-related"):
            AsyncGRPOTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
            )

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
        ],
    )
    @require_peft
    def test_train_vlm_peft(self, model_id, make_vllm_server):
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            # note: num_generations=2 is only suitable for CI testing; production training should use more generations
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server(model_id).url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"]),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
        ],
    )
    @require_peft
    def test_train_vlm_peft_model(self, model_id, make_vllm_server):
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="float32")
        model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"]))
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            # note: num_generations=2 is only suitable for CI testing; production training should use more generations
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server(model_id).url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )

        previous_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the adapter params have changed and all the other params have not changed
        for n, param in previous_params.items():
            new_param = trainer.model.get_parameter(n)
            if "lora_" in n:
                assert not torch.equal(param, new_param), f"Adapter parameter {n} has not changed."
            else:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")

    @pytest.mark.xfail(raises=ValueError, reason="Images are not supported", strict=True)
    def test_train_vlm_multi_image(self, make_vllm_server):
        model_id = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
        dataset = load_dataset("trl-internal-testing/zen-multi-image", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            # note: num_generations=2 is only suitable for CI testing; production training should use more generations
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server(model_id).url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        # Some samples have no image: their batches leave the vision tower without gradients
        assert trainer.args.ddp_find_unused_parameters

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.xfail(raises=TypeError, reason="`log_multimodal` is not supported", strict=True)
    def test_train_vlm_log_multimodal_false(self, make_vllm_server):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_only", split="train")

        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            vllm_server_base_url=make_vllm_server("trl-internal-testing/tiny-Gemma3ForConditionalGeneration").url,
            report_to="none",
            log_completions=True,
            log_multimodal=False,
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
        )
        trainer.train()
        assert len(trainer._logs["images"]) == 0

    @_GATED_DELTANET_BEFORE_5_15
    @pytest.mark.xfail(raises=ValueError, reason="Images are not supported", strict=True)
    @require_response_parsing
    def test_train_with_tools_multimodal_response(self, make_vllm_server):
        # Test that tools returning images (multimodal responses) work correctly with a VLM.
        # The tool returns a list of content blocks including an image.
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            # note: num_generations=2 is only suitable for CI testing; production training should use more generations
            max_completion_length=512,
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
            # Reward must vary across completions, otherwise GRPO advantages are all zero and no parameters update
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[screenshot_image_tool],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                "<tool_call>\n<function=screenshot_image_tool>\n</function>\n</tool_call><|im_end|>",
                "I don't know any tool<|im_end|>",
            ],
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # With num_generations=2: 1 out of 2 completions is a tool call (1/2), and it succeeds (0 failures).
        # Tool metrics are logged only by the steps that scored a group. The first one comes before a repeated prompt can
        # shift the scripted turns
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] == pytest.approx(1 / 2)
        assert logged["tools/failure_frequency"] == pytest.approx(0.0)

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @_GATED_DELTANET_BEFORE_5_15
    @pytest.mark.xfail(raises=ValueError, reason="Images are not supported", strict=True)
    @require_response_parsing
    def test_train_with_tools_text_response_multimodal_prompt(self, make_vllm_server):
        # Test that tools returning text (non-multimodal response) work correctly with a VLM prompt having images.
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=2,
            num_generations=2,
            max_completion_length=512,
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
            # Reward must vary across completions, otherwise GRPO advantages are all zero and no parameters update
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[screenshot_tool],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                "<tool_call>\n<function=screenshot_tool>\n</function>\n</tool_call><|im_end|>",
                "I don't know any tool<|im_end|>",
            ],
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # Tool metrics are logged only by the steps that scored a group. The first one comes before a repeated prompt can
        # shift the scripted turns
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] == pytest.approx(1 / 2)
        assert logged["tools/failure_frequency"] == pytest.approx(0.0)

        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def _trainer(self, model_id, **config_kwargs):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            # `TokenBudgetBatcher` only closes a row once the next sample no longer fits, and these checkpoints
            # render a `zen` row to ~36 tokens: at 256 no row ever closes and training blocks on an empty queue.
            token_budget=64,
            vllm_server_timeout=5.0,  # short timeout so test fails fast if queue runs dry
            report_to="none",
            **config_kwargs,
        )
        return AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,  # unused: the stub pre-computes rewards
            args=training_args,
            train_dataset=dataset,
        )

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.18.0"),
                    reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                ),
            ),
        ],
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_vision_tower_is_frozen(self, model_id):
        trainer = self._trainer(model_id)

        vision = _vision_parameter_names(trainer.model)
        frozen = {n for n, p in trainer.model.named_parameters() if not p.requires_grad}
        trainable = {n for n, p in trainer.model.named_parameters() if p.requires_grad}
        assert vision
        assert vision <= frozen
        assert trainable and not (trainable & vision)

        # Frozen parameters get no optimizer state: the optimizer only sees the text tower.
        trainer.create_optimizer()
        optimized = {p.data_ptr() for group in trainer.optimizer.param_groups for p in group["params"]}
        assert optimized == {p.data_ptr() for n, p in trainer.model.named_parameters() if n in trainable}

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=_INKLING2_BEFORE_5_27_1,
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=_LFM2_CONV_BEFORE_5_22,
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param(
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.18.0"),
                    reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
                id="mistral3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) >= Version("5.24.0"),
                    reason="Dequantized models lose their weight conversions: https://github.com/huggingface/transformers/pull/52353",
                    strict=True,
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
                id="muse-glimmer",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                id="muse-spark",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
                id="qwen3.8",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=_GATED_DELTANET_BEFORE_5_15,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                id="qwen4-exp",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                id="qwen4-moe",
                marks=_INDEXED_ATTENTION_BEFORE_5_27,
            ),
            pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm"),
        ],
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_weight_sync_streams_every_weight(self, model_id):
        # The whole point of loading the full VLM: parameter names must match the vLLM server, which serves the
        # `*ForConditionalGeneration` checkpoint, not the text tower alone. The frozen vision weights and the
        # persistent buffers (#8786) are streamed too: vLLM's direct reload rejects an update that doesn't resend
        # every weight it loaded.
        trainer = self._trainer(model_id)
        streamed = dict(trainer._streaming_iter())

        with safe_open(hf_hub_download(model_id, "model.safetensors"), "pt") as f:
            checkpoint = set(f.keys())
        # The trainer sends FP8 checkpoints dequantized, without their scales (#9173)
        fp8_suffixes = ("weight_scale", "weight_scale_inv", "activation_scale", "weight_amax", "scale_denominator")
        scales = {name for name in checkpoint if name.endswith(fp8_suffixes)}
        assert streamed.keys() == checkpoint - scales

    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Gemma 4 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    @require_response_parsing
    def test_train_with_tools_gemma4(self, make_vllm_server):
        # Gemma 4 ends a tool call with `<|tool_response>` and a turn with `<turn|>`, not with its tokenizer's eos
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # VLM training is memory intensive, reduce batch size to avoid OOM
            num_generations=2,  # VLM training is memory intensive, reduce num_generations to avoid OOM
            max_completion_length=512,
            max_concurrent_rollouts=2,  # one group at a time, so that each group gets the 2 scripted first turns
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            # Reward must vary across completions, otherwise GRPO advantages are all zero and no parameters update
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[screenshot_tool],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                "<|tool_call>call:screenshot_tool{}<tool_call|><|tool_response>",
                "I don't know any tool<turn|>",
            ],
            after_tool="Done!<turn|>",
            tool_response_marker="<tool_response|>",
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # Tool metrics are logged only by the steps that scored a group
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] == pytest.approx(1 / 2)
        assert logged["tools/failure_frequency"] == pytest.approx(0.0)
        # Both completions end on one of Gemma 4's eos ids, so none is clipped
        assert logged["completions/clipped_ratio"] == 0.0

        # Only the text model trains: the rest (vision tower, multimodal embedder) is frozen
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if new_param.requires_grad:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."
            else:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")

    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    @pytest.mark.skipif(
        torch.version.hip is not None
        or not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9),
        reason="DeepSeek's MLA has a V head dim different from Q/K, which FlashAttention-3 supports on Hopper only",
    )
    @require_response_parsing
    def test_train_with_tools_deepseekv3(self, make_vllm_server):
        # DeepSeek-V3's template only renders string tool-call arguments, so the trainer must swap in the training one
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        server = make_vllm_server("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        training_args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=2,  # reduce the batch size to reduce memory usage
            num_generations=2,  # reduce the number of generations to reduce memory usage
            max_completion_length=128,
            max_concurrent_rollouts=2,  # one group at a time, so that each group gets the 2 scripted first turns
            vllm_server_base_url=server.url,
            report_to="none",
        )
        trainer = AsyncGRPOTrainer(
            model="trl-internal-testing/tiny-DeepseekV3ForCausalLM",
            # Reward must vary across completions, otherwise GRPO advantages are all zero and no parameters update
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            tools=[multiply_tool],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        server.script = ScriptedTurns(
            trainer.processing_class,
            first_turns=[
                "</think>\n\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>multiply_tool\n```json\n"
                '{"a": 3, "b": 4}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>',
                "</think>\n\nI don't know any tool<｜end▁of▁sentence｜>",
            ],
            after_tool="Done!<｜end▁of▁sentence｜>",
            tool_response_marker="<｜tool▁output▁begin｜>",
        )
        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        # Tool metrics are logged only by the steps that scored a group
        logged = next(log for log in trainer.state.log_history if "tools/call_frequency" in log)
        assert logged["tools/call_frequency"] == pytest.approx(1 / 2)
        assert logged["tools/failure_frequency"] == pytest.approx(0.0)

        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."


def _checkpoint_trainer(output_dir, dataset_start_index=0):
    model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
    dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
    trainer = AsyncGRPOTrainer(
        model=model_id,
        reward_funcs=str_length_reward,
        args=AsyncGRPOConfig(output_dir=output_dir, report_to="none"),
        train_dataset=dataset,
    )
    trainer.rollout_worker._loop_kwargs["dataset_start_index"] = dataset_start_index
    return trainer


class TestRolloutStartIndex(TrlTestCase):
    def test_rollout_loop_skips_to_start_index(self):
        dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": f"row_{i}"}] for i in range(10)]})
        loop = _rollout_loop(dataset=dataset, num_generations=2, dataset_start_index=3)
        it = loop._repeat_iterator()
        _group_id, _row_index, row = next(it)
        assert row["prompt"] == [{"role": "user", "content": "row_3"}]

    def test_rollout_loop_starts_a_streaming_dataset_at_row_0(self):
        dataset = Dataset.from_dict(
            {"prompt": [[{"role": "user", "content": f"row_{i}"}] for i in range(10)]}
        ).to_iterable_dataset()
        loop = _rollout_loop(dataset=dataset, num_generations=2)
        _group_id, row_index, row = next(loop._repeat_iterator())
        assert (row_index, row["prompt"]) == (0, [{"role": "user", "content": "row_0"}])


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
@pytest.mark.usefixtures("stub_rollout_worker", "stub_weight_transfer")
class TestRolloutStateCheckpoint(TrlTestCase):
    """Prompt-index checkpoint/resume logic, on a real trainer with the stub rollout worker."""

    def _trainer_at_step_5(self, trained_groups, dataset_start_index=10):
        trainer = _checkpoint_trainer(self.tmp_dir, dataset_start_index)
        trainer.state.global_step = 5
        trainer._trained_groups = trained_groups
        return trainer

    def test_save_checkpoint_writes_rollout_state(self):
        trainer = self._trainer_at_step_5({0, 1, 2, 3, 4}, dataset_start_index=10)

        with patch.object(_BaseTrainer, "_save_checkpoint"):
            trainer._save_checkpoint(trainer.model, None)

        with open(os.path.join(self.tmp_dir, "checkpoint-5", "rollout_state.json"), encoding="utf-8") as f:
            data = json.load(f)
        assert data["prompt_index"] == 15  # dataset_start_index(10) + first_untrained(5)

    def test_save_checkpoint_skips_dropped_groups(self):
        trainer = self._trainer_at_step_5({0, 1, 3, 4}, dataset_start_index=10)
        trainer._dropped_groups = {2}

        with patch.object(_BaseTrainer, "_save_checkpoint"):
            trainer._save_checkpoint(trainer.model, None)

        with open(os.path.join(self.tmp_dir, "checkpoint-5", "rollout_state.json")) as f:
            assert json.load(f)["prompt_index"] == 15

    def test_save_checkpoint_writes_rollout_state_before_the_hub_push(self):
        # `super()._save_checkpoint` is what uploads the checkpoint folder under `hub_strategy="checkpoint"`, so the
        # file has to exist by the time it runs. Writing it from an `on_save` callback would not: `Trainer` fires
        # `on_save` only after `_save_checkpoint` returns, leaving the Hub copy without it.
        trainer = self._trainer_at_step_5({0, 1})
        written_before_super = []

        def record(*_args, **_kwargs):
            written_before_super.append(
                os.path.isfile(os.path.join(self.tmp_dir, "checkpoint-5", "rollout_state.json"))
            )

        with patch.object(_BaseTrainer, "_save_checkpoint", side_effect=record):
            trainer._save_checkpoint(trainer.model, None)

        assert written_before_super == [True]

    def test_save_checkpoint_skips_holes_left_by_stale_drops(self):
        # Group 2 was never trained (all of its rollouts were dropped as stale), so the cursor stops there: those
        # prompts get re-generated on resume instead of being silently skipped.
        trainer = self._trainer_at_step_5({0, 1, 3, 4, 5}, dataset_start_index=0)

        with patch.object(_BaseTrainer, "_save_checkpoint"):
            trainer._save_checkpoint(trainer.model, None)

        with open(os.path.join(self.tmp_dir, "checkpoint-5", "rollout_state.json"), encoding="utf-8") as f:
            assert json.load(f)["prompt_index"] == 2

    def test_resume_skips_groups_consumed_after_the_cursor(self):
        # Groups finish out of order: group 2 was still generating while 3 and 5 trained and 4 was dropped. The resume
        # restarts at prompt 2, so the worker must report 3, 4 and 5 as consumed instead of generating them again.
        trainer = self._trainer_at_step_5({0, 1, 3, 5}, dataset_start_index=0)
        trainer._dropped_groups = {4}
        with patch.object(_BaseTrainer, "_save_checkpoint"):
            trainer._save_checkpoint(trainer.model, None)

        resumed = _checkpoint_trainer(self.tmp_dir)
        with patch.object(_BaseTrainer, "_inner_training_loop", return_value=None):
            resumed._inner_training_loop(resume_from_checkpoint=os.path.join(self.tmp_dir, "checkpoint-5"))

        loop_kwargs = resumed.rollout_worker._loop_kwargs
        loop = _rollout_loop(
            num_generations=2,
            dataset_start_index=loop_kwargs["dataset_start_index"],
            consumed_groups=loop_kwargs["consumed_groups"],
        )
        rows = [(row_index, row is not None) for _, row_index, row in itertools.islice(loop._repeat_iterator(), 7)]
        assert rows == [(2, True), (2, True), (3, False), (4, False), (5, False), (6, True), (6, True)]
        assert resumed._dropped_groups == {1, 2, 3}

    def test_resume_wraps_an_epoch_consumed_before_the_resume(self):
        dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": f"row_{i}"}] for i in range(3)]})
        loop = _rollout_loop(num_generations=2, dataset=dataset, dataset_start_index=2, consumed_groups=[1, 2, 3])
        rows = [(row_index, row is not None) for _, row_index, row in itertools.islice(loop._repeat_iterator(), 7)]
        assert rows == [(2, True), (2, True), (0, False), (1, False), (2, False), (0, True), (0, True)]

    def test_inner_training_loop_sets_dataset_start_index_from_file(self):
        checkpoint_dir = os.path.join(self.tmp_dir, "checkpoint-10")
        os.makedirs(checkpoint_dir)
        with open(os.path.join(checkpoint_dir, "rollout_state.json"), "w", encoding="utf-8") as f:
            json.dump({"prompt_index": 77, "model_version": 42}, f)

        trainer = _checkpoint_trainer(self.tmp_dir)

        with patch.object(_BaseTrainer, "_inner_training_loop", return_value=None):
            trainer._inner_training_loop(resume_from_checkpoint=checkpoint_dir)

        assert trainer.rollout_worker._loop_kwargs["dataset_start_index"] == 77
        # Epochs are counted in prompts trained, so a resumed run has to pick that count up too, or it would train
        # `num_train_epochs` more passes on top of the ones already done.
        assert trainer._groups_before_resume == 77
        # Adapter names are derived from `model_version`, so restarting it at 0 would republish a different adapter
        # under a name a still-running vLLM server already holds, and strand the previous run's directories outside
        # the eviction window.
        assert trainer.model_version == 42
        assert trainer.rollout_worker._model_version == 42

    def test_inner_training_loop_defaults_model_version_for_old_checkpoints(self):
        # Checkpoints written before `model_version` was serialized must still resume, restarting numbering at 0.
        checkpoint_dir = os.path.join(self.tmp_dir, "checkpoint-10")
        os.makedirs(checkpoint_dir)
        with open(os.path.join(checkpoint_dir, "rollout_state.json"), "w", encoding="utf-8") as f:
            json.dump({"prompt_index": 5}, f)

        trainer = _checkpoint_trainer(self.tmp_dir)
        trainer.model_version = 7  # a version the resume has to reset, not the 0 `__init__` starts from

        with patch.object(_BaseTrainer, "_inner_training_loop", return_value=None):
            trainer._inner_training_loop(resume_from_checkpoint=checkpoint_dir)

        assert trainer.model_version == 0


def _rollout_loop(loop_cls=AsyncRolloutLoop, **kwargs):
    # `AsyncRolloutLoop.__init__` only sets up state (no vLLM connection / generation happens here).
    model_id = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    config_fields = {f.name for f in dataclasses.fields(AsyncGRPOConfig)}
    config_kwargs = {k: kwargs.pop(k) for k in list(kwargs) if k in config_fields}
    config_kwargs.setdefault("max_completion_length", 32)
    config_kwargs.setdefault("max_concurrent_rollouts", 128)
    config_kwargs.setdefault("score_centering", "num_sampler_logprobs" in config_kwargs)
    config = AsyncGRPOConfig(report_to="none", **config_kwargs)
    kwargs = {
        "model_name": model_id,
        "dataset": load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train"),
        "reward_funcs": [str_length_reward],
        "processing_class": tokenizer,
        "eos_token_ids": [tokenizer.eos_token_id],
        "rollout_buffer": mp.Queue(),
        "model_version_value": mp.Value("i", 0),
        "token_allowance": mp.Value("q", 10**12),
        "heartbeat_value": mp.Value("d", 0.0),
        "failed_event": mp.Event(),
        "exception_info_queue": mp.Queue(),
        **kwargs,
    }
    return loop_cls(config, **kwargs)


class TestAsyncRolloutWorkerEnvironments(TrlTestCase):
    """Unit tests for the rollout worker's environment/tool wiring (no vLLM required)."""

    def _make_loop(self, environment_factory, dataset=None):
        if dataset is None:
            dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        return _rollout_loop(
            dataset=dataset, environment_factory=environment_factory, num_generations=2, max_concurrent_rollouts=4
        )

    def test_multiple_environments_expose_only_their_own_tools(self):
        loop = self._make_loop({"counter": CounterEnvironment, "echo": EchoEnvironment})
        try:
            assert loop._multi_environment is True
            # `self.tools` is the union, used only to decide whether a training chat template is needed.
            assert sorted(tool.__name__ for tool in loop.tools) == ["increment", "shout"]
            # The probe instances seed the reuse pool, so they are not wasted.
            assert len(loop._environment_pool["counter"]) == 1
            assert len(loop._environment_pool["echo"]) == 1
        finally:
            loop._loop.close()

    def test_tool_discovery_does_not_evaluate_properties(self):
        # The init-time probe lists an environment's tool methods. `inspect.getmembers` calls `getattr` on every name
        # before applying the predicate, so listing the instance would evaluate this property; listing the class
        # leaves it inert.
        class PropertyEnvironment:
            def reset(self, **kwargs): ...

            @property
            def reward(self) -> float:
                raise RuntimeError("`reward` must not be evaluated while discovering tools")

            def echo(self, text: str) -> str:
                """Echo the text back.

                Args:
                    text: Text to echo.

                Returns:
                    The text, unchanged.
                """
                return text

        loop = self._make_loop(PropertyEnvironment)
        try:
            assert [tool.__name__ for tool in loop.tools] == ["echo"]
        finally:
            loop._loop.close()

    def test_kv_cap_follows_vllm_load(self):
        # The KV cap starts at `KV cache tokens / max_model_len`, grows while the server reads clear, is cut
        # when KV usage passes 0.8 and holds until the pool has drained below it.
        import aiohttp
        from aiohttp import web
        from aiohttp.test_utils import TestServer

        PartialState()  # the worker logs via accelerate's logger, which needs an initialized state
        load = {"usage": 0.1, "polls": 0}

        async def metrics(request):
            load["polls"] += 1
            usage = load.pop("spike", load["usage"])  # a spike is served to one poll only
            return web.Response(
                text=f'vllm:cache_config_info{{block_size="16",engine="0",kv_cache_size_tokens="4000"}} 1.0\n'
                f'vllm:kv_cache_usage_perc{{engine="0"}} {usage}\n'
                f'vllm:num_requests_waiting{{engine="0"}} 0.0\n'
                f'vllm:num_preemptions_total{{engine="0"}} {100 + load["polls"]}\n'  # counts since server start
            )

        async def models(request):
            return web.json_response(
                {"data": [{"id": "m", "max_model_len": 1000}, {"id": "policy-v1", "max_model_len": None}]}
            )

        app = web.Application()
        app.router.add_get("/metrics", metrics)
        app.router.add_get("/v1/models", models)
        loop = _rollout_loop(num_generations=2, max_concurrent_rollouts=8, score_queue_maxsize=1000)
        loop._metrics_poll_s = 0.02
        loop._tokens_per_rollout = 1.0
        running = {"now": 0, "peak": 0}

        async def fake_generate_one(prompt, tools, group_id=0):
            running["now"] += 1
            running["peak"] = max(running["peak"], running["now"])
            await asyncio.sleep(0.05)
            running["now"] -= 1
            return Rollout([{"role": "assistant", "content": "x"}], [2, 3], [TurnRecord([1], [2, 3], [-0.1, -0.1])])

        loop.generate_one = fake_generate_one

        async def wait_until(condition):
            deadline = time.monotonic() + 5
            while not condition():
                assert time.monotonic() < deadline, "condition not met in time"
                await asyncio.sleep(0.01)

        async def run():
            async with TestServer(app) as server, aiohttp.ClientSession() as session:
                loop.vllm_server_url = str(server.make_url("")).rstrip("/")
                loop.session = session
                await loop._init_kv_cap()
                assert loop._kv_cap == 4
                stop_event = asyncio.Event()
                tasks = [
                    asyncio.create_task(loop._generate_loop(stop_event)),
                    asyncio.create_task(loop._control_loop(stop_event)),
                ]
                await wait_until(lambda: loop._kv_cap == 8)
                await wait_until(lambda: running["peak"] == 8 and load["polls"] >= 2)
                load["usage"] = 0.7
                load["spike"] = 0.9
                await wait_until(lambda: loop._kv_cap < 8)
                assert loop._kv_cap == 5
                await wait_until(lambda: running["now"] <= 5)
                running["peak"] = 0
                await asyncio.sleep(0.3)
                assert running["peak"] <= 5
                assert loop._kv_cap == 5
                load["usage"] = 0.1
                await wait_until(lambda: loop._kv_cap == 8)
                stop_event.set()
                await asyncio.gather(*tasks)

        try:
            asyncio.run(run())
            groups = []
            while not loop._groups_to_score.empty():
                group = loop._groups_to_score.get_nowait()
                if group is not None:  # the loop ends on a `None` sentinel for the score loop
                    groups.append(group)
            assert groups and all(len(group.completions) == 2 for group in groups)
            # One poll sizes the initial cap and the next only records the server's running total; each later poll reports
            # what was added since
            assert loop._metric_window.snapshot()["rollout/vllm_preemption_count"] == load["polls"] - 2
        finally:
            loop._loop.close()

    def test_environment_rewards_are_concurrent(self):
        class ConcurrentRewardEnvironment:
            barrier = None
            next_reward = 0

            def reset(self, **kwargs):
                type(self).next_reward += 1
                self.reward = float(type(self).next_reward)

            async def get_reward(self):
                await asyncio.wait_for(type(self).barrier.wait(), timeout=1)
                return self.reward

        loop = self._make_loop(ConcurrentRewardEnvironment)

        async def fake_generate_one(prompt, tools, group_id=0):
            return Rollout([{"role": "assistant", "content": "x"}], [2], [])

        async def run():
            ConcurrentRewardEnvironment.barrier = asyncio.Barrier(2)
            loop.generate_one = fake_generate_one
            stop_event = asyncio.Event()
            worker = asyncio.create_task(loop._generate_loop(stop_event))
            group = await asyncio.wait_for(loop._groups_to_score.get(), timeout=5)
            stop_event.set()
            await asyncio.wait_for(worker, timeout=5)
            return group

        try:
            group = loop._loop.run_until_complete(run())
            assert sorted(reward for _, reward in group.env_rewards) == [1.0, 2.0]
        finally:
            loop._loop.close()

    @require_response_parsing
    def test_environment_calls_run_off_the_event_loop_and_are_timed(self):
        reset_threads = []

        class SlowEnvironment:
            def reset(self, **kwargs):
                reset_threads.append(threading.current_thread())
                time.sleep(0.02)

            def step(self) -> str:
                """
                Take a step.
                """
                time.sleep(0.02)
                return "ok"

            def get_reward(self):
                time.sleep(0.02)
                loop._loop.call_soon_threadsafe(loop._stop_event.set)
                return 1.0

        loop = self._make_loop(SlowEnvironment)
        tool_call = loop.tokenizer.encode(_TOOL_CALL.replace('"t"', '"step"'), add_special_tokens=False)
        final = loop.tokenizer.encode(_FINAL, add_special_tokens=False)

        async def generate_one_turn(prompt_ids):
            ids = final if "<tool_response>" in loop.tokenizer.decode(prompt_ids) else tool_call
            return TurnRecord(prompt_ids, ids, [-0.1] * len(ids))

        loop.generate_one_turn = generate_one_turn
        PartialState()
        try:
            loop._loop.run_until_complete(loop._run_loops(stop_event=loop._stop_event))
        finally:
            loop._loop.close()

        rates = loop._metric_window.snapshot()
        assert reset_threads and all(t is not threading.main_thread() for t in reset_threads)
        for key in ("env/reset_s", "env/reward_s", "tools/step/latency_s"):
            assert rates[key][0] / rates[key][1] >= 0.02

    def test_unknown_environment_raises(self):
        # An example whose `environment` field doesn't match any configured environment should fail with a clear error
        # rather than a bare KeyError mid-rollout. The check fires before any generation, so no vLLM is needed here.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        dataset = dataset.map(lambda example: {"environment": "unknown"})

        loop = self._make_loop({"counter": CounterEnvironment}, dataset=dataset)
        try:
            with pytest.raises(ValueError, match="not among the environments"):
                loop._loop.run_until_complete(loop._generate_loop(stop_event=loop._stop_event))
        finally:
            loop._loop.close()


_TOKEN_IDS = itertools.count(1)


def _rollout_sample(length: int, advantage: float = 0.0, reward: float = 0.0) -> dict:
    # First token is a prompt token (completion_mask 0); the rest are completion tokens.
    input_ids = np.array([next(_TOKEN_IDS) for _ in range(length)], dtype=np.int64)
    return {
        "input_ids": input_ids,
        "completion_mask": np.array([0] + [1] * (length - 1), dtype=np.int64),
        "old_log_probs": np.zeros(length, dtype=np.float32),
        "sampling_mask": np.zeros(0, dtype=np.int64),
        "sampling_mask_counts": np.zeros(length, dtype=np.int64),
        "sampler_ids": np.full((length, 0), -1, dtype=np.int64),
        "sampler_log_probs": np.full((length, 0), -np.inf, dtype=np.float32),
        "advantage": advantage,
        "group_id": int(input_ids[0]),
        "metrics": {"reward": reward},
    }


def _tree_row(samples: list[dict]) -> TreeRow:
    row = TreeRow()
    for sample in samples:
        row.add(sample)
    return row


def _micro_batches(batcher):
    return ([row.samples for row in rows] for rows in batcher)


def _row_tokens(group: list[dict]) -> int:
    return sum(len(sample["input_ids"]) for sample in group)


class TestPackingAwareBatching(TrlTestCase):
    """Packing-aware dynamic batching is pure scheduling/tensorization, so these run without a GPU."""

    def test_token_budget_batcher_respects_budget_and_fills_every_row(self):
        source = (_rollout_sample(3) for _ in range(100))
        batcher = TokenBudgetBatcher(source, num_processes=2, token_budget=8, metrics=defaultdict(list))

        micro_batches = list(itertools.islice(_micro_batches(batcher), 5))
        assert len(micro_batches) == 5
        for groups in micro_batches:
            assert len(groups) == 2
            assert all(len(group) > 0 for group in groups)  # no rank forwards zero tokens
            assert all(_row_tokens(group) <= 8 for group in groups)  # peak memory bounded

    def test_token_budget_batcher_sizes_rows_dynamically(self):
        # Long samples pack few per row, short samples pack many — same budget, different counts.
        long_batcher = TokenBudgetBatcher(
            (_rollout_sample(5) for _ in range(100)), num_processes=2, token_budget=8, metrics=defaultdict(list)
        )
        short_batcher = TokenBudgetBatcher(
            (_rollout_sample(2) for _ in range(100)), num_processes=2, token_budget=8, metrics=defaultdict(list)
        )

        long_mb = next(_micro_batches(long_batcher))
        short_mb = next(_micro_batches(short_batcher))

        assert all(len(group) == 1 for group in long_mb)  # 5 + 5 > 8 -> one per row
        assert all(len(group) == 4 for group in short_mb)  # 2 * 4 = 8 -> four per row

    def test_token_budget_batcher_drops_oversized_sample(self):
        # A sample longer than the whole budget (12 > 8) fits in no row, so it is dropped, never emptying a row.
        PartialState()  # the drop path logs via accelerate's logger, which needs an initialized state
        source = (_rollout_sample(n) for n in ([12] + [3] * 60))
        batcher = TokenBudgetBatcher(source, num_processes=2, token_budget=8, metrics=defaultdict(list))
        for groups in itertools.islice(_micro_batches(batcher), 5):
            assert len(groups) == 2
            assert all(len(group) > 0 for group in groups)  # every row stays non-empty
            lengths = [len(sample["input_ids"]) for group in groups for sample in group]
            assert all(length <= 8 for length in lengths)  # the oversized sample (12) was dropped

    def test_collator_pads_unequal_rows(self):
        # The planner hands the collator a pre-partitioned micro-batch, wrapped in a length-1 list by the dataloader.
        collator = DataCollatorForRollout(pad_token_id=0, num_processes=2)
        a = _rollout_sample(3, advantage=1.0, reward=0.5)
        b = _rollout_sample(2, advantage=-1.0, reward=0.25)
        groups = [[a], [b]]

        batch = collator([[_tree_row(group) for group in groups]])

        assert batch["input_ids"].tolist() == [
            a["input_ids"].tolist(),
            b["input_ids"].tolist() + [0],
        ]  # b right-padded with pad_token_id
        assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 1, 0]]
        assert batch["position_ids"].tolist() == [[0, 1, 2], [0, 1, 0]]  # resets per sequence, 0-padded
        assert batch["shift_labels"].tolist() == [
            a["input_ids"][1:].tolist() + [-100],
            b["input_ids"][1:].tolist() + [-100, -100],
        ]
        assert batch["token_index"].tolist() == [[0, 1], [0, -1]]  # -1 marks inter-rank padding
        assert batch["advantages"].tolist() == [[1.0, 1.0], [-1.0, 0.0]]
        assert batch["segment_id"].tolist() == [[0, 0], [0, 0]]  # one sample per row
        assert batch["global_n_tokens"].tolist() == [3.0, 3.0]  # a: 2 + b: 1 completion tokens
        assert batch["global_n_forward_tokens"].tolist() == [5.0, 5.0]  # every token forwarded, prompts included
        assert batch["global_group_ids"].tolist() == [sorted({a["group_id"], b["group_id"]})] * 2
        # Per-sample rewards are aggregated here on rank 0 rather than broadcast with the batch and reduced back.
        assert collator.metrics["reward"] == [0.375]  # mean over the whole micro-batch: (0.5 + 0.25) / 2
        assert collator.metrics["batch/packing_ratio"] == [(5, 5)]  # nothing shared, every raw token forwarded

    def test_collator_lays_sampling_masks_end_to_end(self):
        # Candidate sets are ragged across tokens and samples: laid end to end per row with a count per position, each
        # at the position that predicts its token, like `shift_labels`. Rows are padded to the longest with -1 and 0.
        collator = DataCollatorForRollout(pad_token_id=0, num_processes=2)
        a = _rollout_sample(3)
        a["sampling_mask"] = np.array([1, 5, 7, 2], dtype=np.int64)
        a["sampling_mask_counts"] = np.array([0, 3, 1])
        a["sampler_ids"] = np.array([[-1, -1], [1, 5], [2, -1]])
        a["sampler_log_probs"] = np.array([[-np.inf, -np.inf], [-0.1, -0.2], [0.0, -np.inf]], dtype=np.float32)
        b = _rollout_sample(2)
        b["sampling_mask"] = np.array([1, 9], dtype=np.int64)
        b["sampling_mask_counts"] = np.array([0, 2])
        b["sampler_ids"] = np.array([[-1], [1]])
        b["sampler_log_probs"] = np.array([[-np.inf], [-0.3]], dtype=np.float32)

        batch = collator([[_tree_row([a]), _tree_row([b])]])

        assert batch["sampler_ids"].tolist() == [[[1, 5], [2, -1], [-1, -1]], [[1, -1], [-1, -1], [-1, -1]]]
        inf = math.inf
        torch.testing.assert_close(
            batch["sampler_log_probs"],
            torch.tensor([[[-0.1, -0.2], [0.0, -inf], [-inf, -inf]], [[-0.3, -inf], [-inf, -inf], [-inf, -inf]]]),
        )

        assert batch["sampling_mask"].tolist() == [[1, 5, 7, 2], [1, 9, -1, -1]]
        assert batch["sampling_mask_counts"].tolist() == [[3, 1, 0], [2, 0, 0]]
        batch = collator([[_tree_row([_rollout_sample(3)]), _tree_row([_rollout_sample(2)])]])
        assert batch["sampling_mask"].shape == (2, 0)
        assert batch["sampling_mask_counts"].tolist() == [[0, 0, 0], [0, 0, 0]]

    def test_collator_packs_multiple_samples_per_row(self):
        collator = DataCollatorForRollout(pad_token_id=0, num_processes=2)
        a = _rollout_sample(3, advantage=1.0, reward=0.5)
        c = _rollout_sample(2, advantage=2.0, reward=0.25)
        b = _rollout_sample(2, advantage=-1.0, reward=0.75)
        d = _rollout_sample(3, advantage=-2.0, reward=0.5)
        groups = [[a, c], [b, d]]  # both rows pack to 5 tokens -> no inter-rank padding

        batch = collator([[_tree_row(group) for group in groups]])

        assert batch["input_ids"].tolist() == [
            a["input_ids"].tolist() + c["input_ids"].tolist(),
            b["input_ids"].tolist() + d["input_ids"].tolist(),
        ]
        assert batch["position_ids"].tolist() == [[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]]  # resets at each sequence start
        labels = [s["input_ids"][1:].tolist() + [-100] for s in (a, c, b, d)]
        assert batch["shift_labels"].tolist() == [labels[0] + labels[1], labels[2] + labels[3]]
        assert batch["token_index"].tolist() == [[0, 1, 3], [0, 2, 3]]
        assert batch["advantages"].tolist() == [[1.0, 1.0, 2.0], [-1.0, -2.0, -2.0]]
        assert batch["segment_id"].tolist() == [[0, 0, 1], [0, 1, 1]]
        assert batch["global_n_tokens"].tolist() == [6.0, 6.0]  # a:2 + c:1 + b:1 + d:2 completion tokens
        assert batch["global_n_forward_tokens"].tolist() == [10.0, 10.0]  # 3 + 2 + 2 + 3
        assert collator.metrics["reward"] == [0.5]  # (0.5 + 0.25 + 0.75 + 0.5) / 4
        assert collator.metrics["batch/samples_per_row"] == [2.0]
        assert collator.metrics["batch/pad_frac"] == [(0, 10)]  # rows pack equal -> no inter-rank padding

    def test_collator_handles_a_ragged_metric_key_set(self):
        # A micro-batch mixes samples that carry `rewards/<func>/*` with samples that do not. Both orderings matter: a
        # first sample without the keys must not drop them, one with them must not KeyError on the rest.
        collator = DataCollatorForRollout(pad_token_id=0, num_processes=2)
        with_func = _rollout_sample(2, reward=1.0)
        with_func["metrics"] = {"reward": 1.0, "rewards/env/mean": 4.0}
        plain = _rollout_sample(2, reward=0.0)

        for groups in ([[plain], [with_func]], [[with_func], [plain]]):
            collator.metrics.clear()
            collator([[_tree_row(group) for group in groups]])
            assert collator.metrics["reward"] == [0.5]  # (1.0 + 0.0) / 2, over both samples
            assert collator.metrics["rewards/env/mean"] == [4.0]  # only the sample that carries it


def _tree_sample(tokens: list[int], n_prompt: int, advantage: float = 0.0, group_id: int = 0):
    return {
        "input_ids": np.array(tokens, dtype=np.int64),
        "completion_mask": np.array([0] * n_prompt + [1] * (len(tokens) - n_prompt), dtype=np.int64),
        "old_log_probs": np.array([0.0] * n_prompt + [-0.5] * (len(tokens) - n_prompt), dtype=np.float32),
        "sampling_mask": np.zeros(0, dtype=np.int64),
        "sampling_mask_counts": np.zeros(len(tokens), dtype=np.int64),
        "sampler_ids": np.full((len(tokens), 0), -1, dtype=np.int64),
        "sampler_log_probs": np.full((len(tokens), 0), -np.inf, dtype=np.float32),
        "advantage": advantage,
        "group_id": group_id,
        "metrics": {"reward": 0.0},
    }


class TestTreePacking(TrlTestCase):
    """Tree packing is CPU bookkeeping up to the attention call, so everything but the forward runs without a GPU."""

    ROWS = [
        _tree_sample([101, 102, 103, 201, 202], n_prompt=3, advantage=1.0),
        _tree_sample([101, 102, 103, 301, 302], n_prompt=3, advantage=-1.0),
        _tree_sample([101, 102, 103, 201, 202, 401], n_prompt=3, advantage=0.5),
    ]

    def test_shared_prefixes_are_forwarded_once(self):
        row = _tree_row(self.ROWS).pack()

        assert row["input_ids"].tolist() == [101, 102, 103, 201, 202, 202, 401, 103, 301, 302]
        assert row["position_ids"].tolist() == [0, 1, 2, 3, 4, 4, 5, 2, 3, 4]

    def test_one_packed_position_feeds_several_loss_terms(self):
        row = _tree_row(self.ROWS).pack()

        assert row["shift_labels"].tolist() == [-100, -100, 201, 202, -100, 401, -100, 301, 302, -100]
        assert row["token_index"].tolist() == [2, 3, 7, 8, 2, 3, 5]
        assert row["advantages"].tolist() == [1.0, 1.0, -1.0, -1.0, 0.5, 0.5, 0.5]
        assert row["segment_id"].tolist() == [0, 0, 1, 1, 2, 2, 2]

    def test_every_row_sees_exactly_its_own_causal_mask(self):
        row = _tree_row(self.ROWS).pack()

        seen = []
        for q_start, q_end, k_start, k_end in zip(
            row["tree_cu_chains_q"][:-1],
            row["tree_cu_chains_q"][1:],
            row["tree_cu_chains_k"][:-1],
            row["tree_cu_chains_k"][1:],
            strict=True,
        ):
            path = row["tree_kv_index"][k_start:k_end]
            for q in range(q_start, q_end):
                visible = path[: len(path) - (q_end - q) + 1]
                assert visible[-1] == q
                seen.append(tuple(row["input_ids"][visible].tolist()))
        prefixes = {tuple(s["input_ids"][: i + 1]) for s in self.ROWS for i in range(len(s["input_ids"]))}

        assert set(seen) == prefixes

    def test_collator_pads_tree_rows_and_keeps_the_segments_aligned(self):
        collator = DataCollatorForRollout(pad_token_id=0, num_processes=2)
        groups = [self.ROWS, [_tree_sample([101, 102, 103, 201, 202], n_prompt=3)]]

        batch = collator([[_tree_row(group) for group in groups]])

        assert batch["input_ids"].tolist() == [
            [101, 102, 103, 201, 202, 202, 401, 103, 301, 302],
            [101, 102, 103, 201, 202, 0, 0, 0, 0, 0],
        ]
        assert batch["attention_mask"].tolist() == [[1] * 10, [1] * 5 + [0] * 5]
        assert batch["tree_cu_seqlens_q"].tolist() == [[0, 2, 4, 5, 7, 10], [0, 5, 0, 0, 0, 0]]
        assert batch["tree_cu_chains_q"].tolist() == [[0, 5, 7, 10], [0, 5, 0, 0]]
        assert batch["tree_cu_chains_k"].tolist() == [[0, 5, 11, 16], [0, 5, 0, 0]]
        assert batch["tree_segment_parents"][0].tolist() == [-1, 0, 1, 1, 0]
        assert batch["tree_segment_depths"][0].tolist() == [0, 1, 2, 2, 1]
        assert batch["tree_sizes"].tolist() == [[5, 6, 16, 3, 5, 1, 2, 2], [5, 5, 5, 1, 1, 1, 0, 0]]
        assert batch["shift_labels"][1].tolist() == [-100, -100, 201, 202] + [-100] * 6
        assert collator.metrics["batch/packing_ratio"] == [(21, 15)]  # 21 raw tokens forwarded as 15

    def test_cost_counts_unique_tokens_and_surviving_score_pairs(self):
        row = _tree_row(self.ROWS)
        assert (len(row.tokens), row.load) == (10, 15 + 12 + 11)  # depths 1..5, then 3..5 and 5..6 for the branches

    # 10 20 30 40 50, 10 20 30 60 70 and 10 20 30 60 80: the trie drawn in `TreeRow`'s docstring
    FORKS = [[10, 20, 30, 40, 50], [10, 20, 30, 60, 70], [10, 20, 30, 60, 80]]

    @pytest.mark.parametrize(
        ("tokens", "shared"),
        [
            pytest.param([10, 20, 30, 40, 50], 5, id="copy"),
            pytest.param([10, 20, 30, 60, 80], 5, id="copy-of-a-fork"),
            pytest.param([10, 20, 30], 2, id="prefix"),  # its last 30 is keyed on no next token
            pytest.param([10, 20, 30, 40, 50, 60], 4, id="extension"),  # the 50 it shares ends a sample
            pytest.param([10, 20, 30, 60, 90], 3, id="fork-off-a-fork"),
            pytest.param([10, 21], 0, id="first-token-only"),
            pytest.param([11, 20, 30], 0, id="new-root"),
        ],
    )
    def test_cost_counts_only_the_tokens_the_row_lacks(self, tokens, shared):
        row = _tree_row([_tree_sample(forked, n_prompt=1) for forked in self.FORKS])
        n = len(tokens)

        assert row.cost(_tree_sample(tokens, n_prompt=1)) == (n * (n + 1) - shared * (shared + 1)) // 2

    def test_chains_are_laid_out_depth_first(self):
        packed = _tree_row([_tree_sample(forked, n_prompt=1) for forked in self.FORKS]).pack()

        assert packed["input_ids"].tolist() == [10, 20, 30, 40, 50, 30, 60, 70, 60, 80]
        assert packed["position_ids"].tolist() == [0, 1, 2, 3, 4, 2, 3, 4, 3, 4]
        assert packed["tree_cu_seqlens_q"].tolist() == [0, 2, 5, 6, 8, 10]
        assert packed["tree_segment_parents"].tolist() == [-1, 0, 0, 2, 2]

    def test_kv_rows_are_the_tokens_of_the_distinct_samples(self):
        # The least K/V a varlen call can hold: one contiguous root-to-leaf path per leaf
        samples = [_tree_sample(forked, n_prompt=1) for forked in self.FORKS]
        packed = _tree_row([*samples, samples[0]]).pack()  # a copy adds no leaf

        assert len(packed["tree_kv_index"]) == sum(len(forked) for forked in self.FORKS)
        assert packed["tree_cu_chains_q"].tolist() == [0, 5, 8, 10]
        assert packed["tree_kv_index"].tolist() == [0, 1, 2, 3, 4, 0, 1, 5, 6, 7, 0, 1, 5, 8, 9]

    def test_groups_share_a_common_prefix(self):
        rows = [_tree_sample([1, 2, 3, last], n_prompt=1, group_id=g) for g, last in ((0, 4), (1, 5))]
        packed = _tree_row(rows).pack()

        assert packed["input_ids"].tolist() == [1, 2, 3, 4, 3, 5]

    def _stream(self, n_groups, rows_per_group=2):
        """Groups of rows over their own 6-token prompt: 8 raw tokens each, but only 3 novel after the first."""
        for g in range(n_groups):
            for i in range(rows_per_group):
                yield _tree_sample([1000 * g + t for t in range(6)] + [100 + i, 200 + i], n_prompt=6, group_id=g)

    def test_budget_bounds_unique_tokens_so_more_rows_fit(self):
        tree = next(_micro_batches(TokenBudgetBatcher(self._stream(50), 2, 22, defaultdict(list))))

        assert sum(len(group) for group in tree) == 8  # two 11-unique-token groups per row, of two rows each

    def test_planner_reads_one_sample_of_lookahead(self):
        reads = 0

        def counted(source):
            nonlocal reads
            for sample in source:
                reads += 1
                yield sample

        batcher = TokenBudgetBatcher(counted(self._stream(50)), 2, 20, defaultdict(list))
        micro_batch = next(_micro_batches(batcher))

        assert reads == sum(len(group) for group in micro_batch) + 1

    def test_a_full_group_spills_into_a_lighter_row_rather_than_close(self):
        prompt = list(range(6))
        stream = [_tree_sample(prompt + [100 + i, 200 + i], n_prompt=6) for i in range(3)]
        stream.insert(2, _tree_sample([50, 51], n_prompt=1, group_id=1))
        stream.append(_tree_sample(prompt + [103, 203], n_prompt=6))  # its group's row is full, row 1 is light
        stream.append(_tree_sample(list(range(20, 34)), n_prompt=7, group_id=2))  # fits in neither row: closes
        batcher = TokenBudgetBatcher(iter(stream), 2, 14, defaultdict(list))

        micro_batch = next(_micro_batches(batcher))

        assert sum(len(group) for group in micro_batch) == 5
        assert any(sample is stream[4] for sample in micro_batch[1])

    def test_a_full_group_still_closes_when_spilling_would_lengthen_the_micro_batch(self):
        prompt = list(range(6))
        stream = [_tree_sample(prompt + [100 + i, 200 + i], n_prompt=6) for i in range(3)]
        stream.insert(2, _tree_sample(list(range(50, 55)), n_prompt=1, group_id=1))
        stream.append(_tree_sample(prompt + [103, 203, 303, 403, 503, 603], n_prompt=6))  # fits row 1, too costly
        batcher = TokenBudgetBatcher(iter(stream), 2, 20, defaultdict(list))

        micro_batch = next(_micro_batches(batcher))

        assert sum(len(group) for group in micro_batch) == 4

    def test_cost_is_the_load_add_adds(self):
        row = _tree_row([_tree_sample(list(range(6)) + [100, 200], n_prompt=6)])
        sample = _tree_sample(list(range(6)) + [101, 201], n_prompt=6)
        load = row.load

        cost = row.cost(sample)
        row.add(sample)

        assert cost == row.load - load == 6 + 7 + 8  # the shared prompt is free up to the fork, one token early

    def test_rows_of_identical_samples_still_close_a_micro_batch(self):
        source = (_tree_sample(list(range(10)), n_prompt=6) for _ in range(10_000))
        batcher = TokenBudgetBatcher(source, 2, 20, defaultdict(list))

        micro_batch = next(_micro_batches(batcher))

        assert all(len(group) > 0 for group in micro_batch)
        assert all(sum(sum(s["completion_mask"]) for s in group) <= 20 for group in micro_batch)

    def test_a_split_group_can_be_rejoined_on_either_row(self):
        prompt = list(range(1, 4))
        stream = [
            _tree_sample(prompt + list(range(10, 10 + n)), len(prompt) + n - t, group_id=0)
            for n, t in ((3, 3), (6, 6), (4, 4), (5, 5), (7, 4))
        ]
        stream.append(_tree_sample(list(range(20, 34)), n_prompt=7, group_id=1))  # fits in neither row: closes
        batcher = TokenBudgetBatcher(iter(stream), 2, 14, defaultdict(list))

        micro_batch = next(_micro_batches(batcher))

        assert sum(len(group) for group in micro_batch) == 5

    def test_a_group_is_split_rather_than_let_a_rank_starve(self):
        source = (_tree_sample(list(range(6)) + [100 + i, 200 + i], n_prompt=6, group_id=0) for i in range(100))
        batcher = TokenBudgetBatcher(source, 2, 10, defaultdict(list))

        for micro_batch in itertools.islice(_micro_batches(batcher), 3):
            assert all(len(group) > 0 for group in micro_batch)


class TestTreeIndexedAttention(TrlTestCase):
    """The tree ops of indexed attention layers against each token's own path, read as one plain sequence."""

    @staticmethod
    def _tree():
        # Two prompts, each with completions that share a prefix and fork, so paths cross several segments
        samples = []
        for group in range(2):
            prompt = [1 + 100 * group + i for i in range(9)]
            completions = [[1000 + 100 * i + j for j in range(7)] for i in range(3)]
            completions += [completions[0][:3] + [2000 + 100 * i + j for j in range(5)] for i in range(2)]
            samples += [_tree_sample(prompt + completion, len(prompt), advantage=1.0) for completion in completions]
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row(samples)]])
        tree = unpad_tree(batch)
        paths = tree["tree_paths"]
        # Each token's path as packed positions, from its root to itself
        token_paths = []
        cu_q, cu_k = tree["tree_cu_chains_q"].tolist(), tree["tree_cu_chains_k"].tolist()
        for chain in range(len(cu_q) - 1):
            path = tree["tree_kv_index"][cu_k[chain] : cu_k[chain + 1]].tolist()
            own = cu_q[chain + 1] - cu_q[chain]
            token_paths += [path[: len(path) - own + k + 1] for k in range(own)]
        return batch["input_ids"][:, : paths.n_tokens], tree, token_paths

    def test_paths_follow_each_token(self):
        _, tree, token_paths = self._tree()
        paths = tree["tree_paths"]

        expected_sees = torch.zeros(paths.n_tokens, paths.n_tokens, dtype=torch.bool)
        for token, path in enumerate(token_paths):
            expected_sees[token, path] = True
        tokens = torch.arange(paths.n_tokens)
        assert torch.equal(paths.sees(tokens, tokens), expected_sees)
        assert paths.depth.tolist() == [len(path) - 1 for path in token_paths]
        assert paths.sources(5).tolist() == [
            [path[-1 - k] if k < len(path) else -1 for k in range(5)] for path in token_paths
        ]

    @pytest.mark.parametrize("shift", [1, 2, 3])
    def test_shift_right_ignore_eos_follows_each_path(self, shift):
        input_ids, tree, token_paths = self._tree()
        eos = 1001  # a token on some paths but not others, after a shared prefix
        context = torch.full((1, 2), eos)

        shifted = tree_shift_right_ignore_eos(None, torch.cat((context, input_ids), dim=1), shift, eos, **tree)

        expected = []
        for path in token_paths:
            tokens = input_ids[0, path].tolist()
            back = tokens[len(tokens) - 1 - shift : len(tokens) - 1] if len(tokens) > shift else [eos]
            expected.append(eos if eos in back else back[0])
        assert shifted[0, :2].tolist() == [eos, eos]
        assert shifted[0, 2:].tolist() == expected

    def test_compression_groups_are_each_paths_groups(self):
        _, tree, token_paths = self._tree()
        group_size = 4
        last, members = tree["tree_paths"].groups(group_size)

        # Every full group of every path, once
        expected = {
            tuple(path[k : k + group_size])
            for path in token_paths
            for k in range(0, len(path) - group_size + 1, group_size)
        }
        assert {tuple(group) for group in members.tolist()} == expected
        assert len(members) == len(expected)
        assert members[:, -1].tolist() == last.tolist()
        states = torch.randn(1, len(token_paths), 8)
        groups, tail = tree_prepare_compression_groups(None, states, None, group_size, **tree)
        assert torch.equal(groups, states[:, members])
        assert torch.equal(tail, torch.zeros(1, group_size, 8))

    def test_selection_keeps_the_best_groups_of_each_path(self):
        _, tree, token_paths = self._tree()
        group_size, budget = 4, 8
        last, members = tree["tree_paths"].groups(group_size)
        # Distinct scores, so the best groups are unique
        scores = torch.randperm(len(token_paths) * len(last), generator=torch.Generator().manual_seed(0)).float()
        scores = scores.view(1, len(token_paths), len(last))

        indices = tree_select_compression_indices(None, scores, None, budget, group_size, **tree)

        for token, path in enumerate(token_paths):
            on_path = [j for j in range(len(last)) if last[j].item() in path]
            best = sorted(on_path, key=lambda j: -scores[0, token, j].item())[: budget // group_size]
            tail = path[len(path) - len(path) % group_size :]
            expected = sorted([p for j in best for p in members[j].tolist()] + tail)
            assert sorted(p for p in indices[0, token].tolist() if p >= 0) == expected

    def test_selection_keeps_the_best_tokens_of_each_path(self):
        _, tree, token_paths = self._tree()
        budget, n_tokens = 8, len(token_paths)
        # Distinct scores, so the best tokens are unique
        scores = torch.randperm(n_tokens**2, generator=torch.Generator().manual_seed(0)).float()
        scores = scores.view(1, n_tokens, n_tokens)

        indices = tree_select_indexer_tokens(None, scores, None, budget, **tree)

        for token, path in enumerate(token_paths):
            best = sorted(path, key=lambda p: -scores[0, token, p].item())[:budget]
            assert sorted(p for p in indices[0, token].tolist() if p >= 0) == sorted(best)

    def test_selection_of_a_chunk_of_queries_matches_the_full_selection(self):
        _, tree, token_paths = self._tree()
        last, _ = tree["tree_paths"].groups(4)
        scores = torch.randn(1, len(token_paths), len(last), generator=torch.Generator().manual_seed(0))

        full = tree_select_compression_indices(None, scores, None, 8, 4, **tree)
        chunks = torch.arange(len(token_paths)).split(3)
        chunked = [
            tree_select_compression_indices(None, scores[:, chunk], None, 8, 4, tree_queries=chunk, **tree)
            for chunk in chunks
        ]

        assert len(chunks) > 1
        assert torch.equal(torch.cat(chunked, dim=1), full)

    @pytest.mark.parametrize("kernelized", [False, True])
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.28.0"),
        reason="The indexer selector layers were introduced in transformers-5.28.0",
    )
    def test_selector_layer_follows_the_tree_in_chunks(self, kernelized):
        from transformers.models.qwen4_moe import modeling_qwen4_moe

        model = AutoModelForImageTextToText.from_pretrained(
            "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration"
        )
        assert patch_tree_ops(model, "indexed_attention")
        selector = next(m for m in model.modules() if isinstance(m, modeling_qwen4_moe.Qwen4MoeTextIndexerSelector))
        _, tree, token_paths = self._tree()
        last, _ = tree["tree_paths"].groups(selector.compress_ratio)
        generator = torch.Generator().manual_seed(0)
        q = torch.randn(1, len(token_paths), 2, selector.index_head_dim, generator=generator)
        k = torch.randn(1, len(last), selector.index_head_dim, generator=generator)
        scores = torch.einsum("bqhd,bkd->bqhk", q, k).relu().sum(dim=-2)
        expected = tree_select_compression_indices(
            None, scores, None, selector.token_budget, selector.compress_ratio, **tree
        )
        if kernelized:  # as `kernelize` does: the kernel's forward on the layer, which ignores the tree
            selector.forward = MethodType(lambda self, q, k, attention_mask, **kwargs: None, selector)

        with patch("trl.kernels.tree_indexed_attention._SCORES_PER_CHUNK", 3 * q.shape[2] * k.shape[1]):
            indices = selector(q, k, None, **tree)

        assert torch.equal(indices, expected)

    @pytest.mark.parametrize("dilation", [1, 2])
    @require_torch_accelerator
    @require_triton
    def test_causal_conv1d_follows_each_path(self, dilation):
        from trl.kernels.tree_gated_delta_rule import tree_causal_conv1d

        _, tree, token_paths = self._tree()
        tree = {
            key: value.to(torch_device) if isinstance(value, torch.Tensor) else value for key, value in tree.items()
        }
        channels, width = 8, 4
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(1, channels, len(token_paths), generator=generator).to(torch_device).requires_grad_()
        weight = torch.randn(channels, width, generator=generator).to(torch_device).requires_grad_()
        bias = torch.randn(channels, generator=generator).to(torch_device).requires_grad_()
        grad = torch.randn(1, channels, len(token_paths), generator=generator).to(torch_device)

        output = tree_causal_conv1d(None, x, weight, bias, activation="silu", dilation=dilation, **tree)
        output.backward(grad)
        grads = [t.grad for t in (x, weight, bias)]

        # Tap k reads the token k * dilation steps back on the path, none before its root
        taps = [
            [path[-1 - k * dilation] if k * dilation < len(path) else -1 for k in range(width)] for path in token_paths
        ]
        taps = torch.tensor(taps, device=torch_device)
        reference_inputs = [t.detach().clone().requires_grad_() for t in (x, weight, bias)]
        rx, rw, rb = reference_inputs
        read = rx[0][:, taps.clamp_min(0)] * (taps >= 0)  # (channels, tokens, width)
        reference = torch.nn.functional.silu((read * rw.flip(-1)[:, None, :]).sum(-1) + rb[:, None]).unsqueeze(0)
        reference.backward(grad)

        torch.testing.assert_close(output, reference)
        for actual, expected in zip(grads, (t.grad for t in reference_inputs), strict=True):
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize(
    ("model_id", "model_init_kwargs"),
    [
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", {}, id="qwen2"),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", {}, id="qwen2.5"),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", {}, id="qwen2-r1-distill"),
        pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM", {}, id="qwen3"),
        pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", {}, id="qwen3-instruct-2507"),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", {}, id="qwen3-moe"),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", {}, id="qwen3-coder"),
        pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", {}, id="qwen3-vl"),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
            {},
            id="qwen3.5-think",
            marks=_GATED_DELTANET_BEFORE_5_15,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
            {},
            id="qwen3.5-nothink",
            marks=_GATED_DELTANET_BEFORE_5_15,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
            {},
            id="qwen3.8",
            marks=_GATED_DELTANET_BEFORE_5_15,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
            {},
            id="qwen3.6-moe",
            marks=_GATED_DELTANET_BEFORE_5_15,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
            # bf16 noise flips the indexer's near-tied block picks on some GPUs, fp32 keeps the check tight
            {"dtype": torch.float32},
            id="qwen4-exp",
            marks=_INDEXED_ATTENTION_BEFORE_5_27,
        ),
        pytest.param(
            "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
            {},
            id="minicpm-v4.7",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.18.0"),
                reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
            # bf16 noise flips the indexer's near-tied block picks on some GPUs, fp32 keeps the check tight
            {"dtype": torch.float32},
            id="qwen4-moe",
            marks=_INDEXED_ATTENTION_BEFORE_5_27,
        ),
        pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning", {}, id="nemotron3.5-lightning"),
        pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-nano", {}, id="nemotron3-nano"),
        pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-super", {}, id="nemotron3-super"),
        pytest.param("trl-internal-testing/tiny-NemotronHForCausalLM-ultra", {}, id="nemotron3-ultra"),
        pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", {}, id="lfm2", marks=_LFM2_CONV_BEFORE_5_22),
        pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM-2.5", {}, id="lfm2.5", marks=_LFM2_CONV_BEFORE_5_22),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", {}, id="lfm2.5-moe", marks=_LFM2_CONV_BEFORE_5_22
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
            {},
            id="lfm2.5-vl",
            marks=_LFM2_CONV_BEFORE_5_22,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm3ForCausalLM",
            {},
            id="lfm3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.23.0"),
                reason="LFM3 was introduced in transformers-5.23.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", {}, id="qwen2-vl"),
        pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", {}, id="qwen2.5-vl"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", {}, id="llama3"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", {}, id="llama3.1"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", {}, id="llama3.2"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5", {}, id="minicpm5"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", {}, id="tinyllama"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", {}, id="mistral0.1"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", {}, id="mistral0.2"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", {}, id="mistral0.3"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", {}, id="mistral-nemo"),
        pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", {}, id="gemma"),
        pytest.param(
            "trl-internal-testing/tiny-Gemma2ForCausalLM",
            {"sliding_window": 16},
            id="gemma2",
            marks=pytest.mark.skipif(
                torch.version.hip is not None, reason="The AITER kernel used on ROCm has no softcap"
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", {}, id="gemma3"),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            {},
            id="gemma4",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.5.0"),
                reason="Gemma4 models were introduced in transformers-5.5.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
            {},
            id="gemma4-26b-a4b",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.5.0"),
                reason="Gemma4 models were introduced in transformers-5.5.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
            {},
            id="gemma4-unified",
            marks=[
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
                pytest.mark.xfail(
                    Version("5.27.0") <= Version(transformers.__version__) < Version("5.28.0")
                    and not Version(transformers.__version__).is_devrelease,
                    raises=ValueError,
                    reason="transformers 5.27 refuses FlashAttention on the language model of Gemma 4 Unified even "
                    "without images, fixed in huggingface/transformers#51880",
                    strict=True,
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
            # bf16 noise is a few percent on Inkling 2's gradients, fp32 keeps the check tight
            {"dtype": torch.float32},
            id="inkling2",
            marks=_INKLING2_BEFORE_5_27_1,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
            # bf16 noise is a few percent on Inkling 2's gradients, fp32 keeps the check tight
            {"dtype": torch.float32},
            id="inkling2-loop",
            marks=_INKLING2_BEFORE_5_27_1,
        ),
        pytest.param(
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
            {},
            id="deepseek-v3",
            marks=pytest.mark.skipif(
                torch.version.hip is not None
                or not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9),
                reason="DeepSeek's MLA has a V head dim different from Q/K, which FlashAttention-3 supports on Hopper only",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
            {},
            id="deepseek-v3-0528",
            marks=pytest.mark.skipif(
                torch.version.hip is not None
                or not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9),
                reason="DeepSeek's MLA has a V head dim different from Q/K, which FlashAttention-3 supports on Hopper only",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", {}, id="glm4-moe"),
        pytest.param(
            "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
            {
                "dtype": torch.float32,
                # All keys kept: many scores tie, and devices break ties differently
                "index_topk": 512,
                # Equal to the query head dim, like the real model
                "v_head_dim": 16,
                "ignore_mismatched_sizes": True,
            },
            id="glm-moe-dsa",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.27.0"),
                reason="Tree packing of indexed attention layers requires transformers>=5.27.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
            # All keys kept: many scores tie, and devices break ties differently
            {"dtype": torch.float32, "text_config": {"index_topk": 512}},
            id="mistral-large4",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.27.0"),
                reason="Tree packing of indexed attention layers requires transformers>=5.27.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", {}, id="phi3"),
        pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", {}, id="phi3.5"),
        pytest.param("trl-internal-testing/tiny-CohereForCausalLM", {}, id="cohere"),
        pytest.param(
            "trl-internal-testing/tiny-Cohere2ForCausalLM",
            {"sliding_window": 16},
            id="cohere2",
        ),
        pytest.param(
            "trl-internal-testing/tiny-Olmo3ForCausalLM",
            {"sliding_window": 16},
            id="olmo3",
        ),
        pytest.param(
            "trl-internal-testing/tiny-BeamForCausalLM",
            {},
            id="beam",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.1"),
                reason="Beam was introduced in transformers-5.20.1",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", {}, id="granite-moe"),
        pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", {}, id="granite-moe-hybrid"),
        pytest.param(
            "trl-internal-testing/tiny-LagunaForCausalLM",
            {},
            id="laguna",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.16.0"),
                reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", {}, id="smollm3"),
        pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", {}, id="smolvlm"),
        pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", {}, id="llava"),
        pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", {}, id="idefics2"),
        pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", {}, id="idefics3"),
        pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", {}, id="internvl"),
        pytest.param("trl-internal-testing/tiny-Mistral3ForConditionalGeneration", {}, id="mistral3"),
        pytest.param(
            "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
            {},
            id="muse-glimmer",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.15.0"),
                reason="Muse Glimmer was introduced in transformers-5.15.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
            {},
            id="muse-spark",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.0"),
                reason="Muse Spark Open was introduced in transformers-5.20.0",
            ),
        ),
    ],
)
@require_torch_accelerator
@pytest.mark.usefixtures("stub_weight_transfer")
class TestTreePackingParity(TrlTestCase):
    """A tree-packed micro-batch must give the GRPO loss and gradients of forwarding each of its samples on its own."""

    def _samples(self, truncated: bool):
        samples = []
        for group_id in range(2):
            prompt = [1 + 100 * group_id + i for i in range(64)]
            completions = [[1000 + 100 * i + j for j in range(24)] for i in range(4)]
            completions += [completions[0][:12] + [2000 + 100 * i + j for j in range(12)] for i in range(2)]
            for i, completion in enumerate(completions):
                # Advantages that don't sum to zero keep the loss away from 0, where only atol would apply (#9269)
                sample = _tree_sample(prompt + completion, len(prompt), advantage=i - 1.5, group_id=group_id)
                if truncated:
                    # Each completion token was drawn from a candidate set of 1 to 4 ids that holds it. The set depends
                    # only on the token and its position, so samples sharing a prefix agree on it.
                    candidates = []
                    for p in range(len(prompt), len(sample["input_ids"])):
                        candidates += [int(sample["input_ids"][p]) + k for k in range(1 + p % 4)]
                        sample["sampling_mask_counts"][p] = 1 + p % 4
                    sample["sampling_mask"] = np.array(candidates, dtype=np.int64)
                samples.append(sample)
        return samples

    @pytest.mark.parametrize("truncated", [False, True], ids=["full-vocab", "truncated-sampling"])
    def test_loss_and_grads_match_each_sample_alone(self, model_id, model_init_kwargs, truncated):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        trainer = AsyncGRPOTrainer(
            model=model_id,
            reward_funcs=str_length_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                model_init_kwargs={"dtype": torch.bfloat16, **model_init_kwargs},
                router_aux_loss_coef=0.0,
                report_to="none",
            ),
            train_dataset=dataset,
        )
        trainer.current_gradient_accumulation_steps = 1
        model = trainer.model.to(torch_device).train()
        for name, param in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                param.data.fill_(-4.0)
            # Some tiny models have all-zero weights (Qwen4-Exp's PLE short convolution), which would hide a leak there
            elif not param.any():
                torch.nn.init.normal_(param.data, std=0.02, generator=torch.Generator(param.device).manual_seed(0))
        samples = self._samples(truncated)
        # Sampler log-probs from the policy keep the importance ratios near 1: large ones amplify bf16 noise (#9269)
        batch = DataCollatorForRollout(pad_token_id=0)([[_tree_row(samples)]])
        captured = []
        with model.register_forward_hook(lambda _module, _inputs, outputs: captured.append(outputs.log_probs)):
            trainer.compute_loss(model, {key: value.to(torch_device) for key, value in batch.items()})
        token_index = batch["token_index"][batch["token_index"] >= 0]
        log_probs = captured[0].detach().flatten()[token_index.to(torch_device)].float().cpu().numpy()
        for sample, sample_log_probs in zip(samples, np.split(log_probs, len(samples)), strict=True):
            sample["old_log_probs"][-len(sample_log_probs) :] = sample_log_probs
        collator = DataCollatorForRollout(pad_token_id=0)
        # The per-sample reference uses this device's FlashAttention kernel (FlashAttention-2 on Blackwell, even where
        # tree attention runs FlashAttention-4), and Inkling 2 its eager attention for the relative bias and sinks.
        inkling2 = model.config.get_text_config().model_type in {"inkling2_text", "inkling2_loop_text"}
        if inkling2:
            model.activation_checkpointing_enable()
            reference = "eager"
        elif torch.version.hip:
            reference = "kernels-community/aiter-flash-attn@v2"
        elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            reference = "kernels-community/flash-attn2@v4"
        else:
            reference = "kernels-community/flash-attn3"
        packed = collator([[_tree_row(samples)]])
        alone = [DataCollatorForRollout(pad_token_id=0)([[_tree_row([sample])]]) for sample in samples]
        for batch in alone:
            batch["global_n_tokens"] = packed["global_n_tokens"]

        def run(batches):
            model.zero_grad()
            loss = sum(
                trainer.compute_loss(model, {key: value.to(torch_device) for key, value in batch.items()})
                for batch in batches
            )
            loss.backward()
            grads = {name: p.grad.float() for name, p in model.named_parameters() if p.grad is not None}
            return loss.detach().float(), grads

        # FlashAttention drops the keys indexed attention selects (Qwen4-Exp, Qwen4-MoE): their reference is sdpa
        if "indexed_attention" in (getattr(model.config.get_text_config(), "layer_types", None) or []):
            reference = "sdpa"
        packed_loss, packed_grads = run([packed])
        # Text-only inputs: FlashAttention goes on the language model, even if the full model refuses it (#8763)
        model.get_decoder().set_attn_implementation(reference)
        with patch("trl.trainer.async_grpo_trainer.unpad_tree", lambda inputs: {}):
            alone_loss, alone_grads = run(alone)

        assert collator.metrics["batch/packing_ratio"] == [(1056, 378)]
        torch.testing.assert_close(packed_loss, alone_loss, atol=1e-3, rtol=1e-3)
        assert packed_grads.keys() == alone_grads.keys()
        packed_grads, alone_grads = (
            torch.cat([g.flatten() for g in run.values()]) for run in (packed_grads, alone_grads)
        )
        assert (packed_grads - alone_grads).norm() < 2e-2 * alone_grads.norm()


class TestTreePackingRefusesUnsupportedModels(TrlTestCase):
    @pytest.mark.parametrize(
        ("model_id", "match"),
        [
            pytest.param("trl-internal-testing/tiny-FalconMambaForCausalLM", "linear_attention", id="falcon-mamba"),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                "linear_attention",
                id="glm5.3-flash",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.26.0"),
                    reason="Tree packing refuses GLM-5.3-Flash on its linear attention layers from transformers-5.26.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", "attention sinks", id="gpt-oss"),
        ],
    )
    def test_init_raises(self, model_id, match):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        with pytest.raises(ValueError, match=match):
            AsyncGRPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
            )

    def test_init_raises_on_short_conv_before_transformers_5_22(self):
        model_id = "trl-internal-testing/tiny-Lfm2ForCausalLM"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with patch("transformers.__version__", "5.21.0"), pytest.raises(ValueError, match="transformers>=5.22.0"):
            AsyncGRPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
            )

    def test_init_raises_on_gated_deltanet_before_transformers_5_15(self):
        model_id = "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        training_args = AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none")
        with patch("transformers.__version__", "5.14.0"), pytest.raises(ValueError, match="transformers>=5.15.0"):
            AsyncGRPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=training_args,
                train_dataset=dataset,
            )

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.18.0"),
        reason="The head dim check requires transformers>=5.18.0",
    )
    def test_init_raises_on_head_dim_above_256(self):
        # Like released Gemma 4 checkpoints, whose full-attention layers have a head dim of 512
        config = AutoConfig.from_pretrained("trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
        config_dict = config.to_dict()
        config_dict["text_config"]["per_layer_config"]["1"]["head_dim"] = 512  # layer 1 is the full-attention layer
        model = AutoModelForImageTextToText.from_config(type(config).from_dict(config_dict))
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        with pytest.raises(ValueError, match="head dim of 512"):
            AsyncGRPOTrainer(
                model=model,
                reward_funcs=str_length_reward,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
            )

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.27.0"),
        reason="Tree packing of indexed attention layers requires transformers>=5.27.0",
    )
    def test_init_raises_on_indexed_attention_head_dim_not_power_of_2(self):
        # Like DeepSeek-V3.2, whose queries and keys have a head dim of 192
        config = AutoConfig.from_pretrained("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", qk_nope_head_dim=16)
        model = AutoModelForCausalLM.from_config(config)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        with pytest.raises(ValueError, match="head dim of 24"):
            AsyncGRPOTrainer(
                model=model,
                reward_funcs=str_length_reward,
                args=AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
            )


def _finalize(turns, rollout_id="r0"):
    rows, _drifts = _chain_to_sequences(Rollout([], [], turns, rollout_id=rollout_id))
    return rows


class TestMetricReduction(TrlTestCase):
    """The value's shape and the key's suffix are the whole reduction API; nothing is registered or configured."""

    def test_gauge_is_meaned(self):
        assert _reduce_metric("perf/fwd_bwd_s", [1.0, 2.0, 6.0]) == 3.0

    def test_counter_is_summed(self):
        assert _reduce_metric("sample/dropped_stale_count", [1.0, 1.0, 1.0]) == 3.0

    def test_extrema(self):
        assert _reduce_metric("sample/forwarded_tokens_max", [3.0, 9.0, 5.0]) == 9.0
        assert _reduce_metric("clip_ratio/low_min", [3.0, 9.0, 5.0]) == 3.0
        # A `max`/`min` WORD, not a suffix, so the upstream spellings reduce correctly too.
        assert _reduce_metric("completions/max_length", [3.0, 9.0, 5.0]) == 9.0
        assert _reduce_metric("completions/min_length", [3.0, 9.0, 5.0]) == 3.0
        # ... and a name that merely contains those letters is still a gauge.
        assert _reduce_metric("perf/maximal_s", [2.0, 4.0]) == 3.0

    def test_rate_is_sum_over_sum_not_mean_of_ratios(self):
        # The two windows have rates 1 tok/s and 100 tok/s. Meaning the ratios would give 50.5; the honest rate is
        # total tokens over total seconds. This is the defect that made `training_tok/s` unusable.
        assert _reduce_metric(
            "perf/wall_clock_forwarded_tokens_per_s", [(100.0, 100.0), (100.0, 1.0)]
        ) == pytest.approx(200 / 101)

    def test_rate_with_zero_denominator_is_nan(self):
        assert math.isnan(_reduce_metric("perf/wall_clock_forwarded_tokens_per_s", [(0.0, 0.0)]))


class TestWorkerMetricPush(TrlTestCase):
    def test_snapshot_includes_every_update_once(self):
        window = _MetricWindow()
        for _ in range(2):
            window.update({"rollout/concurrency": 2.0, "rollout/vllm_retry_count": 1})
        window.update({"completions/mean_length": (9.0, 3), "completions/max_length": 8})
        window.update({"completions/mean_length": (1.0, 1), "completions/max_length": 3})
        first = window.snapshot()
        window.update({"completions/max_length": 2})

        assert first == {
            "rollout/concurrency": (4.0, 2),
            "rollout/vllm_retry_count": 2,
            "completions/mean_length": (10.0, 4),
            "completions/max_length": 8,
        }
        assert window.snapshot() == {"completions/max_length": 2}
        assert window.snapshot() == {}

    def test_counters_and_rates_ride_along_and_reset(self):
        loop = _rollout_loop()
        loop._counters["tools/search/call_count"] += 2
        loop._rates["tools/latency_s"][0] += 3.0
        loop._rates["tools/latency_s"][1] += 2
        loop._push_metrics({"rollout/score_s": 0.5})

        payload = loop._metric_window.snapshot()
        assert payload == {
            "rollout/score_s": (0.5, 1),
            "tools/search/call_count": 2.0,
            "tools/latency_s": (3.0, 2.0),
        }
        # Counters carry deltas: whatever was pushed must not be pushed again.
        loop._push_metrics({})
        assert loop._metric_window.snapshot() == {}

    @pytest.mark.parametrize(
        ("ends_on_eos", "clipped"),
        [
            (True, 0.0),  # ends on eos: the model stopped on its own
            (False, 1.0),  # ends mid-sentence: cut off by max_completion_length
        ],
    )
    def test_rollout_push_reports_the_completion(self, ends_on_eos, clipped):
        loop = _rollout_loop()
        completion_ids = [7, 8, loop.eos_token_ids[0] if ends_on_eos else 9]
        loop._push_rollout_metrics(turns=1, sequences=1, completion_ids=completion_ids, drifts=[], duration_s=1.5)
        payload = loop._metric_window.snapshot()

        assert payload["completions/mean_length"] == (3.0, 1.0)
        assert payload["completions/max_length"] == 3.0
        assert payload["completions/clipped_ratio"] == (clipped, 1.0)
        # Only a completion that ended on EOS counts in the terminated lengths, as in GRPO
        assert ("completions/mean_terminated_length" in payload) is ends_on_eos
        if ends_on_eos:
            assert payload["completions/mean_terminated_length"] == (3.0, 1.0)
            assert payload["completions/min_terminated_length"] == payload["completions/max_terminated_length"] == 3.0


def alternating_reward(completions, **kwargs):
    return [float(i % 2) for i in range(len(completions))]


@pytest.fixture
def fake_vllm_server():
    """A vLLM server that answers every prompt with the same two tokens, with an idle KV cache of 8000 tokens."""
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    async def completions(request):
        return web.json_response({"choices": [{"token_ids": [7, 8], "logprobs": {"token_logprobs": [-0.1, -0.1]}}]})

    async def metrics(request):
        return web.Response(
            text='vllm:cache_config_info{engine="0",kv_cache_size_tokens="8000"} 1.0\n'
            'vllm:kv_cache_usage_perc{engine="0"} 0.1\n'
            'vllm:num_requests_waiting{engine="0"} 0.0\n'
        )

    async def models(request):
        return web.json_response({"data": [{"id": "m", "max_model_len": 1000}]})

    app = web.Application()
    app.router.add_post("/v1/completions", completions)
    app.router.add_get("/metrics", metrics)
    app.router.add_get("/v1/models", models)
    return TestServer(app)


class TestTokenAllowance(TrlTestCase):
    def test_generation_stops_at_the_allowance_and_admits_whole_groups(self, fake_vllm_server):
        # Every sample has the same length, so the number of groups the allowance admits is exact
        PartialState()
        num_generations = 4
        dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": "hi"}]] * 8})
        loop = _rollout_loop(
            num_generations=num_generations,
            max_concurrent_rollouts=8,
            dataset=dataset,
            reward_funcs=[alternating_reward],
            token_allowance=mp.Value("q", 1),
        )

        def drain():
            return [loop.rollout_buffer.get(timeout=5) for _ in range(loop.rollout_buffer.qsize())]

        async def settled(worker, expected):
            deadline = time.monotonic() + 10
            while loop.rollout_buffer.qsize() < expected:
                if worker.done():
                    worker.result()  # raises the worker's error instead of timing out
                assert time.monotonic() < deadline, (
                    f"{loop.rollout_buffer.qsize()} samples queued, expected {expected}"
                )
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.3)  # nothing more is generated
            assert loop.rollout_buffer.qsize() == expected

        async def run():
            async with fake_vllm_server as server:
                loop.vllm_server_url = str(server.make_url("")).rstrip("/")
                stop_event = asyncio.Event()
                worker = asyncio.create_task(loop._run_loops(stop_event))
                # Any allowance above 0 admits the first group in full
                await settled(worker, num_generations)
                sample_tokens = len(drain()[0].input_ids)
                group_tokens = num_generations * sample_tokens
                # The allowance now has room for 1.5 more groups: the worker starts both and stops there
                loop._token_allowance.value = group_tokens + group_tokens * 3 // 2
                await settled(worker, 2 * num_generations)
                stop_event.set()
                await worker
                assert loop._metric_window.snapshot()["rollout/blocked_by_staleness_frac"][0] > 0

        try:
            loop._loop.run_until_complete(run())
        finally:
            loop._loop.close()


class TestRolloutQueueDataset(TrlTestCase):
    def test_pulls_the_oldest_policy_version_first(self):
        rollout_queue = queue.Queue()
        for model_version, group_id in [(2, 0), (0, 1), (1, 2), (0, 3)]:
            rollout_queue.put(
                RolloutSample(
                    prompt=[],
                    completion=[],
                    input_ids=np.arange(4),
                    completion_mask=np.ones(4, dtype=np.int64),
                    old_log_probs=np.zeros(4, dtype=np.float32),
                    sampling_mask=np.array([], dtype=np.int64),
                    sampling_mask_counts=np.zeros(4, dtype=np.int64),
                    sampler_ids=np.full((4, 1), -1),
                    sampler_log_probs=np.full((4, 1), -np.inf, dtype=np.float32),
                    advantage=1.0,
                    model_version=model_version,
                    group_id=group_id,
                    metrics={},
                )
            )
        rollout_queue.put(4)
        dropped_groups = set()
        dataset = RolloutQueueDataset(
            rollout_queue,
            model_version_fn=lambda: 2,
            check_health_fn=lambda stale_after_s: None,
            stale_after_s=60.0,
            metrics=defaultdict(list),
            dropped_groups=dropped_groups,
            token_allowance=mp.Value("q", 0),
        )
        samples = list(itertools.islice(dataset, 4))
        assert [sample["group_id"] for sample in samples] == [1, 3, 2, 0]
        assert dropped_groups == {4}


class TestToolExecution(TrlTestCase):
    @staticmethod
    def _call(name, **arguments):
        return {"type": "function", "function": {"name": name, "arguments": arguments}}

    def test_every_tool_shape_runs_and_calls_keep_their_order(self):
        def sync_tool(value: int) -> str:
            return f"sync:{value}"

        async def async_tool(value: int) -> str:
            await asyncio.sleep(0)
            return f"async:{value}"

        async def failing_tool(value: int) -> str:
            raise RuntimeError(f"boom:{value}")

        loop = _rollout_loop(max_concurrent_rollouts=4)
        tool_dict = {
            "sync_tool": sync_tool,
            "async_tool": async_tool,
            "failing_tool": failing_tool,
        }
        calls = [
            self._call("sync_tool", value=1),
            self._call("async_tool", value=2),
            self._call("failing_tool", value=3),
            self._call("missing_tool", value=4),
        ]
        messages, n_calls, n_failures = asyncio.run(loop._execute_tool_calls(calls, tool_dict))

        assert n_calls == 4
        assert n_failures == 2
        assert [m["name"] for m in messages] == ["sync_tool", "async_tool", "failing_tool", "missing_tool"]
        assert messages[0]["content"] == "sync:1"
        assert messages[1]["content"] == "async:2"
        assert "boom:3" in messages[2]["content"]
        assert "unknown tool" in messages[3]["content"]
        assert loop._counters["tools/failing_tool/failure_count"] == 1
        assert loop._counters["tools/unknown_name_count"] == 1
        assert loop._rates["tools/latency_s"][1] == 3

    def test_slow_sync_tool_does_not_block_the_event_loop(self):
        def slow_tool() -> str:
            time.sleep(0.5)
            return "done"

        loop = _rollout_loop(max_concurrent_rollouts=4)

        async def scenario():
            ticks = 0

            async def ticker():
                nonlocal ticks
                while True:
                    ticks += 1
                    await asyncio.sleep(0.01)

            task = asyncio.create_task(ticker())
            messages, _, _ = await loop._execute_tool_calls([self._call("slow_tool")], {"slow_tool": slow_tool})
            task.cancel()
            return messages, ticks

        messages, ticks = asyncio.run(scenario())
        assert messages[0]["content"] == "done"
        assert ticks > 2  # inline, the ticker would have advanced once at most


class TestReconciler(TrlTestCase):
    @pytest.mark.parametrize("mask", [None, [1, 0, 1], [0, 0, 0]])
    def test_completion_masks_are_generic(self, mask):
        rows = _finalize([TurnRecord([1, 2], [3, 4, 5], [-0.1, -0.2, -0.3], mask)])
        if mask == [0, 0, 0]:
            assert rows == []
        else:
            assert rows[0].completion_mask.tolist() == [0, 0] + (mask if mask is not None else [1, 1, 1])
            assert rows[0].input_ids.tolist() == [1, 2, 3, 4, 5]
            assert rows[0].old_log_probs[-3:].tolist() == pytest.approx([-0.1, -0.2, -0.3])

    def test_common_prefix_len(self):
        assert _common_prefix_len([1, 2, 3], [1, 2, 3]) == 3  # identical
        assert _common_prefix_len([1, 2], [1, 2, 3, 4]) == 2  # old is a prefix of new
        assert _common_prefix_len([], [1, 2, 3]) == 0  # empty
        # chunk=2 exercises both the whole-chunk fast path and the per-token fallback
        assert _common_prefix_len([1, 2, 3, 4, 5], [1, 2, 3, 9, 5], chunk=2) == 3
        assert _common_prefix_len([1, 2, 3, 4], [1, 2, 3, 4, 5], chunk=2) == 4

    def test_single_turn(self):
        rows = _finalize([TurnRecord([1, 2, 3], [10, 11], [-0.1, -0.2])])
        assert len(rows) == 1
        assert rows[0].input_ids.tolist() == [1, 2, 3, 10, 11]
        assert rows[0].completion_mask.tolist() == [0, 0, 0, 1, 1]
        assert rows[0].old_log_probs.tolist() == pytest.approx([0.0, 0.0, 0.0, -0.1, -0.2])
        assert rows[0].sampling_mask is None
        assert rows[0].rollout_id == "r0"

    def test_sampling_mask_follows_the_sampled_tokens(self):
        # Candidate sets ride with the sampled tokens; the prompt and the tool result are context and carry none.
        turn1 = TurnRecord([1, 2, 3], [10, 11], [-0.1, -0.2], output_sampling_mask=[[10, 12], [11]])
        turn2 = TurnRecord([1, 2, 3, 10, 11, 20], [30], [-0.3], output_sampling_mask=[[30, 31, 32]])
        rows = _finalize([turn1, turn2])
        assert len(rows) == 1
        assert rows[0].input_ids.tolist() == [1, 2, 3, 10, 11, 20, 30]
        assert rows[0].completion_mask.tolist() == [0, 0, 0, 1, 1, 0, 1]
        assert rows[0].sampling_mask == [[], [], [], [10, 12], [11], [], [30, 31, 32]]

    def test_sampler_logprobs_follow_the_sampled_tokens(self):
        turn1 = TurnRecord(
            [1, 2, 3],
            [10, 11],
            [-0.1, -0.2],
            output_sampler_ids=np.array([[10, 12], [11, -1]]),
            output_sampler_logprobs=np.array([[-0.125, -2.5], [-0.25, -np.inf]], dtype=np.float32),
        )
        turn2 = TurnRecord(
            [1, 2, 3, 10, 11, 20],
            [30],
            [-0.5],
            output_sampler_ids=np.array([[31, 30, 32]]),
            output_sampler_logprobs=np.array([[-0.25, -0.5, -4.0]], dtype=np.float32),
        )
        rows = _finalize([turn1, turn2])
        assert len(rows) == 1
        assert rows[0].sampler_ids.tolist() == [
            [-1, -1, -1],
            [-1, -1, -1],
            [-1, -1, -1],
            [10, 12, -1],
            [11, -1, -1],
            [-1, -1, -1],
            [31, 30, 32],
        ]
        inf = math.inf
        assert rows[0].sampler_logprobs.tolist() == [
            [-inf, -inf, -inf],
            [-inf, -inf, -inf],
            [-inf, -inf, -inf],
            [-0.125, -2.5, -inf],
            [-0.25, -inf, -inf],
            [-inf, -inf, -inf],
            [-0.25, -0.5, -4.0],
        ]

    def test_clean_chain_stays_one_row(self):
        # Turn 2's re-tokenized prompt starts with the held tokens (gen [10,11] + tool [20,21]), so it extends the row.
        turn1 = TurnRecord([1, 2, 3], [10, 11], [-0.1, -0.2])
        turn2 = TurnRecord([1, 2, 3, 10, 11, 20, 21], [30, 31], [-0.3, -0.4])
        rows = _finalize([turn1, turn2])
        assert len(rows) == 1
        assert rows[0].input_ids.tolist() == [1, 2, 3, 10, 11, 20, 21, 30, 31]
        assert rows[0].completion_mask.tolist() == [0, 0, 0, 1, 1, 0, 0, 1, 1]  # prompt=0 gen=1 tool=0 gen=1
        assert rows[0].old_log_probs.tolist() == pytest.approx([0.0, 0.0, 0.0, -0.1, -0.2, 0.0, 0.0, -0.3, -0.4])

    def test_rewrite_forks_into_two_rows(self):
        # Turn 2's prompt rewrites turn 1's answer, so turn 2 starts a new row. Every generated token is trained in
        # exactly one row (turn 1's tokens are context in row 2).
        turn1 = TurnRecord([1, 2, 3], [10, 11, 12, 13], [-0.2] * 4)
        turn2 = TurnRecord([1, 2, 3, 10, 99, 88, 77], [30, 31, 32], [-0.2] * 3)
        rows = _finalize([turn1, turn2])
        assert len(rows) == 2
        assert rows[0].input_ids.tolist() == [1, 2, 3, 10, 11, 12, 13]
        assert rows[0].completion_mask.tolist() == [0, 0, 0, 1, 1, 1, 1]
        assert rows[1].input_ids.tolist() == [1, 2, 3, 10, 99, 88, 77, 30, 31, 32]
        assert rows[1].completion_mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1, 1]

    def test_reports_the_drift_of_each_fork(self):
        turn1 = TurnRecord([1, 2, 3], [10, 11, 12, 13], [-0.2] * 4)
        clean = TurnRecord([1, 2, 3, 10, 11, 12, 13], [20], [-0.2] * 1)
        forked = TurnRecord([1, 2, 3, 10, 99, 88, 77, 20], [30], [-0.2] * 1)
        assert _chain_to_sequences(Rollout([], [], [turn1]))[1] == []
        # The fork diverges at the 5th held token (11 -> 99), so 4 of the 8 held tokens re-rendered.
        assert _chain_to_sequences(Rollout([], [], [turn1, clean, forked]))[1] == [4]

    def test_tail_wobble_forks(self):
        # Last generated token re-renders (11 -> 12). Turn 1 keeps its row and both its trained tokens; turn 2 starts
        # a new row where the re-rendered answer is context.
        turn1 = TurnRecord([1, 2, 3], [10, 11], [-0.1, -0.2])
        turn2 = TurnRecord([1, 2, 3, 10, 12], [30, 31], [-0.3, -0.4])
        rows = _finalize([turn1, turn2])
        assert len(rows) == 2
        assert rows[0].completion_mask.tolist() == [0, 0, 0, 1, 1]
        assert rows[1].input_ids.tolist() == [1, 2, 3, 10, 12, 30, 31]
        assert rows[1].completion_mask.tolist() == [0, 0, 0, 0, 0, 1, 1]
        assert rows[1].old_log_probs.tolist() == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.0, -0.3, -0.4])


# The vLLM server's turns, opened by Qwen3's empty thinking block: a tool call continues the loop, an answer ends it
_TOOL_CALL = '<think>\n\n</think>\n\n<tool_call>\n{"name": "t", "arguments": {}}\n</tool_call><|im_end|>'
_FINAL = "<think>\n\n</think>\n\ndone<|im_end|>"


def t() -> str:
    """
    Return ok.
    """
    return "ok"


def _run(*, turns, max_iters=None):
    """
    Drive `AsyncRolloutLoop.generate_one` with the real tokenizer, chat template and response parser, scripting only
    the vLLM server, which generates the text of `turns` one turn after the other. Returns the rollout and the training
    rows the loop builds from it.
    """
    loop = _rollout_loop(tools=[t], max_tool_calling_iterations=max_iters)
    outputs = [loop.tokenizer.encode(text, add_special_tokens=False) for text in turns]

    async def generate_one_turn(prompt_ids):
        ids = outputs.pop(0)
        return TurnRecord(prompt_ids, ids, [-0.1] * len(ids))

    loop.generate_one_turn = generate_one_turn
    rollout = asyncio.run(loop.generate_one([{"role": "user", "content": "hi"}], [t]))
    rows, _drifts = _chain_to_sequences(rollout)
    return rollout, rows


class TestGenerateOneTurn(TrlTestCase):
    def _generate(self, loop, response):
        requests = []

        async def fake_post(path, payload, timeout):
            requests.append((path, payload))
            return response

        loop._post = fake_post
        return requests, asyncio.run(loop.generate_one_turn([1, 2, 3]))

    def test_full_vocabulary_sampling_uses_the_completions_endpoint(self):
        loop = _rollout_loop()
        response = {"choices": [{"token_ids": [4, 5], "logprobs": {"token_logprobs": [-0.1, -0.2]}}]}
        requests, turn = self._generate(loop, response)
        assert requests[0][0] == "/v1/completions"
        assert requests[0][1]["prompt"] == [1, 2, 3]
        assert turn == TurnRecord([1, 2, 3], [4, 5], [-0.1, -0.2])

    @pytest.mark.parametrize("top_k", [0, 4])
    def test_prefix_cache_is_salted_by_model_version(self, top_k):
        loop = _rollout_loop(top_k=top_k)
        if top_k:
            logprobs = {
                "content": [{"token": "token_id:4", "logprob": -0.1}, {"token": "token_id:5", "logprob": -0.2}]
            }
            response = {"choices": [{"token_ids": [4, 5], "logprobs": logprobs, "sampling_mask": [[4], [5]]}]}
        else:
            response = {"choices": [{"token_ids": [4, 5], "logprobs": {"token_logprobs": [-0.1, -0.2]}}]}
        requests, _ = self._generate(loop, response)
        loop._model_version_value.value = 3
        requests += self._generate(loop, response)[0]
        assert [payload["cache_salt"] for _, payload in requests] == ["v0", "v3"]

    def test_truncated_sampling_returns_the_candidate_sets(self):
        loop = _rollout_loop(top_p=0.9, top_k=4)
        response = {
            "choices": [
                {
                    "token_ids": [4, 5],
                    "logprobs": {
                        "content": [{"token": "token_id:4", "logprob": -0.1}, {"token": "token_id:5", "logprob": -0.2}]
                    },
                    "sampling_mask": [[4, 7], [5]],
                }
            ]
        }
        requests, turn = self._generate(loop, response)
        assert requests[0][0] == "/inference/v1/generate"
        assert requests[0][1]["token_ids"] == [1, 2, 3]
        assert requests[0][1]["sampling_params"]["top_p"] == 0.9
        assert requests[0][1]["sampling_params"]["top_k"] == 4
        assert requests[0][1]["sampling_params"]["logprobs"] == 0
        assert turn == TurnRecord([1, 2, 3], [4, 5], [-0.1, -0.2], output_sampling_mask=[[4, 7], [5]])

    def test_sampler_logprobs_from_the_completions_endpoint(self):
        # Each token's top log-probs come back keyed `token_id:<id>`, the sampled token among them
        loop = _rollout_loop(num_sampler_logprobs=2)
        response = {
            "choices": [
                {
                    "token_ids": [4, 5],
                    "logprobs": {
                        "token_logprobs": [-0.1, -0.2],
                        "top_logprobs": [{"token_id:7": -0.05, "token_id:4": -0.1}, {"token_id:5": -0.2}],
                    },
                }
            ]
        }
        requests, turn = self._generate(loop, response)
        assert requests[0][1]["logprobs"] == 2
        assert requests[0][1]["return_tokens_as_token_ids"] is True
        assert (turn.output_ids, turn.output_log_probs, turn.output_sampling_mask) == ([4, 5], [-0.1, -0.2], None)
        assert turn.output_sampler_ids.tolist() == [[7, 4], [5, -1]]
        np.testing.assert_array_equal(
            turn.output_sampler_logprobs, np.array([[-0.05, -0.1], [-0.2, -np.inf]], dtype=np.float32)
        )

    # vLLM 0.32.0 (vllm-project/vllm#58181) changed the entries from `token: "token_id:<id>"` to `token_id: <id>`
    @pytest.mark.parametrize(
        "entry",
        [
            pytest.param(lambda i, logprob: {"token": f"token_id:{i}", "logprob": logprob}, id="vllm<0.32"),
            pytest.param(lambda i, logprob: {"token_id": i, "logprob": logprob, "rank": 1}, id="vllm>=0.32"),
        ],
    )
    def test_sampler_logprobs_from_the_candidate_set_endpoint(self, entry):
        loop = _rollout_loop(top_p=0.9, top_k=4, num_sampler_logprobs=2)
        top_4 = [entry(7, -0.5), entry(4, -1.0)]
        top_5 = [entry(5, 0.0), entry(8, -9999.0)]
        response = {
            "choices": [
                {
                    "token_ids": [4, 5],
                    "logprobs": {
                        "content": [
                            {**entry(4, -1.0), "top_logprobs": top_4},
                            {**entry(5, 0.0), "top_logprobs": top_5},
                        ]
                    },
                    "sampling_mask": [[4, 7, 6], [5]],
                }
            ]
        }
        requests, turn = self._generate(loop, response)
        assert requests[0][1]["sampling_params"]["logprobs"] == 2
        assert (turn.output_ids, turn.output_log_probs, turn.output_sampling_mask) == (
            [4, 5],
            [-1.0, 0.0],
            [[4, 7, 6], [5]],
        )
        assert turn.output_sampler_ids.tolist() == [[7, 4], [5, 8]]
        assert turn.output_sampler_logprobs.tolist() == [[-0.5, -1.0], [0.0, -9999.0]]

    def _check(self, loop, model_config, generate_status, version="0.31.0"):
        class FakeSession:
            def get(self, url, **kwargs):
                status = 200
                if url.endswith("/version"):
                    body = {"version": version}
                elif url.endswith("/server_info"):
                    body = {"vllm_config": {"model_config": {"logprobs_mode": "processed_logprobs", **model_config}}}
                elif url.endswith("/inference/v1/generate"):
                    # 405 for a registered POST route, 404 when it is missing, 401 behind an API key
                    status = generate_status
                    body = None

                class Response:
                    async def __aenter__(self):
                        return self

                    async def __aexit__(self, *exc):
                        pass

                    def raise_for_status(self):
                        pass

                    async def json(self):
                        return body

                response = Response()
                response.status = status
                return response

        loop.session = FakeSession()
        asyncio.run(loop._check_sampling_replay())

    def test_truncated_sampling_checks_the_server_up_front(self):
        loop = _rollout_loop(top_p=0.9, top_k=4)
        self._check(loop, {"return_sampling_mask": True}, 405)
        with pytest.raises(RuntimeError, match="--return-sampling-mask"):
            self._check(loop, {"return_sampling_mask": False}, 405)
        with pytest.raises(RuntimeError, match="--enable-scale-out"):
            self._check(loop, {"return_sampling_mask": True}, 404)
        # An API-key server rejects the whole /inference prefix before routing, so 401 says nothing about the route
        with pytest.raises(RuntimeError, match="--enable-scale-out"):
            self._check(loop, {"return_sampling_mask": True}, 401)
        with pytest.raises(RuntimeError, match="vLLM server \\(>= 0.28\\)"):
            self._check(loop, {}, 405)
        loop = _rollout_loop()
        loop.session = None
        asyncio.run(loop._check_sampling_replay())

    def test_older_vllm_keeps_the_full_vocabulary(self, caplog):
        # A vLLM too old to record the set keeps the completions path, with a warning about the biased ratio
        PartialState()  # accelerate's logger reads it
        loop = _rollout_loop(top_p=0.9, top_k=4)
        with caplog.at_level("WARNING"):
            self._check(loop, {}, 404, version="0.27.1")
        assert "vLLM 0.27.1" in caplog.text
        response = {"choices": [{"token_ids": [4], "logprobs": {"token_logprobs": [-0.1]}}]}
        requests, turn = self._generate(loop, response)
        assert requests[0][0] == "/v1/completions"
        assert requests[0][1]["top_p"] == 0.9
        assert turn.output_sampling_mask is None


@require_response_parsing
class TestRolloutLoop(TrlTestCase):
    def test_single_turn_no_tool_call(self):
        rollout, rows = _run(turns=[_FINAL])
        assert len(rows) == 1
        n = len(rollout.completion_ids)
        assert rows[0].input_ids[-n:].tolist() == rollout.completion_ids
        assert rows[0].completion_mask.tolist() == [0] * (len(rows[0].input_ids) - n) + [1] * n
        assert rows[0].old_log_probs[-n:].tolist() == pytest.approx([-0.1] * n)
        assert [m["role"] for m in rollout.completion] == ["assistant"]
        assert rollout.tool_call_count == 0 and rollout.tool_failure_count == 0

    def test_clean_two_turns_stay_one_row(self):
        # The training chat template is prefix-preserving, so turn 2's re-tokenized prompt extends turn 1 -> one row
        rollout, rows = _run(turns=[_TOOL_CALL, _FINAL])
        assert len(rows) == 1
        assert sum(rows[0].completion_mask) == len(rollout.completion_ids)  # every generated token is trained once
        assert [m["role"] for m in rollout.completion] == ["assistant", "tool", "assistant"]
        assert rollout.completion[1]["content"] == "ok"
        assert rollout.tool_call_count == 1 and rollout.tool_failure_count == 0

    def test_chat_template_without_response_parser(self):
        # TRL has no response parser for this chat template. Only tool calls need one, so without tools the turn is
        # decoded as plain text, as in GRPO
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
        loop = _rollout_loop(processing_class=tokenizer, eos_token_ids=[tokenizer.eos_token_id])
        output_ids = tokenizer.encode("Hello!", add_special_tokens=False) + [tokenizer.eos_token_id]

        async def generate_one_turn(prompt_ids):
            return TurnRecord(prompt_ids, output_ids, [-0.1] * len(output_ids))

        loop.generate_one_turn = generate_one_turn
        rollout = asyncio.run(loop.generate_one([{"role": "user", "content": "hi"}], []))
        assert rollout.completion == [{"role": "assistant", "content": "Hello!"}]

    def test_known_chat_template_is_parsed_without_tools(self):
        # TRL has a response parser for this chat template, so the turn is parsed even without tools: the thinking goes
        # to `reasoning_content`, and `content` holds the answer
        loop = _rollout_loop()
        output_ids = loop.tokenizer.encode("<think>\nLet me add.\n</think>\n\n4<|im_end|>", add_special_tokens=False)

        async def generate_one_turn(prompt_ids):
            return TurnRecord(prompt_ids, output_ids, [-0.1] * len(output_ids))

        loop.generate_one_turn = generate_one_turn
        rollout = asyncio.run(loop.generate_one([{"role": "user", "content": "2+2?"}], []))
        assert rollout.completion == [{"role": "assistant", "reasoning_content": "Let me add.", "content": "4"}]

    def test_custom_generate_one_turn_with_sampler_logprobs_as_dicts(self):
        # TRL v1.20 took `output_sampler_logprobs` as one dict per token, keyed by token id
        loop = _rollout_loop(num_sampler_logprobs=2)
        output_ids = loop.tokenizer.encode("4<|im_end|>", add_special_tokens=False)

        async def generate_one_turn(prompt_ids):
            sampler_logprobs = [{token: -0.25, token + 1: -2.5} for token in output_ids]
            return TurnRecord(
                prompt_ids, output_ids, [-0.1] * len(output_ids), output_sampler_logprobs=sampler_logprobs
            )

        loop.generate_one_turn = generate_one_turn
        rollout = asyncio.run(loop.generate_one([{"role": "user", "content": "2+2?"}], []))
        with pytest.warns(FutureWarning, match="output_sampler_ids"):
            rows, _drifts = _chain_to_sequences(rollout)
        num_prompt = len(rollout.turns[0].prompt_ids)
        assert rows[0].sampler_ids.tolist() == [[-1, -1]] * num_prompt + [[t, t + 1] for t in output_ids]
        assert rows[0].sampler_logprobs.tolist() == [[-math.inf, -math.inf]] * num_prompt + [[-0.25, -2.5]] * len(
            output_ids
        )

    def test_max_tool_calling_iterations_caps_turns(self):
        # max_iters=0: even though turn 1 is a tool call, the loop breaks before executing it.
        rollout, rows = _run(turns=[_TOOL_CALL], max_iters=0)
        assert len(rows) == 1
        assert [m["role"] for m in rollout.completion] == ["assistant"]  # no tool message appended
        assert rollout.tool_call_count == 0


class _FixedRolloutLoop(AsyncRolloutLoop):
    """Answers every prompt with the same tokens, without a vLLM server."""

    async def generate_one(self, prompt, tools, group_id=0):
        return Rollout([{"role": "assistant", "content": "x"}], [2, 3], [TurnRecord([1], [2, 3], [-0.1, -0.1])])


class _SamplerIdsOnlyLoop(AsyncRolloutLoop):
    async def generate_one(self, prompt, tools, group_id=0):
        turn = TurnRecord([1], [2, 3], [-0.1, -0.1], output_sampler_ids=np.array([[2], [3]]))
        return Rollout([{"role": "assistant", "content": "x"}], [2, 3], [turn])


class _EvenRowsLoop(_FixedRolloutLoop):
    def filter_prompt(self, row_index, row, epoch):
        self.prompt_calls.append((row_index, epoch))
        return row_index % 2 == 0

    async def generate_one(self, prompt, tools, group_id=0):
        self.generated_rows.append(prompt[-1]["content"])
        return await super().generate_one(prompt, tools, group_id)


class _RejectAllLoop(_FixedRolloutLoop):
    def filter_prompt(self, row_index, row, epoch):
        return False


class _FirstRowOnlyLoop(AsyncRolloutLoop):
    def filter_prompt(self, row_index, row, epoch):
        return row_index == 0


class _FirstRowOnlyTrainer(AsyncGRPOTrainer):
    loop_cls = _FirstRowOnlyLoop


class _SelfScoredLoop(_FixedRolloutLoop):
    async def generate_one(self, prompt, tools, group_id=0):
        rollout = await super().generate_one(prompt, tools, group_id)
        self.calls += 1
        return dataclasses.replace(rollout, reward=float(self.calls % 2))


class _LifecycleLoop(_FixedRolloutLoop):
    async def setup(self):
        self.events.append("setup")

    async def generate_one(self, prompt, tools, group_id=0):
        self.events.append("generate")
        return await super().generate_one(prompt, tools, group_id)

    async def close(self):
        self.events.append("close")


class TestCustomRolloutLoop(TrlTestCase):
    @pytest.fixture(autouse=True)
    def _init_accelerate_state(self):
        PartialState()

    def _run(self, loop, num_samples):
        """Run the loop as the rollout process does until `num_samples` samples reach the rollout buffer; return
        everything the buffer received."""
        thread = threading.Thread(target=loop._run)
        thread.start()
        items = []
        while sum(isinstance(item, RolloutSample) for item in items) < num_samples:
            items.append(loop.rollout_buffer.get(timeout=60))
        loop._loop.call_soon_threadsafe(loop._stop_event.set)
        thread.join(timeout=60)
        assert not thread.is_alive()
        return items

    def test_filter_prompt_skips_rows_and_reports_them_consumed(self):
        dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": f"row_{i}"}] for i in range(4)]})
        loop = _rollout_loop(
            _EvenRowsLoop,
            dataset=dataset,
            dataset_start_index=5,  # row 1 of the second epoch
            num_generations=2,
            reward_funcs=[two_reward],
            vllm_server_base_url="http://127.0.0.1:9",
        )
        loop.prompt_calls, loop.generated_rows = [], []
        items = self._run(loop, 4)
        assert loop.prompt_calls[:4] == [(1, 1), (2, 1), (3, 1), (0, 2)]
        assert set(loop.generated_rows) <= {"row_0", "row_2"}
        skipped = [item for item in items if isinstance(item, int)]
        trained = [item for item in items if isinstance(item, RolloutSample)]
        assert skipped and all(group_id % 2 == 0 for group_id in skipped)
        assert trained and all(sample.group_id % 2 == 1 for sample in trained)

    def test_filter_prompt_rejecting_a_whole_epoch_raises(self):
        loop = _rollout_loop(_RejectAllLoop, reward_funcs=[two_reward], vllm_server_base_url="http://127.0.0.1:9")
        with pytest.raises(RuntimeError, match="rejected every prompt of epoch 0"):
            loop._run()

    def test_the_built_in_generate_one_needs_a_reward_source(self):
        with pytest.raises(ValueError, match="No reward source provided"):
            _rollout_loop(reward_funcs=[], vllm_server_base_url="http://127.0.0.1:9")

    def test_generate_one_can_score_its_own_rollouts(self):
        loop = _rollout_loop(
            _SelfScoredLoop, num_generations=2, reward_funcs=[], vllm_server_base_url="http://127.0.0.1:9"
        )
        loop.calls = 0
        samples = [item for item in self._run(loop, 4) if isinstance(item, RolloutSample)]
        assert {round(sample.advantage, 4) for sample in samples} == {-1.0, 1.0}

    def test_setup_runs_before_generation_and_close_after(self):
        loop = _rollout_loop(
            _LifecycleLoop, num_generations=2, reward_funcs=[two_reward], vllm_server_base_url="http://127.0.0.1:9"
        )
        loop.events = []
        self._run(loop, 2)
        assert loop.events[0] == "setup"
        assert loop.events[-1] == "close"
        assert "generate" in loop.events[1:-1]

    def test_each_rollout_gets_the_tools_of_its_environment(self, monkeypatch):
        monkeypatch.setenv("TRL_TEST_RECORD", os.path.join(self.tmp_dir, "record.jsonl"))

        class ToolsLoop(_FixedRolloutLoop):
            async def generate_one(self, prompt, tools, group_id=0):
                self.seen_tools.append(tuple(tool.__name__ for tool in tools))
                return await super().generate_one(prompt, tools, group_id)

        prompt = [{"role": "user", "content": "hi"}]
        dataset = Dataset.from_dict({"prompt": [prompt, prompt], "environment": ["counter", "echo"]})
        loop = _rollout_loop(
            ToolsLoop,
            dataset=dataset,
            environment_factory={"counter": CounterEnvironment, "echo": EchoEnvironment},
            num_generations=2,
            reward_funcs=[two_reward],
            vllm_server_base_url="http://127.0.0.1:9",
        )
        loop.seen_tools = []
        self._run(loop, 4)
        assert set(loop.seen_tools) == {("increment",), ("shout",)}

    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    @pytest.mark.usefixtures("stub_weight_transfer")
    def test_trainer_loop_cls_runs_in_the_rollout_process(self):
        class FixedTrainer(AsyncGRPOTrainer):
            loop_cls = _FixedRolloutLoop

        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = FixedTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=two_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                num_generations=2,
                max_steps=1,
                score_centering=False,
                vllm_server_base_url="http://127.0.0.1:9",
                report_to="none",
            ),
            train_dataset=dataset,
        )
        trainer.rollout_worker.token_allowance.value = 1
        trainer.rollout_worker.start()
        try:
            sample = trainer.rollout_queue.get(timeout=120)
            trainer.model.train()
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                trainer.log({})
                if "reward" in trainer.state.log_history[-1]:
                    break
            assert trainer.state.log_history[-1]["reward"] == 2.0
            trainer.log({})
            assert "reward" not in trainer.state.log_history[-1]
        finally:
            trainer.rollout_worker.stop()
        assert sample.completion == [{"role": "assistant", "content": "x"}]

    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="Flash Attention requires Ampere or newer GPU, XPU, or ROCm",
    )
    @pytest.mark.parametrize(
        "rollout_loop, message",
        [(_FixedRolloutLoop, "output_sampler_logprobs"), (_SamplerIdsOnlyLoop, "same shape")],
    )
    def test_score_centering_without_sampler_logprobs_raises(self, make_vllm_server, rollout_loop, message):
        class FixedTrainer(AsyncGRPOTrainer):
            loop_cls = rollout_loop

        server = make_vllm_server("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = FixedTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=two_reward,
            args=AsyncGRPOConfig(
                output_dir=self.tmp_dir,
                num_generations=2,
                max_steps=1,
                vllm_server_base_url=server.url,
                report_to="none",
            ),
            train_dataset=dataset,
        )
        with pytest.raises(RuntimeError, match="Rollout worker child") as excinfo:
            trainer.train()
        assert message in str(excinfo.value.__cause__)


def two_reward(completions, **kwargs):
    # Deterministic per-conversation reward: two conversations get rewards 1.0 and 3.0.
    return [1.0, 3.0]


class AsyncTwoReward:
    # Same reward as `two_reward`, as an async callable class: the picklable form the docs recommend, and the one
    # `inspect.iscoroutinefunction` does not see as asynchronous on its own.
    async def __call__(self, completions, **kwargs):
        return [1.0, 3.0]


def _group(completions_sequences, completions_ids):
    n = len(completions_sequences)
    return RolloutGroup(
        prompts=[[{"role": "user", "content": "hi"}] for _ in range(n)],
        reward_kwargs={},
        completions=[[{"role": "assistant", "content": f"c{i}"}] for i in range(n)],
        completions_ids=completions_ids,
        completions_sequences=completions_sequences,
        tool_call_counts=[0] * n,
        tool_failure_counts=[0] * n,
        model_version=7,
        group_id=0,
        row_index=0,
        env_rewards=[None] * n,
        rollout_rewards=[None] * n,
    )


class TestScoreGroupOptionThree(TrlTestCase):
    @pytest.fixture(autouse=True)
    def _init_accelerate_state(self):
        # _score_group logs via accelerate's logger, which requires PartialState() to be initialized
        # (the real worker does this in _child_main before running the loop).
        PartialState()

    def test_one_advantage_per_conversation_stamped_on_every_row(self):
        # conv 0: one row; conv 1: two rows (a fork).
        seq_a = TrainingSequence(
            [1, 2, 3, 10, 11],
            [0, 0, 0, 1, 1],
            [0, 0, 0, -0.1, -0.2],
            [[]] * 5,
            np.zeros((5, 0)),
            np.zeros((5, 0)),
            "c0",
        )
        seq_b1 = TrainingSequence(
            [1, 2, 3, 20, 21],
            [0, 0, 0, 1, 1],
            [0, 0, 0, -0.3, -0.4],
            [[]] * 5,
            np.zeros((5, 0)),
            np.zeros((5, 0)),
            "c1",
        )
        seq_b2 = TrainingSequence(
            [1, 2, 3, 20, 99, 30],
            [0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, -0.5],
            [[]] * 6,
            np.zeros((6, 0)),
            np.zeros((6, 0)),
            "c1",
        )
        group = _group([[seq_a], [seq_b1, seq_b2]], completions_ids=[[10, 11], [20, 21, 30]])

        samples = asyncio.run(_rollout_loop(reward_funcs=[two_reward])._score_group(group))

        # 1 row for conv 0 + 2 rows for conv 1 = 3 samples.
        assert len(samples) == 3

        # rewards [1, 3] -> mean 2, std 1 -> advantages [-1, +1].
        assert samples[0].advantage == pytest.approx(-1.0)
        assert samples[1].advantage == pytest.approx(1.0)
        assert samples[2].advantage == pytest.approx(1.0)
        # The fork's two rows carry the identical (conversation-level) advantage — no split.
        assert samples[1].advantage == samples[2].advantage

        # Each sample maps 1:1 onto its source TrainingSequence.
        assert (
            samples[0].input_ids.tolist() == seq_a.input_ids
            and samples[0].completion_mask.tolist() == seq_a.completion_mask
        )
        assert samples[0].old_log_probs.tolist() == pytest.approx(seq_a.old_log_probs)
        assert samples[1].input_ids.tolist() == seq_b1.input_ids
        assert samples[2].input_ids.tolist() == seq_b2.input_ids

        assert all(s.model_version == 7 for s in samples)

    def test_candidate_sets_are_laid_end_to_end(self):
        seq_a = TrainingSequence(
            [1, 2, 10, 11],
            [0, 0, 1, 1],
            [0, 0, -0.1, -0.2],
            [[], [], [10, 12], [11]],
            np.zeros((4, 0)),
            np.zeros((4, 0)),
            "c0",
        )
        seq_b = TrainingSequence(
            [1, 2, 20], [0, 0, 1], [0, 0, -0.3], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c1"
        )
        group = _group([[seq_a], [seq_b]], completions_ids=[[10, 11], [20]])

        samples = asyncio.run(_rollout_loop(reward_funcs=[two_reward])._score_group(group))

        assert samples[0].sampling_mask.dtype == samples[0].sampling_mask_counts.dtype == np.int64
        assert samples[0].sampling_mask.tolist() == [10, 12, 11]
        assert samples[0].sampling_mask_counts.tolist() == [0, 0, 2, 1]
        assert samples[1].sampling_mask.tolist() == [] and samples[1].sampling_mask_counts.tolist() == [0, 0, 0]

    def test_async_callable_class_reward_func_is_awaited(self):
        seq_a = TrainingSequence(
            [1, 2, 10], [0, 0, 1], [0, 0, -0.1], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c0"
        )
        seq_b = TrainingSequence(
            [1, 2, 20], [0, 0, 1], [0, 0, -0.2], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c1"
        )
        group = _group([[seq_a], [seq_b]], completions_ids=[[10], [20]])

        loop = _rollout_loop(reward_funcs=[AsyncTwoReward()])
        samples = asyncio.run(loop._score_group(group))

        # Run as a synchronous function, the reward is an un-awaited coroutine and never a number.
        assert loop._rates["rewards/AsyncTwoReward/mean"] == [4.0, 2]  # rewards 1.0 and 3.0
        assert samples[0].advantage == pytest.approx(-1.0)
        assert samples[1].advantage == pytest.approx(1.0)

    def test_metrics_are_per_conversation_and_independent(self):
        seq_a = TrainingSequence(
            [1, 2, 10], [0, 0, 1], [0, 0, -0.1], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c0"
        )
        seq_b1 = TrainingSequence(
            [1, 2, 20], [0, 0, 1], [0, 0, -0.2], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c1"
        )
        seq_b2 = TrainingSequence(
            [1, 2, 20, 30], [0, 0, 0, 1], [0, 0, 0, -0.3], [[]] * 4, np.zeros((4, 0)), np.zeros((4, 0)), "c1"
        )
        group = _group([[seq_a], [seq_b1, seq_b2]], completions_ids=[[10], [20, 30]])

        loop = _rollout_loop(reward_funcs=[two_reward])
        samples = asyncio.run(loop._score_group(group))

        assert samples[0].metrics["reward_trained"] == 1.0
        assert samples[1].metrics["reward_trained"] == 3.0 and samples[2].metrics["reward_trained"] == 3.0
        assert samples[0].metrics["reward_group_std"] == pytest.approx(1.0)
        # Each reward function's mean counts the forked conversation once, as GRPO counts a completion once
        assert loop._rates["rewards/two_reward/mean"] == [4.0, 2]  # rewards 1.0 and 3.0
        assert samples[1].metrics["rewards/two_reward/group_std"] == pytest.approx(1.0)
        # The fork's two rows must not share a metrics dict (the score loop mutates it per sample).
        assert samples[1].metrics is not samples[2].metrics

    def test_all_none_reward_conversation_is_unscorable(self):
        # A conversation for which every reward func returns None gets advantage 0 and NaN reward.
        def maybe_none(completions, **kwargs):
            return [None, 2.0, 4.0]

        seq_a = TrainingSequence(
            [1, 2, 10], [0, 0, 1], [0, 0, -0.1], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c0"
        )
        seq_b = TrainingSequence(
            [1, 2, 20], [0, 0, 1], [0, 0, -0.2], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c1"
        )
        seq_c = TrainingSequence(
            [1, 2, 30], [0, 0, 1], [0, 0, -0.3], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c2"
        )
        group = _group([[seq_a], [seq_b], [seq_c]], completions_ids=[[10], [20], [30]])

        samples = asyncio.run(_rollout_loop(reward_funcs=[maybe_none])._score_group(group))

        assert len(samples) == 3
        assert samples[0].advantage == 0.0  # unscorable -> advantage 0
        assert math.isnan(samples[0].metrics["reward_trained"])
        assert samples[1].advantage < 0 < samples[2].advantage  # advantage over the scorable rows only
        assert samples[1].metrics["reward_trained"] == 2.0


def constant_reward(completions, **kwargs):
    return [1.0] * len(completions)


def all_none_reward(completions, **kwargs):
    return [None] * len(completions)


def one_scored_reward(completions, **kwargs):
    return [None, 1.0]


class TestDropZeroAdvantageGroups(TrlTestCase):
    @pytest.fixture(autouse=True)
    def _init_accelerate_state(self):
        PartialState()

    def _score(self, loop, reward_funcs):
        items, metrics = [], defaultdict(list)
        for group_id, reward_func in enumerate(reward_funcs):
            seq_a = TrainingSequence(
                [1, 2, 10], [0, 0, 1], [0, 0, -0.1], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c0"
            )
            seq_b = TrainingSequence(
                [1, 2, 20], [0, 0, 1], [0, 0, -0.2], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), "c1"
            )
            group = _group([[seq_a], [seq_b]], completions_ids=[[10], [20]])
            group.group_id = group_id
            group.queued_at = time.monotonic()
            # Every tool call of the dropped group fails: it must still count in the tool metrics.
            group.tool_call_counts = [2, 2] if group_id == 0 else [1, 0]
            group.tool_failure_counts = [2, 2] if group_id == 0 else [0, 0]
            loop.reward_funcs = [reward_func]
            loop._groups_to_score.put_nowait(group)
            loop._groups_to_score.put_nowait(None)
            loop._loop.run_until_complete(loop._score_loop(asyncio.Event()))
            for key, value in loop._metric_window.snapshot().items():
                metrics[key].append(value)
        with contextlib.suppress(queue.Empty):
            while True:
                items.append(loop.rollout_buffer.get(timeout=1))
        return items, metrics

    @pytest.mark.parametrize(
        "reward_func, reward",
        [(constant_reward, (2.0, 2)), (all_none_reward, (0.0, 0)), (one_scored_reward, (1.0, 1))],
    )
    def test_dropped_group_reaches_the_buffer_as_its_group_id(self, reward_func, reward):
        items, metrics = self._score(_rollout_loop(), [reward_func, two_reward])
        assert items[0] == 0
        assert [s.group_id for s in items[1:]] == [1, 1]
        assert metrics["frac_zero_std_groups"] == [(1.0, 1), (0.0, 1)]
        assert metrics["reward"] == [reward, (4.0, 2)]  # the dropped group still counts in the policy's reward
        # So does each reward function's mean, except for a group the function didn't score
        assert metrics["rewards/str_length_reward/mean"] == ([reward, (4.0, 2)] if reward[1] else [(4.0, 2)])
        assert metrics["tools/call_frequency"] == [(4, 2), (1, 2)]
        assert metrics["tools/failure_frequency"] == [(4, 4), (0, 1)]

    def test_reward_zero_std_groups_and_duplicate_frac(self):
        # The first token of each completion is its reward, and 0 means the reward func cannot score it.
        def first_token_reward(completion_ids, **kwargs):
            return [float(ids[0]) if ids[0] else None for ids in completion_ids]

        loop = _rollout_loop(reward_funcs=[first_token_reward])
        seqs = [
            [
                TrainingSequence(
                    [1, 2, 10], [0, 0, 1], [0, 0, -0.1], [[]] * 3, np.zeros((3, 0)), np.zeros((3, 0)), f"c{i}"
                )
            ]
            for i in range(2)
        ]
        asyncio.run(loop._score_group(_group(seqs, completions_ids=[[1, 10], [2, 10]])))  # kept
        asyncio.run(loop._score_group(_group(seqs, completions_ids=[[3, 10], [3, 10]])))  # dropped, duplicated
        asyncio.run(loop._score_group(_group(seqs, completions_ids=[[0, 10], [4, 10]])))  # dropped, one scored
        asyncio.run(loop._score_group(_group(seqs, completions_ids=[[0, 10], [0, 20]])))  # dropped, unscorable

        assert loop._rates["frac_zero_std_groups"] == [3, 4]
        # Only the dropped groups with a scored completion contribute the reward they are stuck at.
        assert loop._rates["reward_zero_std_groups"] == [3.0 + 4.0, 2]
        # One of the eight completions repeats an earlier one of its group.
        assert loop._rates["completions/duplicate_frac"] == [1, 8]


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
@pytest.mark.usefixtures("stub_weight_transfer")
class TestEpochStop(TrlTestCase):
    """`num_train_epochs` stops after N full passes over the PROMPTS, counted as distinct group_ids.

    The point of the fix is that this is fork-independent: a conversation that message-mode forks into several training
    rows still counts as one prompt-group, so the number of epochs does not depend on the fork rate (only the number of
    optimizer steps does). Driven end-to-end through the real trainer (stub worker + real forward/backward), which is
    what actually regresses if the wiring breaks.
    """

    def _train(self, fork_k, num_train_epochs=2, drop_every=0):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            num_train_epochs=num_train_epochs,  # epoch-driven: no explicit max_steps
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,
            vllm_server_timeout=5.0,
            report_to="none",
        )
        rollout_worker = partial(_StubRolloutWorker, fork_k=fork_k, drop_every=drop_every, samples_per_weight_sync=30)
        with patch.object(async_grpo_trainer_module, "AsyncRolloutWorker", rollout_worker):
            trainer = AsyncGRPOTrainer(
                model=model_id,
                reward_funcs=str_length_reward,
                args=args,
                train_dataset=dataset,
            )
        trainer.train()
        return trainer, len(dataset)

    def test_epoch_stop_is_fork_independent(self):
        no_fork, num_prompts = self._train(fork_k=1)
        forked, _ = self._train(fork_k=3)

        # Both stop after num_train_epochs=2 full passes over the prompts, i.e., ~2 x num_prompts distinct
        # groups, plus at most one micro-batch of overshoot — regardless of the fork rate. (HF's own
        # state.epoch is meaningless here: it's global_step/max_steps over an infinite IterableDataset,
        # so we judge epochs by distinct prompt-groups trained, which is what the callback targets.)
        for trainer in (no_fork, forked):
            assert 2 * num_prompts <= len(trainer._trained_groups) < 3 * num_prompts

    def test_epoch_stop_counts_dropped_groups(self):
        trainer, num_prompts = self._train(fork_k=1, drop_every=2)

        consumed = trainer._trained_groups | trainer._dropped_groups
        assert 2 * num_prompts <= len(consumed) < 3 * num_prompts
        assert len(trainer._trained_groups) < 2 * num_prompts

    def test_epoch_stop_saves_the_final_step(self):
        trainer, _ = self._train(fork_k=1)

        # The run stops long before the default `save_steps=500`, so this checkpoint comes from the epoch stop alone.
        assert sorted(os.listdir(self.tmp_dir)) == ["README.md", f"checkpoint-{trainer.state.global_step}"]


@require_peft
class TestValidateLoraForVLLMSync(TrlTestCase):
    model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"

    def _peft_model(self, peft_config):
        from peft import get_peft_model

        model = AutoModelForCausalLM.from_pretrained(self.model_id)
        return get_peft_model(model, peft_config)

    def _validate(self, **lora_kwargs):
        from peft import LoraConfig

        lora_kwargs.setdefault("target_modules", ["q_proj", "v_proj"])
        return validate_lora_for_vllm_sync(self._peft_model(LoraConfig(**lora_kwargs)))

    def test_plain_lora_is_accepted(self):
        config = self._validate(r=16)
        assert config.r == 16

    def test_several_active_adapters_rejected(self):
        from peft import LoraConfig

        model = self._peft_model(LoraConfig(target_modules=["q_proj"]))
        model.add_adapter("ref", LoraConfig(target_modules=["q_proj"]))
        model.base_model.set_adapter(["default", "ref"])
        with pytest.raises(ValueError, match="single adapter"):
            validate_lora_for_vllm_sync(model)

    def test_non_lora_adapter_rejected(self):
        # Guards the order of the checks: every LoRA-only field is read after this one, so a prompt-tuning config
        # must be rejected here rather than blowing up on a missing attribute.
        from peft import PromptTuningConfig, TaskType

        model = self._peft_model(PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4))
        with pytest.raises(ValueError, match="LoRA adapters only"):
            validate_lora_for_vllm_sync(model)

    # One case per thing a LoRA adapter cannot carry to vLLM. All of them fall back to merged sync.
    @pytest.mark.parametrize(
        ("lora_kwargs", "match"),
        [
            ({"modules_to_save": ["lm_head"]}, "modules_to_save"),
            ({"use_dora": True}, "DoRA"),
            ({"bias": "all"}, "bias"),
            ({"target_modules": None, "target_parameters": ["mlp.gate_proj.weight"]}, "is_3d_lora_weight"),
            ({"target_modules": ["q_proj", "lm_head"]}, "head or the embeddings"),
            ({"target_modules": ["q_proj", "embed_tokens"]}, "head or the embeddings"),
            ({"target_modules": r".*_head$"}, "head or the embeddings"),
            ({"target_modules": r".*embed.*"}, "head or the embeddings"),
        ],
    )
    def test_unservable_adapter_rejected(self, lora_kwargs, match):
        with pytest.raises(ValueError, match=match):
            self._validate(**lora_kwargs)

    def test_regex_target_modules_do_not_crash(self):
        # `target_modules` may be a regex string rather than a collection; the head and embedding checks must match
        # the adapted modules rather than the string itself.
        config = self._validate(target_modules=".*(q_proj|v_proj)$")
        assert config.target_modules == ".*(q_proj|v_proj)$"


class TestRoundLoraRank(TrlTestCase):
    @pytest.mark.parametrize(("adapter_rank", "expected"), [(1, 1), (4, 8), (8, 8), (16, 16), (33, 64), (512, 512)])
    def test_rounds_up_to_a_supported_rank(self, adapter_rank, expected):
        assert round_lora_rank(adapter_rank) == expected

    def test_above_the_largest_supported_rank_raises(self):
        # A bare `StopIteration` here would surface as an unrelated RuntimeError deep in the trainer.
        with pytest.raises(ValueError, match="512"):
            round_lora_rank(513)


@require_peft
class TestSaveLoraAdapter(TrlTestCase):
    def _model_and_env(self, is_main_process=True):
        from peft import LoraConfig, get_peft_model

        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"]))
        # The model stays on CPU while the accelerator reports the runner's device, which is the `fsdp_offload_params`
        # shape: `save_lora_adapter` has to move each shard to the device before gathering and bring the result back
        # before writing. On a GPU runner that is a real round trip; hardcoding `cpu` here made it a no-op, so a
        # tensor left on the wrong device could never have failed this test.
        accelerator = SimpleNamespace(device=torch.device(torch_device), is_main_process=is_main_process)
        return model, accelerator

    def test_writes_a_flat_loadable_adapter_directory(self):
        model, accelerator = self._model_and_env()
        dest = os.path.join(self.tmp_dir, "trl-policy-v1")

        save_lora_adapter(model, accelerator, "default", dest)

        # vLLM reads `adapter_config.json` at the root of the path it is handed.
        assert os.path.isfile(os.path.join(dest, "adapter_config.json"))
        assert os.path.isfile(os.path.join(dest, "adapter_model.safetensors"))

        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        reloaded = PeftModel.from_pretrained(base, dest)
        saved = {n: p for n, p in reloaded.named_parameters() if "lora_" in n}
        assert saved  # the adapter is not empty
        for name, param in saved.items():
            torch.testing.assert_close(param, model.get_parameter(name))

    def test_republishing_over_an_existing_directory_does_not_collide(self):
        # The version counter restarts with the process, so a second run sharing an output directory republishes
        # `v1` over the first run's. `os.rename` onto a non-empty directory raises, so the destination is cleared.
        model, accelerator = self._model_and_env()
        dest = os.path.join(self.tmp_dir, "trl-policy-v1")
        save_lora_adapter(model, accelerator, "default", dest)
        os.rename(os.path.join(dest, "adapter_config.json"), os.path.join(dest, "stale.json"))

        save_lora_adapter(model, accelerator, "default", dest)

        assert os.path.isfile(os.path.join(dest, "adapter_config.json"))
        assert not os.path.exists(os.path.join(dest, "stale.json"))

    def test_the_published_directory_holds_only_servable_adapters(self):
        # The parent of `dest_dir` is an adapter namespace: vLLM's filesystem resolver serves `<dir>/<adapter_name>`
        # by name. Staging must not leave a half-written sibling in it that looks like an adapter.
        model, accelerator = self._model_and_env()
        namespace = os.path.join(self.tmp_dir, "vllm_lora")
        save_lora_adapter(model, accelerator, "default", os.path.join(namespace, "trl-policy-v1"))

        entries = os.listdir(namespace)
        assert entries == ["trl-policy-v1"]
        # vLLM keys on the directory basename and reads `adapter_config.json` from its root.
        config = json.loads(
            open(os.path.join(namespace, "trl-policy-v1", "adapter_config.json"), encoding="utf-8").read()
        )
        assert config["peft_type"] == "LORA"

    def test_non_main_processes_write_nothing(self):
        # Non-writing ranks still materialize the adapter: that all-gather is a collective.
        model, accelerator = self._model_and_env(is_main_process=False)
        dest = os.path.join(self.tmp_dir, "trl-policy-v1")

        save_lora_adapter(model, accelerator, "default", dest)

        assert not os.path.exists(dest)

    def test_does_not_ask_the_hub_whether_the_vocabulary_was_resized(self):
        # PEFT's `save_embedding_layers="auto"` resolves itself by asking the Hub for the base model's `config.json`,
        # and the trainer saves once per weight sync, so at the default cadence that is a round trip per step. TRL
        # hands it adapter weights only, so the answer never changes what is written.
        model, accelerator = self._model_and_env()
        dest = os.path.join(self.tmp_dir, "trl-policy-v1")

        with patch("peft.utils.save_and_load.check_file_exists_on_hf_hub", side_effect=AssertionError("Hub call")):
            save_lora_adapter(model, accelerator, "default", dest)

        assert os.path.isfile(os.path.join(dest, "adapter_model.safetensors"))


class TestRolloutRequestModel(TrlTestCase):
    def _loop(self, lora_name):
        return _rollout_loop(model_name="Qwen/Qwen3-4B", lora_name=lora_name)

    def test_dense_runs_request_the_base_model(self):
        assert self._loop(None)._request_model == "Qwen/Qwen3-4B"

    def test_adapter_runs_request_the_versioned_adapter(self):
        # In vLLM's API an adapter *is* a model name: naming the base model would silently serve the base model.
        loop = self._loop("trl-policy")
        assert loop._request_model == "trl-policy-v0"
        loop._model_version_value.value = 3
        assert loop._request_model == "trl-policy-v3"


# A LoRA-capable server, as reported by `/server_info`. `max_loras` covers the `max_staleness + 1` servable policy
# versions plus the one being loaded, for the tests' default `max_staleness=1`.
SERVER_LORA_CONFIG = {"max_lora_rank": 32, "max_loras": 3}


def _server_info(lora_config, data_parallel_size=1):
    """The two fields of `/server_info` that `select_adapter_sync` reads, shaped as the server returns them."""
    return {"lora_config": lora_config, "parallel_config": {"data_parallel_size": data_parallel_size}}


@require_peft
class TestSelectAdapterSync(TrlTestCase):
    """The sync-mode decision is a pure function of the server's report and the model, so it is tested as one.

    Its inputs here are the real types — a `/server_info` dict and a `PeftModel` — not doubles for them. No GPU: the
    tiny model loads on CPU and nothing is trained.
    """

    model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"

    def _peft_model(self, **lora_kwargs):
        from peft import LoraConfig, get_peft_model

        lora_kwargs.setdefault("target_modules", ["q_proj", "v_proj"])
        lora_kwargs.setdefault("r", 8)
        return get_peft_model(AutoModelForCausalLM.from_pretrained(self.model_id), LoraConfig(**lora_kwargs))

    def _args(self, **kwargs):
        kwargs.setdefault("max_staleness", 1)
        return AsyncGRPOConfig(output_dir=self.tmp_dir, report_to="none", **kwargs)

    def test_lora_server_selects_adapter_sync(self):
        assert select_adapter_sync(_server_info(SERVER_LORA_CONFIG), self._peft_model(), self._args()) is True

    def test_plain_server_selects_merged_sync_with_a_warning(self, caplog):
        with caplog.at_level("WARNING"):
            assert select_adapter_sync(_server_info(None), self._peft_model(), self._args()) is False
        assert "--enable-lora" in caplog.text

    def test_unservable_adapter_falls_back_with_a_warning(self, caplog):
        with caplog.at_level("WARNING"):
            decision = select_adapter_sync(
                _server_info(SERVER_LORA_CONFIG), self._peft_model(modules_to_save=["lm_head"]), self._args()
            )
        assert decision is False
        assert "modules_to_save" in caplog.text

    def test_data_parallel_server_falls_back_with_a_warning(self, caplog):
        with caplog.at_level("WARNING"):
            decision = select_adapter_sync(
                _server_info(SERVER_LORA_CONFIG, data_parallel_size=2), self._peft_model(), self._args()
            )
        assert decision is False
        assert "--data-parallel-size" in caplog.text

    def test_rank_above_the_servers_capacity_raises(self):
        with pytest.raises(ValueError, match="--max-lora-rank 64"):
            select_adapter_sync(_server_info(SERVER_LORA_CONFIG), self._peft_model(r=64), self._args())

    def test_rank_pattern_counts_toward_the_rank_bound(self):
        # `rank_pattern` can lift one module above `r`; the server has to hold the largest, not the base.
        with pytest.raises(ValueError, match="--max-lora-rank 64"):
            select_adapter_sync(
                _server_info(SERVER_LORA_CONFIG), self._peft_model(r=8, rank_pattern={"q_proj": 64}), self._args()
            )

    def test_too_few_adapter_slots_for_max_staleness_raises(self):
        # `max_staleness + 1` versions stay servable and the next one is loaded before the oldest is unloaded, so the
        # server has to hold `max_staleness + 2`. One fewer and vLLM evicts a servable policy silently, every sync.
        with pytest.raises(ValueError, match="--max-loras 3"):
            select_adapter_sync(
                _server_info({"max_lora_rank": 32, "max_loras": 2}), self._peft_model(), self._args(max_staleness=1)
            )

    # --- behavior changes proposed after the DP=2 runs; strict xfail so flipping the code flips these ------------

    @pytest.mark.xfail(
        strict=True,
        reason="Proposed: vLLM's internal DP load balancer fans `add_lora` out to every replica (DPLBAsyncMPClient), "
        "and the merged path this falls back to cannot work on an `--enable-lora` server. Pending decision.",
    )
    def test_data_parallel_server_should_use_adapter_sync(self):
        assert (
            select_adapter_sync(
                _server_info(SERVER_LORA_CONFIG, data_parallel_size=2), self._peft_model(), self._args()
            )
            is True
        )

    @pytest.mark.xfail(
        strict=True,
        reason="Proposed: merged sync cannot run against an `--enable-lora` server (the LoRA wrappers move base "
        "weights to `base_layer.weight`, which the NCCL receive path cannot resolve), so an adapter the server "
        "cannot serve should raise here rather than fall back into a guaranteed crash. Pending decision.",
    )
    def test_unservable_adapter_on_a_lora_server_should_raise(self):
        with pytest.raises(ValueError, match="modules_to_save"):
            select_adapter_sync(
                _server_info(SERVER_LORA_CONFIG), self._peft_model(modules_to_save=["lm_head"]), self._args()
            )


@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
@require_peft
class TestAsyncGRPOTrainerPeft(TrlTestCase):
    """The trainer against a [`TransformersVLLMServer`], through its real `AsyncVLLMClient`.

    The trainer probes, loads, pauses, resumes and unloads through `AsyncVLLMClient` exactly as it does in production,
    and the assertions read what the server saw: `server.loaded`, `server.evicted`, `server.paused`.
    """

    model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"

    @pytest.fixture
    def server(self, make_vllm_server):
        return make_vllm_server(self.model_id)

    def _lora_config(self, **kwargs):
        from peft import LoraConfig

        kwargs.setdefault("target_modules", ["q_proj", "v_proj"])
        kwargs.setdefault("r", 8)
        return LoraConfig(**kwargs)

    def _build(
        self,
        server: TransformersVLLMServer,
        peft_config,
        lora_config=None,
        weight_transfer=_StubWeightTransfer,
        rollout_worker=_StubRolloutWorker,
        model=None,
        quantization_config=None,
        **config_kwargs,
    ):
        """Build a trainer against `server`, configured to look like a server started with the given flags.

        `weight_transfer` is the class the trainer builds for a merged sync. `rollout_worker` is the class the trainer
        builds as its worker: the real `AsyncRolloutWorker` is cheap until `start()` and useful for reading what it was
        told.
        """
        server.lora_config = lora_config
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
        config_kwargs.setdefault("max_staleness", 1)
        args = AsyncGRPOConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,
            num_generations=3,
            max_completion_length=8,
            token_budget=64,  # set explicitly so the batcher does not size itself from the server's max_model_len
            vllm_server_base_url=server.url,
            vllm_server_timeout=5.0,
            report_to="none",
            **config_kwargs,
        )
        with (
            patch.object(async_grpo_trainer_module, "WeightTransferClient", weight_transfer),
            patch.object(async_grpo_trainer_module, "AsyncRolloutWorker", rollout_worker),
        ):
            return AsyncGRPOTrainer(
                model=self.model_id if model is None else model,
                reward_funcs=str_length_reward,
                args=args,
                train_dataset=dataset,
                quantization_config=quantization_config,
                peft_config=peft_config,
            )

    def test_a_misconfigured_server_raises_at_init(self, server):
        # The probe runs on rank 0 only, so its error is broadcast and raised on every rank: raising on rank 0 alone
        # would leave the other ranks waiting in the collective that shares the sync mode.
        with pytest.raises(ValueError, match="--max-lora-rank"):
            self._build(server, self._lora_config(r=16), lora_config={"max_lora_rank": 8, "max_loras": 3})

    @pytest.mark.parametrize(("lora_config", "expected"), [(SERVER_LORA_CONFIG, "trl-policy"), (None, None)])
    def test_the_rollout_worker_is_told_the_vllm_adapter_name(self, server, lora_config, expected):
        # In vLLM's API an adapter *is* a model name: a rollout request that does not name it is served by the base
        # model, silently, with plausible rewards. The real worker is built here (it spawns nothing until `start()`)
        # to read the `lora_name` the trainer hands it.
        trainer = self._build(server, self._lora_config(), lora_config=lora_config, rollout_worker=AsyncRolloutWorker)
        assert trainer.rollout_worker._loop_kwargs["lora_name"] == expected

    # --- adapter sync, as the server sees it -----------------------------------------------------------------------

    def test_adapter_sync_loads_the_adapter_before_bumping_the_version(self, server):
        trainer = self._build(server, self._lora_config(), lora_config=SERVER_LORA_CONFIG)
        version_at_load = []
        server.on_load = lambda name, path: version_at_load.append(trainer.model_version)

        trainer._sync_weight()

        # The rollout worker derives the adapter it requests from `model_version`, so the version must move only
        # once the adapter it names exists on the server.
        assert version_at_load == [0]
        assert trainer.model_version == 1
        assert trainer.rollout_worker._model_version == 1
        assert list(server.loaded) == ["trl-policy-v1"]
        path = server.loaded["trl-policy-v1"]
        assert os.path.isfile(os.path.join(path, "adapter_config.json"))
        # The server resolves the path in its own process, with its own cwd, possibly on another host. vLLM reads a
        # path it cannot resolve as a Hub repo id, so a relative one dies inside the engine.
        assert os.path.isabs(path)
        assert server.paused is False  # paused for the publish, resumed after

    @pytest.mark.parametrize(
        ("max_staleness", "max_loras", "servable_after_five"),
        [
            (0, 2, ["trl-policy-v5"]),
            (1, 3, ["trl-policy-v4", "trl-policy-v5"]),
            (4, 6, [f"trl-policy-v{v}" for v in range(1, 6)]),
        ],
    )
    def test_adapter_sync_keeps_max_staleness_plus_one_versions_servable(
        self, server, max_staleness, max_loras, servable_after_five
    ):
        # Regression: an early version evicted `v{N-2}` regardless of `max_staleness`, deleting an adapter that
        # in-flight requests could still name; vLLM resolves `lora_path` lazily inside the engine, so the missing
        # directory killed the engine with an `HFValidationError` rather than 404ing. `N-2` happens to equal
        # `N-(max_staleness+1)` at `max_staleness=1`, which is why the `max_staleness=4` row exists.
        trainer = self._build(
            server,
            self._lora_config(),
            lora_config={"max_lora_rank": 32, "max_loras": max_loras},
            max_staleness=max_staleness,
        )

        for _ in range(5):
            trainer._sync_weight()

        assert list(server.loaded) == servable_after_five
        # The server never had to evict one itself: the `--max-loras` bound left room for the load-then-unload.
        assert server.evicted == []
        # The files lag the unload by one sync, so one more directory than the servable set survives on disk.
        newest_deleted = 5 - (max_staleness + 1) - 1
        for version in range(1, 6):
            exists = os.path.isdir(os.path.join(trainer._lora_dir, f"trl-policy-v{version}"))
            assert exists is (version > newest_deleted), f"trl-policy-v{version}"

    def test_adapter_sync_at_max_staleness_0_never_unloads_the_adapter_rollouts_name(self, server):
        # Regression: at `max_staleness=0` a sync unloaded the version the rollout worker was still naming, before
        # moving it to the new one, so the next rollout request got a 404 ("The model `trl-policy-vN` does not
        # exist") and the run stopped.
        trainer = self._build(
            server, self._lora_config(), lora_config={"max_lora_rank": 32, "max_loras": 2}, max_staleness=0
        )
        # What the rollout worker names, and whether the server has it, at the moment each unload arrives
        named_at_unload = []

        def on_unload(name):
            named = f"trl-policy-v{trainer.rollout_worker._model_version}"
            named_at_unload.append((name, named, named in server.loaded))

        server.on_unload = on_unload
        for _ in range(4):
            trainer._sync_weight()

        assert named_at_unload, "no version was retired"
        for unloaded, named, named_is_loaded in named_at_unload:
            assert unloaded != named
            assert named_is_loaded

    @require_peft
    @require_bitsandbytes
    def test_adapter_sync_with_qlora_base(self, server):
        trainer = self._build(
            server,
            self._lora_config(),
            lora_config=SERVER_LORA_CONFIG,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        )
        assert trainer.model.is_loaded_in_4bit

        trainer._sync_weight()

        # Adapter sync sends the adapter alone: the quantized base stays in the trainer, and the server gets a
        # loadable adapter directory
        assert trainer.weight_transfer is None
        assert list(server.loaded) == ["trl-policy-v1"]
        path = server.loaded["trl-policy-v1"]
        with safe_open(os.path.join(path, "adapter_model.safetensors"), "pt") as f:
            assert f.keys()
            assert all("lora_" in key for key in f.keys())

    # --- merged fallback ---------------------------------------------------------------------------------------

    def test_merged_sync_sends_base_names_only(self, server):
        sent = []

        class _RecordingWeightTransfer(_StubWeightTransfer):
            def send_weights(self, iterator):
                sent.extend(name for name, _ in iterator)

        trainer = self._build(
            server, self._lora_config(modules_to_save=["lm_head"]), weight_transfer=_RecordingWeightTransfer
        )
        trainer._sync_weight()

        assert sent
        forbidden = (
            "lora_",
            "base_model.model.",
            ".base_layer",
            "original_module",
            "modules_to_save",
            "_checkpoint_wrapped_module.",
        )
        for name in sent:
            assert not any(token in name for token in forbidden), name
        # `modules_to_save` keeps a trainable copy and the frozen original side by side. Only the copy is sent, under
        # the base checkpoint's name — sending both would repeat that name and desync the packed transfer.
        assert len(sent) == len(set(sent))

    @_INKLING2_BEFORE_5_27_1
    def test_merged_sync_sends_checkpoint_names(self, make_vllm_server):
        # An FP8 checkpoint, loaded dequantized, whose weights transformers renames on load (#9027)
        model_id = "trl-internal-testing/tiny-Inkling2ForConditionalGeneration"
        trainer = self._build(
            make_vllm_server(model_id), self._lora_config(target_modules="all-linear"), model=model_id
        )
        sent = [name for name, _ in trainer._streaming_iter()]

        with safe_open(hf_hub_download(model_id, "model.safetensors"), "pt") as f:
            assert sent and set(sent) <= set(f.keys())

    @require_vllm  # the merged path builds the real `WeightTransferClient`, whose constructor requires vLLM
    def test_vllm_manifest_and_streaming_iter_agree_element_for_element(self, server):
        # The server sizes its receive buffers from the manifest, so a name present in one and not the other
        # desyncs the transfer. The real `WeightTransferClient` is built here; it only touches the network on
        # `init_weight_transfer`, which is not called.
        trainer = self._build(
            server,
            self._lora_config(modules_to_save=["lm_head"]),
            lora_config=None,
            weight_transfer=WeightTransferClient,
        )
        manifest = trainer.weight_transfer._weight_update_info

        assert manifest["names"] == [name for name, _ in trainer._streaming_iter()]
        assert len(manifest["names"]) == len(manifest["shapes"]) == len(manifest["dtype_names"])
        assert manifest["names"] == [name for name, _ in _iter_vllm_named_params(trainer.model)]

    def test_merged_sync_and_lora_bias_raises(self, server):
        # The merged sync sends vLLM the base weights with the LoRA deltas merged in, which can't express a LoRA bias
        with pytest.raises(ValueError, match="LoRA adapters without `lora_bias` only"):
            self._build(server, self._lora_config(lora_bias=True))

    # peft warns about this config before TRL raises (#8387)
    @pytest.mark.filterwarnings("ignore:Model has `tie_word_embeddings=True`")
    def test_merged_sync_and_lora_on_tied_embeddings_raises(self, server):
        # vLLM holds tied embeddings as one tensor, and a LoRA delta applies to only one of the two
        with pytest.raises(ValueError, match="can't target either of them"):
            self._build(
                server,
                self._lora_config(target_modules=["q_proj", "embed_tokens", "lm_head"]),
                model="trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507",
            )

    def test_merged_sync_sends_merged_lora_weights(self, server):
        from peft.tuners.lora import LoraLayer

        sent = {}

        class _RecordingWeightTransfer(_StubWeightTransfer):
            def send_weights(self, iterator):
                sent.update((name, tensor.clone()) for name, tensor in iterator)

        # Non-zero adapters, so that the merged weights differ from the base ones
        trainer = self._build(
            server, self._lora_config(init_lora_weights=False), weight_transfer=_RecordingWeightTransfer
        )
        lora_layers = {
            name.removeprefix("base_model.model.") + ".weight": module
            for name, module in trainer.model.named_modules()
            if isinstance(module, LoraLayer)
        }
        base_weights = {name: module.get_base_layer().weight.clone() for name, module in lora_layers.items()}
        trainer._sync_weight()

        for name, module in lora_layers.items():
            # vLLM gets the base weight with the adapter merged in, and the training model keeps its base weight
            expected = base_weights[name] + module.get_delta_weight("default")
            assert torch.equal(sent[name], expected.to(sent[name].dtype)), name
            torch.testing.assert_close(
                module.get_base_layer().weight,
                base_weights[name],
                rtol=0,
                atol=0,
                msg=f"Parameter {name} has changed.",
            )

    def test_merged_sync_with_offloaded_weights(self, server):
        # With `fsdp_offload_params`, the model's parameters live on CPU while the accelerator reports the GPU. The
        # merge has to happen where the base and the adapter both are, before the merged weight moves to the device.
        sent = {}

        class _RecordingWeightTransfer(_StubWeightTransfer):
            def send_weights(self, iterator):
                sent.update((name, tensor.clone()) for name, tensor in iterator)

        trainer = self._build(
            server, self._lora_config(init_lora_weights=False), weight_transfer=_RecordingWeightTransfer
        )
        trainer.model.to(torch.device("cpu"))
        trainer._sync_weight()

        assert sent
        for tensor in sent.values():
            assert tensor.device.type == torch.device(torch_device).type

    @require_peft
    @require_bitsandbytes
    def test_merged_sync_sends_dequantized_qlora_weights(self, server):
        import bitsandbytes as bnb
        from peft.tuners.lora import LoraLayer

        sent = {}
        manifest = {}

        class _RecordingWeightTransfer(_StubWeightTransfer):
            def __init__(self, **kwargs):
                manifest.update(kwargs["weight_update_info"])

            def send_weights(self, iterator):
                sent.update((name, tensor.clone()) for name, tensor in iterator)

        # Non-zero adapters, so that the merged weights differ from the base ones
        trainer = self._build(
            server,
            self._lora_config(init_lora_weights=False),
            weight_transfer=_RecordingWeightTransfer,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        )
        assert trainer.model.is_loaded_in_4bit
        lora_layers = {
            name.removeprefix("base_model.model.") + ".weight": module
            for name, module in trainer.model.named_modules()
            if isinstance(module, LoraLayer)
        }
        base_weights = {
            name: bnb.functional.dequantize_4bit(
                module.get_base_layer().weight.data, module.get_base_layer().weight.quant_state
            )
            for name, module in lora_layers.items()
        }
        trainer._sync_weight()

        # The manifest announces the dequantized shape and the load dtype, which the server sizes its buffers from
        for i, name in enumerate(manifest["names"]):
            if name in base_weights:
                assert manifest["dtype_names"][i] == "float32", name
                assert manifest["shapes"][i] == list(base_weights[name].shape), name
        # vLLM holds the model unquantized, so it gets the dequantized base weight with the adapter merged in
        for name, module in lora_layers.items():
            expected = base_weights[name] + module.get_delta_weight("default")
            assert sent[name].dtype == base_weights[name].dtype
            assert torch.equal(sent[name], expected.to(sent[name].dtype)), name
        # The training model keeps its packed 4-bit base weight
        for module in lora_layers.values():
            assert isinstance(module.get_base_layer().weight, bnb.nn.Params4bit)

    @require_peft
    @require_bitsandbytes
    def test_merged_sync_with_8bit_base_raises(self, server):
        # The merged sync dequantizes 4-bit weights only: an 8-bit weight would go out as raw int8 codes
        with pytest.raises(ValueError, match="bitsandbytes 4-bit weights only"):
            self._build(server, self._lora_config(), quantization_config=BitsAndBytesConfig(load_in_8bit=True))


def _tensors_handed_to_producer(info, stream):
    """Return the tensors `send_weights` passes to the packed NCCL producer.

    The producer itself is replaced so the test does not open an NCCL group. `model_update_group` is set only so
    `send_weights` does not return before touching the iterator, and the update info is set as `init_weight_transfer`
    sets it for a server that preserves no weight.
    """
    # `send_weights` logs through accelerate, which raises until a state exists, even for a debug record.
    PartialState()

    class _Server:
        server_url = "http://127.0.0.1:9"

        def start_weight_update(self):
            return None

        def update_weights(self, update_info):
            return None

        def finish_weight_update(self):
            return None

    client = WeightTransferClient(_Server(), info)
    client.model_update_group = object()
    client._sent = [True] * len(info["names"])
    client._update_info = info
    sent = []

    def capture_iterator(*, iterator, trainer_args):
        sent.extend(iterator)

    def capture_packed(*, iterator, group, src, post_iter_func):
        sent.extend((name, post_iter_func((name, tensor))) for name, tensor in iterator)

    if weight_transfer_module._HAS_STATEFUL_TRAINER_ENGINE:
        patcher = patch.object(weight_transfer_module, "packed_nccl_broadcast_producer", capture_packed)
    else:
        patcher = patch.object(
            weight_transfer_module.NCCLWeightTransferEngine, "trainer_send_weights", capture_iterator
        )
    with patcher:
        client.send_weights(iter(stream))
    return sent


@require_vllm  # WeightTransferClient's constructor requires vLLM
def test_init_weight_transfer_with_quantized_engine():
    class _Server:  # stands in for a vLLM server serving an FP8 checkpoint
        server_url = "http://127.0.0.1:9"

        def wait_for_server_ready(self):
            return None

        def get_server_info(self):
            return {"model_config": {"quantization": "fp8"}}

    client = WeightTransferClient(_Server(), {"names": [], "dtype_names": [], "shapes": []})
    with pytest.raises(RuntimeError, match="quantized engine"):
        client.init_weight_transfer()


@require_vllm  # WeightTransferClient's constructor requires vLLM
class TestVLLMManifestWeightStream:
    def test_send_weights_streams_in_the_manifest_dtype(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(3, 1, bias=False, dtype=torch.bfloat16),
            torch.nn.Linear(3, 1, bias=False, dtype=torch.bfloat16),
        ).to(torch_device)
        original = [(name, param.detach().clone()) for name, param in _iter_vllm_named_params(model)]
        info = {
            "names": [name for name, _ in original],
            "dtype_names": [str(tensor.dtype).split(".")[-1] for _, tensor in original],
            "shapes": [list(tensor.shape) for _, tensor in original],
        }
        # Accelerate upcasts low-precision FSDP2 parameters to fp32 after the manifest is collected.
        model.to(dtype=torch.float32)
        streamed = [(name, param.detach()) for name, param in _iter_vllm_named_params(model)]

        sent = _tensors_handed_to_producer(info, streamed)

        assert [(name, tensor.dtype, list(tensor.shape)) for name, tensor in sent] == [
            (name, torch.bfloat16, list(tensor.shape)) for name, tensor in original
        ]
        for (_, sent_tensor), (_, original_tensor) in zip(sent, original, strict=True):
            assert torch.equal(sent_tensor, original_tensor)


def _start_stop_watcher_and_exit(stop_event):
    _spawn_stop_watcher(_rollout_loop(), stop_event)
    time.sleep(0.5)  # let the watcher start before the process exits


class TestStopWatcher:
    def test_stop_event_can_be_set_after_the_worker_exited(self):
        # A worker that dies (e.g., on an exception) leaves its stop watcher behind, and the trainer's `stop()` then
        # sets the stop event
        ctx = mp.get_context("spawn")
        stop_event = ctx.Event()
        worker = ctx.Process(target=_start_stop_watcher_and_exit, args=(stop_event,))
        worker.start()
        worker.join(timeout=60)
        # In a process rather than a thread, so a hanging `set()` can be killed and the test fails instead of hanging
        setter = ctx.Process(target=stop_event.set)
        setter.start()
        setter.join(timeout=10)
        hung = setter.is_alive()
        setter.kill()
        assert not hung

    def test_watcher_exits_once_the_stop_event_is_set(self):
        # `_child_main` sets the stop event and joins the watcher when `run()` returns or raises
        stop_event = mp.get_context("spawn").Event()
        watcher = _spawn_stop_watcher(_rollout_loop(), stop_event)
        stop_event.set()
        watcher.join(timeout=5)
        assert not watcher.is_alive()
