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
The trained agents' model calls, token in and token out.

`TokenTurnsRuntime` is OpenEnv's tool-loop agent whose model calls go straight to vLLM's `/v1/completions` with prompt
token ids, not through OpenEnv's capture server. The next prompt is the previous prompt, the sampled ids (closed with
<|im_end|> if the reply was cut) and only the new messages, rendered alone. No turn re-renders or re-tokenizes the
history, vLLM neither templates nor parses tool calls, and an agent's turns extend one training row instead of forking a
row per turn. Earlier replies keep their think blocks, as they were sampled. config.yaml selects it with
`roles.agent.harness=token_turns:TokenTurnsRuntime`, and `roles.agent.params.engines` pins each agent to one vLLM
data-parallel engine, so its prefix stays cached.

The capture server never sees these calls, so `install`, which the rollout loop calls, makes OpenEnv's team export and
TRL's trace conversion read the turns recorded here. OpenEnv has no hook for either.
"""

import asyncio
import copy
import dataclasses
import gc
import itertools
import logging
import queue
import random

import httpx
from openenv.harbor.models import HarborTurn
from openenv.harbor.swarm.capture import TeamCapture
from openenv.harbor.swarm.runtimes import ToolLoopRuntime, parse_qwen_tool_calls

from trl.experimental.async_grpo import openenv_harness


logger = logging.getLogger(__name__)

MAX_MODEL_LEN = 32768  # vLLM's --max-model-len
ENGINE_TIMEOUT_S = 240
ENGINE_TIMEOUT_ATTEMPTS = 3
ATTEMPTS = 10
_HISTORY_THINK = "{%- if loop.index0 > ns.last_query_index %}"
LOOP = None
_tokenizers = queue.Queue()  # the fast tokenizer can't be used by two threads at once; each team runs in its own
_engines = itertools.count()
_turns = {}  # session id -> the member's calls, as HarborTurns


def _tokenizer():
    try:
        return _tokenizers.get_nowait()
    except queue.Empty:
        return copy.deepcopy(LOOP.tokenizer)


def _render(messages, tools=None, new=False):
    """Token ids of `messages` with the generation prompt. With `new`, only these messages as they follow a reply's
    <|im_end|>, rendered by Qwen3.5's template with every reply's think block kept."""
    messages = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
    tokenizer = _tokenizer()
    try:
        template = tokenizer.chat_template
        if not new:
            return tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, return_dict=False, **LOOP.chat_template_kwargs
            )
        if template.count(_HISTORY_THINK) != 1:
            raise ValueError("not Qwen3.5's chat template: can't find where it drops earlier replies' think blocks")
        kwargs = {"chat_template": template.replace(_HISTORY_THINK, "{%- if true %}"), "tokenize": False}
        head = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "x"}]
        before = tokenizer.apply_chat_template(head, **kwargs, **LOOP.chat_template_kwargs)
        text = tokenizer.apply_chat_template(
            head + messages, add_generation_prompt=True, **kwargs, **LOOP.chat_template_kwargs
        )
        if not text.startswith(before):
            raise ValueError("the template rendered the reply before the new messages differently")
        # `before` ends with the reply's "<|im_end|>\n"; the sampled reply ends on <|im_end|>, so "\n" comes next
        return tokenizer.encode("\n" + text[len(before) :], add_special_tokens=False)
    finally:
        _tokenizers.put(tokenizer)


async def _post(http, *args, **kwargs):
    """Retry a call that fails at the connection level (a kept-alive connection the server just closed), and a
    timeout up to `ENGINE_TIMEOUT_ATTEMPTS` times. A retried call is a new sample of the same request."""
    timeouts = 0
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return await http.post(*args, **kwargs)
        except httpx.RequestError as exc:
            timeouts += isinstance(exc, httpx.TimeoutException)
            if timeouts == ENGINE_TIMEOUT_ATTEMPTS or attempt == ATTEMPTS:
                raise
            logger.warning("model call: %s; retry %d/%d", type(exc).__name__, attempt, ATTEMPTS - 1)
            await asyncio.sleep(min(0.5 * 2 ** (attempt - 1), 8))


class TokenTurnsRuntime(ToolLoopRuntime):
    def __init__(self, member, **kwargs):
        super().__init__(member, **kwargs)
        self._prompt_ids = []
        self._rendered = 0
        engines = member.spec.params.get("engines")
        self._engine = next(_engines) % engines if engines else None

    async def _complete(self, tools, spec, room=None):
        if not spec.train:
            return await super()._complete(tools, spec, room)
        if not self._prompt_ids:
            prompt_ids = _render(self.messages, tools)
        else:
            prompt_ids = self._prompt_ids + _render(self.messages[self._rendered :], new=True)
        # The context left is measured on the prompt itself: tool outputs added since the last call count too
        context = spec.context or MAX_MODEL_LEN
        if context - len(prompt_ids) < 256:
            # Context full: an empty reply, with the context marked full, makes the loop hand in, as on its own check
            self.used_tokens = context
            return {"role": "assistant", "content": ""}
        max_tokens = min(spec.max_tokens or context, context - len(prompt_ids))
        payload = {
            "model": self.model,
            "prompt": prompt_ids,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "cache_salt": f"v{LOOP.model_version}",
            "max_tokens": max_tokens,
            "temperature": LOOP.config.temperature,
            "top_p": LOOP.config.top_p,
            "top_k": LOOP.config.top_k,
            "repetition_penalty": 1.0,
            "n": 1,
            "logprobs": LOOP.num_sampler_logprobs,
            "stop_token_ids": list(LOOP.eos_token_ids),
            "seed": random.getrandbits(63),
        }
        if LOOP.config.min_p is not None:
            payload["min_p"] = LOOP.config.min_p
        headers = {"X-data-parallel-rank": str(self._engine)} if self._engine is not None else None
        resp = await _post(
            self.http,
            f"{LOOP.vllm_server_url}/v1/completions",
            json=payload,
            headers=headers,
            timeout=ENGINE_TIMEOUT_S,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"model call failed ({resp.status_code}): {resp.text[:300]}")
        choice = resp.json()["choices"][0]
        output_ids = choice["token_ids"]
        tokenizer = _tokenizer()
        try:
            text = tokenizer.decode(output_ids, skip_special_tokens=True)
        finally:
            _tokenizers.put(tokenizer)
        content, calls = parse_qwen_tool_calls(text) if "<tool_call>" in text else (text.strip(), [])
        sampling_params = {}
        if LOOP.num_sampler_logprobs:
            # carried to the trainer in the trace's metadata, which has no field for them
            sampling_params["sampler_logprobs"] = [
                {int(token.removeprefix("token_id:")): logprob for token, logprob in top.items()}
                for top in choice["logprobs"]["top_logprobs"]
            ]
        turns = _turns.setdefault(self.member.session_id, [])
        turns.append(
            HarborTurn(
                turn=len(turns),
                node_id=f"t{len(turns)}",
                finish_reason=choice.get("finish_reason"),
                prompt_token_ids=prompt_ids,
                completion_token_ids=output_ids,
                per_token_logps=choice["logprobs"]["token_logprobs"],
                sampling_params=sampling_params,
                text=content,
            )
        )
        self.used_tokens = len(prompt_ids) + len(output_ids)
        im_end = LOOP.tokenizer.convert_tokens_to_ids("<|im_end|>")
        self._prompt_ids = prompt_ids + output_ids + ([] if output_ids[-1:] == [im_end] else [im_end])
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        # The caller appends this reply: everything up to it is now in `_prompt_ids`
        self._rendered = len(self.messages) + 1
        return msg


_export = TeamCapture.export


def export(self, member):
    res = _export(self, member)
    turns = _turns.pop(member.session_id, None)
    if turns is not None:
        res.rollout_type, res.findings, res.turns, res.n_turns = "train", [], turns, len(turns)
        res.n_trainable_tokens = sum(len(t.completion_token_ids) for t in turns)
    return res


_release = TeamCapture.release


def release(self):
    for session in self.sessions.values():  # a team that failed before export
        _turns.pop(session.session_id, None)
    _release(self)


_turns_from_trace = openenv_harness._turns_from_training_trace


def turns_from_training_trace(trace):
    turns = _turns_from_trace(trace)
    if not LOOP.num_sampler_logprobs:
        return turns
    return [
        dataclasses.replace(record, output_sampler_logprobs=turn.metadata["sampling_params"].pop("sampler_logprobs"))
        for record, turn in zip(turns, trace.turns, strict=True)
    ]


def install(loop):
    global LOOP
    LOOP = loop
    TeamCapture.export = export
    TeamCapture.release = release
    openenv_harness._turns_from_training_trace = turns_from_training_trace
    gc.freeze()
