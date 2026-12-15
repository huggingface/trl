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
Append-only prompts with token-id completions: a trained member's model calls go straight to vLLM's `/v1/completions` with prompt token
ids, not through OpenEnv's capture server. The next prompt is the previous prompt, the sampled ids (closed with
<|im_end|> if the reply was cut) and only the new messages, rendered alone. No turn re-renders or re-tokenizes the
history, vLLM neither templates nor parses tool calls, nothing decodes and re-encodes each reply in between, and an
agent's turns extend one training row instead of forking a row per turn. Earlier replies keep their think blocks, as
they were sampled. Frozen members keep the capture server.

Also, for the rollout worker's CPU: a bash call ends at most `timeout_s` after it starts, and every process it started
is killed when it ends, inside the sandbox; and the worker's heap is frozen after setup (`gc.freeze()`), so garbage collections skip it.

Active when `TOKEN_TURNS` is set. With `SAMPLER_LOGPROBS` also set, each call returns the sampler's top log-probs, which
score centering needs and the capture server never passed on.
"""

import copy
import dataclasses
import functools
import gc
import itertools
import os
import queue
import random
import shlex

import cache_salt
import httpx
import pin_engines
from openenv.harbor.models import HarborTurn
from openenv.harbor.swarm.capture import TeamCapture
from openenv.harbor.swarm.runtimes import ToolLoopRuntime, _args_str, _clean, parse_qwen_tool_calls
from openenv.harbor.swarm.worlds import SandboxWorld
from retry_transport import ENGINE_TIMEOUT_ATTEMPTS, ENGINE_TIMEOUT_S, retrying

from trl.experimental.async_grpo import openenv_harness
from trl.trainer.async_grpo_trainer import _by_token_id


MAX_MODEL_LEN = 32768  # vLLM's --max-model-len
# Ask vLLM for the sampler's top log-probs, for score centering (`num_sampler_logprobs`)
SAMPLER_LOGPROBS = bool(os.environ.get("SAMPLER_LOGPROBS"))
_HISTORY_THINK = "{%- if loop.index0 > ns.last_query_index %}"
_tokenizers = queue.Queue()  # the fast tokenizer can't be used by two threads at once; each team runs in its own
_made = itertools.count()
_turns = {}  # session id -> the member's calls, as HarborTurns


def _tokenizer():
    try:
        return _tokenizers.get_nowait()
    except queue.Empty:
        next(_made)
        return copy.deepcopy(cache_salt._loop.tokenizer)


def _render(messages, tools=None, new=False):
    """Token ids of `messages` with the generation prompt. With `new`, only these messages as they follow a reply's
    <|im_end|>, rendered by Qwen3.5's template with every reply's think block kept."""
    loop = cache_salt._loop
    tokenizer = _tokenizer()
    try:
        template = tokenizer.chat_template
        if not new:
            return tokenizer.apply_chat_template(
                messages, tools=tools, add_generation_prompt=True, return_dict=False, **loop.chat_template_kwargs
            )
        if template.count(_HISTORY_THINK) != 1:
            raise ValueError("not Qwen3.5's chat template: can't find where it drops earlier replies' think blocks")
        kwargs = {"chat_template": template.replace(_HISTORY_THINK, "{%- if true %}"), "tokenize": False}
        head = [{"role": "user", "content": "x"}, {"role": "assistant", "content": "x"}]
        before = tokenizer.apply_chat_template(head, **kwargs, **loop.chat_template_kwargs)
        text = tokenizer.apply_chat_template(
            head + messages, add_generation_prompt=True, **kwargs, **loop.chat_template_kwargs
        )
        if not text.startswith(before):
            raise ValueError("the template rendered the reply before the new messages differently")
        # `before` ends with the reply's "<|im_end|>\n"; the sampled reply ends on <|im_end|>, so "\n" comes next
        return tokenizer.encode("\n" + text[len(before) :], add_special_tokens=False)
    finally:
        _tokenizers.put(tokenizer)


_complete = ToolLoopRuntime._complete


async def complete(self, tools, spec, room=None):
    if not spec.train:
        return await _complete(self, tools, spec, room)
    loop = cache_salt._loop
    if not getattr(self, "_prompt_ids", None):
        prompt_ids = _render(_clean(self.messages), tools)
        if pin_engines.ENGINES:
            self._engine = next(pin_engines._next) % pin_engines.ENGINES
    else:
        prompt_ids = self._prompt_ids + _render(_clean(self.messages[self._rendered :]), new=True)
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
        "cache_salt": f"v{loop.model_version}",
        "max_tokens": max_tokens,
        "temperature": loop.config.temperature,
        "top_p": loop.config.top_p,
        "top_k": loop.config.top_k,
        "repetition_penalty": 1.0,
        "n": 1,
        # Without SAMPLER_LOGPROBS, the sampled tokens' only, as the capture server returned them
        "logprobs": loop.num_sampler_logprobs if SAMPLER_LOGPROBS else 0,
        "stop_token_ids": list(loop.eos_token_ids),
        "seed": random.getrandbits(63),
    }
    if loop.config.min_p is not None:
        payload["min_p"] = loop.config.min_p
    headers = {"X-data-parallel-rank": str(self._engine)} if pin_engines.ENGINES else None
    post = retrying(functools.partial(httpx.AsyncClient.post, self.http), ENGINE_TIMEOUT_ATTEMPTS)
    resp = await post(
        f"{loop.vllm_server_url}/v1/completions", json=payload, headers=headers, timeout=ENGINE_TIMEOUT_S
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
    turns = _turns.setdefault(self.member.session_id, [])
    turns.append(
        HarborTurn(
            turn=len(turns),
            node_id=f"t{len(turns)}",
            finish_reason=choice.get("finish_reason"),
            prompt_token_ids=prompt_ids,
            completion_token_ids=output_ids,
            per_token_logps=choice["logprobs"]["token_logprobs"],
            # carried to the trainer in the trace's metadata, which has no field for them
            sampling_params={"sampler_logprobs": _by_token_id(choice["logprobs"]["top_logprobs"])}
            if SAMPLER_LOGPROBS
            else {},
            text=content,
        )
    )
    self.used_tokens = len(prompt_ids) + len(output_ids)
    im_end = loop.tokenizer.convert_tokens_to_ids("<|im_end|>")
    self._prompt_ids = prompt_ids + output_ids + ([] if output_ids[-1:] == [im_end] else [im_end])
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {**tc["function"], "arguments": _args_str(tc["function"]["arguments"])},
            }
            for tc in calls
        ]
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
    return [
        dataclasses.replace(record, output_sampler_logprobs=turn.metadata["sampling_params"].pop("sampler_logprobs"))
        if SAMPLER_LOGPROBS
        else record
        for record, turn in zip(_turns_from_trace(trace), trace.turns, strict=True)
    ]


_sandbox_call = SandboxWorld.call


async def sandbox_call(self, tool_name, args, agent):
    if tool_name == "bash" and "command" in args:
        timeout = min(int(args.get("timeout", self.timeout_s)), self.timeout_s)
        # `timeout` runs the command in its own process group; kill the group afterwards too, so nothing the command
        # left running (`script &`) outlives the call
        command = (
            f"timeout -s KILL {timeout} bash -c {shlex.quote(args['command'])} & p=$!; wait $p; rc=$?; "
            "kill -9 -$p 2>/dev/null; exit $rc"
        )
        args = {**args, "command": command, "timeout": timeout + 5}
    return await _sandbox_call(self, tool_name, args, agent)


_loop_init = openenv_harness._HarnessRolloutLoop.__init__


def loop_init(self, *args, **kwargs):
    _loop_init(self, *args, **kwargs)
    gc.freeze()


if os.environ.get("TOKEN_TURNS"):
    ToolLoopRuntime._complete = complete
    TeamCapture.export = export
    TeamCapture.release = release
    openenv_harness._turns_from_training_trace = turns_from_training_trace
    SandboxWorld.call = sandbox_call
    openenv_harness._HarnessRolloutLoop.__init__ = loop_init
