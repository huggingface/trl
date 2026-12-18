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
the end-of-turn token if the reply was cut) and the tokens of only the new messages, cut from TRL's training chat
template. No turn re-tokenizes the history, vLLM neither templates nor parses tool calls, and an agent's turns extend
one training row instead of forking a row per turn. Earlier replies keep their think blocks, as they were sampled.
`roles.agent.params.engines` pins each agent to one vLLM data-parallel engine, picked at random, so its prefix stays
cached.

`run_team` runs a team episode with OpenEnv's `run_team_rollout`, every agent a `TokenTurnsRuntime`, and takes each
agent's turns from its runtime. With score centering, each turn carries the sampler's top log-probs in
`per_token_top_logps`, which TRL's harness passes to the trainer.
"""

import asyncio
import json
import logging
import random

import httpx
from openenv.harbor.models import HarborTurn
from openenv.harbor.swarm.rollout import run_team_rollout
from openenv.harbor.swarm.runtimes import ToolLoopRuntime, parse_qwen_tool_calls

from trl.chat_template_utils import get_chat_template_end_of_turn_token_id, get_training_chat_template


logger = logging.getLogger(__name__)

ENGINE_TIMEOUT_S = 240
ENGINE_TIMEOUT_ATTEMPTS = 3
ATTEMPTS = 10


class Policy:
    """What the agents sample with: the trainer's config, tokenizer and stop tokens, and the policy version, the rollout
    loop's shared `mp.Value`, which salts the prompts so vLLM's prefix cache never serves an older version."""

    def __init__(self, config, tokenizer, eos_token_ids, model_version):
        self.config = config
        self.tokenizer = tokenizer
        self.eos_token_ids = eos_token_ids
        self.model_version = model_version
        self.template = get_training_chat_template(tokenizer) or tokenizer.chat_template
        self.end_of_turn = get_chat_template_end_of_turn_token_id(tokenizer, self.template)
        self.sampler_logprobs = config.num_sampler_logprobs if config.score_centering else 0

    def render(self, messages, tools, start=0):
        """Token ids of `messages` with the generation prompt. With `start`, only what follows the end-of-turn token
        of `messages[:start]`, which ends with a sampled reply. TRL's training template renders the history as it was
        sampled, so the text of `messages[:start]` is a prefix of the text of `messages`."""
        messages = [{k: v for k, v in m.items() if not k.startswith("_")} for m in messages]
        for m in messages:
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    {**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                    for c in m["tool_calls"]
                ]
        kwargs = {"tools": tools, "chat_template": self.template, **(self.config.chat_template_kwargs or {})}
        if not start:
            return self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_dict=False, **kwargs
            )
        before = self.tokenizer.apply_chat_template(messages[:start], tokenize=False, **kwargs)
        text = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
        if not text.startswith(before):
            raise ValueError("the chat template rendered the history differently once new messages followed it")
        end = self.tokenizer.decode([self.end_of_turn])
        return self.tokenizer.encode(text[before.rindex(end) + len(end) :], add_special_tokens=False)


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
    def __init__(self, member, *, policy, **kwargs):
        super().__init__(member, **kwargs)
        self.policy = policy
        self.turns = []
        self._prompt_ids = []
        self._rendered = 0
        engines = member.spec.params.get("engines")
        self._engine = random.randrange(engines) if engines else None

    async def _complete(self, tools, spec, room=None):
        if not spec.train:
            return await super()._complete(tools, spec, room)
        policy, config = self.policy, self.policy.config
        if not self._prompt_ids:
            prompt_ids = policy.render(self.messages, tools)
        else:
            prompt_ids = self._prompt_ids + policy.render(self.messages, tools, start=self._rendered)
        # The context left is measured on the prompt itself: tool outputs added since the last call count too
        room = spec.context - len(prompt_ids)
        if room < 256:
            # Context full: an empty reply, with the context marked full, makes the loop hand in, as on its own check
            self.used_tokens = spec.context
            return {"role": "assistant", "content": ""}
        payload = {
            "model": self.model,
            "prompt": prompt_ids,
            "return_token_ids": True,
            "return_tokens_as_token_ids": True,
            "cache_salt": f"v{policy.model_version.value}",
            "max_tokens": min(spec.max_tokens or room, room),
            "temperature": config.temperature,
            "top_p": config.top_p,
            "top_k": config.top_k,
            "repetition_penalty": 1.0,
            "n": 1,
            "logprobs": policy.sampler_logprobs,
            "stop_token_ids": list(policy.eos_token_ids),
            "seed": random.getrandbits(63),
        }
        if config.min_p is not None:
            payload["min_p"] = config.min_p
        headers = {"X-data-parallel-rank": str(self._engine)} if self._engine is not None else None
        resp = await _post(
            self.http,
            f"{config.vllm_server_base_url.rstrip('/')}/v1/completions",
            json=payload,
            headers=headers,
            timeout=ENGINE_TIMEOUT_S,
        )
        if resp.status_code >= 400:
            raise RuntimeError(f"model call failed ({resp.status_code}): {resp.text[:300]}")
        choice = resp.json()["choices"][0]
        output_ids = choice["token_ids"]
        text = policy.tokenizer.decode(output_ids, skip_special_tokens=True)
        content, calls = parse_qwen_tool_calls(text) if "<tool_call>" in text else (text.strip(), [])
        self.turns.append(
            HarborTurn(
                turn=len(self.turns),
                node_id=f"t{len(self.turns)}",
                finish_reason=choice.get("finish_reason"),
                prompt_token_ids=prompt_ids,
                completion_token_ids=output_ids,
                per_token_logps=choice["logprobs"]["token_logprobs"],
                per_token_top_logps=[
                    {int(token.removeprefix("token_id:")): logprob for token, logprob in top.items()}
                    for top in choice["logprobs"]["top_logprobs"]
                ]
                if policy.sampler_logprobs
                else None,
                text=content,
            )
        )
        self.used_tokens = len(prompt_ids) + len(output_ids)
        end = [] if output_ids[-1:] == [policy.end_of_turn] else [policy.end_of_turn]
        self._prompt_ids = prompt_ids + output_ids + end
        msg = {"role": "assistant", "content": content}
        if calls:
            msg["tool_calls"] = calls
        # The caller appends this reply: everything up to it is now in `_prompt_ids`
        self._rendered = len(self.messages) + 1
        return msg


async def run_team(task_dir, *, policy, model, **kwargs):
    """OpenEnv's `run_team_rollout` with every agent a `TokenTurnsRuntime`, and each trained agent's turns taken from
    its runtime. The capture server sees none of the trained calls, so its sessions are `eval`: an empty one is not a
    failed training capture."""
    runtimes = {}

    def runtime(member, base_url, api_key):
        runtimes[member.name] = TokenTurnsRuntime(
            member, base_url=base_url, api_key=api_key, model=model, policy=policy
        )
        return runtimes[member.name]

    result = await run_team_rollout(task_dir, model=model, purpose="eval", runtime_factory=runtime, **kwargs)
    for member in result.members:
        if member.train:
            turns = runtimes[member.name].turns
            member.rollout_type, member.findings, member.turns, member.n_turns = "train", [], turns, len(turns)
            member.n_trainable_tokens = sum(len(t.completion_token_ids) for t in turns)
            result.rollout_type = "train"
    return result
