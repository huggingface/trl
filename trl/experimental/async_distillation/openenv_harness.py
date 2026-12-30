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

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from accelerate.logging import get_logger
from datasets import Dataset, IterableDataset
from openenv.core.harness import ResourceSessionFactory, TraceEntry, TrainableSession, TrainingTrace
from openenv.core.harness.capture.upstream import training_sampling
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TrainerCallback

from ...trainer.async_grpo_trainer import Rollout, TurnRecord, _chain_to_sequences
from .async_distillation_config import AsyncDistillationConfig
from .async_distillation_trainer import AsyncDistillationTrainer
from .async_rollout_worker import RolloutSample, _AsyncRolloutLoop


if TYPE_CHECKING:
    from peft import PeftConfig


logger = get_logger(__name__)

Message = dict[str, Any]


class CaptureContractError(ValueError):
    """Captured tokens, masks or sampling metadata do not satisfy the training contract."""


class _HarnessRolloutLoop(_AsyncRolloutLoop):
    """`_AsyncRolloutLoop` whose `_generate_and_score` runs an OpenEnv session instead of sampling a single turn.

    Ported from [`~experimental.async_grpo.openenv_harness.HarnessAsyncGRPOTrainer`]'s loop, agent-owned path only. The
    captured turns become training sequences as in [`~trainer.async_grpo_trainer.AsyncGRPOTrainer`], and the row's
    teacher scores each sequence in one call.
    """

    # An unscorable rollout yields no sample.
    _EMPTY_ROLLOUT = Rollout([], [], [])

    def __init__(
        self,
        *,
        harness_session_factory: Callable[..., ResourceSessionFactory]
        | dict[str, Callable[..., ResourceSessionFactory]],
        max_session_failures_per_slot: int = 10,
        max_session_backoff_s: float = 16,
        **loop_kwargs,
    ):
        super().__init__(**loop_kwargs)
        if self.top_p < 1.0 or self.top_k > 0:
            raise ValueError(
                "`top_p < 1.0` or `top_k > 0` is not supported: OpenEnv captures an agent-owned loop for training only "
                "when it samples the full vocabulary."
            )
        sampling_kwargs = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            # Explicit: vLLM fills an omitted penalty from the model's generation config (1.05 for
            # Qwen2.5-Instruct), and the trainer's log-probs carry none
            "repetition_penalty": 1.0,
        }
        sampling_kwargs = {key: value for key, value in sampling_kwargs.items() if value is not None}
        sampling = training_sampling(sampling_kwargs)
        # With a dictionary, each row's `environment` field selects its factory
        self._factories = None
        if isinstance(harness_session_factory, dict):
            self._factories = {name: factory(sampling=sampling) for name, factory in harness_session_factory.items()}
        else:
            self._factory = harness_session_factory(sampling=sampling)

        self._session_pool = ThreadPoolExecutor(
            max_workers=max(1, self.max_concurrent_rollouts),
            thread_name_prefix="harness-session",
        )
        self._live_sessions: dict = {}
        self._max_session_failures_per_slot = max_session_failures_per_slot
        self._max_session_backoff_s = max_session_backoff_s
        self._consecutive_session_failures = 0

    async def _generate_and_score(self, prompt_id: int, row: dict[str, Any]) -> list[RolloutSample]:
        model_version = self.model_version
        t_dispatch = time.monotonic()
        # Resolved before the session starts, so a misconfigured row fails before it pays for an agent episode
        teacher_id, teacher_server_url = self._resolve_teacher_server_url(row)
        if self._factories is None:
            factory = self._factory
        elif row.get("environment") in self._factories:
            factory = self._factories[row["environment"]]
        else:
            raise ValueError(
                f"Example has `environment={row.get('environment')!r}`, which is not among the factories passed to "
                f"`harness_session_factory`. Expected one of: {list(self._factories)}."
            )
        # OpenEnv sessions are synchronous; metrics stay on the event loop.
        loop = asyncio.get_running_loop()
        result, metrics = await loop.run_in_executor(self._session_pool, self._run_session, factory, row, prompt_id)
        if result is not self._EMPTY_ROLLOUT:
            self._consecutive_session_failures = 0
        elif not self._stop_event.is_set():
            # A persistent failure (harness server down, broken sandbox) would otherwise spin without producing samples
            self._consecutive_session_failures += 1
            if (
                self._consecutive_session_failures
                >= self._max_session_failures_per_slot * self.max_concurrent_rollouts
            ):
                raise RuntimeError(
                    f"{self._consecutive_session_failures} harness sessions in a row were unscorable; see the "
                    "warnings above for their errors."
                )
            backoff = min(2 ** (self._consecutive_session_failures - 1), self._max_session_backoff_s)
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=backoff)
            except TimeoutError:
                pass
        if result is self._EMPTY_ROLLOUT:
            return []

        sequences, drifts = await asyncio.to_thread(_chain_to_sequences, result)
        samples = []
        score_s = 0.0
        for sequence in sequences:
            # Positions before the first trained token are context only, so the teacher scores from there on
            start = int(sequence.completion_mask.argmax())
            prompt_ids, completion_ids = sequence.input_ids[:start].tolist(), sequence.input_ids[start:].tolist()
            # Scoring sends the whole sequence and asks for one throwaway token. A teacher without room for that
            # rejects the request with a 400 that `_retry` retries for minutes before surfacing it without the cause.
            sequence_length = len(prompt_ids) + len(completion_ids)
            max_model_len = self.teacher_max_model_lens[teacher_id]
            if max_model_len is not None and sequence_length >= max_model_len:
                raise ValueError(
                    f"Teacher {teacher_id!r} at {teacher_server_url} has `max_model_len={max_model_len}`, too short to "
                    f"score a {sequence_length}-token sequence (scoring needs one position past it). Serve every "
                    "teacher with a `--max-model-len` larger than the student's."
                )
            t_score = time.monotonic()
            teacher_topk_ids, teacher_topk_logprobs = await self._score_with_teacher(
                prompt_ids, completion_ids, teacher_server_url, self.teacher_model_names[teacher_id]
            )
            score_s += time.monotonic() - t_score

            input_ids = sequence.input_ids
            full_teacher_ids = np.full((len(input_ids), self.teacher_top_k + 1), -1, dtype=np.int64)
            full_teacher_logprobs = np.full((len(input_ids), self.teacher_top_k + 1), -np.inf, dtype=np.float32)
            for i, (cand_ids, cand_lps) in enumerate(zip(teacher_topk_ids, teacher_topk_logprobs, strict=True)):
                full_teacher_ids[len(prompt_ids) + i, : len(cand_ids)] = cand_ids
                full_teacher_logprobs[len(prompt_ids) + i, : len(cand_lps)] = cand_lps
            samples.append(
                RolloutSample(
                    prompt=row["prompt"],
                    completion=result.completion,
                    input_ids=input_ids,
                    completion_mask=sequence.completion_mask,
                    teacher_topk_ids=full_teacher_ids,
                    teacher_topk_logprobs=full_teacher_logprobs,
                    model_version=model_version,
                    teacher_id=teacher_id,
                    prompt_id=prompt_id,
                    metrics={},
                )
            )

        turns = len(result.turns)
        self._rates["rollout/samples_per_rollout"][0] += len(sequences)
        self._rates["rollout/samples_per_rollout"][1] += 1
        self._rates["rollout/turns_mean"][0] += turns
        self._rates["rollout/turns_mean"][1] += 1
        if turns > 1:
            self._rates["rollout/fork_frac"][0] += len(drifts)
            self._rates["rollout/fork_frac"][1] += turns - 1
            self._rates["rollout/drift_tokens_mean"][0] += sum(drifts)
            self._rates["rollout/drift_tokens_mean"][1] += turns - 1
        self._rates["rollout/timed_out_frac"][0] += metrics["timed_out"]
        self._rates["rollout/timed_out_frac"][1] += 1
        correctness = metrics["correctness"]
        if correctness is not None:
            # Logged only: the loss is the divergence to the teacher
            self._rates["rollout/correctness_mean"][0] += correctness
            self._rates["rollout/correctness_mean"][1] += 1
            if len(self.teacher_server_urls) > 1:
                self._rates[f"teacher/{teacher_id}/correctness_mean"][0] += correctness
                self._rates[f"teacher/{teacher_id}/correctness_mean"][1] += 1
        self._push_metrics(
            {"rollout/turns_max": float(turns), "rollout/drift_tokens_max": float(max(drifts, default=0))}
        )
        self._push_rollout_metrics(
            completion_ids=result.completion_ids,
            teacher_id=teacher_id,
            score_s=score_s,
            duration_s=time.monotonic() - t_dispatch,
        )
        return samples

    async def _run_loops(self, stop_event) -> None:
        async def _close_live_sessions_on_stop() -> None:
            await stop_event.wait()

            def _close(session):
                if self._live_sessions.pop(session, False):
                    try:
                        session.close()
                    except Exception:
                        logger.warning("closing in-flight harness session on stop failed", exc_info=True)

            await asyncio.gather(*(asyncio.to_thread(_close, session) for session in list(self._live_sessions)))

        close_task = asyncio.create_task(_close_live_sessions_on_stop())
        try:
            await super()._run_loops(stop_event)
        finally:
            # Unblock other sessions before joining their threads, including on capture errors.
            stop_event.set()
            try:
                await close_task
            finally:
                await asyncio.to_thread(self._session_pool.shutdown, wait=True)

    def _run_session(self, factory: ResourceSessionFactory, row: dict[str, Any], prompt_id: int):
        """Return a rollout and its metrics from a pool thread.

        Session failures and rejected captures of failed agents are unscorable. Other invalid training captures stop
        the worker.
        """
        rollout_id = uuid.uuid4().hex
        if self.lora_name is not None:
            # The agent sends the factory's model name on every call, and in vLLM's API an adapter is a model name:
            # point each new session at the policy version published now.
            factory.model = self._request_model
        try:
            session = factory.create(row["prompt"], seed=prompt_id, episode_id=rollout_id)
        except Exception:
            logger.warning("harness session create failed; scoring rollout as unscorable", exc_info=True)
            return self._EMPTY_ROLLOUT, None
        self._live_sessions[session] = True
        timed_out = False
        try:
            if self._stop_event.is_set():
                return self._EMPTY_ROLLOUT, None
            if not isinstance(session, TrainableSession):
                raise CaptureContractError("loop-owning training requires OpenEnv `fetch_training_trace()`")
            loop_session = cast(TrainableSession, session)
            exit_code = 0
            try:
                exit_code = loop_session.wait_for_completion()
            except TimeoutError:
                logger.warning("harness agent timed out; training captured turns, `timed_out` flagged")
                timed_out = True
            try:
                captured = loop_session.fetch_training_trace()
                turns = _turns_from_training_trace(captured)
                entries = captured.to_trace_entries()
            except (ValueError, TypeError, KeyError) as exc:
                # A session that exited non-zero already reported a failed rollout, whose capture may be
                # untrainable (e.g., fatal validation findings). Drop it like a transport failure; a malformed
                # capture from a successful rollout still stops the worker.
                if exit_code != 0:
                    logger.warning("capture of failed rollout (exit code %s) rejected: %s", exit_code, exc)
                    return self._EMPTY_ROLLOUT, None
                raise CaptureContractError(str(exc)) from exc
            completion = _messages_from_trace(entries)
            verify = session.verify(completion)
            env_reward = float(verify.env_reward) if verify.env_reward is not None else None
            completion_ids = [tid for turn in turns for tid in turn.output_ids]
            metrics = dict(correctness=env_reward, timed_out=timed_out)
            return Rollout(completion, completion_ids, turns, rollout_id=rollout_id), metrics
        except CaptureContractError:
            raise
        except Exception:
            if not self._stop_event.is_set():  # in-flight sessions are closed on stop, so their failure is expected
                logger.warning("harness rollout failed; scoring as unscorable", exc_info=True)
            return self._EMPTY_ROLLOUT, None
        finally:
            if self._live_sessions.pop(session, False):
                try:
                    session.close()
                except Exception:
                    logger.warning("harness session close failed", exc_info=True)


def _turns_from_training_trace(trace: TrainingTrace) -> list[TurnRecord]:
    """Map OpenEnv's validated full masks to TRL's completion masks."""
    return [
        TurnRecord(
            list(turn.prompt_token_ids),
            list(turn.completion_token_ids),
            list(turn.per_token_logps),
            list(turn.loss_mask[len(turn.prompt_token_ids) :]),
        )
        for turn in trace.turns
    ]


def _messages_from_trace(entries: list[TraceEntry]) -> list[Message]:
    """Return the last selected request's messages followed by its assistant reply."""
    if not entries:
        return []
    last = entries[-1]
    choices = (last.get("response") or {}).get("choices") or []
    content = choices[0]["message"].get("content", "") if choices else ""
    return list(last["request"].get("messages") or []) + [{"role": "assistant", "content": content}]


class HarnessAsyncDistillationTrainer(AsyncDistillationTrainer):
    """
    [`experimental.async_distillation.AsyncDistillationTrainer`] whose rollouts are OpenEnv harness sessions, for
    example an agent served by Harbor that runs its own loop.

    Each dataset row creates a session from the factory and lets it run to completion: the agent samples from the
    student's vLLM server through OpenEnv's capture proxy, and TRL reads back the `TrainingTrace` the session captured.
    The captured turns become training sequences as in [`AsyncGRPOTrainer`]: a turn whose prompt extends the tokens
    held so far joins the current sequence, and any other turn (a rewritten or compacted history) starts a new one. The
    row's teacher (`teacher_id`, see `AsyncDistillationConfig.teacher_server_urls`) scores each sequence in one call,
    and the loss covers the tokens the capture marks trainable: the student's own completions, not the tool results.
    The session's verifier reward is logged as `rollout/correctness_mean`, not trained on. A failed session yields no
    sample, and the next one waits first, doubling the wait up to 16 seconds. After 10 × `max_concurrent_rollouts`
    unscorable sessions in a row, across all rollout slots, training stops with an error.

    The agent samples the full vocabulary (`top_p=1.0`, `top_k=0`, no `min_p`) with `repetition_penalty=1.0`, the only
    policy OpenEnv captures for training. Other `top_p`, `top_k` or `min_p` values raise an error, and
    `repetition_penalty` is set to 1.0 whatever the config says. `max_completion_length` and `chat_template_kwargs` are
    not used: the agent decides how long it generates and renders its own prompts. Set `max_steps`: the step count
    derived from `num_train_epochs` assumes several samples per micro-batch, while an agent episode can fill most of a
    `token_budget` row, so that run stops well short of an epoch. `max_steps` also sets the length of the learning rate
    decay.

    Args:
        model (`str` or [`~transformers.PreTrainedModel`]):
            Student model to be trained, as in [`experimental.async_distillation.AsyncDistillationTrainer`].
        harness_session_factory (`Callable[..., ResourceSessionFactory]` or `dict[str, Callable[..., ResourceSessionFactory]]`):
            Callable returning an OpenEnv `ResourceSessionFactory` whose sessions are `TrainableSession`s, for example
            `functools.partial(HarborSessionFactory, server_url, ...)`. It is called with `sampling=` built from the
            config's sampling parameters, so the agent samples with the student's training policy. It is called in the
            rollout process, so it must be picklable: a module-level function, a `functools.partial` or a callable
            class instance, not a lambda. With a dictionary, each row's `environment` field selects its factory by
            name, for example one server per domain.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset of tasks. Each row's `prompt` is passed to the factory's `create` to start a session on its task.
            With several teachers, each row selects one with its `teacher_id` field.
        args ([`experimental.async_distillation.AsyncDistillationConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        processing_class ([`~transformers.PreTrainedTokenizerBase`], *optional*):
            Processing class used to process the data, as in
            [`experimental.async_distillation.AsyncDistillationTrainer`].
        callbacks (list of [`~transformers.TrainerCallback`], *optional*):
            List of callbacks to customize the training loop.
        optimizers (`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use.
        peft_config ([`~peft.PeftConfig`], *optional*):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
    """

    _loop_cls = _HarnessRolloutLoop

    def __init__(
        self,
        model: str | PreTrainedModel,
        harness_session_factory: Callable[..., ResourceSessionFactory]
        | dict[str, Callable[..., ResourceSessionFactory]],
        train_dataset: Dataset | IterableDataset,
        args: AsyncDistillationConfig | None = None,
        processing_class: PreTrainedTokenizerBase | None = None,
        *,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple = (None, None),
        peft_config: PeftConfig | None = None,
    ):
        self._rollout_loop_kwargs = {"harness_session_factory": harness_session_factory}
        super().__init__(
            model=model,
            args=args,
            train_dataset=train_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
            peft_config=peft_config,
        )
