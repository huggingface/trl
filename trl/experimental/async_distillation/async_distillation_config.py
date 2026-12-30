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

import math
from dataclasses import dataclass, field
from typing import Any

from ...trainer.base_config import _BaseConfig


@dataclass
class AsyncDistillationConfig(_BaseConfig):
    r"""
    Configuration class for the [`experimental.async_distillation.AsyncDistillationTrainer`].

    This class includes only the parameters that are specific to asynchronous on-policy distillation. For a full list
    of training arguments, please refer to the [`~transformers.TrainingArguments`] documentation. Note that default
    values in this class may differ from those in [`~transformers.TrainingArguments`]. Its structure mirrors
    [`AsyncGRPOConfig`] (async pipeline, vLLM server, logging fields are the same), with GRPO's clipping/group fields
    replaced by the teacher-distillation loss fields below.

    Parameters:
        > Parameters that control the model

        model_init_kwargs (`dict[str, Any]` or `str`, *optional*):
            Keyword arguments for [`~transformers.AutoModelForCausalLM.from_pretrained`], used when instantiating the
            student model from a path. The `revision` value is also used when loading the processing class.
        dtype (`str`, *optional*, defaults to `"float32"`):
            Data type to load the student model under, one of `"auto"`, `"bfloat16"`, `"float16"` or `"float32"`. It
            defaults to `"float32"` because the training-inference mismatch the async trainers are measured against
            ([Defeating the Training-Inference Mismatch via FP16](https://huggingface.co/papers/2510.26788)) is
            sensitive to the trainer's own precision. Closing that gap end to end also requires serving the student's
            vLLM server in the same dtype (`vllm serve --dtype`). A `dtype` in `model_init_kwargs` takes precedence.
            Teacher servers are unaffected: they are never updated.

            This only sets the dtype the weights are loaded in. Under FSDP with mixed precision (`bf16=True` is the
            default), accelerate upcasts every trainable parameter to fp32 before sharding, so the master weights and
            the optimizer state are fp32 whatever `dtype` says, while the forward and backward run in bf16 or fp16.
            Checkpoints are then written in that mixed-precision dtype, not in fp32. Without FSDP nothing upcasts:
            `dtype="bfloat16"` with `bf16=True` keeps bf16 weights and optimizer states, which is pure bf16 training.
        trust_remote_code (`bool`, *optional*, defaults to `False`):
            Whether to allow loading models and tokenizers that ship custom Python code from the Hub. Forwarded to
            [`~transformers.AutoModelForCausalLM.from_pretrained`] and [`~transformers.AutoTokenizer.from_pretrained`].
        router_aux_loss_coef (`float`, *optional*):
            Coefficient of the load-balancing auxiliary loss for Mixture-of-Experts (MoE) models, added to the training
            loss with this weight. When not set, the value declared by the model config is used. Set to `0.0` to
            disable it. Fails when used with a non-MoE model.

        > Parameters that control generation

        max_completion_length (`int`, *optional*, defaults to `2048`):
            Maximum number of tokens to generate per completion.
        temperature (`float`, *optional*, defaults to `1.0`):
            Temperature for sampling the student's on-policy completions.
        top_p (`float`, *optional*, defaults to `1.0`):
            Top-p (nucleus) sampling parameter for on-policy generation.
        top_k (`int`, *optional*, defaults to `0`):
            Top-k sampling parameter for on-policy generation. `0` disables top-k filtering.
        min_p (`float`, *optional*):
            Minimum token probability, which will be scaled by the probability of the most likely token. It must be a
            value between `0.0` and `1.0`. Typical values are in the `0.01-0.2` range.
        repetition_penalty (`float`, *optional*, defaults to `1.0`):
            Float that penalizes new tokens based on whether they appear in the prompt and the generated text so far.
            Values > `1.0` encourage the model to use new tokens, while values < `1.0` encourage the model to repeat
            tokens.
        chat_template_kwargs (`dict[str, Any]`, *optional*):
            Additional keyword arguments to pass to the `apply_chat_template` function when generating completions.

        > Parameters that control the vLLM servers

        vllm_server_base_url (`str`, *optional*, defaults to `"http://localhost:8000"`):
            Base URL of the student's vLLM server, used both for generation and for streaming weight updates.
        vllm_server_timeout (`float`, *optional*, defaults to `1800.0`):
            Timeout in seconds for calls to the vLLM servers: waiting for the student's server to be ready at startup,
            each generation or scoring request, and each weight-sync call. Waiting for the server and weight-sync calls
            raise when it runs out; a generation or scoring request that times out is retried.
        teacher_server_urls (`dict[str, str]`, *optional*, defaults to `{"default": "http://localhost:8001"}`):
            Teacher vLLM server(s), each started with `vllm serve <teacher-model> --logprobs-mode processed_logprobs`.
            Every teacher is static: this trainer never streams weight updates to any of them, so a teacher needs
            neither `VLLM_SERVER_DEV_MODE` nor a weight-transfer backend, only that flag, which makes its scoring exact
            (see `teacher_temperature` and `teacher_top_k`). With `distillation_method="token"`, every teacher must
            share the student's tokenizer: completions are sent as raw token ids, and the ids a teacher reports back
            are used directly to index the student's own vocabulary in `compute_loss`. A teacher with a different
            vocabulary trains against the wrong tokens, silently if its vocabulary is no larger than the student's. Use
            `distillation_method="csd"` and `teacher_tokenizers` for cross-tokenizer teachers. Scoring is a
            teacher-forced request against the student's own completion tokens (`max_tokens=1`,
            `prompt_logprobs=teacher_top_k`, `temperature=teacher_temperature`), the same request
            [`~trl.generation.vllm_client.VLLMClient.get_sequence_logprobs`] issues for the synchronous server-teacher
            trainers. Because of that throwaway token, a teacher needs a `--max-model-len` larger than the student's,
            or the longest completions cannot be scored. A single entry scores every sample (plain single-teacher
            on-policy distillation, the default). Multiple entries enable MOPD (multi-teacher on-policy distillation,
            see [MOPD](https://huggingface.co/papers/2606.30406)): each training row's `teacher_id` column selects
            which entry scores it, e.g., `{"math": "http://localhost:8002", "code": "http://localhost:8003"}` with a
            `teacher_id` of `"math"` or `"code"` per row.

        > Parameters that control the distillation loss

        distillation_method (`str`, *optional*, defaults to `"token"`):
            `"token"` compares shared-tokenizer distributions. `"csd"` uses Common-Support Distillation for teachers
            with different tokenizers. CSD retains common events and REST at every `beta`, scores observed prefixes for
            tokenization mismatches, and normalizes by valid chunks across the optimizer step. It optimizes KD on
            student rollouts without adding CE on the student's own answers.
        teacher_tokenizers (`dict[str, str]`, *optional*):
            Tokenizer name or local path for every `teacher_server_urls` key. Required for CSD and loaded in the CPU
            worker. Each teacher uses its own chat template and token IDs. CSD currently requires fast BPE tokenizers
            with ByteLevel decoders, as in the NeMo implementation. Tokenizers must match the served model revisions;
            use local snapshot paths to pin them.
        teacher_chat_template_kwargs (`dict[str, dict[str, Any]]`, *optional*):
            CSD chat template arguments by teacher ID. Each entry replaces `chat_template_kwargs` for that teacher.
            Omitted teachers inherit the student's arguments.
        csd_mismatch_weight (`float`, *optional*, defaults to `5.0`):
            Relative weight of a chunk spanning multiple tokens on either side, following NeMo CSD's
            `csd_mismatch_loss_beta`. Only used with `distillation_method="csd"`.
        beta (`float` or `dict[str, float]`, *optional*, defaults to `0.0`):
            Interpolation coefficient for the generalized Jensen-Shannon Divergence, shared by every teacher or given
            per teacher as a mapping with exactly the keys of `teacher_server_urls`, e.g., `{"math": 1.0, "code": 0.0}`
            for reverse KL on math and forward KL on code (see [Which Tokens, in What Order, and How
            Fast?](https://huggingface.co/papers/2611.23397)). `0.0` is forward KL (mean-seeking), `1.0` is reverse KL
            (mode-seeking), and values in between interpolate, following the same generalized-JSD formulation
            [`DistillationTrainer`] computes internally. The support the divergence is computed over differs by regime,
            mirroring [`~trl.experimental.server_distillation.ServerDistillationTrainer`]: at `beta=0.0`, the full
            `teacher_top_k`-wide teacher-reported support (plus tail bucket) is used, since forward KL's weighting is
            exactly what that support provides. At `beta != 0.0`, the support is narrowed to just two candidates — the
            teacher's own top-1 token and the completion's actual/realized token — since those are the only two token
            identities the wire protocol guarantees a teacher logprob for without transmitting a wider (or full)
            vocabulary; anything wider would only be a probabilistic approximation of covering the student's own likely
            tokens, not a guarantee. CSD uses the selected common events and the remaining probability mass (REST) at
            every `beta`.
        teacher_temperature (`float`, *optional*, defaults to `1.0`):
            Softmax temperature of the divergence, applied to *both* sides: sent to the teacher so vLLM computes its
            logprobs at this temperature server-side (exact, not a client-side rescaling), and applied to the student's
            own logits in `compute_loss`, mirroring
            [`~trl.experimental.server_distillation.ServerDistillationTrainer`]'s single `temperature`. Unrelated to
            `temperature`, which only controls how the student samples its completions. The teacher's server must run
            with `--logprobs-mode processed_logprobs` for this to reach its returned logprobs at all; without it the
            teacher silently reports raw logprobs and this setting only affects the student's side.
        teacher_top_k (`int`, *optional*, defaults to `8`):
            Number of per-position candidate tokens requested from the teacher via `prompt_logprobs`. vLLM also returns
            the realized token when it falls outside the top-k. In CSD, that token replaces the lowest-ranked candidate
            before mapping the teacher's support to student events. Both models compute probabilities over their full
            vocabularies before selecting events. `8` is a light default for smoke testing; production
            on-policy-distillation setups in adjacent RL frameworks use a sparse teacher support in roughly the same
            range (miles defaults to `16`, EasyOPD to `64`), so raising this towards `16`–`64` is reasonable once
            training for real. Anything above `20` requires the teacher's server to have been started with
            `--max-logprobs teacher_top_k`. Avoid `-1`: on vLLM 0.34 and later, it makes the extensible KV cache
            reserve memory for full-vocabulary prompt logprobs.
        add_tail_bucket (`bool`, *optional*, defaults to `True`):
            Whether to append a tail bucket representing the remaining probability mass outside `teacher_top_k`, to
            avoid a trivially small divergence when `teacher_top_k` is small.
        token_budget (`int`, *optional*):
            Maximum number of real tokens packed into a single row (one DP rank's forward). A `TokenBudgetBatcher`
            forms Σ Lᵢ²-balanced micro-batches whose rows each stay within this budget, bounding peak memory
            independently of the sample count (the number of samples per row becomes dynamic). If `None` (default), it
            is set to the student vLLM server's `max_model_len` (queried at train start) — the cap on prompt +
            completion length — so no rollout sample can ever exceed the budget. A sample longer than `token_budget`
            fits in no row and is dropped with a warning, counted as `batch/dropped_oversize_count`.

        > Parameters that control the async rollout pipeline

        max_concurrent_rollouts (`int`, *optional*, defaults to `512`):
            Maximum number of rollouts in flight against the student's and teachers' vLLM servers at once, generating
            or being scored.
        max_staleness (`int`, *optional*, defaults to `4`):
            Maximum number of weight update steps a rollout sample can lag behind the current model version before
            being dropped. Generation is held to it: a rollout starts only while the tokens queued and in flight fit in
            what the trainer consumes in `max(max_staleness - 1, 1)` steps.
        weight_sync_steps (`int`, *optional*, defaults to `1`):
            Number of training steps between weight synchronizations to the student's vLLM server.
        rollout_worker_timeout (`float`, *optional*, defaults to `300.0`):
            Seconds since the rollout worker's last heartbeat after which the trainer treats it as hung and aborts.

        > Parameters that control the logging

        log_completions (`bool`, *optional*, defaults to `False`):
            Whether to log a sample of (prompt, completion) pairs every `log_completions_steps` samples scored.
        log_completions_steps (`int`, *optional*, defaults to `100`):
            Number of scored samples between logging completions. Only used if `log_completions` is `True`. Counted in
            samples the rollout worker has scored, not optimizer steps: the worker runs in a separate process from the
            trainer and has no visibility into `self.state.global_step`.
        num_completions_to_print (`int`, *optional*):
            Number of completions to print with `rich`. If `None`, all completions are logged.

    > [!NOTE]
    > These parameters have default values different from [`~transformers.TrainingArguments`]:
    > - `logging_steps`: Defaults to `1` instead of `500`.
    > - `gradient_checkpointing`: Defaults to `True` instead of `False`.
    > - `bf16`: Defaults to `True` if `fp16` is not set, instead of `False`.
    > - `learning_rate`: Defaults to `1e-6` instead of `5e-5`.
    > - `ignore_data_skip`: Defaults to `True` instead of `False`; the base Trainer's skip-and-replay loop does not apply to the async rollout queue.
    """

    _VALID_DICT_FIELDS = _BaseConfig._VALID_DICT_FIELDS + [
        "model_init_kwargs",
        "teacher_server_urls",
        "teacher_tokenizers",
        "teacher_chat_template_kwargs",
        "beta",
        "chat_template_kwargs",
    ]

    distillation_method: str = field(
        default="token",
        metadata={
            "help": "Distillation objective: 'token' for shared tokenizers, or 'csd' for common-support chunks."
        },
    )
    teacher_tokenizers: dict[str, str] | None = field(
        default=None,
        metadata={"help": "Tokenizer name or local path for every teacher_server_urls key. Required for CSD."},
    )
    teacher_chat_template_kwargs: dict[str, dict[str, Any]] | None = field(
        default=None,
        metadata={"help": "Replacement chat template arguments by CSD teacher ID."},
    )
    csd_mismatch_weight: float = field(
        default=5.0,
        metadata={"help": "CSD loss weight for chunks spanning multiple student or teacher tokens."},
    )

    # Parameters that control the model
    model_init_kwargs: dict[str, Any] | str | None = field(
        default=None,
        metadata={
            "help": "Keyword arguments for `transformers.AutoModelForCausalLM.from_pretrained`, used when "
            "instantiating the student model from a path. The `revision` value is also used when loading the "
            "processing class."
        },
    )
    dtype: str = field(
        default="float32",
        metadata={
            "help": "Dtype to load the student model under. Defaults to 'float32', the precision the "
            "training-inference mismatch results the async trainers are measured against were obtained at. Under FSDP "
            "with mixed precision the master weights and optimizer state are fp32 regardless (accelerate upcasts "
            "before sharding) and checkpoints are written in the bf16/fp16 compute dtype. A `dtype` in "
            "`model_init_kwargs` takes precedence.",
            "choices": ["auto", "bfloat16", "float16", "float32"],
        },
    )
    ignore_data_skip: bool = field(
        default=True,
        metadata={
            "help": "Always `True` for AsyncDistillation; the base Trainer's skip-and-replay loop does not apply to a "
            "live rollout queue."
        },
    )
    trust_remote_code: bool = field(
        default=False,
        metadata={
            "help": "Whether to allow loading models and tokenizers that ship custom Python code from the Hub. "
            "Forwarded to `AutoModelForCausalLM.from_pretrained` and `AutoTokenizer.from_pretrained`."
        },
    )
    router_aux_loss_coef: float | None = field(
        default=None,
        metadata={
            "help": "Coefficient of the load-balancing auxiliary loss for Mixture-of-Experts (MoE) models, added to "
            "the training loss with this weight. When not set, the value declared by the model config is used. Set "
            "to `0.0` to disable it. Fails when used with a non-MoE model."
        },
    )

    # Parameters whose default values are overridden from TrainingArguments
    learning_rate: float = field(
        default=1e-6,
        metadata={"help": "The initial learning rate for AdamW."},
    )
    logging_steps: float = field(
        default=1,
        metadata={
            "help": "Log every X update steps. Should be an integer or a float in range `[0,1)`. If smaller than 1, "
            "will be interpreted as ratio of total training steps."
        },
    )

    # Parameters that control generation
    max_completion_length: int = field(
        default=2048,
        metadata={"help": "Maximum number of tokens to generate per completion."},
    )
    temperature: float = field(
        default=1.0,
        metadata={"help": "Temperature for sampling the student's on-policy completions."},
    )
    top_p: float = field(
        default=1.0,
        metadata={"help": "Top-p (nucleus) sampling parameter for on-policy generation."},
    )
    top_k: int = field(
        default=0,
        metadata={"help": "Top-k sampling parameter for on-policy generation. 0 disables top-k filtering."},
    )
    min_p: float | None = field(
        default=None,
        metadata={
            "help": "Minimum token probability, which will be scaled by the probability of the most likely token. It "
            "must be a value between 0.0 and 1.0. Typical values are in the 0.01-0.2 range."
        },
    )
    repetition_penalty: float = field(
        default=1.0,
        metadata={
            "help": "Float that penalizes new tokens based on whether they appear in the prompt and the generated "
            "text so far. Values > 1.0 encourage the model to use new tokens, while values < 1.0 encourage the model "
            "to repeat tokens."
        },
    )
    chat_template_kwargs: dict | str | None = field(
        default=None,
        metadata={
            "help": "Additional keyword arguments to pass to the `apply_chat_template` function when generating "
            "completions."
        },
    )

    # Parameters that control the vLLM servers
    vllm_server_base_url: str = field(
        default="http://localhost:8000",
        metadata={"help": "Base URL of the student's vLLM server (e.g., 'http://localhost:8000')."},
    )
    vllm_server_timeout: float = field(
        default=1800.0,
        metadata={
            "help": "Timeout in seconds for calls to the vLLM servers: waiting for the student's server to be ready "
            "at startup, each generation or scoring request, and each weight-sync call. Waiting for the server and "
            "weight-sync calls raise when it runs out; a generation or scoring request that times out is retried."
        },
    )
    teacher_server_urls: dict[str, str] | str | None = field(
        default=None,
        metadata={
            "help": "Teacher vLLM server(s), each started with `vllm serve <model> --logprobs-mode "
            "processed_logprobs`; every teacher is static, no weights are ever streamed to any of "
            "them. Defaults to a single teacher at 'http://localhost:8001'. A single entry scores every sample "
            "(plain single-teacher on-policy distillation). Multiple entries enable MOPD: each row's `teacher_id` "
            "column selects which entry scores it."
        },
    )

    # Parameters that control the distillation loss
    beta: float | str | dict[str, float] | None = field(
        default=0.0,
        metadata={
            "help": "Interpolation coefficient for the generalized JSD. At beta=0.0 (forward KL), the divergence is "
            "computed over the full teacher_top_k-wide teacher-reported support (plus tail bucket). At beta != 0.0, "
            "the support narrows to two candidates only (the teacher's own top-1 token and the completion's "
            "actual/realized token), mirroring ServerDistillationTrainer's own beta>0 path, since those are the "
            "only two token identities the wire protocol guarantees a teacher logprob for. Pass a mapping keyed like "
            "`teacher_server_urls` to choose the divergence per teacher. CSD uses the same common support at every "
            "beta."
        },
    )
    teacher_temperature: float = field(
        default=1.0,
        metadata={
            "help": "Softmax temperature of the divergence, applied to both the teacher's returned logprobs "
            "(server-side) and the student's own logits. Unrelated to `temperature`, which controls sampling."
        },
    )
    teacher_top_k: int = field(
        default=8,
        metadata={
            "help": "Number of per-position candidate tokens requested from the teacher's `prompt_logprobs`, used "
            "to approximate its distribution without transmitting the full vocabulary over HTTP. Above 20, the "
            "teacher's server must have been started with `--max-logprobs teacher_top_k`."
        },
    )
    add_tail_bucket: bool = field(
        default=True,
        metadata={
            "help": "Whether to append a tail bucket representing the remaining probability mass outside "
            "`teacher_top_k`, to avoid a trivially small divergence when `teacher_top_k` is small."
        },
    )
    token_budget: int | None = field(
        default=None,
        metadata={
            "help": "Maximum number of real tokens packed into a single row (one DP rank's forward). A "
            "`TokenBudgetBatcher` forms Σ Lᵢ²-balanced micro-batches whose rows each stay within this budget. If "
            "None (default), it is set to the student vLLM server's `max_model_len`. A sample longer than "
            "token_budget fits in no row and is dropped with a warning."
        },
    )

    # Parameters that control the async rollout pipeline
    max_concurrent_rollouts: int = field(
        default=512,
        metadata={
            "help": "Maximum number of rollouts in flight against the student's and teachers' vLLM servers at once, "
            "generating or being scored."
        },
    )
    max_staleness: int = field(
        default=4,
        metadata={
            "help": "Maximum number of weight update steps a rollout sample can lag behind the current model "
            "version before being dropped. Generation is held to it: a rollout starts only while the tokens queued "
            "and in flight fit in what the trainer consumes in `max(max_staleness - 1, 1)` steps."
        },
    )
    weight_sync_steps: int = field(
        default=1,
        metadata={"help": "Number of training steps between weight synchronizations to the student's vLLM server."},
    )
    rollout_worker_timeout: float = field(
        default=300.0,
        metadata={
            "help": "Seconds since the rollout worker's last heartbeat after which the trainer treats it as hung "
            "and aborts."
        },
    )

    # Parameters that control the logging
    log_completions: bool = field(
        default=False,
        metadata={
            "help": "Whether to log a sample of (prompt, completion) pairs every `log_completions_steps` samples scored."
        },
    )
    log_completions_steps: int = field(
        default=100,
        metadata={"help": "Number of scored samples between logging completions."},
    )
    num_completions_to_print: int | None = field(
        default=None,
        metadata={"help": "Number of completions to print with `rich`. If `None`, all completions are logged."},
    )

    def __post_init__(self):
        super().__post_init__()

        if isinstance(self.beta, str):
            self.beta = float(self.beta)
        betas = self.beta.values() if isinstance(self.beta, dict) else [self.beta]
        if any(not 0.0 <= beta <= 1.0 for beta in betas):
            raise ValueError(f"`beta` must be in [0.0, 1.0], got {self.beta}.")

        if self.parallelism_config is not None and (
            self.parallelism_config.cp_enabled or self.parallelism_config.sp_enabled
        ):
            raise ValueError(
                "`AsyncDistillationTrainer` does not support sequence-dim parallelism "
                "(`parallelism_config.cp_size > 1` or `parallelism_config.sp_size > 1`) yet. Distillation builds "
                "model inputs after generation inside the trainer, so Transformers' context-parallel / Ulysses "
                "sequence-parallel input sharding cannot be applied to the raw generation batch. Set both `cp_size=1` "
                "and `sp_size=1`, or disable `parallelism_config`."
            )

        if self.teacher_server_urls is None:
            self.teacher_server_urls = {"default": "http://localhost:8001"}
        if not self.teacher_server_urls:
            raise ValueError("`teacher_server_urls` must have at least one entry.")
        if isinstance(self.beta, dict) and self.beta.keys() != self.teacher_server_urls.keys():
            raise ValueError("`beta` must have exactly the same keys as `teacher_server_urls`.")

        if self.distillation_method not in ("token", "csd"):
            raise ValueError("`distillation_method` must be `'token'` or `'csd'`.")
        if self.distillation_method == "csd":
            if self.teacher_tokenizers is None or self.teacher_tokenizers.keys() != self.teacher_server_urls.keys():
                raise ValueError(
                    "CSD requires `teacher_tokenizers` with exactly the same keys as `teacher_server_urls`."
                )
            if (
                self.teacher_chat_template_kwargs
                and not self.teacher_chat_template_kwargs.keys() <= self.teacher_server_urls.keys()
            ):
                raise ValueError("Unknown teacher ID in `teacher_chat_template_kwargs`.")
            if not self.add_tail_bucket:
                raise ValueError("CSD requires `add_tail_bucket=True` for its REST category.")
            if self.teacher_top_k < 1:
                raise ValueError("CSD requires `teacher_top_k >= 1`.")
            if not math.isfinite(self.csd_mismatch_weight) or self.csd_mismatch_weight <= 0:
                raise ValueError("`csd_mismatch_weight` must be finite and positive.")
        elif self.teacher_tokenizers is not None or self.teacher_chat_template_kwargs is not None:
            raise ValueError(
                "`teacher_tokenizers` and `teacher_chat_template_kwargs` require `distillation_method='csd'`."
            )

        # Accelerator config: required for the async IterableDataset-backed dataloader to work correctly.
        # split_batches=True and dispatch_batches=True ensure that the main process drives the dataloader
        # and batches are broadcast to other processes rather than each process pulling independently.
        self.accelerator_config.split_batches = True
        self.accelerator_config.dispatch_batches = True
