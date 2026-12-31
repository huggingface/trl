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

import copy
import os
import sys
import warnings
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
import transformers
from datasets import Dataset, DatasetDict, IterableDatasetDict, load_dataset
from examples.xtoken.build_projection_matrix import build_projection_matrix, parse_args
from examples.xtoken.sort_and_cut_projection_matrix import sort_and_cut
from packaging.version import Version
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
    LlamaConfig,
    PreTrainedTokenizerFast,
)
from transformers.generation import GenerateDecoderOnlyOutput
from transformers.testing_utils import torch_device

from trl.data_utils import prepare_multimodal_messages
from trl.experimental.gold import GOLDConfig
from trl.experimental.gold import gold_trainer as gold_trainer_module
from trl.experimental.gold.gold_trainer import (
    GOLDTrainer,
    ULDLoss,
    XTokenLoss,
    _load_exact_token_map,
    _load_sparse_projection_matrix,
    build_teacher_inputs_from_completion_ids,
    build_teacher_inputs_from_texts,
)
from trl.experimental.utils import (
    DataCollatorForChatML,
    DataCollatorForVisionLanguageChatML,
    encode_with_byte_offsets,
    pad_byte_offsets,
)
from trl.trainer.utils import RepeatSampler, identity

from ..testing_utils import (
    MODEL_REVISIONS,
    TrlTestCase,
    is_ampere_or_newer,
    require_bitsandbytes,
    require_kernels,
    require_response_parsing,
    require_torch_accelerator,
    require_vision,
)


@require_bitsandbytes
@pytest.mark.skipif("TRL_TEST_FSDP_OUTPUT_DIR" not in os.environ, reason="launched by tests/distributed")
def test_gold_fsdp1_quantized_body():
    model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
    revision = MODEL_REVISIONS[model_id]
    args = GOLDConfig(
        output_dir=os.environ["TRL_TEST_FSDP_OUTPUT_DIR"],
        fsdp="full_shard",
        fsdp_config={"fsdp_version": 1, "cpu_ram_efficient_loading": False},
        model_init_kwargs={"revision": revision},
        lmbda=0.0,
        use_uld_loss=False,
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        report_to="none",
    )
    teacher = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        quantization_config=BitsAndBytesConfig(load_in_4bit=True),
        device_map={"": args.device},
    )
    assert teacher.is_loaded_in_4bit
    dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")
    trainer = GOLDTrainer(model=model_id, teacher_model=teacher, args=args, train_dataset=dataset)
    assert trainer.is_fsdp_enabled
    assert torch.isfinite(torch.tensor(trainer.train().training_loss))


@pytest.fixture(scope="module")
def openr1_examples():
    dataset = load_dataset("HuggingFaceTB/OpenR1-Math-220k-default-verified", "all", split="train[:3]")
    return [{"messages": row["messages"]} for row in dataset]


@pytest.fixture(scope="module")
def countdown_examples():
    dataset = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "verified_Qwen2.5-7B-Instruct", split="train[:3]")
    return [{"messages": row["messages"]} for row in dataset]


def _teacher_inputs_from_collator(student_tok, teacher_tok, batch):
    prompt_texts = []
    completion_texts = []

    pad_token_id = student_tok.pad_token_id
    for prompt_ids_tensor, input_ids_tensor, labels_tensor in zip(
        batch["prompts"], batch["input_ids"], batch["labels"], strict=True
    ):
        prompt_ids = prompt_ids_tensor.tolist()
        if pad_token_id is not None:
            prompt_ids = [tok for tok in prompt_ids if tok != pad_token_id]
        prompt_texts.append(student_tok.decode(prompt_ids, skip_special_tokens=False))

        input_ids = input_ids_tensor.tolist()
        labels = labels_tensor.tolist()
        completion_token_ids = [tok for tok, label in zip(input_ids, labels, strict=True) if label != -100]
        completion_texts.append(student_tok.decode(completion_token_ids, skip_special_tokens=False))

    teacher_input_ids, teacher_labels, _, teacher_byte_offsets = build_teacher_inputs_from_texts(
        teacher_tok, prompt_texts, completion_texts
    )
    return teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets


def _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets):
    """Assert byte-offset alignment groups cover every answer-region position."""
    for idx in range(batch["input_ids"].shape[0]):
        s_positions = (batch["labels"][idx] != -100).nonzero(as_tuple=True)[0]
        t_positions = (teacher_labels[idx] != -100).nonzero(as_tuple=True)[0]
        s_answer = batch["byte_offsets"][idx, s_positions[0] : s_positions[-1] + 1].tolist()
        t_answer = teacher_byte_offsets[idx, t_positions[0] : t_positions[-1] + 1].tolist()
        student_groups, teacher_groups = loss_fn._align_by_byte_offsets(s_answer, t_answer)
        assert student_groups and teacher_groups
        assert sorted(k for group in student_groups for k in group) == list(range(len(s_answer)))
        assert sorted(k for group in teacher_groups for k in group) == list(range(len(t_answer)))


def test_chatml_collator_preserves_completion_llama(llama_tokenizer, qwen_tokenizer, openr1_examples):
    collator = DataCollatorForChatML(tokenizer=llama_tokenizer, max_length=512)
    batch = collator(openr1_examples)

    assistant_texts = [example["messages"][-1]["content"] for example in openr1_examples]
    decoded_batch = llama_tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=False)
    for decoded, assistant in zip(decoded_batch, assistant_texts, strict=True):
        assert assistant.strip() in decoded

    teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets = _teacher_inputs_from_collator(
        llama_tokenizer, qwen_tokenizer, batch
    )
    for completion, assistant in zip(completion_texts, assistant_texts, strict=True):
        assert assistant.strip() in completion
        assert completion.strip()

    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.6,
        uld_hybrid_unmatched_weight=0.4,
    )
    loss_fn = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)

    torch.manual_seed(0)
    student_vocab = len(llama_tokenizer)
    teacher_vocab = len(qwen_tokenizer)
    batch_size, seq_len = batch["input_ids"].shape
    student_logits = torch.randn(batch_size, seq_len, student_vocab)
    teacher_logits = torch.randn(batch_size, teacher_input_ids.shape[1], teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=batch["labels"],
        teacher_labels=teacher_labels,
        student_input_ids=batch["input_ids"],
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=batch["byte_offsets"],
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)


def test_chatml_collator_preserves_completion_llama_countdown(llama_tokenizer, qwen_tokenizer, countdown_examples):
    collator = DataCollatorForChatML(tokenizer=llama_tokenizer, max_length=512)
    batch = collator(countdown_examples)

    assistant_texts = [example["messages"][-1]["content"] for example in countdown_examples]
    decoded_batch = llama_tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=False)
    for decoded, assistant in zip(decoded_batch, assistant_texts, strict=True):
        assert assistant.strip() in decoded

    teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets = _teacher_inputs_from_collator(
        llama_tokenizer, qwen_tokenizer, batch
    )
    for completion, assistant in zip(completion_texts, assistant_texts, strict=True):
        assert assistant.strip() in completion
        assert completion.strip()

    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.6,
        uld_hybrid_unmatched_weight=0.4,
    )
    loss_fn = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)

    torch.manual_seed(2)
    student_vocab = len(llama_tokenizer)
    teacher_vocab = len(qwen_tokenizer)
    batch_size, seq_len = batch["input_ids"].shape
    student_logits = torch.randn(batch_size, seq_len, student_vocab)
    teacher_logits = torch.randn(batch_size, teacher_input_ids.shape[1], teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=batch["labels"],
        teacher_labels=teacher_labels,
        student_input_ids=batch["input_ids"],
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=batch["byte_offsets"],
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)


def test_chatml_collator_preserves_completion_smollm(smollm_tokenizer, qwen_tokenizer, openr1_examples):
    collator = DataCollatorForChatML(tokenizer=smollm_tokenizer, max_length=512)
    batch = collator(openr1_examples)

    assistant_texts = [example["messages"][-1]["content"] for example in openr1_examples]
    decoded_batch = smollm_tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=False)
    for decoded, assistant in zip(decoded_batch, assistant_texts, strict=True):
        assert assistant.strip() in decoded

    teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets = _teacher_inputs_from_collator(
        smollm_tokenizer, qwen_tokenizer, batch
    )
    for completion, assistant in zip(completion_texts, assistant_texts, strict=True):
        assert assistant.strip() in completion
        assert completion.strip()

    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.5,
        uld_hybrid_unmatched_weight=0.5,
    )
    loss_fn = ULDLoss(config, student_tokenizer=smollm_tokenizer, teacher_tokenizer=qwen_tokenizer)

    _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)

    torch.manual_seed(1)
    student_vocab = len(smollm_tokenizer)
    teacher_vocab = len(qwen_tokenizer)
    batch_size, seq_len = batch["input_ids"].shape
    student_logits = torch.randn(batch_size, seq_len, student_vocab)
    teacher_logits = torch.randn(batch_size, teacher_input_ids.shape[1], teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=batch["labels"],
        teacher_labels=teacher_labels,
        student_input_ids=batch["input_ids"],
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=batch["byte_offsets"],
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)


def build_config(**overrides):
    return GOLDConfig(uld_skip_student_eos=False, uld_skip_teacher_eos=False, **overrides)


@pytest.fixture(scope="session")
def llama_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="session")
def qwen_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(_TINY_QWEN2)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="session")
def smollm_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(_TINY_SMOLLM3)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="session")
def gemma4_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


@pytest.fixture(scope="session")
def smolvlm_processor():
    processor = AutoProcessor.from_pretrained(_TINY_SMOLVLM)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


@pytest.fixture(scope="session")
def qwen3_vl_processor():
    processor = AutoProcessor.from_pretrained(_TINY_QWEN3_VL)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    return processor


@pytest.fixture(scope="module")
def vlm_dataset():
    return load_dataset("trl-internal-testing/zen-image", "conversational_prompt_completion", split="train[:3]")


@pytest.fixture
def vlm_examples(vlm_dataset):
    return [dict(row) for row in vlm_dataset]


def encode_prompt_completion(tokenizer, prompt, completion):
    """Build input_ids, labels, and per-token byte offsets for a (prompt, completion) pair.

    Byte offsets are computed via `encode_with_byte_offsets` on the completion text only, then padded with (0, 0) for
    prompt positions and a final (content_len, content_len) for the appended EOS — matching the shape produced by
    DataCollatorForChatML and build_teacher_inputs_from_texts.
    """
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    [(enc_ids, enc_offsets)] = encode_with_byte_offsets(
        tokenizer.backend_tokenizer, [completion], add_special_tokens=False
    )
    completion_ids = list(enc_ids)
    completion_offsets = list(enc_offsets)
    content_len = len(completion.encode("utf-8"))
    eos_id = tokenizer.eos_token_id
    if eos_id is not None:
        completion_ids = completion_ids + [eos_id]
        completion_offsets = completion_offsets + [(content_len, content_len)]
    input_ids = prompt_ids + completion_ids
    labels = [-100] * len(prompt_ids) + completion_ids
    byte_offsets = [(0, 0)] * len(prompt_ids) + completion_offsets
    return input_ids, labels, byte_offsets


def pad_tokens(ids, pad_id, target_length):
    return ids + [pad_id] * (target_length - len(ids))


def pad_labels(labels, target_length):
    return labels + [-100] * (target_length - len(labels))


def _gold_trainer(tmp_path, **config_kwargs):
    return GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", **config_kwargs),
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train"),
    )


class RecordingVLLMGeneration:
    """Stands in for vLLM, which cannot run here: records the prompts it gets and completes each one with "C"."""

    def __init__(self, processing_class, **kwargs):
        self.completion_ids = processing_class.encode("C", add_special_tokens=False)
        self.prompts = None
        self.sync_calls = 0

    def sync_weights(self):
        self.sync_calls += 1

    def sleep(self):
        pass

    def generate(self, prompts, images, num_generations):
        self.prompts = prompts
        return None, [self.completion_ids] * len(prompts), None, None, None


def _gold_vllm_trainer(monkeypatch, tmp_path, **config_kwargs):
    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", RecordingVLLMGeneration)
    return _gold_trainer(tmp_path, use_vllm=True, **config_kwargs)


def test_process_completions_to_buffer_left_pads_prompt_ids(tmp_path):
    trainer = _gold_trainer(tmp_path)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    pad = trainer.processing_class.pad_token_id

    trainer._process_completions_to_buffer(
        slices=[{"slice": "original"}],
        on_policy_indices=[0],
        local_slice_indices=[0, 0],
        completion_ids=[[31], [41]],
        prompt_ids_list=[[11], [21, 22]],
        prompts_text=["short", "longer"],
        max_completion_length=1,
    )

    buffered_inputs = trainer._buffered_inputs[0]
    assert buffered_inputs["input_ids"].tolist() == [[pad, 11, 31], [21, 22, 41]]
    assert buffered_inputs["attention_mask"].tolist() == [[0, 1, 1], [1, 1, 1]]
    assert buffered_inputs["labels"].tolist() == [[-100, -100, 31], [-100, -100, 41]]


def test_generate_on_policy_for_slices_uses_prompt_attention_mask_for_vllm_prompts(monkeypatch, tmp_path):
    # The prompt contains the pad token as a real token: the attention mask, not the token id, says what to keep
    trainer = _gold_vllm_trainer(monkeypatch, tmp_path, max_length=None, max_completion_length=1)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    tokenizer = trainer.processing_class
    pad = tokenizer.pad_token_id
    a, b = tokenizer.convert_tokens_to_ids(["A", "B"])
    completion_ids = trainer.vllm_generation.completion_ids

    slices = [
        {
            "prompts": torch.tensor([[pad, pad, a, pad, b]]),
            "prompt_attention_mask": torch.tensor([[0, 0, 1, 1, 1]]),
        }
    ]

    trainer._generate_on_policy_for_slices(slices, [0])

    assert trainer.vllm_generation.prompts == [[a, pad, b]]
    assert trainer.vllm_generation.sync_calls == 1
    buffered_inputs = trainer._buffered_inputs[0]
    assert buffered_inputs["input_ids"].tolist() == [[a, pad, b, *completion_ids]]
    assert buffered_inputs["original_prompt_text"] == ["A<|endoftext|>B"]


def test_generate_on_policy_for_slices_reconstructs_prompt_with_special_tokens(monkeypatch, tmp_path):
    trainer = _gold_vllm_trainer(monkeypatch, tmp_path, max_length=None, max_completion_length=1)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    tokenizer = trainer.processing_class
    pad = tokenizer.pad_token_id
    a, special, b = tokenizer.convert_tokens_to_ids(["A", "<|im_start|>", "B"])
    completion_ids = trainer.vllm_generation.completion_ids

    slices = [
        {
            "slice": "original",
            "prompts": torch.tensor([[pad, pad, a, special, b]]),
            "prompt_attention_mask": torch.tensor([[0, 0, 1, 1, 1]]),
        }
    ]

    trainer._generate_on_policy_for_slices(slices, [0])

    buffered_inputs = trainer._buffered_inputs[0]
    assert trainer.vllm_generation.prompts == [[a, special, b]]
    assert trainer.vllm_generation.sync_calls == 1
    assert buffered_inputs["input_ids"].tolist() == [[a, special, b, *completion_ids]]
    assert buffered_inputs["attention_mask"].tolist() == [[1, 1, 1, 1]]
    assert buffered_inputs["labels"].tolist() == [[-100, -100, -100, *completion_ids]]
    assert buffered_inputs["original_prompt_text"] == ["A<|im_start|>B"]
    assert buffered_inputs["original_completion_text"] == ["C"]
    assert trainer._buffered_text_logs[0] == (["A<|im_start|>B"], ["C"])


def test_on_policy_prompt_text_reflects_truncated_prompt(monkeypatch, tmp_path):
    """When the prompt overflows max_length - max_completion_length it is truncated before the student sees it.
    `original_prompt_text` — which the teacher re-encodes — must reflect that truncated prompt, not the full one, so
    teacher and student score the completion under the same context."""
    trainer = _gold_vllm_trainer(monkeypatch, tmp_path, max_length=3, max_completion_length=1)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    tokenizer = trainer.processing_class
    pad = tokenizer.pad_token_id
    a, special, b = tokenizer.convert_tokens_to_ids(["A", "<|im_start|>", "B"])
    completion_ids = trainer.vllm_generation.completion_ids

    slices = [
        {
            "prompts": torch.tensor([[pad, pad, a, special, b]]),
            "prompt_attention_mask": torch.tensor([[0, 0, 1, 1, 1]]),
        }
    ]

    trainer._generate_on_policy_for_slices(slices, [0])

    # prompt_max_length = max_length - max_new_tokens = 3 - 1 = 2; budgeted BEFORE generation, keeping the
    # END of the prompt (the generation marker), so [A, <|im_start|>, B] -> [<|im_start|>, B] and the student
    # generates from it.
    assert trainer.vllm_generation.prompts == [[special, b]]

    buffered_inputs = trainer._buffered_inputs[0]
    assert buffered_inputs["input_ids"].tolist() == [[special, b, *completion_ids]]
    assert buffered_inputs["original_prompt_text"] == ["<|im_start|>B"]
    assert buffered_inputs["prompts"].tolist() == [[special, b]]
    assert buffered_inputs["prompt_attention_mask"].tolist() == [[1, 1]]


def test_non_vllm_on_policy_budgets_prompt_before_generation(tmp_path):
    """Non-vLLM path budgets the prompt to max_length - max_new_tokens (keep-end) before model.generate,
    matching the vLLM path, so the student generates from and trains on the same in-budget context."""
    trainer = _gold_trainer(tmp_path, max_length=3, max_completion_length=1)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    tokenizer = trainer.processing_class
    pad = tokenizer.pad_token_id
    a, special, b = tokenizer.convert_tokens_to_ids(["A", "<|im_start|>", "B"])
    device = trainer.accelerator.device

    slices = [
        {
            "prompts": torch.tensor([[pad, a, special, b]], device=device),
            "prompt_attention_mask": torch.tensor([[0, 1, 1, 1]], device=device),
        }
    ]

    trainer._generate_non_vllm_for_slices(slices, [0])

    buffered_inputs = trainer._buffered_inputs[0]
    # prompt_max_length = 3 - 1 = 2; keep-end of the width-4 prompt -> [<|im_start|>, B], then generate one token.
    assert buffered_inputs["prompts"].tolist() == [[special, b]]
    assert buffered_inputs["input_ids"].shape == (1, 3)
    assert buffered_inputs["input_ids"][:, :2].tolist() == [[special, b]]


def test_non_vllm_on_policy_does_not_trim_padded_width_when_real_prompt_fits(tmp_path):
    """Fallback budgets on the REAL token count, not the padded width (vLLM parity). A left-padded prompt
    whose real tokens already fit max_length - max_new_tokens is passed through unchanged, not trimmed to the last
    `budget` columns (which would carry a pad column into generation)."""
    trainer = _gold_trainer(tmp_path, max_length=3, max_completion_length=1)
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]
    tokenizer = trainer.processing_class
    pad = tokenizer.pad_token_id
    q = tokenizer.convert_tokens_to_ids("Q")
    device = trainer.accelerator.device

    slices = [
        {
            "prompts": torch.tensor([[pad, pad, q]], device=device),
            "prompt_attention_mask": torch.tensor([[0, 0, 1]], device=device),
        }
    ]

    trainer._generate_non_vllm_for_slices(slices, [0])

    buffered_inputs = trainer._buffered_inputs[0]
    assert buffered_inputs["prompts"].tolist() == [[pad, pad, q]]
    assert buffered_inputs["input_ids"].shape == (1, 4)
    assert buffered_inputs["input_ids"][:, :3].tolist() == [[pad, pad, q]]


def test_gold_trainer_init_defaults_vllm_max_model_length_to_max_length(monkeypatch, tmp_path):
    captured = {}

    # Stand in for vLLM, which cannot run here
    class CapturingVLLMGeneration:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", CapturingVLLMGeneration)

    GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(
            output_dir=str(tmp_path), report_to="none", max_length=128, max_completion_length=16, use_vllm=True
        ),
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train"),
    )

    assert captured["max_model_length"] == 128


def test_chatml_collator_truncates_keeping_completion_end(llama_tokenizer):
    """When the rendered chat-template message exceeds max_length, the collator must
    keep the LAST max_length tokens (the model's recent context), not the first. Also verifies byte_offsets are sliced
    consistently with input_ids."""
    long_user = "Please summarize:\n" + ("very long context. " * 200)  # well over 512 tokens
    long_assistant = "summary content goes here. " * 60
    examples = [
        {
            "messages": [
                {"role": "user", "content": long_user},
                {"role": "assistant", "content": long_assistant},
            ]
        }
    ]

    max_length = 512  # large enough to keep prompt tokens after the completion
    collator = DataCollatorForChatML(tokenizer=llama_tokenizer, max_length=max_length)
    batch = collator(examples)

    # Truncation must produce exactly max_length tokens (no left padding when full)
    assert batch["input_ids"].shape[1] == max_length

    # The last token of the kept sequence must match the EOS / final assistant token
    # of the full untruncated tokenization — proving we kept the END of the completion.
    backend = llama_tokenizer.backend_tokenizer
    formatted_message = llama_tokenizer.apply_chat_template(
        examples[0]["messages"], add_generation_prompt=False, tokenize=False
    )
    [(full_ids, _)] = encode_with_byte_offsets(backend, [formatted_message], add_special_tokens=False)
    assert batch["input_ids"][0, -1].item() == full_ids[-1]
    assert tuple(batch["byte_offsets"][0, -1].tolist())[1] > 0  # last completion-relative offset is non-zero


def test_chatml_collator_raises_when_completion_fills_window(llama_tokenizer):
    """When the completion alone fills the whole window, the prompt is entirely dropped, leaving nothing to
    generate from. The collator must reject this rather than emit an all-padding prompt row."""
    long_user = "Please summarize:\n" + ("very long context. " * 200)
    long_assistant = "summary content goes here. " * 60
    examples = [
        {
            "messages": [
                {"role": "user", "content": long_user},
                {"role": "assistant", "content": long_assistant},
            ]
        }
    ]

    max_length = 256  # smaller than the completion, so no prompt tokens survive
    collator = DataCollatorForChatML(tokenizer=llama_tokenizer, max_length=max_length)
    with pytest.raises(ValueError, match="no prompt tokens left after truncation"):
        collator(examples)


def _prepared_row(tmp_path, model_id, tokenizer, dataset, **config_kwargs):
    # `GOLDTrainer.__init__` prepares the train dataset, so its first row is what training sees
    trainer = GOLDTrainer(
        model=model_id,
        teacher_model=model_id,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", **config_kwargs),
        train_dataset=dataset,
        processing_class=tokenizer,
    )
    return trainer.train_dataset[0]


def test_prepared_tokenized_rows_keep_completion_after_truncation(tmp_path, llama_tokenizer):
    """When a GOLD row's prompt overflows max_length, dataset prep must keep the LAST max_length tokens (the
    completion end), tracking the prompt/completion boundary via completion_mask so the collator labels the completion
    instead of masking the whole sequence."""
    long_user = "Please summarize:\n" + ("very long context. " * 200)  # prompt alone overflows max_length
    assistant = "the short answer"
    dataset = Dataset.from_dict(
        {
            "messages": [
                [
                    {"role": "user", "content": long_user},
                    {"role": "assistant", "content": assistant},
                ]
            ]
        }
    )

    max_length = 64
    row = _prepared_row(
        tmp_path,
        _TINY_LLAMA,
        llama_tokenizer,
        dataset,
        max_length=max_length,
        max_completion_length=16,
        use_extended_uld=True,
    )

    assert len(row["input_ids"]) == max_length  # truncated, not dropped
    assert 1 in row["completion_mask"]  # completion survived front-truncation

    # original_prompt_text / original_completion_text must reflect the truncated ids the student kept,
    # not the pre-truncation strings (otherwise the teacher would re-encode a longer prompt context).
    completion_start = row["completion_mask"].index(1)
    decode = partial(
        llama_tokenizer.decode,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    assert row["original_prompt_text"] == decode(row["input_ids"][:completion_start])
    assert row["original_completion_text"] == decode(row["input_ids"][completion_start:])

    collator = DataCollatorForChatML(tokenizer=llama_tokenizer, max_length=max_length)
    batch = collator([row])

    # The collator labels exactly the tracked completion tokens — never all -100 — and the assistant text survives.
    completion_ids = [tid for tid, m in zip(row["input_ids"], row["completion_mask"], strict=False) if m == 1]
    supervised = [label for label in batch["labels"][0].tolist() if label != -100]
    assert supervised == completion_ids
    assert assistant in llama_tokenizer.decode(completion_ids)


def test_prepared_tokenized_rows_rebase_byte_offsets_when_truncation_eats_into_completion(tmp_path, llama_tokenizer):
    """When truncation drops the front of the completion (``drop > completion_start``), the kept byte_offsets
    reference bytes in the original completion text — but ``original_completion_text`` is decoded fresh from the kept
    ids and starts at byte 0. The kept offsets must be rebased so they match the teacher's re-encoding.
    """
    short_prompt = "Q:"
    long_completion = "word " * 300  # completion alone overflows max_length
    dataset = Dataset.from_dict({"prompt": [short_prompt], "completion": [long_completion]})

    max_length = 32
    row = _prepared_row(
        tmp_path,
        _TINY_LLAMA,
        llama_tokenizer,
        dataset,
        max_length=max_length,
        max_completion_length=16,
        use_extended_uld=True,
    )

    assert len(row["input_ids"]) == max_length
    # Prompt is so short that truncation ate into the completion: no prompt tokens survive.
    assert row["completion_mask"] == [1] * max_length

    # First kept completion token must start at byte 0 of the new (truncated) original_completion_text.
    assert tuple(row["byte_offsets"][0]) == (0, len(b"word "))


def test_prepare_dataset_messages_uses_last_assistant_turn(tmp_path, qwen_tokenizer):
    messages = [
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "First?"},
        {"role": "assistant", "content": "One."},
        {"role": "user", "content": "Second?"},
        {"role": "assistant", "content": "Two."},
    ]
    dataset = Dataset.from_dict({"messages": [messages]})
    row = _prepared_row(tmp_path, _TINY_QWEN2, qwen_tokenizer, dataset, max_length=512, use_extended_uld=True)
    expected_prompt = qwen_tokenizer.apply_chat_template(messages[:-1], add_generation_prompt=True, tokenize=False)
    expected_full = qwen_tokenizer.apply_chat_template(messages, add_generation_prompt=False, tokenize=False)

    assert row["original_prompt_text"] == expected_prompt
    assert row["original_completion_text"] == expected_full[len(expected_prompt) :]
    assert "One." not in row["original_completion_text"]
    assert "Two." in row["original_completion_text"]

    completion_ids = [tid for tid, mask in zip(row["input_ids"], row["completion_mask"], strict=True) if mask == 1]
    decoded_completion = qwen_tokenizer.decode(
        completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    assert decoded_completion == row["original_completion_text"]


def test_prepare_dataset_extended_uld_keeps_seam_token(tmp_path, qwen_tokenizer):
    dataset = Dataset.from_dict({"prompt": ["Question: "], "completion": ["Answer."]})
    row = _prepared_row(
        tmp_path, _TINY_QWEN2, qwen_tokenizer, dataset, max_length=64, max_completion_length=16, use_extended_uld=True
    )

    completion_ids = [
        token_id for token_id, mask in zip(row["input_ids"], row["completion_mask"], strict=True) if mask == 1
    ]
    completion_offsets = [
        offset for offset, mask in zip(row["byte_offsets"], row["completion_mask"], strict=True) if mask == 1
    ]
    assert row["original_completion_text"] == "Answer."
    assert qwen_tokenizer.decode(completion_ids[:-1]).lstrip() == row["original_completion_text"]
    assert completion_ids.count(qwen_tokenizer.eos_token_id) == 1
    assert completion_offsets[0] == [0, len(b"Answer")]
    assert completion_offsets[-1] == [len(b"Answer."), len(b"Answer.")]

    teacher_input_ids, teacher_labels, _, _ = build_teacher_inputs_from_texts(
        qwen_tokenizer,
        [row["original_prompt_text"]],
        [row["original_completion_text"]],
        use_extended_uld=True,
    )
    teacher_completion_ids = teacher_input_ids[0][teacher_labels[0] != -100].tolist()
    assert teacher_completion_ids.count(qwen_tokenizer.eos_token_id) == 1


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.5.0"),
    reason="Gemma4 models were introduced in transformers-5.5.0",
)
def test_prepare_dataset_positional_uld_supports_sentencepiece(tmp_path, gemma4_tokenizer, qwen_tokenizer):
    dataset = Dataset.from_dict({"text": ["Question: Answer."], "prompt": ["Question: "], "completion": ["Answer."]})
    row = _prepared_row(
        tmp_path,
        "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
        gemma4_tokenizer,
        dataset,
        max_length=64,
        max_completion_length=16,
        use_extended_uld=False,
    )

    completion_ids = [
        token_id for token_id, mask in zip(row["input_ids"], row["completion_mask"], strict=True) if mask == 1
    ]
    assert row["original_completion_text"] == "Answer."
    assert completion_ids[-1] == gemma4_tokenizer.eos_token_id
    assert gemma4_tokenizer.decode(completion_ids[:-1]).lstrip() == row["original_completion_text"]
    assert row["byte_offsets"] == [[0, 0]] * len(row["input_ids"])

    teacher_input_ids, teacher_labels, _, _ = build_teacher_inputs_from_texts(
        qwen_tokenizer,
        [row["original_prompt_text"]],
        [row["original_completion_text"]],
        use_extended_uld=False,
    )
    teacher_completion_ids = teacher_input_ids[0][teacher_labels[0] != -100].tolist()
    assert qwen_tokenizer.decode(teacher_completion_ids) == "Answer." + qwen_tokenizer.eos_token


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.5.0"),
    reason="Gemma4 models were introduced in transformers-5.5.0",
)
def test_build_teacher_inputs_positional_uld_supports_sentencepiece(gemma4_tokenizer):
    input_ids, labels, _, byte_offsets = build_teacher_inputs_from_texts(
        gemma4_tokenizer,
        ["Question: "],
        ["Answer."],
        use_extended_uld=False,
    )

    completion_ids = input_ids[0][labels[0] != -100].tolist()
    assert completion_ids.count(gemma4_tokenizer.eos_token_id) == 1
    assert gemma4_tokenizer.decode(completion_ids) == "Answer." + gemma4_tokenizer.eos_token
    assert byte_offsets.tolist() == [[[0, 0]] * input_ids.shape[1]]


class _NoBackendTokenizer:
    """Wraps a tokenizer but hides `backend_tokenizer`, standing in for a slow tokenizer with no fast backend."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        if name == "backend_tokenizer":
            raise AttributeError(name)
        return getattr(self._tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.5.0"),
    reason="Gemma4 models were introduced in transformers-5.5.0",
)
def test_build_teacher_inputs_positional_uld_works_without_backend_tokenizer(gemma4_tokenizer):
    slow_tokenizer = _NoBackendTokenizer(gemma4_tokenizer)

    input_ids, labels, _, _ = build_teacher_inputs_from_texts(
        slow_tokenizer,
        ["Question: "],
        ["Answer."],
        use_extended_uld=False,
    )

    completion_ids = input_ids[0][labels[0] != -100].tolist()
    assert gemma4_tokenizer.decode(completion_ids) == "Answer." + gemma4_tokenizer.eos_token


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.5.0"),
    reason="Gemma4 models were introduced in transformers-5.5.0",
)
def test_prepare_dataset_positional_uld_works_without_backend_tokenizer(tmp_path, gemma4_tokenizer):
    dataset = Dataset.from_dict({"prompt": ["Question: "], "completion": ["Answer."]})
    trainer = GOLDTrainer(
        model="trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
        teacher_model="trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
        args=GOLDConfig(
            output_dir=str(tmp_path),
            report_to="none",
            max_length=64,
            max_completion_length=16,
            use_extended_uld=False,
        ),
        train_dataset=dataset,
        processing_class=gemma4_tokenizer,
    )

    # The trainer only accepts real tokenizer classes, so the wrapper goes straight to the dataset preparation
    row = trainer._prepare_dataset_with_original_text(
        dataset,
        _NoBackendTokenizer(gemma4_tokenizer),
        trainer.args,
        packing=False,
        formatting_func=None,
        dataset_name="train",
    )[0]

    completion_ids = [
        token_id for token_id, mask in zip(row["input_ids"], row["completion_mask"], strict=True) if mask == 1
    ]
    assert gemma4_tokenizer.decode(completion_ids[:-1]).lstrip() == row["original_completion_text"]


def test_alignment_groups_cover_all_tokens(llama_tokenizer, qwen_tokenizer):
    config = build_config()
    loss = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    text = "SmolLM3-3B says hi 😊 to 你好."
    [(student_ids, student_offs)] = encode_with_byte_offsets(
        llama_tokenizer.backend_tokenizer, [text], add_special_tokens=False
    )
    [(teacher_ids, teacher_offs)] = encode_with_byte_offsets(
        qwen_tokenizer.backend_tokenizer, [text], add_special_tokens=False
    )

    student_groups, teacher_groups = loss._align_by_byte_offsets(student_offs, teacher_offs)

    assert len(student_groups) == len(teacher_groups)
    assert sorted(idx for group in student_groups for idx in group) == list(range(len(student_ids)))
    assert sorted(idx for group in teacher_groups for idx in group) == list(range(len(teacher_ids)))
    for student_group, teacher_group in zip(student_groups, teacher_groups, strict=True):
        student_span = (
            student_offs[student_group[0]][0],
            student_offs[student_group[-1]][1],
        )
        teacher_span = (
            teacher_offs[teacher_group[0]][0],
            teacher_offs[teacher_group[-1]][1],
        )
        assert student_span == teacher_span


@pytest.mark.parametrize(
    "model_id",
    [
        # ByteLevel BPE
        pytest.param(
            "trl-internal-testing/tiny-BeamForCausalLM",
            id="beam",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.1"),
                reason="Beam was introduced in transformers-5.20.1",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", id="cohere2"),
        pytest.param("trl-internal-testing/tiny-CohereForCausalLM", id="cohere"),
        pytest.param(
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
            id="deepseek-v3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.0.0"),
                reason="FP8 dequantization requires transformers>=5.0.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
            id="deepseek-v3-0528",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.0.0"),
                reason="FP8 dequantization requires transformers>=5.0.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-FalconMambaForCausalLM", id="falcon-mamba"),
        pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
        pytest.param(
            "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
            id="glm-moe-dsa",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", id="gpt-oss"),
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
        pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", id="lfm2"),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
            id="lfm2.5",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.0.0"),
                reason="LFM2.5 tokenizer requires transformers>=5.0.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
            id="lfm2.5-moe",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.0.0"),
                reason="LFM2-MoE requires transformers>=5.0.0",
            ),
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
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
            id="nemotron3.5-lightning",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
            id="nemotron3-nano",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-super",
            id="nemotron3-super",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
            id="nemotron3-ultra",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Olmo3ForCausalLM",
            id="olmo3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 requires transformers>=4.57.0",
            ),
        ),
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
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Qwen3-Next was introduced in transformers-4.57.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", id="smollm3"),
        # Byte-fallback BPE
        pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", id="gemma2"),
        pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", id="gemma"),
    ],
)
def test_on_policy_completion_byte_offsets_match_encode_offsets(tmp_path, model_id):
    """On-policy offsets are derived from the generated token ids directly (per-token piece byte length, no
    decode-then-re-encode round-trip). For ByteLevel BPE (SmolLM, Qwen, Llama 3+, …) and byte-fallback BPE (Gemma)
    those per-token spans match what `encode_with_byte_offsets` produces on the same text, so student and teacher
    offsets share one byte coordinate system."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    trainer = GOLDTrainer(
        model=model_id,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", use_uld_loss=True, use_extended_uld=True),
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train"),
        processing_class=tokenizer,
    )

    # 𓀀 is outside the Gemma vocab, so it becomes four <0xXX> byte-fallback tokens
    completion_text = "hello 你好 😊 𓀀"
    [(completion_ids, expected_offsets)] = encode_with_byte_offsets(
        tokenizer.backend_tokenizer, [completion_text], add_special_tokens=False
    )
    input_ids = [tokenizer.pad_token_id] + completion_ids
    labels = [-100] + completion_ids
    updated_slice = {
        "input_ids": torch.tensor([input_ids]),
        "labels": torch.tensor([labels]),
    }

    trainer._maybe_add_completion_byte_offsets(updated_slice)

    assert expected_offsets[-1][1] == len(completion_text.encode("utf-8"))
    assert [tuple(offset) for offset in updated_slice["byte_offsets"][0, 1:].tolist()] == expected_offsets


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.5.0"),
    reason="Gemma4 models were introduced in transformers-5.5.0",
)
def test_encode_with_byte_offsets_drops_batch_padding(gemma4_tokenizer):
    # Gemma's tokenizer.json enables batch padding, so the shorter text would get pad tokens
    texts = ["a much longer first text", "short"]
    encodings = encode_with_byte_offsets(gemma4_tokenizer.backend_tokenizer, texts, add_special_tokens=False)

    for text, (ids, _) in zip(texts, encodings, strict=True):
        assert ids == gemma4_tokenizer(text, add_special_tokens=False)["input_ids"]


def test_merge_probabilities_multiplies_split_tokens_observed():
    config = build_config(uld_token_merge_strategy="observed")
    # Use simple 3-token vocabulary to validate merging behavior
    # probs[0] = marginal P(token | context) at position 0 for all vocab tokens
    # probs[1] = P(token | context, token_0) at position 1 for all vocab tokens
    probs = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    loss = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    # token_ids[1] = 1 means the actual token at position 1 is token ID 1
    # So we should extract P(token_id=1 | ...) = probs[1, 1] = 0.5
    token_ids = [0, 1]  # Actual generated tokens

    merged = loss._merge_probabilities_with_alignment_groups(probs, [[0, 1]], token_ids=token_ids)

    # Expected: first position's marginal distribution × scalar conditional prob of actual token at later position
    # P_merged(y) = probs[0](y) × probs[1, token_ids[1]] = probs[0] × probs[1, 1]
    expected = probs[0] * probs[1, 1]  # probs[1, 1] = 0.5
    # Expected unnormalized: [0.6 * 0.5, 0.3 * 0.5, 0.1 * 0.5] = [0.30, 0.15, 0.05]

    torch.testing.assert_close(merged[0], expected)


def test_merge_probabilities_multiplies_split_tokens_bayesian():
    config = build_config(uld_token_merge_strategy="bayesian")
    # Use simple 3-token vocabulary to validate merging behavior
    # probs[0] = P(token | context) at position 0 for all vocab tokens
    # probs[1] = P(token | context, token_0) at position 1 for all vocab tokens
    probs = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]])
    loss = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    # token_ids[0] = 0 means the actual token at position 0 is token ID 0
    token_ids = [0, 1]  # Actual generated tokens

    merged = loss._merge_probabilities_with_alignment_groups(probs, [[0, 1]], token_ids=token_ids)

    # Expected: last position's full distribution × scalar prob of actual token at earlier position
    # P_merged(y) = probs[1](y) × probs[0, token_ids[0]] = probs[1] × probs[0, 0]
    expected = probs[1] * probs[0, 0]  # probs[0, 0] = 0.6
    # Expected unnormalized: [0.2 * 0.6, 0.5 * 0.6, 0.3 * 0.6] = [0.12, 0.30, 0.18]

    torch.testing.assert_close(merged[0], expected)


def test_uld_loss_with_bfloat16_student_logits():
    loss_fn = ULDLoss(build_config(use_extended_uld=False), student_tokenizer=None, teacher_tokenizer=None)
    generator = torch.Generator().manual_seed(42)
    student = torch.randn(1, 3, 1024, generator=generator).bfloat16().requires_grad_()
    teacher = torch.randn(1, 3, 1024, generator=generator)
    labels = torch.tensor([[-100, 1, 2]])
    input_ids = torch.tensor([[0, 1, 2]])
    actual = loss_fn._compute_distillation_loss(student, teacher, labels, labels, input_ids, input_ids)
    expected = loss_fn._compute_distillation_loss(student.float(), teacher, labels, labels, input_ids, input_ids)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


def test_compute_distillation_loss_bayesian_shifts_answer_logits():
    # The "bayesian" strategy shifts the answer-logit slice one position earlier (probs[k] predicts token_ids[k]).
    # This also applies on the positional path (use_extended_uld=False), so check the loss uses the shifted slice.
    config = build_config(use_extended_uld=False, uld_token_merge_strategy="bayesian")
    loss_fn = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    torch.manual_seed(0)
    student_logits = torch.randn(1, 3, 4)
    teacher_logits = torch.randn(1, 3, 4)
    # Answer span starts at position 1 (size 2), leaving position 0 as the context the shift relies on.
    student_labels = torch.tensor([[-100, 1, 2]])
    teacher_labels = torch.tensor([[-100, 1, 2]])
    student_input_ids = torch.tensor([[0, 1, 2]])
    teacher_input_ids = torch.tensor([[0, 1, 2]])

    result = loss_fn._compute_distillation_loss(
        student_logits, teacher_logits, student_labels, teacher_labels, student_input_ids, teacher_input_ids
    )

    # Expected: probabilities come from the shifted positions [0, 1], not the answer positions [1, 2].
    student_probs = torch.softmax(student_logits[0, 0:2], dim=-1)
    teacher_probs = torch.softmax(teacher_logits[0, 0:2], dim=-1)
    student_sorted = student_probs.sort(dim=-1, descending=True).values
    teacher_sorted = teacher_probs.sort(dim=-1, descending=True).values
    expected = (student_sorted - teacher_sorted).abs().sum() / student_probs.size(0)

    torch.testing.assert_close(result, expected)

    # The "observed" strategy uses the unshifted answer positions [1, 2], so it gives a different loss.
    observed_fn = ULDLoss(build_config(use_extended_uld=False), student_tokenizer=None, teacher_tokenizer=None)
    observed = observed_fn._compute_distillation_loss(
        student_logits, teacher_logits, student_labels, teacher_labels, student_input_ids, teacher_input_ids
    )
    assert not torch.allclose(observed, expected)


def test_compute_distillation_loss_bayesian_skips_zero_start_span_positional():
    # Front-truncation can drop the whole prompt, leaving an answer span that starts at index 0. The first token has
    # no preceding predictor logit for the shift, so it must be skipped (start += 1, size -= 1) rather than wrapping
    # around with negative indexing.
    config = build_config(use_extended_uld=False, uld_token_merge_strategy="bayesian")
    loss_fn = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    torch.manual_seed(0)
    student_logits = torch.randn(1, 3, 4)
    teacher_logits = torch.randn(1, 3, 4)
    # No -100 prefix: the answer span starts at index 0 with size 3.
    student_labels = torch.tensor([[1, 2, 3]])
    teacher_labels = torch.tensor([[1, 2, 3]])
    student_input_ids = torch.tensor([[1, 2, 3]])
    teacher_input_ids = torch.tensor([[1, 2, 3]])

    result = loss_fn._compute_distillation_loss(
        student_logits, teacher_logits, student_labels, teacher_labels, student_input_ids, teacher_input_ids
    )

    # After skipping the leading token: start=1, size=2 -> the shifted slice covers positions [0, 1].
    student_probs = torch.softmax(student_logits[0, 0:2], dim=-1)
    teacher_probs = torch.softmax(teacher_logits[0, 0:2], dim=-1)
    student_sorted = student_probs.sort(dim=-1, descending=True).values
    teacher_sorted = teacher_probs.sort(dim=-1, descending=True).values
    expected = (student_sorted - teacher_sorted).abs().sum() / student_probs.size(0)

    torch.testing.assert_close(result, expected)


def test_compute_distillation_loss_bayesian_zero_loss_when_only_token_dropped():
    # If the answer span is a single token at index 0, skipping it leaves nothing to score -> zero loss, no crash.
    config = build_config(use_extended_uld=False, uld_token_merge_strategy="bayesian")
    loss_fn = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    student_logits = torch.randn(1, 2, 4)
    teacher_logits = torch.randn(1, 2, 4)
    student_labels = torch.tensor([[5, -100]])  # start 0, size 1
    teacher_labels = torch.tensor([[5, -100]])
    student_input_ids = torch.tensor([[5, 0]])
    teacher_input_ids = torch.tensor([[5, 0]])

    result = loss_fn._compute_distillation_loss(
        student_logits, teacher_logits, student_labels, teacher_labels, student_input_ids, teacher_input_ids
    )

    torch.testing.assert_close(result, torch.zeros_like(result))


def test_compute_distillation_loss_bayesian_skips_zero_start_span_extended():
    # Same zero-start scenario on the extended (byte-offset) path: the first aligned group pair is dropped instead of
    # wrapping around, so the loss is finite.
    config = build_config(use_extended_uld=True, uld_token_merge_strategy="bayesian")
    loss_fn = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    torch.manual_seed(0)
    student_logits = torch.randn(1, 3, 4)
    teacher_logits = torch.randn(1, 3, 4)
    student_labels = torch.tensor([[1, 2, 3]])  # start 0, size 3
    teacher_labels = torch.tensor([[1, 2, 3]])
    student_input_ids = torch.tensor([[1, 2, 3]])
    teacher_input_ids = torch.tensor([[1, 2, 3]])
    # 1:1 byte alignment over the completion: each token spans one byte.
    byte_offsets = torch.tensor([[[0, 1], [1, 2], [2, 3]]])

    result = loss_fn._compute_distillation_loss(
        student_logits,
        teacher_logits,
        student_labels,
        teacher_labels,
        student_input_ids,
        teacher_input_ids,
        student_byte_offsets=byte_offsets,
        teacher_byte_offsets=byte_offsets,
    )

    assert torch.isfinite(result)


def test_uldloss_positional_mode_does_not_require_byte_offsets():
    config = build_config(use_extended_uld=False)
    loss_fn = ULDLoss(config, student_tokenizer=None, teacher_tokenizer=None)

    student_logits = torch.randn(1, 4, 5)
    teacher_logits = torch.randn(1, 4, 6)
    student_labels = torch.tensor([[-100, 1, 2, -100]])
    teacher_labels = torch.tensor([[-100, 3, 4, -100]])
    student_input_ids = torch.tensor([[0, 1, 2, 0]])
    teacher_input_ids = torch.tensor([[0, 3, 4, 0]])

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=student_labels,
        teacher_labels=teacher_labels,
        student_input_ids=student_input_ids,
        teacher_input_ids=teacher_input_ids,
    )

    assert torch.isfinite(loss)


def test_initialize_vocabulary_mapping_contains_common_tokens(llama_tokenizer, qwen_tokenizer):
    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=1.0,
        uld_hybrid_unmatched_weight=0.0,
    )
    loss = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    common_tokens = ["Hello", "world", "-", "ol", "LM", "3", "B"]
    for token in common_tokens:
        student_id = llama_tokenizer.convert_tokens_to_ids(token)
        teacher_id = qwen_tokenizer.convert_tokens_to_ids(token)
        assert student_id is not None
        assert teacher_id is not None
        assert teacher_id in loss._vocab_mapping
        assert loss._vocab_mapping[teacher_id] == student_id
        assert teacher_id in loss._teacher_matched_ids
        assert student_id in loss._student_matched_ids


def test_get_start_and_size_answers_skips_prompt_tokens():
    loss_fn = ULDLoss(build_config(), student_tokenizer=None, teacher_tokenizer=None)

    answers = torch.tensor(
        [
            [-100, -100, -100, 10, 20, 30, -100, -100],
            [-100, 5, 6, 7, -100, -100, -100, -100],
            [-100, -100, -100, -100, -100, -100, -100, -100],
        ]
    )

    starts, sizes = loss_fn._get_start_and_size_answers(answers)

    assert starts == [3, 1, 0]
    assert sizes == [3, 3, 0]


def _llama_trainer(tmp_path, tokenizer):
    return GOLDTrainer(
        model=_TINY_LLAMA,
        teacher_model=_TINY_LLAMA,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train"),
        processing_class=tokenizer,
    )


def test_generate_on_policy_outputs_masks_prompt(tmp_path, llama_tokenizer):
    trainer = _llama_trainer(tmp_path, llama_tokenizer)

    prompt_text = "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\nHello?<|eot_id|>"
    completion_text = "<|start_header_id|>assistant<|end_header_id|>\nHi there!"

    prompt_ids = llama_tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    completion_ids = llama_tokenizer(completion_text, add_special_tokens=False)["input_ids"]

    pad_id = llama_tokenizer.pad_token_id
    pad_width = 3
    prompt_tensor = torch.full((1, len(prompt_ids) + pad_width), pad_id, dtype=torch.long)
    prompt_tensor[0, pad_width:] = torch.tensor(prompt_ids, dtype=torch.long)
    prompt_mask = (prompt_tensor != pad_id).long()

    # model.generate() returns full sequences including left-padding from the input
    completion_tensor = torch.tensor(completion_ids, dtype=torch.long).unsqueeze(0)
    generated_sequence = torch.cat([prompt_tensor, completion_tensor], dim=1)

    class DummyModel:
        def generate(self, input_ids, attention_mask, generation_config, return_dict_in_generate):
            assert torch.equal(input_ids, prompt_tensor)
            assert torch.equal(attention_mask, prompt_mask)
            return GenerateDecoderOnlyOutput(sequences=generated_sequence)

    generation_config = GenerationConfig()
    new_ids, new_mask, new_labels, prompt_texts, completion_texts = trainer.generate_on_policy_outputs(
        DummyModel(),
        {"prompts": prompt_tensor, "prompt_attention_mask": prompt_mask},
        generation_config,
    )

    assert torch.equal(new_ids, generated_sequence)
    if pad_id is not None:
        expected_mask = (generated_sequence != pad_id).long()
        assert torch.equal(new_mask, expected_mask)
    else:
        assert torch.all(new_mask == 1)

    padded_prompt_len = prompt_tensor.shape[1]
    assert torch.all(new_labels[0, :padded_prompt_len] == -100)
    assert torch.equal(
        new_labels[0, padded_prompt_len:],
        torch.tensor(completion_ids, dtype=torch.long),
    )

    unpadded_prompt_ids = prompt_tensor[0][prompt_mask[0].bool()].tolist()
    assert prompt_texts[0] == llama_tokenizer.decode(
        unpadded_prompt_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    assert completion_texts[0] == llama_tokenizer.decode(
        completion_ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def test_generate_on_policy_outputs_pad_equals_eos_keeps_eos(tmp_path, llama_tokenizer):
    # pad == eos here (the fixture ties them): identity-based pad masking used to erase the terminating EOS label on
    # every row and zero attention on pad-id tokens inside the prompt.
    trainer = _llama_trainer(tmp_path, llama_tokenizer)
    eos_id = llama_tokenizer.eos_token_id
    pad_id = llama_tokenizer.pad_token_id
    assert pad_id == eos_id

    # Row 0 stops on EOS and is right-padded; row 1 runs to max_new_tokens (no padding).
    prompts = torch.tensor([[pad_id, 11, eos_id, 13], [pad_id, 11, eos_id, 13]])
    prompt_mask = torch.tensor([[0, 1, 1, 1], [0, 1, 1, 1]])
    completions = torch.tensor([[21, 22, eos_id, pad_id, pad_id], [21, 22, 23, 24, 25]])
    generated_sequence = torch.cat([prompts, completions], dim=1)

    class DummyModel:
        def generate(self, input_ids, attention_mask, generation_config, return_dict_in_generate):
            return GenerateDecoderOnlyOutput(sequences=generated_sequence)

    generation_config = GenerationConfig(eos_token_id=eos_id)
    inputs = {"prompts": prompts, "prompt_attention_mask": prompt_mask}
    _, new_attention_mask, new_labels, _, _ = trainer.generate_on_policy_outputs(
        DummyModel(), inputs, generation_config
    )

    prompt_width = prompts.shape[1]
    eos_pos = prompt_width + 2
    # Pad-id tokens inside the prompt keep attention, only real prompt padding is masked
    assert torch.equal(new_attention_mask[:, :prompt_width], prompt_mask)
    # The terminating EOS stays attended and supervised, only the padding after it is masked
    assert new_attention_mask[0, eos_pos] == 1
    assert new_labels[0, eos_pos] == eos_id
    assert torch.all(new_attention_mask[0, eos_pos + 1 :] == 0)
    assert torch.all(new_labels[0, eos_pos + 1 :] == -100)
    # A row that hits max_new_tokens has no padding and stays fully supervised
    assert torch.all(new_attention_mask[1, prompt_width:] == 1)
    assert torch.equal(new_labels[1, prompt_width:], completions[1])
    # Prompt positions never contribute to the loss
    assert torch.all(new_labels[:, :prompt_width] == -100)


def test_generate_on_policy_outputs_without_eos_id_keeps_full_completion(tmp_path, llama_tokenizer):
    # GenerationConfig defaults eos_token_id to None; torch.tensor(None) would raise, so the
    # None guard must keep the whole completion instead of trying to find a stop token.
    trainer = _llama_trainer(tmp_path, llama_tokenizer)

    prompts = torch.tensor([[11, 12, 13], [14, 15, 16]])
    prompt_mask = torch.ones_like(prompts)
    completions = torch.tensor([[21, 22, 23, 24], [25, 26, 27, 28]])
    generated_sequence = torch.cat([prompts, completions], dim=1)

    class DummyModel:
        def generate(self, input_ids, attention_mask, generation_config, return_dict_in_generate):
            return GenerateDecoderOnlyOutput(sequences=generated_sequence)

    generation_config = GenerationConfig()
    inputs = {"prompts": prompts, "prompt_attention_mask": prompt_mask}
    _, new_attention_mask, new_labels, _, _ = trainer.generate_on_policy_outputs(
        DummyModel(), inputs, generation_config
    )

    prompt_width = prompts.shape[1]
    # With no stop token nothing is masked in the completion region
    assert torch.all(new_attention_mask[:, prompt_width:] == 1)
    assert torch.all(new_labels[:, prompt_width:] != -100)


def test_build_teacher_inputs_pad_equals_eos_keeps_terminating_eos(llama_tokenizer):
    # A teacher tokenizer with no pad token ties pad to eos; the old pad-id label strip and attention
    # loop then dropped the appended terminating EOS from both supervision and attention.
    tokenizer = copy.deepcopy(llama_tokenizer)
    tokenizer.pad_token = tokenizer.eos_token
    assert tokenizer.pad_token_id == tokenizer.eos_token_id

    # Different-length completions so one row is right-padded past its terminating EOS.
    teacher_input_ids, teacher_labels, teacher_attention_mask, _ = build_teacher_inputs_from_texts(
        tokenizer, ["Hi?", "Explain gravity in detail please"], ["Hello there!", "OK"]
    )
    eos_id = tokenizer.eos_token_id
    for row in range(teacher_input_ids.size(0)):
        supervised = (teacher_labels[row] != -100).nonzero(as_tuple=True)[0]
        last = supervised[-1]
        # The appended terminating EOS is the last supervised token and stays attended
        assert teacher_input_ids[row, last] == eos_id
        assert teacher_labels[row, last] == eos_id
        assert teacher_attention_mask[row, last]


def test_decode_completion_texts_from_labels_keeps_eos_when_pad_equals_eos(tmp_path, llama_tokenizer):
    # pad == eos: the old pad-id filter dropped the terminating EOS from the reconstructed completion.
    trainer = _llama_trainer(tmp_path, llama_tokenizer)
    eos_id = llama_tokenizer.eos_token_id
    assert trainer.pad_token_id == eos_id

    labels = torch.tensor([[-100, -100, 21, 22, eos_id]])
    completion_texts = trainer._decode_completion_texts_from_labels({"labels": labels})

    assert completion_texts == [
        llama_tokenizer.decode([21, 22, eos_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    ]
    assert completion_texts[0].endswith(llama_tokenizer.eos_token)


def test_generate_on_policy_outputs_masks_prompt_smollm(tmp_path, smollm_tokenizer, openr1_examples):
    trainer = GOLDTrainer(
        model=_TINY_SMOLLM3,
        teacher_model=_TINY_SMOLLM3,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train"),
        processing_class=smollm_tokenizer,
    )

    collator = DataCollatorForChatML(tokenizer=smollm_tokenizer)
    batch = collator([openr1_examples[0]])
    batch = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

    class DummyModel:
        def generate(self, input_ids, attention_mask, generation_config, return_dict_in_generate):
            assert torch.equal(input_ids, batch["prompts"])
            assert torch.equal(attention_mask, batch["prompt_attention_mask"])
            return GenerateDecoderOnlyOutput(sequences=batch["input_ids"])

    generation_config = GenerationConfig()
    new_ids, new_mask, new_labels, prompt_texts, completion_texts = trainer.generate_on_policy_outputs(
        DummyModel(),
        {
            "prompts": batch["prompts"],
            "prompt_attention_mask": batch["prompt_attention_mask"],
        },
        generation_config,
    )

    assert torch.equal(new_ids, batch["input_ids"])
    # With eos_token_id=None the whole completion is kept, so only real prompt padding is masked
    prompt_len_cols = batch["prompts"].shape[1]
    expected_mask = torch.ones_like(batch["input_ids"])
    expected_mask[:, :prompt_len_cols] = batch["prompt_attention_mask"]
    assert torch.equal(new_mask, expected_mask)

    prompt_len = int(batch["prompt_attention_mask"].sum().item())
    tail_labels = new_labels[0, prompt_len:]
    expected_tail = batch["input_ids"][0, prompt_len:]
    active_mask = tail_labels != -100
    assert torch.all(new_labels[0, :prompt_len] == -100)
    assert torch.equal(tail_labels[active_mask], expected_tail[active_mask])
    assert torch.all(tail_labels[~active_mask] == -100)

    prompt_tokens = batch["prompts"][0, batch["prompt_attention_mask"][0].bool()]
    decoded_prompt = smollm_tokenizer.decode(prompt_tokens.tolist(), skip_special_tokens=False)
    assert prompt_texts[0] == decoded_prompt

    assistant_completion = openr1_examples[0]["messages"][-1]["content"].strip()
    assert assistant_completion in completion_texts[0]


def test_generalized_jsd_loss_accepts_probability_inputs():
    student_probs = torch.tensor([[[0.6, 0.3, 0.1]]])
    teacher_probs = torch.tensor([[[0.5, 0.4, 0.1]]])
    mixture = 0.5 * (student_probs + teacher_probs)
    expected = 0.5 * (
        torch.sum(student_probs * (torch.log(student_probs) - torch.log(mixture)))
        + torch.sum(teacher_probs * (torch.log(teacher_probs) - torch.log(mixture)))
    )

    loss = GOLDTrainer.generalized_jsd_loss(
        student_probs,
        teacher_probs,
        beta=0.5,
        reduction="batchmean",
        logits_are_probs=True,
    )

    torch.testing.assert_close(loss, expected)


def test_uldloss_handles_llama_student_qwen_teacher_sequence(llama_tokenizer, qwen_tokenizer):
    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.6,
        uld_hybrid_unmatched_weight=0.4,
    )
    loss_fn = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    prompt = "User: Summarize the difference between llamas and alpacas."
    completion = "Assistant: Llamas are taller while alpacas have softer wool."

    student_ids, student_labels, student_offsets = encode_prompt_completion(llama_tokenizer, prompt, completion)
    teacher_ids, teacher_labels, teacher_offsets = encode_prompt_completion(qwen_tokenizer, prompt, completion)

    pad_id_student = llama_tokenizer.pad_token_id
    pad_id_teacher = qwen_tokenizer.pad_token_id
    max_length = max(len(student_ids), len(teacher_ids))

    student_ids = pad_tokens(student_ids, pad_id_student, max_length)
    teacher_ids = pad_tokens(teacher_ids, pad_id_teacher, max_length)
    student_labels = pad_labels(student_labels, max_length)
    teacher_labels = pad_labels(teacher_labels, max_length)
    student_byte_offsets = pad_byte_offsets(student_offsets, max_length, padding_side="right").unsqueeze(0)
    teacher_byte_offsets = pad_byte_offsets(teacher_offsets, max_length, padding_side="right").unsqueeze(0)

    student_input_ids = torch.tensor([student_ids])
    teacher_input_ids = torch.tensor([teacher_ids])
    student_labels = torch.tensor([student_labels])
    teacher_labels = torch.tensor([teacher_labels])

    student_vocab = len(llama_tokenizer)
    teacher_vocab = len(qwen_tokenizer)

    student_logits = torch.randn(1, max_length, student_vocab)
    teacher_logits = torch.randn(1, max_length, teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=student_labels,
        teacher_labels=teacher_labels,
        student_input_ids=student_input_ids,
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=student_byte_offsets,
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)
    assert loss.dim() == 0
    assert loss_fn.last_matched_loss is not None
    assert loss_fn.last_unmatched_loss is not None


def test_uldloss_handles_smollm_student_qwen_teacher_sequence(smollm_tokenizer, qwen_tokenizer):
    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.5,
        uld_hybrid_unmatched_weight=0.5,
    )
    loss_fn = ULDLoss(config, student_tokenizer=smollm_tokenizer, teacher_tokenizer=qwen_tokenizer)

    prompt = "User: Describe SmolLM3 in a sentence."
    completion = "Assistant: SmolLM3 is a compact yet capable language model."

    student_ids, student_labels, student_offsets = encode_prompt_completion(smollm_tokenizer, prompt, completion)
    teacher_ids, teacher_labels, teacher_offsets = encode_prompt_completion(qwen_tokenizer, prompt, completion)

    pad_id_student = smollm_tokenizer.pad_token_id
    pad_id_teacher = qwen_tokenizer.pad_token_id
    max_length = max(len(student_ids), len(teacher_ids))

    student_ids = pad_tokens(student_ids, pad_id_student, max_length)
    teacher_ids = pad_tokens(teacher_ids, pad_id_teacher, max_length)
    student_labels = pad_labels(student_labels, max_length)
    teacher_labels = pad_labels(teacher_labels, max_length)
    student_byte_offsets = pad_byte_offsets(student_offsets, max_length, padding_side="right").unsqueeze(0)
    teacher_byte_offsets = pad_byte_offsets(teacher_offsets, max_length, padding_side="right").unsqueeze(0)

    student_input_ids = torch.tensor([student_ids])
    teacher_input_ids = torch.tensor([teacher_ids])
    student_labels = torch.tensor([student_labels])
    teacher_labels = torch.tensor([teacher_labels])

    student_vocab = len(smollm_tokenizer)
    teacher_vocab = len(qwen_tokenizer)

    student_logits = torch.randn(1, max_length, student_vocab)
    teacher_logits = torch.randn(1, max_length, teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=student_labels,
        teacher_labels=teacher_labels,
        student_input_ids=student_input_ids,
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=student_byte_offsets,
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)
    assert loss.dim() == 0
    assert loss_fn.last_matched_loss is not None
    assert loss_fn.last_unmatched_loss is not None


def test_uldloss_hybrid_config_beta_zero(llama_tokenizer, qwen_tokenizer):
    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.0,
        uld_hybrid_unmatched_weight=1.0,
        uld_crossentropy_weight=0.0,
        uld_distillation_weight=1.0,
        uld_student_temperature=1.0,
        uld_teacher_temperature=1.0,
        temperature=1.0,
        top_p=0.95,
        top_k=0,
        lmbda=1.0,
        beta=0.0,
    )
    loss_fn = ULDLoss(config, student_tokenizer=llama_tokenizer, teacher_tokenizer=qwen_tokenizer)

    prompt = "User: Explain how GOLD handles tokenizer mismatches."
    completion = "Assistant: GOLD merges aligned subwords and applies hybrid ULD loss."

    student_ids, student_labels, student_offsets = encode_prompt_completion(llama_tokenizer, prompt, completion)
    teacher_ids, teacher_labels, teacher_offsets = encode_prompt_completion(qwen_tokenizer, prompt, completion)

    pad_id_student = llama_tokenizer.pad_token_id
    pad_id_teacher = qwen_tokenizer.pad_token_id
    max_length = max(len(student_ids), len(teacher_ids))

    student_ids = pad_tokens(student_ids, pad_id_student, max_length)
    teacher_ids = pad_tokens(teacher_ids, pad_id_teacher, max_length)
    student_labels = pad_labels(student_labels, max_length)
    teacher_labels = pad_labels(teacher_labels, max_length)
    student_byte_offsets = pad_byte_offsets(student_offsets, max_length, padding_side="right").unsqueeze(0)
    teacher_byte_offsets = pad_byte_offsets(teacher_offsets, max_length, padding_side="right").unsqueeze(0)

    student_input_ids = torch.tensor([student_ids])
    teacher_input_ids = torch.tensor([teacher_ids])
    student_labels = torch.tensor([student_labels])
    teacher_labels = torch.tensor([teacher_labels])

    student_vocab = len(llama_tokenizer)
    teacher_vocab = len(qwen_tokenizer)
    torch.manual_seed(0)
    student_logits = torch.randn(1, max_length, student_vocab)
    teacher_logits = torch.randn(1, max_length, teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=student_labels,
        teacher_labels=teacher_labels,
        student_input_ids=student_input_ids,
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=student_byte_offsets,
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)
    assert loss.dim() == 0
    assert loss_fn.last_matched_loss is not None
    assert loss_fn.last_unmatched_loss is not None

    expected = config.uld_hybrid_unmatched_weight * loss_fn.last_unmatched_loss
    torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_vlm_alignment_groups_cover_all_tokens_smolvlm_qwen3vl(smolvlm_processor, qwen3_vl_processor, vlm_examples):
    student_tokenizer = smolvlm_processor.tokenizer
    teacher_tokenizer = qwen3_vl_processor.tokenizer

    collator = DataCollatorForVisionLanguageChatML(processor=smolvlm_processor, max_length=2048)
    batch = collator(vlm_examples)

    config = build_config()
    loss = ULDLoss(config, student_tokenizer=student_tokenizer, teacher_tokenizer=teacher_tokenizer)

    teacher_input_ids, teacher_labels, _, teacher_byte_offsets = _teacher_inputs_from_collator(
        student_tokenizer, teacher_tokenizer, batch
    )

    _assert_alignment_covers_completion(loss, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_build_teacher_vlm_inputs_feeds_images_and_completion_byte_offsets(tmp_path, vlm_dataset, vlm_examples):
    """Cross-architecture VLM ULD must render the teacher prompt through the teacher processor (so it
    actually sees the image via pixel_values) while keeping completion byte offsets relative to the original completion
    text — the coordinate system shared with the student."""
    with pytest.warns(UserWarning, match="Cross-architecture VLM distillation"):
        trainer = GOLDTrainer(
            model=_TINY_SMOLVLM,
            teacher_model=_TINY_QWEN3_VL,
            args=GOLDConfig(output_dir=str(tmp_path), report_to="none", use_uld_loss=True, use_extended_uld=True),
            train_dataset=vlm_dataset,
        )

    images, prompts = trainer._extract_images_and_prompts(vlm_examples)
    completion_texts = _get_assistant_texts(vlm_examples)

    (
        teacher_input_ids,
        teacher_labels,
        teacher_attention_mask,
        teacher_byte_offsets,
        teacher_forward_kwargs,
    ) = trainer._build_teacher_vlm_inputs(completion_texts, images, prompts)

    batch_size = len(vlm_examples)
    seq_len = teacher_input_ids.shape[1]
    assert teacher_input_ids.shape == teacher_labels.shape == teacher_attention_mask.shape
    assert teacher_byte_offsets.shape == (batch_size, seq_len, 2)
    # The teacher actually receives the image, not just text.
    assert "pixel_values" in teacher_forward_kwargs

    backend = trainer._teacher_processor.tokenizer.backend_tokenizer
    for row in range(batch_size):
        completion_positions = teacher_labels[row] != -100
        # The prompt (image placeholders + text) is masked; the completion is supervised.
        assert completion_positions.any()
        assert not completion_positions[0]

        expected_ids, expected_offs = encode_with_byte_offsets(backend, [completion_texts[row]])[0]
        # Completion ids carry their byte offsets; the appended EOS sits at the end of the content.
        content_len = len(completion_texts[row].encode("utf-8"))
        row_completion_ids = teacher_input_ids[row][completion_positions].tolist()
        row_completion_offs = teacher_byte_offsets[row][completion_positions].tolist()
        assert row_completion_ids[: len(expected_ids)] == expected_ids
        assert row_completion_offs[: len(expected_offs)] == [list(off) for off in expected_offs]
        assert row_completion_offs[-1] == [content_len, content_len]


def test_gold_trainer_init_rejects_llm_with_vision_dataset(tmp_path, vlm_dataset):
    """GOLDTrainer should raise ValueError when a text-only model receives a vision dataset."""
    with pytest.raises(ValueError, match="vision-related"):
        GOLDTrainer(
            model=_TINY_QWEN2,
            teacher_model=_TINY_QWEN2,
            args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
            train_dataset=vlm_dataset,
        )


def _get_assistant_texts(examples):
    """Extract assistant text content from examples, handling both plain string and multimodal format."""
    texts = []
    for example in examples:
        content = example["completion"][-1]["content"]
        if isinstance(content, list):
            texts.append("".join(part["text"] for part in content if "text" in part))
        else:
            texts.append(content)
    return texts


def _get_prompt_turn_texts(example):
    texts = []
    for turn in example["prompt"]:
        content = turn["content"]
        if isinstance(content, list):
            text = "\n".join(part["text"] for part in content if isinstance(part, dict) and "text" in part)
        else:
            text = content
        if text:
            texts.append(text)
    return texts


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_vlm_chatml_collator_preserves_completion_smolvlm(smolvlm_processor, qwen3_vl_processor, vlm_examples):
    # 2048 to not truncate the completion tokens
    collator = DataCollatorForVisionLanguageChatML(processor=smolvlm_processor, max_length=2048)
    batch = collator(vlm_examples)

    # Verify basic batch structure
    assert "input_ids" in batch
    assert "labels" in batch
    assert "prompts" in batch
    assert "prompt_attention_mask" in batch
    assert "pixel_values" in batch
    assert "original_prompt_text" in batch
    assert "original_completion_text" in batch

    # Verify completions are preserved in decoded output
    assistant_texts = _get_assistant_texts(vlm_examples)
    decoded_batch = smolvlm_processor.tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=False)
    for decoded, assistant in zip(decoded_batch, assistant_texts, strict=True):
        assert assistant in decoded

    # Verify ULD cross-tokenizer distillation with teacher inputs
    student_tokenizer = smolvlm_processor.tokenizer
    teacher_tokenizer = qwen3_vl_processor.tokenizer

    teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets = _teacher_inputs_from_collator(
        student_tokenizer, teacher_tokenizer, batch
    )
    for completion, assistant in zip(completion_texts, assistant_texts, strict=True):
        assert assistant.strip() in completion
        assert completion.strip()

    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.6,
        uld_hybrid_unmatched_weight=0.4,
    )
    loss_fn = ULDLoss(config, student_tokenizer=student_tokenizer, teacher_tokenizer=teacher_tokenizer)

    _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)

    torch.manual_seed(42)
    student_vocab = len(student_tokenizer)
    teacher_vocab = len(teacher_tokenizer)
    batch_size, seq_len = batch["input_ids"].shape
    student_logits = torch.randn(batch_size, seq_len, student_vocab)
    teacher_logits = torch.randn(batch_size, teacher_input_ids.shape[1], teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=batch["labels"],
        teacher_labels=teacher_labels,
        student_input_ids=batch["input_ids"],
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=batch["byte_offsets"],
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_vlm_chatml_collator_preserves_completion_qwen3vl(smolvlm_processor, qwen3_vl_processor, vlm_examples):
    collator = DataCollatorForVisionLanguageChatML(processor=qwen3_vl_processor, max_length=2048)
    batch = collator(vlm_examples)

    # Verify basic batch structure
    assert "input_ids" in batch
    assert "labels" in batch
    assert "prompts" in batch
    assert "pixel_values" in batch

    # Verify completions are preserved in decoded output
    assistant_texts = _get_assistant_texts(vlm_examples)
    decoded_batch = qwen3_vl_processor.tokenizer.batch_decode(batch["input_ids"], skip_special_tokens=False)
    for decoded, assistant in zip(decoded_batch, assistant_texts, strict=True):
        assert assistant in decoded

    # Verify ULD cross-tokenizer distillation with teacher inputs
    student_tokenizer = qwen3_vl_processor.tokenizer
    teacher_tokenizer = smolvlm_processor.tokenizer

    teacher_input_ids, teacher_labels, completion_texts, teacher_byte_offsets = _teacher_inputs_from_collator(
        student_tokenizer, teacher_tokenizer, batch
    )
    for completion, assistant in zip(completion_texts, assistant_texts, strict=True):
        assert assistant.strip() in completion
        assert completion.strip()

    config = build_config(
        uld_use_hybrid_loss=True,
        uld_hybrid_matched_weight=0.6,
        uld_hybrid_unmatched_weight=0.4,
    )
    loss_fn = ULDLoss(config, student_tokenizer=student_tokenizer, teacher_tokenizer=teacher_tokenizer)

    _assert_alignment_covers_completion(loss_fn, batch, teacher_input_ids, teacher_labels, teacher_byte_offsets)

    torch.manual_seed(43)
    student_vocab = len(student_tokenizer)
    teacher_vocab = len(teacher_tokenizer)
    batch_size, seq_len = batch["input_ids"].shape
    student_logits = torch.randn(batch_size, seq_len, student_vocab)
    teacher_logits = torch.randn(batch_size, teacher_input_ids.shape[1], teacher_vocab)

    loss = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        student_labels=batch["labels"],
        teacher_labels=teacher_labels,
        student_input_ids=batch["input_ids"],
        teacher_input_ids=teacher_input_ids,
        student_byte_offsets=batch["byte_offsets"],
        teacher_byte_offsets=teacher_byte_offsets,
    )

    assert torch.isfinite(loss)


def test_vlm_collator_row_chat_template_kwargs_override_trainer_ones(smolvlm_processor, vlm_examples):
    examples = copy.deepcopy(vlm_examples)
    examples[0]["chat_template_kwargs"] = {"marker": "ROWMARKER"}
    collator = DataCollatorForVisionLanguageChatML(
        processor=smolvlm_processor,
        max_length=2048,
        chat_template="{{ marker }}" + smolvlm_processor.chat_template,
    )
    collator.chat_template_kwargs = {"marker": "TRAINERMARKER"}

    batch = collator(examples)

    decoded = smolvlm_processor.tokenizer.batch_decode(batch["input_ids"])
    assert "ROWMARKER" in decoded[0] and "TRAINERMARKER" not in decoded[0]
    assert "TRAINERMARKER" in decoded[1]


def test_vlm_collator_label_masking_and_prompt_truncation(smolvlm_processor, vlm_examples):
    """Verify that the VLM collator:
    1. Masks prompt and padding tokens in labels, leaves completion tokens unmasked.
    2. Truncates `prompts`/`prompt_attention_mask` to `max_length` (keeping the start, matching SFT/DPO VLM truncation)
       so on-policy `model.generate(input_ids=inputs["prompts"])` never exceeds `max_length`."""
    collator = DataCollatorForVisionLanguageChatML(processor=smolvlm_processor, max_length=2048)
    batch = collator(copy.deepcopy(vlm_examples))

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch["attention_mask"]

    for i in range(input_ids.shape[0]):
        # Padding tokens (attention_mask == 0) must be masked in labels
        padding_positions = attention_mask[i] == 0
        assert (labels[i][padding_positions] == -100).all(), "Padding tokens should be masked with -100"

        # There must be at least one non-masked label (completion token)
        completion_positions = labels[i] != -100
        assert completion_positions.any(), "Each example must have at least one completion token in labels"

        # Completion labels must match the corresponding input_ids
        assert (labels[i][completion_positions] == input_ids[i][completion_positions]).all(), (
            "Unmasked labels must match input_ids"
        )

        # Prompt tokens (attended but masked in labels) must exist — the prompt is never empty
        prompt_positions = (attention_mask[i] == 1) & (labels[i] == -100)
        assert prompt_positions.any(), "Each example must have masked prompt tokens"

    # Truncation: prompt tensors must be truncated to max_length, keeping the start
    full_prompt_len = batch["prompts"].shape[1]
    short_max_length = max(1, full_prompt_len - 1)
    collator_short = DataCollatorForVisionLanguageChatML(processor=smolvlm_processor, max_length=short_max_length)
    short_batch = collator_short(copy.deepcopy(vlm_examples))

    assert short_batch["prompts"].shape[1] <= short_max_length, (
        f"prompts tensor should be truncated to max_length={short_max_length}, "
        f"got shape[1]={short_batch['prompts'].shape[1]}"
    )
    assert short_batch["prompt_attention_mask"].shape[1] <= short_max_length, (
        f"prompt_attention_mask should be truncated to max_length={short_max_length}, "
        f"got shape[1]={short_batch['prompt_attention_mask'].shape[1]}"
    )
    # Keep the start of the tensor (preserves image tokens at the start of the prompt)
    assert torch.equal(short_batch["prompts"], batch["prompts"][:, :short_max_length])
    assert torch.equal(short_batch["prompt_attention_mask"], batch["prompt_attention_mask"][:, :short_max_length])


def test_vlm_collator_original_text_is_untemplated(smolvlm_processor, vlm_examples):
    """`original_*_text` must be free of the student's chat-template markers.

    Cross-tokenizer ULD distillation re-renders the prompt through the teacher's chat template and concatenates the
    stored completion. If the stored completion still carries the student's special tokens (e.g., ``<|im_end|>``, role
    headers), the teacher tokenizer will tokenize them as regular text, producing spurious teacher tokens and incorrect
    teacher logits.
    """
    collator = DataCollatorForVisionLanguageChatML(processor=smolvlm_processor, max_length=2048)
    batch = collator(copy.deepcopy(vlm_examples))

    student_tokenizer = smolvlm_processor.tokenizer
    student_specials = [tok for tok in student_tokenizer.all_special_tokens if tok and tok.strip()]

    assert "original_prompt_text" in batch
    assert "original_completion_text" in batch
    assert len(batch["original_prompt_text"]) == len(vlm_examples)
    assert len(batch["original_completion_text"]) == len(vlm_examples)

    expected_assistant_texts = _get_assistant_texts(vlm_examples)
    for raw_completion, assistant_text in zip(
        batch["original_completion_text"], expected_assistant_texts, strict=True
    ):
        assert assistant_text.strip() in raw_completion
        for special in student_specials:
            assert special not in raw_completion, (
                f"original_completion_text leaked student special token {special!r}: {raw_completion!r}"
            )

    for raw_prompt, example in zip(batch["original_prompt_text"], vlm_examples, strict=True):
        prompt_turn_texts = _get_prompt_turn_texts(example)
        for text in prompt_turn_texts:
            assert text.strip() in raw_prompt
        if len(prompt_turn_texts) > 1:
            assert "\n".join(prompt_turn_texts) == raw_prompt
            assert "".join(prompt_turn_texts) != raw_prompt
        for special in student_specials:
            assert special not in raw_prompt, (
                f"original_prompt_text leaked student special token {special!r}: {raw_prompt!r}"
            )


def test_gold_trainer_init_rejects_non_vlm_teacher(tmp_path, vlm_dataset):
    """GOLDTrainer should raise ValueError when the student is a VLM but the instantiated teacher is not."""
    teacher_model = AutoModelForCausalLM.from_pretrained(_TINY_QWEN2)

    with pytest.raises(ValueError, match="VLM distillation requires both student and teacher"):
        GOLDTrainer(
            model=_TINY_SMOLVLM,
            teacher_model=teacher_model,
            args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
            train_dataset=vlm_dataset,
        )


def test_gold_trainer_init_rejects_keep_end_truncation_for_vlm(tmp_path, vlm_dataset):
    """GOLDTrainer should raise ValueError when truncation_mode='keep_end' is used with a VLM."""
    with pytest.warns(FutureWarning, match="keep_end.*deprecated"):
        training_args = GOLDConfig(output_dir=str(tmp_path), report_to="none", truncation_mode="keep_end")
    with pytest.raises(ValueError, match="`truncation_mode='keep_end'` is not supported for vision-language models"):
        GOLDTrainer(
            model=_TINY_SMOLVLM,
            teacher_model=_TINY_SMOLVLM,
            args=training_args,
            train_dataset=vlm_dataset,
        )


def test_gold_trainer_vlm_vllm_init_uses_identity_collator(monkeypatch, tmp_path, vlm_dataset):
    """When a VLM processor is used with lmbda > 0 and use_vllm=True, GOLDTrainer should use the identity collator
    and store a _vlm_collator for on-the-fly collation. vLLM should be initialized with max_model_length from args.
    """
    captured = {}

    # Stand in for vLLM, which cannot run here
    class CapturingVLLMGeneration:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", CapturingVLLMGeneration)

    trainer = GOLDTrainer(
        model=_TINY_SMOLVLM,
        teacher_model=_TINY_SMOLVLM,
        args=GOLDConfig(
            output_dir=str(tmp_path), report_to="none", max_length=128, max_completion_length=16, use_vllm=True
        ),
        train_dataset=vlm_dataset,
    )

    assert captured["max_model_length"] == 128
    # VLM-specific: identity collator + _vlm_collator for on-the-fly use
    assert trainer.data_collator is identity
    assert isinstance(trainer._vlm_collator, DataCollatorForVisionLanguageChatML)


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_cross_architecture_vlm_without_uld_raises_error(tmp_path, vlm_dataset):
    """When student and teacher have different model_type and use_uld_loss=False, GOLDTrainer should raise
    a ValueError telling the user to enable ULD loss."""
    with pytest.warns(UserWarning, match="Cross-architecture VLM distillation"):
        with pytest.raises(ValueError, match="Cross-architecture VLM distillation.*Enable ULD or X-Token"):
            GOLDTrainer(
                model=_TINY_SMOLVLM,
                teacher_model=_TINY_QWEN3_VL,
                args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
                train_dataset=vlm_dataset,
            )


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_cross_architecture_vlm_with_uld_sets_teacher_processor(tmp_path, vlm_dataset):
    """When student and teacher have different model_type and use_uld_loss=True, GOLDTrainer should store
    the teacher's processor and emit a warning about cross-architecture distillation."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = GOLDTrainer(
            model=_TINY_SMOLVLM,
            teacher_model=_TINY_QWEN3_VL,
            args=GOLDConfig(output_dir=str(tmp_path), report_to="none", use_uld_loss=True),
            train_dataset=vlm_dataset,
        )

    # The teacher's own processor and tokenizer are used for cross-architecture
    assert trainer._teacher_processor.tokenizer.name_or_path == _TINY_QWEN3_VL
    assert trainer.teacher_tokenizer is trainer._teacher_processor.tokenizer
    assert trainer._is_cross_architecture_vlm is True

    # A cross-architecture warning should have been emitted
    cross_arch_warnings = [w for w in caught if "Cross-architecture VLM distillation" in str(w.message)]
    assert len(cross_arch_warnings) == 1
    assert "smolvlm" in str(cross_arch_warnings[0].message)
    assert "qwen3_vl" in str(cross_arch_warnings[0].message)

    # Identity collator and VLM collator should still be set
    assert trainer.data_collator is identity
    assert trainer._vlm_collator is not None


def test_same_architecture_vlm_no_teacher_processor(tmp_path, vlm_dataset):
    """When student and teacher have the same model_type, GOLDTrainer should not load a teacher processor."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer = GOLDTrainer(
            model=_TINY_SMOLVLM,
            teacher_model=_TINY_SMOLVLM,
            args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
            train_dataset=vlm_dataset,
        )

    # _teacher_processor should be None for same architecture (zero overhead)
    assert trainer._teacher_processor is None
    assert trainer._is_cross_architecture_vlm is False

    # No cross-architecture warning should have been emitted
    cross_arch_warnings = [w for w in caught if "Cross-architecture VLM distillation" in str(w.message)]
    assert len(cross_arch_warnings) == 0

    # Identity collator and VLM collator should still be set
    assert trainer.data_collator is identity
    assert trainer._vlm_collator is not None


@pytest.mark.parametrize("loss_type", ["uld", "p_kl", "h_kl"])
def test_same_architecture_vlm_cross_tokenizer_loss_sets_teacher_processor(tmp_path, vlm_dataset, loss_type):
    """Cross-tokenizer losses use the teacher processor even when the model type matches."""
    trainer = GOLDTrainer(
        model=_TINY_SMOLVLM,
        teacher_model=_TINY_SMOLVLM,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            report_to="none",
            lmbda=0.0,
            max_length=_VLM_SMOKE_MAX_LENGTH,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            dataloader_drop_last=True,
            use_uld_loss=loss_type == "uld",
            xtoken_loss_type="none" if loss_type == "uld" else loss_type,
            xtoken_projection_matrix_path=str(tmp_path / "projection.pt"),
        ),
        train_dataset=vlm_dataset,
    )

    assert trainer._teacher_processor.tokenizer.name_or_path == _TINY_SMOLVLM
    assert trainer._is_cross_architecture_vlm is False
    assert trainer.teacher_tokenizer is trainer._teacher_processor.tokenizer
    assert trainer.data_collator is identity
    assert trainer._vlm_collator is not None

    if loss_type != "uld":
        batches, count = trainer.get_batch_samples(iter(trainer.get_train_dataloader()), 2, trainer.accelerator.device)
        assert count > 0
        assert trainer._xtoken_loss_counts[1] > 0
        assert all("_gold_vlm_lazy_examples" in inputs for inputs in trainer._buffered_inputs)
        first_slice = trainer._prepare_inputs(batches[0])
        assert "_raw_images" in first_slice
        assert "_gold_vlm_lazy_examples" in trainer._buffered_inputs[1]


def _gold_vlm_trainer(tmp_path, vlm_dataset, **config_kwargs):
    return GOLDTrainer(
        model=_TINY_SMOLVLM,
        teacher_model=_TINY_SMOLVLM,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", **config_kwargs),
        train_dataset=vlm_dataset,
    )


def test_same_architecture_vlm_uld_preserves_raw_images_for_teacher_processor(tmp_path, vlm_dataset):
    trainer = _gold_vlm_trainer(tmp_path, vlm_dataset, use_uld_loss=True, lmbda=0.0, gradient_accumulation_steps=2)
    trainer.model.train()
    generation_batch = [dict(vlm_dataset[0]), dict(vlm_dataset[1])]
    expected_prompt = prepare_multimodal_messages(
        copy.deepcopy(generation_batch[0]["prompt"]), images=[generation_batch[0]["image"]]
    )

    first_slice = trainer._prepare_inputs(generation_batch)

    assert first_slice["_raw_images"] == [[generation_batch[0]["image"]]]
    assert first_slice["_raw_prompts"] == [expected_prompt]
    assert "_gold_vlm_raw_images" in trainer._buffered_inputs[1]
    assert "_gold_vlm_raw_prompts" in trainer._buffered_inputs[1]


def test_on_policy_vlm_vllm_does_not_duplicate_repeated_sampler_batch(monkeypatch, tmp_path, vlm_dataset):
    """The VLM vLLM path must rely on RepeatSampler for `num_generations` duplication.

    `VLLMGeneration.generate` expects the incoming prompt batch to already contain the repeated prompt entries,
    matching the text-only path. Duplicating here again would produce `num_generations ** 2` completions.
    """
    num_generations = 3
    num_slices = 2
    received = {}

    # Stand in for vLLM, which cannot run here
    class RecordingVLLMGeneration:
        def __init__(self, processing_class, **kwargs):
            self.eos_token_id = processing_class.tokenizer.eos_token_id

        def sync_weights(self):
            pass

        def sleep(self):
            pass

        def generate(self, prompts, images, num_generations):
            received["prompts"] = prompts
            received["images"] = images
            return None, [[100 + i, self.eos_token_id] for i in range(len(prompts))], None, None, None

    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", RecordingVLLMGeneration)
    trainer = GOLDTrainer(
        model=_TINY_SMOLVLM,
        teacher_model=_TINY_SMOLVLM,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            report_to="none",
            use_vllm=True,
            num_generations=num_generations,
            lmbda=1.0,
            per_device_train_batch_size=num_generations,
            gradient_accumulation_steps=num_slices,
            max_length=None,
            max_completion_length=4,
        ),
        train_dataset=vlm_dataset,
    )
    trainer._buffered_inputs = {}
    trainer._buffered_text_logs = {}

    unique_examples = [dict(vlm_dataset[i]) for i in range(num_slices)]
    sampler = RepeatSampler(
        unique_examples, mini_repeat_count=num_generations, batch_size=len(unique_examples), shuffle=False
    )
    sampled_examples = [unique_examples[i] for i in sampler]
    raw_slices = [sampled_examples[i : i + num_generations] for i in range(0, len(sampled_examples), num_generations)]
    on_policy_indices = list(range(num_slices))

    trainer._generate_on_policy_vlm_raw(raw_slices, on_policy_indices)

    total_sampled_prompts = num_slices * num_generations
    assert len(received["prompts"]) == total_sampled_prompts
    assert len(received["images"]) == total_sampled_prompts
    # Each prompt arrives once per generation, already repeated by the sampler, not duplicated again
    for i, prompt in enumerate(received["prompts"]):
        assert prompt == received["prompts"][i - i % num_generations]

    # Buffers populated for every on-policy slice; the synthetic examples are collated only when consumed
    for slice_idx in on_policy_indices:
        assert "_gold_vlm_lazy_examples" in trainer._buffered_inputs[slice_idx]
        _, completion_texts = trainer._buffered_text_logs[slice_idx]
        assert len(completion_texts) == num_generations

    first_slice = trainer._materialize_vlm_slice(trainer._buffered_inputs[0])
    eos_token = trainer.processing_class.tokenizer.eos_token
    assert first_slice["input_ids"].shape[0] == num_generations
    assert first_slice["original_prompt_text"] == [unique_examples[0]["prompt"][0]["content"]] * num_generations
    assert all(completion.endswith(eos_token) for completion in first_slice["original_completion_text"])


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
)
@require_response_parsing
def test_on_policy_vlm_vllm_tool_rollout_collates(monkeypatch, tmp_path, vlm_dataset):
    # The tool rollout prompts already hold their images, and the row still has its image column: collating the
    # rollout must not fill the images in twice.
    class ToolCallingVLLMGeneration:
        def __init__(self, processing_class, **kwargs):
            self.tokenizer = processing_class.tokenizer
            self.tool_response_id = self.tokenizer.convert_tokens_to_ids("<tool_response>")

        def sync_weights(self):
            pass

        def sleep(self):
            pass

        def generate(self, prompts, images, num_generations):
            tool_call = '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}}\n</tool_call><|im_end|>'
            completion_ids = [
                self.tokenizer.encode("Done!<|im_end|>" if self.tool_response_id in prompt else tool_call)
                for prompt in prompts
            ]
            return None, completion_ids, None, None, None

    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", ToolCallingVLLMGeneration)
    trainer = GOLDTrainer(
        model=_TINY_QWEN3_VL,
        teacher_model=_TINY_QWEN3_VL,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            report_to="none",
            use_vllm=True,
            vllm_mode="server",
            lmbda=1.0,
            max_completion_length=128,
        ),
        train_dataset=vlm_dataset,
        tools=[multiply],
    )
    trainer._buffered_inputs = [None]
    trainer._buffered_text_logs = [None]

    trainer._generate_on_policy_vlm_raw([[dict(vlm_dataset[0])]], [0])
    batch = trainer._materialize_vlm_slice(trainer._buffered_inputs[0])

    supervised = trainer.processing_class.tokenizer.decode(batch["input_ids"][0][batch["labels"][0] != -100])
    assert '"multiply"' in supervised and "Done!" in supervised
    assert "12" not in supervised  # the tool result is masked


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.23.0"),
    reason="transformers<5.23 ignores return_tensors=None in apply_chat_template (huggingface/transformers#50103)",
)
def test_on_policy_vlm_vllm_prompts_of_different_lengths(monkeypatch, tmp_path):
    # Stand in for vLLM, which cannot run here
    class RecordingVLLMGeneration:
        def __init__(self, processing_class, **kwargs):
            self.eos_token_id = processing_class.tokenizer.eos_token_id

        def sync_weights(self):
            pass

        def sleep(self):
            pass

        def generate(self, prompts, images, num_generations):
            return None, [[100, self.eos_token_id] for _ in prompts], None, None, None

    monkeypatch.setattr(gold_trainer_module, "is_vllm_available", lambda: True)
    monkeypatch.setattr(gold_trainer_module, "VLLMGeneration", RecordingVLLMGeneration)
    dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_completion", split="train")
    dataset = dataset.select([0, 6])  # two prompts of different token lengths
    trainer = GOLDTrainer(
        model="trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
        teacher_model="trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
        args=GOLDConfig(
            output_dir=str(tmp_path),
            report_to="none",
            use_vllm=True,
            lmbda=1.0,
            per_device_train_batch_size=2,  # both prompts in the same batch
            max_length=None,
            max_completion_length=4,
            max_steps=1,
        ),
        train_dataset=dataset,
    )

    trainer.train()

    assert trainer.state.log_history[-1]["train_loss"] is not None


def test_vlm_uld_custom_collator_missing_raw_fields_raises_clear_error(tmp_path, vlm_dataset):
    trainer = _gold_vlm_trainer(tmp_path, vlm_dataset, use_uld_loss=True)
    device = trainer.accelerator.device

    inputs = {
        "input_ids": torch.ones(1, 2, dtype=torch.long, device=device),
        "attention_mask": torch.ones(1, 2, dtype=torch.long, device=device),
        "original_prompt_text": ["prompt"],
        "original_completion_text": ["completion"],
    }

    with pytest.raises(ValueError, match="requires `_raw_images` and `_raw_prompts`"):
        trainer.compute_loss(trainer.model, inputs)


def test_off_policy_vlm_collates_only_consumed_slice(tmp_path, vlm_dataset):
    trainer = _gold_vlm_trainer(tmp_path, vlm_dataset, lmbda=0.0, gradient_accumulation_steps=2)
    trainer.model.train()
    generation_batch = [dict(vlm_dataset[i]) for i in [0, 1, 2, 0]]

    first_slice = trainer._prepare_inputs(generation_batch)

    assert first_slice["input_ids"].shape[0] == 2
    # The second slice stays raw until it is consumed
    assert "_gold_vlm_lazy_examples" in trainer._buffered_inputs[1]

    second_slice = trainer._prepare_inputs(generation_batch)

    assert second_slice["input_ids"].shape[0] == 2
    assert "_gold_vlm_lazy_examples" not in trainer._buffered_inputs[1]


def test_eval_vlm_collates_raw_batch_off_policy(tmp_path, vlm_dataset):
    """VLM eval (identity collator yields raw dicts) must collate off-policy in `_prepare_inputs`.

    Regression test for the eval crash: the inherited path indexed the raw `list[dict]`. Eval must run the VLM collator
    over the whole batch (no slicing, no buffering, no generation).
    """
    trainer = _gold_vlm_trainer(tmp_path, vlm_dataset)
    trainer.model.eval()
    generation_batch = [dict(vlm_dataset[i]) for i in range(3)]

    inputs = trainer._prepare_inputs(generation_batch)

    # The whole eval batch is collated once (no per-accumulation-step slicing) into a tensor dict.
    assert inputs["input_ids"].shape[0] == len(generation_batch)
    assert "pixel_values" in inputs
    # Off-policy only: no generation occurred, so no on-policy buffer state was created.
    assert trainer._buffered_inputs is None


def test_eval_vlm_attaches_raw_images_for_teacher_processor(tmp_path, vlm_dataset):
    """When a teacher processor is configured (cross-arch / ULD), eval must attach raw images and prompts."""
    trainer = _gold_vlm_trainer(tmp_path, vlm_dataset, use_uld_loss=True)
    trainer.model.eval()
    generation_batch = [dict(vlm_dataset[0]), dict(vlm_dataset[1])]
    expected_prompts = [
        prepare_multimodal_messages(copy.deepcopy(example["prompt"]), images=[example["image"]])
        for example in generation_batch
    ]

    inputs = trainer._prepare_inputs(generation_batch)

    assert inputs["_raw_images"] == [[example["image"]] for example in generation_batch]
    assert inputs["_raw_prompts"] == expected_prompts


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.0.0"),
    reason="LFM2.5-VL requires transformers>=5.0.0",
)
def test_on_policy_vlm_without_vllm_collates_only_consumed_slice(tmp_path, vlm_dataset):
    # LFM2-VL's processor returns `spatial_shapes`, which generation needs alongside the pixel values
    trainer = GOLDTrainer(
        model=_TINY_LFM2_VL,
        teacher_model=_TINY_LFM2_VL,
        args=GOLDConfig(
            output_dir=str(tmp_path), report_to="none", gradient_accumulation_steps=2, max_completion_length=2
        ),
        train_dataset=vlm_dataset,
    )
    trainer.model.train()
    # As at the second accumulation step, with both slices still to generate
    trainer._buffered_inputs = [None, None]
    trainer._buffered_text_logs = [None, None]
    trainer._step = 1
    raw_slices = [[dict(vlm_dataset[0])], [dict(vlm_dataset[1])]]

    trainer._generate_on_policy_vlm_raw(raw_slices, [0, 1])

    assert "_gold_vlm_on_policy_raw_examples" in trainer._buffered_inputs[0]
    assert "_gold_vlm_on_policy_raw_examples" in trainer._buffered_inputs[1]

    consumed_slice = trainer._prepare_inputs(raw_slices)

    prompt_length = consumed_slice["prompts"].shape[1]
    completion_ids = consumed_slice["input_ids"][0, prompt_length:]
    assert 1 <= len(completion_ids) <= 2
    assert "spatial_shapes" in consumed_slice
    assert consumed_slice["original_prompt_text"] == [vlm_dataset[1]["prompt"][0]["content"]]
    # Special tokens (e.g., EOS) are kept so the text matches the supervised tokens that `byte_offsets`/ULD align on.
    assert consumed_slice["original_completion_text"] == [
        trainer.processing_class.decode(completion_ids, skip_special_tokens=False)
    ]
    assert "_gold_vlm_on_policy_raw_examples" in trainer._buffered_inputs[0]
    assert "_gold_vlm_on_policy_raw_examples" not in trainer._buffered_inputs[1]


def test_model_forward_kwargs_preserve_processor_tensor_fields(tmp_path, vlm_dataset):
    trainer = GOLDTrainer(
        model=_TINY_SMOLVLM,
        teacher_model=_TINY_SMOLVLM,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none"),
        train_dataset=vlm_dataset,
    )
    inputs = {
        "input_ids": torch.ones(1, 2, dtype=torch.long),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
        "labels": torch.ones(1, 2, dtype=torch.long),
        "prompts": torch.ones(1, 1, dtype=torch.long),
        "prompt_attention_mask": torch.ones(1, 1, dtype=torch.long),
        "completion_mask": torch.ones(1, 2, dtype=torch.long),
        "assistant_masks": torch.ones(1, 2, dtype=torch.long),
        "original_prompt_text": ["prompt"],
        "_raw_images": [vlm_dataset[0]["image"]],
        "pixel_values": torch.zeros(1, 3, 2, 2),
        "spatial_shapes": torch.tensor([[2, 2]], dtype=torch.long),
        "custom_processor_tensor": torch.tensor([1]),
        "token_type_ids": torch.zeros(1, 2, dtype=torch.long),
    }

    kwargs = trainer._get_model_forward_kwargs(inputs)

    assert set(kwargs) == {
        "pixel_values",
        "spatial_shapes",
        "custom_processor_tensor",
        "token_type_ids",
    }
    assert set(trainer._get_model_forward_kwargs(inputs, exclude=("token_type_ids",))) == {
        "pixel_values",
        "spatial_shapes",
        "custom_processor_tensor",
    }


# End-to-end smoke tests: load tiny real VLMs from trl-internal-testing and run a single
# off-policy training step (use_vllm=False, lmbda=0.0 → deterministic gold-completion path).

_TINY_QWEN3_VL = "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration"
_TINY_SMOLVLM = "trl-internal-testing/tiny-SmolVLMForConditionalGeneration"
_TINY_LFM2_VL = "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5"
_VLM_SMOKE_MAX_LENGTH = 4096


@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_vlm_jsd_same_family_train_step_smoke(tmp_path, vlm_dataset):
    """Same-family VLM (tiny Qwen3-VL → tiny Qwen3-VL) runs one off-policy JSD step with a finite loss."""
    student = AutoModelForImageTextToText.from_pretrained(_TINY_QWEN3_VL, dtype=torch.bfloat16)
    teacher = AutoModelForImageTextToText.from_pretrained(_TINY_QWEN3_VL, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(_TINY_QWEN3_VL)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    args = GOLDConfig(
        output_dir=str(tmp_path),
        report_to="none",
        bf16=True,
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_completion_length=8,
        max_length=_VLM_SMOKE_MAX_LENGTH,
        lmbda=0.0,
        beta=0.5,
        temperature=1.0,
        num_generations=1,
        use_vllm=False,
        use_uld_loss=False,
        log_completions=False,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        dataloader_drop_last=True,
    )

    trainer = GOLDTrainer(
        model=student,
        teacher_model=teacher,
        args=args,
        train_dataset=vlm_dataset,
        processing_class=processor,
    )
    train_output = trainer.train()
    assert torch.isfinite(torch.tensor(train_output.training_loss))


def test_generation_suppresses_image_token(tmp_path, vlm_dataset):
    # Gemma3: its processor's `image_token_id` is not the placeholder token, unlike its config's
    trainer = GOLDTrainer(
        model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
        teacher_model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", use_uld_loss=False),
        train_dataset=vlm_dataset,
    )

    assert trainer.generation_config.suppress_tokens == [trainer.model.config.image_token_id]


def test_generation_suppresses_vision_start_token(tmp_path, vlm_dataset):
    # transformers<5.3.0 crashes when a completion ends with <|vision_start|> (see #8163)
    trainer = GOLDTrainer(
        model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
        teacher_model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", use_uld_loss=False),
        train_dataset=vlm_dataset,
    )

    expected = [trainer.model.config.image_token_id]
    if Version(transformers.__version__) < Version("5.3.0"):
        expected.append(trainer.model.config.vision_start_token_id)
    assert trainer.generation_config.suppress_tokens == expected


_TINY_LLAMA = "trl-internal-testing/tiny-LlamaForCausalLM-3.2"
_TINY_SMOLLM3 = "trl-internal-testing/tiny-SmolLM3ForCausalLM"


@pytest.mark.xfail(
    condition=Version("5.20.1") <= Version(transformers.__version__) < Version("5.21.0"),
    reason="SmolVLM forward with images is broken in transformers>=5.20.1,<5.21 (see #7790)",
    strict=True,
)
@pytest.mark.skipif(
    Version(transformers.__version__) < Version("4.57.0"),
    reason="Qwen3-VL series were introduced in transformers-4.57.0",
)
def test_vlm_uld_cross_arch_train_step_smoke(tmp_path, vlm_dataset):
    """Cross-arch VLM (tiny SmolVLM student → tiny Qwen3-VL teacher) runs one off-policy ULD step.

    Exercises `_build_teacher_vlm_inputs` (teacher rendered through its own processor), the separate teacher image
    forward, and byte-offset ULD alignment on real logits, ending in a finite loss.
    """
    student = AutoModelForImageTextToText.from_pretrained(_TINY_SMOLVLM, dtype=torch.bfloat16)
    teacher = AutoModelForImageTextToText.from_pretrained(_TINY_QWEN3_VL, dtype=torch.bfloat16)
    processor = AutoProcessor.from_pretrained(_TINY_SMOLVLM)
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    args = GOLDConfig(
        output_dir=str(tmp_path),
        report_to="none",
        bf16=True,
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        max_completion_length=8,
        max_length=_VLM_SMOKE_MAX_LENGTH,
        lmbda=0.0,
        beta=0.5,
        temperature=1.0,
        num_generations=1,
        use_vllm=False,
        use_uld_loss=True,
        uld_crossentropy_weight=0.5,
        uld_distillation_weight=0.5,
        log_completions=False,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        dataloader_drop_last=True,
    )

    with pytest.warns(UserWarning, match="Cross-architecture VLM distillation"):
        trainer = GOLDTrainer(
            model=student,
            teacher_model=teacher,
            args=args,
            train_dataset=vlm_dataset,
            processing_class=processor,
        )
    train_output = trainer.train()
    assert torch.isfinite(torch.tensor(train_output.training_loss))


_TINY_QWEN2 = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
_TINY_QWEN2_REVISION = "8913f5819566"


def _uld_revision_trainer(tmp_path, teacher_tokenizer_name_or_path):
    args = GOLDConfig(
        output_dir=str(tmp_path),
        report_to="none",
        use_vllm=False,
        use_uld_loss=True,
        teacher_model_revision=_TINY_QWEN2_REVISION,
        teacher_tokenizer_name_or_path=teacher_tokenizer_name_or_path,
    )
    return GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=args,
        train_dataset=load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train[:3]"),
    )


def test_uld_teacher_tokenizer_keeps_the_teacher_revision_within_one_repo(tmp_path):
    trainer = _uld_revision_trainer(tmp_path, _TINY_QWEN2)

    assert len(trainer.teacher_tokenizer.chat_template) == 2558


def test_uld_teacher_tokenizer_drops_the_teacher_revision_across_repos(tmp_path):
    """A teacher commit exists only in the teacher's own repo, so pointing ULD's cross-tokenizer setup at another
    repo must not carry it over: `revision` would 404 there.
    """
    trainer = _uld_revision_trainer(tmp_path, _TINY_LLAMA)

    assert trainer.teacher_tokenizer.name_or_path == _TINY_LLAMA


def test_generalized_jsd_loss_with_bfloat16_student_and_teacher():
    generator = torch.Generator().manual_seed(42)
    student = torch.randn(1, 2, 151936, generator=generator).to(torch.bfloat16).requires_grad_()
    teacher = (student.detach().float() + 0.05 * torch.randn(1, 2, 151936, generator=generator)).to(torch.bfloat16)
    loss = GOLDTrainer.generalized_jsd_loss(student, teacher, beta=0.5)
    expected = GOLDTrainer.generalized_jsd_loss(student.float(), teacher.float(), beta=0.5)
    assert loss.item() >= 0
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-8)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


class TestGOLDTrainerLoss(TrlTestCase):
    def setup_method(self):
        self.model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def test_loss_with_bfloat16_teacher_logits(self):
        dataset = Dataset.from_dict(
            {"messages": [[{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there"}]]}
        )
        trainer = GOLDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=GOLDConfig(output_dir=self.tmp_dir, use_cpu=True, bf16=False, report_to="none"),
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )
        trainer.model.eval()
        trainer.teacher_model.to(dtype=torch.bfloat16)
        batch = trainer.data_collator([trainer.train_dataset[0]])
        with torch.no_grad():
            student_logits = trainer.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            teacher_logits = trainer.teacher_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            assert teacher_logits.dtype == torch.bfloat16
            expected = trainer.generalized_jsd_loss(
                student_logits=student_logits[:, :-1, :],
                teacher_logits=teacher_logits[:, :-1, :].float(),
                labels=batch["labels"][:, 1:],
                beta=trainer.beta,
                temperature=trainer.temperature,
            )
            actual = trainer.compute_loss(trainer.model, batch)
        torch.testing.assert_close(actual, expected)

    def test_loss_normalizes_by_num_items_in_batch(self):
        # When `num_items_in_batch` is passed (as under gradient accumulation), the JSD loss must be reduced as
        # sum / num_items_in_batch rather than the local per-microbatch mean. The batch uses variable-length prompts
        # to ensure the loss covers every valid completion token instead of slicing by the batch-max prompt width.
        # See issue #4719. The ULD path has its own normalization and is not covered here.
        dataset = Dataset.from_dict(
            {
                "messages": [
                    [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there, how are you?"}],
                    [
                        {"role": "user", "content": "Please explain in detail the theory of general relativity"},
                        {"role": "assistant", "content": "OK"},
                    ],
                ]
            }
        )
        trainer = GOLDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=GOLDConfig(
                output_dir=self.tmp_dir,
                report_to="none",
                per_device_train_batch_size=2,
                max_length=64,
                max_completion_length=20,
                use_cpu=True,
                bf16=False,
            ),
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )

        # Diverge the teacher from the student so JSD is well above fp noise (else the loss is identically 0).
        torch.manual_seed(0)
        with torch.no_grad():
            for p in trainer.teacher_model.parameters():
                p.add_(0.5 * torch.randn_like(p))

        device = next(trainer.model.parameters()).device
        batch = trainer.data_collator([trainer.train_dataset[i] for i in range(2)])
        batch = {k: v.to(device) for k, v in batch.items() if isinstance(v, torch.Tensor)}

        prompt_width = batch["prompts"].shape[1]
        old_prompt_width_count = (batch["labels"][:, prompt_width:] != -100).sum()
        num_valid = (batch["labels"] != -100).sum()

        # Prove this batch exposes the regression: the old prompt-width slice would miss valid completion labels.
        assert prompt_width > (batch["labels"][0] != -100).nonzero()[0].item()
        assert num_valid > old_prompt_width_count

        trainer.model.eval()
        with torch.no_grad():
            loss_mean = trainer.compute_loss(trainer.model, batch)  # num_items_in_batch=None -> local mean
            loss_global = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid)

        # With num_items_in_batch equal to the local valid-token count, sum/N equals the local mean.
        torch.testing.assert_close(loss_global, loss_mean, rtol=1e-4, atol=1e-6)

        # Doubling the global count exactly halves the loss (sum / num_items is linear in 1/num_items).
        loss_double = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid * 2)
        torch.testing.assert_close(loss_double, loss_mean / 2, rtol=1e-4, atol=1e-6)

    @pytest.mark.parametrize(
        "eval_dataset_type",
        [
            "dataset",
            "iterable_dataset",
            "dataset_dict",
            "iterable_dataset_dict",
            "dict_of_dataset",
            "dict_of_iterable_dataset",
            "none",
        ],
    )
    def test_init_with_eval_dataset(self, eval_dataset_type):
        train_dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        if eval_dataset_type == "none":
            eval_dataset = None
        else:
            streaming = "iterable" in eval_dataset_type
            eval_split = load_dataset(
                "trl-internal-testing/zen", "conversational_prompt_completion", split="test", streaming=streaming
            )
            if eval_dataset_type in ("dataset", "iterable_dataset"):
                eval_dataset = eval_split
            elif eval_dataset_type in ("dataset_dict", "iterable_dataset_dict"):
                dataset_dict_cls = IterableDatasetDict if streaming else DatasetDict
                eval_dataset = dataset_dict_cls({"data1": eval_split, "data2": eval_split})
            else:  # "dict_of_dataset" or "dict_of_iterable_dataset"
                eval_dataset = {"data1": eval_split, "data2": eval_split}

        training_args = GOLDConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = GOLDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
        )

        if eval_dataset_type == "none":
            assert trainer.eval_dataset is None
        elif isinstance(trainer.eval_dataset, dict):
            assert set(trainer.eval_dataset.keys()) == {"data1", "data2"}
            # Each split was tokenized independently.
            assert "input_ids" in next(iter(trainer.eval_dataset["data1"]))
            assert "input_ids" in next(iter(trainer.eval_dataset["data2"]))
        else:
            assert "input_ids" in next(iter(trainer.eval_dataset))


# =====================================================================================================================
# Tool-calling support (multi-turn, same-family)
# =====================================================================================================================

_TINY_QWEN3 = "trl-internal-testing/tiny-Qwen3ForCausalLM"

# Tool schema used across the tool-calling tests. Mirrors the shape produced by `examples/scripts/
# sft_tiny_aya_tool_calling.py` and expected by `apply_chat_template(tools=...)`.
_MULTIPLY_TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two integers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer", "description": "first integer"},
                    "b": {"type": "integer", "description": "second integer"},
                },
                "required": ["a", "b"],
            },
        },
    }
]


def multiply(a: int, b: int) -> int:
    """
    Multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.

    Returns:
        The product of the two integers.
    """
    return a * b


def _tool_tokenizer():
    """tiny-Qwen3 tokenizer pinned to TRL's bundled Qwen3 chat template.

    The tiny model ships a Qwen3-variant template whose exact string has drifted from the one transformers/TRL
    recognize, so on newer transformers neither `add_response_schema` (tool-call parsing) nor
    `get_training_chat_template` (prefix-preserving training patch) recognize it and init raises. Pinning the
    recognized `qwen3_chat_template` makes both steps resolve, exercising the real tool-init path rather than a
    version-drifted fixture.
    """
    from trl.chat_template_utils import qwen3_chat_template

    tok = AutoTokenizer.from_pretrained(_TINY_QWEN3)
    tok.chat_template = qwen3_chat_template
    return tok


def _gold_tool_config(tmp_dir, **overrides):
    base = dict(
        output_dir=str(tmp_dir),
        report_to="none",
        learning_rate=0.1,  # higher lr so the tiny model's parameters visibly move in one step
        per_device_train_batch_size=3,
        gradient_accumulation_steps=1,
        num_generations=1,
        max_completion_length=128,
        max_length=512,
        lmbda=1.0,
        beta=0.5,
        temperature=1.0,
        use_vllm=False,
        use_uld_loss=False,
        use_cpu=True,
        bf16=False,
        max_steps=1,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="steps",
        logging_steps=1,
        dataloader_drop_last=True,
    )
    base.update(overrides)
    return GOLDConfig(**base)


def _tool_prompt_only_dataset():
    """Conversational dataset with a placeholder assistant turn (needed for the collator's first-assistant boundary).

    With `lmbda=1.0` the placeholder completion is never consumed: the student regenerates on-policy, and only the
    prompt (the user turn) is forwarded to generation.
    """
    return Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "What is 3 times 4?"}, {"role": "assistant", "content": "..."}],
                [{"role": "user", "content": "Compute 5 times 6."}, {"role": "assistant", "content": "..."}],
                [{"role": "user", "content": "Multiply 7 and 8."}, {"role": "assistant", "content": "..."}],
            ],
            "tools": [_MULTIPLY_TOOL_SCHEMA] * 3,
        }
    )


# --- Off-policy collator tool masking (runs on any transformers: no trainer, only apply_chat_template) ---------------


def test_smollm3_collator_masks_tool_results_supervises_assistant(smollm_tokenizer):
    """Same-family off-policy tool masking in `DataCollatorForChatML`.

    A full multi-turn tool conversation (assistant tool-call -> tool result -> assistant answer) must be labelled so
    that: the prompt is masked, both assistant turns are supervised, and the tool-result tokens are masked (-100). The
    assistant tool call is embedded in the message *content* as text because SmolLM3's chat template does not render a
    structured `tool_calls` field (see the `smollm3-no-structured-toolcalls` note).
    """
    tool_result_marker = "BANANA_UNIQUE_RESULT"
    final_answer_marker = "All finished here."
    messages = [
        {"role": "user", "content": "What is 3 times 4? Use the multiply tool."},
        {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}}\n</tool_call>',
        },
        {"role": "tool", "content": tool_result_marker},
        {"role": "assistant", "content": final_answer_marker},
    ]
    example = {"messages": messages, "tools": _MULTIPLY_TOOL_SCHEMA}

    collator = DataCollatorForChatML(tokenizer=smollm_tokenizer, max_length=1024, use_tools_column=True)
    batch = collator([example])

    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    assert len(input_ids) == len(labels)

    supervised_ids = [tok for tok, lab in zip(input_ids, labels, strict=False) if lab != -100]
    masked_ids = [tok for tok, lab in zip(input_ids, labels, strict=False) if lab == -100]
    supervised_text = smollm_tokenizer.decode(supervised_ids)
    masked_text = smollm_tokenizer.decode(masked_ids)

    # Supervised labels equal the input ids at the positions they cover (no shift baked into the collator).
    for tok, lab in zip(input_ids, labels, strict=False):
        if lab != -100:
            assert lab == tok

    # Both assistant turns are supervised: the (content-embedded) tool call and the final answer.
    assert "<tool_call>" in supervised_text
    assert "multiply" in supervised_text
    assert final_answer_marker in supervised_text

    # The tool-result tokens are masked, not supervised.
    assert tool_result_marker in masked_text
    assert tool_result_marker not in supervised_text

    # The prompt (system preamble + user question) is masked.
    assert "What is 3 times 4? Use the multiply tool." in masked_text
    assert "What is 3 times 4? Use the multiply tool." not in supervised_text

    # The completion region contains an interior masked run (the tool result) flanked by supervised assistant tokens.
    completion_start = next(i for i, lab in enumerate(labels) if lab != -100)
    completion_labels = labels[completion_start:]
    assert -100 in completion_labels  # tool result masked inside the completion
    assert completion_labels[-1] != -100 or completion_labels[-2] != -100  # final answer supervised at the tail


# --- Trainer-level tool tests (require transformers >= 5.0.0 for tool parsing; xfail otherwise, like GRPO) -----------


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_lmbda_below_one_requires_tool_data(tmp_path):
    # Off-policy slices (lmbda < 1) consume dataset completions, so a dataset without tool-calling data must be
    # rejected up front.
    dataset = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
            ]
        }
    )
    with pytest.raises(ValueError, match="tool-calling data"):
        GOLDTrainer(
            model=_TINY_QWEN3,
            teacher_model=_TINY_QWEN3,
            args=_gold_tool_config(tmp_path, lmbda=0.5),
            train_dataset=dataset,
            tools=[multiply],
        )


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_lmbda_below_one_accepts_tool_data(tmp_path):
    # A dataset that carries tool-calling conversations (tools column + tool_calls/tool messages) is accepted for
    # off-policy (lmbda < 1) tool training, even when its first row is an ordinary conversation.
    dataset = Dataset.from_dict(
        {
            "messages": [
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
                [
                    {"role": "user", "content": "What is 3 times 4?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}
                        ],
                    },
                    {"role": "tool", "name": "multiply", "content": "12"},
                    {"role": "assistant", "content": "The answer is 12."},
                ],
            ],
            "tools": [_MULTIPLY_TOOL_SCHEMA] * 2,
        }
    )
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path, lmbda=0.5, per_device_train_batch_size=1),
        train_dataset=dataset,
        processing_class=_tool_tokenizer(),
        tools=[multiply],
    )
    assert trainer.tools == [multiply]


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_lmbda_below_one_rejects_pretokenized_without_tool_mask(tmp_path):
    # A pretokenized dataset (input_ids present) skips GOLD's own tokenization, which is what emits `tool_mask`;
    # without that column the collator would silently supervise tool-result tokens, so it must be rejected up front.
    dataset = Dataset.from_dict(
        {
            "messages": [
                [
                    {"role": "user", "content": "What is 3 times 4?"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}
                        ],
                    },
                    {"role": "tool", "name": "multiply", "content": "12"},
                    {"role": "assistant", "content": "The answer is 12."},
                ],
            ],
            "tools": [_MULTIPLY_TOOL_SCHEMA],
            "input_ids": [[1, 2, 3]],
        }
    )
    with pytest.raises(ValueError, match="tool_mask"):
        GOLDTrainer(
            model=_TINY_QWEN3,
            teacher_model=_TINY_QWEN3,
            args=_gold_tool_config(tmp_path, lmbda=0.5),
            train_dataset=dataset,
            tools=[multiply],
        )


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_reject_seq_kd(tmp_path):
    with pytest.raises(ValueError, match="seq_kd"):
        GOLDTrainer(
            model=_TINY_QWEN3,
            teacher_model=_TINY_QWEN3,
            args=_gold_tool_config(tmp_path, seq_kd=True),
            train_dataset=_tool_prompt_only_dataset(),
            tools=[multiply],
        )


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_reject_uld_loss(tmp_path):
    # Tools are only supported for same-family (shared tokenizer) distillation; cross-tokenizer ULD is rejected.
    with pytest.raises(ValueError, match="same-family"):
        GOLDTrainer(
            model=_TINY_QWEN3,
            teacher_model=_TINY_QWEN3,
            args=_gold_tool_config(tmp_path, use_uld_loss=True),
            train_dataset=_tool_prompt_only_dataset(),
            tools=[multiply],
        )


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_on_policy_tool_loop_smoke(tmp_path):
    # Pure on-policy (lmbda=1.0) tool training: the student generates 3 completions, 2 of which are valid tool calls
    # (one succeeds, one fails on a wrong argument name) and 1 is a plain answer. The tool loop executes the calls,
    # appends the results, and regenerates. We assert a finite loss, that parameters move, that the tool metrics
    # are logged, and that the tool-result tokens are masked out of the distillation labels (interior -100 run).
    # `model.generate` is mocked to make the rollouts deterministic.
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path),
        train_dataset=_tool_prompt_only_dataset(),
        processing_class=_tool_tokenizer(),
        tools=[multiply],
    )

    previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

    # Capture the labels that reach the loss so we can assert tool-result tokens are masked (-100). The tool_mask ->
    # label masking happens in `_process_completions_to_buffer`; here we verify its effect on the labels compute_loss
    # actually trains on.
    captured_labels = []
    original_compute_loss = trainer.compute_loss

    def spy_compute_loss(model, inputs, *args, **kwargs):
        if isinstance(inputs, dict) and "labels" in inputs:
            captured_labels.append(inputs["labels"].detach().clone())
        return original_compute_loss(model, inputs, *args, **kwargs)

    def fake_generate(input_ids, **kwargs):
        if input_ids.shape[0] == 3:  # first call: one prompt per rollout
            # fmt: off
            completion_ids = torch.tensor(
                [
                    # '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}}\n</tool_call><|im_end|>'
                    [151657, 198, 4913, 606, 788, 330, 64648, 497, 330, 16370, 788, 5212, 64, 788, 220, 18, 11, 330, 65, 788, 220, 19, 11248, 151658, 151645],
                    # an invalid tool call with a wrong argument name (c instead of b)
                    # '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "c": 4}}\n</tool_call><|im_end|>'
                    [151657, 198, 4913, 606, 788, 330, 64648, 497, 330, 16370, 788, 5212, 64, 788, 220, 18, 11, 330, 66, 788, 220, 19, 11248, 151658, 151645],
                    # "I don't know any tool<|im_end|>"
                    [40, 1513, 944, 1414, 894, 5392, 151645, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643],
                ],
                device=input_ids.device,
            )
            # fmt: on
        else:  # second call: only the two rollouts that produced a tool call are regenerated
            completion_ids = torch.tensor(
                [
                    [17453, 0, 151645],  # 'Done!<|im_end|>'
                    [17453, 0, 151645],  # 'Done!<|im_end|>'
                ],
                device=input_ids.device,
            )
        return torch.cat([input_ids, completion_ids], dim=-1)

    with (
        patch.object(trainer.model, "generate", side_effect=fake_generate),
        patch.object(trainer, "compute_loss", side_effect=spy_compute_loss),
    ):
        train_output = trainer.train()

    assert torch.isfinite(torch.tensor(train_output.training_loss))
    tool_log = next(h for h in reversed(trainer.state.log_history) if "tools/call_frequency" in h)
    assert tool_log["tools/call_frequency"] == pytest.approx(2 / 3)
    assert tool_log["tools/failure_frequency"] == pytest.approx(1 / 2)

    # The tool-result span is masked: at least one completion row has an interior -100 run — a masked tool result
    # flanked by supervised model tokens (the assistant tool call before it, the post-tool answer after it). A plain
    # completion (no tool call) or trailing padding would only produce a leading/trailing -100 run, not an interior one.
    def has_interior_mask(row):
        supervised = [i for i, label in enumerate(row) if label != -100]
        if len(supervised) < 2:
            return False
        return any(row[i] == -100 for i in range(supervised[0], supervised[-1]))

    assert captured_labels, "compute_loss was never called with labels"
    assert any(has_interior_mask(row) for labels in captured_labels for row in labels.tolist()), (
        "expected an interior -100 run (masked tool-result span) in the on-policy completion labels"
    )

    for n, param in previous_trainable_params.items():
        new_param = trainer.model.get_parameter(n)
        assert not torch.equal(param, new_param), f"Parameter {n} has not changed."


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.2.0"),
    reason="Environment factory support is not available in transformers versions below 5.2.0",
    strict=True,
)
@require_response_parsing
def test_gold_on_policy_environment_factory(tmp_path):
    # On-policy tool training driven by an environment factory: the environment exposes an `increment` method as a
    # tool. One rollout increments (succeeds), one calls a non-existent tool (fails), one makes no call. We assert the
    # per-environment state and the tool metrics.
    class DummyEnvironment:
        def reset(self, **kwargs):
            self._counter = 0
            self._reset_kwargs = kwargs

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

    # Custom column: GOLDConfig defaults `remove_unused_columns=False` (like GRPO) so it survives dataset prep and
    # reaches `environment.reset(**kwargs)`.
    dataset = _tool_prompt_only_dataset().add_column("difficulty", ["easy", "medium", "hard"])
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path),
        train_dataset=dataset,
        processing_class=_tool_tokenizer(),
        environment_factory=DummyEnvironment,
    )

    previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

    def fake_generate(input_ids, **kwargs):
        if input_ids.shape[0] == 3:  # first call
            # fmt: off
            completion_ids = torch.tensor(
                [
                    # '<tool_call>\n{"name": "increment", "arguments": {"step": 1}}\n</tool_call><|im_end|>'
                    [151657, 198, 4913, 606, 788, 330, 35744, 497, 330, 16370, 788, 5212, 9520, 788, 220, 16, 11248, 151658, 151645, 151643],
                    # an invalid tool call with a wrong tool name
                    # '<tool_call>\n{"name": "decrement", "arguments": {"step": 2}}\n</tool_call><|im_end|>'
                    [151657, 198, 4913, 606, 788, 330, 450, 13477, 497, 330, 16370, 788, 5212, 9520, 788, 220, 17, 11248, 151658, 151645],
                    # "I won't increment<|im_end|>"
                    [40, 2765, 944, 16252, 151645, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643],
                ],
                device=input_ids.device,
            )
            # fmt: on
        else:  # second call: only the two rollouts that produced a tool call are regenerated
            completion_ids = torch.tensor(
                [
                    [17453, 0, 151645],  # 'Done!<|im_end|>'
                    [17453, 0, 151645],  # 'Done!<|im_end|>'
                ],
                device=input_ids.device,
            )
        return torch.cat([input_ids, completion_ids], dim=-1)

    with patch.object(trainer.model, "generate", side_effect=fake_generate):
        train_output = trainer.train()

    assert torch.isfinite(torch.tensor(train_output.training_loss))
    tool_log = next(h for h in reversed(trainer.state.log_history) if "tools/call_frequency" in h)
    assert tool_log["tools/call_frequency"] == pytest.approx(2 / 3)
    assert tool_log["tools/failure_frequency"] == pytest.approx(1 / 2)

    # Environment state: only the valid increment(step=1) mutated its environment.
    assert trainer.environments[0]._counter == 1
    assert trainer.environments[1]._counter == 0  # wrong tool name -> failed
    assert trainer.environments[2]._counter == 0  # no tool call

    # Each environment's `reset` received the raw example dict, including the custom dataset column.
    assert {env._reset_kwargs["difficulty"] for env in trainer.environments} == {"easy", "medium", "hard"}

    for n, param in previous_trainable_params.items():
        new_param = trainer.model.get_parameter(n)
        assert not torch.equal(param, new_param), f"Parameter {n} has not changed."


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_offpolicy_tool_masking_with_non_prefix_preserving_template(tmp_path):
    # Off-policy tool masking through the real prep + collator with the recognized Qwen3 template, which is NOT
    # prefix-preserving (it drops the empty <think></think> block from historical assistant turns). Two regressions:
    # (1) the tool-span scan must render with the prefix-preserving training template, otherwise every span is shifted
    # by the dropped think-block bytes and the tool-result header (`<|im_start|>user`) leaks into the supervised
    # labels; (2) a `messages`-format tool dataset must be split at the *first* assistant turn during prep, otherwise
    # the assistant tool-call turns land in the masked prompt, the render drops the tool schemas, and no `tool_mask`
    # is emitted.
    messages = [
        {"role": "user", "content": "What is 3 times 4?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}],
        },
        {"role": "tool", "name": "multiply", "content": "UNIQUE_TOOL_RESULT_12"},
        {"role": "assistant", "content": "The answer is 12."},
    ]
    datasets = {
        "messages": Dataset.from_dict({"messages": [messages], "tools": [_MULTIPLY_TOOL_SCHEMA]}),
        "prompt-completion": Dataset.from_dict(
            {"prompt": [messages[:1]], "completion": [messages[1:]], "tools": [_MULTIPLY_TOOL_SCHEMA]}
        ),
    }
    for layout, dataset in datasets.items():
        trainer = GOLDTrainer(
            model=_TINY_QWEN3,
            teacher_model=_TINY_QWEN3,
            args=_gold_tool_config(tmp_path, lmbda=0.5, per_device_train_batch_size=1),
            train_dataset=dataset,
            processing_class=_tool_tokenizer(),
            tools=[multiply],
        )
        row = trainer.train_dataset[0]
        assert "tool_mask" in row, f"[{layout}] prep did not emit tool_mask"
        batch = trainer.data_collator([row])

        input_ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        supervised = trainer._tokenizer.decode(
            [tok for tok, lab in zip(input_ids, labels, strict=False) if lab != -100]
        )

        # Assistant turns supervised: the tool call and the final answer.
        assert "<tool_call>" in supervised and '"multiply"' in supervised, f"[{layout}] tool call not supervised"
        assert "The answer is 12." in supervised, f"[{layout}] final answer not supervised"
        # The entire tool-result turn is masked: content, response wrapper, and the turn header. The header is the
        # sensitive check — a shifted span scan supervises it while still masking the content.
        assert "UNIQUE_TOOL_RESULT_12" not in supervised, f"[{layout}] tool result content supervised"
        assert "<tool_response>" not in supervised, f"[{layout}] tool response wrapper supervised"
        assert "<|im_start|>user" not in supervised, f"[{layout}] tool turn header supervised (shifted span scan)"
        # The prompt is masked.
        assert "What is 3 times 4?" not in supervised, f"[{layout}] prompt supervised"
        # The prompt forwarded for on-policy generation stops at the first assistant turn.
        assert [m["role"] for m in batch["prompt"][0]] == ["user"], f"[{layout}] wrong forwarded prompt boundary"


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_offpolicy_tool_masking_masks_later_user_turns(tmp_path):
    # A tool conversation that goes on past the first assistant turn puts the later user turns in the completion:
    # they must be masked like the tool results, so only the assistant turns are supervised.
    messages = [
        {"role": "user", "content": "What is 3 times 4?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}],
        },
        {"role": "tool", "name": "multiply", "content": "UNIQUE_TOOL_RESULT_12"},
        {"role": "assistant", "content": "The answer is 12."},
        {"role": "user", "content": "UNIQUE_FOLLOW_UP_QUESTION"},
        {"role": "assistant", "content": "You are welcome."},
    ]
    dataset = Dataset.from_dict({"messages": [messages], "tools": [_MULTIPLY_TOOL_SCHEMA]})
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path, lmbda=0.5, per_device_train_batch_size=1),
        train_dataset=dataset,
        processing_class=_tool_tokenizer(),
        tools=[multiply],
    )
    batch = trainer.data_collator([trainer.train_dataset[0]])

    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    supervised = trainer._tokenizer.decode([tok for tok, lab in zip(input_ids, labels, strict=True) if lab != -100])
    assert "The answer is 12." in supervised and "You are welcome." in supervised
    assert "UNIQUE_TOOL_RESULT_12" not in supervised
    assert "UNIQUE_FOLLOW_UP_QUESTION" not in supervised


def test_gold_tools_column_ignored_without_tools(tmp_path):
    # Without `tools` or `environment_factory`, a dataset `tools` column must not switch on the tool-trajectory
    # handling: the row trains on its last assistant turn, as in any other GOLD run.
    messages = [
        {"role": "user", "content": "What is 3 times 4?"},
        {"role": "assistant", "content": "UNIQUE_FIRST_ANSWER"},
        {"role": "user", "content": "And 5 times 6?"},
        {"role": "assistant", "content": "UNIQUE_LAST_ANSWER"},
    ]
    dataset = Dataset.from_dict({"messages": [messages], "tools": [_MULTIPLY_TOOL_SCHEMA]})
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=GOLDConfig(output_dir=str(tmp_path), report_to="none", lmbda=0.0, max_length=512),
        train_dataset=dataset,
    )

    assert "tool_mask" not in trainer.train_dataset.column_names
    batch = trainer.data_collator([trainer.train_dataset[0]])
    input_ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    supervised = trainer._tokenizer.decode([tok for tok, lab in zip(input_ids, labels, strict=True) if lab != -100])
    assert "UNIQUE_LAST_ANSWER" in supervised
    assert "UNIQUE_FIRST_ANSWER" not in supervised


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_gold_tools_reject_multimodal_tool_response(tmp_path):
    # Tools that return images (multimodal content blocks) are out of scope for GOLD; the text on-policy path must
    # raise like the VLM path instead of silently dropping the images.
    def multiply_with_image(a: int, b: int) -> str:
        """
        Multiplies two integers.

        Args:
            a: The first integer.
            b: The second integer.

        Returns:
            The product of the two integers.
        """
        return [{"type": "image", "image": "fake-image"}, {"type": "text", "text": str(a * b)}]

    multiply_with_image.__name__ = "multiply"

    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path),
        train_dataset=_tool_prompt_only_dataset(),
        processing_class=_tool_tokenizer(),
        tools=[multiply_with_image],
    )

    def fake_generate(input_ids, **kwargs):
        if input_ids.shape[0] == 3:  # first call: one prompt per rollout
            # fmt: off
            completion_ids = torch.tensor(
                [
                    # '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}}\n</tool_call><|im_end|>'
                    [151657, 198, 4913, 606, 788, 330, 64648, 497, 330, 16370, 788, 5212, 64, 788, 220, 18, 11, 330, 65, 788, 220, 19, 11248, 151658, 151645],
                    # "I don't know any tool<|im_end|>"
                    [40, 1513, 944, 1414, 894, 5392, 151645, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643],
                    # "I don't know any tool<|im_end|>"
                    [40, 1513, 944, 1414, 894, 5392, 151645, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643, 151643],
                ],
                device=input_ids.device,
            )
            # fmt: on
        else:  # second call: the rollout that produced the tool call is regenerated
            completion_ids = torch.tensor([[17453, 0, 151645]], device=input_ids.device)  # 'Done!<|im_end|>'
        return torch.cat([input_ids, completion_ids], dim=-1)

    with patch.object(trainer.model, "generate", side_effect=fake_generate):
        with pytest.raises(NotImplementedError, match="Multimodal tool responses"):
            trainer.train()


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Tool parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
def test_prepare_dataset_with_tools_keeps_all_columns(tmp_path):
    # With tools, the collator re-renders the prompt from the raw `messages`/`tools` columns and forwards the full
    # example dicts to `environment.reset(**kwargs)`, so dataset prep must keep every column, custom ones included.
    messages = [
        {"role": "user", "content": "What is 3 times 4?"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}],
        },
        {"role": "tool", "name": "multiply", "content": "12"},
        {"role": "assistant", "content": "The answer is 12."},
    ]
    dataset = Dataset.from_dict({"messages": [messages], "tools": [_MULTIPLY_TOOL_SCHEMA], "difficulty": ["easy"]})
    # `GOLDTrainer.__init__` prepares the train dataset, so its columns are what training sees
    trainer = GOLDTrainer(
        model=_TINY_QWEN3,
        teacher_model=_TINY_QWEN3,
        args=_gold_tool_config(tmp_path, max_length=1024),
        train_dataset=dataset,
        processing_class=_tool_tokenizer(),
        tools=[multiply],
    )
    # The raw conversational columns, the tool mask, and the custom column all survive.
    for column in ("messages", "tools", "tool_mask", "input_ids", "difficulty"):
        assert column in trainer.train_dataset.column_names, f"{column} dropped by dataset preparation"


def test_gold_config_validates_privileged_context_scope():
    config = GOLDConfig(output_dir="test", bf16=False, use_privileged_context=True, lmbda=0.0)
    assert config.teacher_prompt_template is None
    assert config.privileged_context_column == "privileged_context"

    with pytest.raises(ValueError, match="requires `lmbda=0`"):
        GOLDConfig(output_dir="test", bf16=False, use_privileged_context=True)
    with pytest.raises(ValueError, match="seq_kd=True"):
        GOLDConfig(output_dir="test", bf16=False, use_privileged_context=True, lmbda=0.0, seq_kd=True)
    with pytest.raises(ValueError, match="use_uld_loss=True"):
        GOLDConfig(output_dir="test", bf16=False, use_privileged_context=True, lmbda=0.0, use_uld_loss=True)
    for loss_type in ("p_kl", "h_kl"):
        with pytest.raises(ValueError, match="X-Token KD"):
            GOLDConfig(
                output_dir="test", bf16=False, use_privileged_context=True, lmbda=0.0, xtoken_loss_type=loss_type
            )
    with pytest.raises(ValueError, match=r"`\{prompt\}`"):
        GOLDConfig(
            output_dir="test",
            bf16=False,
            use_privileged_context=True,
            lmbda=0.0,
            teacher_prompt_template="Context: {privileged_context}",
        )


def test_privileged_context_rewrites_last_user_turn():
    prompt = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        {"role": "user", "content": "What caused the outage?"},
    ]

    teacher_prompt = GOLDTrainer._build_privileged_teacher_prompt(
        prompt,
        "The timeout changed immediately before the errors.",
        "Question: {prompt}\n\nEvidence: {privileged_context}",
        "privileged_context",
    )
    expected_messages = prompt[:-1] + [
        {
            "role": "user",
            "content": "Question: What caused the outage?\n\nEvidence: The timeout changed immediately before the errors.",
        }
    ]
    assert teacher_prompt == expected_messages
    assert prompt[-1]["content"] == "What caused the outage?"


@pytest.fixture
def privileged_context_dataset():
    return Dataset.from_dict(
        {
            "prompt": [[{"role": "user", "content": "What caused the outage?"}]],
            "completion": [[{"role": "assistant", "content": "The timeout change caused it."}]],
            "privileged_context": ["The deployment changed the timeout immediately before the errors."],
        }
    )


@pytest.mark.parametrize("dataset_format", ["prompt_completion", "messages"])
@pytest.mark.parametrize("teacher_prompt_template", ["{prompt}", "{prompt}\n\n{privileged_context}"])
def test_privileged_context_teacher_prompt_rendered_like_student(
    tmp_path, privileged_context_dataset, dataset_format, teacher_prompt_template
):
    tokenizer = AutoTokenizer.from_pretrained(_TINY_QWEN2)
    # Reasoning templates can open a thinking block only in the generation prompt, so it is not a prefix of the
    # full conversation render. Both teacher and student must split at the same boundary.
    tokenizer.chat_template = (
        "{{ conversation_prefix }}{% for message in messages %}"
        "<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n"
        "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n<think>\n{% endif %}"
    )
    example = privileged_context_dataset[0]
    prompt = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Earlier question"},
        {"role": "assistant", "content": "Earlier answer"},
        *example["prompt"],
    ]
    row = {
        "privileged_context": example["privileged_context"],
        "chat_template_kwargs": {"conversation_prefix": "CUSTOM_CHAT_PREFIX\n"},
    }
    if dataset_format == "prompt_completion":
        row.update(prompt=prompt, completion=example["completion"])
    else:
        row["messages"] = prompt + example["completion"]
    trainer = GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            use_privileged_context=True,
            teacher_prompt_template=teacher_prompt_template,
            lmbda=0.0,
            max_length=512,
            use_cpu=True,
            bf16=False,
            report_to="none",
        ),
        train_dataset=Dataset.from_list([row]),
        processing_class=tokenizer,
    )
    prepared = trainer.train_dataset[0]
    expected_prompt = prepared["original_prompt_text"].replace(
        example["prompt"][-1]["content"],
        teacher_prompt_template.format(
            prompt=example["prompt"][-1]["content"], privileged_context=example["privileged_context"]
        ),
    )

    assert len(prepared["input_ids"]) < 512  # Prompt equality is only expected without student truncation.
    assert prepared["teacher_prompt_text"] == expected_prompt
    assert prepared["teacher_prompt_text"].startswith("CUSTOM_CHAT_PREFIX\n")
    assert "Earlier answer" in prepared["teacher_prompt_text"]
    assert "<think>" not in prepared["teacher_prompt_text"]


def test_privileged_context_preparation_preserves_shared_completion_tokens(tmp_path, privileged_context_dataset):
    context = "private evidence " * 64 + "END_OF_PRIVATE_CONTEXT"
    dataset = privileged_context_dataset.remove_columns("privileged_context").add_column(
        "privileged_context", [context]
    )
    trainer = GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            use_privileged_context=True,
            lmbda=0.0,
            max_length=32,
            max_completion_length=8,
            use_cpu=True,
            bf16=False,
            report_to="none",
        ),
        train_dataset=dataset,
    )
    row = trainer.train_dataset[0]
    batch = trainer.data_collator([row])
    completion_ids = [batch["input_ids"][0][batch["labels"][0] != -100]]
    teacher_input_ids, teacher_labels, _ = build_teacher_inputs_from_completion_ids(
        trainer.processing_class,
        [row["teacher_prompt_text"]],
        completion_ids,
    )

    assert "END_OF_PRIVATE_CONTEXT" in row["teacher_prompt_text"]
    assert len(row["input_ids"]) <= 32
    assert teacher_input_ids.shape[1] > 32
    assert batch["teacher_prompt_text"] == [row["teacher_prompt_text"]]
    assert torch.equal(
        batch["input_ids"][batch["labels"] != -100],
        teacher_input_ids[teacher_labels != -100],
    )


def test_privileged_context_preparation_requires_context_column(tmp_path, privileged_context_dataset):
    with pytest.raises(ValueError, match="missing the `privileged_context` column"):
        GOLDTrainer(
            model=_TINY_QWEN2,
            teacher_model=_TINY_QWEN2,
            args=GOLDConfig(
                output_dir=str(tmp_path),
                use_privileged_context=True,
                lmbda=0.0,
                use_cpu=True,
                bf16=False,
                report_to="none",
            ),
            train_dataset=privileged_context_dataset.remove_columns("privileged_context"),
        )


def test_privileged_context_preparation_custom_column(tmp_path, privileged_context_dataset):
    trainer = GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            use_privileged_context=True,
            lmbda=0.0,
            privileged_context_column="my_context",
            use_cpu=True,
            bf16=False,
            report_to="none",
        ),
        train_dataset=privileged_context_dataset.rename_column("privileged_context", "my_context"),
    )
    assert "deployment changed the timeout" in trainer.train_dataset[0]["teacher_prompt_text"]


def test_privileged_context_default_behavior_unchanged(tmp_path, privileged_context_dataset):
    trainer = GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none"),
        train_dataset=privileged_context_dataset.remove_columns("privileged_context"),
    )

    assert not trainer.use_privileged_context
    assert "teacher_prompt_text" not in trainer.train_dataset.column_names


def test_privileged_context_loss_uses_enriched_teacher_prompt(tmp_path, privileged_context_dataset):
    trainer = GOLDTrainer(
        model=_TINY_QWEN2,
        teacher_model=_TINY_QWEN2,
        args=GOLDConfig(
            output_dir=str(tmp_path),
            use_privileged_context=True,
            lmbda=0.0,
            use_cpu=True,
            bf16=False,
            report_to="none",
        ),
        train_dataset=privileged_context_dataset,
    )
    batch = trainer.data_collator([trainer.train_dataset[0]])
    teacher_inputs = []

    def record_teacher_inputs(model, args, kwargs):
        teacher_inputs.append(kwargs["input_ids"].clone())

    handle = trainer.teacher_model.register_forward_pre_hook(record_teacher_inputs, with_kwargs=True)
    trainer.model.eval()
    try:
        with torch.no_grad():
            loss = trainer.compute_loss(trainer.model, batch)
    finally:
        handle.remove()

    assert torch.isfinite(loss)
    assert teacher_inputs[0].shape[1] > batch["input_ids"].shape[1]
    assert "deployment changed the timeout" in trainer.processing_class.decode(
        teacher_inputs[0][0], skip_special_tokens=False
    )


class TestXTokenLoss(TrlTestCase):
    def _config(self, projection_path, loss_type="p_kl", dynamic_scaling=False):
        return GOLDConfig(
            lmbda=0.0,
            xtoken_loss_type=loss_type,
            xtoken_projection_matrix_path=str(projection_path),
            xtoken_temperature=1.0,
            xtoken_dynamic_scaling=dynamic_scaling,
            xtoken_uncommon_topk=0,
            xtoken_vocab_topk=0,
            xtoken_kl_weight=1.0,
            xtoken_ce_scale=1.0,
            uld_skip_student_eos=True,
            uld_skip_teacher_eos=True,
        )

    def test_loss_is_finite_with_padded_model_vocabs(self):
        student_vocab, teacher_vocab = 4, 5
        projection_path = Path(self.tmp_dir) / "projection.pt"
        torch.save(
            {
                "indices": torch.tensor([[idx % teacher_vocab, -1] for idx in range(student_vocab + 2)]),
                "likelihoods": torch.tensor([[1.0, 0.0] for _ in range(student_vocab + 2)]),
            },
            projection_path,
        )
        student_logits = torch.randn(1, 3, student_vocab + 2)
        teacher_logits = torch.randn(1, 3, teacher_vocab + 2)
        labels = torch.tensor([[-100, 1, 2]])
        byte_offsets = torch.tensor([[[0, 0], [0, 3], [3, 6]]])

        for loss_type in ("p_kl", "h_kl"):
            loss_fn = XTokenLoss(
                self._config(projection_path, loss_type),
                student_vocab_size=student_vocab,
                teacher_vocab_size=teacher_vocab,
            )
            loss = loss_fn(
                student_logits,
                teacher_logits,
                labels,
                labels,
                byte_offsets,
                byte_offsets,
            )
            assert torch.isfinite(loss)

    @pytest.mark.parametrize("scale_trick", [False, True])
    def test_projection_builder_reserves_sentinel_id(self, monkeypatch, scale_trick):
        student_dir, teacher_dir = Path(self.tmp_dir) / "student", Path(self.tmp_dir) / "teacher"
        for directory, vocab in (
            (student_dir, {"[UNK]": 0, "aa bb cc": 1, "aa": 2, "bb": 3, "cc": 4}),
            (teacher_dir, {"[UNK]": 0, "aa": 1, "bb": 2, "cc": 3}),
        ):
            backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            backend.pre_tokenizer = WhitespaceSplit()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
            tokenizer.save_pretrained(directory)
            LlamaConfig(vocab_size=len(tokenizer)).save_pretrained(directory)
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "build_projection_matrix.py",
                "--student-model",
                str(student_dir),
                "--teacher-model",
                str(teacher_dir),
                "--top-k",
                "3",
                "--no-enable-reverse-pass",
                "--no-enable-special-token-mapping",
                "--enable-scale-trick" if scale_trick else "--no-enable-scale-trick",
                "--output-dir",
                self.tmp_dir,
            ],
        )
        path = build_projection_matrix(parse_args())
        data = torch.load(path, weights_only=True)
        projection = _load_sparse_projection_matrix(
            path, torch.device("cpu"), student_vocab_size=5, teacher_vocab_size=4
        ).to_dense()
        if scale_trick:
            assert torch.all(data["indices"][:, -1] == -1)
            assert torch.all(data["likelihoods"][:, -1] > 0)
            assert projection[1, 3] == 0
            torch.testing.assert_close(projection.sum(1), 1 - data["likelihoods"][:, -1])
        else:
            torch.testing.assert_close(data["indices"][1], torch.tensor([1, 2, 3]))
            assert projection[1, 3] > 0
            torch.testing.assert_close(projection.sum(1), torch.ones(5))
        torch.testing.assert_close(data["likelihoods"].sum(1), torch.ones(5))

        trimmed_path = Path(self.tmp_dir) / "trimmed.pt"
        sort_and_cut(path, trimmed_path, 2, preserve_last=scale_trick, verbose=False)
        trimmed = torch.load(trimmed_path, weights_only=True)
        torch.testing.assert_close(trimmed["likelihoods"].sum(1), torch.ones(5))
        if scale_trick:
            assert torch.all(trimmed["indices"][:, -1] == -1)
            assert torch.all(trimmed["likelihoods"][:, -1] > 0)

    def test_sparse_counts_are_row_normalized(self):
        projection_path = Path(self.tmp_dir) / "counts.pt"
        torch.save({(0, 0): 1, (0, 1): 3, (1, 1): 2}, projection_path)

        projection = _load_sparse_projection_matrix(
            projection_path,
            torch.device("cpu"),
            student_vocab_size=2,
            teacher_vocab_size=2,
        ).to_dense()

        torch.testing.assert_close(projection.sum(dim=1), torch.ones(2))
        torch.testing.assert_close(projection[0], torch.tensor([0.25, 0.75]))

    def test_identity_projection_has_zero_kd(self):
        vocab_size = 6
        projection_path = Path(self.tmp_dir) / "identity.pt"
        torch.save(
            {"indices": torch.arange(vocab_size).unsqueeze(1), "likelihoods": torch.ones(vocab_size, 1)},
            projection_path,
        )
        logits = torch.randn(1, 4, vocab_size)
        labels = torch.tensor([[-100, 1, 2, 3]])
        byte_offsets = torch.tensor([[[0, 0], [0, 2], [2, 4], [4, 6]]])

        for loss_type in ("p_kl", "h_kl"):
            loss_fn = XTokenLoss(
                self._config(projection_path, loss_type, dynamic_scaling=True),
                student_vocab_size=vocab_size,
                teacher_vocab_size=vocab_size,
                student_eos_token_id=5,
                teacher_eos_token_id=5,
            )
            loss = loss_fn(logits, logits, labels, labels, byte_offsets, byte_offsets)

            assert torch.isfinite(loss)
            assert loss_fn.last_kl_loss.abs().item() < 1e-5
            if loss_type == "p_kl":
                assert loss_fn.last_proj_accuracy_num == loss_fn.last_proj_accuracy_den

    def test_empty_projection_is_rejected(self):
        projection_path = Path(self.tmp_dir) / "empty.pt"
        torch.save({}, projection_path)

        with pytest.raises(ValueError, match="Unrecognized projection matrix format"):
            _load_sparse_projection_matrix(
                projection_path,
                torch.device("cpu"),
                student_vocab_size=2,
                teacher_vocab_size=2,
            )

    def test_h_kl_partition_uses_model_vocab_sizes(self):
        projection_path = Path(self.tmp_dir) / "short.pt"
        torch.save(
            {"indices": torch.tensor([[0], [1]]), "likelihoods": torch.ones(2, 1)},
            projection_path,
        )

        mapping = _load_exact_token_map(
            projection_path,
            torch.device("cpu"),
            student_vocab_size=4,
            teacher_vocab_size=3,
        )

        torch.testing.assert_close(mapping["uncommon_student"], torch.tensor([2, 3]))
        torch.testing.assert_close(mapping["uncommon_teacher"], torch.tensor([2]))

    @pytest.mark.parametrize("dynamic_scaling", [False, True])
    def test_h_kl_negative_partial_kl_keeps_distillation_gradients(self, dynamic_scaling):
        projection_path = Path(self.tmp_dir) / "hybrid.pt"
        torch.save(
            {"indices": torch.tensor([[0], [1], [2]]), "likelihoods": torch.tensor([[1.0], [1.0], [0.5]])},
            projection_path,
        )
        config = self._config(projection_path, "h_kl", dynamic_scaling)
        loss_fn = XTokenLoss(config, student_vocab_size=3, teacher_vocab_size=7)
        student = torch.tensor([[[0.8, 0.1, 0.1]] * 3]).log().requires_grad_()
        teacher = torch.tensor([[[0.4, 0.1, 0.3, 0.05, 0.05, 0.05, 0.05]] * 3]).log()
        labels = torch.tensor([[-100, 1, 2]])
        offsets = torch.tensor([[[0, 0], [0, 1], [1, 2]]])
        loss = loss_fn(student, teacher, labels, labels, offsets, offsets)
        # Common set {0, 1} is sliced from the full-vocab log-probs without renormalizing; L1 on the top uncommon
        # probabilities is |0.1 - 0.3|
        kl_common = F.kl_div(
            torch.tensor([0.8, 0.1]).log(), torch.tensor([0.4, 0.1]).log(), reduction="sum", log_target=True
        )
        kd = kl_common + 0.2
        ce = F.cross_entropy(student[:, :2].reshape(-1, 3), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(loss_fn.last_kl_loss, kd)
        # With dynamic scaling, sg(ce / |kd|) * kd cancels ce when the partial KL is negative
        torch.testing.assert_close(loss, torch.zeros(()) if dynamic_scaling else ce + kd)
        kd_grad = torch.autograd.grad(loss - ce, student)[0]
        assert kd < 0
        assert torch.isfinite(kd_grad).all()
        assert kd_grad.abs().sum() > 0

    def test_p_kl_averages_teacher_log_probs_over_multitoken_span(self):
        projection_path = Path(self.tmp_dir) / "identity.pt"
        torch.save({"indices": torch.arange(2).unsqueeze(1), "likelihoods": torch.ones(2, 1)}, projection_path)
        loss_fn = XTokenLoss(self._config(projection_path), student_vocab_size=2, teacher_vocab_size=2)
        student = torch.tensor([[0.8, 0.2]]).log().requires_grad_()
        teacher = torch.tensor([[0.9, 0.1], [0.1, 0.9]]).log()
        kd, _, _ = loss_fn._compute_p_kl(
            student,
            teacher,
            paired=[([0], [0, 1])],
            T=1.0,
            top_idx=torch.arange(2),
            projection=loss_fn._proj_matrix(torch.device("cpu")),
        )
        # Mean of the teacher log-probs, log(0.3) for both tokens, kept unnormalized
        teacher_chunk = teacher.mean(0, keepdim=True)
        expected = F.kl_div(student.log_softmax(-1), teacher_chunk, reduction="sum", log_target=True)
        torch.testing.assert_close(kd, expected)
        torch.testing.assert_close(torch.autograd.grad(kd, student)[0], torch.autograd.grad(expected, student)[0])

    @pytest.mark.parametrize("loss_type", ["p_kl", "h_kl"])
    @pytest.mark.parametrize("skip_eos", [False, True])
    def test_accumulation_matches_full_batch_loss_and_gradients(self, loss_type, skip_eos):
        projection_path = Path(self.tmp_dir) / "identity.pt"
        torch.save({"indices": torch.arange(4).unsqueeze(1), "likelihoods": torch.ones(4, 1)}, projection_path)
        config = self._config(projection_path, loss_type)
        config.uld_skip_student_eos = config.uld_skip_teacher_eos = skip_eos
        loss_fn = XTokenLoss(
            config, student_vocab_size=4, teacher_vocab_size=4, student_eos_token_id=3, teacher_eos_token_id=3
        )
        torch.manual_seed(42)
        student = torch.randn(2, 4, 4, requires_grad=True)
        teacher = torch.randn(2, 3, 4)
        student_labels = torch.tensor([[-100, 1, 2, 3], [-100, 1, 2, -100]])
        teacher_labels = torch.tensor([[-100, 1, 3], [-100, 1, -100]])
        student_offsets = torch.tensor([[[0, 0], [0, 1], [1, 2], [2, 3]]] * 2)
        teacher_offsets = torch.tensor([[[0, 0], [0, 2], [2, 3]]] * 2)
        full = loss_fn(student, teacher, student_labels, teacher_labels, student_offsets, teacher_offsets)
        full_grad = torch.autograd.grad(full, student)[0]
        # Independent counts after shifting, EOS removal (KD only), and byte-span alignment.
        counts = torch.tensor([5, 2] if skip_eos else [5, 3])
        accumulated = sum(
            loss_fn(
                student[i : i + 1],
                teacher[i : i + 1],
                student_labels[i : i + 1],
                teacher_labels[i : i + 1],
                student_offsets[i : i + 1],
                teacher_offsets[i : i + 1],
                loss_counts=counts,
            )
            for i in range(2)
        )
        accumulated_grad = torch.autograd.grad(accumulated, student)[0]
        torch.testing.assert_close(accumulated, full)
        torch.testing.assert_close(accumulated_grad, full_grad)

    @require_torch_accelerator
    @pytest.mark.parametrize("loss_type", ["p_kl", "h_kl"])
    @pytest.mark.parametrize("dynamic_scaling", [False, True])
    @pytest.mark.parametrize("use_autocast", [False, True])
    def test_multitoken_loss_and_gradients_match_dense_loss(self, loss_type, dynamic_scaling, use_autocast):
        projection_path = Path(self.tmp_dir) / "projection.pt"
        projection = torch.tensor([[0.9, 0.1, 0, 0, 0], [0, 0.8, 0.2, 0, 0], [0, 0, 0.5, 0.5, 0], [0, 0, 0, 0.4, 0.6]])
        torch.save(
            {"indices": torch.arange(5).expand(4, -1), "likelihoods": projection},
            projection_path,
        )
        config = self._config(projection_path, loss_type, dynamic_scaling)
        config.xtoken_temperature = 2.0
        config.xtoken_vocab_topk = 3
        loss_fn = XTokenLoss(config, student_vocab_size=4, teacher_vocab_size=5)
        torch.manual_seed(42)
        dtype = torch.bfloat16 if use_autocast else torch.float32
        student = torch.randn(2, 4, 4, device=torch_device, dtype=dtype, requires_grad=True)
        teacher = torch.randn(2, 3, 5, device=torch_device, dtype=dtype, requires_grad=True)
        student_labels = torch.tensor([[-100, 1, 2, 3]] * 2, device=torch_device)
        teacher_labels = torch.tensor([[-100, 1, 2]] * 2, device=torch_device)
        student_labels[1, -1] = -100
        teacher_labels[1, -1] = -100
        valid_chunks = torch.tensor([[True, True], [True, False]], device=torch_device)
        student_offsets = torch.tensor([[[0, 0], [0, 1], [1, 2], [2, 3]]] * 2, device=torch_device)
        teacher_offsets = torch.tensor([[[0, 0], [0, 2], [2, 3]]] * 2, device=torch_device)
        with torch.autocast(torch_device, dtype=torch.bfloat16, enabled=use_autocast):
            loss = loss_fn(student, teacher, student_labels, teacher_labels, student_offsets, teacher_offsets)
        loss.backward()

        reference = student.detach().clone().requires_grad_()
        s_log = (reference[:, :3].float() / 2).log_softmax(-1)
        s_probs = s_log.exp()
        t_logits = teacher.detach().float()
        if loss_type == "p_kl":
            top_idx = t_logits.amax(dim=(0, 1)).topk(3).indices.sort().values
            projected = s_probs @ projection.to(torch_device)
            projected = torch.stack([projected[:, :2].mean(1), projected[:, 2]], dim=1)[:, :, top_idx]
            projected = projected / (projected.sum(-1, keepdim=True) + 1e-10)
            t_log = (t_logits[:, :2, top_idx] / 2).log_softmax(-1)
            kd = (
                F.kl_div((projected + 1e-10).log(), t_log, reduction="none", log_target=True)
                .sum(-1)[valid_chunks]
                .mean()
                * 4
            )
        else:
            s_chunks = torch.stack([s_log[:, :2].mean(1), s_log[:, 2]], dim=1)
            t_log = (t_logits[:, :2] / 2).log_softmax(-1)
            common_s, common_t = [0, 1, 3], [0, 1, 4]
            common = (
                F.kl_div(s_chunks[:, :, common_s], t_log[:, :, common_t], reduction="none", log_target=True)
                .sum(-1)[valid_chunks]
                .mean()
            )
            s_uncommon = s_chunks[:, :, [2]].exp()
            t_uncommon = t_log[:, :, [2, 3]].exp().sort(-1, descending=True).values[:, :, :1]
            kd = (common + (s_uncommon - t_uncommon).abs().sum(-1)[valid_chunks].mean()) * 4
        ce = F.cross_entropy(reference[:, :3].float().reshape(-1, 4), student_labels[:, 1:].reshape(-1))
        expected = ce + kd * (ce.detach().abs() / kd.detach().abs() if dynamic_scaling else 1)
        expected.backward()
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(student.grad, reference.grad, atol=1e-5, rtol=1e-5)
        assert teacher.grad is None
        assert torch.count_nonzero(student.grad[:, -1]) == 0

    @pytest.mark.parametrize("loss_type", ["p_kl", "h_kl"])
    def test_fully_masked_batch_has_zero_gradients(self, loss_type):
        config = self._config(Path(self.tmp_dir) / "unused.pt", loss_type, dynamic_scaling=True)
        loss_fn = XTokenLoss(config, student_vocab_size=4, teacher_vocab_size=4)
        student = torch.randn(1, 3, 4, requires_grad=True)
        teacher = torch.randn_like(student, requires_grad=True)
        labels = torch.full((1, 3), -100)
        offsets = torch.zeros(1, 3, 2, dtype=torch.long)
        loss = loss_fn(student, teacher, labels, labels, offsets, offsets)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(0.0))
        assert torch.count_nonzero(student.grad) == 0
        assert teacher.grad is None

    def test_truncated_prompt_keeps_predictable_completion_tokens(self):
        loss_fn = XTokenLoss(self._config("unused.pt"), student_vocab_size=4, teacher_vocab_size=4)
        student = torch.randn(1, 3, 4, requires_grad=True)
        student_labels = torch.tensor([[1, 2, 3]])
        teacher_labels = torch.full((1, 3), -100)
        offsets = torch.tensor([[[0, 1], [1, 2], [2, 3]]])
        loss = loss_fn(student, torch.randn_like(student), student_labels, teacher_labels, offsets, offsets)
        expected = F.cross_entropy(student[:, :2].reshape(-1, 4), student_labels[:, 1:].reshape(-1))
        torch.testing.assert_close(loss, expected)
        loss.backward()
        assert student.grad[:, :2].abs().sum() > 0
        assert torch.count_nonzero(student.grad[:, -1]) == 0

    def test_ce_is_kept_without_teacher_span_and_trains_eos(self):
        projection_path = Path(self.tmp_dir) / "identity.pt"
        torch.save(
            {"indices": torch.arange(4).unsqueeze(1), "likelihoods": torch.ones(4, 1)},
            projection_path,
        )
        loss_fn = XTokenLoss(
            self._config(projection_path),
            student_vocab_size=4,
            teacher_vocab_size=4,
            student_eos_token_id=3,
            teacher_eos_token_id=3,
        )
        student_logits = torch.randn(1, 3, 4)
        student_labels = torch.tensor([[-100, 1, 3]])
        teacher_labels = torch.full((1, 3), -100)
        byte_offsets = torch.tensor([[[0, 0], [0, 1], [1, 2]]])

        loss = loss_fn(
            student_logits,
            torch.randn(1, 3, 4),
            student_labels,
            teacher_labels,
            byte_offsets,
            byte_offsets,
        )

        expected = torch.nn.functional.cross_entropy(student_logits[:, :2].flatten(0, 1), torch.tensor([1, 3]))
        torch.testing.assert_close(loss, expected)


@pytest.mark.parametrize(
    "teacher_id", [pytest.param(_TINY_LLAMA, id="llama3.2"), pytest.param(_TINY_QWEN2, id="qwen2.5")]
)
@pytest.mark.parametrize("loss_type", ["p_kl", "h_kl"])
def test_xtoken_train_step_smoke(tmp_path, loss_type, teacher_id):
    """X-Token off-policy training runs one step end to end."""
    student = AutoModelForCausalLM.from_pretrained(_TINY_LLAMA, dtype=torch.bfloat16)
    teacher = AutoModelForCausalLM.from_pretrained(teacher_id, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(_TINY_LLAMA)
    dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train[:4]")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    vocab_size = student.config.vocab_size
    projection_path = tmp_path / "identity.pt"
    torch.save(
        {"indices": torch.arange(vocab_size).unsqueeze(1), "likelihoods": torch.ones(vocab_size, 1)},
        projection_path,
    )
    args = GOLDConfig(
        output_dir=str(tmp_path),
        report_to="none",
        bf16=True,
        max_steps=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        max_completion_length=8,
        max_length=512,
        lmbda=0.0,
        temperature=1.0,
        num_generations=1,
        use_vllm=False,
        use_extended_uld=False,
        xtoken_loss_type=loss_type,
        xtoken_projection_matrix_path=str(projection_path),
        teacher_tokenizer_name_or_path=teacher_id,
        log_completions=False,
        save_strategy="no",
        eval_strategy="no",
        logging_strategy="no",
        dataloader_drop_last=True,
    )
    trainer = GOLDTrainer(
        model=student,
        teacher_model=teacher,
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
    )

    train_output = trainer.train()

    assert torch.isfinite(torch.tensor(train_output.training_loss))


@pytest.mark.parametrize("loss_type", ["p_kl", "h_kl"])
def test_xtoken_accumulation_matches_full_batch_update(tmp_path, loss_type):
    tokenizer = AutoTokenizer.from_pretrained(_TINY_LLAMA)
    tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_dict(
        {
            "prompt": ["Hello", "Hello"],
            "completion": [" world.", " This is a much longer completion with several tokens."],
        }
    )
    projection_path = tmp_path / "identity.pt"
    torch.save(
        {"indices": torch.arange(len(tokenizer)).unsqueeze(1), "likelihoods": torch.ones(len(tokenizer), 1)},
        projection_path,
    )
    updates = []
    for accumulation_steps in (1, 2):
        student = AutoModelForCausalLM.from_pretrained(_TINY_LLAMA, dtype=torch.float32)
        teacher = AutoModelForCausalLM.from_pretrained(_TINY_QWEN2, dtype=torch.float32)
        initial = {name: param.detach().clone() for name, param in student.named_parameters()}
        args = GOLDConfig(
            output_dir=str(tmp_path / str(accumulation_steps)),
            report_to="none",
            use_cpu=True,
            bf16=False,
            max_steps=2,
            per_device_train_batch_size=2 // accumulation_steps,
            gradient_accumulation_steps=accumulation_steps,
            learning_rate=0.01,
            lr_scheduler_type="constant",
            optim="sgd",
            max_grad_norm=0.0,
            max_length=128,
            max_completion_length=8,
            lmbda=0.0,
            num_generations=1,
            xtoken_loss_type=loss_type,
            xtoken_projection_matrix_path=str(projection_path),
            xtoken_dynamic_scaling=False,
            xtoken_vocab_topk=0,
            xtoken_ce_scale=1.0,
            teacher_tokenizer_name_or_path=_TINY_QWEN2,
            log_completions=False,
            save_strategy="no",
            logging_strategy="no",
            dataloader_drop_last=True,
        )
        trainer = GOLDTrainer(
            model=student, teacher_model=teacher, args=args, train_dataset=dataset, processing_class=tokenizer
        )
        trainer.train()
        updates.append({name: param.detach() - initial[name] for name, param in student.named_parameters()})
    assert any(update.abs().sum() > 0 for update in updates[0].values())
    for name in updates[0]:
        torch.testing.assert_close(updates[0][name], updates[1][name], atol=1e-7, rtol=1e-4)


@require_vision
@require_kernels
@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
def test_train_vlm_flash_attention_image_mask_raises(tmp_path, vlm_dataset):
    if torch.version.hip:
        attn_implementation = "kernels-community/aiter-flash-attn@v2"
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
        attn_implementation = "kernels-community/flash-attn4"
    else:
        attn_implementation = "kernels-community/flash-attn3"
    training_args = GOLDConfig(
        output_dir=str(tmp_path),
        # On the language model only, which transformers does not check (#8862)
        model_init_kwargs={"attn_implementation": {"text_config": attn_implementation}},
        report_to="none",
    )
    with pytest.raises(ValueError, match="FlashAttention"):
        GOLDTrainer(
            model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            teacher_model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            args=training_args,
            train_dataset=vlm_dataset,
        )


@require_vision
@require_kernels
@pytest.mark.skipif(
    not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
    reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
)
def test_train_vlm_flash_attention_teacher_image_mask_raises(tmp_path, vlm_dataset):
    if torch.version.hip:
        attn_implementation = "kernels-community/aiter-flash-attn@v2"
    elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
        attn_implementation = "kernels-community/flash-attn4"
    else:
        attn_implementation = "kernels-community/flash-attn3"
    training_args = GOLDConfig(
        output_dir=str(tmp_path),
        # On the language model only, which transformers does not check (#8862)
        teacher_model_init_kwargs={"attn_implementation": {"text_config": attn_implementation}},
        report_to="none",
    )
    with pytest.raises(ValueError, match="FlashAttention"):
        GOLDTrainer(
            model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            teacher_model="trl-internal-testing/tiny-Gemma3ForConditionalGeneration",
            args=training_args,
            train_dataset=vlm_dataset,
        )
