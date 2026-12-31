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
import os
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.functional as F
from datasets import Dataset, DatasetDict, IterableDatasetDict, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from trl.experimental.iw_opd import IWOPDConfig, IWOPDTrainer
from trl.experimental.iw_opd.iw_opd_trainer import (
    _add_tail_bucket,
    _jsd_divergence,
    _RepeatBatchDataLoader,
    build_teacher_request_inputs,
)

from ..testing_utils import TrlTestCase


def _make_distillation_config_kwargs(tmp_path):
    return {"output_dir": str(tmp_path), "report_to": "none"}


def _build_server_result(teacher_logits, inputs, temperature=1.0):
    """Simulate a vLLM server response with variable-length per-sample completions."""
    _, _, completion_lengths = build_teacher_request_inputs(
        inputs["input_ids"],
        inputs["attention_mask"],
        prompt_attention_mask=inputs.get("prompt_attention_mask"),
        labels=inputs.get("labels"),
    )

    label_mask = inputs["labels"] != -100
    actual_logprobs = []
    logprobs = []
    logprob_token_ids = []

    for i, comp_len in enumerate(completion_lengths):
        if comp_len == 0:
            actual_logprobs.append([])
            logprobs.append([])
            logprob_token_ids.append([])
            continue

        comp_start = int(torch.nonzero(label_mask[i], as_tuple=False)[0].item())
        sample_logits = teacher_logits[i, comp_start - 1 : comp_start - 1 + comp_len, :]
        sample_log_probs = F.log_softmax(sample_logits / temperature, dim=-1)
        comp_tokens = inputs["input_ids"][i, comp_start : comp_start + comp_len]

        top1_ids = sample_logits.argmax(dim=-1, keepdim=True)
        top1_lps = sample_log_probs.gather(dim=-1, index=top1_ids)
        actual_lps = sample_log_probs.gather(dim=-1, index=comp_tokens.unsqueeze(-1))

        actual_logprobs.append(actual_lps.tolist())
        logprobs.append(top1_lps.tolist())
        logprob_token_ids.append(top1_ids.tolist())

    return {
        "actual_logprobs": actual_logprobs,
        "logprobs": logprobs,
        "logprob_token_ids": logprob_token_ids,
    }


class RecordingTeacherClient:
    def __init__(self):
        self.calls = []
        self.result = None

    def get_sequence_logprobs(self, sequences, prompt_lengths, top_logprobs, temperature):
        self.calls.append(
            {
                "sequences": sequences,
                "prompt_lengths": prompt_lengths,
                "top_logprobs": top_logprobs,
                "temperature": temperature,
            }
        )
        return self.result


def _ragged_server_response():
    # Two samples with completion lengths 1 and 3 respectively; matches the wire format
    # of VLLMClient.get_sequence_logprobs (per-sample shape (comp_len, top_k=1)).
    return {
        "logprobs": [[[-2.3]], [[-1.1], [-0.4], [-3.0]]],
        "logprob_token_ids": [[[90]], [[90], [9217], [100]]],
        "actual_logprobs": [[[-2.3]], [[-1.1], [-0.4], [-3.0]]],
    }


def _canned_teacher_logprobs(**kwargs):
    # Fabricate ragged per-sample logprobs matching the requested sequence shapes.
    sequences = kwargs["sequences"]
    prompt_lengths = kwargs["prompt_lengths"]
    top_k = kwargs.get("top_logprobs", 1)
    logprobs, token_ids, actual = [], [], []
    for seq, plen in zip(sequences, prompt_lengths, strict=True):
        comp_len = len(seq) - plen
        logprobs.append([[-1.0 - 0.05 * i] * top_k for i in range(comp_len)])
        token_ids.append([[int(seq[plen + i])] * top_k for i in range(comp_len)])
        actual.append([[-1.0 - 0.05 * i] for i in range(comp_len)])
    return {"logprobs": logprobs, "logprob_token_ids": token_ids, "actual_logprobs": actual}


def _variable_length_dataset():
    return Dataset.from_list(
        [
            {"messages": [{"role": "user", "content": "What's 2+2?"}, {"role": "assistant", "content": "4."}]},
            {
                "messages": [
                    {"role": "user", "content": "Name three primary colors."},
                    {
                        "role": "assistant",
                        "content": "Red, green, and blue are the three primary colors commonly used in additive color mixing.",
                    },
                ]
            },
        ]
    )


def test_distillation_config_rejects_invalid_reverse_kl_top_1_mode(tmp_path):
    with pytest.raises(ValueError, match="`reverse_kl_top_1_mode` must be one of"):
        IWOPDConfig(**_make_distillation_config_kwargs(tmp_path), reverse_kl_top_1_mode="invalid")


def test_distillation_config_rejects_invalid_distillation_objective(tmp_path):
    with pytest.raises(ValueError, match="`distillation_objective` must be one of"):
        IWOPDConfig(**_make_distillation_config_kwargs(tmp_path), distillation_objective="invalid")


def test_distillation_config_rejects_invalid_iw_opd_gamma(tmp_path):
    with pytest.raises(ValueError, match="`iw_opd_gamma` must be non-negative"):
        IWOPDConfig(**_make_distillation_config_kwargs(tmp_path), iw_opd_gamma=-0.1)


def test_distillation_config_rejects_invalid_iw_opd_epsilon(tmp_path):
    with pytest.raises(ValueError, match="`iw_opd_epsilon` must be positive"):
        IWOPDConfig(**_make_distillation_config_kwargs(tmp_path), iw_opd_epsilon=0.0)


def test_distillation_config_rejects_iw_opd_when_not_fully_on_policy(tmp_path):
    with pytest.raises(ValueError, match="`distillation_objective='iw_opd'` requires `lmbda=1.0`"):
        IWOPDConfig(
            **_make_distillation_config_kwargs(tmp_path),
            distillation_objective="iw_opd",
            lmbda=0.5,
        )


def test_distillation_config_rejects_iw_opd_with_argmax_top_1_mode(tmp_path):
    with pytest.raises(
        ValueError, match="`distillation_objective='iw_opd'` requires `reverse_kl_top_1_mode='sampled'`"
    ):
        IWOPDConfig(
            **_make_distillation_config_kwargs(tmp_path),
            distillation_objective="iw_opd",
            reverse_kl_top_1_mode="argmax",
        )


def test_distillation_config_rejects_teacher_server_with_reverse_kl_argmax(tmp_path):
    with pytest.raises(ValueError, match="`reverse_kl_top_1_mode='argmax'` is not supported"):
        IWOPDConfig(
            **_make_distillation_config_kwargs(tmp_path),
            distillation_objective="jsd",
            use_teacher_server=True,
            teacher_model_server_url="http://localhost:8000",
            reverse_kl_top_1_mode="argmax",
        )


def test_distillation_config_rejects_teacher_server_mixed_loss_without_top_1(tmp_path):
    with pytest.raises(ValueError, match="`loss_top_k` must be 1 when using `use_teacher_server=True` with `beta>0`"):
        IWOPDConfig(
            **_make_distillation_config_kwargs(tmp_path),
            use_teacher_server=True,
            teacher_model_server_url="http://localhost:8000",
            beta=0.5,
            loss_top_k=2,
        )


def test_distillation_config_requires_teacher_server_url(tmp_path):
    with pytest.raises(ValueError, match="`teacher_model_server_url` must be set when `use_teacher_server=True`"):
        IWOPDConfig(
            **_make_distillation_config_kwargs(tmp_path),
            use_teacher_server=True,
            beta=0.5,
            loss_top_k=1,
        )


@pytest.mark.parametrize(
    (
        "input_ids",
        "attention_mask",
        "prompt_attention_mask",
        "labels",
        "expected_sequences",
        "expected_prompt_lengths",
        "expected_completion_lengths",
    ),
    [
        pytest.param(
            torch.tensor([[0, 0, 10, 11, 12, 20, 21], [30, 31, 32, 33, 34, 40, 41]], dtype=torch.long),
            torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long),
            None,
            torch.tensor(
                [[-100, -100, -100, -100, -100, 20, 21], [-100, -100, -100, -100, -100, 40, 41]],
                dtype=torch.long,
            ),
            [[10, 11, 12, 20, 21], [30, 31, 32, 33, 34, 40, 41]],
            [3, 5],
            [2, 2],
            id="variable_prompt_lengths",
        ),
        pytest.param(
            torch.tensor(
                [[0, 0, 10, 11, 12, 20, 21, 0, 0], [30, 31, 32, 33, 34, 40, 41, 0, 0]],
                dtype=torch.long,
            ),
            torch.tensor(
                [[0, 0, 1, 1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1, 1, 0, 0]],
                dtype=torch.long,
            ),
            torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]], dtype=torch.long),
            torch.tensor(
                [
                    [-100, -100, -100, -100, -100, 20, 21, -100, -100],
                    [-100, -100, -100, -100, -100, 40, 41, -100, -100],
                ],
                dtype=torch.long,
            ),
            [[10, 11, 12, 20, 21], [30, 31, 32, 33, 34, 40, 41]],
            [3, 5],
            [2, 2],
            id="padded_on_policy_completions",
        ),
        pytest.param(
            torch.tensor([[10, 11, 12]], dtype=torch.long),
            torch.tensor([[1, 1, 1]], dtype=torch.long),
            None,
            torch.tensor([[-100, -100, -100]], dtype=torch.long),
            [[10, 11, 12]],
            [3],
            [0],
            id="empty_completion",
        ),
    ],
)
def test_build_teacher_request_inputs(
    input_ids,
    attention_mask,
    prompt_attention_mask,
    labels,
    expected_sequences,
    expected_prompt_lengths,
    expected_completion_lengths,
):
    sequences, prompt_lengths, completion_lengths = build_teacher_request_inputs(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_attention_mask=prompt_attention_mask,
        labels=labels,
    )

    assert sequences == expected_sequences
    assert prompt_lengths == expected_prompt_lengths
    assert completion_lengths == expected_completion_lengths


class TestGetTeacherTokenLogprobsFromServer(TrlTestCase):
    def test_variable_lengths_use_neg_inf_sentinel_at_padding(self, monkeypatch):
        from trl.generation import vllm_client as vllm_client_module

        # Stand in for the teacher server, which cannot run here
        teacher_client = MagicMock()
        teacher_client.get_sequence_logprobs.return_value = _ragged_server_response()
        monkeypatch.setattr(vllm_client_module, "VLLMClient", lambda *args, **kwargs: teacher_client)
        trainer = IWOPDTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=IWOPDConfig(
                output_dir=self.tmp_dir,
                report_to="none",
                use_teacher_server=True,
                teacher_model_server_url="http://localhost:8000",
            ),
            train_dataset=_variable_length_dataset(),
        )

        inputs = {
            "input_ids": torch.tensor([[10, 11, 90, 0, 0], [10, 11, 90, 9217, 100]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]),
            "labels": torch.tensor([[-100, -100, 90, -100, -100], [-100, -100, 90, 9217, 100]]),
        }

        out = trainer._get_teacher_token_logprobs_from_server(inputs, aligned_prompt_length=2)

        assert out["actual_logprobs"].shape == (2, 3)
        assert out["topk_logprobs"].shape == (2, 3, 1)

        # Real completion positions preserved.
        assert out["actual_logprobs"][0, 0].item() == pytest.approx(-2.3, rel=1e-5)
        assert out["actual_logprobs"][1, 0].item() == pytest.approx(-1.1, rel=1e-5)
        assert out["actual_logprobs"][1, 2].item() == pytest.approx(-3.0, rel=1e-5)

        # Sample 0 is 1 token long; positions 1 and 2 are padded with the -inf sentinel.
        assert out["actual_logprobs"][0, 1].item() == float("-inf")
        assert out["actual_logprobs"][0, 2].item() == float("-inf")
        assert out["topk_logprobs"][0, 1, 0].item() == float("-inf")

        # Sample 1 is full-length and fully finite.
        assert torch.isfinite(out["actual_logprobs"][1, :]).all()


class TestServerReverseKLPaddingMask(TrlTestCase):
    def test_mask_keeps_forward_and_backward_finite(self):
        # Simulates the getter's output: sample 0 has completion length 1 (positions 1-2
        # padded with -inf), sample 1 is full-length.
        teacher_topk = torch.tensor(
            [[[-2.3], [float("-inf")], [float("-inf")]], [[-1.1], [-0.4], [-3.0]]],
            dtype=torch.float32,
        )
        labels = torch.tensor([[90, -100, -100], [90, 9217, 100]])

        # Strategy B: neutralise -inf at labels == -100 before the divergence math.
        pad_mask = (labels == -100).unsqueeze(-1)
        zero = torch.zeros((), dtype=teacher_topk.dtype)
        teacher_topk = torch.where(pad_mask, zero, teacher_topk)

        valid_mask = torch.ones_like(teacher_topk, dtype=torch.bool)
        teacher_with_tail, support_mask = _add_tail_bucket(teacher_topk, valid_mask)
        assert torch.isfinite(teacher_with_tail).all()

        raw_student = torch.randn(2, 3, 2, requires_grad=True)
        student_log_probs = F.log_softmax(raw_student, dim=-1)
        loss = _jsd_divergence(student_log_probs, teacher_with_tail, beta=1.0, support_mask=support_mask)
        assert torch.isfinite(loss).all()

        loss.sum().backward()
        assert torch.isfinite(raw_student.grad).all()


class TestGeneralizedJSDLoss(TrlTestCase):
    def setup_method(self):
        self.batch_size = 2
        self.seq_length = 3
        self.vocab_size = 5
        self.student_logits = torch.randn(self.batch_size, self.seq_length, self.vocab_size)
        self.teacher_logits = torch.randn(self.batch_size, self.seq_length, self.vocab_size)

    def test_uniform_distribution(self):
        logits = torch.ones(1, 1, self.vocab_size)
        loss = IWOPDTrainer.generalized_jsd_loss(logits, logits)
        assert round(abs(loss.item() - 0), 5) == 0

    def test_generalized_jsd_loss_edge_cases(self):
        # Setup
        student_logits = torch.log(torch.tensor([[0.1, 0.9]])).unsqueeze(0)
        teacher_logits = torch.log(torch.tensor([[0.9, 0.1]])).unsqueeze(0)

        # Case 1: beta = 1 (should be equivalent to KL(student || teacher))
        loss_beta_1 = IWOPDTrainer.generalized_jsd_loss(student_logits, teacher_logits, beta=1)
        expected_loss_beta_1 = F.kl_div(
            F.log_softmax(teacher_logits, dim=-1), F.softmax(student_logits, dim=-1), reduction="batchmean"
        )
        assert round(abs(loss_beta_1.item() - expected_loss_beta_1.item()), 5) == 0

        # Case 2: beta = 0 (should be equivalent to KL(teacher || student))
        loss_beta_0 = IWOPDTrainer.generalized_jsd_loss(student_logits, teacher_logits, beta=0)
        expected_loss_beta_0 = F.kl_div(
            F.log_softmax(student_logits, dim=-1), F.softmax(teacher_logits, dim=-1), reduction="batchmean"
        )
        assert round(abs(loss_beta_0.item() - expected_loss_beta_0.item()), 5) == 0

    def test_output_shape(self):
        loss = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits)
        assert torch.is_tensor(loss)
        assert loss.shape == torch.Size([])

    def test_beta_values(self):
        loss_beta_0 = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, beta=0)
        loss_beta_1 = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, beta=1)
        assert loss_beta_0 != loss_beta_1

    def test_temperature_scaling(self):
        loss_temp_1 = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, temperature=1)
        loss_temp_2 = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, temperature=2)
        assert loss_temp_1 != loss_temp_2

    def test_reduction_methods(self):
        loss_batchmean = IWOPDTrainer.generalized_jsd_loss(
            self.student_logits, self.teacher_logits, reduction="batchmean"
        )
        loss_sum = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, reduction="sum")
        loss_mean = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, reduction="mean")
        loss_none = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, reduction="none")

        assert loss_batchmean.shape == torch.Size([])
        assert loss_sum.shape == torch.Size([])
        assert loss_mean.shape == torch.Size([])
        assert loss_none.shape == self.student_logits.shape

    def test_symmetry(self):
        student_teacher = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, beta=0.1)
        teacher_student = IWOPDTrainer.generalized_jsd_loss(self.teacher_logits, self.student_logits, beta=0.1)
        assert student_teacher != teacher_student

        student_teacher = IWOPDTrainer.generalized_jsd_loss(self.student_logits, self.teacher_logits, beta=0.5)
        teacher_student = IWOPDTrainer.generalized_jsd_loss(self.teacher_logits, self.student_logits, beta=0.5)
        assert student_teacher == teacher_student

    def test_zero_loss_for_identical_inputs(self):
        identical_logits = torch.randn(self.batch_size, self.seq_length, self.vocab_size)
        loss = IWOPDTrainer.generalized_jsd_loss(identical_logits, identical_logits)
        assert round(abs(loss.item() - 0), 6) == 0


def test_generalized_jsd_loss_with_bfloat16_student_and_teacher():
    generator = torch.Generator().manual_seed(42)
    student = torch.randn(1, 2, 151936, generator=generator).to(torch.bfloat16).requires_grad_()
    teacher = (student.detach().float() + 0.05 * torch.randn(1, 2, 151936, generator=generator)).to(torch.bfloat16)
    loss = IWOPDTrainer.generalized_jsd_loss(student, teacher, beta=0.5)
    expected = IWOPDTrainer.generalized_jsd_loss(student.float(), teacher.float(), beta=0.5)
    assert loss.item() >= 0
    torch.testing.assert_close(loss, expected, rtol=1e-5, atol=1e-8)
    loss.backward()
    assert student.grad is not None and torch.isfinite(student.grad).all()


class TestIWOPDTrainer(TrlTestCase):
    def setup_method(self):
        self.model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

    def _make_args(self, **kwargs):
        args = {
            "output_dir": self.tmp_dir,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 1,
            "max_steps": 1,
            "save_strategy": "no",
            "report_to": "none",
            "disable_tqdm": True,
            "use_cpu": True,
            "bf16": False,
            "lmbda": 0.0,
            # These are the JSD-path tests inherited from the DistillationTrainer suite; IWOPDConfig now defaults
            # distillation_objective to "iw_opd", so pin "jsd" here. IW-OPD tests override it via kwargs.
            "distillation_objective": "jsd",
            "max_length": 128,
            "max_completion_length": 32,
            "model_init_kwargs": {"dtype": "float32", "device_map": None},
            "teacher_model_init_kwargs": {"dtype": "float32", "device_map": None},
        }
        args.update(kwargs)
        return IWOPDConfig(**args)

    def _make_local_trainer(self, **kwargs):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        return IWOPDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=self._make_args(**kwargs),
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )

    def _make_server_trainer(self, **kwargs):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        return IWOPDTrainer(
            model=self.model_id,
            teacher_model=None,
            args=self._make_args(use_teacher_server=True, teacher_model_server_url="http://localhost:8000", **kwargs),
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )

    def _make_batch(self, trainer):
        examples = [trainer.train_dataset[i] for i in range(2)]
        return trainer.data_collator(examples)

    @staticmethod
    def _move_batch_to_device(batch, device):
        return {key: value.to(device) for key, value in batch.items()}

    def test_distillation_trainer_train_runs_with_local_teacher(self):
        training_args = self._make_args(
            dataloader_drop_last=True,
            eval_strategy="steps",
            max_steps=4,
            eval_steps=2,
            save_strategy="steps",
            save_steps=2,
            per_device_eval_batch_size=2,
        )
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")
        trainer = IWOPDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            processing_class=self.tokenizer,
        )

        train_result = trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[0]["eval_loss"] is not None
        # Student and teacher are the same model, so the JSD is exactly zero up to float32 rounding.
        assert train_result.metrics["train_loss"] == pytest.approx(0.0, abs=1e-6)
        assert "model.safetensors" in os.listdir(self.tmp_dir + "/checkpoint-2")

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
        train_dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        if eval_dataset_type == "none":
            eval_dataset = None
        else:
            streaming = "iterable" in eval_dataset_type
            eval_split = load_dataset(
                "trl-internal-testing/zen", "conversational_language_modeling", split="test", streaming=streaming
            )
            if eval_dataset_type in ("dataset", "iterable_dataset"):
                eval_dataset = eval_split
            elif eval_dataset_type in ("dataset_dict", "iterable_dataset_dict"):
                dataset_dict_cls = IterableDatasetDict if streaming else DatasetDict
                eval_dataset = dataset_dict_cls({"data1": eval_split, "data2": eval_split})
            else:  # "dict_of_dataset" or "dict_of_iterable_dataset"
                eval_dataset = {"data1": eval_split, "data2": eval_split}

        training_args = IWOPDConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = IWOPDTrainer(
            model=self.model_id,
            teacher_model=self.model_id,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
        )

        # The distillation collator consumes raw examples, so eval datasets are stored as-is (not tokenized).
        if eval_dataset_type == "none":
            assert trainer.eval_dataset is None
        elif isinstance(trainer.eval_dataset, dict):
            assert set(trainer.eval_dataset.keys()) == {"data1", "data2"}
        else:
            assert trainer.eval_dataset is eval_dataset

    @pytest.mark.parametrize("objective", ["iw_opd", "jsd"])
    def test_loss_with_bfloat16_student_logits(self, objective):
        trainer = self._make_local_trainer(
            distillation_objective=objective,
            lmbda=1.0 if objective == "iw_opd" else 0.0,
            beta=0.5,
            loss_top_k=1,
            model_init_kwargs={"dtype": "bfloat16", "device_map": None},
        )
        batch = self._move_batch_to_device(self._make_batch(trainer), trainer.accelerator.device)
        trainer.model.eval()
        with torch.no_grad():
            student_logits = trainer.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            teacher_logits = trainer.teacher_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits.float()
            assert student_logits.dtype == torch.bfloat16
            prompt_length = trainer._compute_prompt_length(batch)
            student_logits = student_logits[:, prompt_length - 1 : -1, :].float()
            teacher_logits = teacher_logits[:, prompt_length - 1 : -1, :]
            labels = batch["labels"][:, prompt_length:]
            completion_tokens = batch["input_ids"][:, prompt_length:]
            if objective == "iw_opd":
                teacher_log_probs = F.log_softmax(teacher_logits / trainer.temperature, dim=-1)
                teacher_actual_logprobs = teacher_log_probs.gather(-1, completion_tokens.unsqueeze(-1)).squeeze(-1)
                expected = trainer._compute_iw_opd_loss(
                    student_logits, completion_tokens, labels, teacher_actual_logprobs
                )
            else:
                expected = trainer._compute_local_sparse_top_1_divergence_loss(
                    student_logits, teacher_logits, completion_tokens, labels
                )
            actual = trainer.compute_loss(trainer.model, batch)
        torch.testing.assert_close(actual, expected)

    def test_loss_with_bfloat16_teacher_logits(self):
        trainer = self._make_local_trainer(
            beta=0.5, loss_top_k=0, teacher_model_init_kwargs={"dtype": "bfloat16", "device_map": None}
        )
        batch = self._move_batch_to_device(self._make_batch(trainer), trainer.accelerator.device)
        trainer.model.eval()
        with torch.no_grad():
            student_logits = trainer.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            teacher_logits = trainer.teacher_model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
            ).logits
            assert teacher_logits.dtype == torch.bfloat16
            prompt_length = trainer._compute_prompt_length(batch)
            expected = trainer.generalized_jsd_loss(
                student_logits=student_logits[:, prompt_length - 1 : -1, :],
                teacher_logits=teacher_logits[:, prompt_length - 1 : -1, :].float(),
                labels=batch["labels"][:, prompt_length:],
                beta=trainer.beta,
                temperature=trainer.temperature,
                top_k=trainer.loss_top_k,
                add_tail=trainer.loss_add_tail,
            )
            actual = trainer.compute_loss(trainer.model, batch)
        torch.testing.assert_close(actual, expected)

    @pytest.mark.parametrize("loss_top_k", [0, 1])
    def test_loss_normalizes_by_num_items_in_batch(self, loss_top_k):
        # When `num_items_in_batch` is passed (as under gradient accumulation), the divergence loss must be reduced as
        # sum / num_items_in_batch rather than the local per-microbatch mean. See issue #4719. Both the full-vocabulary
        # JSD path (loss_top_k=0) and the default mixed top-1 path (loss_top_k=1) route through
        # `_reduce_divergence_loss`, so both must honor `num_items_in_batch`.
        trainer = self._make_local_trainer(beta=0.5, loss_top_k=loss_top_k)

        # Diverge the teacher from the student so the divergence is well above fp noise (else the loss is ~0).
        torch.manual_seed(0)
        with torch.no_grad():
            for p in trainer.teacher_model.parameters():
                p.add_(0.5 * torch.randn_like(p))

        batch = self._move_batch_to_device(self._make_batch(trainer), trainer.accelerator.device)

        # Number of valid (non-ignored) tokens in the local batch, sliced the same way `compute_loss` does.
        prompt_length = trainer._compute_prompt_length(batch)
        num_valid = (batch["labels"][:, prompt_length:] != -100).sum()

        trainer.model.eval()
        with torch.no_grad():
            loss_mean = trainer.compute_loss(trainer.model, batch)  # num_items_in_batch=None -> local mean
            loss_global = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid)
            loss_double = trainer.compute_loss(trainer.model, batch, num_items_in_batch=num_valid * 2)

        # With num_items_in_batch equal to the local valid-token count, sum/N equals the local mean.
        torch.testing.assert_close(loss_global, loss_mean, rtol=1e-4, atol=1e-6)
        # Doubling the global count exactly halves the loss (sum / num_items is linear in 1/num_items).
        torch.testing.assert_close(loss_double, loss_mean / 2, rtol=1e-4, atol=1e-6)

    def test_sampled_mode_matches_between_local_and_external_teachers(self, monkeypatch):
        import trl.generation.vllm_client as vllm_client_module

        teacher_client = RecordingTeacherClient()
        monkeypatch.setattr(vllm_client_module, "VLLMClient", lambda *args, **kwargs: teacher_client)

        local_trainer = self._make_local_trainer(beta=0.5, loss_top_k=1, reverse_kl_top_1_mode="sampled")
        server_trainer = self._make_server_trainer(beta=0.5, loss_top_k=1)

        cpu_inputs = self._make_batch(local_trainer)
        expected_sequences, expected_prompt_lengths, _ = build_teacher_request_inputs(
            cpu_inputs["input_ids"],
            cpu_inputs["attention_mask"],
            prompt_attention_mask=cpu_inputs["prompt_attention_mask"],
            labels=cpu_inputs["labels"],
        )

        local_inputs = self._move_batch_to_device(cpu_inputs, local_trainer.accelerator.device)
        server_inputs = self._move_batch_to_device(cpu_inputs, server_trainer.accelerator.device)

        local_trainer.teacher_model.eval()
        with torch.no_grad():
            teacher_logits = local_trainer.teacher_model(
                input_ids=local_inputs["input_ids"],
                attention_mask=local_inputs["attention_mask"],
            ).logits
            teacher_client.result = _build_server_result(
                teacher_logits,
                local_inputs,
                temperature=local_trainer.temperature,
            )
            local_loss = local_trainer.compute_loss(local_trainer.model, local_inputs)
            server_loss = server_trainer.compute_loss(server_trainer.model, server_inputs)

        assert teacher_client.calls[0]["sequences"] == expected_sequences
        assert teacher_client.calls[0]["prompt_lengths"] == expected_prompt_lengths
        assert teacher_client.calls[0]["top_logprobs"] == 1
        torch.testing.assert_close(local_loss, server_loss)

    def test_iw_opd_prefix_weights_and_loss(self):
        trainer = self._make_local_trainer(distillation_objective="iw_opd", lmbda=1.0, iw_opd_gamma=0.5)
        trainer.model.train()

        student_logits = torch.zeros(2, 3, 4, requires_grad=True)
        completion_tokens = torch.tensor([[0, 1, 2], [1, 2, 3]])
        labels = torch.tensor([[0, 1, 2], [1, -100, -100]])
        student_logprob = -math.log(4)
        teacher_actual_logprobs = torch.tensor(
            [
                [student_logprob + 0.2, student_logprob - 0.3, student_logprob + 0.5],
                [student_logprob + 0.4, float("-inf"), float("-inf")],
            ]
        )

        loss = trainer._compute_iw_opd_loss(
            student_logits=student_logits,
            completion_tokens=completion_tokens,
            labels=labels,
            teacher_actual_logprobs=teacher_actual_logprobs,
        )

        advantages = torch.tensor([[0.2, -0.3, 0.5], [0.4, 0.0, 0.0]])
        weights = torch.tensor([[1.5, 1.4, 1.25], [1.5, 1.0, 1.0]])
        expected = -student_logprob * (weights * advantages).sum() / 4

        torch.testing.assert_close(loss, expected)
        assert trainer._metrics["train"]["iw_opd/max_weight"] == [1.5]
        assert trainer._metrics["train"]["iw_opd/min_weight"] == [1.25]

        # Under gradient accumulation the sum is divided by the global token count instead of the local one
        loss_ga = trainer._compute_iw_opd_loss(
            student_logits=student_logits,
            completion_tokens=completion_tokens,
            labels=labels,
            teacher_actual_logprobs=teacher_actual_logprobs,
            num_items_in_batch=8,
        )
        torch.testing.assert_close(loss_ga, expected * 4 / 8)

        loss.backward()
        assert student_logits.grad is not None
        assert torch.isfinite(student_logits.grad).all()

    def test_iw_opd_uses_cached_rollout_logprobs(self):
        trainer = self._make_local_trainer(
            distillation_objective="iw_opd", lmbda=1.0, iw_opd_gamma=0.0, max_completion_length=3
        )
        trainer.model.train()

        student_logits = torch.zeros(1, 2, 4, requires_grad=True)
        completion_tokens = torch.tensor([[0, 1]])
        labels = torch.tensor([[0, 1]])
        current_student_logprob = -math.log(4)
        rollout_logprobs = torch.tensor([[-0.5, -0.25]])
        teacher_actual_logprobs = torch.tensor([[-0.2, -0.05]])

        loss = trainer._compute_iw_opd_loss(
            student_logits=student_logits,
            completion_tokens=completion_tokens,
            labels=labels,
            teacher_actual_logprobs=teacher_actual_logprobs,
            rollout_logprobs=rollout_logprobs,
        )

        expected_advantage_sum = (teacher_actual_logprobs - rollout_logprobs).sum()
        expected = -current_student_logprob * expected_advantage_sum / 2
        torch.testing.assert_close(loss, expected)

        # Buffer layout: with mixed prompt lengths, prompt_length (shortest real prompt) is smaller than the
        # padded prompt width, so rollout logprobs must be stored at full sequence width to survive the
        # labels-style slice in compute_loss.
        trainer._buffered_inputs = [None]
        trainer._buffered_text_logs = [None]

        trainer._store_completions_in_buffer(
            slices=[{}],
            on_policy_indices=[0],
            local_slice_indices=[0, 0],
            local_prompts=[torch.tensor([5]), torch.tensor([6, 7])],
            completion_ids=[[11, 12, 13], [14]],
            logprobs=[[[-0.1], [-0.2], [-0.3]], [[-0.4]]],
            logprob_token_ids=[[[11], [12], [13]], [[14]]],
        )

        buffered = trainer._buffered_inputs[0]
        labels = buffered["labels"]
        rollout_logprobs = buffered["rollout_logprobs"]
        assert rollout_logprobs.shape == labels.shape

        prompt_length = trainer._compute_prompt_length(buffered)
        assert prompt_length == 1
        sliced_labels = labels[:, prompt_length:]
        sliced_rollout = rollout_logprobs[:, prompt_length:]
        expected = {(0, 11): -0.1, (0, 12): -0.2, (0, 13): -0.3, (1, 14): -0.4}
        valid = sliced_labels != -100
        assert valid.sum() == 4
        for row, col in valid.nonzero().tolist():
            token = int(sliced_labels[row, col])
            torch.testing.assert_close(sliced_rollout[row, col].item(), expected[(row, token)])

    def test_iw_opd_train_runs_with_local_teacher(self):
        trainer = self._make_local_trainer(
            distillation_objective="iw_opd",
            lmbda=1.0,
            max_completion_length=8,
        )

        train_result = trainer.train()

        assert train_result.metrics["train_loss"] is not None
        assert math.isfinite(train_result.metrics["train_loss"])
        assert any("iw_opd/mean_weight" in record for record in trainer.state.log_history)

    def test_server_loss_with_bfloat16_student_logits(self, monkeypatch):
        import trl.generation.vllm_client as vllm_client_module

        teacher_client = RecordingTeacherClient()
        monkeypatch.setattr(vllm_client_module, "VLLMClient", lambda *args, **kwargs: teacher_client)
        trainer = self._make_server_trainer(beta=0.0, model_init_kwargs={"dtype": "bfloat16", "device_map": None})
        inputs = self._move_batch_to_device(self._make_batch(trainer), trainer.accelerator.device)
        sequences, prompt_lengths, _ = build_teacher_request_inputs(
            inputs["input_ids"],
            inputs["attention_mask"],
            prompt_attention_mask=inputs["prompt_attention_mask"],
            labels=inputs["labels"],
        )
        teacher_client.result = _canned_teacher_logprobs(
            sequences=sequences, prompt_lengths=prompt_lengths, top_logprobs=1
        )
        trainer.model.eval()
        with torch.no_grad():
            student_logits = trainer.model(
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]
            ).logits
            assert student_logits.dtype == torch.bfloat16
            prompt_length = trainer._compute_prompt_length(inputs)
            teacher_result = trainer._get_teacher_token_logprobs_from_server(inputs, prompt_length)
            comp_len = teacher_result["actual_logprobs"].shape[1]
            student_logits = student_logits[:, prompt_length - 1 : -1, :].float()
            student_log_probs = F.log_softmax(student_logits / trainer.temperature, dim=-1)
            expected = trainer._compute_server_forward_kl_loss(
                teacher_result, student_log_probs[:, :comp_len, :], inputs["labels"][:, prompt_length:][:, :comp_len]
            )
            actual = trainer.compute_loss(trainer.model, inputs)
        torch.testing.assert_close(actual, expected)

    def test_iw_opd_server_path_uses_actual_logprobs(self, monkeypatch):
        import trl.generation.vllm_client as vllm_client_module

        teacher_client = RecordingTeacherClient()
        monkeypatch.setattr(vllm_client_module, "VLLMClient", lambda *args, **kwargs: teacher_client)

        trainer = self._make_server_trainer(distillation_objective="iw_opd", lmbda=1.0)
        inputs = self._move_batch_to_device(self._make_batch(trainer), trainer.accelerator.device)
        sequences, prompt_lengths, _ = build_teacher_request_inputs(
            inputs["input_ids"],
            inputs["attention_mask"],
            prompt_attention_mask=inputs["prompt_attention_mask"],
            labels=inputs["labels"],
        )
        teacher_client.result = _canned_teacher_logprobs(
            sequences=sequences,
            prompt_lengths=prompt_lengths,
            top_logprobs=1,
        )

        loss = trainer.compute_loss(trainer.model, inputs)

        assert torch.isfinite(loss)
        assert teacher_client.calls[0]["top_logprobs"] == 1

    def test_pad_token_id_synced_with_model_config(self):
        # This model's tokenizer has no pad token, so the trainer falls back to the eos token. The model configs must
        # follow: otherwise `Trainer` realigns them at train time and reports it as a change the user did not make.
        model_id = "trl-internal-testing/tiny-MistralForCausalLM-0.2"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        trainer = IWOPDTrainer(
            model=model_id,
            teacher_model=model_id,
            args=IWOPDConfig(output_dir=self.tmp_dir, report_to="none"),
            train_dataset=dataset,
        )

        pad_token_id = trainer.processing_class.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    def test_vllm_sync_on_resume_mid_cycle(self, monkeypatch):
        # Regression test: `VLLMGeneration` builds its engine before the checkpoint is loaded, so after resuming it
        # holds the initial model weights until the next `sync_weights()`. That sync must happen on the first step after
        # resuming, even when the resumed `global_step` is not a multiple of `vllm_sync_frequency`.
        import trl.experimental.iw_opd.iw_opd_trainer as iw_opd_trainer_module

        events = []
        eos_token_id = self.tokenizer.eos_token_id

        class FakeVLLMGeneration:
            def __init__(self, **kwargs):
                pass

            def sync_weights(self):
                events.append("sync")

            def generate(self, prompts, images, num_generations):
                events.append("generate")
                return None, [[eos_token_id] for _ in prompts], None, None, None

        # CI does not install vLLM
        monkeypatch.setattr(iw_opd_trainer_module, "is_vllm_available", lambda: True)
        monkeypatch.setattr(iw_opd_trainer_module, "VLLMGeneration", FakeVLLMGeneration)

        common = {
            "use_vllm": True,
            "lmbda": 1.0,
            "max_completion_length": 8,
            "vllm_sync_frequency": 5,
            "save_strategy": "steps",
            "save_steps": 3,
        }
        # Train up to a checkpoint at step 3, which is not a multiple of `vllm_sync_frequency`
        self._make_local_trainer(max_steps=3, **common).train()
        assert os.path.isdir(os.path.join(self.tmp_dir, "checkpoint-3"))

        # Resume from it: the first step after resuming must sync before generating
        events.clear()
        trainer = self._make_local_trainer(max_steps=5, **common)
        trainer.train(resume_from_checkpoint=True)

        assert events[0] == "sync"
        # Steps 3 and 4 are within one `vllm_sync_frequency` of each other, so only one sync happens
        assert events.count("sync") == 1


class TestIWOPDTrainerServerPath(TrlTestCase):
    @classmethod
    def setup_class(cls):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.tokenizer = AutoTokenizer.from_pretrained(model_id)
        cls.tokenizer.pad_token = cls.tokenizer.eos_token
        cls.model_id = model_id

    def _run_one_step(self, bs, ga, monkeypatch):
        from trl.generation import vllm_client as vllm_client_module

        fake_client = MagicMock()
        fake_client.get_sequence_logprobs.side_effect = _canned_teacher_logprobs
        monkeypatch.setattr(vllm_client_module, "VLLMClient", lambda *a, **kw: fake_client)

        config = IWOPDConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=bs,
            gradient_accumulation_steps=ga,
            learning_rate=1e-4,
            max_length=64,
            max_prompt_length=32,
            max_completion_length=32,
            use_teacher_server=True,
            teacher_model_server_url="http://fake-teacher.invalid:8000",
            loss_top_k=1,
            beta=1.0,
            lmbda=0.0,
            distillation_objective="jsd",
            loss_add_tail=True,
            save_strategy="no",
            report_to="none",
            logging_steps=1,
            bf16=False,
        )
        model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.float32).to(self.device)
        trainer = IWOPDTrainer(
            model=model,
            args=config,
            train_dataset=_variable_length_dataset(),
            processing_class=self.tokenizer,
        )
        trainer.teacher_client = fake_client
        trainer.train()
        return [rec for rec in trainer.state.log_history if "grad_norm" in rec]

    @pytest.mark.parametrize(("bs", "ga"), [(1, 2), (2, 1)])
    def test_reverse_kl_finite_grad_with_ragged_batch(self, bs, ga, monkeypatch):
        records = self._run_one_step(bs=bs, ga=ga, monkeypatch=monkeypatch)
        assert records, "Expected at least one grad_norm log entry during training"
        for record in records:
            assert math.isfinite(record["grad_norm"]), f"grad_norm={record['grad_norm']} leaked -inf into backward"
            assert math.isfinite(record["loss"])


def test_repeat_batch_dataloader_delegates_set_epoch_via_getattr():
    class DummyDataLoader:
        def __init__(self):
            self.epoch = None

        def __iter__(self):
            yield {"x": 1}

        def __len__(self):
            return 1

        def set_epoch(self, epoch):
            self.epoch = epoch

    dataloader = DummyDataLoader()
    wrapper = _RepeatBatchDataLoader(dataloader, repeat_count=2)

    wrapper.set_epoch(7)

    assert dataloader.epoch == 7
