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

from unittest.mock import patch

import pytest
import torch
import transformers
from datasets import Dataset, DatasetDict
from packaging.version import Version
from transformers import AutoModelForCausalLM, TrainerCallback
from transformers.utils import is_peft_available

from trl.experimental.sdft import SDFTConfig, SDFTTrainer
from trl.experimental.sdft.loss_utils import compute_full_logit_self_distillation_loss

from ..testing_utils import TrlTestCase, require_peft


if is_peft_available():
    from peft import LoraConfig, get_peft_model_state_dict


class SelfDistillationCaptureCallback(TrainerCallback):
    def __init__(self):
        self.captured_generation_prompts = None
        self.captured_old_per_token_logps = None
        self.captured_prompt_ids = None
        self.generation_batch_build_count = 0

    def on_generation_prompts_selected(self, generation_prompts=None, **kwargs):
        if self.captured_generation_prompts is None and generation_prompts is not None:
            self.captured_generation_prompts = generation_prompts

    def on_self_distillation_batch_prepared(self, old_per_token_logps=None, prompt_ids=None, **kwargs):
        if self.captured_old_per_token_logps is None and old_per_token_logps is not None:
            self.captured_old_per_token_logps = old_per_token_logps.detach().cpu()
        if self.captured_prompt_ids is None and prompt_ids is not None:
            self.captured_prompt_ids = prompt_ids.detach().cpu()

    def on_generation_batch_built(self, **kwargs):
        self.generation_batch_build_count += 1


class RecordingTeacherClient:
    """Stands in for the vLLM server client and records scoring requests."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def get_sequence_logprobs(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class TestSDFTTrainer(TrlTestCase):
    @staticmethod
    def _trainable_param_snapshot(model):
        return {name: param.detach().clone() for name, param in model.named_parameters() if param.requires_grad}

    @staticmethod
    def _assert_any_trainable_param_changed(model, previous_trainable_params):
        assert any(
            not torch.allclose(previous_param, model.get_parameter(name), rtol=1e-12, atol=1e-12)
            for name, previous_param in previous_trainable_params.items()
        )

    def test_trust_remote_code(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )
        model_id = "trl-internal-testing/tiny-RemoteForCausalLM"

        with pytest.raises(ValueError, match="custom code"):
            SDFTTrainer(
                model=model_id,
                args=SDFTConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
            )

        trainer = SDFTTrainer(
            model=model_id,
            args=SDFTConfig(output_dir=self.tmp_dir, report_to="none", trust_remote_code=True),
            train_dataset=dataset,
        )
        assert type(trainer.model).__name__ == "RemoteForCausalLM"

    def test_init_stops_on_chat_template_end_of_turn_token(self):
        # Gemma's generation config and tokenizer stop only on <eos> (1), not on the template's <end_of_turn> (#8566)
        dataset = Dataset.from_dict(
            {
                "prompt": [
                    [{"role": "user", "content": "Solve 2+2."}],
                    [{"role": "user", "content": "Name the capital of France."}],
                ],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-GemmaForCausalLM",
            args=SDFTConfig(output_dir=self.tmp_dir, report_to="none"),
            train_dataset=dataset,
        )
        assert trainer.eos_token_ids == [1, 107]
        assert trainer.generation_config.eos_token_id == [1, 107]
        assert trainer.model.generation_config.eos_token_id == [1, 107]

    def test_train(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": [
                    "Example answer: 4.",
                    "Example answer: Paris.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )

        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )
        previous_trainable_params = self._trainable_param_snapshot(trainer.model)

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        self._assert_any_trainable_param_changed(trainer.model, previous_trainable_params)

    @pytest.mark.parametrize(
        "prompts",
        [
            pytest.param(
                [
                    [{"role": "user", "content": "Solve 2+2."}],
                    [{"role": "user", "content": "Name the capital of France."}],
                ],
                id="conversational",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="transformers<5.23 ignores return_tensors=None in apply_chat_template "
                    "(huggingface/transformers#50103)",
                ),
            ),
            pytest.param(
                ["Solve 2+2.", "Name the capital of France."],
                id="standard",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
        ],
    )
    def test_train_vlm_prompts_of_different_lengths(self, prompts):
        dataset = Dataset.from_dict(
            {"prompt": prompts, "privileged_context": ["Example answer: 4.", "Example answer: Paris."]}
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # both prompts in the same batch
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.5.0"),
        reason="Gemma4 models were introduced in transformers-5.5.0",
    )
    @pytest.mark.parametrize(
        "prompts",
        [
            pytest.param(
                [
                    [{"role": "user", "content": "What is 2+2?"}],
                    [{"role": "user", "content": "Name the capital of France."}],
                ],
                id="conversational",
            ),
            pytest.param(["What is 2+2?", "Name the capital of France."], id="standard"),
        ],
    )
    def test_train_vlm_prompts_not_padded(self, prompts):
        # Some processors pad by default: shorter prompts must not keep the pad tokens (huggingface/transformers#52162)
        dataset = Dataset.from_dict(
            {"prompt": prompts, "privileged_context": ["Example answer: 4.", "Example answer: Paris."]}
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # both prompts in the same batch
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        with patch.object(SDFTTrainer, "compute_loss", wraps=trainer.compute_loss) as compute_loss:
            trainer.train()

        pad_token_id = trainer.processing_class.tokenizer.pad_token_id
        for call in compute_loss.call_args_list:
            inputs = call.args[1]
            assert pad_token_id not in inputs["prompt_ids"][inputs["prompt_mask"].bool()]

    def test_teacher_model_like_model_instance(self):
        # A student passed as an instance has no `model_init_kwargs`: the teacher is built with its dtype and attention
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype=torch.bfloat16, attn_implementation="eager"
        )
        training_args = SDFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SDFTTrainer(model=model, args=training_args, train_dataset=dataset)

        assert trainer.teacher_model.dtype == torch.bfloat16
        assert trainer.teacher_model.config._attn_implementation == "eager"

    @pytest.mark.parametrize("eval_dataset_type", ["dataset", "dataset_dict", "dict_of_dataset", "none"])
    def test_init_with_eval_dataset(self, eval_dataset_type):
        # Streaming datasets are not yet supported in SDFT
        train_dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )
        eval_split = Dataset.from_dict({"prompt": ["Solve 3+3."], "privileged_context": ["Example answer: 6."]})

        if eval_dataset_type == "none":
            eval_dataset = None
        elif eval_dataset_type == "dataset":
            eval_dataset = eval_split
        elif eval_dataset_type == "dataset_dict":
            eval_dataset = DatasetDict({"data1": eval_split, "data2": eval_split})
        else:  # "dict_of_dataset"
            eval_dataset = {"data1": eval_split, "data2": eval_split}

        training_args = SDFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        # SDFT tokenizes prompts/completions on the fly during generation, so eval datasets are stored as-is.
        if eval_dataset_type == "none":
            assert trainer.eval_dataset is None
        elif isinstance(trainer.eval_dataset, dict):
            assert set(trainer.eval_dataset.keys()) == {"data1", "data2"}
        else:
            assert trainer.eval_dataset is eval_dataset

    def test_train_rejects_none_privileged_context(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2."],
                "privileged_context": [None],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )

        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )

        with pytest.raises(ValueError, match="`privileged_context` must not be `None`"):
            trainer.train()

    def test_train_with_generate_from_teacher(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Solve 3+3."],
                "privileged_context": [
                    "Teacher hint: answer with 4 and explain briefly.",
                    "Teacher hint: answer with 6 and explain briefly.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            generate_from_teacher=True,
            report_to="none",
        )

        capture_callback = SelfDistillationCaptureCallback()
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            callbacks=[capture_callback],
        )

        trainer.train()

        assert capture_callback.captured_generation_prompts == [
            "Solve 2+2.\n\nTeacher hint: answer with 4 and explain briefly."
        ]
        student_prompt_text = trainer.processing_class.decode(
            capture_callback.captured_prompt_ids[0],
            skip_special_tokens=True,
        )
        assert "Teacher hint" not in student_prompt_text
        assert "Solve 2+2." in student_prompt_text

    def test_train_with_chat_template_kwargs(self):
        dataset = Dataset.from_dict(
            {
                "prompt": [
                    [{"role": "user", "content": "Solve 2+2."}],
                    [{"role": "user", "content": "Solve 3+3."}],
                ],
                "privileged_context": [
                    "Teacher hint: answer with 4.",
                    "Teacher hint: answer with 6.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            chat_template_kwargs={"enable_thinking": False},
            report_to="none",
        )

        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM",
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = self._trainable_param_snapshot(trainer.model)

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        self._assert_any_trainable_param_changed(trainer.model, previous_trainable_params)

    @require_peft
    def test_peft_init_is_seeded(self):
        # Two trainers with the same seed start from the same adapter weights
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )
        adapters = []
        for global_seed in range(2):
            torch.manual_seed(global_seed)  # a different global RNG state, as in two separate runs
            trainer = SDFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                args=SDFTConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
                peft_config=LoraConfig(),
            )
            adapters.append({n: p.clone() for n, p in trainer.model.named_parameters() if "lora_A" in n})

        assert adapters[0]
        for n, param in adapters[0].items():
            assert torch.equal(param, adapters[1][n]), f"Parameter {n} differs between the two trainers."

    @require_peft
    def test_train_with_peft_model(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": [
                    "Example answer: 4.",
                    "Example answer: Paris.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )

        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
            ),
        )

        previous_trainable_params = self._trainable_param_snapshot(trainer.model)

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        self._assert_any_trainable_param_changed(trainer.model, previous_trainable_params)

    @require_peft
    def test_train_with_peft_model_and_ema_teacher_sync(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": [
                    "Example answer: 4.",
                    "Example answer: Paris.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            max_completion_length=8,
            max_steps=2,
            num_generations=1,
            teacher_model_kind="ema",
            teacher_update_rate=1.0,
            teacher_sync_steps=1,
            report_to="none",
        )

        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(
                task_type="CAUSAL_LM",
                target_modules=["q_proj", "v_proj"],
            ),
        )
        assert "teacher" in trainer.model.peft_config
        assert all(
            torch.count_nonzero(param) == 0
            for param in get_peft_model_state_dict(trainer.model, adapter_name="teacher").values()
        )

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.model.active_adapter == "default"
        # With an update rate of 1, each sync copies the student adapter into the teacher adapter
        state_dict = trainer.accelerator.get_state_dict(trainer.model_wrapped)
        # ZeRO-3 consolidates the weights on rank zero.
        if trainer.accelerator.is_main_process:
            student_params = get_peft_model_state_dict(trainer.model, state_dict=state_dict)
            teacher_params = get_peft_model_state_dict(trainer.model, state_dict=state_dict, adapter_name="teacher")
            assert student_params.keys() == teacher_params.keys()
            for name, param in student_params.items():
                torch.testing.assert_close(teacher_params[name], param, rtol=0, atol=0, msg=name)

    def test_train_populates_old_log_probs_for_distillation_clipping_when_misaligned(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Solve 3+3."],
                "privileged_context": [
                    "Example answer: 4.",
                    "Example answer: 6.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=3,
            steps_per_generation=2,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            report_to="none",
        )

        capture_callback = SelfDistillationCaptureCallback()
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            callbacks=[capture_callback],
        )

        trainer.train()

        assert capture_callback.captured_old_per_token_logps is not None

    def test_train_with_generate_from_teacher_skips_old_log_probs_for_distillation_clipping(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Solve 3+3."],
                "privileged_context": [
                    "Teacher hint: answer with 4.",
                    "Teacher hint: answer with 6.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=3,
            steps_per_generation=2,
            max_completion_length=8,
            max_steps=1,
            num_generations=1,
            generate_from_teacher=True,
            report_to="none",
        )

        capture_callback = SelfDistillationCaptureCallback()
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            callbacks=[capture_callback],
        )

        trainer.train()

        assert capture_callback.captured_old_per_token_logps is None

    def test_train_reuses_buffered_generation_batches(self):
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Solve 3+3."],
                "privileged_context": [
                    "Example answer: 4.",
                    "Example answer: 6.",
                ],
            }
        )

        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,
            per_device_train_batch_size=1,
            steps_per_generation=2,
            max_completion_length=8,
            max_steps=2,
            num_generations=1,
            report_to="none",
        )

        capture_callback = SelfDistillationCaptureCallback()
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            callbacks=[capture_callback],
        )

        trainer.train()

        assert capture_callback.generation_batch_build_count == 1

    def test_server_loss_finite_with_masked_and_padded_rows(self):
        # Drives the teacher-server path through `compute_loss` with a fake server client: row 0 is fully masked
        # (zero-length scored completion) and row 1 has a shorter completion than the padded batch, so the client
        # response is ragged and the padded tail comes back as -inf. Neither may leak NaN or inf.
        dataset = Dataset.from_dict({"prompt": ["Solve 2+2."], "privileged_context": ["Example answer: 4."]})
        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_completion_length=3,
            num_generations=1,
            distillation_mode="topk_logits",
            distillation_topk=2,
            distillation_alpha=0.5,
            distillation_add_tail=True,
            distillation_is_clip=None,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )
        trainer.use_teacher_server = True
        trainer.teacher_client = RecordingTeacherClient(
            {
                "actual_logprobs": [[], [[-1.1], [-0.4]]],
                "logprobs": [[], [[-1.1, -1.5], [-0.4, -0.9]]],
                "logprob_token_ids": [[], [[14, 15], [16, 17]]],
            }
        )

        device = next(trainer.model.parameters()).device
        batch = {
            "prompt_ids": torch.tensor([[10, 11], [12, 13]], device=device),
            "prompt_mask": torch.tensor([[1, 1], [1, 1]], device=device),
            "completion_ids": torch.tensor([[14, 15, 16], [17, 18, 19]], device=device),
            "completion_mask": torch.tensor([[0, 0, 0], [1, 1, 0]], device=device),
            "teacher_input_ids": torch.tensor([[20, 21, 22, 14, 15, 16], [23, 24, 25, 17, 18, 19]], device=device),
            "teacher_attention_mask": torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0]], device=device),
        }

        loss = trainer.compute_loss(trainer.model, batch)

        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)
        assert trainer.teacher_client.calls[0]["top_logprobs"] == 2

    def test_pad_token_id_synced_with_model_config(self):
        # This model's tokenizer has no pad token, so the trainer falls back to the eos token. The model configs must
        # follow: otherwise `Trainer` realigns them at train time and reports it as a change the user did not make.
        dataset = Dataset.from_dict(
            {
                "prompt": ["Solve 2+2.", "Name the capital of France."],
                "privileged_context": ["Example answer: 4.", "Example answer: Paris."],
            }
        )

        training_args = SDFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-MistralForCausalLM-0.2", args=training_args, train_dataset=dataset
        )

        pad_token_id = trainer.processing_class.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    @staticmethod
    def _expected_full_logit_loss(trainer, batch, expected_loss_mask):
        logits_to_keep = batch["completion_ids"].size(1)
        student_input_ids = torch.cat([batch["prompt_ids"], batch["completion_ids"]], dim=1)
        student_attention_mask = torch.cat([batch["prompt_mask"], batch["completion_mask"]], dim=1)
        with torch.no_grad():
            student_logits = trainer.model(
                input_ids=student_input_ids, attention_mask=student_attention_mask, use_cache=False
            ).logits[:, -(logits_to_keep + 1) : -1, :]
            teacher_logits = trainer.teacher_model(
                input_ids=batch["teacher_input_ids"], attention_mask=batch["teacher_attention_mask"], use_cache=False
            ).logits[:, -(logits_to_keep + 1) : -1, :]
            per_token_loss = compute_full_logit_self_distillation_loss(
                student_logits / trainer.temperature,
                teacher_logits / trainer.temperature,
                distillation_alpha=trainer.args.distillation_alpha,
            )
            return ((per_token_loss * expected_loss_mask).sum(-1) / expected_loss_mask.sum(-1).clamp(min=1.0)).mean()

    def test_skip_loss_until_token_id_local_path(self):
        # Delimiter masking drops positions < first occurrence while keeping absent-delimiter rows unchanged,
        # ignoring delimiter tokens inside right-padding, and keeping pre-delimiter tokens in causal attention.
        dataset = Dataset.from_dict({"prompt": ["Solve 2+2."], "privileged_context": ["Example answer: 4."]})
        delimiter_id = 99
        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_completion_length=5,
            num_generations=1,
            distillation_mode="full_logits",
            distillation_alpha=0.5,
            distillation_is_clip=None,
            skip_loss_until_token_id=delimiter_id,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )
        trainer.model.eval()
        trainer.teacher_model.eval()

        device = next(trainer.model.parameters()).device
        completion_ids = torch.tensor(
            [
                [10, 11, delimiter_id, 12, 13],  # delimiter at index 2
                [10, 11, 12, 13, 14],  # delimiter absent
                [10, delimiter_id, 12, delimiter_id, 14],  # multiple delimiters (first at index 1)
                [10, 11, 12, delimiter_id, delimiter_id],  # delimiter only in right-padding
                [delimiter_id, 11, 12, 13, 14],  # delimiter at index 0
                [10, 11, delimiter_id, 13, 14],  # delimiter at last valid token
            ],
            device=device,
        )
        completion_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 0, 0],
            ],
            device=device,
        )
        batch = {
            "prompt_ids": torch.tensor([[1, 2]] * 6, device=device),
            "prompt_mask": torch.tensor([[1, 1]] * 6, device=device),
            "completion_ids": completion_ids,
            "completion_mask": completion_mask.clone(),
            "teacher_input_ids": torch.cat([torch.tensor([[3, 4, 5]] * 6, device=device), completion_ids], dim=1),
            "teacher_attention_mask": torch.cat(
                [torch.tensor([[1, 1, 1]] * 6, device=device), completion_mask], dim=1
            ),
        }

        loss = trainer.compute_loss(trainer.model, batch)

        expected_loss_mask = torch.tensor(
            [
                [0, 0, 1, 1, 1],
                [1, 1, 1, 1, 0],
                [0, 1, 1, 1, 1],
                [1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1],
                [0, 0, 1, 0, 0],
            ],
            device=device,
        )
        expected_loss = self._expected_full_logit_loss(trainer, batch, expected_loss_mask)
        unmasked_loss = self._expected_full_logit_loss(trainer, batch, completion_mask)

        assert torch.isfinite(loss)
        torch.testing.assert_close(loss, expected_loss)
        assert not torch.allclose(loss, unmasked_loss)
        # completion_mask passed for attention must remain unmutated so pre-delimiter tokens stay in causal attention.
        assert torch.equal(batch["completion_mask"], completion_mask)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)

    def test_skip_loss_until_token_id_combined_with_num_loss_tokens_to_skip(self):
        # Combined with `num_loss_tokens_to_skip`, the effective skip is `max(num_loss_tokens_to_skip, delimiter_pos)`.
        dataset = Dataset.from_dict({"prompt": ["Solve 2+2."], "privileged_context": ["Example answer: 4."]})
        delimiter_id = 99
        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_completion_length=5,
            num_generations=1,
            distillation_mode="full_logits",
            distillation_alpha=0.5,
            distillation_is_clip=None,
            num_loss_tokens_to_skip=2,
            skip_loss_until_token_id=delimiter_id,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )
        trainer.model.eval()
        trainer.teacher_model.eval()

        device = next(trainer.model.parameters()).device
        completion_ids = torch.tensor(
            [
                [10, delimiter_id, 12, 13, 14],  # delimiter_pos=1 < 2 -> effective skip 2
                [10, 11, 12, delimiter_id, 14],  # delimiter_pos=3 > 2 -> effective skip 3
                [10, 11, 12, 13, 14],  # absent -> effective skip 2
            ],
            device=device,
        )
        completion_mask = torch.tensor(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1],
                [1, 1, 1, 1, 0],
            ],
            device=device,
        )
        batch = {
            "prompt_ids": torch.tensor([[1, 2]] * 3, device=device),
            "prompt_mask": torch.tensor([[1, 1]] * 3, device=device),
            "completion_ids": completion_ids,
            "completion_mask": completion_mask.clone(),
            "teacher_input_ids": torch.cat([torch.tensor([[3, 4, 5]] * 3, device=device), completion_ids], dim=1),
            "teacher_attention_mask": torch.cat(
                [torch.tensor([[1, 1, 1]] * 3, device=device), completion_mask], dim=1
            ),
        }

        loss = trainer.compute_loss(trainer.model, batch)

        expected_loss_mask = torch.tensor(
            [
                [0, 0, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [0, 0, 1, 1, 0],
            ],
            device=device,
        )
        fixed_skip_only_mask = torch.tensor(
            [
                [0, 0, 1, 1, 1],
                [0, 0, 1, 1, 1],
                [0, 0, 1, 1, 0],
            ],
            device=device,
        )
        delimiter_only_mask = torch.tensor(
            [
                [0, 1, 1, 1, 1],
                [0, 0, 0, 1, 1],
                [1, 1, 1, 1, 0],
            ],
            device=device,
        )
        expected_loss = self._expected_full_logit_loss(trainer, batch, expected_loss_mask)
        fixed_skip_only_loss = self._expected_full_logit_loss(trainer, batch, fixed_skip_only_mask)
        delimiter_only_loss = self._expected_full_logit_loss(trainer, batch, delimiter_only_mask)

        torch.testing.assert_close(loss, expected_loss)
        assert not torch.allclose(loss, fixed_skip_only_loss)
        assert not torch.allclose(loss, delimiter_only_loss)

    def test_skip_loss_until_token_id_server_path(self):
        # On the teacher-server path, positions masked by `skip_loss_until_token_id` are excluded from `required` and
        # from the distillation loss, while post-delimiter tokens and absent-delimiter rows are still scored.
        dataset = Dataset.from_dict({"prompt": ["Solve 2+2."], "privileged_context": ["Example answer: 4."]})
        delimiter_id = 99
        training_args = SDFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_completion_length=4,
            num_generations=1,
            distillation_mode="topk_logits",
            distillation_topk=2,
            distillation_alpha=0.5,
            distillation_is_clip=None,
            skip_loss_until_token_id=delimiter_id,
            report_to="none",
        )
        trainer = SDFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
        )
        trainer.use_teacher_server = True

        device = next(trainer.model.parameters()).device
        batch = {
            "prompt_ids": torch.tensor([[10, 11], [12, 13]], device=device),
            "prompt_mask": torch.tensor([[1, 1], [1, 1]], device=device),
            "completion_ids": torch.tensor(
                [
                    [14, 15, delimiter_id, 16],  # delimiter at index 2; positions 0, 1 masked out
                    [17, 18, 19, 20],  # delimiter absent; positions 0, 1, 2 kept, position 3 padded
                ],
                device=device,
            ),
            "completion_mask": torch.tensor([[1, 1, 1, 1], [1, 1, 1, 0]], device=device),
            "teacher_input_ids": torch.tensor(
                [[20, 21, 22, 14, 15, delimiter_id, 16], [23, 24, 25, 17, 18, 19, 20]], device=device
            ),
            "teacher_attention_mask": torch.tensor([[1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 0]], device=device),
        }

        # Pre-delimiter positions (row 0, indices 0 and 1) carry different values across the two runs, including -inf
        # in the second run; both must produce identical finite losses and gradients.
        trainer.teacher_client = RecordingTeacherClient(
            {
                "actual_logprobs": [[[-0.5], [-0.5], [-1.1], [-0.4]], [[-0.8], [-0.6], [-0.3]]],
                "logprobs": [
                    [[-0.5, -1.2], [-0.5, -1.2], [-1.1, -1.5], [-0.4, -0.9]],
                    [[-0.8, -1.4], [-0.6, -1.3], [-0.3, -1.0]],
                ],
                "logprob_token_ids": [
                    [[14, 15], [15, 16], [delimiter_id, 16], [16, 17]],
                    [[17, 18], [18, 19], [19, 20]],
                ],
            }
        )
        loss_with_finite_prefix = trainer.compute_loss(trainer.model, batch)

        trainer.teacher_client = RecordingTeacherClient(
            {
                "actual_logprobs": [[[float("-inf")], [float("-inf")], [-1.1], [-0.4]], [[-0.8], [-0.6], [-0.3]]],
                "logprobs": [
                    [[float("-inf"), float("-inf")], [float("-inf"), float("-inf")], [-1.1, -1.5], [-0.4, -0.9]],
                    [[-0.8, -1.4], [-0.6, -1.3], [-0.3, -1.0]],
                ],
                "logprob_token_ids": [
                    [[14, 15], [15, 16], [delimiter_id, 16], [16, 17]],
                    [[17, 18], [18, 19], [19, 20]],
                ],
            }
        )
        loss_with_inf_prefix = trainer.compute_loss(trainer.model, batch)

        assert torch.isfinite(loss_with_inf_prefix)
        torch.testing.assert_close(loss_with_finite_prefix, loss_with_inf_prefix, rtol=0, atol=0)
        loss_with_inf_prefix.backward()
        assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)
