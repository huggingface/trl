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

import pytest
import torch
import transformers
from datasets import Dataset, DatasetDict, features, load_dataset
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import is_peft_available, is_vision_available

from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer

from ..testing_utils import TrlTestCase, require_peft, require_torch_accelerator, require_vision, require_vllm


if is_peft_available():
    from peft import LoraConfig


if is_vision_available():
    import numpy as np
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor


class TestOnlineDPOTrainer(TrlTestCase):
    def setup_method(self):
        self.model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        self.model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype="float32")
        self.ref_model = AutoModelForCausalLM.from_pretrained(self.model_id)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.reward_model_id = "trl-internal-testing/tiny-LlamaForCausalLM-3.2"
        self.reward_model = AutoModelForSequenceClassification.from_pretrained(self.reward_model_id, num_labels=1)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(self.reward_model_id)
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token

    def test_trust_remote_code(self):
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        model_id = "trl-internal-testing/tiny-RemoteForCausalLM"
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        with pytest.raises(ValueError, match="custom code"):
            OnlineDPOTrainer(
                model=model_id,
                reward_funcs=self.reward_model,
                args=OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
                processing_class=tokenizer,
                reward_processing_classes=self.reward_tokenizer,
            )

        trainer = OnlineDPOTrainer(
            model=model_id,
            reward_funcs=self.reward_model,
            args=OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none", trust_remote_code=True),
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )
        assert type(trainer.model).__name__ == "RemoteForCausalLM"

    @pytest.mark.parametrize("config_name", ["standard_prompt_only", "conversational_prompt_only"])
    def test_train(self, config_name):
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", config_name, split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )
        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    def test_generation_stops_on_every_eos_token_id(self):
        # Phi-3.5 ends a turn with `<|end|>` (32007), which only its generation config declares as eos, not its
        # tokenizer: generation must stop on it too, and not only on the tokenizer's `<|endoftext|>` (32000)
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        model_id = "trl-internal-testing/tiny-Phi3ForCausalLM-3.5"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token
        trainer = OnlineDPOTrainer(
            model=model_id,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        assert trainer.eos_token_ids == [32007, 32001, 32000]
        assert trainer.generation_config.eos_token_id == trainer.eos_token_ids

    def test_init_stops_on_chat_template_end_of_turn_token(self):
        # Gemma's generation config and tokenizer stop only on <eos> (1), not on the template's <end_of_turn> (#8566)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        trainer = OnlineDPOTrainer(
            model="trl-internal-testing/tiny-GemmaForCausalLM",
            reward_funcs=self.reward_model,
            args=OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none"),
            train_dataset=dataset,
            reward_processing_classes=self.reward_tokenizer,
        )
        assert trainer.eos_token_ids == [1, 107]
        assert trainer.generation_config.eos_token_id == [1, 107]
        assert trainer.model.generation_config.eos_token_id == [1, 107]

    @pytest.mark.parametrize("eval_dataset_type", ["dataset", "dataset_dict", "dict_of_dataset", "none"])
    def test_init_with_eval_dataset(self, eval_dataset_type):
        # Streaming datasets are not yet supported in OnlineDPO
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only")

        if eval_dataset_type == "none":
            eval_dataset = None
        elif eval_dataset_type == "dataset":
            eval_dataset = dataset["test"]
        elif eval_dataset_type == "dataset_dict":
            eval_dataset = DatasetDict({"data1": dataset["test"], "data2": dataset["test"]})
        else:  # "dict_of_dataset"
            eval_dataset = {"data1": dataset["test"], "data2": dataset["test"]}

        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=eval_dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        if eval_dataset_type == "none":
            assert trainer.eval_dataset is None
        elif isinstance(trainer.eval_dataset, dict):
            assert set(trainer.eval_dataset.keys()) == {"data1", "data2"}
        else:
            assert trainer.eval_dataset is eval_dataset

    def test_evaluate(self):
        # `Trainer.prediction_step` never reaches `compute_loss` for this trainer: it gates on
        # `has_labels or loss_without_labels`, and an evaluation batch carries only prompts, so evaluation used to
        # fall through to calling the model without `input_ids`. See https://github.com/huggingface/trl/issues/2228.
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            max_steps=1,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        # A stubbed `prediction_step` returning any constant passes a magnitude bound, so pin `eval_loss` to the losses
        # `_compute_loss` produced on the evaluation batches, weighted by batch size as `Trainer` does.
        recorded = []
        original = trainer._compute_loss

        def spy(model, inputs, log_stats=True):
            loss = original(model, inputs, log_stats=log_stats)
            batch_size = len(next(iter(inputs.values())))
            recorded.append((log_stats, batch_size, loss.item()))
            return loss

        trainer._compute_loss = spy
        metrics = trainer.evaluate()

        assert len(recorded) == len(trainer.get_eval_dataloader())
        assert all(log_stats is False for log_stats, _, _ in recorded)
        expected_loss = sum(batch_size * loss for _, batch_size, loss in recorded) / sum(
            batch_size for _, batch_size, _ in recorded
        )
        assert metrics["eval_loss"] == pytest.approx(expected_loss, abs=1e-5)

    def test_compute_metrics_is_rejected(self):
        # `prediction_step` returns only a loss, so a `compute_metrics` callback would never run; refuse it up front.
        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        with pytest.raises(ValueError, match="`compute_metrics` is not supported"):
            OnlineDPOTrainer(
                model=self.model,
                reward_funcs=self.reward_model,
                args=training_args,
                train_dataset=dataset,
                processing_class=self.tokenizer,
                reward_processing_classes=self.reward_tokenizer,
                compute_metrics=lambda eval_prediction: {},
            )

    def test_evaluate_does_not_pollute_training_stats(self):
        # `self.stats` is averaged and cleared by the training logger, so appending evaluation values to it would
        # shift the training metrics.
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            per_device_eval_batch_size=2,
            max_steps=1,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            eval_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )
        # Train first: comparing an empty dict against an empty dict would pass even if `_compute_loss` had
        # stopped recording statistics altogether, so the lengths have to be non-zero for the comparison to mean
        # anything.
        trainer.train()
        lengths = {key: len(value) for key, value in trainer.stats.items()}
        assert lengths and all(length > 0 for length in lengths.values())

        trainer.evaluate()

        assert {key: len(value) for key, value in trainer.stats.items()} == lengths

    def test_train_model_str(self):
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )
        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    @pytest.mark.parametrize("model_as_str", [True, False])
    def test_train_without_processing_class(self, model_as_str):
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model_id if model_as_str else self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            reward_processing_classes=self.reward_tokenizer,
        )
        assert trainer.processing_class.name_or_path == self.model_id
        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    @require_peft
    @require_vllm
    @pytest.mark.parametrize("peft_config_name", ["prompt_tuning", "lora_bias"])
    def test_vllm_and_peft_without_lora_merge_raises(self, peft_config_name):
        # The weight sync sends vLLM the base weights with the LoRA deltas merged in, which can't express the virtual
        # tokens of prompt tuning or a LoRA bias
        from peft import PromptTuningConfig, TaskType

        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none", use_vllm=True)
        peft_config = {
            "prompt_tuning": PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4),
            "lora_bias": LoraConfig(lora_bias=True),
        }[peft_config_name]
        with pytest.raises(ValueError, match="LoRA adapters without `lora_bias` only"):
            OnlineDPOTrainer(
                model=self.model_id,
                reward_funcs=self.reward_model,
                args=training_args,
                train_dataset=dataset,
                processing_class=self.tokenizer,
                reward_processing_classes=self.reward_tokenizer,
                peft_config=peft_config,
            )

    def test_train_with_ref_model(self):
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )
        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    def test_ref_model_is_model(self):
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            report_to="none",
        )

        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        with pytest.raises(ValueError):
            OnlineDPOTrainer(
                model=self.model,
                ref_model=self.model,  # ref_model can't be the same as model
                reward_funcs=self.reward_model,
                args=training_args,
                train_dataset=dataset,
                processing_class=self.tokenizer,
                reward_processing_classes=self.reward_tokenizer,
            )

    @require_peft
    def test_peft_init_is_seeded(self):
        # Two trainers with the same seed start from the same adapter weights
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        adapters = []
        for global_seed in range(2):
            torch.manual_seed(global_seed)  # a different global RNG state, as in two separate runs
            trainer = OnlineDPOTrainer(
                model=self.model_id,
                reward_funcs=self.reward_model,
                args=OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
                processing_class=self.tokenizer,
                reward_processing_classes=self.reward_tokenizer,
                peft_config=LoraConfig(),
            )
            adapters.append({n: p.clone() for n, p in trainer.model.named_parameters() if "lora_A" in n})

        assert adapters[0]
        for n, param in adapters[0].items():
            assert torch.equal(param, adapters[1][n]), f"Parameter {n} differs between the two trainers."

    @require_peft
    def test_train_with_peft(self):
        lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
            peft_config=lora_config,
        )

        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    @require_peft
    def test_train_with_peft_and_ref_model(self):
        lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM")
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            ref_model=self.ref_model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
            peft_config=lora_config,
        )

        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    @pytest.mark.parametrize("config_name", ["standard_prompt_only", "conversational_prompt_only"])
    @require_torch_accelerator
    @require_vllm
    @pytest.mark.skip(reason="We should add a mock for the vLLM server.")
    def test_train_with_vllm_server(self, config_name):
        def cleanup_vllm_communicator(trainer):
            """Clean up vLLM communicator to avoid conflicts between test runs"""
            try:
                if hasattr(trainer, "vllm_client") and trainer.vllm_client is not None:
                    trainer.vllm_client.close_communicator()
            except Exception:
                pass  # Continue if cleanup fails

        model_id = "trl-internal-testing/small-Qwen2ForCausalLM-2.5"  # We need a bigger model
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token

        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            use_vllm=True,
            vllm_mode="server",
            vllm_gpu_memory_utilization=0.2,
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", config_name, split="train")

        trainer = OnlineDPOTrainer(
            model=model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        # Ensure cleanup of vLLM communicator after the test
        try:
            trainer.train()
            # Check if training loss is available
            assert "train_loss" in trainer.state.log_history[-1]
        finally:
            cleanup_vllm_communicator(trainer)

    @require_vllm
    def test_train_with_vllm_colocate(self):
        """Test vLLM colocate mode with our refactored implementation"""
        model_id = "trl-internal-testing/small-Qwen2ForCausalLM-2.5"  # We need a bigger model
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        tokenizer.pad_token = tokenizer.eos_token

        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.2,
            per_device_train_batch_size=1,
            max_steps=2,
            report_to="none",
            # Test generation parameters
            temperature=0.9,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.1,
            max_new_tokens=32,
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        # Verify vLLM setup
        assert trainer.use_vllm
        assert trainer.vllm_mode == "colocate"
        assert trainer.llm is not None
        # self.assertIsNone(trainer.vllm_client)
        # self.assertEqual(trainer.vllm_gpu_memory_utilization, 0.2)

        # Verify generation parameters
        assert trainer.temperature == 0.9
        assert trainer.top_p == 0.95
        assert trainer.top_k == 50
        assert trainer.repetition_penalty == 1.1

        # Verify generation config
        assert trainer.generation_config is not None
        assert trainer.generation_config.temperature == 0.9
        assert trainer.generation_config.top_p == 0.95
        assert trainer.generation_config.top_k == 50
        assert trainer.generation_config.repetition_penalty == 1.1
        assert trainer.generation_config.max_tokens == 32

        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]

    def test_vllm_config_validation(self):
        """Test vLLM configuration validation"""
        # Test valid vllm_mode values
        config = OnlineDPOConfig(use_vllm=True, vllm_mode="server")
        assert config.vllm_mode == "server"

        config = OnlineDPOConfig(use_vllm=True, vllm_mode="colocate")
        assert config.vllm_mode == "colocate"

        # Test default values
        config = OnlineDPOConfig()
        assert config.vllm_mode == "colocate"
        assert config.vllm_server_base_url is None
        assert config.vllm_server_host == "0.0.0.0"
        assert config.vllm_server_port == 8000
        assert config.vllm_server_timeout == 240.0
        assert config.vllm_gpu_memory_utilization == 0.55

        # Test generation parameters
        assert config.top_p == 1.0
        assert config.top_k == 0
        assert config.min_p is None
        assert config.repetition_penalty == 1.0
        assert config.cache_implementation is None
        assert config.generation_kwargs is None

    def test_generation_config_setup(self):
        """Test that generation configuration is properly set up for both vLLM and transformers"""
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            use_vllm=False,
            temperature=0.8,
            top_p=0.9,
            top_k=40,
            repetition_penalty=1.2,
            max_new_tokens=64,
            generation_kwargs={"do_sample": False},
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        # Verify transformers generation config
        assert not trainer.use_vllm
        # When not using vLLM, these attributes should not be set
        assert not (hasattr(trainer, "llm") and trainer.llm is not None)
        assert not (hasattr(trainer, "vllm_client") and trainer.vllm_client is not None)
        assert trainer.generation_config is not None
        assert trainer.generation_config.temperature == 0.8
        assert trainer.generation_config.top_p == 0.9
        assert trainer.generation_config.top_k == 40
        assert trainer.generation_config.repetition_penalty == 1.2
        assert trainer.generation_config.max_new_tokens == 64
        assert not trainer.generation_config.do_sample  # From generation_kwargs

    @pytest.mark.parametrize("config_name", ["standard_prompt_only", "conversational_prompt_only"])
    def test_train_with_reward_funcs(self, config_name):
        def simple_reward_func(prompts, completions, completion_ids, **kwargs):
            return [0.5 for _ in prompts]

        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_steps=3,
            learning_rate=5.0e-7,
            reward_weights=[0.7, 0.3],
            report_to="none",
        )
        dataset = load_dataset("trl-internal-testing/zen", config_name, split="train")

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=[simple_reward_func, simple_reward_func],
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )
        trainer.train()

        assert "train_loss" in trainer.state.log_history[-1]
        assert len(trainer.reward_funcs) == 2
        assert trainer.reward_weights is not None
        assert round(abs(trainer.reward_weights[0].item() - 0.7), 5) == 0
        assert round(abs(trainer.reward_weights[1].item() - 0.3), 5) == 0

    @pytest.mark.parametrize("use_reentrant", [True, False])
    def test_train_keeps_gradient_checkpointing_kwargs(self, use_reentrant):
        def str_length_reward(completions, **kwargs):
            return [float(len(completion)) for completion in completions]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")

        # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8134)
        if Version(transformers.__version__) >= Version("5.23.0"):
            checkpointing_args = {
                "activation_checkpointing": True,
                "activation_checkpointing_kwargs": {"use_reentrant": use_reentrant},
            }
        else:
            checkpointing_args = {
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": {"use_reentrant": use_reentrant},
            }
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir, per_device_train_batch_size=2, max_steps=1, **checkpointing_args, report_to="none"
        )
        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=str_length_reward,
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )
        trainer.train()

        # Generation turns checkpointing off and back on: it must come back with the training kwargs (#8662)
        input_ids = torch.randint(0, self.model.config.vocab_size, (1, 8), device=trainer.model.device)
        loss = trainer.model(input_ids=input_ids, labels=input_ids).loss
        # Only non-reentrant checkpointing supports `torch.autograd.grad`, so this tells which one is enabled
        if use_reentrant:
            with pytest.raises(RuntimeError, match=r"\.grad\(\)"):
                torch.autograd.grad(loss, list(trainer.model.parameters()))
        else:
            torch.autograd.grad(loss, list(trainer.model.parameters()))

    def test_pad_token_id_synced_with_model_config(self):
        # This model's tokenizer has no pad token, so the trainer falls back to the eos token. The model configs must
        # follow: otherwise `Trainer` realigns them at train time and reports it as a change the user did not make.
        model_id = "trl-internal-testing/tiny-MistralForCausalLM-0.2"
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = OnlineDPOTrainer(
            model=model_id,
            reward_funcs=self.reward_model,
            args=training_args,
            train_dataset=dataset,
            processing_class=AutoTokenizer.from_pretrained(model_id),
            reward_processing_classes=self.reward_tokenizer,
        )

        pad_token_id = trainer.processing_class.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    def test_init_reward_model_with_model_revision(self):
        # The policy's revision is a ref of the policy's repo, not of the reward model's (#8532)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_only", split="train")
        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir, report_to="none", model_init_kwargs={"revision": "8913f5819566"}
        )
        OnlineDPOTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            reward_funcs="trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5",
            args=training_args,
            train_dataset=dataset,
            processing_class=self.tokenizer,
        )


@require_vision
class TestOnlineDPOVisionTrainer(TrlTestCase):
    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.24.0"),
                    reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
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
            pytest.param(
                "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
                id="qwen3-vl",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Qwen3-VL series were introduced in transformers-4.57.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
                id="qwen3.8",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.2.0"),
                    reason="Qwen3.5 models were introduced in transformers-5.2.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.2.0"),
                    reason="Qwen3.5 models were introduced in transformers-5.2.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.2.0"),
                    reason="Qwen3.5 models were introduced in transformers-5.2.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.2.0"),
                    reason="Qwen3.5 models were introduced in transformers-5.2.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                id="qwen4-exp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Qwen4-Exp models were introduced in transformers-5.16.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                id="qwen4-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.26.0"),
                    reason="Qwen4 models were introduced in transformers-5.26.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-SmolVLMForConditionalGeneration",
                id="smolvlm",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) < Version("5.18.0"),
                    raises=RuntimeError,
                    reason="SmolVLM merges bfloat16 image features into float32 embeddings, fixed in "
                    "transformers-5.18.0 (huggingface/transformers#45783)",
                    strict=True,
                ),
            ),
        ],
    )
    def test_online_dpo_vlm_trainer(self, model_id):
        dataset_dict = {
            "prompt": [
                [{"role": "user", "content": "Describe the image."}],
                [{"role": "user", "content": "What do you see?"}],
            ],
            "image": [
                Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)),
                Image.fromarray(np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)),
            ],
        }
        dataset = Dataset.from_dict(dataset_dict)
        dataset = dataset.cast_column("image", features.Image())

        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="float32")
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2", num_labels=1
        )
        processor = AutoProcessor.from_pretrained(model_id)
        reward_tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
        reward_tokenizer.pad_token = reward_tokenizer.eos_token

        training_args = OnlineDPOConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,
            max_steps=2,
            learning_rate=0.01,
            report_to="none",
        )
        trainer = OnlineDPOTrainer(
            model=model,
            reward_funcs=reward_model,
            args=training_args,
            processing_class=processor,
            train_dataset=dataset,
            eval_dataset=dataset,
            reward_processing_classes=reward_tokenizer,
        )

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

    def test_generation_suppresses_image_token(self):
        # Gemma3: its processor's `image_token_id` is not the placeholder token, unlike its config's
        model_id = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2", num_labels=1
        )
        reward_tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
        reward_tokenizer.pad_token = reward_tokenizer.eos_token

        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = OnlineDPOTrainer(
            model=AutoModelForImageTextToText.from_pretrained(model_id),
            reward_funcs=reward_model,
            args=training_args,
            processing_class=AutoProcessor.from_pretrained(model_id),
            train_dataset=dataset,
            reward_processing_classes=reward_tokenizer,
        )

        assert trainer.generation_config.suppress_tokens == [trainer.model.config.image_token_id]

    def test_generation_suppresses_vision_start_token(self):
        # transformers<5.3.0 crashes when a completion ends with <|vision_start|> (see #8163)
        model_id = "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration"
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2", num_labels=1
        )
        reward_tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-3.2")
        reward_tokenizer.pad_token = reward_tokenizer.eos_token

        training_args = OnlineDPOConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = OnlineDPOTrainer(
            model=AutoModelForImageTextToText.from_pretrained(model_id),
            reward_funcs=reward_model,
            args=training_args,
            processing_class=AutoProcessor.from_pretrained(model_id),
            train_dataset=dataset,
            reward_processing_classes=reward_tokenizer,
        )

        expected = [trainer.model.config.image_token_id]
        if Version(transformers.__version__) < Version("5.3.0"):
            expected.append(trainer.model.config.vision_start_token_id)
        assert trainer.generation_config.suppress_tokens == expected
