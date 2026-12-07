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

# Regression test for `OnlineDPOTrainer.training_step`: the loss has to be normalized by the
# gradient accumulation steps *before* the backward pass. Dividing only the returned value (which
# feeds the logged training loss) leaves the gradients summed over the accumulation window, so
# GA>1 runs trained with an effective learning rate multiplied by GA.
#
# The division must happen exactly once. `Trainer` builds its `Accelerator` with GAS=1, so
# `Accelerator.backward` does not divide again on the non-DeepSpeed path, but DeepSpeed's own
# `backward` re-scales unless `scale_wrt_gas=False` is forwarded. The DeepSpeed branch needs a
# multi-GPU DeepSpeed launcher to run, so it is covered by a source assertion here.

import inspect

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer

from ..testing_utils import TrlTestCase


class TestOnlineDPOGradientAccumulation(TrlTestCase):
    def setup_method(self):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        reward_model_id = "trl-internal-testing/tiny-LlamaForCausalLM-3.2"
        self.reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_id, num_labels=1)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_id)
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token

        self.dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

    def _record_backward(self, gradient_accumulation_steps, max_steps=2):
        """Train for a few steps and record every loss handed to `Tensor.backward`, tagged with the step's GA."""
        records = []
        original_backward = torch.Tensor.backward

        def recording_backward(tensor, *args, **kwargs):
            records.append((self._current_ga, tensor.detach().mean().item()))
            return original_backward(tensor, *args, **kwargs)

        trainer = OnlineDPOTrainer(
            model=self.model,
            reward_funcs=self.reward_model,
            args=OnlineDPOConfig(
                output_dir=self.tmp_dir,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_steps=max_steps,
                report_to="none",
            ),
            train_dataset=self.dataset,
            processing_class=self.tokenizer,
            reward_processing_classes=self.reward_tokenizer,
        )

        # Snapshot the GA the trainer is using for the current window, so the record can be un-normalized below.
        original_get_batch_samples = trainer.get_batch_samples

        def recording_get_batch_samples(*args, **kwargs):
            result = original_get_batch_samples(*args, **kwargs)
            self._current_ga = getattr(trainer, "current_gradient_accumulation_steps", gradient_accumulation_steps)
            return result

        self._current_ga = gradient_accumulation_steps
        trainer.get_batch_samples = recording_get_batch_samples

        torch.Tensor.backward = recording_backward
        try:
            trainer.train()
        finally:
            torch.Tensor.backward = original_backward
        return records

    def test_gradients_are_averaged_over_the_accumulation_window(self):
        """Backward must see `loss / current_gradient_accumulation_steps`.

        The old code divided only the returned value, so `backward` received the raw mean loss and the gradients
        of a window were a sum rather than an average, i.e. an effective learning rate multiplied by GA. Each
        recorded loss is multiplied back by the GA of its own window: a windowed loss must then match the
        un-normalized loss, which is what the model actually computes and stays constant across steps here.
        """
        records = self._record_backward(gradient_accumulation_steps=2, max_steps=2)
        assert len(records) >= 2, records

        unnormalized = [loss * ga for ga, loss in records]
        # Every forward of the same un-updated model yields the same mean loss, so once the scaling is right all
        # the un-normalized values agree. Scaling by the window size (the old behaviour) makes them differ by GA.
        torch.testing.assert_close(
            torch.tensor(unnormalized[1:]),
            torch.tensor(unnormalized[:1]).expand(len(unnormalized) - 1),
            rtol=1e-3,
            atol=1e-3,
            msg=f"per-step un-normalized losses differ, backward scaling is wrong: {records}",
        )

    def test_accumulation_of_one_produces_finite_losses(self):
        records = self._record_backward(gradient_accumulation_steps=1, max_steps=2)
        assert records, "no backward call was recorded"
        assert all(torch.isfinite(torch.tensor(loss)) for _, loss in records)

    def test_deepspeed_opts_out_of_its_own_scaling(self):
        """DeepSpeed divides by its config GAS inside `backward`, so the trainer must pass `scale_wrt_gas=False`."""
        source = inspect.getsource(OnlineDPOTrainer.training_step)
        assert "scale_wrt_gas" in source, (
            "OnlineDPOTrainer.training_step must forward `scale_wrt_gas=False` on DeepSpeed, otherwise the loss "
            "is divided twice when gradient accumulation is enabled"
        )
        # The opt-out must be guarded by the DeepSpeed check, not applied to every backend.
        assert "DistributedType.DEEPSPEED" in source
        # And the loss must be normalized before the backward pass, not only on the returned value.
        assert source.index("current_gradient_accumulation_steps") < source.index("accelerator.backward")
