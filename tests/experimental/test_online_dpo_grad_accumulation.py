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
#
# The assertion compares every recorded backward value against the raw loss of *that same* forward,
# recomputed from the logprobs the trainer produced. Comparing steps against each other would not
# work: online DPO samples completions and updates the weights between optimizer steps, so the raw
# losses are not constant (only constant within one accumulation window).

import inspect

import torch
import torch.nn.functional as F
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

        # The reference model is a frozen copy of the policy, so an untrained policy would give `logratios == 0`
        # and a loss pinned at `log(2)` for every step, which cannot tell a wrong scaling from a right one. Move
        # the policy away from the reference so the per-step losses actually differ.
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.1)

        reward_model_id = "trl-internal-testing/tiny-LlamaForCausalLM-3.2"
        self.reward_model = AutoModelForSequenceClassification.from_pretrained(reward_model_id, num_labels=1)
        self.reward_tokenizer = AutoTokenizer.from_pretrained(reward_model_id)
        self.reward_tokenizer.pad_token = self.reward_tokenizer.eos_token

        self.dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

    def _record_backward(self, gradient_accumulation_steps, max_steps=2):
        """Train and pair every loss handed to `Tensor.backward` with the raw loss of its own forward.

        The raw loss is rebuilt from the completion logprobs the policy and reference models produced
        for that step, so the comparison does not depend on the raw loss being stable across steps.
        """
        records = []
        captured = {}
        original_forward = OnlineDPOTrainer._forward
        original_backward = torch.Tensor.backward

        def spy_forward(trainer, model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs=None):
            logprobs = original_forward(
                trainer, model, prompt_ids, prompt_mask, completion_ids, completion_mask, vision_inputs
            )
            # `training_step` calls the policy first, then the reference model (or the policy with its
            # adapter disabled), so the two calls of a step can be told apart by their order.
            if "policy" not in captured:
                captured["policy"] = logprobs.detach()
                captured["completion_ids"] = completion_ids.detach()
                captured["completion_mask"] = completion_mask.detach()
            else:
                captured["reference"] = logprobs.detach()
            return logprobs

        def raw_loss_of_step(trainer):
            logprobs = captured.pop("policy")
            ref_logprobs = captured.pop("reference")
            completion_ids = captured["completion_ids"]
            completion_mask = captured["completion_mask"]
            batch_size = logprobs.shape[0] // 2

            # `training_step` does not take the first completion of a pair as the chosen one: it ranks the
            # two by reward and reorders both logprobs and the mask accordingly. Rebuild the same ordering,
            # otherwise the reconstructed loss belongs to a different pair.
            completions = trainer.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
            rewards = trainer._calculate_rewards_from_functions(
                prompts=[""] * completion_ids.shape[0],
                completions=completions,
                completion_ids_list=[ids.tolist() for ids in completion_ids],
            )
            first_half, second_half = rewards.split(batch_size)
            prefers_first = first_half >= second_half
            batch_range = torch.arange(batch_size, device=logprobs.device)
            chosen = batch_range + (~prefers_first * batch_size)
            rejected = batch_range + (prefers_first * batch_size)
            order = torch.cat((chosen, rejected))

            padding_mask = ~completion_mask.bool()
            logprobs_sum = (logprobs[order] * ~padding_mask[order]).sum(1)
            ref_logprobs_sum = (ref_logprobs[order] * ~padding_mask[order]).sum(1)
            chosen_logprobs, rejected_logprobs = torch.split(logprobs_sum, batch_size)
            ref_chosen, ref_rejected = torch.split(ref_logprobs_sum, batch_size)

            logits = (chosen_logprobs - rejected_logprobs) - (ref_chosen - ref_rejected)
            if trainer.args.loss_type == "sigmoid":
                return -F.logsigmoid(trainer.beta * logits).mean().item()
            return ((logits - 1 / (2 * trainer.beta)) ** 2).mean().item()

        def recording_backward(tensor, *args, **kwargs):
            # `tensor` is the loss the trainer decided to backprop; rebuild what it was before scaling.
            raw = raw_loss_of_step(recording_backward.trainer)
            records.append((tensor.detach().mean().item(), raw))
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
        recording_backward.trainer = trainer

        OnlineDPOTrainer._forward = spy_forward
        torch.Tensor.backward = recording_backward
        try:
            trainer.train()
        finally:
            OnlineDPOTrainer._forward = original_forward
            torch.Tensor.backward = original_backward
        return records

    def test_backward_receives_the_loss_normalized_by_gradient_accumulation(self):
        """Every backward must receive exactly `raw_loss / current_gradient_accumulation_steps`.

        The old code passed the raw loss to `backward` and divided only the returned value, so the
        gradients of an accumulation window were summed instead of averaged. Here the raw loss of each
        step is rebuilt from that step's own logprobs, so the check holds even though online DPO
        resamples completions and updates the weights in between: a missing division makes the ratio
        `1` instead of `1 / GA`, and a double division makes it `1 / GA**2`.
        """
        gradient_accumulation_steps = 2
        records = self._record_backward(gradient_accumulation_steps=gradient_accumulation_steps, max_steps=2)
        assert len(records) >= 2, f"no backward call was recorded: {records}"

        ratios = torch.tensor([passed / raw for passed, raw in records if raw > 0])
        expected = torch.full_like(ratios, 1.0 / gradient_accumulation_steps)
        assert ratios.numel() == len(records), f"a raw loss could not be rebuilt: {records}"
        torch.testing.assert_close(
            ratios,
            expected,
            rtol=1e-3,
            atol=1e-3,
            msg=f"backward did not receive loss / {gradient_accumulation_steps}: {records}",
        )

        # Guard the guard: the ratios would also look right if the raw losses were all identical and the
        # recorded values were compared against a constant. The steps must genuinely differ here.
        raw_losses = torch.tensor([raw for _, raw in records])
        assert raw_losses.max() - raw_losses.min() > 1e-4, (
            f"the raw losses are constant, this test would not detect a wrong scaling: {raw_losses.tolist()}"
        )

    def test_backward_receives_the_raw_loss_when_accumulation_is_disabled(self):
        records = self._record_backward(gradient_accumulation_steps=1, max_steps=2)
        assert records, "no backward call was recorded"
        for passed, raw in records:
            torch.testing.assert_close(
                torch.tensor(passed),
                torch.tensor(raw),
                rtol=1e-3,
                atol=1e-3,
                msg=f"with GA=1 backward must receive the raw loss, got {passed} for raw {raw}",
            )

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
