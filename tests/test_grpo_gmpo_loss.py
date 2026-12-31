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
from datasets import Dataset

from trl import GRPOConfig, GRPOTrainer


def _trainer(tmp_path, model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", **kwargs):
    def reward(completions, **kwargs):
        return [float(len(str(completion))) for completion in completions]

    args = GRPOConfig(output_dir=str(tmp_path), report_to="none", bf16=False, **kwargs)
    dataset = Dataset.from_dict({"prompt": [[{"role": "user", "content": "Hello"}]] * 8})
    trainer = GRPOTrainer(model=model, reward_funcs=reward, args=args, train_dataset=dataset)
    trainer.model.eval()
    return trainer


def _batch(trainer, ratios, advantages, mask, tool_mask=None):
    # Offset the actual model scores so that we can place individual tokens on either side of each clip boundary.
    device = trainer.accelerator.device
    mask = torch.tensor(mask, dtype=torch.long, device=device)
    prompt = torch.ones((len(mask), 2), dtype=torch.long, device=device)
    completion = torch.arange(2, 2 + mask.numel(), device=device).view_as(mask)
    logps, entropy, aux = trainer._get_per_token_logps_and_entropies(
        trainer.model,
        torch.cat([prompt, completion], dim=1),
        torch.cat([torch.ones_like(prompt), mask], dim=1),
        mask.size(1),
        compute_entropy=True,
        compute_aux_loss=trainer.aux_loss_enabled,
    )
    inputs = {
        "prompt_ids": prompt,
        "prompt_mask": torch.ones_like(prompt),
        "completion_ids": completion,
        "completion_mask": mask,
        "advantages": torch.tensor(advantages, device=device),
        "old_per_token_logps": logps.detach() - torch.tensor(ratios, device=device).log(),
        "ref_per_token_logps": logps.detach() + 0.3,
        "num_items_in_batch": mask.sum(),
    }
    if tool_mask is not None:
        inputs["tool_mask"] = torch.tensor(tool_mask, device=device)
    return inputs, logps, entropy, aux


@pytest.mark.parametrize("loss_type", ["dapo", "grpo"])
def test_existing_loss_and_gradients(tmp_path, loss_type):
    # Leave loss_type unset to exercise the actual default.
    trainer = _trainer(tmp_path, **({} if loss_type == "dapo" else {"loss_type": loss_type}))
    assert trainer.loss_type == loss_type
    inputs, logps, _, _ = _batch(trainer, [[1.6, 0.6, 1.1], [0.4, 1.3, 1.0]], [1.5, -0.5], [[1, 1, 1], [1, 1, 0]])
    ratio = (logps - inputs["old_per_token_logps"]).exp()
    advantage = inputs["advantages"][:, None]
    mask = inputs["completion_mask"]
    losses = -torch.min(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage) * mask
    expected = losses.sum() / mask.sum() if loss_type == "dapo" else (losses.sum(1) / mask.sum(1)).mean()
    actual = trainer.compute_loss(trainer.model, inputs)
    assert torch.equal(actual, expected)
    params = tuple(trainer.model.parameters())
    for got, want in zip(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params), strict=True):
        assert torch.equal(got, want)


@pytest.mark.parametrize(("beta", "correct_kl"), [(0.0, False), (0.2, False), (0.2, True)])
def test_gmpo_matches_equation_4(tmp_path, beta, correct_kl):
    trainer = _trainer(
        tmp_path, loss_type="gmpo", epsilon=0.15, epsilon_high=0.4, beta=beta, use_bias_correction_kl=correct_kl
    )
    inputs, logps, _, _ = _batch(
        trainer,
        [[2.0, 0.5, 1.1, 4.0], [0.4, 1.8, 0.7, 0.1], [1.2, 2.0, 1.0, 1.0], [0.4, 0.3, 0.2, 0.1]],
        [1.5, -0.8, 0.7, 0.0],
        [[1, 1, 1, 1], [1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0]],
        [[1, 1, 1, 0], [1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]],
    )
    # Direct product in probability space (Eq. 4), independent of the trainer's signed log-space implementation.
    mask = (inputs["completion_mask"] * inputs["tool_mask"]).bool()
    ratios = logps.exp() / inputs["old_per_token_logps"].exp()
    diff = inputs["ref_per_token_logps"] - logps
    kl = diff.expm1() - diff
    if correct_kl:
        kl = kl * ratios
    losses = []
    for i, advantage in enumerate(inputs["advantages"]):
        r = ratios[i, mask[i]]
        surrogate = torch.minimum(advantage * r, advantage * r.clamp(0.85, 1.4))
        policy = -advantage.sign() * surrogate.abs().prod().pow(1 / r.numel()) if advantage != 0 else r.sum() * 0
        losses.append(policy + beta * kl[i, mask[i]].mean())
    expected = torch.stack(losses).mean()
    actual = trainer.compute_loss(trainer.model, inputs)
    torch.testing.assert_close(actual, expected)
    weight = trainer.model.get_output_embeddings().weight
    torch.testing.assert_close(torch.autograd.grad(actual, weight)[0], torch.autograd.grad(expected, weight)[0])
    metrics = trainer._metrics["eval"]
    assert metrics["clip_ratio/region_mean"] == pytest.approx([3 / 9])
    if beta:
        assert metrics["kl"] == pytest.approx([kl[mask].mean().item()], abs=1e-6)


@pytest.mark.parametrize("mask", [[[1], [0]], [[0], [0]], [[], []]], ids=["single", "all-masked", "zero-width"])
def test_gmpo_single_token_and_empty_completions(tmp_path, mask):
    trainer = _trainer(tmp_path, loss_type="gmpo", beta=0.1)
    inputs, _, _, _ = _batch(trainer, [[2.0], [0.2]] if mask[0] else [[], []], [1.0, -1.0], mask)
    padding = inputs["completion_mask"] == 0
    inputs["old_per_token_logps"][padding] = -1000
    inputs["ref_per_token_logps"][padding] = 1000
    empty = not any(mask[0])
    loss = trainer.compute_loss(trainer.model, inputs)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)
    metrics = trainer._metrics["eval"]
    assert metrics["clip_ratio/region_mean"] == [float(not empty)]
    assert metrics["clip_ratio/low_mean"] == [0.0]
    if empty:
        assert loss.item() == 0.0
        assert all(torch.count_nonzero(p.grad) == 0 for p in trainer.model.parameters() if p.grad is not None)
        assert all(values == [0.0] for values in metrics.values())


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"use_liger_kernel": True}, "use_liger_kernel"),
        ({"importance_sampling_level": "sequence"}, "importance_sampling_level"),
        ({"delta": 2.0}, "delta"),
        ({"use_vllm": True, "vllm_importance_sampling_mode": "token_mask"}, "vllm_importance_sampling_mode"),
        ({"epsilon": 1.0}, "epsilon"),
        ({"epsilon_high": -0.1}, "epsilon_high"),
    ],
)
def test_gmpo_incompatible_config(tmp_path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        GRPOConfig(output_dir=str(tmp_path), loss_type="gmpo", **kwargs)


def test_gmpo_on_policy_with_entropy_and_aux_loss(tmp_path):
    trainer = _trainer(
        tmp_path,
        model="trl-internal-testing/tiny-Qwen3MoeForCausalLM",
        loss_type="gmpo",
        entropy_coef=0.03,
        router_aux_loss_coef=0.2,
        gradient_accumulation_steps=2,
    )
    trainer.model.train()
    trainer.current_gradient_accumulation_steps = 2
    inputs, logps, entropy, aux = _batch(trainer, [[1.0, 1.0], [1.0, 1.0]], [1.5, -0.5], [[1, 1], [1, 0]])
    inputs["old_per_token_logps"] = None
    mask = inputs["completion_mask"]
    on_policy = ((logps - logps.detach()) * mask).sum(1) / mask.sum(1)
    policy = -(inputs["advantages"] * on_policy.exp()).mean()
    expected = (policy - 0.03 * entropy[mask.bool()].mean() + 0.2 * aux) / 2
    actual = trainer.compute_loss(trainer.model, inputs)
    torch.testing.assert_close(actual, expected)
    weight = trainer.model.get_output_embeddings().weight
    torch.testing.assert_close(torch.autograd.grad(actual, weight)[0], torch.autograd.grad(expected, weight)[0])


def test_gmpo_distributed_metrics(tmp_path):
    trainer = _trainer(tmp_path, loss_type="gmpo", beta=0.1, use_bias_correction_kl=False)
    inputs, _, _, _ = _batch(trainer, [[2.0], [0.4]], [1.0, -1.0], [[1], [0]])
    remote, _, _, _ = _batch(trainer, [[0.3, 0.4, 1.0]], [-1.0], [[1, 1, 1]])
    remote["ref_per_token_logps"] += 0.2

    # Replay the other rank's real statistics. It has one longer sequence and two low-clipped tokens.
    accelerator = trainer.accelerator
    with (
        patch.object(type(accelerator), "num_processes", 2),
        patch.object(accelerator, "gather", side_effect=lambda x: torch.cat([x, x])) as gather,
        patch.object(accelerator, "reduce", side_effect=lambda x, reduction: x) as reduce,
    ):
        trainer.compute_loss(trainer.model, remote)
        gathered = iter([call.args[0] for call in gather.call_args_list])
        reduced = iter([call.args[0] for call in reduce.call_args_list])
        gather.side_effect = lambda x: torch.cat([x, next(gathered)])
        reduce.side_effect = lambda x, reduction: x + next(reduced)
        loss = trainer.compute_loss(trainer.model, inputs)

    kl_local, kl_remote = (torch.expm1(torch.tensor(x)).item() - x for x in (0.3, 0.5))
    expected = (-1.2 + (0.8 * 0.8) ** (1 / 3) + 0.1 * (kl_local + kl_remote)) / 3
    assert loss.item() == pytest.approx(expected, abs=1e-6)
    metrics = trainer._metrics["eval"]
    assert metrics["clip_ratio/low_mean"][-1] == pytest.approx(2 / 4)
    assert metrics["clip_ratio/high_mean"][-1] == pytest.approx(1 / 4)
    assert metrics["clip_ratio/region_mean"][-1] == pytest.approx(3 / 4)
    assert metrics["clip_ratio/high_max"][-1] == 1.0
    assert metrics["kl"][-1] == pytest.approx((kl_local + 3 * kl_remote) / 4, abs=1e-6)


def test_gmpo_entropy_filter_precedes_geometric_mean(tmp_path):
    trainer = _trainer(tmp_path, loss_type="gmpo", top_entropy_quantile=0.5, entropy_coef=0.01)
    inputs, logps, entropy, _ = _batch(trainer, [[0.5, 1.1, 0.6, 0.8]], [1.0], [[1, 1, 1, 1]])
    active = entropy >= torch.quantile(entropy.float(), 0.5)
    ratio = (logps - inputs["old_per_token_logps"]).exp()[active]
    expected = -ratio.prod().pow(1 / ratio.numel()) - 0.01 * entropy[active].mean()
    torch.testing.assert_close(trainer.compute_loss(trainer.model, inputs), expected)


def test_gmpo_rejects_per_token_advantages(tmp_path):
    trainer = _trainer(tmp_path, loss_type="gmpo")
    inputs, _, _, _ = _batch(trainer, [[1.0, 1.0]], [[1.0, -1.0]], [[1, 1]])
    with pytest.raises(ValueError, match="one advantage per completion"):
        trainer.compute_loss(trainer.model, inputs)
