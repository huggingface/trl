# Copyright 2025 The HuggingFace Team. All rights reserved.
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
# `Accelerator.backward` does not divide again on the non-DeepSpeed path, but DeepSpeed's
# `backward` re-scales by its own config unless `scale_wrt_gas=False` is forwarded.

import ast
import inspect
import pathlib
import textwrap
import unittest

import torch
from accelerate.utils import DistributedType

from trl.experimental.online_dpo.online_dpo_trainer import OnlineDPOTrainer


TRAINER_PATH = (
    pathlib.Path(__file__).resolve().parents[2] / "trl" / "experimental" / "online_dpo" / "online_dpo_trainer.py"
)


class _FakeAccelerator:
    """Records what `training_step` hands to `backward`."""

    def __init__(self, distributed_type=DistributedType.NO):
        self.distributed_type = distributed_type
        self.loss = None
        self.kwargs = None

    def backward(self, loss, **kwargs):
        self.loss = loss
        self.kwargs = kwargs


class _StubTrainer:
    """Minimal stand-in exposing only what the scaling tail of `training_step` touches."""

    def __init__(self, accelerator, accumulation_steps):
        self.accelerator = accelerator
        self.current_gradient_accumulation_steps = accumulation_steps
        self.args = type(
            "Args", (), {"optim": "adamw_torch", "n_gpu": 1, "gradient_accumulation_steps": accumulation_steps}
        )()
        self._get_learning_rate = lambda: 0.0


def _run_scaling_tail(accelerator, accumulation_steps, base_loss_value):
    """Execute the shipped scaling code from `training_step` against `_StubTrainer`.

    Replaying the real source (instead of copying the arithmetic) keeps the test honest: any change
    to the scaling contract in the trainer is picked up here.
    """
    source = textwrap.dedent(inspect.getsource(OnlineDPOTrainer.training_step))
    start = source.index("# HF Trainer expects")
    tail = source[start:].rsplit("return ", 1)[0]  # `exec` cannot contain a top-level `return`
    tail = textwrap.dedent(tail).replace("self.", "trainer.")

    namespace = {
        "__builtins__": __builtins__,
        "DistributedType": DistributedType,
        "trainer": _StubTrainer(accelerator, accumulation_steps),
        "loss": torch.tensor(float(base_loss_value)),
        "kwargs": {},
    }
    exec(compile(tail, "<training_step scaling tail>", "exec"), namespace)
    return namespace["loss"]


class TestOnlineDPOGradientAccumulation(unittest.TestCase):
    def test_loss_scaled_once_before_backward(self):
        accelerator = _FakeAccelerator()
        _run_scaling_tail(accelerator, accumulation_steps=4, base_loss_value=8.0)

        # GA=4: backward must see base/4, i.e. the gradient of the window is an average, not a sum.
        self.assertAlmostEqual(accelerator.loss.item(), 2.0, places=6)
        self.assertNotIn("scale_wrt_gas", accelerator.kwargs)

    def test_accumulation_of_one_is_a_no_op(self):
        accelerator = _FakeAccelerator()
        _run_scaling_tail(accelerator, accumulation_steps=1, base_loss_value=8.0)
        self.assertAlmostEqual(accelerator.loss.item(), 8.0, places=6)

    def test_deepspeed_disables_its_own_scaling(self):
        accelerator = _FakeAccelerator(distributed_type=DistributedType.DEEPSPEED)
        _run_scaling_tail(accelerator, accumulation_steps=3, base_loss_value=6.0)

        self.assertAlmostEqual(accelerator.loss.item(), 2.0, places=6)
        # DeepSpeed divides by its own config GAS in `backward`; leaving that on would scale twice.
        self.assertIs(accelerator.kwargs.get("scale_wrt_gas"), False)

    def test_return_value_is_the_already_scaled_loss(self):
        accelerator = _FakeAccelerator()
        loss = _run_scaling_tail(accelerator, accumulation_steps=2, base_loss_value=10.0)
        self.assertAlmostEqual(loss.item(), 5.0, places=6)
        self.assertAlmostEqual(accelerator.loss.item(), 5.0, places=6)

    def test_source_contract(self):
        source = inspect.getsource(OnlineDPOTrainer.training_step)
        self.assertIn("loss = loss / self.current_gradient_accumulation_steps", source)
        # The old implementation divided only the logged value, which cannot change gradients.
        self.assertNotIn("return loss.detach() / self.args.gradient_accumulation_steps", source)

        node = next(
            n
            for n in ast.walk(ast.parse(TRAINER_PATH.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == "training_step"
        )
        body = ast.unparse(node)
        self.assertLess(
            body.index("current_gradient_accumulation_steps"),
            body.index("accelerator.backward"),
            "the loss must be normalized before accelerator.backward",
        )


if __name__ == "__main__":
    unittest.main()
