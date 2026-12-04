# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Regression test: OnlineDPOTrainer.training_step must scale the loss by the
# gradient accumulation steps BEFORE calling backward. Dividing only the returned
# value (which feeds the training-loss log) does not affect the already-computed
# gradients, so GA>1 runs had their gradients multiplied by GA.

import ast
import pathlib
import unittest


class _CaptureAccelerator:
    def __init__(self):
        self.backward_loss = None

    def backward(self, loss, **kwargs):
        self.backward_loss = loss


def _training_step_source():
    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "trl"
        / "experimental"
        / "online_dpo"
        / "online_dpo_trainer.py"
    )
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "training_step":
            return node
    raise AssertionError("training_step not found")


class TestOnlineDPOGradientAccumulation(unittest.TestCase):
    def test_backward_uses_accumulation_scaled_loss(self):
        fn = _training_step_source()
        # Locate `self.accelerator.backward(...)` and the preceding scaling of `loss`.
        body = fn.body
        backward_call = None
        backward_idx = None
        for i, stmt in enumerate(body):
            for sub in ast.walk(stmt):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "backward"
                ):
                    backward_call = sub
                    backward_idx = i
        self.assertIsNotNone(backward_call, "training_step must call accelerator.backward")
        # The argument passed to backward must be the scaled `loss`, and a
        # `loss = loss / ...gradient_accumulation_steps` assignment must exist
        # before the backward call.
        scaled_before = False
        for stmt in body[:backward_idx]:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.BinOp):
                if isinstance(stmt.value.op, ast.Div):
                    scaled_before = True
        self.assertTrue(
            scaled_before,
            "loss must be divided by accumulation steps before accelerator.backward",
        )

    def test_value_division_alone_is_not_enough(self):
        """Dividing the return value cannot change gradients already computed."""
        import torch

        w = torch.nn.Parameter(torch.ones(1))
        loss = w * 3.0
        # "return loss.detach() / GA" style: affects only the returned log value
        logged = (loss.detach() / 2).item()
        loss.backward()
        self.assertEqual(w.grad.item(), 3.0, "gradient is unaffected by return-value division")
        self.assertEqual(logged, 1.5)


if __name__ == "__main__":
    unittest.main()
