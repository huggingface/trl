# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Regression test: num_items_in_batch == 0 (all labels masked) must not produce a
# 0/0 NaN loss in the chunked-distillation trainers. The `batchmean` branch already
# clamps its denominator; the num_items_in_batch branch (used with GA>1) did not.

import unittest

import torch

from trl.experimental.server_distillation.server_distillation_trainer import (
    ServerDistillationTrainer,
)


class TestReduceDivergenceLossZeroItems(unittest.TestCase):
    def test_zero_num_items_is_finite(self):
        jsd = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
        mask = torch.zeros(3, dtype=torch.bool)
        loss = ServerDistillationTrainer._reduce_divergence_loss(
            jsd, completion_mask=mask, num_items_in_batch=0
        )
        self.assertTrue(torch.isfinite(loss), "loss must be finite, not NaN")
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.isfinite(jsd.grad).all())

    def test_zero_num_items_int_and_tensor(self):
        jsd = torch.tensor([1.0, 2.0])
        for zero in (0, torch.tensor(0)):
            loss = ServerDistillationTrainer._reduce_divergence_loss(
                jsd, num_items_in_batch=zero
            )
            self.assertTrue(torch.isfinite(loss))

    def test_normal_path_unchanged(self):
        jsd = torch.tensor([1.0, 2.0, 3.0])
        loss = ServerDistillationTrainer._reduce_divergence_loss(
            jsd, completion_mask=torch.ones(3, dtype=torch.bool), num_items_in_batch=6
        )
        self.assertAlmostEqual(loss.item(), 1.0)


if __name__ == "__main__":
    unittest.main()
