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

import unittest

import torch

from trl.experimental.gold.gold_trainer import GOLDTrainer


class TestGOLDNumItemsZeroClamp(unittest.TestCase):
    """Regression test for GOLDTrainer.generalized_jsd_loss with num_items_in_batch == 0."""

    @staticmethod
    def _make_loss(labels, num_items_in_batch, device="cpu"):
        torch.manual_seed(0)
        student_logits = torch.randn(2, 3, 8, device=device, requires_grad=True)
        teacher_logits = torch.randn(2, 3, 8, device=device)
        return GOLDTrainer.generalized_jsd_loss(
            student_logits,
            teacher_logits,
            labels=labels,
            num_items_in_batch=num_items_in_batch,
        )

    def test_all_labels_masked_zero_items_is_finite(self):
        labels = torch.full((2, 3), -100, dtype=torch.long)
        for zero in (0, torch.tensor(0)):
            with self.subTest(num_items_in_batch=type(zero).__name__):
                loss = self._make_loss(labels, zero)
                self.assertTrue(torch.isfinite(loss), "loss must be finite, not NaN")
                self.assertEqual(loss.item(), 0.0)

    def test_normal_path_unchanged(self):
        labels = torch.tensor([[0, 1, -100], [2, -100, -100]], dtype=torch.long)
        loss_int = self._make_loss(labels, 3)
        loss_tensor = self._make_loss(labels, torch.tensor(3))
        self.assertTrue(torch.isfinite(loss_int))
        self.assertTrue(torch.allclose(loss_int, loss_tensor))


if __name__ == "__main__":
    unittest.main()
