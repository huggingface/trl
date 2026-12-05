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

from trl.experimental.cpo.cpo_trainer import CPOTrainer
from trl.experimental.orpo.orpo_trainer import ORPOTrainer


class TestEmptyCompletionLogpsClamp(unittest.TestCase):
    """Empty completions must not turn average log-probs into NaN."""

    TRAINERS = (CPOTrainer, ORPOTrainer)

    @staticmethod
    def _make_inputs():
        torch.manual_seed(0)
        logits = torch.randn(2, 4, 8)
        labels = torch.tensor([[1, 2, 3, 4], [-100, -100, -100, -100]], dtype=torch.long)
        return logits, labels

    def test_empty_completion_is_finite(self):
        for trainer in self.TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                logits, labels = self._make_inputs()
                logps = trainer.get_batch_logps(
                    logits, labels.clone(), average_log_prob=True
                )
                self.assertTrue(torch.isfinite(logps).all(), "logps must be finite, not NaN")
                self.assertEqual(logps[1].item(), 0.0)

    def test_normal_path_unchanged(self):
        for trainer in self.TRAINERS:
            with self.subTest(trainer=trainer.__name__):
                logits, _ = self._make_inputs()
                labels = torch.tensor([[1, 2, 3, 4], [5, 6, -100, -100]], dtype=torch.long)
                avg_logps = trainer.get_batch_logps(
                    logits, labels.clone(), average_log_prob=True
                )
                sum_logps = trainer.get_batch_logps(
                    logits, labels.clone(), average_log_prob=False
                )
                self.assertTrue(torch.isfinite(avg_logps).all())
                self.assertTrue(torch.allclose(avg_logps, sum_logps / torch.tensor([3, 1])))


if __name__ == "__main__":
    unittest.main()
