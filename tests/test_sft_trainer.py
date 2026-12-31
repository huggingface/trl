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

import copy
import json
import os
import pathlib
from importlib.metadata import version

import pytest
import torch
import transformers
from datasets import Dataset, DatasetDict, IterableDatasetDict, load_dataset
from packaging.version import Version
from torch.distributed.tensor import DTensor
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from transformers.integrations import is_deepspeed_available, unset_hf_deepspeed_config
from transformers.testing_utils import torch_device
from transformers.trainer_pt_utils import LabelSmoother
from transformers.utils import is_peft_available

import trl.trainer.utils as trainer_utils
from trl import SFTConfig, SFTTrainer
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling, DataCollatorForVisionLanguageModeling

from .testing_utils import (
    TrlTestCase,
    ignore_warnings,
    is_ampere_or_newer,
    require_bitsandbytes,
    require_cudnn_sdpa,
    require_kernels,
    require_peft,
    require_torch_accelerator,
    require_vision,
)


if is_peft_available():
    import peft
    from peft import (
        LoraConfig,
        PrefixTuningConfig,
        PromptEncoderConfig,
        PromptTuningConfig,
        TaskType,
        get_peft_model,
    )


class TestDataCollatorForLanguageModeling(TrlTestCase):
    def test_basic_padding(self):
        """Test basic padding."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 0]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3], [4, 5, -100]]))

    def test_without_labels(self):
        """When no labels are provided, they default to the input IDs (padding excluded)."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        examples = [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 0]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3], [4, 5, -100]]))

    def test_provided_labels_not_reconstructed_from_masks(self):
        """Provided labels are used as is, never rebuilt from the mask columns. Here the labels match the input IDs
        (every token trainable); the masks would introduce -100 if they were consumed, so the labels staying equal to
        the input IDs proves the masks are ignored."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        examples = [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3], "completion_mask": [0, 0, 1], "assistant_masks": [0, 0, 1]},
            {"input_ids": [4, 5], "labels": [4, 5], "completion_mask": [0, 1], "assistant_masks": [0, 1]},
        ]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3], [4, 5, -100]]))

    def test_return_position_ids(self):
        """Padded mode with return_position_ids: position IDs are returned alongside the attention mask."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, return_position_ids=True)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "position_ids", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 0]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 0]]))
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2], [0, 1, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3], [4, 5, -100]]))

    def test_padding_free_mode(self):
        """Test padding-free mode where sequences are concatenated."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {
            "input_ids",
            "position_ids",
            "labels",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4, 5]]))
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[-100, 2, 3, -100, 5]]))
        torch.testing.assert_close(result["cu_seq_lens_q"], torch.tensor([0, 3, 5] + [5] * 13, dtype=torch.int32))
        assert result["max_length_q"] == 3

    def test_padding_free_without_labels(self):
        """Padding-free mode without labels: labels default to the input IDs (document starts masked)."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)
        examples = [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {
            "input_ids",
            "position_ids",
            "labels",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4, 5]]))
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2, 0, 1]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[-100, 2, 3, -100, 5]]))
        torch.testing.assert_close(result["cu_seq_lens_q"], torch.tensor([0, 3, 5] + [5] * 13, dtype=torch.int32))
        assert result["max_length_q"] == 3

    def test_packing(self):
        """With padding-free, packed examples are flattened into a single row."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)

        # Simulate packed sequences with position_ids that restart (typical of BFD packing)
        examples = [
            {"input_ids": [1, 2, 3, 4, 5, 6], "seq_lengths": [3, 3], "labels": [1, 2, 3, 4, 5, 6]},
            {"input_ids": [7, 8, 9, 10, 11], "seq_lengths": [4, 1], "labels": [7, 8, 9, 10, 11]},
        ]

        result = collator(examples)

        assert set(result.keys()) == {
            "input_ids",
            "position_ids",
            "labels",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]]))
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[-100, 2, 3, -100, 5, 6, -100, 8, 9, 10, -100]]))
        torch.testing.assert_close(
            result["cu_seq_lens_q"], torch.tensor([0, 3, 6, 10, 11] + [11] * 11, dtype=torch.int32)
        )
        assert result["max_length_q"] == 4
        torch.testing.assert_close(
            result["seq_idx"], torch.tensor([[0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3]], dtype=torch.int32)
        )

    def test_packing_without_padding_free(self):
        """Packed examples stay as rows, with position IDs restarting at each sequence and no attention mask."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        examples = [
            {"input_ids": [1, 2, 3, 4, 5, 6], "seq_lengths": [3, 3], "labels": [1, 2, 3, 4, 5, 6]},
            {"input_ids": [7, 8, 9, 10, 11], "seq_lengths": [4, 1], "labels": [7, 8, 9, 10, 11]},
        ]

        result = collator(examples)

        assert set(result.keys()) == {
            "input_ids",
            "position_ids",
            "labels",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 0]]))
        # The padding of the second row is a sequence of its own
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 0, 0]]))
        torch.testing.assert_close(
            result["labels"], torch.tensor([[-100, 2, 3, -100, 5, 6], [-100, 8, 9, 10, -100, -100]])
        )
        # Boundaries index the flattened rows
        torch.testing.assert_close(
            result["cu_seq_lens_q"], torch.tensor([0, 3, 6, 10, 11, 12] + [12] * 10, dtype=torch.int32)
        )
        assert result["max_length_q"] == 4
        torch.testing.assert_close(
            result["seq_idx"], torch.tensor([[0, 0, 0, 1, 1, 1], [2, 2, 2, 2, 3, 4]], dtype=torch.int32)
        )

    def test_pad_to_multiple_of(self):
        """Test padding to multiple of specified value."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, pad_to_multiple_of=4)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3, -100], [4, 5, -100, -100]]))

    def test_pad_to_multiple_of_and_padding_free(self):
        """Test padding to multiple of specified value."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True, pad_to_multiple_of=4)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {
            "input_ids",
            "position_ids",
            "labels",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4, 5, 0, 0, 0]]))
        torch.testing.assert_close(result["position_ids"], torch.tensor([[0, 1, 2, 0, 1, 0, 1, 2]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[-100, 2, 3, -100, 5, -100, -100, -100]]))
        torch.testing.assert_close(result["cu_seq_lens_q"], torch.tensor([0, 3, 5, 8] + [8] * 12, dtype=torch.int32))
        assert result["max_length_q"] == 3

    def test_single_example(self):
        """Test collator with a single example."""
        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        examples = [{"input_ids": [1, 2, 3, 4], "labels": [1, 2, 3, 4]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3, 4]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1, 1]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3, 4]]))

    def test_different_pad_token_id(self):
        """Test with different pad token ID."""
        collator = DataCollatorForLanguageModeling(pad_token_id=999)
        examples = [{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}, {"input_ids": [4, 5], "labels": [4, 5]}]

        result = collator(examples)

        assert set(result.keys()) == {"input_ids", "attention_mask", "labels"}
        torch.testing.assert_close(result["input_ids"], torch.tensor([[1, 2, 3], [4, 5, 999]]))
        torch.testing.assert_close(result["attention_mask"], torch.tensor([[1, 1, 1], [1, 1, 0]]))
        torch.testing.assert_close(result["labels"], torch.tensor([[1, 2, 3], [4, 5, -100]]))

    def test_single_example_single_doc(self):
        batch_seq_lengths = [[5]]
        result = DataCollatorForLanguageModeling.get_position_ids_from_packed_seq_lengths(batch_seq_lengths)
        assert len(result) == 1
        assert torch.equal(result[0], torch.arange(5))

    def test_single_example_multiple_docs(self):
        batch_seq_lengths = [[3, 2]]
        result = DataCollatorForLanguageModeling.get_position_ids_from_packed_seq_lengths(batch_seq_lengths)
        assert len(result) == 1
        # First sequence: 0, 1, 2; second sequence: 0, 1
        assert torch.equal(result[0], torch.tensor([0, 1, 2, 0, 1]))

    def test_multiple_examples(self):
        batch_seq_lengths = [[2, 2], [3]]
        result = DataCollatorForLanguageModeling.get_position_ids_from_packed_seq_lengths(batch_seq_lengths)
        assert len(result) == 2
        assert torch.equal(result[0], torch.tensor([0, 1, 0, 1]))
        assert torch.equal(result[1], torch.arange(3))


class TestDataCollatorForVisionLanguageModeling(TrlTestCase):
    @pytest.mark.parametrize(
        "processor_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                id="glm5.3-flash",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.18.0"),
                    reason="The tiny GLM-5.3-Flash model's indexed_attention layer type needs transformers-5.18.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="Inkling 2 models were introduced in transformers-5.23.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.24.0"),
                    reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2.5-VL requires transformers>=5.0.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
            pytest.param(
                "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
                id="mistral3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                id="mistral-large4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.22.0"),
                    reason="Mistral Large 4 was introduced in transformers-5.22.0",
                ),
            ),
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
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("4.57.0"),
                        reason="Qwen3-VL series were introduced in transformers-4.57.0",
                    ),
                ],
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
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=pytest.mark.skip(
                    reason="Padding-free training is rejected for MiniCPM-V 4.7 by the multimodal-RoPE guard, and its "
                    "processor concatenates the image slices on the last dimension"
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
            pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm"),
        ],
    )
    @pytest.mark.parametrize("completion_only_loss", [False, True])
    @require_vision
    def test_padding_free(self, processor_id, completion_only_loss):
        """Padding-free batches concatenate the examples into one row, restart position IDs at each example, mask the
        first token of each example in the labels, and emit the sequence boundaries the text collator emits."""
        dataset_name = (
            "conversational_prompt_completion" if completion_only_loss else "conversational_language_modeling"
        )
        dataset = load_dataset("trl-internal-testing/zen-image", dataset_name, split="train")
        processor = AutoProcessor.from_pretrained(processor_id)
        collator = DataCollatorForVisionLanguageModeling(processor, completion_only_loss=completion_only_loss)

        # An example of a different length, so that padding-free and padded batches differ, and of a different image
        # shape when the processor produces one, so that the image padding is exercised
        singles = [collator([copy.deepcopy(example)]) for example in dataset]
        first = singles[0]
        different_lengths = [
            i for i, single in enumerate(singles[1:], 1) if single["input_ids"].shape != first["input_ids"].shape
        ]
        second = next(
            (i for i in different_lengths if singles[i]["pixel_values"].shape != first["pixel_values"].shape),
            different_lengths[0],
        )
        examples = [copy.deepcopy(dataset[0]), copy.deepcopy(dataset[second])]
        single = [first, singles[second]]

        padded = collator(copy.deepcopy(examples))
        collator.padding_free = True
        result = collator(copy.deepcopy(examples))

        lengths = [sample["input_ids"].shape[1] for sample in single]
        assert lengths[0] != lengths[1]
        assert result["input_ids"].shape == (1, sum(lengths))
        assert "attention_mask" not in result
        assert set(result) == (set(padded) - {"attention_mask"}) | {
            "position_ids",
            "cu_seq_lens_q",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "seq_idx",
        }

        # Position IDs restart at each example
        torch.testing.assert_close(
            result["position_ids"], torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0)
        )
        # Sequence boundaries index the flattened row
        cu_seq_lens = torch.tensor([0, lengths[0], sum(lengths)], dtype=torch.int32)
        assert torch.equal(result["cu_seq_lens_q"], result["cu_seq_lens_k"])
        assert torch.equal(result["cu_seq_lens_q"][:3], cu_seq_lens)
        assert (result["cu_seq_lens_q"][3:] == sum(lengths)).all()
        assert result["cu_seq_lens_q"].numel() % 16 == 0
        assert result["max_length_q"] == result["max_length_k"] == max(lengths)
        torch.testing.assert_close(
            result["seq_idx"],
            torch.cat([torch.full((length,), i, dtype=torch.int32) for i, length in enumerate(lengths)]).unsqueeze(0),
        )

        # Token and image tensors are the padded batch's rows concatenated
        token_keys = {"input_ids", "labels", "token_type_ids", "mm_token_type_ids"} & set(result)
        for key in token_keys:
            expected = padded[key][padded["attention_mask"].bool()].unsqueeze(0)
            if key == "labels":
                # The first token of each example is masked in the labels
                expected[result["position_ids"] == 0] = -100
            torch.testing.assert_close(result[key], expected)
        for key in set(padded) - {"input_ids", "labels", "attention_mask", "token_type_ids", "mm_token_type_ids"}:
            if isinstance(padded[key], torch.Tensor):
                torch.testing.assert_close(result[key], padded[key], check_dtype=False)
            else:
                assert result[key] == padded[key]

        # First token of each example is masked in the labels
        assert result["labels"][result["position_ids"] == 0].eq(-100).all()
        if completion_only_loss:
            assert 0 < (result["labels"] != -100).sum() < result["labels"].numel()

    @pytest.mark.parametrize(
        "processor_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl"),
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
        ],
    )
    @require_vision
    def test_pad_to_multiple_of_and_padding_free(self, processor_id):
        """The flattened row is padded to a multiple of `pad_to_multiple_of`, and the padding forms its own sequence."""
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train[:2]")
        processor = AutoProcessor.from_pretrained(processor_id)
        examples = [copy.deepcopy(dataset[0]), copy.deepcopy(dataset[1])]
        collator = DataCollatorForVisionLanguageModeling(processor, max_length=None)
        lengths = [collator([copy.deepcopy(example)])["input_ids"].shape[1] for example in examples]
        collator.padding_free = True
        collator.pad_to_multiple_of = 64

        result = collator(copy.deepcopy(examples))

        total_length = sum(lengths)
        padded_length = result["input_ids"].shape[1]
        assert padded_length % 64 == 0
        assert padded_length >= total_length
        if padded_length == total_length:  # already a multiple, pick a larger one
            collator.pad_to_multiple_of = 2 * padded_length
            result = collator(copy.deepcopy(examples))
            padded_length = result["input_ids"].shape[1]
        # Padding tokens
        torch.testing.assert_close(
            result["input_ids"][:, total_length:],
            torch.full((1, padded_length - total_length), processor.tokenizer.pad_token_id),
        )
        # The padding is one sequence, not one per padding token
        torch.testing.assert_close(
            result["position_ids"][:, total_length:], torch.arange(padded_length - total_length).unsqueeze(0)
        )
        torch.testing.assert_close(
            result["labels"][:, total_length:], torch.full((1, padded_length - total_length), -100)
        )
        # Sequence boundaries index the padded row, the empty sequences come after it
        assert torch.equal(
            result["cu_seq_lens_q"][:4],
            torch.tensor([0, lengths[0], total_length, padded_length], dtype=torch.int32),
        )
        assert result["max_length_q"] == result["cu_seq_lens_q"][:4].diff().max().item()
        assert result["seq_idx"][0, total_length:].eq(2).all()


class TestSFTTrainer(TrlTestCase):
    def test_init_with_training_arguments(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        args = TrainingArguments(output_dir=self.tmp_dir, report_to="none")
        SFTTrainer(model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=args, train_dataset=dataset)

    def test_init_auto_processing_class_uses_model_revision(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=SFTConfig(
                output_dir=self.tmp_dir,
                report_to="none",
                model_init_kwargs={"revision": "8913f5819566"},
            ),
            train_dataset=dataset,
        )
        # This revision's chat template is 2558 chars; the one on `main` is 2507. Comparing the length is enough to
        # catch the tokenizer being loaded from the default branch instead of the pinned revision.
        assert len(trainer.processing_class.chat_template) == 2558

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                id="beam",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", id="cohere2"),
            pytest.param("trl-internal-testing/tiny-CohereForCausalLM", id="cohere"),
            pytest.param(
                "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
                id="deepseek-v3",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.0.0"),
                        reason="FP8 dequantization requires transformers>=5.0.0",
                    ),
                    pytest.mark.xfail(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="Dequantized FP8 checkpoints keep their unquantized weights in bfloat16, fixed in "
                        "transformers-5.24.0 (huggingface/transformers#50595)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
                id="deepseek-v3-0528",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.0.0"),
                        reason="FP8 dequantization requires transformers>=5.0.0",
                    ),
                    pytest.mark.xfail(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="Dequantized FP8 checkpoints keep their unquantized weights in bfloat16, fixed in "
                        "transformers-5.24.0 (huggingface/transformers#50595)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-FalconMambaForCausalLM", id="falcon-mamba"),
            pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", id="gemma2"),
            pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", id="gemma"),
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                id="glm-moe-dsa",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", id="gpt-oss"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", id="granite-moe"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", id="granite-moe-hybrid"),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", id="lfm2"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                id="lfm2.5",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                id="lfm2.5-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2-MoE requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm3ForCausalLM",
                id="lfm3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="LFM3 was introduced in transformers-5.23.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", id="llama3"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5", id="minicpm5"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", id="tinyllama"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", id="mistral0.1"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", id="mistral0.2"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", id="mistral0.3"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", id="mistral-nemo"),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                id="nemotron3.5-lightning",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.7.0"),
                    reason="Nemotron 3 gradient checkpointing requires transformers>=5.7.0 (see transformers#45625)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                id="nemotron3-nano",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.7.0"),
                    reason="Nemotron 3 gradient checkpointing requires transformers>=5.7.0 (see transformers#45625)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                id="nemotron3-super",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.7.0"),
                    reason="Nemotron 3 gradient checkpointing requires transformers>=5.7.0 (see transformers#45625)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                id="nemotron3-ultra",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.7.0"),
                    reason="Nemotron 3 gradient checkpointing requires transformers>=5.7.0 (see transformers#45625)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Olmo3ForCausalLM",
                id="olmo3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Olmo 3 requires transformers>=4.57.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", id="phi3"),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", id="phi3.5"),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", id="phimoe"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", id="qwen2"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", id="qwen2-r1-distill"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM", id="qwen3"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                id="qwen3-coder-next",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Qwen3-Next was introduced in transformers-4.57.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", id="smollm3"),
        ],
    )
    def test_train(self, model_id):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # MoE models log the load-balancing auxiliary loss (on by default)
        if trainer.aux_loss_enabled:
            assert trainer.state.log_history[-1]["aux_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # GLM-5: the DSA indexer only picks which tokens attention reads, so the loss sends it no gradient.
            # Assert it stays frozen.
            if model_id == "trl-internal-testing/tiny-GlmMoeDsaForCausalLM" and ".indexer." in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Laguna: the router bias only picks which experts run, so the loss sends it no gradient
            elif model_id == "trl-internal-testing/tiny-LagunaForCausalLM" and "e_score_correction_bias" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(("attn_implementation", "expected"), [("sdpa", 128), ("eager", None)])
    @require_cudnn_sdpa
    def test_pad_to_multiple_of_auto_with_cudnn_sdpa(self, attn_implementation, expected):
        """`"auto"` pads to a multiple of 128 with SDPA, which uses cuDNN on these GPUs (#8439)."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        model_init_kwargs = {"attn_implementation": attn_implementation}
        training_args = SFTConfig(output_dir=self.tmp_dir, model_init_kwargs=model_init_kwargs, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )
        assert trainer.args.pad_to_multiple_of == expected

    @pytest.mark.parametrize(
        "config_name",
        [
            "standard_language_modeling",
            "conversational_language_modeling",
            "standard_prompt_completion",
            "conversational_prompt_completion",
        ],
    )
    def test_train_dataset_format(self, config_name):
        dataset = load_dataset("trl-internal-testing/zen", config_name, split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_trust_remote_code(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        model_id = "trl-internal-testing/tiny-RemoteForCausalLM"

        with pytest.raises(ValueError, match="custom code"):
            SFTTrainer(
                model=model_id,
                args=SFTConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
            )

        trainer = SFTTrainer(
            model=model_id,
            args=SFTConfig(output_dir=self.tmp_dir, report_to="none", trust_remote_code=True),
            train_dataset=dataset,
        )
        assert type(trainer.model).__name__ == "RemoteForCausalLM"

    # Special case for harmony
    def test_train_gpt_oss(self):
        dataset = load_dataset("trl-internal-testing/harmony", "language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-GptOssForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            # Loaded with `AutoModelForCausalLM`, a Qwen3.5 checkpoint gives its language model alone
            # (`Qwen3_5ForCausalLM`, model type `qwen3_5_text`), which is how Qwen3.5 is usually trained on text
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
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
        ],
    )
    def test_train_model(self, model_id):
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # Qwen4-Exp and Qwen4: the QSA indexer only picks which tokens attention reads, so the loss sends it no
            # gradient. Assert it stays frozen.
            if (
                model_id
                in (
                    "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                    "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                )
                and ".indexer." in n
            ):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_dft_loss_matches_reference(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, loss_type="dft", report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )
        input_ids = torch.randint(0, trainer.model.config.vocab_size, (2, 8), device=trainer.model.device)
        labels = input_ids.masked_fill(torch.arange(8, device=input_ids.device) < 3, -100)
        inputs = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}

        loss = trainer.compute_loss(trainer.model, dict(inputs))

        # DFT (https://huggingface.co/papers/2508.05629) weighs each token's NLL by its detached probability
        with torch.no_grad():
            logits = trainer.model(input_ids=input_ids, attention_mask=inputs["attention_mask"]).logits[:, :-1]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        logprobs = logits.float().log_softmax(-1).gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        expected = (-logprobs.exp() * logprobs)[mask].sum() / mask.sum()
        torch.testing.assert_close(loss, expected, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("num_items_in_batch", [None, 0])
    def test_dft_loss_without_trainable_tokens(self, num_items_in_batch):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, loss_type="dft", report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )
        input_ids = torch.randint(0, trainer.model.config.vocab_size, (2, 8), device=trainer.model.device)
        inputs = {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
            "labels": torch.full_like(input_ids, -100),
        }

        loss = trainer.compute_loss(trainer.model, inputs, num_items_in_batch=num_items_in_batch)
        loss.backward()

        assert loss.item() == 0.0
        assert all(torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None)

    def test_train_dft_loss(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            loss_type="dft",
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            report_to="none",
            eval_strategy="steps",
            eval_steps=3,
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_formatting_func(self):
        # Dummy formatting function
        def formatting_prompts_func(example):
            chosen, rejected = example["chosen"], example["rejected"]
            return f"### Chosen: {chosen}\n### Rejected: {rejected}"

        dataset = load_dataset("trl-internal-testing/zen", "standard_implicit_prompt_preference", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            formatting_func=formatting_prompts_func,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_model_dtype(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            model_init_kwargs={"dtype": torch.float16},
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            # For some reasonn model.layers.0.input_layernorm.weight doesn't change in GitHub Actions but does
            # locally. We ignore this parameter for now
            if "layernorm" in n:
                continue
            new_param = trainer.model.get_parameter(n)
            # Check the torch dtype
            assert new_param.dtype == torch.float16
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    def test_peft_init_is_seeded(self):
        # Two trainers with the same seed start from the same adapter weights
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        adapters = []
        for global_seed in range(2):
            torch.manual_seed(global_seed)  # a different global RNG state, as in two separate runs
            trainer = SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                args=SFTConfig(output_dir=self.tmp_dir, report_to="none"),
                train_dataset=dataset,
                peft_config=LoraConfig(),
            )
            adapters.append({n: p.clone() for n, p in trainer.model.named_parameters() if "lora_A" in n})

        assert adapters[0]
        for n, param in adapters[0].items():
            assert torch.equal(param, adapters[1][n]), f"Parameter {n} differs between the two trainers."

    @require_peft
    def test_train_dense_with_peft_config_lora(self):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "target_modules",
        [
            pytest.param(["q_proj", "v_proj", "embed_tokens", "lm_head"], id="attn+embed+lm_head"),
            pytest.param(["lm_head"], id="lm_head_only"),
        ],
    )
    @require_peft
    def test_train_with_peft_lm_head(self, target_modules):
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            max_steps=3,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=target_modules),
        )

        previous_params = {n: param.detach().clone() for n, param in trainer.model.named_parameters()}
        trainer.train()

        train_loss = trainer.state.log_history[-1]["train_loss"]
        assert train_loss is not None and torch.isfinite(torch.tensor(train_loss))

        lm_head_lora_names = []
        for name, prev in previous_params.items():
            curr = trainer.model.get_parameter(name)
            if not curr.requires_grad:
                torch.testing.assert_close(prev, curr, rtol=0, atol=0, msg=f"Frozen parameter {name} changed.")
            else:
                assert not torch.equal(prev, curr), f"Trainable parameter {name} did not update."
                if "lm_head" in name:
                    lm_head_lora_names.append(name)
        assert any("lora_A" in n for n in lm_head_lora_names)
        assert any("lora_B" in n for n in lm_head_lora_names)

    @pytest.mark.skipif("TRL_TEST_LM_HEAD_LORA_CONFIG" not in os.environ, reason="launched by tests/distributed")
    @require_peft
    def test_distributed_peft_lm_head_unbalanced_chunks_body(self):
        # Every example is at least one 512-token chunk longer than the previous one, so rank 0 and rank 1 always score
        # different numbers of chunks (catches mismatched ZeRO-3 / FSDP2 backward gather collectives).
        dataset = Dataset.from_dict(
            {
                "messages": [
                    [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": " ".join(f"tok{j}" for j in range(1 + 300 * i))},
                    ]
                    for i in range(8)
                ]
            }
        )
        training_args = SFTConfig(
            output_dir=os.environ["TRL_TEST_LM_HEAD_LORA_OUTPUT_DIR"],
            per_device_train_batch_size=1,  # one example per rank, so the ranks score a different number of chunks
            max_length=None,  # keep the length differences
            max_steps=3,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            save_strategy="no",
            report_to="none",
            **json.loads(os.environ["TRL_TEST_LM_HEAD_LORA_CONFIG"]),
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM",
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "lm_head"]),
        )
        lm_head = trainer.model.get_output_embeddings()
        with trainer_utils.maybe_gather_lm_head_ctx(*lm_head.parameters()):
            initial_lm_head_lora = {
                name: (param.full_tensor() if isinstance(param, DTensor) else param).detach().cpu().clone()
                for name, param in trainer.model.named_parameters()
                if param.requires_grad and "lm_head" in name
            }

        trainer.train()

        assert trainer.accelerator.num_processes == 2
        train_loss = trainer.state.log_history[-1]["train_loss"]
        assert train_loss is not None and torch.isfinite(torch.tensor(train_loss))

        final_state = trainer.accelerator.get_state_dict(trainer.model_wrapped)
        if trainer.accelerator.is_main_process:
            assert any("lora_A" in n for n in initial_lm_head_lora)
            assert any("lora_B" in n for n in initial_lm_head_lora)
            for name, before in initial_lm_head_lora.items():
                after = final_state[name].cpu()
                assert before.shape == after.shape
                assert torch.isfinite(after).all()
                assert not torch.equal(before, after), f"Parameter {name} did not update."

    @pytest.mark.parametrize(
        "peft_type",
        [
            "prompt_tuning",
            "prefix_tuning",
            "prompt_encoder",
        ],
    )
    @require_peft
    def test_train_with_peft_config_prompt_tuning(self, peft_type):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.{n}" for n, _ in model.named_parameters()]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        # Initialize the trainer, p-tuning doesn't support gradient checkpointing
        # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8134)
        if Version(transformers.__version__) >= Version("5.23.0"):
            checkpointing_args = {"activation_checkpointing": False}
        else:
            checkpointing_args = {"gradient_checkpointing": False}
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none", **checkpointing_args)
        if peft_type == "prompt_tuning":
            peft_config = PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4)
        elif peft_type == "prefix_tuning":
            peft_config = PrefixTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4)
        elif peft_type == "prompt_encoder":
            peft_config = PromptEncoderConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=4)
        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=peft_config,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:  # We expect the peft params to be different
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.0.0"),
        reason="Qwen3-MoE experts are fused parameters since transformers-5.0.0",
    )
    @require_peft
    def test_train_moe_with_peft_config(self):
        model_id = "trl-internal-testing/tiny-Qwen3MoeForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(target_parameters=["mlp.experts.down_proj", "mlp.experts.gate_up_proj"]),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    # peft 0.22.0 has the #7767 fix, so the xfail covers peft < 0.22.0
    @pytest.mark.xfail(
        Version(transformers.__version__) >= Version("5.0.0")
        and is_peft_available()
        and Version(peft.__version__) < Version("0.22.0")
        and not Version(peft.__version__).is_devrelease,
        reason="With transformers v5, peft<0.19 skips the routed experts (#7765), and peft<0.22 the dense and shared "
        "expert layers (#7767)",
        strict=True,
    )
    # peft 0.21.0 to 0.21.3 emit a false-positive pattern-key warning for v4 MoE target names (#7587)
    @pytest.mark.filterwarnings("ignore:The following (rank|alpha)_pattern keys did not match:RuntimeWarning")
    def test_train_moe_with_peft_config_trains_all_mlp_layers(self):
        # GLM-4-MoE has a dense first layer and shared experts with the same module names as its routed experts
        model_id = "trl-internal-testing/tiny-Glm4MoeForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        previous_params = {n: param.clone() for n, param in model.named_parameters()}

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(target_modules=["gate_proj", "up_proj", "down_proj"]),
        )

        trainer.train()

        # Merging the adapter into the base weights shows which weights the training changed
        merged_model = trainer.model.merge_and_unload()
        changed = [
            n for n, param in merged_model.named_parameters() if not torch.equal(previous_params[n], param.cpu())
        ]
        assert any(".mlp.experts." in n for n in changed), f"No routed expert weight has changed, only {changed}."
        assert any(".mlp.shared_experts." in n for n in changed), (
            f"No shared expert weight has changed, only {changed}."
        )
        assert any("layers.0.mlp." in n for n in changed), f"No dense layer weight has changed, only {changed}."

    @pytest.mark.parametrize(
        "model_id, target_modules, target_parameters, expect_error",
        [
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="beam-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="glm4-moe-mlp",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM", "all-linear", None, True, id="glm4-moe-all-linear"
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM",
                r".*\.(q_proj|v_proj)",
                None,
                False,
                id="glm4-moe-qv-regex",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
                False,
                id="glm4-moe-mlp-and-experts",
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="glm-moe-dsa-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="qwen3-moe-mlp",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="qwen3-coder-mlp",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                True,
                id="qwen3-coder-next-mlp",
            ),
            # no peft version maps `target_modules` onto the routed experts of these models (#8427)
            pytest.param(
                "trl-internal-testing/tiny-GptOssForCausalLM",
                "all-linear",
                None,
                False,
                id="gpt-oss-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-GraniteMoeForCausalLM",
                "all-linear",
                None,
                False,
                id="granite-moe-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-GraniteMoeHybridForCausalLM",
                "all-linear",
                None,
                False,
                id="granite-moe-hybrid-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                "all-linear",
                None,
                False,
                id="laguna-all-linear",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                "all-linear",
                None,
                False,
                id="lfm2.5-moe-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                False,
                id="nemotron3.5-lightning-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                False,
                id="nemotron3-nano-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                False,
                id="nemotron3-super-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                ["gate_proj", "up_proj", "down_proj"],
                None,
                False,
                id="nemotron3-ultra-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-PhimoeForCausalLM",
                "all-linear",
                None,
                False,
                id="phimoe-all-linear",
            ),
        ],
    )
    @require_peft
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.0.0")
        or not is_peft_available()
        or Version(peft.__version__) >= Version("0.19.0"),
        reason="Only transformers v5 with peft<0.19 skips the routed experts (#7765)",
    )
    def test_moe_lora_raises_when_peft_skips_routed_experts(
        self, model_id, target_modules, target_parameters, expect_error
    ):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        peft_config = LoraConfig(target_modules=target_modules, target_parameters=target_parameters)

        if expect_error:
            with pytest.raises(ValueError, match=r"peft>=0\.19\.0"):
                SFTTrainer(
                    model=model_id,
                    args=training_args,
                    train_dataset=dataset,
                    peft_config=peft_config,
                )
        else:
            SFTTrainer(
                model=model_id,
                args=training_args,
                train_dataset=dataset,
                peft_config=peft_config,
            )

    @pytest.mark.parametrize(
        "model_id, target_modules, expect_warning",
        [
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                True,
                id="beam-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                True,
                id="glm4-moe-mlp",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm4MoeForCausalLM", ["q_proj", "v_proj"], False, id="glm4-moe-qv"
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                True,
                id="glm-moe-dsa-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                ["gate_proj", "up_proj", "down_proj"],
                True,
                id="qwen3-coder-next-mlp",
            ),
            # no dense or shared expert layers to skip
            pytest.param(
                "trl-internal-testing/tiny-Qwen3MoeForCausalLM",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="qwen3-moe-mlp",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="qwen3-coder-mlp",
            ),
            # peft doesn't remap these models' targets, so their dense and shared layers are trained (#8427)
            pytest.param(
                "trl-internal-testing/tiny-GptOssForCausalLM",
                "all-linear",
                False,
                id="gpt-oss-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-GraniteMoeForCausalLM",
                "all-linear",
                False,
                id="granite-moe-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-GraniteMoeHybridForCausalLM",
                "all-linear",
                False,
                id="granite-moe-hybrid-all-linear",
            ),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                "all-linear",
                False,
                id="laguna-all-linear",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", "all-linear", False, id="lfm2.5-moe-all-linear"
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="nemotron3.5-lightning-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="nemotron3-nano-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="nemotron3-super-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                ["gate_proj", "up_proj", "down_proj"],
                False,
                id="nemotron3-ultra-mlp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-PhimoeForCausalLM",
                "all-linear",
                False,
                id="phimoe-all-linear",
            ),
        ],
    )
    @require_peft
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.0.0")
        or not is_peft_available()
        or not Version("0.19.0") <= Version(peft.__version__) < Version("0.22.0"),
        reason="Only transformers v5 with peft 0.19 to 0.21 skips the dense and shared expert layers (#7767)",
    )
    # peft 0.21.0 to 0.21.3 emit a false-positive pattern-key warning for v4 MoE target names (#7587)
    @pytest.mark.filterwarnings("ignore:The following (rank|alpha)_pattern keys did not match:RuntimeWarning")
    def test_moe_lora_warns_when_peft_skips_dense_and_shared_layers(
        self, model_id, target_modules, expect_warning, caplog
    ):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        with caplog.at_level("WARNING", logger="trl.trainer.sft_trainer"):
            SFTTrainer(
                model=model_id,
                args=training_args,
                train_dataset=dataset,
                peft_config=LoraConfig(target_modules=target_modules),
            )

        assert ("https://github.com/huggingface/trl/issues/7767" in caplog.text) == expect_warning

    @pytest.mark.parametrize(
        "model_id, expect_coef, expect_aux_loss",
        [
            # MoE whose forward returns an auxiliary loss: the architecture's own coefficient is applied
            pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", 0.9, True, id="gpt-oss"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", 0.01, True, id="granite-moe-hybrid"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", 0.001, True, id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", 0.001, True, id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
                0.001,
                True,
                id="qwen3-coder-next",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Qwen3-Next was introduced in transformers-4.57.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                0.001,
                True,
                id="qwen3.6-moe",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.2.0"),
                        reason="Qwen3.5 models were introduced in transformers-5.2.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                0.001,
                True,
                id="qwen4-exp",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.16.0"),
                        reason="Qwen4-Exp models were introduced in transformers-5.16.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                0.001,
                True,
                id="qwen4-moe",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.26.0"),
                        reason="Qwen4 models were introduced in transformers-5.26.0",
                    ),
                ],
            ),
            # MoE that balances its experts with a router bias: it declares no coefficient, so the term stays off
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                0.0,
                False,
                id="beam",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
                0.0,
                False,
                id="deepseek-v3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="FP8 dequantization requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
                0.0,
                False,
                id="deepseek-v3-0528",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="FP8 dequantization requires transformers>=5.0.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", 0.0, False, id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                0.0,
                False,
                id="glm-moe-dsa",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                0.0,
                False,
                id="inkling2",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.23.0"),
                        reason="Inkling 2 models were introduced in transformers-5.23.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                0.0,
                False,
                id="inkling2-loop",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                0.0,
                False,
                id="lfm2.5-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2-MoE requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                0.0,
                False,
                id="muse-spark",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.20.0"),
                        reason="Muse Spark Open was introduced in transformers-5.20.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                0.0,
                False,
                id="nemotron3.5-lightning",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                0.0,
                False,
                id="nemotron3-nano",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                0.0,
                False,
                id="nemotron3-super",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                0.0,
                False,
                id="nemotron3-ultra",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 was introduced in transformers>=5.3.0",
                ),
            ),
            # MoE whose config sets a zero coefficient: the term stays off
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", 0.0, False, id="granite-moe"),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                0.0,
                False,
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Building Laguna fails at random before transformers-5.16.0 (see transformers#48162)",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", 0.0, False, id="phimoe"),
            # MoE that returns no router logits: there is no term to weight
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                0.0,
                False,
                id="gemma4-26b-a4b",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.5.0"),
                        reason="Gemma4 models were introduced in transformers-5.5.0",
                    ),
                ],
            ),
            # MoE that returns router logits but declares no coefficient: the term stays off
            pytest.param(
                "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                0.0,
                False,
                id="mistral-large4",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.22.0"),
                        reason="Mistral Large 4 was introduced in transformers-5.22.0",
                    ),
                ],
            ),
            # Dense model: no coefficient to inherit
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", 0.0, False, id="qwen2.5"),
        ],
    )
    def test_router_aux_loss_coef_defaults_to_the_architecture(self, model_id, expect_coef, expect_aux_loss):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train[:2]")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

        assert trainer.router_aux_loss_coef == expect_coef
        assert trainer.aux_loss_enabled == expect_aux_loss

    def test_router_aux_loss_coef_fails_without_router_logits(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train[:2]")
        training_args = SFTConfig(output_dir=self.tmp_dir, router_aux_loss_coef=0.5, report_to="none")

        # Dense model: no `output_router_logits` on its config, so there is nothing to compute the term from
        with pytest.raises(ValueError, match="not a Mixture-of-Experts model"):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
            )

    def test_router_aux_loss_coef_explicit_value_overrides_the_architecture(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train[:2]")
        training_args = SFTConfig(output_dir=self.tmp_dir, router_aux_loss_coef=0.5, report_to="none")

        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM", args=training_args, train_dataset=dataset
        )

        assert trainer.router_aux_loss_coef == 0.5
        assert trainer.aux_loss_enabled

    def test_aux_loss_does_not_scale_with_gradient_accumulation(self):
        # Four copies of one example: every micro-batch has the same aux loss as the full batch
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train").select(
            [0] * 4
        )

        def router_update(batch_size, gradient_accumulation_steps, router_aux_loss_coef):
            training_args = SFTConfig(
                output_dir=self.tmp_dir,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                max_steps=1,
                optim="sgd",
                learning_rate=1.0,  # with plain SGD and no clipping, the update is the gradient
                max_grad_norm=0.0,
                router_aux_loss_coef=router_aux_loss_coef,
                report_to="none",
            )
            trainer = SFTTrainer(
                model="trl-internal-testing/tiny-Qwen3MoeForCausalLM", args=training_args, train_dataset=dataset
            )
            router = trainer.model.model.layers[0].mlp.gate.weight
            previous = router.detach().clone()
            trainer.train()
            return router.detach() - previous

        # The update is linear in the gradient, so the difference is the aux loss's own contribution
        aux_update = router_update(4, 1, 1.0) - router_update(4, 1, 0.0)
        accumulated_aux_update = router_update(2, 2, 1.0) - router_update(2, 2, 0.0)
        torch.testing.assert_close(accumulated_aux_update, aux_update, rtol=1e-3, atol=1e-6)

    def test_saved_model_keeps_its_router_config(self):
        # Regression test for https://github.com/huggingface/trl/issues/8102
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            router_aux_loss_coef=0.5,
            max_steps=1,  # running the training loop once is enough
            logging_steps=1,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3MoeForCausalLM", args=training_args, train_dataset=dataset
        )
        trainer.train()
        trainer.save_model()

        # Trained with another aux loss coef, saved with the router config it was loaded with
        assert "aux_loss" in trainer.state.log_history[0]
        config = AutoConfig.from_pretrained(self.tmp_dir)
        assert config.output_router_logits is False
        assert config.router_aux_loss_coef == 0.001

    @require_peft
    def test_train_peft_model(self):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")

        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]

        lora_config = LoraConfig()
        model = get_peft_model(model, lora_config)

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    # In practice, this test is the same as `test_train_dense_with_peft_config_lora`, since gradient checkpointing is
    # enabled by default in `SFTTrainer`. We keep it as a regression guard: the assert fails if the default ever
    # changes.
    @require_peft
    def test_train_with_peft_config_and_gradient_checkpointing(self):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        assert training_args.gradient_checkpointing

        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("use_reentrant", [True, False])
    @require_peft
    def test_train_with_peft_config_and_gradient_checkpointing_reentrant(self, use_reentrant):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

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
        training_args = SFTConfig(output_dir=self.tmp_dir, **checkpointing_args, report_to="none")

        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    @pytest.mark.skipif(
        not is_deepspeed_available() or Version(version("deepspeed")) >= Version("0.19.3"),
        reason="The trainer forces reentrant checkpointing for PEFT + ZeRO-3 only on DeepSpeed < 0.19.3",
    )
    def test_train_with_peft_config_and_deepspeed_zero3_forces_reentrant(self, monkeypatch, request):
        # PEFT + ZeRO-3 needs reentrant checkpointing (see #2514). The trainer forces `use_reentrant=True`, and it must
        # reach the checkpoint function whichever name transformers reads the kwargs from.
        monkeypatch.setenv("ACCELERATE_USE_DEEPSPEED", "false")  # `TrainingArguments` sets it, restore it after
        request.addfinalizer(unset_hf_deepspeed_config)  # the ZeRO-3 config is process-global, don't leak it (#8447)
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")

        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")

        training_args = SFTConfig(
            output_dir=self.tmp_dir, deepspeed={"zero_optimization": {"stage": 3}}, report_to="none"
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        # The Trainer enables checkpointing from these kwargs in `train()`; since 5.23 it reads the new name
        assert trainer.args.gradient_checkpointing_kwargs["use_reentrant"] is True
        if Version(transformers.__version__) >= Version("5.23.0"):
            assert trainer.args.activation_checkpointing_kwargs["use_reentrant"] is True

    def test_train_with_non_chatml_conversational_data(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        # Rename role/content to from/value to ensure SFT works with non-chatML conversational data
        def rename_fields(example: list[dict]):
            return {"conversations": [{"from": m["role"], "value": m["content"]} for m in example["messages"]]}

        dataset = dataset.map(rename_fields, remove_columns="messages")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_pretokenized_data(self):
        model_id = "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")

        def tokenize_example(example):
            return tokenizer(example["text"])

        # Apply tokenization
        tokenized_dataset = dataset.map(tokenize_example, remove_columns=["text"])

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=tokenized_dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_dataset_with_transform_requires_skip_prepare_dataset(self):
        dataset = Dataset.from_dict({"text": ["hello world"]})

        def add_suffix(batch):
            batch["text"] = [text + " <AUG>" for text in batch["text"]]
            return batch

        dataset = dataset.with_transform(add_suffix)
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        with pytest.raises(
            ValueError,
            match=r"Dataset\.with_transform\(\).*skip_prepare_dataset.*trainer-ready",
        ):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
            )

    @require_vision
    def test_padding_free_vision(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train[:2]")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            padding_free=True,
            max_length=None,
            per_device_train_batch_size=2,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Idefics3ForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        assert isinstance(trainer.data_collator, DataCollatorForVisionLanguageModeling)
        assert trainer.data_collator.padding_free
        batch = next(iter(trainer.get_train_dataloader()))
        assert "attention_mask" not in batch
        assert "cu_seq_lens_q" in batch
        assert "seq_idx" in batch

    @require_vision
    def test_padding_free_vision_rejects_multimodal_rope(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, padding_free=True, max_length=None, report_to="none")

        with pytest.raises(ValueError, match="multimodal RoPE"):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2VLForConditionalGeneration",
                args=training_args,
                train_dataset=dataset,
            )

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
        ],
    )
    @require_vision
    def test_padding_free_vision_rejects_packed_image_mask(self, model_id):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, padding_free=True, max_length=None, report_to="none")

        with pytest.raises(ValueError, match="padding_free=False"):
            SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

    @require_vision
    @require_kernels
    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    def test_padding_free_vision_rejects_llava_flash_attention(self):
        if torch.version.hip:
            attn_implementation = "kernels-community/aiter-flash-attn@v2"
        elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            attn_implementation = "kernels-community/flash-attn4"
        else:
            attn_implementation = "kernels-community/flash-attn3"
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            padding_free=True,
            max_length=None,
            model_init_kwargs={"attn_implementation": attn_implementation},
            bf16=True,  # FlashAttention only supports bf16 and fp16
            report_to="none",
        )

        with pytest.raises(ValueError, match="LLaVA"):
            SFTTrainer(
                model="trl-internal-testing/tiny-LlavaForConditionalGeneration",
                args=training_args,
                train_dataset=dataset,
            )

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
        ],
    )
    @require_vision
    def test_padding_free_vision_matches_examples_alone(self, model_id):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train[:2]")
        processor = AutoProcessor.from_pretrained(model_id)
        collator = DataCollatorForVisionLanguageModeling(processor, max_length=None)
        singles = [collator([copy.deepcopy(example)]) for example in dataset]
        collator.padding_free = True
        batch = collator([copy.deepcopy(dataset[0]), copy.deepcopy(dataset[1])])
        lengths = [single["input_ids"].shape[1] for single in singles]
        model = (
            AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32, attn_implementation="sdpa")
            .to(torch_device)
            .eval()
        )

        def move(batch):
            return {
                k: v.to(torch_device) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k != "labels"
            }

        with torch.no_grad():
            packed_logits = model(**move(batch), use_cache=False).logits
            alone_logits = [model(**move(single), use_cache=False).logits for single in singles]

        offset = 0
        for alone, length in zip(alone_logits, lengths, strict=True):
            torch.testing.assert_close(
                packed_logits[:, offset : offset + length], alone[:, :length], atol=1e-5, rtol=0
            )
            offset += length

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
        ],
    )
    @require_vision
    @require_kernels
    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    def test_padding_free_vision_matches_examples_alone_flash_attention(self, model_id):
        # LLaVA is rejected with FlashAttention, so it has no FlashAttention parity test below
        attn_implementation = (
            "kernels-community/aiter-flash-attn@v2" if torch.version.hip else "kernels-community/flash-attn2"
        )
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train[:2]")
        processor = AutoProcessor.from_pretrained(model_id)
        collator = DataCollatorForVisionLanguageModeling(processor, max_length=None)
        singles = [collator([copy.deepcopy(example)]) for example in dataset]
        collator.padding_free = True
        batch = collator([copy.deepcopy(dataset[0]), copy.deepcopy(dataset[1])])
        lengths = [single["input_ids"].shape[1] for single in singles]
        model = (
            AutoModelForImageTextToText.from_pretrained(
                model_id, dtype=torch.bfloat16, attn_implementation=attn_implementation
            )
            .to(torch_device)
            .eval()
        )

        def move(batch):
            return {
                k: v.to(torch_device) if isinstance(v, torch.Tensor) else v for k, v in batch.items() if k != "labels"
            }

        with torch.no_grad():
            packed_logits = model(**move(batch), use_cache=False).logits
            alone_logits = [model(**move(single), use_cache=False).logits for single in singles]

        offset = 0
        for alone, length in zip(alone_logits, lengths, strict=True):
            torch.testing.assert_close(
                packed_logits[:, offset : offset + length], alone[:, :length], atol=0.02, rtol=0
            )
            offset += length

    def test_train_with_iterable_dataset(self):
        dataset = load_dataset(
            "trl-internal-testing/zen", "conversational_language_modeling", split="train", streaming=True
        )

        training_args = SFTConfig(output_dir=self.tmp_dir, max_steps=3, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_kernels
    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    def test_train_padding_free(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            padding_free=True,
            model_init_kwargs={
                "attn_implementation": (
                    "kernels-community/aiter-flash-attn@v2" if torch.version.hip else "kernels-community/flash-attn2"
                )
            },
            bf16=True,  # flash_attention_2 only supports bf16 and fp16
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("packing_strategy", ["bfd", "wrapped"])
    @ignore_warnings(message="You are using packing, but the attention implementation is not.*", category=UserWarning)
    @ignore_warnings(message="Padding-free training is enabled, but the attention.*", category=UserWarning)
    def test_train_packing(self, packing_strategy):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir, packing=True, packing_strategy=packing_strategy, max_length=256, report_to="none"
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.2.0"),
        reason="Qwen3.5 models were introduced in transformers-5.2.0",
    )
    @ignore_warnings(message="You are using packing, but the attention implementation is not.*", category=UserWarning)
    @ignore_warnings(message="Padding-free training is enabled, but the attention.*", category=UserWarning)
    def test_packing_rows_with_linear_attention(self):
        # Gated DeltaNet layers only take packed sequences as one row
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink", dtype="float32"
        )

        training_args = SFTConfig(
            output_dir=self.tmp_dir, packing=True, max_length=64, per_device_train_batch_size=4, report_to="none"
        )
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        batch = next(iter(trainer.get_train_dataloader()))
        assert batch["input_ids"].shape[0] == 1

    @ignore_warnings(message="You are using packing, but the attention implementation is not.*", category=UserWarning)
    @ignore_warnings(message="Padding-free training is enabled, but the attention.*", category=UserWarning)
    def test_eval_packing(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            packing=True,
            max_length=256,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )

        # Check the number of sequences in train and eval datasets
        num_train_seqs = sum(len(x) for x in trainer.train_dataset["seq_lengths"])
        num_eval_seqs = sum(len(x) for x in trainer.eval_dataset["seq_lengths"])
        assert num_train_seqs == 17  # we should still have 17 seqs
        assert num_eval_seqs == 2  # we should still have 2 seqs

        # Check that all sequences are shorter than the max length
        assert all(sum(x) <= 256 for x in trainer.train_dataset["seq_lengths"])
        assert all(sum(x) <= 256 for x in trainer.eval_dataset["seq_lengths"])

        # Check the number of sequences in train and eval datasets
        assert len(trainer.train_dataset["input_ids"]) == 3  # w/ this dataset, we end up with 46 seqs
        assert len(trainer.eval_dataset["input_ids"]) == 1  # w/ this dataset, we end up with 6 seqs

    @ignore_warnings(message="You are using packing, but the attention implementation is not.*", category=UserWarning)
    @ignore_warnings(message="Padding-free training is enabled, but the attention.*", category=UserWarning)
    def test_only_train_packing(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            packing=True,
            eval_packing=False,
            max_length=256,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )

        # Check the number of sequences in train dataset
        num_train_seqs = sum(len(x) for x in trainer.train_dataset["seq_lengths"])
        assert num_train_seqs == 17  # we should still have 17 seqs

        # We expect eval dataset not having "seq_lengths" as eval_packing is False
        assert "seq_lengths" not in trainer.eval_dataset

        # Check that all sequences are shorter than the max length
        assert all(sum(x) <= 256 for x in trainer.train_dataset["seq_lengths"])

        # Check the number of sequences in train and eval datasets
        assert len(trainer.train_dataset["input_ids"]) == 3  # w/ this dataset, we end up with 46 seqs
        assert len(trainer.eval_dataset["input_ids"]) == 2  # w/ this dataset, we end up with 6 seqs

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("4.57.0"), reason="Olmo 3 requires transformers>=4.57.0"
    )
    def test_tokenize_prompt_not_prefix_of_conversation(self):
        # The Olmo-3 Think template ends the generation prompt with `<think>`, which the full conversation doesn't
        # have, so the tokenized prompt is not a prefix of the tokenized prompt+completion
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Olmo3ForCausalLM",
            args=training_args,
            train_dataset=dataset,
        )

        # The completion is the whole assistant turn
        tokenizer = trainer.processing_class
        for example, processed in zip(dataset, trainer.train_dataset, strict=True):
            completion_ids = [label for label in processed["labels"] if label != -100]
            assert tokenizer.decode(completion_ids) == example["completion"][0]["content"] + tokenizer.eos_token

    def test_train_with_chat_template_kwargs(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")

        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
        # The following template is a simplified version of the Qwen chat template, where an additional argument
        # `role_capital` is used to control the capitalization of roles.
        tokenizer.chat_template = '{%- if messages[0]["role"] == "system" -%}    {{ "<|im_start|>" + ("SYSTEM" if role_capital else "system") + "\\n" + messages[0]["content"] + "<|im_end|>\\n" }}{%- else -%}    {{ "<|im_start|>" + ("SYSTEM" if role_capital else "system") + "\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n" }}{%- endif -%}{%- for message in messages -%}    {%- if (message.role == "user") or (message.role == "system" and not loop.first) or (message.role == "assistant" and not message.tool_calls) -%}        {{ "<|im_start|>" + (message.role.upper() if role_capital else message.role) + "\\n" + message.content + "<|im_end|>\\n" }}    {%- elif message.role == "assistant" -%}        {{ "<|im_start|>" + ("ASSISTANT" if role_capital else "assistant") }}        {%- if message.content -%}            {{ "\\n" + message.content }}        {%- endif -%}        {{ "<|im_end|>\\n" }}    {%- elif message.role == "tool" -%}        {%- if (loop.index0 == 0) or (messages[loop.index0 - 1].role != "tool") -%}            {{ "<|im_start|>" + ("USER" if role_capital else "user") }}        {%- endif -%}        {{ "\\n<tool_response>\\n" + message.content + "\\n</tool_response>" }}        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") -%}            {{ "<|im_end|>\\n" }}        {%- endif -%}    {%- endif -%}{%- endfor -%}{%- if add_generation_prompt -%}    {{ "<|im_start|>" + ("ASSISTANT" if role_capital else "assistant") + "\\n" }}{%- endif -%}'

        dataset = dataset.add_column(
            "chat_template_kwargs", [{"role_capital": bool(i % 2)} for i in range(len(dataset))]
        )
        assert "chat_template_kwargs" in dataset.features

        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            processing_class=tokenizer,
        )

        assert trainer.processing_class.chat_template == tokenizer.chat_template

        for i in range(2):
            role = "SYSTEM" if i else "system"
            system_prompt = (
                f"<|im_start|>{role}\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>"
            )
            system_prompt_ids = trainer.processing_class(system_prompt)["input_ids"]
            assert trainer.train_dataset[i]["input_ids"][: len(system_prompt_ids)] == system_prompt_ids

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_assistant_only(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, assistant_only_loss=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_dataset_preparation_builds_labels_for_assistant_only_loss(self):
        """Dataset preparation must bake the assistant masks into a labels column."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, assistant_only_loss=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        assert "labels" in trainer.train_dataset.column_names
        for example in trainer.train_dataset:
            labels, input_ids = example["labels"], example["input_ids"]
            assert len(labels) == len(input_ids)
            # Labels are input_ids with non-assistant tokens masked to -100.
            assert all(label == -100 or label == token_id for label, token_id in zip(labels, input_ids, strict=True))
            assert any(label != -100 for label in labels)  # assistant tokens contribute to the loss
            assert any(label == -100 for label in labels)  # non-assistant tokens are masked

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.18.0"),
        reason="Processors return correct assistant masks for images since transformers 5.18.0",
    )
    @require_vision
    def test_train_vlm_assistant_only(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            assistant_only_loss=True,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.18.0"),
        reason="Processors return correct assistant masks for images since transformers 5.18.0",
    )
    @require_vision
    def test_data_collator_builds_labels_for_vlm_assistant_only_loss(self):
        """The vision data collator must mask the non-assistant tokens in the labels."""
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, assistant_only_loss=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        batch = trainer.data_collator([dataset[0], dataset[1]])
        for labels, input_ids, attention_mask in zip(
            batch["labels"], batch["input_ids"], batch["attention_mask"], strict=True
        ):
            labels, input_ids = labels[attention_mask == 1], input_ids[attention_mask == 1]
            # Labels are input_ids with non-assistant tokens masked to -100.
            assert all(label == -100 or label == token_id for label, token_id in zip(labels, input_ids, strict=True))
            assert any(label != -100 for label in labels)  # assistant tokens contribute to the loss
            assert any(label == -100 for label in labels)  # non-assistant tokens are masked

    @pytest.mark.skipif(
        Version(transformers.__version__) >= Version("5.18.0"),
        reason="Assistant-only loss on vision datasets is supported since transformers 5.18.0",
    )
    @require_vision
    def test_vlm_assistant_only_loss_requires_transformers_5_18(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, assistant_only_loss=True, report_to="none")
        with pytest.raises(ValueError, match="requires transformers>=5.18.0"):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2VLForConditionalGeneration",
                args=training_args,
                train_dataset=dataset,
            )

    def test_fully_masked_examples_dropped_after_truncation(self):
        # Example 0's assistant tokens all lie beyond `max_length=3`, so keep_start truncation leaves it fully masked;
        # example 1 keeps a trainable token and survives.
        dataset = Dataset.from_list(
            [
                {"input_ids": [1, 2, 3, 4, 5], "assistant_masks": [0, 0, 0, 1, 1]},
                {"input_ids": [6, 7, 8], "assistant_masks": [1, 1, 1]},
            ]
        )

        training_args = SFTConfig(output_dir=self.tmp_dir, max_length=3, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        assert trainer.train_dataset[:]["labels"] == [[6, 7, 8]]

    @pytest.mark.parametrize("padding_free", [False, True])
    def test_dataset_truncated_to_max_length(self, padding_free):
        """Dataset preparation truncates every example to `max_length`, with or without padding-free."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, max_length=4, padding_free=padding_free, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        for example in trainer.train_dataset:
            assert len(example["input_ids"]) <= 4
            assert len(example["labels"]) <= 4

    @pytest.mark.parametrize("dataset_text_field", ["text", "my_column"])
    def test_dataset_preparation_adds_eos_to_dataset_text_field(self, dataset_text_field):
        """Dataset preparation must append EOS to the text column named by `dataset_text_field`, not only `"text"`."""
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")
        if dataset_text_field != "text":
            dataset = dataset.rename_column("text", dataset_text_field)

        training_args = SFTConfig(output_dir=self.tmp_dir, dataset_text_field=dataset_text_field, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        eos_token_id = trainer.processing_class.eos_token_id
        for example in trainer.train_dataset:
            assert example["input_ids"][-1] == eos_token_id
            assert example["labels"][-1] == eos_token_id  # EOS is trained on

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
            pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", id="gemma2"),
        ],
    )
    def test_dataset_preparation_adds_single_bos(self, model_id):
        """Raw text gets the BOS token from the tokenizer, and text rendered with the chat template, which already starts
        with it, does not get a second one."""
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        raw_dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")
        conversations = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        rendered_dataset = conversations.map(
            lambda example: {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)},
            remove_columns="messages",
        )

        for dataset in (raw_dataset, rendered_dataset):
            training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
            trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)
            for example in trainer.train_dataset:
                assert example["input_ids"][0] == tokenizer.bos_token_id
                assert example["input_ids"][1] != tokenizer.bos_token_id

    @pytest.mark.parametrize("config_name", ["standard_prompt_completion", "conversational_prompt_completion"])
    def test_dataset_preparation_builds_labels_for_completion_only(self, config_name):
        """Dataset preparation must bake the completion mask into a labels column when completion_only_loss
        resolves to True (the default for prompt-completion datasets)."""
        dataset = load_dataset("trl-internal-testing/zen", config_name, split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        assert "labels" in trainer.train_dataset.column_names
        for example in trainer.train_dataset:
            labels, input_ids = example["labels"], example["input_ids"]
            assert len(labels) == len(input_ids)
            # Labels are input_ids with prompt tokens masked to -100.
            assert all(label == -100 or label == token_id for label, token_id in zip(labels, input_ids, strict=True))
            assert any(label != -100 for label in labels)  # completion tokens contribute to the loss
            assert any(label == -100 for label in labels)  # prompt tokens are masked

    def test_dataset_preparation_respects_existing_labels(self):
        """A user-provided labels column must be taken as is, even when mask columns are also present."""
        dataset = Dataset.from_list(
            [
                {"input_ids": [1, 2, 3, 4], "labels": [1, -100, 3, -100], "assistant_masks": [1, 1, 1, 1]},
                {"input_ids": [5, 6], "labels": [-100, 6], "assistant_masks": [1, 1]},
            ]
        )

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        assert trainer.train_dataset[:]["labels"] == [[1, -100, 3, -100], [-100, 6]]

    def test_dataset_preparation_builds_labels_for_pretokenized_with_masks(self):
        """Pre-tokenized datasets that carry mask columns but no labels must get labels built at preparation."""
        dataset = Dataset.from_list(
            [
                {"input_ids": [1, 2, 3, 4], "assistant_masks": [0, 0, 1, 1]},
                {"input_ids": [5, 6, 7], "assistant_masks": [0, 1, 0]},
            ]
        )

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        assert trainer.train_dataset[:]["labels"] == [[-100, -100, 3, 4], [-100, 6, -100]]

    def test_packing_carries_labels(self):
        """With packing enabled, the labels column must be packed alongside input_ids (replacing the masks)."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, packing=True, max_length=256, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        column_names = trainer.train_dataset.column_names
        assert "labels" in column_names
        assert "completion_mask" not in column_names
        for example in trainer.train_dataset:
            assert len(example["labels"]) == len(example["input_ids"])
        # The packed dataset must still contain trainable (non -100) labels
        assert any(label != -100 for example in trainer.train_dataset for label in example["labels"])

    def test_skip_prepare_dataset_with_masks_but_no_labels_raises(self):
        """With `skip_prepare_dataset=True`, labels are not built at preparation time and the collator doesn't
        consume the mask columns; such datasets must be rejected instead of silently training on the full sequence."""
        dataset = Dataset.from_list([{"input_ids": [1, 2, 3, 4], "assistant_masks": [0, 0, 1, 1]} for _ in range(2)])

        training_args = SFTConfig(
            output_dir=self.tmp_dir, dataset_kwargs={"skip_prepare_dataset": True}, report_to="none"
        )
        with pytest.raises(ValueError, match="Add a `'labels'` column"):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
            )

    def test_train_completion_only(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, completion_only_loss=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_completion_only_harmony(self):
        dataset = load_dataset("trl-internal-testing/harmony", "prompt_completion", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, completion_only_loss=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-GptOssForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_assistant_only_and_completion_only(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_prompt_completion", split="train")

        # To test this case, we need to add user messages in the completion (they'll be masked in the loss)
        def add_to_completion(example):
            example["completion"].append(example["prompt"][0])
            example["completion"].append(example["completion"][0])
            return example

        dataset = dataset.map(add_to_completion)

        training_args = SFTConfig(
            output_dir=self.tmp_dir, assistant_only_loss=True, completion_only_loss=True, report_to="none"
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_assistant_only_iterable_dataset(self):
        dataset = load_dataset(
            "trl-internal-testing/zen", "conversational_language_modeling", split="train", streaming=True
        )

        training_args = SFTConfig(output_dir=self.tmp_dir, assistant_only_loss=True, max_steps=3, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3ForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_set_chat_template_from_model(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, chat_template_path="Qwen/Qwen3-4B", report_to="none")
        # trl-internal-testing/tiny-GPTNeoXForCausalLM doesn't have a chat template set by default
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-GPTNeoXForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_with_set_chat_template_from_path(self, lazy_shared_datadir):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            chat_template_path=str(lazy_shared_datadir / "template.jinja"),
            report_to="none",
        )
        # trl-internal-testing/tiny-GPTNeoXForCausalLM doesn't have a chat template set by default
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-GPTNeoXForCausalLM", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

        # Check that the template saved in the output directory is the same as the one used for training
        template_path = pathlib.Path(self.tmp_dir) / "checkpoint-9" / "chat_template.jinja"
        assert template_path.exists(), f"Chat template not found at {template_path}"

        with open(template_path, encoding="utf-8") as f:
            template_content = f.read()
        with open(training_args.chat_template_path, encoding="utf-8") as f:
            original_template_content = f.read()
        assert template_content == original_template_content, "Chat template content does not match the original"

    def test_train_toolcall_data(self):
        dataset = load_dataset("trl-internal-testing/toolcall", "language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # toolcall sequences are longer than standard data, reduce batch size to avoid OOM
            max_length=512,  # toolcall sequences are longer than standard data, limit length to avoid OOM
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_toolcall_data_as_json(self):
        # Tabular backends (Arrow/Parquet) can insert `None` for missing keys in nested structures.
        # If `tools` is stored as a list of dicts and examples use different dict schemas, nulls may
        # be introduced and break tool processing. This test ensures we also support `tools` provided
        # as a list of dicts.
        dataset = load_dataset("trl-internal-testing/toolcall", "language_modeling", split="train")

        def convert_to_json(example):
            return {"tools": json.loads(example["tools"])}

        dataset = dataset.map(convert_to_json)

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # toolcall sequences are longer than standard data, reduce batch size to avoid OOM
            max_length=512,  # toolcall sequences are longer than standard data, limit length to avoid OOM
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_tokenize_empty_tools(self):
        # Llama 3 templates render tool boilerplate for `tools=[]`, so an empty tool list must tokenize like no tools
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        dataset = dataset.add_column("tools", [[]] * len(dataset))

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-LlamaForCausalLM-3.2", args=training_args, train_dataset=dataset
        )

        for processed in trainer.train_dataset:
            assert "Environment: ipython" not in trainer.processing_class.decode(processed["input_ids"])

    def test_train_with_eval(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(output_dir=self.tmp_dir, eval_strategy="steps", eval_steps=3, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )

        trainer.train()

        assert trainer.state.log_history[0]["eval_loss"] is not None

    @pytest.mark.parametrize(
        "eval_dataset_type",
        [
            "dataset",
            "iterable_dataset",
            "dataset_dict",
            "iterable_dataset_dict",
            "dict_of_dataset",
            "dict_of_iterable_dataset",
        ],
    )
    def test_evaluate_with_eval_dataset(self, eval_dataset_type):
        # `evaluate` accepts a raw (unprepared) dataset passed directly, not only a preprocessed `eval_dataset` set
        # at init. See https://github.com/huggingface/trl/issues/6115.
        train_dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        streaming = "iterable" in eval_dataset_type
        eval_split = load_dataset(
            "trl-internal-testing/zen", "conversational_language_modeling", split="test", streaming=streaming
        )
        if eval_dataset_type in ("dataset", "iterable_dataset"):
            eval_dataset = eval_split
        elif eval_dataset_type in ("dataset_dict", "iterable_dataset_dict"):
            dataset_dict_cls = IterableDatasetDict if streaming else DatasetDict
            eval_dataset = dataset_dict_cls({"data1": eval_split, "data2": eval_split})
        else:  # "dict_of_dataset" or "dict_of_iterable_dataset"
            eval_dataset = {"data1": eval_split, "data2": eval_split}

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=train_dataset
        )

        metrics = trainer.evaluate(eval_dataset=eval_dataset)
        if eval_dataset_type in ("dataset", "iterable_dataset"):
            assert metrics["eval_loss"] is not None
        else:
            assert metrics["eval_data1_loss"] is not None
            assert metrics["eval_data2_loss"] is not None
            # Each dataset's trainer metrics keep its name, see https://github.com/huggingface/trl/issues/8307
            assert "eval_data1_entropy" in metrics
            assert "eval_data2_entropy" in metrics

    def test_evaluate_dict_with_packing(self):
        # Each split of a dict passed to `evaluate` is prepared once: preparing a packed split again would re-pack it
        # and merge the boundaries between its sequences, changing the loss.
        train_dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, packing=True, max_length=128, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=train_dataset
        )

        metrics = trainer.evaluate(eval_dataset=train_dataset)
        dict_metrics = trainer.evaluate(eval_dataset={"data1": train_dataset})
        assert dict_metrics["eval_data1_loss"] == metrics["eval_loss"]

    def test_train_with_metric_for_best_model(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            eval_strategy="steps",
            eval_steps=3,
            # It's important to use a key that SFTTrainer adds itself (not one from the base Trainer), since the bug is
            # that trainer-specific metrics don't reach the dict returned by `evaluate()`.
            metric_for_best_model="eval_mean_token_accuracy",
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
        )

        trainer.train()

    def test_train_with_multiple_eval_dataset(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        training_args = SFTConfig(output_dir=self.tmp_dir, eval_strategy="steps", eval_steps=3, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset={"data1": dataset["test"], "data2": dataset["test"]},
        )
        trainer.train()

        assert trainer.state.log_history[-3]["eval_data1_loss"] is not None
        assert trainer.state.log_history[-2]["eval_data2_loss"] is not None

    @pytest.mark.parametrize("train_dataset_type", ["dataset", "iterable_dataset", "none", "unsupported_dataset_dict"])
    def test_init_with_train_dataset(self, train_dataset_type):
        streaming = "iterable" in train_dataset_type
        if train_dataset_type == "none":
            train_dataset = None
        else:
            train_dataset = load_dataset(
                "trl-internal-testing/zen", "conversational_language_modeling", split="train", streaming=streaming
            )
            if train_dataset_type == "unsupported_dataset_dict":
                # `DatasetDict` is representative of any unsupported type here; not exhaustive
                train_dataset = DatasetDict({"train": train_dataset})

        # Iterable (streaming) datasets have no length, so `max_steps` is required.
        training_args = SFTConfig(output_dir=self.tmp_dir, max_steps=3 if streaming else -1, report_to="none")

        if train_dataset_type == "none":
            with pytest.raises(ValueError, match="`train_dataset` is required"):
                SFTTrainer(
                    model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                    args=training_args,
                    train_dataset=train_dataset,
                )
        elif train_dataset_type == "unsupported_dataset_dict":
            with pytest.raises(TypeError, match="`train_dataset` must be a `Dataset` or `IterableDataset`"):
                SFTTrainer(
                    model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                    args=training_args,
                    train_dataset=train_dataset,
                )
        else:
            trainer = SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=train_dataset
            )
            assert "input_ids" in next(iter(trainer.train_dataset))

    @pytest.mark.parametrize(
        "eval_dataset_type",
        [
            "dataset",
            "iterable_dataset",
            "dataset_dict",
            "iterable_dataset_dict",
            "dict_of_dataset",
            "dict_of_iterable_dataset",
            "none",
        ],
    )
    def test_init_with_eval_dataset(self, eval_dataset_type):
        train_dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        if eval_dataset_type == "none":
            eval_dataset = None
        else:
            streaming = "iterable" in eval_dataset_type
            eval_split = load_dataset(
                "trl-internal-testing/zen", "conversational_language_modeling", split="test", streaming=streaming
            )
            if eval_dataset_type in ("dataset", "iterable_dataset"):
                eval_dataset = eval_split
            elif eval_dataset_type in ("dataset_dict", "iterable_dataset_dict"):
                dataset_dict_cls = IterableDatasetDict if streaming else DatasetDict
                eval_dataset = dataset_dict_cls({"data1": eval_split, "data2": eval_split})
            else:  # "dict_of_dataset" or "dict_of_iterable_dataset"
                eval_dataset = {"data1": eval_split, "data2": eval_split}

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )

        if eval_dataset_type == "none":
            assert trainer.eval_dataset is None
        elif isinstance(trainer.eval_dataset, dict):
            assert set(trainer.eval_dataset.keys()) == {"data1", "data2"}
            # Each split was tokenized independently.
            assert "input_ids" in next(iter(trainer.eval_dataset["data1"]))
            assert "input_ids" in next(iter(trainer.eval_dataset["data2"]))
        else:
            assert "input_ids" in next(iter(trainer.eval_dataset))

    def test_train_with_compute_metrics(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling")

        def dummy_compute_metrics(eval_pred):
            # The logits are the full-vocabulary logits, as before the fused LM head
            assert eval_pred.predictions.shape[-1] == trainer.model.config.vocab_size
            return {"my_metric": 0.123}

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            eval_strategy="steps",
            eval_steps=3,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset["train"],
            eval_dataset=dataset["test"],
            compute_metrics=dummy_compute_metrics,
        )

        with pytest.warns(FutureWarning, match="`return_outputs=True`"):
            trainer.train()

        assert trainer.state.log_history[-2]["eval_my_metric"] == 0.123

    def test_train_with_compute_loss_func(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        vocab_sizes = []

        def compute_loss_func(outputs, labels, num_items_in_batch=None):
            # The outputs are the model's own, with the full logits, as before the fused LM head
            vocab_sizes.append(outputs.logits.shape[-1])
            logits = outputs.logits[:, :-1].flatten(0, 1)
            return torch.nn.functional.cross_entropy(logits, labels[:, 1:].flatten(), ignore_index=-100)

        training_args = SFTConfig(output_dir=self.tmp_dir, max_steps=2, logging_steps=1, report_to="none")
        with pytest.warns(FutureWarning, match="`compute_loss_func` is deprecated"):
            trainer = SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                args=training_args,
                train_dataset=dataset,
                compute_loss_func=compute_loss_func,
            )
        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert vocab_sizes and all(v == trainer.model.config.vocab_size for v in vocab_sizes)
        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[-2]["mean_token_accuracy"] is not None
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_predict_returns_logits(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="test")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        with pytest.warns(FutureWarning, match="`return_outputs=True`"):
            predictions = trainer.predict(trainer.train_dataset)

        assert predictions.predictions.shape[-1] == trainer.model.config.vocab_size

    def test_chunked_nll_is_deprecated_alias_of_nll(self):
        with pytest.warns(FutureWarning, match="`loss_type='chunked_nll'` is deprecated"):
            training_args = SFTConfig(output_dir=self.tmp_dir, loss_type="chunked_nll", report_to="none")
        assert training_args.loss_type == "nll"

    def test_label_smoothing(self):
        # Label smoothing goes through `Trainer`'s label smoother, on the full logits
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, label_smoothing_factor=0.1, report_to="none")
        with pytest.warns(FutureWarning, match="`label_smoothing_factor` is deprecated"):
            trainer = SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
            )
        trainer.model.eval()  # no dropout, so the two forward passes match
        batch = trainer.data_collator([trainer.train_dataset[i] for i in range(4)])
        inputs = {k: v.to(trainer.model.device) for k, v in batch.items()}

        loss = trainer.compute_loss(trainer.model, inputs)

        expected = LabelSmoother(epsilon=0.1)(trainer.model(**inputs), inputs["labels"], shift_labels=True)
        torch.testing.assert_close(loss, expected)

    # In practice, this test is the same as `test_train`, since gradient checkpointing is enabled by default in
    # `SFTTrainer`. We keep it as a regression guard: the assert fails if the default ever changes.
    def test_train_with_gradient_checkpointing(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        assert training_args.gradient_checkpointing
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "gradient_checkpointing_kwargs",
        [
            {"use_reentrant": True},
            {"use_reentrant": False},
            {"selective": True},
            {"selective": False},
            pytest.param(
                {"selective": True, "offload": True},
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="Checkpoint offloading was introduced in transformers-5.17.0",
                ),
            ),
        ],
    )
    def test_train_with_gradient_checkpointing_kwargs(self, gradient_checkpointing_kwargs):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8134)
        if Version(transformers.__version__) >= Version("5.23.0"):
            checkpointing_args = {
                "activation_checkpointing": True,
                "activation_checkpointing_kwargs": gradient_checkpointing_kwargs,
            }
        else:
            checkpointing_args = {
                "gradient_checkpointing": True,
                "gradient_checkpointing_kwargs": gradient_checkpointing_kwargs,
            }
        training_args = SFTConfig(output_dir=self.tmp_dir, **checkpointing_args, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_torch_accelerator
    def test_train_with_fp16(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, fp16=True, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize("selective", [False, True])
    @require_torch_accelerator
    def test_train_with_activation_offloading(self, selective):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        # transformers 5.23 renamed `gradient_checkpointing*` to `activation_checkpointing*` (see #8134)
        if Version(transformers.__version__) >= Version("5.23.0"):
            checkpointing_args = {"activation_checkpointing_kwargs": {"selective": selective}}
        else:
            checkpointing_args = {"gradient_checkpointing_kwargs": {"selective": selective}}
        training_args = SFTConfig(
            output_dir=self.tmp_dir, activation_offloading=True, **checkpointing_args, report_to="none"
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_tag_added(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            train_dataset=dataset,
        )

        for tag in ["sft", "trl"]:
            assert tag in trainer.model.model_tags

    @require_peft
    def test_tag_added_peft(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            train_dataset=dataset,
            peft_config=LoraConfig(),
        )

        for tag in ["sft", "trl"]:
            assert tag in trainer.model.model_tags

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                id="glm5.3-flash",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.18.0"),
                        reason="The tiny GLM-5.3-Flash model's indexed_attention layer type needs transformers-5.18.0",
                    ),
                    pytest.mark.xfail(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="transformers < 5.24 cannot train the dequantized FP8 checkpoint "
                        "(huggingface/transformers#50595, huggingface/transformers#50271)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.23.0"),
                        reason="Inkling 2 models were introduced in transformers-5.23.0",
                    ),
                    pytest.mark.xfail(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="transformers < 5.24 loads the dequantized FP8 checkpoint in mixed dtypes "
                        "(huggingface/transformers#50595, huggingface/transformers#50975)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.24.0"),
                    reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2.5-VL requires transformers>=5.0.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
            pytest.param(
                "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
                id="mistral3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                id="mistral-large4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.22.0"),
                    reason="Mistral Large 4 was introduced in transformers-5.22.0",
                ),
            ),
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
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("4.57.0"),
                        reason="Qwen3-VL series were introduced in transformers-4.57.0",
                    ),
                ],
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
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.18.0"),
                        reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                    ),
                    pytest.mark.xfail(
                        Version("5.24.0") <= Version(transformers.__version__) < Version("5.28.0")
                        and not Version(transformers.__version__).is_devrelease,
                        raises=TypeError,
                        reason="transformers 5.24 to 5.27 fail the MiniCPM-V 4.7 forward on the router logits of its MoE backbone, "
                        "fixed in huggingface/transformers#51943",
                        strict=True,
                    ),
                ],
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
    @require_vision
    def test_train_vlm(self, model_id):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # LLaVA & LLaVA-Next: vision_feature_layer=-2 leaves the last encoder layer (layers.1) and
            # post_layernorm (pooler-only path) without gradient by design. Assert they stay frozen — if they
            # ever start training, the feature-selection plumbing has likely regressed.
            if model_id in (
                "trl-internal-testing/tiny-LlavaForConditionalGeneration",
                "trl-internal-testing/tiny-LlavaNextForConditionalGeneration",
            ) and ("encoder.layers.1" in n or "post_layernorm" in n):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Muse Spark Open: no dataset here feeds `audio_tower`, so it gets no gradient. Assert it stays frozen.
            elif model_id == "trl-internal-testing/tiny-MuseSparkForConditionalGeneration" and "audio_tower" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Qwen4-Exp, Qwen4, Mistral Large 4 and GLM-5.3-Flash: the sparse attention indexer only picks which tokens
            # attention reads, so the loss sends it no gradient. Assert it stays frozen.
            elif (
                model_id
                in (
                    "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                    "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                    "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                    "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                )
                and ".indexer." in n
            ):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Gemma 4 Unified: no dataset here feeds `embed_audio`, so it gets no gradient. Assert it stays frozen.
            elif model_id == "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration" and "embed_audio" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.5.0"),
                        reason="Gemma4 models were introduced in transformers-5.5.0",
                    ),
                    pytest.mark.xfail(
                        Version("5.24.0") <= Version(transformers.__version__) < Version("5.26.0")
                        and not Version(transformers.__version__).is_devrelease,
                        raises=ValueError,
                        reason="transformers 5.24 and 5.25 refuse FlashAttention for Gemma 4 (huggingface/transformers#51558)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Idefics2ForConditionalGeneration",
                id="idefics2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) < Version("5.0.0"),
                    raises=RuntimeError,
                    reason="Idefics2 passes a 4D attention mask to Flash Attention kernels from the Hub, fixed in "
                    "transformers-5.0.0 (huggingface/transformers#43121)",
                    strict=True,
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Idefics3ForConditionalGeneration",
                id="idefics3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) < Version("5.0.0"),
                    raises=RuntimeError,
                    reason="Idefics3 passes a 4D attention mask to Flash Attention kernels from the Hub, fixed in "
                    "transformers-5.0.0 (huggingface/transformers#42149)",
                    strict=True,
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.23.0"),
                        reason="Inkling 2 models were introduced in transformers-5.23.0",
                    ),
                    pytest.mark.xfail(
                        raises=ValueError,
                        reason="Inkling 2 doesn't support Flash Attention yet",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.24.0"),
                        reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                    ),
                    pytest.mark.xfail(
                        raises=ValueError,
                        reason="Inkling 2 Mini doesn't support Flash Attention yet",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.0.0"),
                        reason="LFM2.5-VL requires transformers>=5.0.0",
                    ),
                    # transformers main has the SigLIP2 fix (#8504), but no release has it yet: strict, so a release with the
                    # fix fails loudly
                    pytest.mark.xfail(
                        Version("5.24.0") <= Version(transformers.__version__) < Version("5.25.0")
                        and not Version(transformers.__version__).is_devrelease,
                        reason="transformers 5.24 refuses FlashAttention kernels for the SigLIP2 vision tower (see #8504)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
            pytest.param(
                "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
                id="mistral3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                id="mistral-large4",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.22.0"),
                        reason="Mistral Large 4 was introduced in transformers-5.22.0",
                    ),
                    pytest.mark.xfail(
                        raises=ValueError,
                        reason="Mistral Large 4 doesn't support Flash Attention yet",
                        strict=True,
                    ),
                ],
            ),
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
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.16.0"),
                        reason="Qwen4-Exp models were introduced in transformers-5.16.0",
                    ),
                    pytest.mark.xfail(
                        raises=ValueError,
                        reason="Qwen4-Exp doesn't support FlashAttention yet (huggingface/transformers#51369)",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
                id="minicpm-v4.7",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.18.0"),
                        reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                    ),
                    pytest.mark.xfail(
                        Version("5.24.0") <= Version(transformers.__version__) < Version("5.28.0")
                        and not Version(transformers.__version__).is_devrelease,
                        raises=TypeError,
                        reason="transformers 5.24 to 5.27 fail the MiniCPM-V 4.7 forward on the router logits of its MoE backbone, "
                        "fixed in huggingface/transformers#51943",
                        strict=True,
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                id="qwen4-moe",
                marks=[
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.26.0"),
                        reason="Qwen4 models were introduced in transformers-5.26.0",
                    ),
                    pytest.mark.xfail(
                        raises=ValueError,
                        reason="Qwen4 doesn't support FlashAttention yet (huggingface/transformers#51369)",
                        strict=True,
                    ),
                ],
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
    @require_vision
    @require_kernels
    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    def test_train_vlm_flash_attention(self, model_id):
        # FlashAttention-3 runs on the vision tower too, and needs a head size that is a multiple of 8
        if torch.version.hip:
            attn_implementation = "kernels-community/aiter-flash-attn@v2"
        elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            attn_implementation = "kernels-community/flash-attn4"
        else:
            attn_implementation = "kernels-community/flash-attn3"
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            model_init_kwargs={"attn_implementation": attn_implementation},
            bf16=True,  # FlashAttention only supports bf16 and fp16
            report_to="none",
        )
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # LLaVA & LLaVA-Next: vision_feature_layer=-2 leaves the last encoder layer (layers.1) and
            # post_layernorm (pooler-only path) without gradient by design. Assert they stay frozen — if they
            # ever start training, the feature-selection plumbing has likely regressed.
            if model_id in (
                "trl-internal-testing/tiny-LlavaForConditionalGeneration",
                "trl-internal-testing/tiny-LlavaNextForConditionalGeneration",
            ) and ("encoder.layers.1" in n or "post_layernorm" in n):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Muse Spark Open: no dataset here feeds `audio_tower`, so it gets no gradient. Assert it stays frozen.
            elif model_id == "trl-internal-testing/tiny-MuseSparkForConditionalGeneration" and "audio_tower" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            # Qwen4-Exp, Qwen4 and Mistral Large 4: the sparse attention indexer only picks which tokens attention
            # reads, so the loss sends it no gradient. Assert it stays frozen.
            elif (
                model_id
                in (
                    "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                    "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration",
                    "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                )
                and ".indexer." in n
            ):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
        ],
    )
    @require_vision
    @require_kernels
    @pytest.mark.skipif(
        not is_ampere_or_newer() and torch_device != "xpu" and torch.version.hip is None,
        reason="FlashAttention requires Ampere or newer GPU, XPU, or ROCm",
    )
    def test_train_vlm_flash_attention_image_mask_raises(self, model_id):
        if torch.version.hip:
            attn_implementation = "kernels-community/aiter-flash-attn@v2"
        elif torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 10:
            attn_implementation = "kernels-community/flash-attn4"
        else:
            attn_implementation = "kernels-community/flash-attn3"
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            # On the language model only, which transformers does not check (#8862)
            model_init_kwargs={"attn_implementation": {"text_config": attn_implementation}},
            report_to="none",
        )
        with pytest.raises(ValueError, match="FlashAttention"):
            SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

    @require_vision
    def test_train_vlm_with_set_chat_template_from_model(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            chat_template_path="trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        # The processor renders with the cloned template
        assert trainer.processing_class.chat_template == trainer.processing_class.tokenizer.chat_template

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
        ],
    )
    @pytest.mark.xfail(
        Version(transformers.__version__) < Version("4.57.0"),
        reason="Mixing text-only and image+text examples is only supported in transformers >= 4.57.0",
        strict=True,
    )
    @require_vision
    def test_train_vlm_multi_image(self, model_id):
        dataset = load_dataset(
            "trl-internal-testing/zen-multi-image", "conversational_prompt_completion", split="train"
        )

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,  # so that batches mix text-only and image+text examples
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
        )
        # Some samples have no image: their batches leave the vision tower without gradients
        assert trainer.args.ddp_find_unused_parameters

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
            # Special case for Gemma, as it uses token_type_ids, and we need to ensure they are properly in the collator:
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
                id="gemma4-26b-a4b",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
                id="gemma4-unified",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
                id="inkling2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="Inkling 2 models were introduced in transformers-5.23.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration",
                id="inkling2-loop",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.24.0"),
                    reason="Inkling 2 Mini models were introduced in transformers-5.24.0",
                ),
            ),
        ],
    )
    @require_vision
    def test_train_vlm_prompt_completion(self, model_id):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_completion", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # Gemma 4 Unified: no dataset here feeds `embed_audio`, so it gets no gradient. Assert it stays frozen.
            if model_id == "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration" and "embed_audio" in n:
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_vision
    def test_train_vlm_prompt_completion_pad_to_multiple_of(self):
        # Regression test for #8551: padding to a multiple raised for VLMs, and it is the default on Neuron
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_prompt_completion", split="train")
        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=2,
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            pad_to_multiple_of=128,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )
        batch = trainer.data_collator([dataset[0], dataset[1]])
        assert batch["input_ids"].shape[1] % 128 == 0
        trainer.train()
        assert trainer.state.log_history[-1]["train_loss"] is not None

    @pytest.mark.parametrize(
        "dataset_config", ["conversational_language_modeling", "conversational_prompt_completion"]
    )
    @require_vision
    def test_vlm_with_chat_template_kwargs(self, dataset_config):
        dataset = load_dataset("trl-internal-testing/zen-image", dataset_config, split="train")
        dataset = dataset.add_column("chat_template_kwargs", [{"role_capital": True}] * len(dataset))

        processor = AutoProcessor.from_pretrained("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration")
        # A minimal Qwen2.5-VL template, where an additional argument `role_capital` capitalizes the roles
        processor.chat_template = '{%- for message in messages -%}{{- "<|im_start|>" + (message.role.upper() if role_capital else message.role) + "\\n" -}}{%- for content in message.content -%}{%- if content.type == "image" -%}{{- "<|vision_start|><|image_pad|><|vision_end|>" -}}{%- else -%}{{- content.text -}}{%- endif -%}{%- endfor -%}{{- "<|im_end|>\\n" -}}{%- endfor -%}{%- if add_generation_prompt -%}{{- "<|im_start|>" + ("ASSISTANT" if role_capital else "assistant") + "\\n" -}}{%- endif -%}'

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
            processing_class=processor,
        )

        batch = next(iter(trainer.get_train_dataloader()))
        assert "<|im_start|>USER" in processor.decode(batch["input_ids"][0])

    @pytest.mark.parametrize(
        "dataset_config", ["conversational_language_modeling", "conversational_prompt_completion"]
    )
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("4.57.0"),
        reason="Qwen3-VL series were introduced in transformers-4.57.0",
    )
    @require_vision
    def test_vlm_with_tools(self, dataset_config):
        dataset = load_dataset("trl-internal-testing/zen-image", dataset_config, split="train")
        tool = {
            "type": "function",
            "function": {"name": "start_timer", "parameters": {"type": "object", "properties": {}}},
        }
        dataset = dataset.add_column("tools", [json.dumps([tool])] * len(dataset))

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        batch = next(iter(trainer.get_train_dataloader()))
        assert "start_timer" in trainer.processing_class.decode(batch["input_ids"][0])

    @pytest.mark.parametrize("column", ["tools", "chat_template_kwargs"])
    @require_vision
    def test_vlm_raises_when_a_batch_mixes_template_arguments(self, column):
        # The examples of a conversational batch are rendered together, so they must share `tools` and
        # `chat_template_kwargs`
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        tool = {
            "type": "function",
            "function": {"name": "start_timer", "parameters": {"type": "object", "properties": {}}},
        }
        values = {
            "tools": [json.dumps([tool]), json.dumps([])],
            "chat_template_kwargs": [{"enable_thinking": True}, {"enable_thinking": False}],
        }[column]
        dataset = dataset.add_column(column, [values[i % 2] for i in range(len(dataset))])

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=len(dataset),  # a single batch, which mixes both values
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        with pytest.raises(ValueError, match="must have the same `tools` and `chat_template_kwargs`"):
            next(iter(trainer.get_train_dataloader()))

    @require_vision
    def test_vlm_batch_mixes_empty_and_missing_tools(self):
        # An empty tool list and a missing one both render without tools, so a batch can mix them
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        dataset = dataset.add_column("tools", [[json.dumps([]), None][i % 2] for i in range(len(dataset))])

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=len(dataset),  # a single batch, which mixes both values
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        batch = next(iter(trainer.get_train_dataloader()))
        assert "<tools>" not in trainer.processing_class.decode(batch["input_ids"][0])

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
        ],
    )
    @require_peft
    @require_vision
    def test_train_vlm_peft(self, model_id):
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            peft_config=LoraConfig(target_modules=["q_proj", "v_proj"]),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
        ],
    )
    @require_peft
    @require_vision
    def test_train_vlm_peft_model(self, model_id):
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype="float32")
        base_param_names = [f"base_model.model.{n}" for n, _ in model.named_parameters()]
        lora_config = LoraConfig(target_modules=["q_proj", "v_proj"])
        model = get_peft_model(model, lora_config)
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            per_device_train_batch_size=1,  # VLM training is memory intensive, reduce batch size to avoid OOM
            max_length=None,  # for VLMs, truncating can remove image tokens, leading to errors
            report_to="none",
        )
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n in base_param_names:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "base_layer" not in n:  # We expect the peft params to be different (except for the base layer)
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @pytest.mark.parametrize(
        "model_id",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
        ],
    )
    @pytest.mark.parametrize(
        "dataset_config",
        [
            "conversational_language_modeling",
            "conversational_prompt_completion",
            "standard_language_modeling",  # Regression test for #5334
            "standard_prompt_completion",
        ],
    )
    @require_vision
    def test_train_vlm_text_only_data(self, model_id, dataset_config):
        dataset = load_dataset("trl-internal-testing/zen", dataset_config, split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model=model_id,
            args=training_args,
            train_dataset=dataset,
        )

        # The vision tower gets no gradients, so DDP must search for unused parameters
        assert trainer.args.ddp_find_unused_parameters

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n.startswith("model.visual"):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @ignore_warnings(message="You are using packing, but the attention implementation is not.*", category=UserWarning)
    @require_vision
    def test_train_vlm_text_only_data_packing(self):
        # Packing is incompatible with on-the-fly image processing, not with VLMs. A text-only dataset goes through
        # the regular text pipeline, so packing must be available on a VLM checkpoint too. Regression test for #6545.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir,
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            packing=True,
            report_to="none",
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if n.startswith("model.visual"):
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            else:
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_vision
    def test_vision_dataset_with_text_model_raises(self):
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="vision-related.*vision-language model"):
            SFTTrainer(
                model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                args=training_args,
                train_dataset=dataset,
            )

    @require_peft
    def test_prompt_tuning(self):
        """Test that SFT works with Prompt Tuning."""
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            args=training_args,
            train_dataset=dataset,
            peft_config=PromptEncoderConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=8),
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[-1]["mean_token_accuracy"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if "base_model" in n:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "prompt_encoder" in n:  # We expect the peft params to be different
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."
            else:
                raise ValueError(f"Unexpected parameter {n} in model: {trainer.model}")

    def test_quantization_config_with_instantiated_model_raises(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        with pytest.raises(ValueError, match="your model is already instantiated"):
            SFTTrainer(
                model=model,
                args=training_args,
                train_dataset=dataset,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True),
            )

    @pytest.mark.parametrize(
        ("compute_dtype", "adapter_dtype"),
        [
            pytest.param(torch.bfloat16, torch.bfloat16, id="bf16"),
            pytest.param(torch.float16, torch.float32, id="fp16"),
        ],
    )
    @require_peft
    @require_bitsandbytes
    def test_train_peft_and_quantization(self, compute_dtype, adapter_dtype):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(
            output_dir=self.tmp_dir, learning_rate=0.1, fp16=compute_dtype == torch.float16, report_to="none"
        )
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",  # identifier, so that the trainer quantizes it
            args=training_args,
            train_dataset=dataset,
            quantization_config=quantization_config,
            peft_config=LoraConfig(),
        )

        # Check that the trainer applied the quantization config when loading the model
        assert trainer.model.base_model.model.is_loaded_in_4bit

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[-1]["mean_token_accuracy"] is not None

        # Check that the peft params have changed, and that they are in bfloat16 in bf16, as recommended by the QLoRA
        # paper, and in float32 in fp16. The base model params are not checked: bitsandbytes casts the biases of a
        # Linear4bit in-place during the forward pass, so some of them change in a way that is unrelated to training.
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if "lora" in n:  # We expect the peft params to be different
                assert param.dtype == adapter_dtype, f"Parameter {n} is not in {adapter_dtype}."
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    @require_bitsandbytes
    def test_train_peft_dora_and_quantization(self):
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, learning_rate=0.1, report_to="none")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",  # identifier, so that the trainer quantizes it
            args=training_args,
            train_dataset=dataset,
            quantization_config=quantization_config,
            peft_config=LoraConfig(use_dora=True),
        )

        # Check that the trainer applied the quantization config when loading the model
        assert trainer.model.base_model.model.is_loaded_in_4bit

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[-1]["mean_token_accuracy"] is not None

        # Check that the peft params have changed, and that they are cast to bfloat16, as recommended by the QLoRA
        # paper. The base model params are not checked: bitsandbytes casts the biases of a Linear4bit in-place during
        # the forward pass, so some of them change in a way that is unrelated to training.
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            # The DoRA magnitude vector is the exception: it must stay in float32, since its optimizer updates can be
            # smaller than bfloat16 can represent, which would otherwise silently freeze it, see #7268
            if "lora_magnitude_vector" in n:
                assert param.dtype == torch.float32, f"Parameter {n} is not in float32."
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."
            elif "lora" in n:  # We expect the peft params to be different
                assert param.dtype == torch.bfloat16, f"Parameter {n} is not in bfloat16."
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    @require_peft
    def test_prompt_tuning_peft_model(self):
        """Test that SFT works with Prompt Tuning and a pre-converted PeftModel"""
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        model = get_peft_model(model, PromptEncoderConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=8))

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None
        assert trainer.state.log_history[-1]["mean_token_accuracy"] is not None

        # Check that the peft params have changed and the base model params have not changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            if "base_model" in n:  # We expect the base model params to be the same
                torch.testing.assert_close(param, new_param, rtol=0, atol=0, msg=f"Parameter {n} has changed.")
            elif "prompt_encoder" in n:  # We expect the peft params to be different
                assert not torch.equal(param, new_param), f"Parameter {n} has not changed."
            else:
                raise ValueError(f"Unexpected parameter {n} in model: {trainer.model}")

    def test_pad_token_id_synced_with_model_config(self):
        # This model's tokenizer has no pad token, so the trainer falls back to the eos token. The model configs must
        # follow: otherwise `Trainer` realigns them at train time and reports it as a change the user did not make.
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-MistralForCausalLM-0.2", args=training_args, train_dataset=dataset
        )

        pad_token_id = trainer.processing_class.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    @require_vision
    def test_pad_token_id_synced_with_model_config_vision(self):
        # A vision dataset takes the other collator branch, which used to skip the pad token handling entirely.
        dataset = load_dataset("trl-internal-testing/zen-image", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, max_length=None, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration",
            args=training_args,
            train_dataset=dataset,
        )

        pad_token_id = trainer.processing_class.tokenizer.pad_token_id
        assert pad_token_id is not None
        assert trainer.model.config.get_text_config().pad_token_id == pad_token_id
        assert trainer.model.generation_config.pad_token_id == pad_token_id

    @pytest.mark.parametrize(
        "generation_eos_token_id, expected_eos_token_ids",
        [
            ([151645, 151643], [151644, 151645, 151643]),  # a list of ids, as Qwen and Llama ship
            (151645, [151644, 151645]),  # a single id, as Mistral and GPT-2 ship
            (None, [151644, 151645]),  # no id at all: <|im_end|> added (#8564)
            ([151644, 151645], [151644, 151645]),  # a list that already holds the requested token
        ],
    )
    def test_eos_token_id_synced_with_model_config(self, generation_eos_token_id, expected_eos_token_ids):
        # The trainer sets the requested eos token on the tokenizer. The model configs must follow: otherwise
        # `Trainer` realigns them at train time and reports it as a change the user did not make. The generation
        # config holds the eos token as a list, as a single id, or not at all, so cover the three shapes.
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", dtype="float32")
        model.generation_config.eos_token_id = generation_eos_token_id

        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")

        training_args = SFTConfig(output_dir=self.tmp_dir, eos_token="<|im_start|>", report_to="none")
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        eos_token_id = trainer.processing_class.eos_token_id
        assert eos_token_id == 151644  # <|im_start|>
        assert trainer.model.config.eos_token_id == eos_token_id
        # The model's own eos tokens are kept, since any of them halts generation
        assert trainer.model.generation_config.eos_token_id == expected_eos_token_ids

    @pytest.mark.parametrize("dataset_format", ["messages", "from_value"])
    def test_end_of_turn_token_added_to_generation_config(self, dataset_format):
        # The generation config stops only on <eos> (1), not on the template's <end_of_turn> (107) (#8564)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        if dataset_format == "from_value":
            dataset = dataset.map(
                lambda example: {
                    "conversations": [{"from": m["role"], "value": m["content"]} for m in example["messages"]]
                },
                remove_columns="messages",
            )
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(
            model="trl-internal-testing/tiny-GemmaForCausalLM", args=training_args, train_dataset=dataset
        )

        assert trainer.model.generation_config.eos_token_id == [1, 107]

    def test_pretokenized_conversational_data_without_chat_template(self):
        # No chat template, and the pre-tokenized dataset keeps its `messages` column (#8564)
        model_id = "trl-internal-testing/tiny-GPT2LMHeadModel"
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        dataset = dataset.map(lambda example: tokenizer(" ".join(m["content"] for m in example["messages"])))
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer = SFTTrainer(model=model_id, args=training_args, train_dataset=dataset)

        assert trainer.model.generation_config.eos_token_id == tokenizer.eos_token_id

    @pytest.mark.parametrize(
        "trainer_cls, topic",
        [
            (SFTTrainer, "trl/SFTTrainer"),
            # A subclass, like a copy of the trainer's code (e.g., Unsloth's `UnslothSFTTrainer`), keeps its `_name`
            (type("MySFTTrainer", (SFTTrainer,), {}), "trl/SFTTrainer"),
            (type("MySFTTrainer", (SFTTrainer,), {"_name": "My SFT"}), "trl/other"),
        ],
    )
    def test_telemetry_topic(self, trainer_cls, topic, monkeypatch):
        # Telemetry is off in CI, and `send_telemetry` would reach the Hub
        monkeypatch.delenv("CI", raising=False)
        sent = []
        monkeypatch.setattr("trl.trainer.base_trainer.send_telemetry", lambda **kwargs: sent.append(kwargs))
        dataset = load_dataset("trl-internal-testing/zen", "conversational_language_modeling", split="train")
        training_args = SFTConfig(output_dir=self.tmp_dir, report_to="none")
        trainer_cls(model="trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", args=training_args, train_dataset=dataset)

        assert [kwargs["topic"] for kwargs in sent] == [topic]
