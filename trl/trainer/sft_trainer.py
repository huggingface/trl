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

import contextlib
import json
import os
import warnings
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import transformers
from accelerate.logging import get_logger
from accelerate.utils import is_peft_model
from datasets import Dataset, DatasetDict, IterableDataset, IterableDatasetDict
from packaging.version import Version
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollator,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)
from transformers.data.data_collator import DataCollatorMixin
from transformers.trainer_utils import EvalPrediction
from transformers.utils import is_peft_available

from ..chat_template_utils import (
    clone_chat_template,
    get_chat_template_end_of_turn_token_id,
    get_training_chat_template,
    is_chat_template_stop_token_trained,
)
from ..data_utils import (
    _tokenize,
    apply_chat_template,
    common_prefix_length,
    get_dataset_column_names,
    is_conversational,
    is_conversational_from_value,
    maybe_convert_to_chatml,
    pack_dataset,
    prepare_multimodal_messages,
)
from ..models import enable_selective_activation_checkpointing, get_act_offloading_ctx_manager
from .base_trainer import _BaseTrainer
from .sft_config import SFTConfig
from .utils import (
    add_fused_lm_head,
    create_model_from_path,
    flush_left,
    get_config_model_id,
    global_then_local_main_first,
    model_accepts_images,
    pad,
)


# peft<0.22 remaps MoE LoRA `target_modules` only for Mixtral and models mapped to it or to Qwen2-MoE (#8427)
if Version(transformers.__version__) >= Version("5.0.0"):
    from transformers.conversion_mapping import _MODEL_TO_CONVERSION_PATTERN

if is_peft_available():
    import peft
    from peft import LoraConfig, PeftConfig, PeftModel, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer


logger = get_logger(__name__)


@dataclass
class DataCollatorForLanguageModeling(DataCollatorMixin):
    """
    Data collator used for language modeling data. Inputs are dynamically padded to the maximum length of a batch.

    This collator expects each example in the input list to be a dictionary containing at least the `"input_ids"` key.
    If the input contains `"labels"`, they are used as is (padded like the input IDs); otherwise the labels default to
    the input IDs. Tokens that shouldn't contribute to the loss are expected to be already set to `-100` in the labels;
    the [`SFTTrainer`] takes care of this during dataset preparation. The collator returns a dictionary containing the
    following keys:
    - `"input_ids"`: Tensor of input IDs, padded to the maximum length of the batch.
    - `"labels"`: Tensor of labels, padded with `-100` to the maximum length of the batch. If `padding_free` is set
    to `False` and the examples are not packed, the following key is also returned:
    - `"attention_mask"`: Tensor of attention masks, padded to the maximum length of the batch.
    If `padding_free` is set to `True` or the examples are packed (they have a `"seq_lengths"` key, as produced by BFD
    packing), the following keys are returned instead:
    - `"position_ids"`: Tensor of position IDs, restarting at each sequence, padded to the maximum length of the batch.
    - `"cu_seq_lens_q"`, `"cu_seq_lens_k"`: Cumulative sequence lengths over the flattened rows, padded with empty
      sequences to a multiple of 16.
    - `"max_length_q"`, `"max_length_k"`: Length of the longest sequence.
    - `"seq_idx"`: Tensor of the sequence index of each token.

    Args:
        pad_token_id (`int`):
            Token ID to use for padding.
        padding_free (`bool`, *optional*, defaults to `False`):
            If set to `True`, the sequences will be flattened into a single sequence, and the position IDs will be
            generated accordingly and returned instead of the attention mask. Packed examples get position IDs instead
            of the attention mask either way, but stay as rows unless this is set.
        return_position_ids (`bool`, *optional*, defaults to `False`):
            If set to `True`, position IDs are returned alongside the attention mask in the padded (non-padding-free)
            mode. Required by sequence parallelism (Ulysses/ALST), which shards batches along the sequence dimension
            and needs each token's global position.
        pad_to_multiple_of (`int`, *optional*):
            If set, the sequences will be padded to a multiple of this value.
        return_tensors (`str`, *optional*, defaults to `"pt"`):
            Type of Tensor to return. Only `"pt"` is currently supported.

    Examples:
    ```python
    >>> from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

    >>> collator = DataCollatorForLanguageModeling(pad_token_id=0)
    >>> examples = [{"input_ids": [1, 2, 3]}, {"input_ids": [4, 5]}]
    >>> collator(examples)
    {'input_ids': tensor([[  1,  2,  3],
                          [  4,  5,  0]]),
     'attention_mask': tensor([[  1,  1,  1],
                               [  1,  1,  0]]),
     'labels': tensor([[   1,    2,    3],
                       [   4,    5, -100]])}

    >>> # With prebuilt labels
    >>> examples = [
    ...     {"input_ids": [1, 2, 3], "labels": [-100, 2, 3]},
    ...     {"input_ids": [4, 5], "labels": [-100, 5]},
    ... ]
    >>> collator(examples)
    {'input_ids': tensor([[  1,  2,  3],
                          [  4,  5,  0]]),
     'attention_mask': tensor([[  1,  1,  1],
                               [  1,  1,  0]]),
     'labels': tensor([[-100,    2,    3],
                       [-100,    5, -100]])}

    >>> # With padding_free
    >>> collator = DataCollatorForLanguageModeling(pad_token_id=0, padding_free=True)
    >>> collator(examples)
    {'input_ids': tensor([[ 1, 2, 3, 4, 5]]),
     'position_ids': tensor([[0, 1, 2, 0, 1]]),
     'labels': tensor([[-100, 2, 3, -100, 5]]),
     'cu_seq_lens_q': tensor([0, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5], dtype=torch.int32),
     'cu_seq_lens_k': tensor([0, 3, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5], dtype=torch.int32),
     'max_length_q': 3,
     'max_length_k': 3,
     'seq_idx': tensor([[0, 0, 0, 1, 1]], dtype=torch.int32)}
    ```
    """

    pad_token_id: int
    padding_free: bool = False
    return_position_ids: bool = False
    pad_to_multiple_of: int | None = None
    return_tensors: str = "pt"

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        input_ids = [example["input_ids"] for example in examples]
        batch_seq_lengths = [example["seq_lengths"] for example in examples] if "seq_lengths" in examples[0] else None
        labels = [example.get("labels", example["input_ids"]) for example in examples]

        # Convert to tensor
        input_ids = [torch.tensor(ids) for ids in input_ids]
        labels = [torch.tensor(lbl) for lbl in labels]

        # Packed examples hold several sequences per row. Like padding-free batches, they get per-sequence position IDs
        # and sequence boundaries instead of an attention mask, which would let the sequences of a row see each other
        per_sequence = self.padding_free or batch_seq_lengths is not None
        if per_sequence or self.return_position_ids:
            if batch_seq_lengths is not None:
                position_ids = self.get_position_ids_from_packed_seq_lengths(batch_seq_lengths)
            else:
                position_ids = [torch.arange(len(ids)) for ids in input_ids]
        if not per_sequence:
            attention_mask = [torch.ones_like(ids) for ids in input_ids]

        # If padding_free, flatten everything into a single sequence
        output = {}
        if self.padding_free:
            input_ids = [torch.cat(input_ids, dim=0)]
            labels = [torch.cat(labels, dim=0)]
            position_ids = [torch.cat(position_ids, dim=0)]

        # Pad
        output["input_ids"] = pad(
            input_ids,
            padding_value=self.pad_token_id,
            padding_side="right",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
        output["labels"] = pad(
            labels, padding_value=-100, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
        )
        if per_sequence:
            output["position_ids"] = pad(
                position_ids, padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
            )
            # The padding of each row is one sequence, not one per padding token
            for row, ids in zip(output["position_ids"], position_ids, strict=True):
                row[len(ids) :] = torch.arange(row.numel() - len(ids))
            output["labels"][output["position_ids"] == 0] = -100
            # Sequence boundaries for the varlen kernels (FlashAttention, linear attention), indexing the flattened
            # rows. Computed here, on CPU, since the model would otherwise derive them from `position_ids` with
            # device-to-host syncs in every layer.
            seq_starts = (output["position_ids"].flatten() == 0).nonzero().flatten()
            cu_seq_lens = torch.cat([seq_starts, torch.tensor([output["position_ids"].numel()])]).to(torch.int32)
            # Rounded up to a multiple of 16 with empty sequences, so that a compiled model only sees a few shapes
            cu_seq_lens = torch.cat([cu_seq_lens, cu_seq_lens[-1:].repeat(-cu_seq_lens.numel() % 16)])
            output["cu_seq_lens_q"] = output["cu_seq_lens_k"] = cu_seq_lens
            output["max_length_q"] = output["max_length_k"] = int(cu_seq_lens.diff().max())
            # Sequence index of each token, for the short convolutions of linear-attention layers
            output["seq_idx"] = torch.repeat_interleave(
                torch.arange(cu_seq_lens.numel() - 1, dtype=torch.int32), cu_seq_lens.diff()
            ).view_as(output["position_ids"])
        else:
            if self.return_position_ids:
                output["position_ids"] = pad(
                    position_ids, padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
                )
            output["attention_mask"] = pad(
                attention_mask, padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
            )
        return output

    @staticmethod
    def get_position_ids_from_packed_seq_lengths(batch_seq_lengths: list[list[int]]) -> list[torch.Tensor]:
        """
        Get position IDs for packed sequences.

        Args:
            batch_seq_lengths (`list[list[int]]`):
                A list of lists containing the lengths of each individual document in the packed batch.

        Returns:
            `list[torch.Tensor]`:
                A list of tensors containing the position IDs for each packed sequence.
        """
        # Get lengths per row
        example_lengths = [sum(seq_lengths) for seq_lengths in batch_seq_lengths]
        # Flat list of lengths
        batch_seq_lengths = torch.tensor(
            [seq_length for seq_lengths in batch_seq_lengths for seq_length in seq_lengths]
        )
        position_ids = torch.ones(sum(example_lengths), dtype=batch_seq_lengths.dtype)
        position_ids[0] = 0
        # Reset position ids to 0 at the start of each sequence
        position_ids[batch_seq_lengths[:-1].cumsum(0)] = -(batch_seq_lengths[:-1] - 1)
        position_ids = position_ids.cumsum(0)
        # Split back into one tensor per example
        return list(position_ids.split(example_lengths))


@dataclass
class DataCollatorForVisionLanguageModeling(DataCollatorMixin):
    """
    Data collator for vision-language modeling tasks.

    Unlike text-only datasets, where the collator typically receives pre-tokenized inputs ready for batching,
    vision-language data processing involves converting images into pixel values. This conversion is disk-intensive,
    making upfront preprocessing of the entire dataset impractical. Therefore, this collator performs tokenization and
    image processing on-the-fly to efficiently prepare batches.

    Each input example should be a dictionary containing at least:
    - An `"images"` key holding a list of images, or an `"image"` key holding a single image.
    - [language modeling](#language-modeling) type: either a `"messages"` key for conversational inputs or a `"text"`
      key for standard text inputs.
    - [prompt-completion](#prompt-completion) type: keys `"prompt"` and `"completion"` for the prompt and completion.

    The collator outputs a dictionary including:
    - `"input_ids"`: Tensor of token IDs.
    - `"attention_mask"`: Tensor indicating attention mask. Returned unless `padding_free` is set to `True`.
    - `"pixel_values"`: Tensor representing image pixel values.
    - `"labels"`: Tensor for training labels.
    If `padding_free` is set to `True`, the following keys are returned instead of `"attention_mask"`:
    - `"position_ids"`: Tensor of position IDs, restarting at each sequence.
    - `"cu_seq_lens_q"`, `"cu_seq_lens_k"`: Cumulative sequence lengths over the flattened rows, padded with empty
      sequences to a multiple of 16.
    - `"max_length_q"`, `"max_length_k"`: Length of the longest sequence.
    - `"seq_idx"`: Tensor of the sequence index of each token.

    Additional keys may be present depending on the processor, such as `"image_grid_thw"` or `"image_position_ids"`.

    Args:
        processor ([`~transformers.ProcessorMixin`]):
            The processor used to tokenize text and process images. It must be a subclass of
            [`~transformers.ProcessorMixin`] and include a `tokenizer` with a defined `pad_token_id`.
        max_length (`int`, *optional*):
            Maximum sequence length. Sequences longer than `max_length` are truncated to `max_length`. If `None`, no
            truncation is applied.
        completion_only_loss (`bool`, *optional*, defaults to `False`):
            Whether to compute loss only on the completion part of the sequence. When `True`, the labels for the prompt
            part are set to -100. It requires the dataset type to be prompt-completion.
        pad_to_multiple_of (`int`, *optional*):
            If set, the sequences will be padded to a multiple of this value.
        dataset_text_field (`str`, *optional*, defaults to `"text"`):
            Name of the column that contains text data in the dataset. This parameter is only relevant for [standard
            datasets format](dataset_formats#standard).
        assistant_only_loss (`bool`, *optional*, defaults to `False`):
            Whether to compute loss only on the assistant turns. When `True`, the labels for the other tokens are set
            to -100. It requires a conversational language modeling dataset, `transformers>=5.18.0`, and a chat
            template with `{% generation %}` markers.
        chat_template (`str`, *optional*):
            Chat template used to render the messages. Defaults to the one attached to `processor`.
        return_tensors (`str`, *optional*, defaults to `"pt"`):
            Type of Tensor to return. Only `"pt"` is currently supported.
        padding_free (`bool`, *optional*, defaults to `False`):
            If set to `True`, the sequences will be flattened into a single sequence, and the position IDs will be
            generated accordingly and returned instead of the attention mask.

    Example:
    ```python
    >>> from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling
    >>> from transformers import AutoProcessor

    >>> processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    >>> collator = DataCollatorForVisionLanguageModeling(processor)
    >>> examples = [
    ...     {"images": [Image.open("image_0.png")], "messages": [{"role": "user", "content": "What is this?"}]},
    ...     {"images": [Image.open("image_1.png")], "messages": [{"role": "user", "content": "Describe this image."}]},
    ... ]
    >>> collator(examples)
    {'input_ids': tensor([[151644,   8948,    198,   2610,    525,    264,  10950,  17847,     13,  151645,    198,
                           151644,    872,    198, 151652, 151655, 151655, 151655,  151655, 151653,   3838,    374,
                              419,     30, 151645,    198],
                          [151644,   8948,    198,   2610,    525,    264,  10950,  17847,     13,  151645,    198,
                           151644,    872,    198, 151652, 151655, 151655, 151655,  151655, 151653,  74785,    419,
                             2168,     13, 151645,    198]]),
     'attention_mask': tensor([[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                               [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]]),
     'pixel_values': tensor([[-0.9893,  0.1785,  1.5362,  ..., -0.0582,  0.8661, -0.2431],
                             [-0.2302,  0.9522, -1.1061,  ...,  0.0555,  1.3354, -0.6412],
                             [ 1.2150,  0.9084,  0.7041,  ...,  0.2404, -0.8403, -0.5133],
                             ...,
                             [ 0.6895,  0.2807,  0.2515,  ..., -0.2004, -1.2100,  0.0555],
                             [ 0.8209, -0.9748,  1.5654,  ...,  1.6055, -0.4706,  0.5817],
                             [-1.0915,  0.4559,  0.9230,  ...,  0.5106,  0.0982, -0.1720]]),
     'image_grid_thw': tensor([[1, 4, 4],
                               [1, 4, 4]]),
     'labels': tensor([[151644,   8948,    198,   2610,    525,    264,  10950,  17847,     13,  151645,    198,
                        151644,    872,    198, 151652, 151655, 151655, 151655,  151655, 151653,   3838,    374,
                           419,     30, 151645,    198],
                        [151644,   8948,    198,   2610,    525,    264,  10950,  17847,     13,  151645,    198,
                         151644,    872,    198, 151652, 151655, 151655, 151655,  151655, 151653,  74785,    419,
                           2168,     13, 151645,    198]])}
    ```
    """

    processor: ProcessorMixin
    max_length: int | None = None
    completion_only_loss: bool = False  # default not used in practice; SFTTrainer always passes the relevant value
    pad_to_multiple_of: int | None = None
    dataset_text_field: str = "text"
    assistant_only_loss: bool = False
    chat_template: str | None = None
    return_tensors: str = "pt"
    padding_free: bool = False

    def torch_call(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if self.assistant_only_loss and "messages" not in examples[0]:
            raise ValueError(
                "The `assistant_only_loss` argument is only supported for conversational language modeling datasets."
            )
        if "messages" in examples[0] or self.dataset_text_field in examples[0]:
            if self.completion_only_loss:
                raise ValueError(
                    "The `completion_only_loss` argument is not supported for language modeling datasets."
                )
            collate = self._collate_language_modeling
        elif "prompt" in examples[0] and "completion" in examples[0]:
            collate = self._collate_prompt_completion
        else:
            raise KeyError(f"Unexpected input keys in examples: {list(examples[0].keys())}.")

        if not self.padding_free:
            return collate(examples)

        outputs = [collate([example]) for example in examples]
        attention_masks = [output.pop("attention_mask").bool() for output in outputs]
        seq_lengths = [int(mask.sum()) for mask in attention_masks]
        output = {}
        for key in dict.fromkeys(key for sample in outputs for key in sample):
            if key in {"input_ids", "labels", "token_type_ids", "mm_token_type_ids"}:
                output[key] = torch.cat(
                    [sample[key][mask] for sample, mask in zip(outputs, attention_masks, strict=True)]
                ).unsqueeze(0)
            else:
                values = [sample[key] for sample in outputs if key in sample]
                if key == "pixel_attention_mask" or (key == "pixel_values" and values[0].ndim >= 4):
                    # Idefics and Pixtral processors pad the image count or spatial dimensions within a batch.
                    output[key] = pad([row for value in values for row in value], padding_value=0)
                elif isinstance(values[0], torch.Tensor):
                    output[key] = torch.cat(values, dim=0)
                else:
                    output[key] = [item for value in values for item in value]

        # For padding-free, we should NOT create attention_mask as it causes FlashAttention to ignore position_ids and
        # compute wrong cu_seq_lens from the all-1s mask
        output["position_ids"] = torch.cat([torch.arange(length) for length in seq_lengths]).unsqueeze(0)
        total_length = output["position_ids"].numel()
        padding_values = {"input_ids": self.processor.tokenizer.pad_token_id, "labels": -100}
        for key in {"input_ids", "labels", "position_ids", "token_type_ids", "mm_token_type_ids"} & set(output):
            output[key] = pad(
                [output[key][0]],
                padding_value=padding_values.get(key, 0),
                padding_side="right",
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
        # The padding is one sequence, not one per padding token
        output["position_ids"][:, total_length:] = torch.arange(output["position_ids"].numel() - total_length)
        output["labels"][output["position_ids"] == 0] = -100
        # Sequence boundaries for the varlen kernels (FlashAttention, linear attention), indexing the flattened
        # rows. Computed here, on CPU, since the model would otherwise derive them from `position_ids` with
        # device-to-host syncs in every layer.
        seq_starts = (output["position_ids"].flatten() == 0).nonzero().flatten()
        cu_seq_lens = torch.cat([seq_starts, torch.tensor([output["position_ids"].numel()])]).to(torch.int32)
        # Rounded up to a multiple of 16 with empty sequences, so that a compiled model only sees a few shapes
        cu_seq_lens = torch.cat([cu_seq_lens, cu_seq_lens[-1:].repeat(-cu_seq_lens.numel() % 16)])
        output["cu_seq_lens_q"] = output["cu_seq_lens_k"] = cu_seq_lens
        output["max_length_q"] = output["max_length_k"] = int(cu_seq_lens.diff().max())
        # Sequence index of each token, for the short convolutions of linear-attention layers
        output["seq_idx"] = torch.repeat_interleave(
            torch.arange(cu_seq_lens.numel() - 1, dtype=torch.int32), cu_seq_lens.diff()
        ).view_as(output["position_ids"])
        return output

    def _collate_language_modeling(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if "image" in examples[0]:
            for example in examples:
                example["images"] = [example.pop("image")]
        images = [example["images"] for example in examples]
        # Transformers requires at least one image in the batch, otherwise it throws an error
        if all(img_list == [] for img_list in images):
            images = None

        processor_kwargs = {
            "padding": True,
            "padding_side": "right",
            "pad_to_multiple_of": self.pad_to_multiple_of,
            "truncation": self.max_length is not None,
            "max_length": self.max_length,
            "add_special_tokens": False,  # to avoid adding the BOS twice, see https://huggingface.co/blog/qgallouedec/gotchas-in-tokenizer-behavior#7-chat-template-and-tokenization-dont-compose-due-to-special-tokens
        }
        if "messages" in examples[0]:  # conversational case
            messages = [
                prepare_multimodal_messages(example["messages"], images=example["images"]) for example in examples
            ]
            # `apply_chat_template` renders the whole batch with one set of template arguments
            all_tools = [example.get("tools") for example in examples]
            all_tools = [json.loads(tools) if isinstance(tools, str) else tools for tools in all_tools]
            # `or None`: Llama bug: it renders tool boilerplate for tools=[]
            all_tools = [tools or None for tools in all_tools]
            tools = all_tools[0]
            chat_template_kwargs = examples[0].get("chat_template_kwargs", {})
            if any(
                example_tools != tools or example.get("chat_template_kwargs", {}) != chat_template_kwargs
                for example, example_tools in zip(examples, all_tools, strict=True)
            ):
                raise ValueError(
                    "Conversational vision-language examples are rendered together, so all the examples of a batch "
                    "must have the same `tools` and `chat_template_kwargs`."
                )
            # transformers 5.4.0 moved processor kwargs to the `processor_kwargs` argument (transformers#44881)
            if Version(transformers.__version__) >= Version("5.4.0"):
                template_kwargs = {"processor_kwargs": processor_kwargs}
            else:
                template_kwargs = processor_kwargs
            output = self.processor.apply_chat_template(
                messages,
                chat_template=self.chat_template,
                tools=tools,
                tokenize=True,
                return_dict=True,
                return_tensors=self.return_tensors,
                return_assistant_tokens_mask=self.assistant_only_loss,
                **chat_template_kwargs,
                **template_kwargs,
            )
        elif self.dataset_text_field in examples[0]:  # standard case
            texts = [example[self.dataset_text_field] for example in examples]
            output = self.processor(images=images, text=texts, return_tensors=self.return_tensors, **processor_kwargs)
        else:
            raise KeyError(
                "The input examples must contain either `'messages'` for conversational data or `'text'` for standard "
                "data."
            )

        labels = output["input_ids"].clone()
        labels[output["attention_mask"] == 0] = -100
        if self.assistant_only_loss:
            labels[output.pop("assistant_masks") == 0] = -100
        output["labels"] = labels
        return output

    def _collate_prompt_completion(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        if "image" in examples[0]:
            for example in examples:
                example["images"] = [example.pop("image")]
        images = [example["images"] for example in examples]
        # Transformers requires at least one image in the batch, otherwise it throws an error
        if all(img_list == [] for img_list in images):
            images = None
        if is_conversational(examples[0]):  # conversational case
            for example in examples:
                example["prompt"] = prepare_multimodal_messages(example["prompt"], images=example["images"])
                example["completion"] = prepare_multimodal_messages(example["completion"])
            rendered = []
            for example in examples:
                tools = example.get("tools")
                tools = json.loads(tools) if isinstance(tools, str) else tools
                rendered.append(apply_chat_template(example, self.processor, tools=tools))
            examples = rendered

        prompts = [example["prompt"] for example in examples]
        completions = [example["completion"] for example in examples]

        processed_prompts = self.processor(
            images=images,
            text=prompts,
            padding=True,
            padding_side="left",
            return_tensors=self.return_tensors,
            add_special_tokens=False,  # to avoid adding the BOS twice, see https://huggingface.co/blog/qgallouedec/gotchas-in-tokenizer-behavior#7-chat-template-and-tokenization-dont-compose-due-to-special-tokens
        )
        processed_completions = self.processor(
            text=completions,
            padding=True,
            padding_side="right",
            return_tensors=self.return_tensors,
            add_special_tokens=False,  # to avoid adding the BOS twice, see https://huggingface.co/blog/qgallouedec/gotchas-in-tokenizer-behavior#7-chat-template-and-tokenization-dont-compose-due-to-special-tokens
        )

        # Concatenate prompts and completions
        prompt_ids, prompt_mask = processed_prompts["input_ids"], processed_prompts["attention_mask"]
        completion_ids, completion_mask = processed_completions["input_ids"], processed_completions["attention_mask"]
        input_ids = torch.cat((prompt_ids, completion_ids), dim=1)
        attention_mask = torch.cat((prompt_mask, completion_mask), dim=1)
        completion_mask = torch.cat((torch.zeros_like(prompt_mask), completion_mask), dim=1)
        if "token_type_ids" in processed_prompts:  # special case for Gemma
            prompt_token_type_ids = processed_prompts["token_type_ids"]
            completion_token_type_ids = processed_completions["token_type_ids"]
            token_type_ids = torch.cat((prompt_token_type_ids, completion_token_type_ids), dim=1)
        if "mm_token_type_ids" in processed_prompts:  # special case for Qwen2.5-VL
            prompt_mm_token_type_ids = processed_prompts["mm_token_type_ids"]
            mm_token_type_ids = torch.cat((prompt_mm_token_type_ids, torch.zeros_like(completion_ids)), dim=1)

        # Flush left to reduce padding
        if "token_type_ids" in processed_prompts and "mm_token_type_ids" in processed_prompts:
            attention_mask, input_ids, completion_mask, token_type_ids, mm_token_type_ids = flush_left(
                attention_mask, input_ids, completion_mask, token_type_ids, mm_token_type_ids
            )
        elif "token_type_ids" in processed_prompts:
            attention_mask, input_ids, completion_mask, token_type_ids = flush_left(
                attention_mask, input_ids, completion_mask, token_type_ids
            )
        elif "mm_token_type_ids" in processed_prompts:
            attention_mask, input_ids, completion_mask, mm_token_type_ids = flush_left(
                attention_mask, input_ids, completion_mask, mm_token_type_ids
            )
        else:
            attention_mask, input_ids, completion_mask = flush_left(attention_mask, input_ids, completion_mask)

        # Truncate if necessary
        if self.max_length is not None:
            input_ids = input_ids[:, : self.max_length]
            attention_mask = attention_mask[:, : self.max_length]
            completion_mask = completion_mask[:, : self.max_length]
            if "token_type_ids" in processed_prompts:
                token_type_ids = token_type_ids[:, : self.max_length]
            if "mm_token_type_ids" in processed_prompts:
                mm_token_type_ids = mm_token_type_ids[:, : self.max_length]

        # Pad to a multiple of `pad_to_multiple_of` if necessary
        if self.pad_to_multiple_of is not None:
            input_ids = pad(
                list(input_ids),
                padding_value=self.processor.tokenizer.pad_token_id,
                padding_side="right",
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
            attention_mask = pad(
                list(attention_mask), padding_value=0, padding_side="right", pad_to_multiple_of=self.pad_to_multiple_of
            )
            completion_mask = pad(
                list(completion_mask),
                padding_value=0,
                padding_side="right",
                pad_to_multiple_of=self.pad_to_multiple_of,
            )
            if "token_type_ids" in processed_prompts:
                token_type_ids = pad(
                    list(token_type_ids),
                    padding_value=0,
                    padding_side="right",
                    pad_to_multiple_of=self.pad_to_multiple_of,
                )
            if "mm_token_type_ids" in processed_prompts:
                mm_token_type_ids = pad(
                    list(mm_token_type_ids),
                    padding_value=0,
                    padding_side="right",
                    pad_to_multiple_of=self.pad_to_multiple_of,
                )

        # Create labels and mask padding tokens
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        if self.completion_only_loss:
            labels[completion_mask == 0] = -100

        # Build the output dictionary
        output = processed_prompts  # we take processed_prompts because it contains the images
        output["input_ids"] = input_ids
        output["attention_mask"] = attention_mask
        output["labels"] = labels
        if "token_type_ids" in processed_prompts:
            output["token_type_ids"] = token_type_ids
        if "mm_token_type_ids" in processed_prompts:
            output["mm_token_type_ids"] = mm_token_type_ids
        return output


class SFTTrainer(_BaseTrainer):
    """
    Trainer for Supervised Fine-Tuning (SFT) method.

    This class is a wrapper around the [`~transformers.Trainer`] class and inherits all of its attributes and methods.

    Example:

    ```python
    >>> from trl import SFTTrainer
    >>> from datasets import load_dataset

    >>> dataset = load_dataset("roneneldan/TinyStories", split="train[:1%]")

    >>> trainer = SFTTrainer(
    ...     model="Qwen/Qwen2.5-0.5B-Instruct",
    ...     train_dataset=dataset,
    ... )
    >>> trainer.train()
    ```

    Args:
        model (`str` or [`~transformers.PreTrainedModel`] or [`~peft.PeftModel`]):
            Model to be trained. Can be either:

            - A string, being the *model id* of a pretrained model hosted inside a model repo on huggingface.co, or a
              path to a *directory* containing model weights saved using
              [`~transformers.PreTrainedModel.save_pretrained`], e.g., `'./my_model_directory/'`. The model is loaded
              using `<ModelArchitecture>.from_pretrained` (where `<ModelArchitecture>` is derived from the model
              config) with the keyword arguments in `args.model_init_kwargs`. If `dtype` is not specified in
              `args.model_init_kwargs`, it defaults to `float32`. This differs from
              [`~transformers.PreTrainedModel.from_pretrained`], where (since Transformers v5) the dtype is inferred
              from the model config.
            - A [`~transformers.PreTrainedModel`] object. Only causal language models are supported.
            - A [`~peft.PeftModel`] object. Only causal language models are supported.
        args ([`SFTConfig`], *optional*):
            Configuration for this trainer. If `None`, a default configuration is used.
        data_collator ([`~transformers.DataCollator`], *optional*):
            Function to use to form a batch from a list of elements of the processed `train_dataset` or `eval_dataset`.
            Will default to [`~trainer.sft_trainer.DataCollatorForLanguageModeling`], or to
            [`~trainer.sft_trainer.DataCollatorForVisionLanguageModeling`] if the dataset contains images.
        train_dataset ([`~datasets.Dataset`] or [`~datasets.IterableDataset`]):
            Dataset to use for training. This trainer supports both [language modeling](#language-modeling) type and
            [prompt-completion](#prompt-completion) type. The format of the samples can be either:

            - [Standard](dataset_formats#standard): Each sample contains plain text.
            - [Conversational](dataset_formats#conversational): Each sample contains structured messages (e.g., role
              and content).

            The trainer also supports pre-tokenized datasets, recognized by a required `input_ids` column. An optional
            `labels` column (`-100` on tokens excluded from the loss) is used as is if present; otherwise labels are
            built from the optional `assistant_masks` / `completion_mask` columns (which are folded in then dropped,
            `completion_mask` only when `completion_only_loss=True`), or default to a copy of `input_ids`. Sequences
            are truncated to `max_length` during preparation. With `skip_prepare_dataset=True`, preparation is skipped
            and the collator is expected to handle the dataset as is.

            When `train_dataset` is an [`~datasets.IterableDataset`] (e.g., a streaming dataset), `max_steps` must be
            set in the training arguments, since its length cannot be inferred and the total number of training steps
            is required to bound the training loop and configure the learning rate scheduler.
        eval_dataset ([`~datasets.Dataset`], [`~datasets.IterableDataset`], [`~datasets.DatasetDict`], [`~datasets.IterableDatasetDict`] or `dict[str, Dataset | IterableDataset]`, *optional*):
            Dataset to use for evaluation. It must meet the same requirements as `train_dataset`.
        processing_class ([`~transformers.PreTrainedTokenizerBase`] or [`~transformers.ProcessorMixin`], *optional*):
            Processing class used to process the data. If `None`, the processing class is loaded from the model's name
            with [`~transformers.AutoProcessor.from_pretrained`]. A padding token, `tokenizer.pad_token`, must be set.
            If the processing class has not set a padding token, `tokenizer.eos_token` will be used as the default.
        compute_loss_func (`Callable`, *optional*):
            A function that accepts the model outputs, the labels, and the number of items in the entire accumulated
            batch (batch_size * gradient_accumulation_steps) and returns the loss. This is deprecated and will be
            removed in v2.0.0: subclass [`SFTTrainer`] and override `compute_loss` instead.
        compute_metrics (`Callable[[EvalPrediction], dict]`, *optional*):
            The function that will be used to compute metrics at evaluation. Must take a
            [`~transformers.EvalPrediction`] and return a dictionary string to metric values. When passing
            [`SFTConfig`] with `batch_eval_metrics` set to `True`, your `compute_metrics` function must take a boolean
            `compute_result` argument. This will be triggered after the last eval batch to signal that the function
            needs to calculate and return the global summary statistics rather than accumulating the batch-level
            statistics. The logits it receives are recomputed with an extra forward pass. This is deprecated and will
            be removed in v2.0.0.
        callbacks (list of [`~transformers.TrainerCallback`], *optional*):
            List of callbacks to customize the training loop. Will add those to the list of default callbacks detailed
            in [here](https://huggingface.co/docs/transformers/main_classes/callback).

            If you want to remove one of the default callbacks used, use the [`~transformers.Trainer.remove_callback`]
            method.
        optimizers (`tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None]`, *optional*, defaults to `(None, None)`):
            A tuple containing the optimizer and the scheduler to use. Will default to an instance of `AdamW` on your
            model and a scheduler given by [`~transformers.get_linear_schedule_with_warmup`] controlled by `args`.
        optimizer_cls_and_kwargs (`tuple[type[torch.optim.Optimizer], dict[str, Any]]`, *optional*):
            A tuple containing the optimizer class and keyword arguments to use. Overrides `optim` and `optim_args` in
            `args`. Incompatible with the `optimizers` argument.

            Unlike `optimizers`, this argument avoids the need to place model parameters on the correct devices before
            initializing the Trainer.
        preprocess_logits_for_metrics (`Callable[[torch.Tensor, torch.Tensor], torch.Tensor]`, *optional*):
            A function that preprocess the logits right before caching them at each evaluation step. Must take two
            tensors, the logits and the labels, and return the logits once processed as desired. The modifications made
            by this function will be reflected in the predictions received by `compute_metrics`.

            Note that the labels (second parameter) will be `None` if the dataset does not have them.
        quantization_config ([`~transformers.BitsAndBytesConfig`], *optional*):
            Quantization configuration used when loading the model from a model identifier. Combine with `peft_config`
            for QLoRA training. Ignored if the model is already instantiated.
        peft_config ([`~peft.PeftConfig`], *optional*):
            PEFT configuration used to wrap the model. If `None`, the model is not wrapped.
        formatting_func (`Callable`, *optional*):
            Formatting function applied to the dataset before tokenization. Applying the formatting function explicitly
            converts the dataset into a [language modeling](#language-modeling) type.
    """

    _tag_names = ["trl", "sft"]
    _name = "SFT"

    def __init__(
        self,
        model: "str | PreTrainedModel | PeftModel",
        args: SFTConfig | TrainingArguments | None = None,
        data_collator: DataCollator | None = None,
        train_dataset: Dataset | IterableDataset | None = None,
        eval_dataset: Dataset
        | IterableDataset
        | DatasetDict
        | IterableDatasetDict
        | dict[str, Dataset | IterableDataset]
        | None = None,
        processing_class: PreTrainedTokenizerBase | ProcessorMixin | None = None,
        compute_loss_func: Callable | None = None,
        compute_metrics: Callable[[EvalPrediction], dict] | None = None,
        callbacks: list[TrainerCallback] | None = None,
        optimizers: tuple[torch.optim.Optimizer | None, torch.optim.lr_scheduler.LambdaLR | None] = (None, None),
        optimizer_cls_and_kwargs: tuple[type[torch.optim.Optimizer], dict[str, Any]] | None = None,
        preprocess_logits_for_metrics: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        quantization_config: "BitsAndBytesConfig | None" = None,
        peft_config: "PeftConfig | None" = None,
        formatting_func: Callable[[dict], str] | None = None,
    ):
        # Args
        if args is None:
            model_name = model if isinstance(model, str) else get_config_model_id(model.config)
            model_name = model_name.split("/")[-1]
            args = SFTConfig(f"{model_name}-SFT")
        elif isinstance(args, TrainingArguments) and not isinstance(args, SFTConfig):
            dict_args = args.to_dict()
            dict_args["hub_token"] = args.hub_token  # to_dict hides the hub_token
            if Version(transformers.__version__) < Version("5.0.0"):
                dict_args.pop("push_to_hub_token")
            args = SFTConfig(**dict_args)

        if train_dataset is None:
            raise ValueError("`train_dataset` is required.")
        elif isinstance(train_dataset, IterableDataset):
            # IterableDataset requires dispatch_batches=False because Accelerate's dispatch mode may try to concatenate
            # batches from multiple processes, leading to mismatch errors.
            if args.accelerator_config.dispatch_batches is True:
                logger.warning(
                    "You are using an `IterableDataset` for training with `dispatch_batches=True`. `dispatch_batches` "
                    "is forced to `False` when using an `IterableDataset`. To remove this warning, unset "
                    "`dispatch_batches` in `SFTConfig` or set it to `False`."
                )
            args.accelerator_config.dispatch_batches = False
        elif not isinstance(train_dataset, Dataset):
            raise TypeError(
                f"`train_dataset` must be a `Dataset` or `IterableDataset`, got `{type(train_dataset).__name__}`."
            )

        # Model
        # PEFT initializes the adapter weights randomly, so set_seed must be done before creating the model to ensure
        # reproducibility.
        set_seed(args.seed)
        if isinstance(model, str):
            model_init_kwargs = dict(args.model_init_kwargs or {})  # copy to avoid mutating model_init_kwargs
            if quantization_config is not None:
                if "quantization_config" in model_init_kwargs:
                    raise ValueError(
                        "You set `quantization_config` both as a trainer argument and in `args.model_init_kwargs`. "
                        "Please set it in only one place, preferably as a trainer argument."
                    )
                model_init_kwargs["quantization_config"] = quantization_config
            # Distributed training requires device_map=None ("auto" fails)
            if args.distributed_state.distributed_type in ["MULTI_GPU", "DEEPSPEED"]:
                model_init_kwargs["device_map"] = None
            model_init_kwargs.setdefault("trust_remote_code", args.trust_remote_code)
            model_revision = model_init_kwargs.get("revision")
            model = create_model_from_path(model, **model_init_kwargs)
        else:
            model_revision = None
            if args.model_init_kwargs is not None:
                logger.warning(
                    "You passed `model_init_kwargs` to the `SFTConfig`, but your model is already instantiated. "
                    "The `model_init_kwargs` will be ignored."
                )
            if quantization_config is not None:
                logger.warning(
                    "You passed `quantization_config` to the trainer, but your model is already instantiated. The "
                    "`quantization_config` will be ignored."
                )
        # Non-quantized models do not have the `is_loaded_in_{8,4}bit` attributes, whereas quantized models do
        _is_quantized_model = getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)

        # Processing class
        if processing_class is None:
            processor_class = AutoProcessor if model_accepts_images(model) else AutoTokenizer
            processing_class = processor_class.from_pretrained(
                get_config_model_id(model.config), revision=model_revision, trust_remote_code=args.trust_remote_code
            )

        # Handle pad token for processors or tokenizers
        if isinstance(processing_class, ProcessorMixin):
            self._tokenizer = processing_class.tokenizer
            self._is_vlm = True
        elif isinstance(processing_class, PreTrainedTokenizerBase):
            self._tokenizer = processing_class
            self._is_vlm = False
        else:
            raise TypeError("The `processing_class` must be either a `PreTrainedTokenizerBase` or a `ProcessorMixin`.")

        if args.eos_token is not None:
            if args.eos_token not in self._tokenizer.get_vocab():
                raise ValueError(
                    f"The specified `eos_token` (`'{args.eos_token}'`) is not found in the vocabulary of the given "
                    f"`processing_class` ({processing_class.__class__.__name__}). Ensure that the `eos_token` exists "
                    "in the vocabulary before using it as an EOS token."
                )
            self._tokenizer.eos_token = args.eos_token
            # The model must agree with the tokenizer on the eos token from construction, so mirror it onto the model
            # configs. The generation config may hold several eos tokens, any of which halts generation, so the new
            # one is added to the existing ones instead of replacing them.
            model.config.get_text_config().eos_token_id = self._tokenizer.eos_token_id
            eos_token_ids = model.generation_config.eos_token_id
            if eos_token_ids is None:
                eos_token_ids = []
            elif isinstance(eos_token_ids, int):
                eos_token_ids = [eos_token_ids]
            if self._tokenizer.eos_token_id not in eos_token_ids:
                model.generation_config.eos_token_id = [self._tokenizer.eos_token_id, *eos_token_ids]

        if args.chat_template_path is not None:
            if os.path.isfile(args.chat_template_path) and args.chat_template_path.endswith((".jinja", ".j2")):
                with open(args.chat_template_path, encoding="utf-8") as chat_template_file:
                    processing_class.chat_template = chat_template_file.read()
                added_tokens = []
            else:
                model, self._tokenizer, added_tokens = clone_chat_template(
                    model, self._tokenizer, args.chat_template_path
                )
                # A processor renders with its own chat template, not its tokenizer's
                if self._is_vlm:
                    processing_class.chat_template = self._tokenizer.chat_template
        else:
            added_tokens = []

        # Vision dataset detection
        dataset_sample = next(iter(train_dataset))
        self._is_vision_dataset = "image" in dataset_sample or "images" in dataset_sample
        if self._is_vision_dataset and not self._is_vlm:
            raise ValueError(
                "The dataset appears to be vision-related (contains `'image'` or `'images'` keys), but the provided "
                "model does not seem to be a vision-language model. Please check your model and dataset."
            )
        # A text-only sample (a text-only dataset, or a text-only batch of a mixed one) leaves the vision tower of a
        # vision-language model without gradients, so DDP must look for unused parameters. transformers only enables
        # this by default without gradient checkpointing, which TRL turns on by default
        # (huggingface/transformers#49443). Reentrant checkpointing fails with it, so it stays off there.
        if (
            self._is_vlm
            and args.ddp_find_unused_parameters is None
            and not (args.gradient_checkpointing_kwargs or {}).get("use_reentrant")
        ):
            args.ddp_find_unused_parameters = True

        if self._is_vision_dataset and args.packing:
            raise ValueError(
                "Packing is not supported for vision datasets. Please set `packing=False` in the `SFTConfig`."
            )
        # Multimodal RoPE drops the text position_ids, so packed examples attend to each other (transformers#51789).
        # transformers < 5 sets `rope_scaling` on the text config only when the model defines one
        if (
            self._is_vision_dataset
            and args.padding_free
            and "mrope_section" in (getattr(model.config.get_text_config(), "rope_scaling", None) or {})
        ):
            raise ValueError(
                "Padding-free training is not yet supported for vision datasets with models that use multimodal RoPE "
                "(such as the Qwen-VL family): these models derive their 3D position IDs from the batch and drop the "
                "position IDs that separate the packed examples. Please set `padding_free=False` in the `SFTConfig`."
            )
        # The attention mask over image tokens of these models is indexed by the packed position_ids, which are remapped
        # to the per-example positions, so it selects the wrong image blocks (transformers#52491)
        if (
            self._is_vision_dataset
            and args.padding_free
            and (
                model.config.model_type == "gemma3"
                or (
                    model.config.model_type == "gemma4"
                    and model.config.get_text_config().use_bidirectional_attention == "vision"
                )
            )
        ):
            raise ValueError(
                "Padding-free training is not yet supported for vision datasets with "
                f"{model.__class__.__name__}: the attention mask over image tokens is computed wrong for packed "
                "sequences. Please set `padding_free=False` in the `SFTConfig`."
            )
        # FlashAttention forwards the packed sequence boundaries to the vision tower of LLaVA, where they corrupt the
        # image features (transformers#52490)
        if (
            self._is_vision_dataset
            and args.padding_free
            and model.config.model_type == "llava"
            and (
                "flash" in model.config.get_text_config()._attn_implementation
                or "flash" in model.config.vision_config._attn_implementation
            )
        ):
            raise ValueError(
                "Padding-free training is not yet supported for vision datasets with LLaVA and FlashAttention: the "
                "packed sequence boundaries reach the vision tower and corrupt the image features. Please set "
                "`padding_free=False` in the `SFTConfig`, or use `attn_implementation='sdpa'`."
            )
        if (
            self._is_vision_dataset
            and args.assistant_only_loss
            and Version(transformers.__version__) < Version("5.18.0")
        ):
            raise ValueError(
                "Assistant-only loss for vision datasets requires transformers>=5.18.0. Please upgrade transformers "
                "or set `assistant_only_loss=False` in the `SFTConfig`."
            )
        if self._is_vision_dataset and args.max_length is not None and args.truncation_mode == "keep_end":
            raise ValueError(
                "`truncation_mode='keep_end'` is not supported for vision datasets. Image tokens reside "
                "inside the prompt portion of the sequence; depending on the example, `'keep_end'` may silently "
                "drop them, causing `pixel_values` to be forwarded to the model with no corresponding visual "
                "tokens in `input_ids`. Use `truncation_mode='keep_start'` (the default) or set `max_length=None`."
            )
        # FlashAttention drops the bidirectional attention mask over image tokens of these models (#8325, #8862)
        if (
            self._is_vision_dataset
            and "flash" in model.config.get_text_config()._attn_implementation
            and (
                model.config.model_type in ("gemma3", "paligemma", "molmo2", "diffusion_gemma", "pi0")
                or (
                    model.config.model_type in ("gemma4", "gemma4_unified")
                    and model.config.get_text_config().use_bidirectional_attention == "vision"
                )
            )
        ):
            raise ValueError(
                "FlashAttention does not support the bidirectional attention over image tokens of "
                f"{model.__class__.__name__}, so image tokens would be trained with causal attention. Please set "
                "`attn_implementation` to `'sdpa'`, `'eager'` or `'flex_attention'` instead."
            )

        # PEFT
        if peft_config is not None:
            if not is_peft_available():
                raise ImportError(
                    "You passed `peft_config` but the `peft` library is not installed. "
                    "Install it with `pip install trl[peft]`."
                )
            if not isinstance(peft_config, PeftConfig):
                raise TypeError(
                    f"`peft_config` must be a `peft.PeftConfig` instance (e.g., `peft.LoraConfig`), "
                    f"got {type(peft_config).__name__}."
                )
            if is_peft_model(model):
                raise ValueError(
                    "You passed a `PeftModel` instance together with a `peft_config` to the trainer. Please first merge "
                    "and unload the existing adapter, save the resulting base model, and then pass that base model along "
                    "with the new `peft_config` to the trainer."
                )
            if added_tokens:
                # Ensure that the added tokens are trainable
                if peft_config.trainable_token_indices is None:
                    peft_config.trainable_token_indices = {"embed_tokens": added_tokens}
                elif "embed_tokens" not in peft_config.trainable_token_indices:
                    peft_config.trainable_token_indices["embed_tokens"] = added_tokens
                else:
                    peft_config.trainable_token_indices["embed_tokens"].extend(added_tokens)
                # Ensure that the lm_head is trainable
                if peft_config.modules_to_save is None or "lm_head" not in peft_config.modules_to_save:
                    logger.warning(
                        "Cloning chat template added new tokens to the tokenizer, but `'lm_head'` is not in PEFT's "
                        "`modules_to_save`. As a result, the model may not learn to generate outputs with these new "
                        "tokens, leading to degraded generation quality. To fix this, add "
                        "`modules_to_save=['lm_head']` to your PEFT configuration."
                    )

                    if peft_config.modules_to_save is None:
                        peft_config.modules_to_save = ["lm_head"]
                    else:
                        peft_config.modules_to_save.append("lm_head")
            # Create PEFT model
            # ZeRO-3 + PEFT for non-quantized models:
            # - PEFT's default autocast_adapter_dtype=True upcasts LoRA adapter params to fp32 even when the base model is bf16.
            # - ZeRO-3's _allgather_params_coalesced allocates output buffers using the dtype of the first persistent parameter,
            #   so mixed-dtype persistent_parameters (bf16 base + fp32 LoRA) cause a TypeError on the first optimizer step.
            # - Passing autocast_adapter_dtype=False keeps adapter params in the base model dtype (bf16), fixing the mismatch.
            # - This is safe: the fp32 upcast is a QLoRA-specific concern (low-bit quantized base models), not needed for
            #   non-quantized bf16 training.
            # - See:
            #   - TRL issue: https://github.com/huggingface/trl/issues/6089
            #   - Upstream issue: https://github.com/deepspeedai/DeepSpeed/issues/8072
            get_peft_model_kwargs = {}
            if args.deepspeed_plugin is not None and args.deepspeed_plugin.zero_stage == 3 and not _is_quantized_model:
                get_peft_model_kwargs["autocast_adapter_dtype"] = False
            # With transformers v5, peft<0.19 doesn't apply `target_modules` to the fused MoE routed experts (#7765)
            if (
                isinstance(peft_config, LoraConfig)
                and Version(transformers.__version__) >= Version("5.0.0")
                and Version(peft.__version__) < Version("0.19.0")
                and not peft_config.target_parameters
                and (
                    model.config.model_type == "mixtral"
                    or _MODEL_TO_CONVERSION_PATTERN.get(model.config.model_type) in ("mixtral", "qwen2_moe")
                )
                and (
                    peft_config.target_modules == "all-linear"
                    or any(
                        name.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"}
                        for name in peft_config.target_modules or []
                    )
                )
            ):
                raise ValueError(
                    "With transformers v5, LoRA `target_modules` only reach the routed experts of MoE models from "
                    "`peft>=0.19.0`. Upgrade peft, or also target the expert parameters with `target_parameters` "
                    "(e.g., `target_parameters=['mlp.experts.gate_up_proj', 'mlp.experts.down_proj']`). See "
                    "https://github.com/huggingface/trl/issues/7765."
                )
            # With transformers v5, peft 0.19 to 0.21 skip the MoE dense and shared layers (#7767)
            if (
                isinstance(peft_config, LoraConfig)
                and Version(transformers.__version__) >= Version("5.0.0")
                and Version("0.19.0") <= Version(peft.__version__) < Version("0.22.0")
                and (
                    model.config.model_type == "mixtral"
                    or _MODEL_TO_CONVERSION_PATTERN.get(model.config.model_type) in ("mixtral", "qwen2_moe")
                )
                and any(
                    isinstance(module, torch.nn.Linear)
                    and name.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"}
                    for name, module in model.named_modules()
                )
                and (
                    peft_config.target_modules == "all-linear"
                    or any(
                        name.rsplit(".", 1)[-1] in {"gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"}
                        for name in peft_config.target_modules or []
                    )
                )
            ):
                logger.warning(
                    "With transformers v5 and peft>=0.19.0,<0.22.0, LoRA `target_modules` skip the dense and shared "
                    "expert layers of MoE models, so only the routed experts are trained. This is fixed in peft 0.22.0. "
                    "See https://github.com/huggingface/trl/issues/7767."
                )
            model = get_peft_model(model, peft_config, **get_peft_model_kwargs)

        # PEFT + DeepSpeed ZeRO-3 requires reentrant checkpointing before DeepSpeed 0.19.3. For more details, see
        # https://github.com/huggingface/trl/issues/2514#issuecomment-2692152703 and
        # https://github.com/deepspeedai/DeepSpeed/pull/8148.
        # Can be removed once the minimum supported DeepSpeed version is 0.19.3.
        if (
            is_peft_model(model)
            and args.deepspeed_plugin is not None
            and args.deepspeed_plugin.zero_stage == 3
            and args.gradient_checkpointing
            and Version(version("deepspeed")) < Version("0.19.3")
        ):
            if (args.gradient_checkpointing_kwargs or {}).get("selective"):
                raise ValueError(
                    "`gradient_checkpointing_kwargs={'selective': True}` is not supported with PEFT + DeepSpeed "
                    "ZeRO-3 on DeepSpeed < 0.19.3, which requires reentrant gradient checkpointing while SAC requires "
                    "non-reentrant checkpointing. Upgrade DeepSpeed to 0.19.3 or later to use SAC."
                )
            args.gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
            use_reentrant = args.gradient_checkpointing_kwargs.get("use_reentrant")
            if use_reentrant is False:
                logger.warning(
                    "You are using PEFT with DeepSpeed ZeRO-3 and gradient checkpointing with `use_reentrant=False`. "
                    "`use_reentrant` is forced to `True` in this configuration to ensure correct training with "
                    "DeepSpeed < 0.19.3. To remove this warning, upgrade DeepSpeed to 0.19.3 or later, unset "
                    "`use_reentrant` in `gradient_checkpointing_kwargs`, or set it to `True`."
                )
            args.gradient_checkpointing_kwargs["use_reentrant"] = True
            # transformers 5.23 renamed `gradient_checkpointing_kwargs` to `activation_checkpointing_kwargs` and the
            # Trainer reads the new name; the old one is only a mirror resolved in `TrainingArguments.__post_init__`
            if Version(transformers.__version__) >= Version("5.23.0"):
                args.activation_checkpointing_kwargs = args.gradient_checkpointing_kwargs

        # Reentrant checkpointing (default before transformers 5.0.0, see transformers#43203) needs input gradients
        if (
            is_peft_model(model)
            and args.gradient_checkpointing
            and (
                Version(transformers.__version__) < Version("5.0.0")
                or (args.gradient_checkpointing_kwargs or {}).get("use_reentrant")
            )
        ):
            model.enable_input_require_grads()

        # When training QLoRA in bf16, the PEFT adapter weights are converted to bf16 to follow the recommendations
        # from the original paper (see https://huggingface.co/papers/2305.14314, paragraph 3). Normally, this can be
        # done by passing `autocast_adapter_dtype=False` to `get_peft_model`, but this option is not yet supported for
        # quantized models. See: https://github.com/huggingface/peft/issues/2889
        # Otherwise, they stay in fp32 as in the paper's code: the fp16 grad scaler can't unscale bf16 gradients.
        # The DoRA magnitude vector is excluded: unlike LoRA A/B, its optimizer updates can be smaller than bf16 can
        # represent, silently freezing it, see #7268.
        if _is_quantized_model and args.bf16:
            for name, param in model.named_parameters():
                if param.requires_grad and "lora_magnitude_vector" not in name:
                    param.data = param.data.to(torch.bfloat16)

        # cuDNN SDPA (H100, B200) caches a graph per input shape: padding bounds them (#8439)
        if args.pad_to_multiple_of == "auto":
            args.pad_to_multiple_of = 128 if model.config.get_text_config()._attn_implementation == "sdpa" else None

        # Data collator
        # Recurrent and convolutional layers (e.g., gated DeltaNet) pass the packed rows as they are to varlen kernels
        # that only take a single row, so BFD-packed batches are flattened for these models
        # (huggingface/transformers#50185)
        text_config = model.config.get_text_config()
        layer_types = set(getattr(text_config, "layer_types", None) or []) - {"full_attention", "sliding_attention"}
        bfd_packing = args.packing and args.packing_strategy in {"bfd", "bfd_split"}
        self.padding_free = args.padding_free or (bfd_packing and bool(layer_types))
        # Only this collator gives the sequences of a BFD-packed row their own position IDs; any other would let them
        # attend to each other
        if data_collator is not None and (self.padding_free or bfd_packing):
            raise ValueError("Passing a custom data collator is not supported when using padding-free or BFD packing.")
        if self.padding_free:
            if args.packing and args.packing_strategy == "wrapped":
                logger.warning(
                    "You are passing `padding_free=True` with the `'wrapped'` packing strategy, which is not "
                    "recommended. Please refer to the documentation to understand why this is not recommended."
                )

            if args.per_device_train_batch_size == 1 and not args.packing:
                logger.warning(
                    "You are using a `per_device_train_batch_size` of 1 with padding-free training. Using a batch "
                    "size of 1 annihilate the benefits of padding-free training. Please consider increasing the batch "
                    "size to at least 2."
                )

        if args.assistant_only_loss and not is_conversational(dataset_sample):
            raise ValueError(
                "You set `assistant_only_loss=True`, but the dataset is not conversational. This option is only "
                "supported for conversational datasets."
            )

        # When assistant_only_loss is enabled, swap in a training chat template with {% generation %} markers if needed
        if args.assistant_only_loss:
            self.chat_template = get_training_chat_template(processing_class, require_prefix_preservation=False)
        else:
            self.chat_template = None

        # A template can define generation markers and still attribute the assistant's end-of-turn token to the next
        # message, leaving it out of the assistant mask so the model is never trained to stop.
        if args.assistant_only_loss and not is_chat_template_stop_token_trained(
            processing_class, chat_template=self.chat_template
        ):
            logger.warning(
                "The chat template does not include the assistant turn's end-of-turn token in the loss mask; "
                "the model may not learn to stop. The training loss still looks healthy, so this usually only "
                "surfaces at inference. Either set `assistant_only_loss=False` to train on the full sequence, "
                "or edit the chat template so the end-of-turn token falls inside "
                "`{% generation %}...{% endgeneration %}`."
            )

        # Stop generation on the chat template's end-of-turn token (#8564)
        if (is_conversational(dataset_sample) or is_conversational_from_value(dataset_sample)) and (
            self.chat_template or processing_class.chat_template
        ):
            end_of_turn_id = get_chat_template_end_of_turn_token_id(processing_class, chat_template=self.chat_template)
            eos_token_ids = model.generation_config.eos_token_id
            if eos_token_ids is None:
                eos_token_ids = []
            elif isinstance(eos_token_ids, int):
                eos_token_ids = [eos_token_ids]
            if end_of_turn_id is not None and end_of_turn_id not in eos_token_ids:
                model.generation_config.eos_token_id = [*eos_token_ids, end_of_turn_id]

        # Decide whether to use completion-only loss: if not specified, then it is set to True if the dataset format
        # is prompt-completion, and False if the dataset format is language modeling.
        if args.completion_only_loss is None:
            self.completion_only_loss = "prompt" in dataset_sample and "completion" in dataset_sample
        else:
            self.completion_only_loss = args.completion_only_loss

        if data_collator is None:
            # Get the pad token: if not provided, use the one from the processing class or the eos token
            # if the processing class does not have a pad token.
            pad_token = args.pad_token or self._tokenizer.pad_token or self._tokenizer.eos_token
            if pad_token not in self._tokenizer.get_vocab():
                raise ValueError(
                    f"The specified `pad_token` (`'{pad_token}'`) is not found in the vocabulary of the given "
                    f"`processing_class` ({processing_class.__class__.__name__}). Ensure that the `pad_token` exists "
                    "in the vocabulary before using it as a padding token."
                )
            self._tokenizer.pad_token = pad_token
            # The model must agree with the tokenizer on the pad token from construction, so mirror it onto the model
            # configs.
            model.config.get_text_config().pad_token_id = self._tokenizer.pad_token_id
            model.generation_config.pad_token_id = self._tokenizer.pad_token_id
            if self._is_vision_dataset:
                data_collator = DataCollatorForVisionLanguageModeling(
                    processor=processing_class,
                    max_length=args.max_length,
                    completion_only_loss=self.completion_only_loss,
                    pad_to_multiple_of=args.pad_to_multiple_of,
                    dataset_text_field=args.dataset_text_field,
                    assistant_only_loss=args.assistant_only_loss,
                    chat_template=self.chat_template,
                    padding_free=self.padding_free,
                )
            else:
                data_collator = DataCollatorForLanguageModeling(
                    pad_token_id=self._tokenizer.pad_token_id,
                    padding_free=self.padding_free,
                    pad_to_multiple_of=args.pad_to_multiple_of,
                )

        # Dataset
        # Skip dataset preparation if `skip_prepare_dataset=True` in `dataset_kwargs`, or if it's a VLM, where
        # preprocessing (e.g., image-to-pixel conversion) is too costly and done on the fly instead.
        self._skip_prepare_dataset = (
            args.dataset_kwargs is not None
            and args.dataset_kwargs.get("skip_prepare_dataset", False)
            or self._is_vision_dataset
        )
        # Kept on the instance so that `evaluate` can preprocess freshly-passed eval datasets the same way.
        self._formatting_func = formatting_func
        eval_datasets = (
            eval_dataset if isinstance(eval_dataset, dict) else {"eval": eval_dataset} if eval_dataset else {}
        )
        self._reject_skip_prepare_without_labels({"train": train_dataset, **eval_datasets}, data_collator)
        if not self._skip_prepare_dataset:
            if self.completion_only_loss and formatting_func:
                raise ValueError(
                    "A formatting function was provided while `completion_only_loss=True`, which is incompatible. "
                    "Using a formatter converts the dataset to a language modeling type, conflicting with "
                    "completion-only loss. To resolve this, apply your formatting function before passing the "
                    "dataset, or disable `completion_only_loss` in `SFTConfig`."
                )
            train_dataset = self._prepare_dataset(
                train_dataset, processing_class, args, args.packing, formatting_func, "train"
            )
            if eval_dataset is not None:
                packing = args.packing if args.eval_packing is None else args.eval_packing
                if isinstance(eval_dataset, dict):
                    eval_dataset = {
                        key: self._prepare_dataset(dataset, processing_class, args, packing, formatting_func, key)
                        for key, dataset in eval_dataset.items()
                    }
                else:
                    eval_dataset = self._prepare_dataset(
                        eval_dataset, processing_class, args, packing, formatting_func, "eval"
                    )

        # Loss function
        if args.loss_type not in ("nll", "dft"):
            raise ValueError(f"Invalid `loss_type` {args.loss_type} passed. Supported values are `'nll'` and `'dft'`.")
        if args.loss_type == "dft" and compute_loss_func is not None:
            raise ValueError(
                "You passed a `compute_loss_func` together with `loss_type='dft'` to the `SFTTrainer`. When using "
                "`loss_type='dft'`, the loss function is internally set to the DFT loss, so passing a "
                "`compute_loss_func` is not allowed."
            )
        if compute_loss_func is not None:
            warnings.warn(
                "`compute_loss_func` is deprecated and will be removed in v2.0.0. Subclass `SFTTrainer` and override "
                "`compute_loss` instead. Expect slower training meanwhile: the loss needs the full logits, so each "
                "step runs an extra forward pass.",
                FutureWarning,
                stacklevel=2,
            )
        if args.label_smoothing_factor > 0 and args.loss_type == "nll":
            warnings.warn(
                "`label_smoothing_factor` is deprecated in `SFTTrainer` and will be removed in v2.0.0. Label smoothing "
                "needs the full logits, so the loss is computed from a forward pass that does not use the fused LM "
                "head. Expect slower training meanwhile: each step runs an extra forward pass.",
                FutureWarning,
                stacklevel=2,
            )
        if is_peft_model(model) and isinstance(model.get_output_embeddings(), BaseTunerLayer):
            # The log-probabilities are computed by multiplying the hidden states by `lm_head.weight` directly, so an
            # adapter on the LM head would be ignored and never trained.
            raise ValueError(
                "Applying a PEFT adapter to `lm_head` is not supported: the log-probabilities are computed from "
                "`lm_head.weight` directly, so the adapter would never be trained. Remove `'lm_head'` from your "
                "`target_modules`."
            )

        # Transformers explicitly set use_reentrant=True in the past to silence a PyTorch warning, but the default was
        # never updated once PyTorch switched to recommending use_reentrant=False. Until that change lands upstream
        # (see https://github.com/huggingface/transformers/pull/43203) and is released (most likely in 5.0.0), we
        # default to the recommended non-reentrant behavior here, while preserving any user-provided value.
        if args.gradient_checkpointing and Version(transformers.__version__) < Version("5.0.0"):
            args.gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
            args.gradient_checkpointing_kwargs.setdefault("use_reentrant", False)

        # `selective` is a TRL-only key: when set, the SAC wrapper strips it before it reaches
        # `torch.utils.checkpoint`, otherwise it is dropped here (a missing key already means SAC is off)
        if (args.gradient_checkpointing_kwargs or {}).get("selective"):
            if not args.gradient_checkpointing:
                raise ValueError(
                    "`gradient_checkpointing_kwargs={'selective': True}` requires `gradient_checkpointing=True`."
                )
            if (args.gradient_checkpointing_kwargs or {}).get("use_reentrant"):
                raise ValueError(
                    "`gradient_checkpointing_kwargs={'selective': True}` requires non-reentrant gradient "
                    "checkpointing. Set `use_reentrant` to `False`, or leave it unset."
                )
            # Wrap before `super().__init__()` so the context function is set when the Trainer enables checkpointing.
            enable_selective_activation_checkpointing(model)
        elif args.gradient_checkpointing_kwargs:
            args.gradient_checkpointing_kwargs.pop("selective", None)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            compute_loss_func=compute_loss_func,
            compute_metrics=compute_metrics,
            callbacks=callbacks,
            optimizers=optimizers,
            optimizer_cls_and_kwargs=optimizer_cls_and_kwargs,
            preprocess_logits_for_metrics=preprocess_logits_for_metrics,
        )

        # With several GPUs visible and no distributed launcher, `Trainer` wraps the model in `nn.DataParallel`, whose
        # replicas would all run the forward bound to the original model. Checked after `Trainer.__init__`, which sets
        # `n_gpu` to 1 for a model split across devices with `device_map`.
        if args.n_gpu > 1:
            raise ValueError(
                f"{type(self).__name__} does not support `nn.DataParallel`, which `Trainer` uses when several GPUs are "
                "visible to a single process. Launch the script with `accelerate launch` or `torchrun`, or make a "
                "single GPU visible with `CUDA_VISIBLE_DEVICES`."
            )

        # Liger's fused linear cross-entropy replaces `model.forward` when training starts, which would drop the fused
        # LM head, so only its layer kernels are applied
        if args.use_liger_kernel:
            warnings.warn(
                "`use_liger_kernel=True` is deprecated and will be removed in v2.0.0. Use the Hub kernels instead, "
                'with `model_init_kwargs={"use_kernels": True}`.',
                FutureWarning,
                stacklevel=2,
            )
            liger_kernel_config = args.liger_kernel_config or {}
            if liger_kernel_config.get("fused_linear_cross_entropy"):
                raise ValueError(
                    '`liger_kernel_config={"fused_linear_cross_entropy": True}` is not supported: it replaces the '
                    "model's forward, which this trainer patches with a fused LM head."
                )
            args.liger_kernel_config = {**liger_kernel_config, "fused_linear_cross_entropy": False}

        # Compute the per-token log-probabilities in chunks, without materializing the full logits
        # `is_top1` feeds the `mean_token_accuracy` metric
        add_fused_lm_head(
            self.model.get_base_model() if is_peft_model(self.model) else self.model,
            outputs=("log_probs", "entropy", "is_top1"),
        )

        # Context parallelism can only express full causal attention: the per-layer attention mask is dropped
        # and replaced by `is_causal=True`. Packed sequences rely on a block-diagonal mask to keep documents
        # from attending to each other, so a packed batch would silently train with documents attending across
        # their boundaries. Read the parallelism config off the accelerator rather than off `args`: when
        # context parallelism is configured through an accelerate YAML, `args.parallelism_config` stays None.
        parallelism_config = self.accelerator.parallelism_config
        if parallelism_config is not None and parallelism_config.cp_enabled and (args.packing or args.eval_packing):
            raise ValueError(
                "Packing is not compatible with context parallelism (`cp_size > 1`). Packing relies on a "
                "block-diagonal attention mask to keep packed documents separate, and context parallelism "
                "drops that mask, so documents would attend across their boundaries. Set `packing=False` "
                "and `eval_packing=False`, or disable context parallelism."
            )

        # Sequence parallelism (Ulysses/ALST) shards batches along the sequence dimension and requires
        # `position_ids` in every batch to preserve each token's global position.
        if (
            self.accelerator.parallelism_config is not None
            and self.accelerator.parallelism_config.sp_enabled
            and isinstance(self.data_collator, DataCollatorForLanguageModeling)
        ):
            self.data_collator.return_position_ids = True

        # Under DeepSpeed sequence parallelism (Ulysses/ALST), `Trainer` reduces the model's own loss across ranks,
        # which is the fused LM head's negative log-likelihood
        if (
            self.accelerator.parallelism_config is not None
            and self.accelerator.parallelism_config.sp_backend == "deepspeed"
            and self.accelerator.parallelism_config.sp_enabled
            and (args.loss_type == "dft" or self.compute_loss_func is not None or args.label_smoothing_factor > 0)
        ):
            raise ValueError(
                "`loss_type='dft'`, `compute_loss_func` and `label_smoothing_factor` are not supported with DeepSpeed "
                "sequence parallelism (Ulysses/ALST): the loss is the model's own negative log-likelihood, reduced "
                "across ranks by `Trainer`."
            )

        # Initialize activation offloading context
        if self.args.activation_offloading:
            self.maybe_activation_offload_context = get_act_offloading_ctx_manager(model=self.model)
        else:
            self.maybe_activation_offload_context = contextlib.nullcontext()

        # MoE load-balancing auxiliary loss. `output_router_logits` in the config means the model returns its router
        # logits; `router_aux_loss_coef` is the architecture's own coefficient, 0.0 when the config declares none.
        text_config = model.config.get_text_config()
        coef = args.router_aux_loss_coef
        self.router_aux_loss_coef = getattr(text_config, "router_aux_loss_coef", 0.0) if coef is None else coef
        if coef and not hasattr(text_config, "output_router_logits"):
            raise ValueError(
                f"`router_aux_loss_coef` is set to {coef} but {type(model).__name__} is not a Mixture-of-Experts model "
                f"that returns its router logits, so there is no auxiliary loss to weight."
            )
        self.aux_loss_enabled = hasattr(text_config, "output_router_logits") and self.router_aux_loss_coef != 0.0

        # Initialize the metrics
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0

        # Tensor parallel ranks are given the same batch, so a token count gathered across all processes repeats
        # every token once per rank in the group. Context and sequence parallelism shard the batch before the loss is
        # computed, so they need no such correction.
        if self.accelerator.parallelism_config is not None:
            self._tp_size = self.accelerator.parallelism_config.tp_size
        else:
            self._tp_size = 1

        # Add tags to the model
        self.model.add_model_tags(self._tag_names)

    def _prepare_dataset(
        self,
        dataset: Dataset | IterableDataset,
        processing_class: PreTrainedTokenizerBase | ProcessorMixin,
        args: SFTConfig,
        packing: bool,
        formatting_func: Callable[[dict], str] | None,
        dataset_name: str,
    ) -> Dataset | IterableDataset:
        if isinstance(dataset, Dataset) and dataset.format["type"] == "custom":
            raise ValueError(
                "`SFTTrainer` cannot prepare a dataset that uses `Dataset.with_transform()`. The preparation pipeline "
                "calls `Dataset.map()`, which reads through the transform and can bake a random or stateful transform "
                "into the tokenized columns. Pass `dataset_kwargs={'skip_prepare_dataset': True}` and make the "
                "transform return trainer-ready examples, including tokenized fields, or materialize deterministic "
                "transforms with `Dataset.map()` before constructing the trainer."
            )

        # If the dataset is already preprocessed (tokenized), skip the processing steps.
        column_names = get_dataset_column_names(dataset)
        is_processed = "input_ids" in column_names

        # Build the kwargs for the `map` function
        map_kwargs = {}
        if isinstance(dataset, Dataset):  # IterableDataset does not support num_proc
            map_kwargs["num_proc"] = args.dataset_num_proc

        with global_then_local_main_first():
            # Apply the formatting function if any
            if formatting_func is not None and is_processed:
                logger.warning(
                    "You passed a dataset that is already processed (contains an `input_ids` field) together with a "
                    "formatting function. Therefore `formatting_func` will be ignored. Either remove the "
                    "`formatting_func` or pass a dataset that is not already processed.",
                )

            if formatting_func is not None and not is_processed:
                if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                    map_kwargs["desc"] = f"Applying formatting function to {dataset_name} dataset"

                def _func(example):
                    return {"text": formatting_func(example)}

                dataset = dataset.map(_func, batched=False, **map_kwargs)

            if not is_processed:
                # Convert the dataset to ChatML if needed
                first_example = next(iter(dataset))
                if is_conversational_from_value(first_example):
                    if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                        map_kwargs["desc"] = f"Converting {dataset_name} dataset to ChatML"
                    column_names = get_dataset_column_names(dataset)
                    dataset = dataset.map(
                        maybe_convert_to_chatml,
                        remove_columns="conversations" if "conversations" in column_names else None,
                        **map_kwargs,
                    )

                # Add EOS token if needed: non-conversational only
                first_example = next(iter(dataset))
                if not is_conversational(first_example):
                    if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                        map_kwargs["desc"] = f"Adding EOS to {dataset_name} dataset"

                    def add_eos(example, eos_token, dataset_text_field):
                        # language modeling case
                        if dataset_text_field in example and not example[dataset_text_field].endswith(eos_token):
                            example[dataset_text_field] = example[dataset_text_field] + eos_token
                        elif "completion" in example and not example["completion"].endswith(eos_token):
                            example["completion"] = example["completion"] + eos_token
                        return example

                    dataset = dataset.map(
                        add_eos,
                        fn_kwargs={
                            "eos_token": self._tokenizer.eos_token,
                            "dataset_text_field": args.dataset_text_field,
                        },
                        remove_columns="messages" if "messages" in column_names else None,  # renamed to "text"
                        **map_kwargs,
                    )

                # Tokenize the dataset
                if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                    map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset"

                def tokenize_fn(example, processing_class, dataset_text_field, assistant_only_loss, chat_template):
                    tools = example.get("tools")
                    tools = json.loads(tools) if isinstance(tools, str) else tools
                    tools = tools or None  # `or None`: Llama bug: it renders tool boilerplate for tools=[]
                    apply_chat_template_kwargs = {
                        "chat_template": chat_template,
                        "tools": tools,
                        **example.get("chat_template_kwargs", {}),
                    }
                    if "prompt" in example:  # prompt-completion case
                        output = {}
                        if is_conversational(example):
                            prompt_ids = _tokenize(
                                processing_class,
                                example["prompt"],
                                add_generation_prompt=True,
                                **apply_chat_template_kwargs,
                            )["input_ids"]
                            prompt_completion_processed = _tokenize(
                                processing_class,
                                example["prompt"] + example["completion"],
                                return_assistant_tokens_mask=assistant_only_loss,
                                **apply_chat_template_kwargs,
                            )
                            prompt_completion_ids = prompt_completion_processed["input_ids"]
                            if "assistant_masks" in prompt_completion_processed:
                                output["assistant_masks"] = prompt_completion_processed["assistant_masks"]
                        else:
                            prompt_ids = _tokenize(processing_class, example["prompt"], chat_template=chat_template)[
                                "input_ids"
                            ]
                            prompt_completion_ids = _tokenize(
                                processing_class,
                                example["prompt"] + example["completion"],
                                chat_template=chat_template,
                            )["input_ids"]

                        # The completion starts where the tokenized prompt and prompt+completion diverge, which is not
                        # always after the prompt (see `common_prefix_length`)
                        prompt_len = common_prefix_length(prompt_ids, prompt_completion_ids)
                        if prompt_len < len(prompt_ids):
                            logger.warning_once(
                                "The tokenized prompt is not a prefix of the tokenized prompt+completion, usually "
                                "because the chat template renders the prompt alone differently or because tokens "
                                "merge across the boundary. The completion starts where they diverge, and this end of "
                                "the prompt is left out of the training sequence: "
                                f"{processing_class.decode(prompt_ids[prompt_len:])!r}"
                                ". The model is trained on a context that differs from the one it sees at inference. "
                                "To avoid it, use a chat template that renders the prompt the same way in both cases, "
                                "or end the prompt on a token boundary. This warning is shown once, but it likely "
                                "applies to every example in the dataset."
                            )

                        # Create completion mask
                        completion_mask = [0] * prompt_len + [1] * (len(prompt_completion_ids) - prompt_len)
                        output["input_ids"] = prompt_completion_ids
                        output["completion_mask"] = completion_mask

                    else:  # language modeling case
                        if is_conversational(example):
                            processed = _tokenize(
                                processing_class,
                                example["messages"],
                                return_assistant_tokens_mask=assistant_only_loss,
                                **apply_chat_template_kwargs,
                            )
                            output = {k: processed[k] for k in ("input_ids", "assistant_masks") if k in processed}
                        else:
                            output = {
                                "input_ids": _tokenize(
                                    processing_class, example[dataset_text_field], chat_template=chat_template
                                )["input_ids"]
                            }

                    if "assistant_masks" in output and 1 not in output["assistant_masks"]:
                        raise RuntimeError(
                            "You're using `assistant_only_loss=True`, but at least one example has no assistant "
                            "tokens. This usually means the tokenizer's chat template doesn't generate assistant "
                            "masks — it may be missing the `{% generation %}` keyword. Please check the template and "
                            "ensure it's correctly configured to support assistant masking."
                        )
                    return output

                dataset = dataset.map(
                    tokenize_fn,
                    fn_kwargs={
                        "processing_class": processing_class,
                        "dataset_text_field": args.dataset_text_field,
                        "assistant_only_loss": args.assistant_only_loss,
                        "chat_template": self.chat_template,
                    },
                    **map_kwargs,
                )

            # Build a "labels" column, setting tokens that shouldn't contribute to the loss to -100 based on the
            # available masks: "assistant_masks" always applies, "completion_mask" only when completion_only_loss
            # is enabled. With no applicable mask, every token contributes (labels == input_ids). A dataset that
            # already provides a "labels" column is left as is.
            column_names = get_dataset_column_names(dataset)
            if "labels" not in column_names:
                mask_columns = []
                if self.completion_only_loss and "completion_mask" in column_names:
                    mask_columns.append("completion_mask")
                if "assistant_masks" in column_names:
                    mask_columns.append("assistant_masks")
                if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                    map_kwargs["desc"] = f"Building labels for {dataset_name} dataset"

                def build_labels(example, mask_columns):
                    masks = [example[column] for column in mask_columns]
                    labels = [
                        token_id if all(bits) else -100
                        for token_id, *bits in zip(example["input_ids"], *masks, strict=False)
                    ]
                    return {"labels": labels}

                dataset = dataset.map(
                    build_labels,
                    fn_kwargs={"mask_columns": mask_columns},
                    remove_columns=mask_columns,
                    **map_kwargs,
                )

            # Truncate to max_length. Skipped when packing, since packing already chunks sequences to max_length.
            # Done here, during preparation, so the result is cached. When preparation is skipped
            # (`skip_prepare_dataset=True`), no truncation is applied and the dataset must already be truncated.
            if args.max_length is not None and not packing:
                if args.truncation_mode == "keep_start":
                    sl = slice(None, args.max_length)
                elif args.truncation_mode == "keep_end":
                    sl = slice(-args.max_length, None)
                else:
                    raise ValueError(
                        f"Unsupported truncation mode: {args.truncation_mode}, expected `'keep_start'` or "
                        "`'keep_end'`."
                    )
                if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                    map_kwargs["desc"] = f"Truncating {dataset_name} dataset"

                def truncate(example, sl):
                    return {"input_ids": example["input_ids"][sl], "labels": example["labels"][sl]}

                dataset = dataset.map(truncate, fn_kwargs={"sl": sl}, **map_kwargs)

                # Drop examples left fully masked by truncation (e.g., a prompt alone filling `max_length` with
                # `truncation_mode="keep_start"`), since they contribute no loss.
                if isinstance(dataset, Dataset):  # `IterableDataset.filter` does not support `desc`
                    map_kwargs["desc"] = f"Dropping fully masked examples from {dataset_name} dataset"

                dataset = dataset.filter(
                    lambda example: any(label != -100 for label in example["labels"]), **map_kwargs
                )

            # Pack
            if packing:
                if args.max_length is None:
                    raise ValueError("When packing is enabled, `max_length` can't be `None`.")
                if isinstance(dataset, Dataset):  # `IterableDataset.map` does not support `desc`
                    map_kwargs["desc"] = f"Packing {dataset_name} dataset"

                dataset = dataset.select_columns(["input_ids", "labels"])

                # Shuffle the dataset before packing. When using wrapped packing, it's important to shuffle before
                # packing as well to avoid correlations between sequences packed together.
                if args.shuffle_dataset:
                    dataset = dataset.shuffle(seed=args.seed)

                # Packing adds new column "seq_lengths" needed for document aware FlashAttention
                dataset = pack_dataset(dataset, args.max_length, args.packing_strategy, map_kwargs)

        if args.shuffle_dataset:
            dataset = dataset.shuffle(seed=args.seed)

        return dataset

    def _set_signature_columns_if_needed(self):
        # If `self.args.remove_unused_columns` is True, non-signature columns are removed.
        # By default, this method sets `self._signature_columns` to the model's expected inputs (usually, "input_ids",
        # "attention_mask" and "labels"). Dataset preparation also produces a "seq_lengths" column (for packing /
        # padding-free), so we override the default signature columns to keep it alongside the model inputs.
        if self._signature_columns is None:
            if self._is_vision_dataset:
                self._signature_columns = [
                    "messages",
                    "prompt",
                    "completion",
                    "image",
                    "images",
                    "tools",
                    "chat_template_kwargs",
                ]
            else:
                self._signature_columns = ["input_ids", "labels", "seq_lengths"]

    def _reject_skip_prepare_without_labels(self, datasets: dict[str, Dataset], data_collator) -> None:
        # This guard may look defensive, but it covers a behavior change introduced when label building moved from
        # the collator to dataset preparation: the collator used to consume the mask columns directly, so a
        # skipped-preparation dataset carrying masks trained correctly. Now labels are built during preparation, which
        # is skipped here, and the collator ignores the mask columns. Without a "labels" column, such a dataset would
        # silently optimize the loss over the full sequence, so we fail loudly instead. Checked both at init and in
        # `evaluate`, since a dataset passed directly to `evaluate` also skips preparation.
        if not (
            self._skip_prepare_dataset
            and not self._is_vision_dataset
            and isinstance(data_collator, DataCollatorForLanguageModeling)
        ):
            return
        for name, dataset in datasets.items():
            cols = get_dataset_column_names(dataset)
            if "labels" not in cols and ("completion_mask" in cols or "assistant_masks" in cols):
                raise ValueError(
                    f"The {name} dataset has mask columns but no `'labels'`, and `skip_prepare_dataset=True` skips "
                    "label building, so it would train on the full sequence. Add a `'labels'` column (-100 for "
                    "non-loss tokens) or drop `skip_prepare_dataset`."
                )

    def evaluate(
        self,
        eval_dataset: Dataset
        | IterableDataset
        | DatasetDict
        | IterableDatasetDict
        | dict[str, Dataset | IterableDataset]
        | None = None,
        ignore_keys: list[str] | None = None,
        metric_key_prefix: str = "eval",
    ) -> dict[str, float]:
        # When a dataset is passed directly to `evaluate` (e.g., a held-out test set), preprocess it the same way
        # `__init__` does, so that `evaluate` accepts the same dataset types as the trainer (language modeling,
        # prompt-completion, etc.). `_prepare_dataset` is idempotent: it skips datasets that are already tokenized. A
        # `str` selects a dataset that was already prepared at init time, so it's left untouched.
        if not self._skip_prepare_dataset and eval_dataset is not None and not isinstance(eval_dataset, str):
            packing = self.args.packing if self.args.eval_packing is None else self.args.eval_packing
            if isinstance(eval_dataset, dict):
                eval_dataset = {
                    key: self._prepare_dataset(
                        dataset, self.processing_class, self.args, packing, self._formatting_func, key
                    )
                    for key, dataset in eval_dataset.items()
                }
            else:
                eval_dataset = self._prepare_dataset(
                    eval_dataset, self.processing_class, self.args, packing, self._formatting_func, "eval"
                )
            # Call `super().evaluate()` once per split ourselves instead of handing the whole dict to it: `Trainer.evaluate`
            # would otherwise recurse into `self.evaluate` per split, re-entering this override on an already-prepared dataset.
            if isinstance(eval_dataset, dict):
                metrics = {}
                for name, dataset in eval_dataset.items():
                    metrics.update(
                        super().evaluate(
                            eval_dataset=dataset,
                            ignore_keys=ignore_keys,
                            metric_key_prefix=f"{metric_key_prefix}_{name}",
                        )
                    )
                return metrics
        eval_datasets = (
            eval_dataset
            if isinstance(eval_dataset, dict)
            else {"eval": eval_dataset}
            if eval_dataset is not None and not isinstance(eval_dataset, str)
            else {}
        )
        self._reject_skip_prepare_without_labels(eval_datasets, self.data_collator)
        return super().evaluate(
            eval_dataset=eval_dataset, ignore_keys=ignore_keys, metric_key_prefix=metric_key_prefix
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        mode = "train" if self.model.training else "eval"

        # If not set, defaults from model config and may warn since cache isn't compatible with gradient checkpointing
        inputs["use_cache"] = False

        # MoE models: request router logits so the model returns `outputs.aux_loss`. VLM wrappers honor this only
        # as a forward kwarg (not from the model config), so it must be passed here.
        if self.aux_loss_enabled:
            inputs["output_router_logits"] = True

        # The forwards that build the full logits leave the loss to the caller, like in `Trainer.compute_loss`
        logits_inputs = {k: v for k, v in inputs.items() if k != "labels"}

        weighted_aux_loss = None
        try:
            parallelism_config = self.accelerator.parallelism_config
            if (
                parallelism_config is not None
                and parallelism_config.sp_backend == "deepspeed"
                and parallelism_config.sp_enabled
                and self.model.training
            ):
                # Ulysses sequence parallelism reduces the model's own `loss` across ranks, which includes the aux loss
                loss, outputs = super().compute_loss(
                    model,
                    {**inputs, "fused_lm_head": True, "router_aux_loss_coef": self.router_aux_loss_coef},
                    return_outputs=True,
                    num_items_in_batch=num_items_in_batch,
                )
            else:
                if self.compute_loss_func is not None:
                    # `compute_loss_func` receives the model's own outputs, with the logits; the fused outputs only feed
                    # the metrics
                    loss = self.compute_loss_func(
                        model(**logits_inputs), inputs.get("labels"), num_items_in_batch=num_items_in_batch
                    )
                    with torch.no_grad():
                        outputs = model(**inputs, fused_lm_head=True)
                elif self.label_smoother is not None and self.args.loss_type == "nll":
                    # Label smoothing needs the full logits; the fused outputs only feed the metrics
                    # `LabelSmoother` takes `num_items_in_batch` since transformers 5.15.0
                    kwargs = {}
                    if Version(transformers.__version__) >= Version("5.15.0"):
                        kwargs["num_items_in_batch"] = num_items_in_batch
                    loss = self.label_smoother(model(**logits_inputs), inputs["labels"], shift_labels=True, **kwargs)
                    with torch.no_grad():
                        outputs = model(**inputs, fused_lm_head=True)
                else:
                    outputs = model(**inputs, fused_lm_head=True)
                    per_token_loss = -outputs.log_probs  # zero on ignored positions
                    if self.args.loss_type == "dft":
                        # DFT: https://huggingface.co/papers/2508.05629
                        per_token_loss = per_token_loss * outputs.log_probs.exp().detach()
                    num_tokens = outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
                    # Clamped so that a batch without trainable tokens reduces to a finite zero rather than `0 / 0`
                    loss = per_token_loss.sum() / torch.as_tensor(num_tokens).clamp(min=1)
                    if self.aux_loss_enabled:
                        weighted_aux_loss = self.router_aux_loss_coef * outputs.aux_loss
                # Like `Trainer.compute_loss`: `num_items_in_batch` counts the tokens of every rank, and DDP averages
                # the gradients across ranks
                if self.args.average_tokens_across_devices and num_items_in_batch is not None:
                    loss = loss * (self.accelerator.num_processes // self.get_tp_size())
                # The MoE aux loss is a per-micro-batch mean that DDP averages across ranks. With `num_items_in_batch`,
                # `Trainer` leaves gradient accumulation to the loss, so average it over the accumulation steps
                if weighted_aux_loss is not None:
                    steps = self.current_gradient_accumulation_steps if num_items_in_batch is not None else 1
                    loss = loss + weighted_aux_loss / steps
        except ValueError as e:
            if "Image features and image tokens do not match" in str(e) and self.args.max_length is not None:
                raise ValueError(
                    f"The current `max_length` ({self.args.max_length}) is too short and causes image placeholder "
                    f"tokens in `input_ids` to be truncated, while the corresponding image features remain intact. "
                    f"Please increase `max_length` or set it to `None` to disable truncation."
                ) from e
            raise

        # Entropy and token accuracy. Both are zero on ignored positions, including prompt-learning virtual tokens.
        num_valid = self.accelerator.gather_for_metrics(outputs.label_mask.sum()).sum()
        entropy_sum = self.accelerator.gather_for_metrics(outputs.entropy.detach().sum()).sum()
        num_correct = self.accelerator.gather_for_metrics(outputs.is_top1.sum()).sum()
        self._metrics[mode]["entropy"].append((entropy_sum / num_valid).item() if num_valid > 0 else 0.0)
        self._metrics[mode]["mean_token_accuracy"].append((num_correct / num_valid).item() if num_valid > 0 else 0.0)

        if mode == "train":
            # When using padding-free, the attention_mask is not present in the inputs, instead we have cu_seq_lens_q,
            # cu_seq_lens_k, and max_length_k, max_length_q and position_ids.
            if "attention_mask" in inputs:
                num_tokens_in_batch = self.accelerator.gather_for_metrics(inputs["attention_mask"].sum()).sum().item()
            elif "position_ids" in inputs:
                local_num_tokens = torch.tensor(inputs["position_ids"].numel(), device=inputs["position_ids"].device)
                num_tokens_in_batch = self.accelerator.gather_for_metrics(local_num_tokens).sum().item()
            else:
                raise ValueError("Expected `'attention_mask'` or `'position_ids'` in inputs.")
            self._total_train_tokens += num_tokens_in_batch // self._tp_size
        self._metrics[mode]["num_tokens"] = [self._total_train_tokens]

        # Log auxiliary loss if enabled
        if self.aux_loss_enabled:
            aux_loss = outputs.aux_loss
            aux_loss = self.accelerator.gather_for_metrics(aux_loss).mean().item()
            self._metrics[mode]["aux_loss"].append(aux_loss)

        if return_outputs:
            warnings.warn(
                "`return_outputs=True`, and the logits it passes to `compute_metrics` and "
                "`preprocess_logits_for_metrics`, are deprecated and will be removed in v2.0.0. The fused LM head does "
                "not build the logits, so they are recomputed with an extra forward pass.",
                FutureWarning,
                stacklevel=2,
            )
            with torch.no_grad():
                outputs = model(**logits_inputs)
        return (loss, outputs) if return_outputs else loss

    # During eval, Trainer calls prediction_step, which asks `compute_loss` for the outputs even when only the loss is
    # needed. Ask for them only when the logits are, since they take an extra forward pass.
    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys: list[str] | None = None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad(), self.compute_loss_context_manager():
            if prediction_loss_only:
                loss = self.compute_loss(model, inputs, return_outputs=False)
                logits, labels = None, None
            else:
                loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
                logits, labels = outputs.logits, inputs.get("labels")
        return loss, logits, labels

    # Override training step to add activation offloading context.
    def training_step(self, *args, **kwargs):
        with self.maybe_activation_offload_context:
            return super().training_step(*args, **kwargs)

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}  # average the metrics

        # This method can be called both in training and evaluation. When called from `Trainer.evaluate`, the keys in
        # `logs` start with its `metric_key_prefix` ("eval", or "eval_<name>" for each dataset of a dict `eval_dataset`):
        # read it from "<metric_key_prefix>_runtime", the shortest key ending in "_runtime", and add it to `metrics`.
        if mode == "eval":
            prefix = min(
                (key.removesuffix("_runtime") for key in logs if key.endswith("_runtime")), key=len, default="eval"
            )
            metrics = {f"{prefix}_{key}": val for key, val in metrics.items()}

        logs.update(metrics)
        super().log(logs, start_time)
        self._metrics[mode].clear()

    # Ensure the model card is saved along with the checkpoint
    def _save_checkpoint(self, model, trial):
        if self.args.hub_model_id is None:
            model_name = Path(self.args.output_dir).name
        else:
            model_name = self.args.hub_model_id.split("/")[-1]
        self.create_model_card(model_name=model_name)
        super()._save_checkpoint(model, trial)
