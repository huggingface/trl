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
import re
import textwrap
from pathlib import Path

import pytest
import transformers
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from packaging.version import Version
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoProcessor, AutoTokenizer

from trl import clone_chat_template
from trl.chat_template_utils import (
    _CHAT_TEMPLATES_DIR,
    _SUPPORTS_PARSE_RESPONSE_TOOLS,
    _SUPPORTS_RESPONSE_TEMPLATE,
    add_response_schema,
    cohere2_chat_template,
    cohere_chat_template,
    cohere_training_chat_template,
    deepseek_r1_distill_v2_chat_template,
    deepseekv3_v3_chat_template,
    deepseekv3_v4_chat_template,
    deepseekv3_v5_chat_template,
    deepseekv3_v6_chat_template,
    deepseekv4_1_flash_1017_chat_template,
    deepseekv4_1_flash_chat_template,
    gemma4_v2_chat_template,
    gemma4_v3_chat_template,
    gemma4_v4_chat_template,
    gemma4_v5_chat_template,
    gemma4_v6_chat_template,
    gemma4_v7_chat_template,
    gemma4_v8_chat_template,
    gemma4_v9_chat_template,
    gemma4_v10_chat_template,
    get_chat_template_end_of_turn_token_id,
    get_training_chat_template,
    glm4_7_chat_template,
    glm5_1_chat_template,
    glm5_2_chat_template,
    glm5_3_chat_template,
    glm5_3_flash_v2_chat_template,
    glm5_3_flash_v3_chat_template,
    glm5_3_v2_chat_template,
    glm5_chat_template,
    has_generation_markers,
    is_chat_template_prefix_preserving,
    is_chat_template_stop_token_trained,
    laguna_chat_template,
    laguna_v2_chat_template,
    laguna_v3_chat_template,
    laguna_v4_chat_template,
    lfm2_2_5_chat_template,
    lfm2_2_5_v2_chat_template,
    lfm2_2_5_v4_chat_template,
    lfm2_2_5_v5_chat_template,
    lfm2_2_5_vl_v2_chat_template,
    lfm2_chat_template,
    lfm2_v2_chat_template,
    lfm2_v3_chat_template,
    lfm3_v2_chat_template,
    llama3_1_v2_chat_template,
    mistral_large_4_v2_chat_template,
    mistral_medium_3_5_chat_template,
    mistral_medium_3_5_v2_chat_template,
    mistral_v2_chat_template,
    mistral_v3_chat_template,
    muse_glimmer_chat_template,
    muse_glimmer_v2_chat_template,
    muse_spark_chat_template,
    muse_spark_v2_chat_template,
    muse_spark_v3_chat_template,
    olmo3_instruct_chat_template,
    olmo3_instruct_v2_chat_template,
    olmo3_instruct_v3_chat_template,
    olmo3_think_chat_template,
    olmo3_think_v2_chat_template,
    olmo3_think_v3_chat_template,
    parse_response,
    phi4_chat_template,
    phi4_mini_chat_template,
    phi4_mini_reasoning_chat_template,
    qwen2_5_base_chat_template,
    qwen2_5_v2_chat_template,
    qwen2_base_chat_template,
    qwen3_6_chat_template,
    qwen3_6_v2_chat_template,
    qwen3_8_chat_template,
    qwen3_8_v2_chat_template,
    qwen3_coder_v2_chat_template,
    qwen3_instruct_2507_v2_chat_template,
    qwen3_template,
    qwen3_thinking_2507_chat_template,
    qwen3_v2_chat_template,
    smollm2_chat_template,
    smollm3_v2_chat_template,
    smolvlm_chat_template,
    supports_tool_calling,
)
from trl.data_utils import prepare_multimodal_messages

from .testing_utils import MODEL_REVISIONS, TrlTestCase, require_response_parsing, require_vision


def multiply(a: int, b: int) -> int:
    """
    Multiplies two integers.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a * b


def addition(a: int, b: int) -> int:
    """
    Adds two integers.

    Args:
        a: The first integer.
        b: The second integer.
    """
    return a + b


def get_weather(zip_code: str, days: int, threshold: float, metric: bool, fields: list[str]) -> str:
    """
    Gets the weather forecast.

    Args:
        zip_code: The zip code of the location.
        days: The number of days to forecast.
        threshold: The rain probability above which rain is reported.
        metric: Whether to use metric units.
        fields: The fields to report.
    """
    return "sunny"


# GLM templates have no end-of-turn token: the training template closes the final assistant turn with the role marker
# that would open the next turn
_GLM_TOKENIZER_NAMES = (
    "trl-internal-testing/tiny-Glm4MoeForCausalLM",
    ("trl-internal-testing/tiny-Glm4MoeForCausalLM", glm4_7_chat_template),
    ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_chat_template),
    ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_1_chat_template),
    ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_2_chat_template),
    ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_3_chat_template),
    ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_3_v2_chat_template),
    "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
    ("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", glm5_3_flash_v2_chat_template),
    ("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", glm5_3_flash_v3_chat_template),
)


class TestCloneChatTemplate(TrlTestCase):
    def test_clone(self):
        # This tokenizer doesn't have a chat_template by default
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        # This one has a chat_template by default
        source = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        _, modified_tokenizer, _ = clone_chat_template(model, tokenizer, source)

        # Check if special tokens are correctly set
        assert modified_tokenizer.eos_token == "<|im_end|>"

    def test_clone_with_resize(self):
        # This tokenizer doesn't have a chat_template by default
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        # This one has a chat_template by default
        source = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        modified_model, modified_tokenizer, _ = clone_chat_template(
            model, tokenizer, source, resize_to_multiple_of=123
        )

        # Check that the input embeddings have been resized to a multiple of 123
        assert (modified_model.vocab_size % 123) == 0
        # Check that the input embeddings size matches the tokenizer vocabulary size
        assert model.vocab_size == len(modified_tokenizer.vocab)

    def test_clone_with_resize_and_extra_tokens_already_in_vocab(self):
        # This tokenizer doesn't have a chat_template by default
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        # This one has a chat_template by default
        source = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # This will add <extra_id_0>, <extra_id_1>, ... to the tokenizer
        modified_model, modified_tokenizer, _ = clone_chat_template(
            model, tokenizer, source, resize_to_multiple_of=123
        )
        # Try if we can resize a tokenizer that already has extra these extra tokens
        modified_model, modified_tokenizer, _ = clone_chat_template(
            modified_model, modified_tokenizer, source, resize_to_multiple_of=124
        )

        # Check that the input embeddings have been resized to a multiple of 123
        assert (modified_model.vocab_size % 124) == 0
        # Check that the input embeddings size matches the tokenizer vocabulary size
        assert model.vocab_size == len(modified_tokenizer.vocab)

    def test_apply_new_chat_template(self):
        # This tokenizer doesn't have a chat_template by default
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        model = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-GPT2LMHeadModel")
        # This one has a chat_template by default
        source = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        _, modified_tokenizer, _ = clone_chat_template(model, tokenizer, source)
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi, how can I help you?"},
        ]
        prompt = modified_tokenizer.apply_chat_template(messages, tokenize=False)

        assert (
            prompt
            == "<|im_start|>system\nYou are helpful<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi, how can I help you?<|im_end|>\n"
        )

    def test_clone_with_sequence_classification_model(self):
        # This tokenizer doesn't have a chat_template by default
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-GPTNeoXForSequenceClassification")
        model = AutoModelForSequenceClassification.from_pretrained(
            "trl-internal-testing/tiny-GPTNeoXForSequenceClassification"
        )
        # This one has a chat_template by default
        source = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        _, modified_tokenizer, _ = clone_chat_template(model, tokenizer, source)

        # Check if special tokens are correctly set
        assert modified_tokenizer.eos_token == "<|im_end|>"


@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Response parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
class TestAddResponseSchema:
    @pytest.mark.parametrize(
        "tokenizer_name",
        [
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                id="glm-moe-dsa",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="Later GLM templates only get a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GptOssForCausalLM",
                id="gpt-oss",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Upstream bug in response parsing (see #5753; fixed in transformers#45166)",
                    strict=True,
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                id="laguna",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="Laguna only gets a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM",
                id="lfm2",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2 reuses the new-style response template of LFM2.5, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                id="lfm2.5",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                id="lfm2.5-moe",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                id="nemotron3-nano",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                id="nemotron3-super",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                id="nemotron3-ultra",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                id="nemotron3.5-lightning",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
            pytest.param("trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", id="qwen3-coder-next"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
        ],
    )
    def test_add_response_schema(self, tokenizer_name):
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokenizer = add_response_schema(tokenizer)
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {
                "role": "assistant",
                "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}],
            },
        ]
        prefix = tokenizer.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        response = text[len(prefix) :]
        # Here, we just test that the parsing doesn't raise an error.
        # The correctness of the parsing is tested in TestParseResponse
        # The new-style `response_template` parser requires the prompt prefix; the legacy `response_schema` parser
        # does not accept a `prefix=` argument.
        if _SUPPORTS_RESPONSE_TEMPLATE:
            tokenizer.parse_response(response, prefix=prefix)
        else:
            tokenizer.parse_response(response)

    @pytest.mark.parametrize(
        "tokenizer_name, chat_template",
        [
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM",
                lfm2_v2_chat_template,
                id="lfm2-v2",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2 reuses the new-style response template of LFM2.5, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                lfm2_2_5_chat_template,
                id="lfm2.5-v1",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                lfm2_2_5_v2_chat_template,
                id="lfm2.5-v2",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                lfm2_2_5_v4_chat_template,
                id="lfm2.5-v4",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                lfm2_2_5_vl_v2_chat_template,
                id="lfm2.5-vl-v2",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", qwen2_5_base_chat_template, id="qwen2.5-base"
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", qwen2_5_v2_chat_template, id="qwen2.5-v2"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_v2_chat_template, id="qwen3-v2"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507",
                qwen3_instruct_2507_v2_chat_template,
                id="qwen3-instruct-2507-v2",
            ),
        ],
    )
    def test_add_response_schema_template_revision(self, tokenizer_name, chat_template):
        # Same tiny model, with the chat template of a later Hub revision
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        tool_calls = [
            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris (FR), France"}}},
        ]
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        )
        text = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
        response = text.input_ids[len(prefix.input_ids) :]
        parsed = parse_response(tokenizer, response, prefix=prefix.input_ids)
        assert parsed == messages[-1]

    @pytest.mark.parametrize(
        "tokenizer_name, chat_template",
        [
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", None, id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_coder_v2_chat_template, id="qwen3-coder-v2"
            ),
            pytest.param("trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", None, id="qwen3-coder-next"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_6_v2_chat_template, id="qwen3.6-v2"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_8_v2_chat_template, id="qwen3.8-v2"),
        ],
    )
    def test_add_response_schema_qwen3_xml_tool_calls(self, tokenizer_name, chat_template):
        # Without the tools' schema, XML argument values parse back as strings, so the arguments here are strings
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:  # Qwen3 release without a tiny model of its own
            tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        tool_calls = [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris, France"}}},
            {"type": "function", "function": {"name": "get_time", "arguments": {"city": "Lyon", "zone": "CET"}}},
        ]
        messages = [
            {"role": "user", "content": "What is the weather in Paris and the time in Lyon?"},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        )
        text = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
        response = text.input_ids[len(prefix.input_ids) :]
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == messages[-1]

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(None, id="lfm2.5-moe"),
            pytest.param(lfm2_2_5_v5_chat_template, id="lfm2.5-v5"),
        ],
    )
    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("</think>12<|im_end|>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "Hmmm.</think>12<|im_end|>",
                {"role": "assistant", "thinking": "Hmmm.", "content": "12"},
                id="thinking",
            ),
            pytest.param(
                "Hmmm.</think><|tool_call_start|>[multiply(a=3, b=4), get_weather(city='Paris', fields=[\"rain\"])]"
                "<|tool_call_end|><|im_end|>",
                {
                    "role": "assistant",
                    "thinking": "Hmmm.",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
                        {
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": {"city": "Paris", "fields": ["rain"]}},
                        },
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_lfm2_5_think_prefill(self, chat_template, completion, expected):
        # The later LFM2.5 generation prompts end with `<think>`, so the model's output starts inside the reasoning
        # block, and closes it right away when it skips reasoning. Rendered history turns have no such prefill, so the
        # completion can't be sliced off a rendered conversation.
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5")
        if chat_template is not None:  # later Hub revision
            tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is 3*4?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        parsed = parse_response(tokenizer, response, prefix=prefix.input_ids)
        assert parsed == expected

    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("<think></think>\n12<|user|>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "<think></think>\n<tool_call>multiply\n<arg_key>a</arg_key>\n<arg_value>3</arg_value>\n"
                "<arg_key>b</arg_key>\n<arg_value>4</arg_value>\n</tool_call><|observation|>",
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    def test_add_response_schema_glm4moe_end_of_turn(self, completion, expected):
        # GLM-4-MoE has no end-of-turn token: the model stops on the next role marker, `<|observation|>` after tool
        # calls, otherwise `<|user|>`. Rendered history turns don't end with it, so the completion can't be sliced off a
        # rendered conversation.
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Glm4MoeForCausalLM")
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is 3*4?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        parsed = parse_response(tokenizer, response, prefix=prefix.input_ids, tools=[multiply])
        assert parsed == expected

    @pytest.mark.parametrize(
        "tokenizer_name, chat_template",
        [
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", glm4_7_chat_template, id="glm4.7"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_chat_template,
                id="glm5",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_1_chat_template,
                id="glm5.1",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_2_chat_template,
                id="glm5.2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_3_chat_template,
                id="glm5.3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_3_v2_chat_template,
                id="glm5.3-v2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", None, id="glm5.3-flash"),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                glm5_3_flash_v2_chat_template,
                id="glm5.3-flash-v2",
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                glm5_3_flash_v3_chat_template,
                id="glm5.3-flash-v3",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("</think>12<|user|>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "Hmmm.</think>12<|user|>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
            pytest.param(
                "</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>"
                "<|observation|>",
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Later GLM templates only get a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_glm_think_prefill(self, tokenizer_name, chat_template, completion, expected):
        # Later GLM generation prompts end with `<think>`, which rendered turns without reasoning lack, so the
        # completion can't be sliced off a rendered conversation.
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:  # GLM release without a tiny model of its own
            tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is 3*4?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == expected

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(laguna_chat_template, id="laguna"),
            pytest.param(laguna_v2_chat_template, id="laguna-v2"),
            pytest.param(laguna_v3_chat_template, id="laguna-v3"),
            pytest.param(laguna_v4_chat_template, id="laguna-v4"),
        ],
    )
    @pytest.mark.parametrize("enable_thinking", [False, True])
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Laguna only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_laguna(self, chat_template, enable_thinking):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LagunaForCausalLM")
        tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        tool_calls = [
            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris (FR), France"}}},
        ]
        assistant = {"role": "assistant", "content": "Let me check.", "tool_calls": tool_calls}
        if enable_thinking:
            assistant["reasoning_content"] = "Hmmm."
        messages = [{"role": "user", "content": "What is 3*4?"}, assistant]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=enable_thinking
        )
        text = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, enable_thinking=enable_thinking
        )
        response = text.input_ids[len(prefix.input_ids) :]
        assert parse_response(tokenizer, response, prefix=prefix.input_ids, tools=[multiply]) == assistant

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(olmo3_instruct_chat_template, id="olmo3-instruct"),
            pytest.param(olmo3_instruct_v2_chat_template, id="olmo3-instruct-v2"),
            pytest.param(olmo3_instruct_v3_chat_template, id="olmo3-instruct-v3"),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="OLMo 3 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_olmo3(self, chat_template):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Olmo3ForCausalLM")
        tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        arguments = {"city": "Paris (FR), France", "days": [1, 2], "options": {"unit": "a, b=c"}, "hourly": True}
        tool_calls = [
            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": arguments}},
        ]
        assistant = {"role": "assistant", "content": "Let me check.", "tool_calls": tool_calls}
        messages = [{"role": "user", "content": "What is 3*4?"}, assistant]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        )
        text = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True)
        response = text.input_ids[len(prefix.input_ids) :]
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == assistant

    @pytest.mark.parametrize(
        "completion",
        [
            pytest.param(
                '<function_calls>\nmultiply(a=3, b=4)\nget_weather(city="Paris")\n</function_calls><|im_end|>',
                id="newlines",
            ),
            pytest.param(
                '<function_calls> multiply(a=3, b=4) \n get_weather(city="Paris") </function_calls><|im_end|>',
                id="spaces",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="OLMo 3 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_olmo3_whitespace_around_calls(self, completion):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Olmo3ForCausalLM")
        tokenizer.chat_template = olmo3_instruct_chat_template
        tokenizer = add_response_schema(tokenizer)
        prefix = tokenizer.apply_chat_template(
            [{"role": "user", "content": "What is 3*4?"}], add_generation_prompt=True, tokenize=True, return_dict=True
        )
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
                {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
            ],
        }

    @pytest.mark.parametrize("enable_thinking", [False, True])
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="MiniCPM5 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_minicpm5(self, enable_thinking):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5")
        tokenizer = add_response_schema(tokenizer)
        # The template wraps this text in CDATA, so its tags don't end the argument or the call
        text = "    <function>\n  <param>a & b</param>\n</function>\n"
        arguments = {"path": "a.xml", "text": text, "tags": ["draft", "it's"], "options": {"mode": "w"}}
        tool_calls = [
            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
            {"type": "function", "function": {"name": "write_file", "arguments": arguments}},
            {"type": "function", "function": {"name": "list_files", "arguments": {}}},
        ]
        assistant = {"role": "assistant", "content": "Let me check.", "tool_calls": tool_calls}
        if enable_thinking:
            assistant["reasoning_content"] = "Hmmm."
        messages = [{"role": "user", "content": "What is 3*4?"}, assistant]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=enable_thinking
        )
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, return_dict=True, enable_thinking=enable_thinking
        )
        response = rendered.input_ids[len(prefix.input_ids) :]
        assert parse_response(tokenizer, response, prefix=prefix.input_ids, tools=[multiply]) == assistant

    @pytest.mark.parametrize(
        "texts",
        [
            pytest.param(["x", "a[b[0]]>1"], id="end-marker-outside-cdata"),
            pytest.param(["</function> <![CDATA[", "x"], id="start-marker-inside-cdata"),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="MiniCPM5 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_minicpm5_cdata_markers(self, texts):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5")
        tokenizer = add_response_schema(tokenizer)
        tool_calls = [
            {"type": "function", "function": {"name": "write_file", "arguments": {"text": text}}} for text in texts
        ]
        messages = [
            {"role": "user", "content": "Write the files."},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ]
        prefix = tokenizer.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True, enable_thinking=False
        )
        rendered = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, enable_thinking=False)
        response = rendered.input_ids[len(prefix.input_ids) :]
        assert parse_response(tokenizer, response, prefix=prefix.input_ids)["tool_calls"] == tool_calls

    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="MiniCPM5 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_minicpm5_eos_token(self):
        # MiniCPM5 also stops on `</s>`, which is an HTML tag too: only the last one ends the turn
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5")
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is 3*4?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer("<s>11</s> 12</s>", add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == {
            "role": "assistant",
            "content": "<s>11</s> 12",
        }

    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("12<｜end▁of▁sentence｜>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "Hmmm.</think>\n\n12<｜end▁of▁sentence｜>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
            pytest.param(
                "Hmmm.</think>\n\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
                '```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>'
                'get_weather\n```json\n{"city": "Lyon"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>',
                {
                    "role": "assistant",
                    "reasoning_content": "Hmmm.",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lyon"}}},
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_deepseekv3_string_tool_arguments(self, completion, expected):
        # The template only renders string tool-call arguments, so the completion can't be sliced off a rendered
        # conversation with the dict arguments the parser returns.
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is the weather in Paris and Lyon?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == expected

    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_deepseekv3_after_tool_outputs(self):
        # After tool outputs the prompt has no `<think>` pre-fill, so the model opens the reasoning block itself
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        tokenizer = add_response_schema(tokenizer)
        messages = [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
                ],
            },
            {"role": "tool", "content": "sunny"},
        ]
        prefix = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            chat_template=get_training_chat_template(tokenizer),
        )
        response = tokenizer(
            "<think>\nHmmm.\n</think>\n\nIt is sunny.<｜end▁of▁sentence｜>", add_special_tokens=False
        ).input_ids
        expected = {"role": "assistant", "reasoning_content": "Hmmm.", "content": "It is sunny."}
        assert parse_response(tokenizer, response, prefix=prefix) == expected

    @pytest.mark.parametrize(
        "tokenizer_name",
        [
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", id="deepseek-v3-0528"),
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v4_chat_template), id="deepseek-v3-v4"
            ),
        ],
    )
    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("12<｜end▁of▁sentence｜>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "<think>\nHmmm.\n</think>\n\n12<｜end▁of▁sentence｜>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
            pytest.param(
                "<think>\nHmmm.\n</think>\n\n<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_weather\n"
                '```json\n{"city": "Paris"}\n```<｜tool▁call▁end｜>\n<｜tool▁call▁begin｜>function<｜tool▁sep｜>'
                'get_weather\n```json\n{"city": "Lyon"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>',
                {
                    "role": "assistant",
                    "reasoning_content": "Hmmm.",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lyon"}}},
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_deepseekv3_without_think_prefill(self, tokenizer_name, completion, expected):
        # The prompt ends with `<｜Assistant｜>`, so the model opens the reasoning block itself
        tokenizer_name, chat_template = tokenizer_name if isinstance(tokenizer_name, tuple) else (tokenizer_name, None)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:  # DeepSeek-V3-0324 has no tiny model of its own
            tokenizer.chat_template = chat_template
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is the weather in Paris and Lyon?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == expected

    @pytest.mark.parametrize(
        "thinking, completion, expected",
        [
            pytest.param(False, "12<｜end▁of▁sentence｜>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                True,
                "Hmmm.</think>12<｜end▁of▁sentence｜>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
            pytest.param(
                False,
                '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}<｜tool▁call▁end｜>'
                '<｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Lyon"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
                "<｜end▁of▁sentence｜>",
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Lyon"}}},
                    ],
                },
                id="tool_calls",
            ),
            pytest.param(
                False,
                'Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>{"city": "Paris"}'
                "<｜tool▁call▁end｜><｜tool▁calls▁end｜><｜end▁of▁sentence｜>",
                {
                    "role": "assistant",
                    "content": "Let me check.",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}},
                    ],
                },
                id="content_and_tool_calls",
            ),
        ],
    )
    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(deepseekv3_v5_chat_template, id="deepseek-v3-v5"),
            pytest.param(deepseekv3_v6_chat_template, id="deepseek-v3-v6"),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3.1 and V3.2-Exp response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_deepseekv3_v5(self, chat_template, thinking, completion, expected):
        # The generation prompt pre-fills `</think>`, or `<think>` with `thinking=True`
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        tokenizer.chat_template = chat_template  # DeepSeek-V3.1 and V3.2-Exp have no tiny model of their own
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is the weather in Paris and Lyon?"}]
        prefix = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, thinking=thinking
        )
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == expected

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(deepseekv3_v5_chat_template, id="deepseek-v3-v5"),
            pytest.param(deepseekv3_v6_chat_template, id="deepseek-v3-v6"),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="DeepSeek-V3.1 and V3.2-Exp response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_deepseekv3_v5_after_tool_outputs(self, chat_template):
        # After tool outputs the template adds no generation prompt, so the model continues right after them
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        tokenizer.chat_template = chat_template  # DeepSeek-V3.1 and V3.2-Exp have no tiny model of their own
        tokenizer = add_response_schema(tokenizer)
        messages = [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
                ],
            },
            {"role": "tool", "content": "sunny"},
        ]
        prefix = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
            chat_template=get_training_chat_template(tokenizer),
        )
        response = tokenizer("It is sunny.<｜end▁of▁sentence｜>", add_special_tokens=False).input_ids
        expected = {"role": "assistant", "content": "It is sunny."}
        assert parse_response(tokenizer, response, prefix=prefix) == expected

    @pytest.mark.parametrize(
        "completion, expected",
        [
            pytest.param("\n</think>\n\n12<|im_end|>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                "Hmmm.\n</think>\n\n12<|im_end|>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
            pytest.param(
                'Hmmm.\n</think>\n\n<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call><|im_end|>',
                {
                    "role": "assistant",
                    "reasoning_content": "Hmmm.",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
                    ],
                },
                id="tool_calls",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Qwen3-Thinking-2507 only gets a new-style response template, which requires transformers>=5.13",
    )
    def test_add_response_schema_qwen3_thinking_2507_think_prefill(self, completion, expected):
        # The generation prompt pre-fills `<think>\n`, which rendered turns without reasoning lack, so the completion
        # can't be sliced off a rendered conversation.
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        tokenizer.chat_template = qwen3_thinking_2507_chat_template
        tokenizer = add_response_schema(tokenizer)
        messages = [{"role": "user", "content": "What is 3*4?"}]
        prefix = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True)
        response = tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(tokenizer, response, prefix=prefix.input_ids) == expected

    @pytest.mark.parametrize(
        "processor_name",
        [
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
                id="gemma4",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="Gemma 4 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                id="glm5.3-flash",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink", id="qwen3.5-nothink"),
            pytest.param("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think", id="qwen3.5-think"),
            pytest.param("trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6", id="qwen3.6-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", id="qwen3.8"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
                id="qwen4-exp",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.16.0"),
                    reason="Qwen4-Exp models were introduced in transformers-5.16.0",
                ),
            ),
        ],
    )
    @require_vision
    def test_add_response_schema_vlm(self, processor_name):
        # For VLM processors, `add_response_schema` must set the template/schema on the inner tokenizer, since
        # `parse_response` is a tokenizer method that reads `self.response_template` / `self.response_schema` from the
        # tokenizer instance. Which attribute is set depends on the installed transformers version.
        processor = AutoProcessor.from_pretrained(processor_name)
        processor = add_response_schema(processor)
        if _SUPPORTS_RESPONSE_TEMPLATE:
            assert processor.tokenizer.response_template is not None
        else:
            assert processor.tokenizer.response_schema is not None
        messages = [
            {"role": "user", "content": [{"type": "text", "text": "What is 3*4?"}]},
            {
                "role": "assistant",
                # "content" is required here because VLM processors crash on tokenize=True without it
                # (KeyError in processing_utils.py). See huggingface/transformers#45290.
                "content": [{"type": "text", "text": ""}],
                "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}],
            },
        ]
        prefix = processor.apply_chat_template(messages[:1], tokenize=False, add_generation_prompt=True)
        text = processor.apply_chat_template(messages, tokenize=False)
        response = text[len(prefix) :]
        # Here, we just test that the parsing doesn't raise an error.
        # The correctness of the parsing is tested in TestParseResponse
        # The new-style `response_template` parser requires the prompt prefix; the legacy `response_schema` parser
        # does not accept a `prefix=` argument.
        if _SUPPORTS_RESPONSE_TEMPLATE:
            processor.tokenizer.parse_response(response, prefix=prefix)
        else:
            processor.tokenizer.parse_response(response)

    @pytest.mark.parametrize(
        "processor_name, chat_template",
        [
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v2_chat_template, id="gemma4-v2"
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v3_chat_template, id="gemma4-v3"
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v4_chat_template, id="gemma4-v4"
            ),
            pytest.param(
                "trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v5_chat_template, id="gemma4-v5"
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Gemma 4 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    @require_vision
    def test_add_response_schema_vlm_template_revision(self, processor_name, chat_template):
        # Same tiny model, with the chat template of another Hub revision
        processor = AutoProcessor.from_pretrained(processor_name)
        processor.chat_template = chat_template
        processor = add_response_schema(processor)
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages)
        prefix = processor.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids[0]
        text = processor.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids[0]
        parsed = parse_response(processor.tokenizer, text[len(prefix) :], prefix=prefix)
        assert parsed == expected

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(gemma4_v6_chat_template, id="gemma4-v6"),
            pytest.param(gemma4_v7_chat_template, id="gemma4-v7"),
            pytest.param(gemma4_v8_chat_template, id="gemma4-v8"),
            pytest.param(gemma4_v9_chat_template, id="gemma4-v9"),
            pytest.param(gemma4_v10_chat_template, id="gemma4-v10"),
            # Re-uploads may add or drop the trailing newline (#8502)
            pytest.param(gemma4_v10_chat_template.removesuffix("\n"), id="gemma4-v10-no-trailing-newline"),
        ],
    )
    @pytest.mark.parametrize(
        "enable_thinking, completion, expected",
        [
            pytest.param(False, "12<turn|>", {"role": "assistant", "content": "12"}, id="content"),
            pytest.param(
                False,
                "<|tool_call>call:multiply{a:3,b:4}<tool_call|><|tool_response>",
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}
                    ],
                },
                id="tool_calls",
            ),
            pytest.param(
                True,
                "<|channel>thought\nHmmm.<channel|>12<turn|>",
                {"role": "assistant", "reasoning_content": "Hmmm.", "content": "12"},
                id="reasoning",
            ),
        ],
    )
    @pytest.mark.skipif(
        not _SUPPORTS_RESPONSE_TEMPLATE,
        reason="Gemma 4 response parsing is only provided as a new-style response template, which requires transformers>=5.13",
    )
    @require_vision
    def test_add_response_schema_gemma4_empty_thought_template_revision(
        self, chat_template, enable_thinking, completion, expected
    ):
        # Without thinking, the generation prompt pre-fills an empty thought channel that rendered history turns lack,
        # so the completion can't be sliced off a rendered conversation.
        processor = AutoProcessor.from_pretrained("trl-internal-testing/tiny-Gemma4ForConditionalGeneration")
        processor.chat_template = chat_template
        processor = add_response_schema(processor)
        messages = prepare_multimodal_messages([{"role": "user", "content": "What is 3*4?"}])
        prefix = processor.apply_chat_template(
            messages, add_generation_prompt=True, enable_thinking=enable_thinking, tokenize=True, return_dict=True
        ).input_ids[0]
        response = processor.tokenizer(completion, add_special_tokens=False).input_ids
        assert parse_response(processor.tokenizer, response, prefix=prefix) == expected


class TestAddResponseSchemaTrainingTemplate:
    @pytest.mark.parametrize(
        "name",
        sorted(path.name.removesuffix("_training.jinja") for path in _CHAT_TEMPLATES_DIR.glob("*_training.jinja")),
    )
    def test_add_response_schema_training_template(self, name):
        # The training variant renders a generated turn like the original, so it gets the same parser, or fails the
        # same way when the original isn't parsed
        original = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        original.chat_template = (_CHAT_TEMPLATES_DIR / f"{name}.jinja").read_text(encoding="utf-8")
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        tokenizer.chat_template = (_CHAT_TEMPLATES_DIR / f"{name}_training.jinja").read_text(encoding="utf-8")
        try:
            original = add_response_schema(original)
        except ValueError as error:
            with pytest.raises(ValueError, match=re.escape(str(error))):
                add_response_schema(tokenizer)
            return
        tokenizer = add_response_schema(tokenizer)
        if _SUPPORTS_RESPONSE_TEMPLATE:
            assert tokenizer.response_template == original.response_template
        else:
            assert tokenizer.response_schema == original.response_schema


class TestSupportsToolCalling:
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
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM", id="deepseek-v3"),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", id="deepseek-v3-0528"),
            pytest.param(
                "trl-internal-testing/tiny-DiffusionGemmaForBlockDiffusion",
                id="diffusion-gemma",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.11.0"),
                        reason="DiffusionGemma was introduced in transformers 5.11.0",
                    ),
                ],
            ),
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
                "trl-internal-testing/tiny-InklingForConditionalGeneration",
                id="inkling",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.14.0"),
                        reason="Inkling was introduced in transformers-5.14.0",
                    ),
                ],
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
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                id="glm5.3-flash",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.18.0"),
                    reason="The tiny GLM-5.3-Flash model's indexed_attention layer type needs transformers-5.18.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                id="glm-moe-dsa",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", id="gpt-oss"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", id="granite-moe-hybrid"),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.9.0"),
                    reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
                ),
            ),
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
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
                id="lfm2.5-vl",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.0.0"),
                        reason="LFM2.5-VL requires transformers>=5.0.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm3ForCausalLM",
                id="lfm3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="LFM3 was introduced in transformers-5.23.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5", id="minicpm5"),
            pytest.param(
                "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
                id="mistral-large4",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.22.0"),
                        reason="Mistral Large 4 was introduced in transformers-5.22.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
                id="mistral3",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.0.0"),
                        reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
                id="muse-glimmer",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.15.0"),
                        reason="Muse Glimmer was introduced in transformers-5.15.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                id="nemotron3-nano",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                id="nemotron3-super",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                id="nemotron3-ultra",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                id="nemotron3.5-lightning",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM", id="qwen3"),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
            pytest.param("trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", id="qwen3-coder-next"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
                id="qwen3-vl",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Qwen3-VL was introduced in transformers-4.57.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
                id="qwen3.5-nothink",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
                id="qwen3.5-think",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
                id="qwen3.6-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
                id="qwen3.8",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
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
            pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", id="lfm2"),
            pytest.param(
                "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
                id="muse-spark",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.20.0"),
                        reason="Muse Spark Open was introduced in transformers-5.20.0",
                    ),
                ],
            ),
        ],
    )
    def test_supports_tool_calling(self, model_id):
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        assert supports_tool_calling(tokenizer) is True

    @pytest.mark.parametrize(
        "model_id",
        [
            # No chat template
            pytest.param("trl-internal-testing/tiny-BartModel", id="bart"),
            pytest.param("trl-internal-testing/tiny-GPT2LMHeadModel", id="gpt2"),
            pytest.param("trl-internal-testing/tiny-GPTNeoXForCausalLM", id="gpt-neox"),
            pytest.param("trl-internal-testing/tiny-GPTNeoXForSequenceClassification", id="gpt-neox-seq-cls"),
            pytest.param("trl-internal-testing/tiny-OPTForCausalLM", id="opt"),
            pytest.param("trl-internal-testing/tiny-T5ForConditionalGeneration", id="t5"),
            # TemplateError: rejects tool role sequence
            pytest.param("trl-internal-testing/tiny-CohereForCausalLM", id="cohere"),
            pytest.param("trl-internal-testing/tiny-FalconMambaForCausalLM", id="falcon-mamba"),
            pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", id="gemma"),
            pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", id="gemma2"),
            pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3"),
            pytest.param("trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2"),
            pytest.param("trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3"),
            pytest.param("trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", id="mistral0.1"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", id="mistral0.2"),
            pytest.param(
                ("trl-internal-testing/tiny-MistralForCausalLM-0.2", mistral_v3_chat_template), id="mistral-v3"
            ),
            pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm"),
            pytest.param(
                ("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", smolvlm_chat_template),
                id="smolvlm-v1",
            ),
            # TemplateError: requires tool call ids of 9 alphanumeric characters
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", id="mistral0.3"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", id="mistral-nemo"),
            # Silently drops both tool_calls and tool messages
            pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", id="cohere2"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", id="tinyllama"),
            pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava"),
            # Olmo3 uses a bespoke function-calling schema (a `functions`/`function_calls` string on the
            # message plus an `environment` role) instead of the standard `tools`/`tool_calls`/`tool`
            # interface, so a standard tool-calling conversation is silently dropped.
            pytest.param(
                "trl-internal-testing/tiny-Olmo3ForCausalLM",
                id="olmo3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Olmo 3 was introduced in transformers>=4.57.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", id="phi3"),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", id="phi3.5"),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", id="phimoe"),
            # The Phi-4 templates never read `tool_calls`
            pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", phi4_chat_template), id="phi4"),
            pytest.param(("trl-internal-testing/tiny-Phi3ForCausalLM-3", phi4_mini_chat_template), id="phi4-mini"),
            pytest.param(
                ("trl-internal-testing/tiny-Phi3ForCausalLM-3", phi4_mini_reasoning_chat_template),
                id="phi4-mini-reasoning",
            ),
            # Renders tool message content as plain text but drops assistant tool_calls
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", id="llama3"),
            # So does the launch Llama 3.1 revision, a copy of the Llama 3 template
            pytest.param(
                ("trl-internal-testing/tiny-LlamaForCausalLM-3.1", llama3_1_v2_chat_template), id="llama3.1-v2"
            ),
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", id="granite-moe"),
            pytest.param("trl-internal-testing/tiny-InternVLForConditionalGeneration", id="internvl"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", id="qwen2"),
            pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", id="smollm3"),
            # The earlier LFM2 revision renders `tools` into the system prompt and wraps tool message content in
            # <|tool_response_start|> / <|tool_response_end|>, but never reads `tool_calls`: the model is trained to
            # emit <|tool_call_start|> / <|tool_call_end|> as plain text inside `content`.
            pytest.param(("trl-internal-testing/tiny-Lfm2ForCausalLM", lfm2_chat_template), id="lfm2-v1"),
            # The LFM2-24B-A2B revision never reads `tool_calls` either
            pytest.param(("trl-internal-testing/tiny-Lfm2ForCausalLM", lfm2_v3_chat_template), id="lfm2-v3"),
            # DeepSeek-R1-Distill renders `tool_calls` only when `content` is `None`, and never closes a single-call
            # turn with `<｜tool▁calls▁end｜>`.
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", id="qwen2-r1-distill"),
            pytest.param(
                ("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", deepseek_r1_distill_v2_chat_template),
                id="qwen2-r1-distill-v2",
            ),
            # Same `tool_calls` rendering as DeepSeek-R1-Distill
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v3_chat_template), id="deepseek-v3-v3"
            ),
            # SmolLM2 never reads `tool_calls`
            pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", smollm2_chat_template), id="smollm2"),
            pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl"),
            pytest.param("trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl"),
        ],
    )
    def test_does_not_support_tool_calling(self, model_id):
        # A (model, chat template) pair stands for the same tiny model with the chat template of another Hub revision
        model_id, chat_template = model_id if isinstance(model_id, tuple) else (model_id, None)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if chat_template is not None:
            tokenizer.chat_template = chat_template
        assert supports_tool_calling(tokenizer) is False


class TestIsChatTemplatePrefixPreserving:
    def test_prefix_preserving_template(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        # docstyle-ignore
        tokenizer.chat_template = textwrap.dedent(r"""
        {%- for message in messages %}

        {%- if message.role == 'user' %}
            {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
        {%- elif message.role == 'assistant' %}
            {{- '<|im_start|>assistant\n' + message.content }}
            {%- if message.tool_calls %}
                {%- for tool_call in message.tool_calls %}
                    {%- if tool_call.function %}
                        {%- set tool_call = tool_call.function %}
                    {%- endif %}
                    {{- '<tool_call>' + tool_call.name + '</tool_call>' }}
                {%- endfor %}
            {%- endif %}
            {{- '<|im_end|>\n' }}
        {%- elif message.role == 'tool' %}
            {{- '<|im_start|>tool\n' + message.content + '<|im_end|>\n' }}
        {%- endif %}

        {%- endfor %}

        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
        {%- endif %}""")
        assert is_chat_template_prefix_preserving(tokenizer) is True

    def test_non_prefix_preserving_template(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        # The following template is quite typical of models like Qwen3 and GPT-OSS, where the thinking part (even
        # empty) is only present for last assistant message, which makes it non-prefix-preserving: appending a tool
        # message changes the earlier output.
        # docstyle-ignore
        tokenizer.chat_template = textwrap.dedent(r"""
        {%- if messages[0].role == 'system' %}
            {{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}
        {%- endif %}
        {%- set ns = namespace(last_query_index=messages|length - 1) %}
        {%- for message in messages[::-1] %}
            {%- set index = (messages|length - 1) - loop.index0 %}
            {%- if message.role == "user" and message.content is string %}
                {%- set ns.last_query_index = index %}
                {%- break %}
            {%- endif %}
        {%- endfor %}
        {%- for message in messages %}
            {%- set content = message.content if message.content is string else '' %}
            {%- if message.role == "user" or (message.role == "system" and not loop.first) %}
                {{- '<|im_start|>' + message.role + '\n' + content + '<|im_end|>\n' }}
            {%- elif message.role == "assistant" %}
                {%- set reasoning_content = '' %}
                {%- if message.reasoning_content is string %}
                    {%- set reasoning_content = message.reasoning_content %}
                {%- else %}
                    {%- if '</think>' in content %}
                        {%- set reasoning_content = content.split('</think>')[0].rstrip('\n').split('<think>')[-1].lstrip('\n') %}
                        {%- set content = content.split('</think>')[-1].lstrip('\n') %}
                    {%- endif %}
                {%- endif %}
                {%- if loop.index0 > ns.last_query_index %}
                    {%- if loop.last or (not loop.last and reasoning_content) %}
                        {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
                    {%- else %}
                        {{- '<|im_start|>' + message.role + '\n' + content }}
                    {%- endif %}
                {%- else %}
                    {{- '<|im_start|>' + message.role + '\n' + content }}
                {%- endif %}
                {%- if message.tool_calls %}
                    {%- for tool_call in message.tool_calls %}
                        {%- if tool_call.function %}
                            {%- set tool_call = tool_call.function %}
                        {%- endif %}
                        {{- '<tool_call>' + tool_call.name + '</tool_call>' }}
                    {%- endfor %}
                {%- endif %}
                {{- '<|im_end|>\n' }}
            {%- elif message.role == "tool" %}
                {{- '<|im_start|>tool\n' + content + '<|im_end|>\n' }}
            {%- endif %}
        {%- endfor %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
            {%- if enable_thinking is defined and enable_thinking is false %}
                {{- '<think>\n\n</think>\n\n' }}
            {%- endif %}
        {%- endif %}""")
        assert is_chat_template_prefix_preserving(tokenizer) is False

    def test_template_rejecting_dict_arguments(self):
        # DeepSeek-V3 concatenates tool-call arguments as strings, so the dict arguments trainers pass raise TypeError
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        assert is_chat_template_prefix_preserving(tokenizer) is False

    @require_vision
    def test_prefix_preserving_template_processor(self):
        processor = AutoProcessor.from_pretrained("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration")
        # Simple prefix-preserving template that mirrors how Qwen-VL templates emit image tokens: a list-of-blocks
        # content is iterated, and `{"type": "image"}` blocks are rendered as `<|vision_start|><|image_pad|><|vision_end|>`.
        # docstyle-ignore
        processor.chat_template = textwrap.dedent(r"""
        {%- for message in messages %}

        {%- if message.role == 'user' %}
            {{- '<|im_start|>user\n' }}
            {%- if message.content is string %}
                {{- message.content }}
            {%- else %}
                {%- for content in message.content %}
                    {%- if content.type == 'image' or 'image' in content %}
                        {{- '<|vision_start|><|image_pad|><|vision_end|>' }}
                    {%- elif 'text' in content %}
                        {{- content.text }}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
            {{- '<|im_end|>\n' }}
        {%- elif message.role == 'assistant' %}
            {{- '<|im_start|>assistant\n' }}
            {%- if message.content is string %}
                {{- message.content }}
            {%- else %}
                {%- for content in message.content %}
                    {%- if 'text' in content %}
                        {{- content.text }}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
            {%- if message.tool_calls %}
                {%- for tool_call in message.tool_calls %}
                    {%- if tool_call.function %}
                        {%- set tool_call = tool_call.function %}
                    {%- endif %}
                    {{- '<tool_call>' + tool_call.name + '</tool_call>' }}
                {%- endfor %}
            {%- endif %}
            {{- '<|im_end|>\n' }}
        {%- elif message.role == 'tool' %}
            {{- '<|im_start|>tool\n' }}
            {%- if message.content is string %}
                {{- message.content }}
            {%- else %}
                {%- for content in message.content %}
                    {%- if 'text' in content %}
                        {{- content.text }}
                    {%- endif %}
                {%- endfor %}
            {%- endif %}
            {{- '<|im_end|>\n' }}
        {%- endif %}

        {%- endfor %}

        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
        {%- endif %}""")
        assert is_chat_template_prefix_preserving(processor) is True


class TestGetChatTemplateEndOfTurnTokenId:
    @pytest.mark.parametrize(
        "model_id, expected_token",
        [
            pytest.param(
                "trl-internal-testing/tiny-BeamForCausalLM",
                "<|return|>",
                id="beam",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.1"),
                    reason="Beam was introduced in transformers-5.20.1",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-CohereForCausalLM", "<|END_OF_TURN_TOKEN|>", id="cohere"),
            pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", "<|END_OF_TURN_TOKEN|>", id="cohere2"),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM", "<｜end▁of▁sentence｜>", id="deepseek-v3"),
            pytest.param(
                "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", "<｜end▁of▁sentence｜>", id="deepseek-v3-0528"
            ),
            pytest.param("trl-internal-testing/tiny-FalconMambaForCausalLM", "<|im_end|>", id="falcon-mamba"),
            pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", "<end_of_turn>", id="gemma"),
            pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", "<end_of_turn>", id="gemma2"),
            # Not the <|end|> of non-final messages
            pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", "<|return|>", id="gpt-oss"),
            pytest.param("trl-internal-testing/tiny-GraniteMoeForCausalLM", "<|end_of_text|>", id="granite-moe"),
            pytest.param(
                "trl-internal-testing/tiny-GraniteMoeHybridForCausalLM", "<|end_of_text|>", id="granite-moe-hybrid"
            ),
            pytest.param(
                "trl-internal-testing/tiny-LagunaForCausalLM",
                "</assistant>",
                id="laguna",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.9.0"),
                    reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", "<|im_end|>", id="lfm2"),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                "<|im_end|>",
                id="lfm2.5",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2.5 tokenizer requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5",
                "<|im_end|>",
                id="lfm2.5-moe",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2-MoE requires transformers>=5.0.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Lfm3ForCausalLM",
                "<|im_end|>",
                id="lfm3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.23.0"),
                    reason="LFM3 was introduced in transformers-5.23.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", "<|eot_id|>", id="llama3"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", "<|eot_id|>", id="llama3.1"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", "<|eot_id|>", id="llama3.2"),
            pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", "</s>", id="tinyllama"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", "</s>", id="mistral0.1"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", "</s>", id="mistral0.2"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", "</s>", id="mistral0.3"),
            pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", "</s>", id="mistral-nemo"),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
                "<|im_end|>",
                id="nemotron3-nano",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-super",
                "<|im_end|>",
                id="nemotron3-super",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
                "<|im_end|>",
                id="nemotron3-ultra",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
                "<|im_end|>",
                id="nemotron3.5-lightning",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.3.0"),
                    reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Olmo3ForCausalLM",
                "<|endoftext|>",
                id="olmo3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Olmo 3 was introduced in transformers>=4.57.0",
                ),
            ),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", "<|endoftext|>", id="phi3"),
            pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", "<|endoftext|>", id="phi3.5"),
            pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", "<|endoftext|>", id="phimoe"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", "<|im_end|>", id="qwen2"),
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", "<|im_end|>", id="qwen2.5"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", "<｜end▁of▁sentence｜>", id="qwen2-r1-distill"
            ),
            pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM", "<|im_end|>", id="qwen3"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", "<|im_end|>", id="qwen3-instruct-2507"
            ),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", "<|im_end|>", id="qwen3-moe"),
            pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", "<|im_end|>", id="qwen3-coder"),
            pytest.param(
                "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", "<|im_end|>", id="qwen3-coder-next"
            ),
            pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", "<|im_end|>", id="smollm3"),
        ],
    )
    def test_end_of_turn_token(self, model_id, expected_token):
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        assert get_chat_template_end_of_turn_token_id(tokenizer) == tokenizer.convert_tokens_to_ids(expected_token)

    def test_final_turn_not_closed(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
        tokenizer.chat_template = (
            "{% for message in messages %}{{ message.role + ': ' + message.content }}{% endfor %}"
        )
        assert get_chat_template_end_of_turn_token_id(tokenizer) is None


class TestIsChatTemplateStopTokenTrained:
    def test_stop_token_trained(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        # The assistant turn is closed by <|im_end|> inside the generation span, so the end-of-turn token is masked
        # in and the model is trained to stop.
        # docstyle-ignore
        tokenizer.chat_template = textwrap.dedent(r"""
        {%- for message in messages %}
        {%- if message.role == 'user' %}
            {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
        {%- elif message.role == 'assistant' %}
            {{- '<|im_start|>assistant\n' }}
            {%- generation %}{{- message.content + '<|im_end|>' }}{%- endgeneration %}
            {{- '\n' }}
        {%- endif %}
        {%- endfor %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
        {%- endif %}""")
        assert is_chat_template_stop_token_trained(tokenizer) is True

    def test_stop_token_not_trained(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        # GLM-style: the assistant's end-of-turn token is emitted as the prefix of the following message, so the
        # generation span covers content only and the model is never trained to stop.
        # docstyle-ignore
        tokenizer.chat_template = textwrap.dedent(r"""
        {%- for message in messages %}
        {%- if message.role == 'user' %}
            {{- '<|im_start|>user\n' + message.content + '<|im_end|>\n' }}
        {%- elif message.role == 'assistant' %}
            {{- '<|im_start|>assistant\n' }}
            {%- generation %}{{- message.content }}{%- endgeneration %}
            {{- '<|im_end|>\n' }}
        {%- endif %}
        {%- endfor %}
        {%- if add_generation_prompt %}
            {{- '<|im_start|>assistant\n' }}
        {%- endif %}""")
        assert is_chat_template_stop_token_trained(tokenizer) is False

    def test_template_error_returns_false(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3MoeForCausalLM")
        tokenizer.chat_template = "{{ raise_exception('probe rejected') }}"
        assert is_chat_template_stop_token_trained(tokenizer) is False


# Gemma 4 revisions whose generation prompt pre-fills an empty thought channel when thinking is off: their training
# templates render it in the conversation too. The tiny Gemma 4 26B-A4B and Unified models ship gemma4_v10.
_GEMMA4_EMPTY_THOUGHT = (
    *(
        ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", chat_template)
        for chat_template in (
            gemma4_v7_chat_template,
            gemma4_v8_chat_template,
            gemma4_v9_chat_template,
            gemma4_v10_chat_template,
        )
    ),
    "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
    "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
)


@pytest.mark.parametrize(
    "tokenizer_name",
    [
        pytest.param(
            "trl-internal-testing/tiny-BeamForCausalLM",
            id="beam",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.1"),
                reason="Beam was introduced in transformers-5.20.1",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-CohereForCausalLM", id="cohere"),
        # Real Cohere checkpoints ship their chat template as named variants, which load as a dict
        pytest.param(
            ("trl-internal-testing/tiny-CohereForCausalLM", {"default": cohere_chat_template}),
            id="cohere-named-variants",
        ),
        pytest.param("trl-internal-testing/tiny-Cohere2ForCausalLM", id="cohere2"),
        pytest.param(
            ("trl-internal-testing/tiny-Cohere2ForCausalLM", {"default": cohere2_chat_template}),
            id="cohere2-named-variants",
        ),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", id="qwen2-r1-distill"),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", deepseek_r1_distill_v2_chat_template),
            id="qwen2-r1-distill-v2",
        ),
        pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM", id="deepseek-v3"),
        pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", id="deepseek-v3-0528"),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v3_chat_template), id="deepseek-v3-v3"
        ),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v4_chat_template), id="deepseek-v3-v4"
        ),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v5_chat_template), id="deepseek-v3-v5"
        ),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v6_chat_template), id="deepseek-v3-v6"
        ),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv4_1_flash_chat_template),
            id="deepseek-v4.1-flash",
        ),
        pytest.param(
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv4_1_flash_1017_chat_template),
            id="deepseek-v4.1-flash-1017",
        ),
        pytest.param(
            "trl-internal-testing/tiny-DiffusionGemmaForBlockDiffusion",
            id="diffusion-gemma",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="DiffusionGemma was introduced in transformers 5.11.0",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-GemmaForCausalLM", id="gemma"),
        pytest.param("trl-internal-testing/tiny-Gemma2ForCausalLM", id="gemma2"),
        pytest.param("trl-internal-testing/tiny-Gemma3ForConditionalGeneration", id="gemma3", marks=require_vision),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            id="gemma4",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v3_chat_template),
            id="gemma4-v3",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v4_chat_template),
            id="gemma4-v4",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v5_chat_template),
            id="gemma4-v5",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v7_chat_template),
            id="gemma4-v7",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v8_chat_template),
            id="gemma4-v8",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v9_chat_template),
            id="gemma4-v9",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Gemma4ForConditionalGeneration", gemma4_v10_chat_template),
            id="gemma4-v10",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B",
            id="gemma4-26b-a4b",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration",
            id="gemma4-unified",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.10.0"),
                    reason="Gemma4Unified models were introduced in transformers-5.10.0",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
        pytest.param(("trl-internal-testing/tiny-Glm4MoeForCausalLM", glm4_7_chat_template), id="glm4.7"),
        pytest.param(
            ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_chat_template),
            id="glm5",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_1_chat_template),
            id="glm5.1",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_2_chat_template),
            id="glm5.2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_3_chat_template),
            id="glm5.3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-GlmMoeDsaForCausalLM", glm5_3_v2_chat_template),
            id="glm5.3-v2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.11.0"),
                reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
            id="glm5.3-flash",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", glm5_3_flash_v2_chat_template),
            id="glm5.3-flash-v2",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Glm5NextForConditionalGeneration", glm5_3_flash_v3_chat_template),
            id="glm5.3-flash-v3",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", id="gpt-oss"),
        pytest.param(
            "trl-internal-testing/tiny-Idefics2ForConditionalGeneration", id="idefics2", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-Idefics3ForConditionalGeneration", id="idefics3", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-InklingForConditionalGeneration",
            id="inkling",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.14.0"),
                    reason="Inkling was introduced in transformers-5.14.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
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
            "trl-internal-testing/tiny-LagunaForCausalLM",
            id="laguna",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.9.0"),
                reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-LagunaForCausalLM", laguna_v2_chat_template),
            id="laguna-v2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.9.0"),
                reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-LagunaForCausalLM", laguna_v3_chat_template),
            id="laguna-v3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.9.0"),
                reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-LagunaForCausalLM", laguna_v4_chat_template),
            id="laguna-v4",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.9.0"),
                reason="Loading the Laguna config requires transformers>=5.9.0 (see transformers#45887)",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Lfm2ForCausalLM", id="lfm2"),
        pytest.param(("trl-internal-testing/tiny-Lfm2ForCausalLM", lfm2_chat_template), id="lfm2-v1"),
        pytest.param(("trl-internal-testing/tiny-Lfm2ForCausalLM", lfm2_v2_chat_template), id="lfm2-v2"),
        pytest.param(("trl-internal-testing/tiny-Lfm2ForCausalLM", lfm2_v3_chat_template), id="lfm2-v3"),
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
            ("trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5", lfm2_2_5_v5_chat_template),
            id="lfm2.5-v5",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.0.0"),
                reason="LFM2-MoE requires transformers>=5.0.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
            id="lfm2.5-vl",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="LFM2.5-VL requires transformers>=5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm3ForCausalLM",
            id="lfm3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.23.0"),
                reason="LFM3 was introduced in transformers-5.23.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Lfm3ForCausalLM", lfm3_v2_chat_template),
            id="lfm3-v2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.23.0"),
                reason="LFM3 was introduced in transformers-5.23.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3", id="llama3"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
        pytest.param(("trl-internal-testing/tiny-LlamaForCausalLM-3.1", llama3_1_v2_chat_template), id="llama3.1-v2"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5", id="minicpm5"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama", id="tinyllama"),
        pytest.param("trl-internal-testing/tiny-LlavaForConditionalGeneration", id="llava", marks=require_vision),
        pytest.param(
            "trl-internal-testing/tiny-LlavaNextForConditionalGeneration", id="llava-next", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7",
            id="minicpm-v4.7",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.18.0"),
                    reason="MiniCPM-V 4.7 was introduced in transformers-5.18.0",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.1", id="mistral0.1"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.2", id="mistral0.2"),
        pytest.param(("trl-internal-testing/tiny-MistralForCausalLM-0.2", mistral_v2_chat_template), id="mistral-v2"),
        pytest.param(("trl-internal-testing/tiny-MistralForCausalLM-0.2", mistral_v3_chat_template), id="mistral-v3"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-0.3", id="mistral0.3"),
        pytest.param("trl-internal-testing/tiny-MistralForCausalLM-Nemo", id="mistral-nemo"),
        pytest.param(
            "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration",
            id="mistral-large4",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.22.0"),
                    reason="Mistral Large 4 was introduced in transformers-5.22.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration", mistral_large_4_v2_chat_template),
            id="mistral-large4-v2",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.22.0"),
                    reason="Mistral Large 4 was introduced in transformers-5.22.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
            id="mistral3",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Mistral3ForConditionalGeneration", mistral_medium_3_5_chat_template),
            id="mistral3-v1",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Mistral3ForConditionalGeneration", mistral_medium_3_5_v2_chat_template),
            id="mistral3-v2",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="Mistral Medium 3.5 tokenizer requires transformers>=5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
            id="muse-glimmer",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration", muse_glimmer_chat_template),
            id="muse-glimmer-v1",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration", muse_glimmer_v2_chat_template),
            id="muse-glimmer-v2",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
            id="nemotron3-nano",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-super",
            id="nemotron3-super",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
            id="nemotron3-ultra",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
            id="nemotron3.5-lightning",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            id="olmo3-instruct",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            id="olmo3-instruct-v2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
            id="olmo3-instruct-v3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_think_chat_template),
            id="olmo3-think",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_think_v2_chat_template),
            id="olmo3-think-v2",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_think_v3_chat_template),
            id="olmo3-think-v3",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("4.57.0"),
                reason="Olmo 3 was introduced in transformers>=4.57.0",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3", id="phi3"),
        pytest.param("trl-internal-testing/tiny-Phi3ForCausalLM-3.5", id="phi3.5"),
        # phi-4 uses ChatML special tokens, which the tiny Qwen2.5 tokenizer has and the tiny Phi-3 one doesn't
        pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", phi4_chat_template), id="phi4"),
        pytest.param(("trl-internal-testing/tiny-Phi3ForCausalLM-3", phi4_mini_chat_template), id="phi4-mini"),
        pytest.param(
            ("trl-internal-testing/tiny-Phi3ForCausalLM-3", phi4_mini_reasoning_chat_template),
            id="phi4-mini-reasoning",
        ),
        pytest.param("trl-internal-testing/tiny-PhimoeForCausalLM", id="phimoe"),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM", id="qwen2"),
        pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM", qwen2_base_chat_template), id="qwen2-base"),
        pytest.param("trl-internal-testing/tiny-Qwen2VLForConditionalGeneration", id="qwen2-vl", marks=require_vision),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", qwen2_5_base_chat_template), id="qwen2.5-base"
        ),
        pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", qwen2_5_v2_chat_template), id="qwen2.5-v2"),
        pytest.param(
            "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration", id="qwen2.5-vl", marks=require_vision
        ),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
        pytest.param(("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_v2_chat_template), id="qwen3-v2"),
        pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", qwen3_instruct_2507_v2_chat_template),
            id="qwen3-instruct-2507-v2",
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_thinking_2507_chat_template),
            id="qwen3-thinking-2507",
        ),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3MoeForCausalLM", qwen3_coder_v2_chat_template), id="qwen3-coder-v2"
        ),
        pytest.param("trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", id="qwen3-coder-next"),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
            id="qwen3-vl",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("4.57.0"),
                    reason="Qwen3-VL was introduced in transformers-4.57.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
            id="qwen3.5-nothink",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think",
            id="qwen3.5-think",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6",
            id="qwen3.6-moe",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6", qwen3_6_chat_template),
            id="qwen3.6-v1",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8",
            id="qwen3.8",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", qwen3_8_chat_template),
            id="qwen3.8-v1",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        # Re-uploads may add or drop the trailing newline (#8502)
        pytest.param(
            ("trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", qwen3_8_chat_template + "\n"),
            id="qwen3.8-trailing-newline",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.0.0"),
                    reason="The tiny Qwen3.5 tokenizers are saved as TokenizersBackend, introduced in transformers-5.0.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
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
            id="qwen4-moe",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.26.0"),
                    reason="Qwen4 models were introduced in transformers-5.26.0",
                ),
            ],
        ),
        # SmolLM2 uses ChatML special tokens, which the tiny Qwen2.5 tokenizer has
        pytest.param(("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", smollm2_chat_template), id="smollm2"),
        pytest.param("trl-internal-testing/tiny-SmolLM3ForCausalLM", id="smollm3"),
        pytest.param(("trl-internal-testing/tiny-SmolLM3ForCausalLM", smollm3_v2_chat_template), id="smollm3-v2"),
        pytest.param("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", id="smolvlm", marks=require_vision),
        pytest.param(
            ("trl-internal-testing/tiny-SmolVLMForConditionalGeneration", smolvlm_chat_template),
            id="smolvlm-v1",
            marks=require_vision,
        ),
        pytest.param(
            "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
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
            ("trl-internal-testing/tiny-MuseSparkForConditionalGeneration", muse_spark_chat_template),
            id="muse-spark-v1",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-MuseSparkForConditionalGeneration", muse_spark_v2_chat_template),
            id="muse-spark-v2",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ],
        ),
        pytest.param(
            ("trl-internal-testing/tiny-MuseSparkForConditionalGeneration", muse_spark_v3_chat_template),
            id="muse-spark-v3",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ],
        ),
    ],
)
class TestGetTrainingChatTemplate:
    def _load(self, model_name):
        # A (model, chat template) pair stands for the same tiny model with another form of its chat template
        model_name, chat_template = model_name if isinstance(model_name, tuple) else (model_name, None)
        if "ForCausalLM" in model_name:
            self.is_vlm = False
            processing_class = AutoTokenizer.from_pretrained(model_name)
        elif "ForConditionalGeneration" in model_name or "ForBlockDiffusion" in model_name:
            self.is_vlm = True
            processing_class = AutoProcessor.from_pretrained(model_name)
        if chat_template is not None:
            processing_class.chat_template = chat_template

        return processing_class

    def test_new_chat_template_is_prefix_preserving(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        new_chat_template = get_training_chat_template(tokenizer)
        if new_chat_template is not None:
            tokenizer.chat_template = new_chat_template
        # Prefix-preservation is only meaningful for templates that actually support tool messages — the check
        # itself renders one. Skip the assertion for tool-less templates (e.g., Gemma).
        if not supports_tool_calling(tokenizer):
            pytest.skip("Template does not support tool calling; prefix-preservation check is not applicable.")
        assert is_chat_template_prefix_preserving(tokenizer) is True

    def test_new_chat_template_trains_stop_token(self, tokenizer_name, request):
        if tokenizer_name == "trl-internal-testing/tiny-LlavaForConditionalGeneration":
            reason = "Llava's official chat template emits no end-of-turn token after the assistant turn."
            request.node.add_marker(pytest.mark.xfail(strict=True, reason=reason))
        tokenizer = self._load(tokenizer_name)
        new_chat_template = get_training_chat_template(tokenizer)
        assert is_chat_template_stop_token_trained(tokenizer, chat_template=new_chat_template) is True

    def test_behavior_unchanged_single_user_no_generation_prompt(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        messages = [{"role": "user", "content": "What color is the sky?"}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=new_chat_template)
        assert before == after

    def test_behavior_unchanged_single_user_with_generation_prompt(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        messages = [{"role": "user", "content": "What color is the sky?"}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            chat_template=new_chat_template,
        )
        assert before == after

    def test_behavior_unchanged_single_user_and_final_assistant_plain_content(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "It is blue."},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=new_chat_template)
        if tokenizer_name in _GLM_TOKENIZER_NAMES:
            # GLM's native template doesn't terminate an assistant turn with an end-of-turn token; the turn is ended
            # by the following message's role marker. The training template appends that terminator to the final
            # assistant turn so the stop token is trained — here the `<|user|>` that would open the next turn.
            assert after == before + "<|user|>"
        elif tokenizer_name in _GEMMA4_EMPTY_THOUGHT:
            # These Gemma 4 revisions pre-fill an empty thought channel in the generation prompt when thinking is off.
            # The training template renders it in the final model turn too, so that the turn continues the prompt.
            assert after == before.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
        ):
            # OLMo 3 Instruct closes the last assistant turn with the EOS token instead of `<|im_end|>`. The training
            # template closes every assistant turn with `<|im_end|>\n`, so that it is prefix-preserving.
            assert after == before.removesuffix("<|endoftext|>") + "<|im_end|>\n"
        else:
            assert before == after

    def test_behavior_unchanged_with_response_format(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        chat_template = tokenizer.chat_template
        if isinstance(chat_template, dict):
            chat_template = chat_template["default"]
        if "response_format" not in chat_template:
            pytest.skip("This chat template doesn't use response_format.")
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": '{"color": "blue"}'},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "color",
                "schema": {"type": "object", "properties": {"color": {"type": "string"}}},
            },
        }

        before = tokenizer.apply_chat_template(messages, tokenize=False, response_format=response_format)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(
            messages, tokenize=False, chat_template=new_chat_template, response_format=response_format
        )
        if tokenizer_name in _GLM_TOKENIZER_NAMES:
            # Same terminator as in test_behavior_unchanged_single_user_and_final_assistant_plain_content
            assert after == before + "<|user|>"
        elif tokenizer_name in _GEMMA4_EMPTY_THOUGHT:
            # Same empty thought channel as in test_behavior_unchanged_single_user_and_final_assistant_plain_content
            assert after == before.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
        ):
            # Same terminator as in test_behavior_unchanged_single_user_and_final_assistant_plain_content
            assert after == before.removesuffix("<|endoftext|>") + "<|im_end|>\n"
        else:
            assert before == after

    def test_behavior_unchanged_final_assistant_with_reasoning_content(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {
                "role": "assistant",
                "content": "It is blue.",
                "reasoning_content": "The sky appears blue due to Rayleigh scattering.",
            },
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=new_chat_template)
        if tokenizer_name in _GLM_TOKENIZER_NAMES:
            # GLM's native template doesn't terminate an assistant turn with an end-of-turn token; the turn is ended
            # by the following message's role marker. The training template appends that terminator to the final
            # assistant turn so the stop token is trained — here the `<|user|>` that would open the next turn.
            assert after == before + "<|user|>"
        elif tokenizer_name in _GEMMA4_EMPTY_THOUGHT[:3]:
            # Same empty thought channel as in test_behavior_unchanged_single_user_and_final_assistant_plain_content.
            # gemma4_v10 renders the reasoning of the final model turn instead, so it has none.
            assert after == before.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
        ):
            # OLMo 3 Instruct closes the last assistant turn with the EOS token instead of `<|im_end|>`. The training
            # template closes every assistant turn with `<|im_end|>\n`, so that it is prefix-preserving.
            assert after == before.removesuffix("<|endoftext|>") + "<|im_end|>\n"
        else:
            assert before == after

    def test_behavior_unchanged_final_assistant_with_existing_think_tags(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {
                "role": "assistant",
                "content": "<think>\nThe sky scatters shorter wavelengths.\n</think>\n\nIt is blue.",
            },
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=new_chat_template)
        if tokenizer_name in _GLM_TOKENIZER_NAMES:
            # GLM's native template doesn't terminate an assistant turn with an end-of-turn token; the turn is ended
            # by the following message's role marker. The training template appends that terminator to the final
            # assistant turn so the stop token is trained — here the `<|user|>` that would open the next turn.
            assert after == before + "<|user|>"
        elif tokenizer_name in (
            "trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill",
            ("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", deepseek_r1_distill_v2_chat_template),
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
        ):
            # These DeepSeek native templates drop everything up to and including `</think>` when re-rendering an
            # assistant turn. The training template keeps the reasoning, so it stays in the SFT target.
            reasoning = "<think>\nThe sky scatters shorter wavelengths.\n</think>"
            assert after == before.replace("<｜Assistant｜>", "<｜Assistant｜>" + reasoning)
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v5_chat_template),
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v6_chat_template),
        ):
            # Same, after the `</think>` that DeepSeek-V3.1 and V3.2-Exp render to open a non-thinking assistant turn
            reasoning = "<think>\nThe sky scatters shorter wavelengths.\n</think>"
            assert after == before.replace("<｜Assistant｜></think>", "<｜Assistant｜></think>" + reasoning)
        elif tokenizer_name in _GEMMA4_EMPTY_THOUGHT:
            # Same empty thought channel as in test_behavior_unchanged_single_user_and_final_assistant_plain_content
            assert after == before.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
        ):
            # OLMo 3 Instruct closes the last assistant turn with the EOS token instead of `<|im_end|>`. The training
            # template closes every assistant turn with `<|im_end|>\n`, so that it is prefix-preserving.
            assert after == before.removesuffix("<|endoftext|>") + "<|im_end|>\n"
        else:
            assert before == after

    def test_behavior_unchanged_assistant_with_tool_calls(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        if tokenizer_name in (
            "trl-internal-testing/tiny-MistralForCausalLM-0.3",
            "trl-internal-testing/tiny-MistralForCausalLM-Nemo",
        ):
            # Mistral 7B v0.3 and Mistral Nemo reject tool calls without a 9-character alphanumeric ID
            tool_calls[0]["id"] = "call00001"
        messages = [
            {"role": "user", "content": "Multiply 3 by 4."},
            {"role": "assistant", "content": "I will call a tool.", "tool_calls": tool_calls},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        messages_before = copy.deepcopy(messages)
        if tokenizer_name in (
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM",
            "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528",
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v4_chat_template),
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v5_chat_template),
            ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v6_chat_template),
        ):
            # Best-effort fallback for templates that reject dict args (e.g., DeepSeek-V3). This is a chat template
            # bug (see transformers#45419), and the training chat template fixes it to avoid blocking users.
            messages_before[1]["tool_calls"][0]["function"]["arguments"] = '{"a": 3, "b": 4}'

        before = tokenizer.apply_chat_template(messages_before, tokenize=False)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, chat_template=new_chat_template)
        if tokenizer_name in _GLM_TOKENIZER_NAMES:
            # GLM's native template doesn't terminate an assistant turn with an end-of-turn token; the turn is ended
            # by the following message's role marker. The training template appends that terminator to the final
            # assistant turn so the stop token is trained — here `<|observation|>`, which closes a tool call.
            assert after == before + "<|observation|>"
        elif tokenizer_name in _GEMMA4_EMPTY_THOUGHT:
            # Same empty thought channel as in test_behavior_unchanged_single_user_and_final_assistant_plain_content
            assert after == before.replace("<|turn>model\n", "<|turn>model\n<|channel>thought\n<channel|>")
        elif tokenizer_name in (
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v2_chat_template),
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_v3_chat_template),
        ):
            # OLMo 3 Instruct closes the last assistant turn with the EOS token instead of `<|im_end|>`. The training
            # template closes every assistant turn with `<|im_end|>\n`, so that it is prefix-preserving.
            assert after == before.removesuffix("<|endoftext|>") + "<|im_end|>\n"
        else:
            assert before == after

    def test_behavior_unchanged_with_tools_with_and_without_system_message(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "multiply",
                    "description": "Multiply two numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "a": {"type": "number"},
                            "b": {"type": "number"},
                        },
                        "required": ["a", "b"],
                    },
                },
            }
        ]
        messages = [{"role": "user", "content": "Multiply 3 by 4."}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False, tools=tools)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, chat_template=new_chat_template)
        assert before == after

    def test_behavior_unchanged_with_tools_with_system_message(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        if not supports_tool_calling(tokenizer):
            pytest.skip("Template does not support tool calling; skipping tool_calls test.")
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "multiply",
                    "description": "Multiply two numbers.",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                        "required": ["a", "b"],
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Multiply 3 by 4."},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(messages, tokenize=False, tools=tools)
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(messages, tokenize=False, tools=tools, chat_template=new_chat_template)
        assert before == after

    def test_behavior_unchanged_generation_prompt_with_enable_thinking_false(self, tokenizer_name):
        tokenizer = self._load(tokenizer_name)
        if "enable_thinking" not in tokenizer.chat_template:
            pytest.skip("This chat template doesn't use enable_thinking.")
        messages = [{"role": "user", "content": "What color is the sky?"}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        before = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        new_chat_template = get_training_chat_template(tokenizer)
        after = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            chat_template=new_chat_template,
        )
        assert before == after

    def test_assistant_masks(self, tokenizer_name, request):
        if tokenizer_name == "trl-internal-testing/tiny-LlavaForConditionalGeneration" and Version(
            transformers.__version__
        ) < Version("5.18.0"):
            request.node.add_marker(
                pytest.mark.xfail(
                    reason="Llava's official chat template `{% generation %}` markers don't yield assistant masks "
                    "through the processor path. It is not a supported training template.",
                    strict=True,
                )
            )
        tokenizer = self._load(tokenizer_name)
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "It is blue."},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        chat_template = get_training_chat_template(tokenizer)
        result = tokenizer.apply_chat_template(
            messages, chat_template=chat_template, return_assistant_tokens_mask=True, return_dict=True, tokenize=True
        )
        masks = result["assistant_masks"]
        if self.is_vlm:  # VLM processors return batched output
            masks = masks[0]
        # The first tokens (user turn) should not be masked
        assert masks[0] == 0
        # Should have one masked region (the assistant turn)
        region_starts = sum(1 for i in range(1, len(masks)) if masks[i] == 1 and masks[i - 1] == 0)
        assert region_starts == 1

    @pytest.mark.parametrize("enable_thinking", [None, False, True])
    def test_assistant_masks_exclude_generation_prompt(self, tokenizer_name, enable_thinking, request):
        if tokenizer_name == "trl-internal-testing/tiny-LlavaForConditionalGeneration" and Version(
            transformers.__version__
        ) < Version("5.18.0"):
            request.node.add_marker(
                pytest.mark.xfail(
                    reason="Llava's official chat template `{% generation %}` markers don't yield assistant masks "
                    "through the processor path. It is not a supported training template.",
                    strict=True,
                )
            )
        tokenizer = self._load(tokenizer_name)
        if enable_thinking is not None and "enable_thinking" not in tokenizer.chat_template:
            pytest.skip("This chat template doesn't use enable_thinking.")
        kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        messages = [{"role": "user", "content": "What color is the sky?"}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
        prompt_ids = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, **kwargs
        )["input_ids"]
        # With thinking off, the prompt pre-fills an empty thinking block, so the assistant turn has no reasoning
        if prompt.rstrip().endswith(("</think>", "<channel|>")):
            assistant = {"role": "assistant", "content": "It is blue."}
        # Templates without a reasoning field (DeepSeek, OLMo 3 Think) read the reasoning inline in the content, opened
        # as the generation prompt opens it
        elif prompt.endswith(("<think>", "<think>\n")) and "reasoning_content" not in tokenizer.chat_template:
            opener = prompt[prompt.rindex("<think>") :]
            assistant = {"role": "assistant", "content": f"{opener}Rayleigh scattering.\n</think>\n\nIt is blue."}
        else:
            assistant = {"role": "assistant", "reasoning_content": "Rayleigh scattering.", "content": "It is blue."}
        messages = messages + (prepare_multimodal_messages([assistant]) if self.is_vlm else [assistant])
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
            **kwargs,
        )
        input_ids, masks = result["input_ids"], result["assistant_masks"]
        if self.is_vlm:  # VLM processors return batched output
            input_ids, masks, prompt_ids = input_ids[0], masks[0], prompt_ids[0]
        assert list(input_ids[: len(prompt_ids)]) == list(prompt_ids)
        # The assistant mask starts right after the generation prompt
        assert list(masks).index(1) == len(prompt_ids)

    @pytest.mark.parametrize("enable_thinking", [None, False, True])
    def test_assistant_masks_exclude_generation_prompt_without_reasoning(
        self, tokenizer_name, enable_thinking, request
    ):
        if tokenizer_name == "trl-internal-testing/tiny-LlavaForConditionalGeneration" and Version(
            transformers.__version__
        ) < Version("5.18.0"):
            request.node.add_marker(
                pytest.mark.xfail(
                    reason="Llava's official chat template `{% generation %}` markers don't yield assistant masks "
                    "through the processor path. It is not a supported training template.",
                    strict=True,
                )
            )
        tokenizer = self._load(tokenizer_name)
        if enable_thinking is not None and "enable_thinking" not in tokenizer.chat_template:
            pytest.skip("This chat template doesn't use enable_thinking.")
        kwargs = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        messages = [{"role": "user", "content": "What color is the sky?"}]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
        assistant = {"role": "assistant", "content": "It is blue."}
        messages = messages + (prepare_multimodal_messages([assistant]) if self.is_vlm else [assistant])
        chat_template = get_training_chat_template(tokenizer)
        text = tokenizer.apply_chat_template(messages, chat_template=chat_template, tokenize=False, **kwargs)
        if not text.startswith(prompt):
            pytest.skip("A turn without reasoning can't continue this generation prompt.")
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=chat_template,
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
            **kwargs,
        )
        input_ids, masks = result["input_ids"], result["assistant_masks"]
        if self.is_vlm:  # VLM processors return batched output
            input_ids, masks = input_ids[0], masks[0]
        encoding = (tokenizer.tokenizer if self.is_vlm else tokenizer)(
            text, add_special_tokens=False, return_offsets_mapping=True
        )
        # Some processors add special tokens before the rendered text
        shift = len(input_ids) - len(encoding["input_ids"])
        assert list(input_ids[shift:]) == encoding["input_ids"]
        assert 1 in masks
        # The first trained token starts after the generation prompt
        assert encoding["offset_mapping"][list(masks).index(1) - shift][0] >= len(prompt)

    def test_assistant_masks_multi_turn(self, tokenizer_name, request):
        if tokenizer_name == "trl-internal-testing/tiny-LlavaForConditionalGeneration" and Version(
            transformers.__version__
        ) < Version("5.18.0"):
            request.node.add_marker(
                pytest.mark.xfail(
                    reason="Llava's official chat template `{% generation %}` markers don't yield assistant masks "
                    "through the processor path. It is not a supported training template.",
                    strict=True,
                )
            )
        tokenizer = self._load(tokenizer_name)
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "Bye"},
            {"role": "assistant", "content": "Goodbye!"},
        ]
        if self.is_vlm:
            messages = prepare_multimodal_messages(messages)

        chat_template = get_training_chat_template(tokenizer)
        result = tokenizer.apply_chat_template(
            messages, chat_template=chat_template, return_assistant_tokens_mask=True, return_dict=True, tokenize=True
        )
        masks = result["assistant_masks"]
        if self.is_vlm:  # VLM processors return batched output
            masks = masks[0]
        # Should have two masked regions (two assistant turns)
        region_starts = sum(1 for i in range(1, len(masks)) if masks[i] == 1 and masks[i - 1] == 0)
        assert region_starts == 2


class TestGetTrainingChatTemplateRequirePrefixPreservation:
    def test_require_prefix_preservation(self):
        # This template has generation markers but supports tools without being prefix-preserving
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen3ForCausalLM")
        with pytest.raises(ValueError, match="not training-compatible"):
            get_training_chat_template(tokenizer)
        assert get_training_chat_template(tokenizer, require_prefix_preservation=False) is None


class TestDeepseekTrainingChatTemplates:
    @pytest.mark.parametrize(
        "tokenizer_name",
        [
            pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", id="qwen2-r1-distill"),
            pytest.param(
                ("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill", deepseek_r1_distill_v2_chat_template),
                id="qwen2-r1-distill-v2",
            ),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM", id="deepseek-v3"),
            pytest.param("trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528", id="deepseek-v3-0528"),
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v3_chat_template), id="deepseek-v3-v3"
            ),
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v4_chat_template), id="deepseek-v3-v4"
            ),
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v5_chat_template), id="deepseek-v3-v5"
            ),
            pytest.param(
                ("trl-internal-testing/tiny-DeepseekV3ForCausalLM", deepseekv3_v6_chat_template), id="deepseek-v3-v6"
            ),
        ],
    )
    def test_assistant_masks_exclude_turn_openers(self, tokenizer_name):
        # The prompt already ends with `<｜Assistant｜>`, or with `<｜tool▁outputs▁end｜>` after tool outputs, so the
        # model never generates them and they must stay out of the assistant mask
        tokenizer_name, chat_template = tokenizer_name if isinstance(tokenizer_name, tuple) else (tokenizer_name, None)
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:
            tokenizer.chat_template = chat_template
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": '{"a": 3, "b": 4}'}}]
        messages = [
            {"role": "user", "content": "Multiply 3 by 4."},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "content": "12"},
            {"role": "assistant", "content": "It is 12."},
            {"role": "user", "content": "Thanks."},
            {"role": "assistant", "content": "You are welcome."},
        ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert "It is 12." in trained and "You are welcome." in trained
        assert "<｜Assistant｜>" not in trained
        assert "<｜tool▁outputs▁end｜>" not in trained

    def test_r1_distill_v2_trains_think_opener(self):
        # The original generation prompt doesn't pre-fill `<think>\n`, so it must be trained
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill")
        tokenizer.chat_template = deepseek_r1_distill_v2_chat_template
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "<think>\nThe sky scatters light.\n</think>\n\nIt is blue."},
        ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained == "<think>\nThe sky scatters light.\n</think>\n\nIt is blue.<｜end▁of▁sentence｜>"

    @pytest.mark.parametrize(
        "chat_template",
        [
            pytest.param(deepseekv3_v5_chat_template, id="deepseek-v3-v5"),
            pytest.param(deepseekv3_v6_chat_template, id="deepseek-v3-v6"),
        ],
    )
    def test_deepseekv3_thinking_trains_reasoning(self, chat_template):
        # With `thinking=True`, the DeepSeek-V3.1 and V3.2-Exp generation prompts end with `<think>`, so the training
        # template must open the assistant turn the same way and train the reasoning that follows
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DeepseekV3ForCausalLM")
        tokenizer.chat_template = chat_template
        chat_template = get_training_chat_template(tokenizer)
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "content": "The sky scatters shorter wavelengths.</think>It is blue."},
        ]
        prompt = tokenizer.apply_chat_template(
            messages[:1], chat_template=chat_template, add_generation_prompt=True, tokenize=False, thinking=True
        )
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=chat_template,
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
            thinking=True,
        )
        assert tokenizer.decode(result["input_ids"]).startswith(prompt)
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained == "The sky scatters shorter wavelengths.</think>It is blue.<｜end▁of▁sentence｜>"


class TestGlm4MoeTrainingChatTemplate:
    def test_assistant_masks_tool_call_without_content(self):
        # transformers < 5.23 keeps `None`-valued keys, which the original template renders as the text `None` (#8451)
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-Glm4MoeForCausalLM")
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "Multiply 3 by 4."},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "content": "12"},
            {"role": "assistant", "content": "It is 12."},
        ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained.startswith("\n<think></think>\n<tool_call>multiply")

    @pytest.mark.parametrize(
        "tokenizer_name, chat_template",
        [
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", glm4_7_chat_template, id="glm4.7"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_chat_template,
                id="glm5",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_1_chat_template,
                id="glm5.1",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_2_chat_template,
                id="glm5.2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_3_chat_template,
                id="glm5.3",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_3_v2_chat_template,
                id="glm5.3-v2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                None,
                id="glm5.3-flash",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.17.0"),
                        reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                glm5_3_flash_v2_chat_template,
                id="glm5.3-flash-v2",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.17.0"),
                        reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                    ),
                ],
            ),
            pytest.param(
                "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
                glm5_3_flash_v3_chat_template,
                id="glm5.3-flash-v3",
                marks=[
                    require_vision,
                    pytest.mark.skipif(
                        Version(transformers.__version__) < Version("5.17.0"),
                        reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                    ),
                ],
            ),
        ],
    )
    def test_later_templates_assistant_masks_tool_call_without_content(self, tokenizer_name, chat_template):
        # Same as above for the later GLM templates, whose generation prompt pre-fills `<think>`: the trained turn
        # starts after it, and the tool-call turn is closed by `<|observation|>`
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:
            tokenizer.chat_template = chat_template
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "Multiply 3 by 4."},
            {"role": "assistant", "content": None, "tool_calls": tool_calls},
            {"role": "tool", "content": "12"},
            {"role": "assistant", "content": "It is 12."},
        ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained.startswith("</think><tool_call>multiply")
        assert "None" not in trained
        assert "<|observation|>" in trained

    @pytest.mark.parametrize(
        "tokenizer_name, chat_template",
        [
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", None, id="glm4-moe"),
            pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", glm4_7_chat_template, id="glm4.7"),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_chat_template,
                id="glm5",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_1_chat_template,
                id="glm5.1",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
            pytest.param(
                "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
                glm5_2_chat_template,
                id="glm5.2",
                marks=pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.11.0"),
                    reason="GLM-5.2's shared indexer was introduced in transformers-5.11.0",
                ),
            ),
        ],
    )
    def test_assistant_masks_reasoning_with_thinking_disabled(self, tokenizer_name, chat_template):
        # With thinking off, the generation prompt already ends after `</think>`, so the model never generates the
        # thinking block: it stays out of the trained tokens even when the turn has reasoning
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        if chat_template is not None:
            tokenizer.chat_template = chat_template
        messages = [
            {"role": "user", "content": "What color is the sky?"},
            {"role": "assistant", "reasoning_content": "Rayleigh scattering.", "content": "It is blue."},
        ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
            enable_thinking=False,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained.strip() == "It is blue.<|user|>"


@require_vision
@pytest.mark.skipif(
    Version(transformers.__version__) < Version("5.11.0"),
    reason="DiffusionGemma was introduced in transformers 5.11.0",
)
class TestDiffusionGemmaTrainingChatTemplate:
    @pytest.mark.parametrize("with_tool_response", [False, True])
    def test_assistant_masks_tool_call_trains_stop_token(self, with_tool_response):
        # The model ends a tool call with `<|tool_response>`, a stop token of the checkpoint: it must be trained (#8567)
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-DiffusionGemmaForBlockDiffusion")
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "Multiply 3 by 4."},
            {"role": "assistant", "tool_calls": tool_calls},
        ]
        if with_tool_response:
            messages += [
                {"role": "tool", "name": "multiply", "content": "12"},
                {"role": "assistant", "content": "It is 12."},
            ]
        result = tokenizer.apply_chat_template(
            messages,
            chat_template=get_training_chat_template(tokenizer),
            return_assistant_tokens_mask=True,
            return_dict=True,
            tokenize=True,
        )
        trained = tokenizer.decode(
            [t for t, m in zip(result["input_ids"], result["assistant_masks"], strict=True) if m]
        )
        assert trained.startswith("<|tool_call>call:multiply{a:3,b:4}<tool_call|><|tool_response>")
        assert "response:multiply" not in trained


class TestNamedChatTemplateVariants:
    # A chat template shipped as named variants loads as a dict, e.g., {"default": ..., "tool_use": ..., "rag": ...}
    def test_has_generation_markers(self):
        assert has_generation_markers({"default": cohere_training_chat_template}) is True
        assert has_generation_markers({"default": cohere_chat_template}) is False

    def test_unsupported_default_variant(self):
        tokenizer = AutoTokenizer.from_pretrained("trl-internal-testing/tiny-CohereForCausalLM")
        tokenizer.chat_template = {"default": "{{ messages[0]['content'] }}", "tool_use": cohere_chat_template}
        with pytest.raises(ValueError, match="not training-compatible"):
            get_training_chat_template(tokenizer)


@pytest.mark.parametrize(
    "model_name",
    [
        pytest.param(
            "trl-internal-testing/tiny-BeamForCausalLM",
            id="beam",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.20.1"),
                reason="Beam was introduced in transformers-5.20.1",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Glm4MoeForCausalLM", id="glm4-moe"),
        pytest.param(
            "trl-internal-testing/tiny-GlmMoeDsaForCausalLM",
            id="glm-moe-dsa",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="Later GLM templates only get a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Glm5NextForConditionalGeneration",
            id="glm5.3-flash",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.17.0"),
                    reason="GLM-5.3-Flash was introduced in transformers-5.17.0",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-GptOssForCausalLM", id="gpt-oss"),
        pytest.param(
            "trl-internal-testing/tiny-LagunaForCausalLM",
            id="laguna",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="Laguna only gets a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2ForCausalLM",
            id="lfm2",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="LFM2 reuses the new-style response template of LFM2.5, which requires transformers>=5.13",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
            id="lfm2.5",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
            id="lfm2.5-vl",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="LFM2.5 only ships a new-style response template, which requires transformers>=5.13",
                ),
            ],
        ),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.1", id="llama3.1"),
        pytest.param("trl-internal-testing/tiny-LlamaForCausalLM-3.2", id="llama3.2"),
        pytest.param(
            "trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5",
            id="minicpm5",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="MiniCPM5 only gets a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-Mistral3ForConditionalGeneration",
            id="mistral3",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    not _SUPPORTS_RESPONSE_TEMPLATE,
                    reason="Mistral Medium 3.5 ships a new-style response template, which requires transformers>=5.13",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration",
            id="muse-glimmer",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.15.0"),
                    reason="Muse Glimmer was introduced in transformers-5.15.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-nano",
            id="nemotron3-nano",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-super",
            id="nemotron3-super",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-ultra",
            id="nemotron3-ultra",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning",
            id="nemotron3.5-lightning",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.3.0"),
                reason="Nemotron 3.5 tokenizer requires transformers>=5.3.0",
            ),
        ),
        pytest.param(
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            id="olmo3-instruct",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="OLMo 3 only gets a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5"),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM", id="qwen3-moe"),
        pytest.param(
            # Same model as `qwen3`, but shipping the response template itself instead of relying on
            # `add_response_schema` to supply it — so `_load` must leave it alone.
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM-ResponseTemplate",
            id="qwen3-moe-response-template",
            marks=pytest.mark.skipif(
                not _SUPPORTS_RESPONSE_TEMPLATE,
                reason="Fixture ships a new-style response template, which requires transformers>=5.13",
            ),
        ),
        pytest.param("trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder", id="qwen3-coder"),
        pytest.param("trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next", id="qwen3-coder-next"),
        pytest.param("trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507", id="qwen3-instruct-2507"),
        pytest.param("trl-internal-testing/tiny-Qwen3VLForConditionalGeneration", id="qwen3-vl", marks=require_vision),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink",
            id="qwen3.5-nothink",
            marks=require_vision,
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think", id="qwen3.5-think", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6", id="qwen3.6-moe", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8", id="qwen3.8", marks=require_vision
        ),
        pytest.param(
            "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration",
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
            id="qwen4-moe",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.26.0"),
                    reason="Qwen4 models were introduced in transformers-5.26.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            id="gemma4",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.5.0"),
                    reason="Gemma4 models were introduced in transformers-5.5.0",
                ),
            ],
        ),
        pytest.param(
            "trl-internal-testing/tiny-Inkling2ForConditionalGeneration",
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
            "trl-internal-testing/tiny-MuseSparkForConditionalGeneration",
            id="muse-spark",
            marks=[
                require_vision,
                pytest.mark.skipif(
                    Version(transformers.__version__) < Version("5.20.0"),
                    reason="Muse Spark Open was introduced in transformers-5.20.0",
                ),
            ],
        ),
    ],
)
@pytest.mark.xfail(
    condition=Version(transformers.__version__) < Version("5.0.0"),
    reason="Response parsing is not supported in transformers versions below 5.0.0",
    strict=True,
)
@require_response_parsing
class TestParseResponse:
    def _load(self, model_name):
        # A (model, chat template) pair stands for the same tiny model with another form of its chat template
        model_name, chat_template = model_name if isinstance(model_name, tuple) else (model_name, None)
        if "ForCausalLM" in model_name:
            self.is_vlm = False
            processing_class = AutoTokenizer.from_pretrained(model_name)
            tokenizer = processing_class
        elif "ForConditionalGeneration" in model_name:
            self.is_vlm = True
            processing_class = AutoProcessor.from_pretrained(model_name)
            tokenizer = processing_class.tokenizer

        if chat_template is not None:
            processing_class.chat_template = chat_template

        # Nothing to add for models that already ship a new-style `response_template` or a legacy
        # `response_schema`; `add_response_schema` only knows a fixed set of chat templates and raises otherwise.
        has_template = getattr(tokenizer, "response_template", None) is not None
        has_schema = getattr(tokenizer, "response_schema", None) is not None
        if not has_template and not has_schema:
            processing_class = add_response_schema(processing_class)

        return processing_class

    def test_parse_response(self, model_name):
        if model_name in ("trl-internal-testing/tiny-GptOssForCausalLM",) and Version(
            transformers.__version__
        ) < Version("5.5.0"):
            pytest.skip("Upstream bug in response parsing (see #5753; fixed in transformers#45166)")
        processing_class = self._load(model_name)
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": "12"},
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix)
        assert parsed == expected

    def test_parse_response_with_reasoning_content(self, model_name):
        if model_name in (
            "trl-internal-testing/tiny-Gemma4ForConditionalGeneration",
            "trl-internal-testing/tiny-Lfm2ForCausalLM",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.1",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
            ("trl-internal-testing/tiny-Olmo3ForCausalLM", olmo3_instruct_chat_template),
            "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507",
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder",
            "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next",
            "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration",
        ):
            pytest.skip("This tokenizer doesn't support inline reasoning_content.")
        if model_name == "trl-internal-testing/tiny-GptOssForCausalLM" and not _SUPPORTS_RESPONSE_TEMPLATE:
            # gpt-oss surfaces the analysis channel as `thinking` (separate from `content`) only with the new-style
            # `response_template` parser. The legacy `gptoss_schema` folds the analysis channel into `content`.
            pytest.skip("gpt-oss thinking/content separation requires the response_template parser (>= 5.13).")

        processing_class = self._load(model_name)
        # gpt-oss, Beam and LFM2.5 use the `thinking` field name (matching their own chat templates, which read it back
        # off the message) rather than the `reasoning_content` convention used by other models.
        reasoning_field = (
            "thinking"
            if model_name
            in (
                "trl-internal-testing/tiny-BeamForCausalLM",
                "trl-internal-testing/tiny-GptOssForCausalLM",
                "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5",
                "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5",
            )
            else "reasoning_content"
        )
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", reasoning_field: "Hmmm.", "content": "12"},
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        # enable_thinking=True is required here because the Qwen3.5 NoThink fixture disables thinking by default
        # for the generation prompt. Only pass it to templates that use it: processors warn otherwise (#7811).
        template_kwargs = {"enable_thinking": True} if "enable_thinking" in processing_class.chat_template else {}
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True, **template_kwargs
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix)
        assert parsed == expected

    def test_parse_response_tool_call(self, model_name):
        if model_name in (
            "trl-internal-testing/tiny-GptOssForCausalLM",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.1",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        ) and Version(transformers.__version__) < Version("5.5.0"):
            pytest.skip("Upstream bug in response parsing (see #5753; fixed in transformers#45166)")
        processing_class = self._load(model_name)
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {
                "role": "assistant",
                # "content" is required here because VLM processors crash on tokenize=True without it
                # (KeyError in processing_utils.py). See huggingface/transformers#45290.
                "content": "",
                "tool_calls": tool_calls,
            },
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix, tools=[multiply, addition])
        assert parsed == expected

    def test_parse_response_tool_call_with_content(self, model_name):
        if model_name in (
            "trl-internal-testing/tiny-LlamaForCausalLM-3.1",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        ):
            pytest.skip("Llama 3.1 / 3.2 templates only allow a single tool call per assistant turn, with no content.")
        if model_name == "trl-internal-testing/tiny-GptOssForCausalLM" and not _SUPPORTS_RESPONSE_TEMPLATE:
            # gpt-oss surfaces the content-before-tool-call (analysis channel) as `thinking` only with the new-style
            # `response_template` parser. The legacy `gptoss_schema` folds the analysis channel into `content`.
            pytest.skip("gpt-oss thinking-before-tool-call requires the response_template parser (>= 5.13).")
        processing_class = self._load(model_name)
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        assistant = {"role": "assistant", "tool_calls": tool_calls}
        if model_name in (
            "trl-internal-testing/tiny-BeamForCausalLM",
            "trl-internal-testing/tiny-GptOssForCausalLM",
        ):
            assistant["thinking"] = "Let's call the tool."
            assistant["content"] = ""
        elif model_name == "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration":
            # Muse Glimmer renders one ATEM channel per assistant turn: a turn carrying tool calls has no `to=user`
            # channel, so plain content is dropped. Text alongside a tool call belongs in the `to=self` channel.
            assistant["reasoning_content"] = "Let's call the tool."
            assistant["content"] = ""
        else:
            assistant["content"] = "Let's call the tool."
        messages = [{"role": "user", "content": "What is 3*4?"}, assistant]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix, tools=[multiply, addition])
        assert parsed == expected

    def test_parse_response_tool_call_without_arguments(self, model_name):
        if model_name in ("trl-internal-testing/tiny-GptOssForCausalLM",) and Version(
            transformers.__version__
        ) < Version("5.5.0"):
            pytest.skip("Upstream bug in response parsing (see #5753; fixed in transformers#45166)")
        processing_class = self._load(model_name)
        tool_calls = [{"type": "function", "function": {"name": "ping", "arguments": {}}}]
        messages = [
            {"role": "user", "content": "Ping the service."},
            {
                "role": "assistant",
                # "content" is required here because VLM processors crash on tokenize=True without it
                # (KeyError in processing_utils.py). See huggingface/transformers#45290.
                "content": "",
                "tool_calls": tool_calls,
            },
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix)
        assert parsed == expected

    def test_parse_response_multiple_tool_calls(self, model_name):
        if model_name in (
            "trl-internal-testing/tiny-GptOssForCausalLM",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.1",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        ):
            pytest.skip("This template only renders one tool call per assistant message.")
        processing_class = self._load(model_name)
        tool_calls = [
            {"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}},
            {"type": "function", "function": {"name": "addition", "arguments": {"a": 4, "b": 3}}},
        ]
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {
                "role": "assistant",
                # "content" is required here because VLM processors crash on tokenize=True without it
                # (KeyError in processing_utils.py). See huggingface/transformers#45290.
                "content": "",
                "tool_calls": tool_calls,
            },
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix, tools=[multiply, addition])
        assert parsed == expected

    @pytest.mark.skipif(
        not _SUPPORTS_PARSE_RESPONSE_TOOLS,
        reason="Typing tool-call arguments with the tool's JSON schema requires transformers>=5.15",
    )
    def test_parse_response_tool_call_argument_types(self, model_name):
        if model_name == "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration":
            pytest.skip("Muse Glimmer ships its own response template, which JSON-parses `75001` as an int.")
        processing_class = self._load(model_name)
        if model_name == "trl-internal-testing/tiny-MuseSparkForConditionalGeneration":
            pytest.skip("The Muse Spark Open response template reads argument values as JSON, before the tool schema.")
        if model_name == "trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5" and Version(
            transformers.__version__
        ) < Version("5.28.0"):
            pytest.skip("Before transformers 5.28.0, `75001` is read as an int (see transformers#51683).")
        # A string that looks like a number must stay a string, and every other JSON type must come back typed
        arguments = {"zip_code": "75001", "days": 3, "threshold": 0.5, "metric": True, "fields": ["rain", "wind"]}
        tool_calls = [{"type": "function", "function": {"name": "get_weather", "arguments": arguments}}]
        messages = [
            {"role": "user", "content": "What's the weather in Paris?"},
            {
                "role": "assistant",
                # "content" is required here because VLM processors crash on tokenize=True without it
                # (KeyError in processing_utils.py). See huggingface/transformers#45290.
                "content": "",
                "tool_calls": tool_calls,
            },
        ]
        expected = messages[-1]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], tools=[get_weather], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(
            messages, tools=[get_weather], tokenize=True, return_dict=True
        ).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        parsed = parse_response(tokenizer, response, prefix=prefix, tools=[get_weather])
        assert parsed == expected

    def test_parse_response_malformed_tool_call(self, model_name):
        if model_name != "trl-internal-testing/tiny-Qwen3MoeForCausalLM":
            pytest.skip("For simplicity, we only test the malformed tool call case on one tokenizer.")
        processing_class = self._load(model_name)
        text = '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}\n</tool_call><|im_end|>'
        assistant_text = processing_class(text)["input_ids"]
        prefix = processing_class.apply_chat_template(
            [{"role": "user", "content": "What is 3*4?"}], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        parsed = parse_response(processing_class, assistant_text, prefix=prefix)
        expected = {
            "role": "assistant",
            "content": '<tool_call>\n{"name": "multiply", "arguments": {"a": 3, "b": 4}\n</tool_call>',
        }

        assert parsed == expected

    def test_parse_response_truncated(self, model_name):
        processing_class = self._load(model_name)
        # Here we use 2 tool calls as it seems to be a more common source of failure when truncated.
        # Llama 3.1 / 3.2 templates only allow a single tool call per assistant turn, so fall back to one.
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        if model_name not in (
            "trl-internal-testing/tiny-LlamaForCausalLM-3.1",
            "trl-internal-testing/tiny-LlamaForCausalLM-3.2",
        ):
            tool_calls.append({"type": "function", "function": {"name": "addition", "arguments": {"a": 4, "b": 3}}})
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": "", "tool_calls": tool_calls},
        ]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        response = text[len(prefix) :]
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        # Truncate the response mid-tool-call and just check that parsing doesn't crash.
        for end in range(1, len(response)):
            parse_response(tokenizer, response[:end], prefix=prefix)

    @pytest.mark.parametrize("content", ["Let's call the tool.", "Let's call the tool.\n", "Let's call the tool.\n\n"])
    @pytest.mark.skipif(not _SUPPORTS_RESPONSE_TEMPLATE, reason="Requires the response_template parser (>= 5.13)")
    def test_parse_response_qwen3_keeps_newlines_before_tool_call(self, model_name, content):
        processing_class = self._load(model_name)
        tokenizer = processing_class.tokenizer if self.is_vlm else processing_class
        if tokenizer.response_template != qwen3_template:
            pytest.skip("Only the templates that `qwen3_template` parses add a newline before the first tool call.")
        # The Qwen3 template adds one newline between the content and the first tool call. Parsing must keep the
        # newlines the model wrote beyond that one, so that re-rendering the parsed message gives back the same tokens.
        tool_calls = [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 3, "b": 4}}}]
        messages = [
            {"role": "user", "content": "What is 3*4?"},
            {"role": "assistant", "content": content, "tool_calls": tool_calls},
        ]
        messages = prepare_multimodal_messages(messages) if self.is_vlm else messages
        prefix = processing_class.apply_chat_template(
            messages[:1], add_generation_prompt=True, tokenize=True, return_dict=True
        ).input_ids
        text = processing_class.apply_chat_template(messages, tokenize=True, return_dict=True).input_ids
        if self.is_vlm:  # VLM processors return batched output
            prefix = prefix[0]
            text = text[0]
        parsed = parse_response(tokenizer, text[len(prefix) :], prefix=prefix)
        assert parsed["content"] == content
        rendered = [messages[0], prepare_multimodal_messages([parsed])[0] if self.is_vlm else parsed]
        rerendered = processing_class.apply_chat_template(rendered, tokenize=True, return_dict=True).input_ids
        assert (rerendered[0] if self.is_vlm else rerendered) == text


class TestChatTemplatesDocumentation:
    def _documented(self, path):
        # Templates documented in a `### ` heading, which may list several of them
        headings = [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("### ")]
        return set(re.findall(r"`([\w.]+\.jinja)`", "\n".join(headings)))

    def test_every_template_in_readme(self):
        documented = self._documented(_CHAT_TEMPLATES_DIR / "README.md")
        missing = sorted(path.name for path in _CHAT_TEMPLATES_DIR.glob("*.jinja") if path.name not in documented)
        assert missing == []

    def test_every_training_template_in_docs(self):
        documented = self._documented(Path(__file__).parents[1] / "docs" / "source" / "chat_templates.md")
        missing = sorted(
            path.name for path in _CHAT_TEMPLATES_DIR.glob("*_training.jinja") if path.name not in documented
        )
        assert missing == []


class TestChatTemplatesCoverage:
    def test_every_stored_template_is_tested(self):
        # Regenerating a tiny model silently drops the coverage of its earlier template (#7492)
        source = Path(__file__).read_text(encoding="utf-8")
        tested = set(re.findall(r"\b(\w+)_chat_template\b", source))
        shipped = set()
        for model_id in set(re.findall(r'"(trl-internal-testing/[\w.-]+)"', source)):
            try:
                path = hf_hub_download(model_id, "chat_template.jinja", revision=MODEL_REVISIONS[model_id])
            except EntryNotFoundError:
                continue
            shipped.add(Path(path).read_text(encoding="utf-8").removesuffix("\n"))
        untested = sorted(
            path.name
            for path in _CHAT_TEMPLATES_DIR.glob("*.jinja")
            if not path.name.endswith("_training.jinja")
            and path.stem not in tested
            and path.read_text(encoding="utf-8").removesuffix("\n") not in shipped
        )
        assert untested == []
