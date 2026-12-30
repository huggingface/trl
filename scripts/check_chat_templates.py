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

"""
Check that the chat template each reference Hub repo currently ships is one of the templates stored in
`trl/chat_templates/`. TRL recognizes a model by exact match against these copies, so a repo that changes its chat
template stops being recognized until the new revision is stored.

For each stored template, `REPOS` lists the repo it comes from and the most-downloaded chat checkpoint that ships it,
so a popular checkpoint that changes its chat template on its own is caught too.

It also checks that the model stops generating where its training template ends an assistant turn: the last token
trained for each assistant turn (a final answer, and a tool call if the template supports tools) must be one of the
repo's stop tokens (`eos_token_id` of `generation_config.json`, else of `config.json`), or the end-of-turn token TRL
adds to them when training (#8564).

Some reference repos are gated, so the Hugging Face token in use needs access to them.

Usage, from the repository root:

```sh
python scripts/check_chat_templates.py
```
"""

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoProcessor, ProcessorMixin

from trl.chat_template_utils import (
    get_chat_template_end_of_turn_token_id,
    get_training_chat_template,
    supports_tool_calling,
)
from trl.data_utils import prepare_multimodal_messages


MESSAGES = [
    {"role": "user", "content": "What is 2 * 3?"},
    {"role": "assistant", "content": "The result is 6."},
]
TOOL_MESSAGES = [
    {"role": "user", "content": "What is 2 * 3?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": "multiply", "arguments": {"a": 2, "b": 3}}}],
    },
    {"role": "tool", "name": "multiply", "content": "6"},
    {"role": "assistant", "content": "The result is 6."},
]
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "multiply",
            "description": "Multiply two integers.",
            "parameters": {
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        },
    }
]


REPOS = [
    "allenai/Olmo-3-7B-Instruct",
    "allenai/Olmo-3-7B-Instruct-SFT",
    "allenai/Olmo-3.1-32B-Instruct",
    "allenai/Olmo-3-7B-Think",
    "allenai/Olmo-3-7B-Think-SFT",
    "allenai/Olmo-3-32B-Think",
    "CohereLabs/aya-expanse-8b",
    "CohereLabs/tiny-aya-earth",
    "deepseek-ai/DeepSeek-R1",
    "deepseek-ai/DeepSeek-R1-0528",
    "deepseek-ai/DeepSeek-R1-0528-Qwen3-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-V3",
    "deepseek-ai/DeepSeek-V3-0324",
    "deepseek-ai/DeepSeek-V3.1",
    "deepseek-ai/DeepSeek-V3.2-Exp",
    "deepseek-ai/DeepSeek-V4.1-Flash",
    "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "google/diffusiongemma-26B-A4B-it",
    "google/gemma-2-2b-it",
    "google/gemma-3-4b-it",
    "google/gemma-4-31B-it",
    "google/gemma-4-E2B-it",
    "google/gemma-4-E4B-it",
    "google/gemma-7b-it",
    "HuggingFaceM4/idefics2-8b",
    "HuggingFaceM4/Idefics3-8B-Llama3",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "HuggingFaceTB/SmolLM3-3B",
    "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
    "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    "LiquidAI/d1-3B",
    "LiquidAI/LFM2-1.2B",
    "LiquidAI/LFM2.5-1.2B-Instruct",
    "LiquidAI/LFM2.5-2.6B",
    "LiquidAI/LFM2.5-230M",
    "LiquidAI/LFM2.5-24B-A2B",
    "LiquidAI/LFM2.5-VL-3B",
    "LiquidAI/LFM2.5-VL-450M",
    "LiquidAI/LFM3-1.7B",
    "llava-hf/llava-v1.6-mistral-7b-hf",
    "meta-llama/Llama-3.1-8B-Instruct",
    "meta-llama/Llama-3.2-1B-Instruct",
    "meta-llama/Meta-Llama-3-8B-Instruct",
    "meta-models/Muse-Glimmer-30B",
    "meta-models/Muse-Spark-Open-816B-A42B",
    "microsoft/Phi-3-mini-4k-instruct",
    "microsoft/Phi-3.5-mini-instruct",
    "microsoft/phi-4",
    "microsoft/Phi-4-mini-instruct",
    "microsoft/Phi-4-mini-reasoning",
    "mistralai/Mistral-7B-Instruct-v0.2",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "mistralai/Mixtral-8x22B-Instruct-v0.1",
    "mistralai/Mistral-Nemo-Instruct-2407",
    "mistralai/Mistral-Large-4-1T-A52B",
    "mistralai/Mistral-Medium-3.5-128B",
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
    "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
    "openai/gpt-oss-20b",
    "openbmb/MiniCPM-V-4.7-35B-A3B",
    "openbmb/MiniCPM-V-4.7-1B",
    "openbmb/MiniCPM5-2B",
    "poolside/Laguna-M.1",
    "poolside/Laguna-S-2.1",
    "poolside/Laguna-XS-2.1",
    "poolside/Laguna-XS.2",
    "Qwen/Qwen1.5-7B",
    "Qwen/Qwen1.5-7B-Chat",
    "Qwen/Qwen2-7B",
    "Qwen/Qwen2-7B-Instruct",
    "Qwen/Qwen2-VL-2B-Instruct",
    "Qwen/Qwen2.5-0.5B",
    "Qwen/Qwen2.5-32B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "Qwen/Qwen2.5-VL-3B-Instruct",
    "Qwen/Qwen2.5-VL-7B-Instruct",
    "Qwen/Qwen3-0.6B",
    "Qwen/Qwen3-4B-Instruct-2507",
    "Qwen/Qwen3-4B-Thinking-2507",
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-8B-Base",
    "Qwen/Qwen3-Coder-30B-A3B-Instruct",
    "Qwen/Qwen3-Coder-Next",
    "Qwen/Qwen3-VL-2B-Instruct",
    "Qwen/Qwen3-VL-8B-Instruct",
    "Qwen/Qwen3.5-0.8B",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.6-35B-A3B",
    "Qwen/Qwen3.8-27B",
    "thinkingmachines/Inkling",
    "TinyLlama/TinyLlama-1.1B-Chat-v0.6",
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "zai-org/GLM-4.5",
    "zai-org/GLM-4.5-Air",
    "zai-org/GLM-4.7",
    "zai-org/GLM-4.7-Flash",
    "zai-org/GLM-5",
    "zai-org/GLM-5.1",
    "zai-org/GLM-5.2",
    "zai-org/GLM-5.3",
    "zai-org/GLM-5.3-Flash",
    "zai-org/GLM-5.4",
]


def get_chat_template(api, repo):
    # Same precedence as transformers: `chat_template.jinja`, then `chat_template.json` (processors), then the
    # `chat_template` field of `processor_config.json` (older processors), then that of `tokenizer_config.json`
    files = api.list_repo_files(repo)
    if "chat_template.jinja" in files:
        return Path(hf_hub_download(repo, "chat_template.jinja")).read_text(encoding="utf-8")
    for filename in ("chat_template.json", "processor_config.json", "tokenizer_config.json"):
        if filename in files:
            chat_template = json.loads(Path(hf_hub_download(repo, filename)).read_text(encoding="utf-8")).get(
                "chat_template"
            )
            if isinstance(chat_template, list):  # named variants: the stored copy is the `default` one
                chat_template = {variant["name"]: variant["template"] for variant in chat_template}["default"]
            if chat_template is not None:
                return chat_template


def get_stop_token_ids(api, repo):
    files = api.list_repo_files(repo)
    filename = "generation_config.json" if "generation_config.json" in files else "config.json"
    config = json.loads(Path(hf_hub_download(repo, filename)).read_text(encoding="utf-8"))
    eos_token_id = config.get("eos_token_id", config.get("text_config", {}).get("eos_token_id"))
    return {eos_token_id} if isinstance(eos_token_id, int) else set(eos_token_id or [])


def get_unstopped_turn_ends(api, repo, chat_template):
    processing_class = AutoProcessor.from_pretrained(repo)
    processing_class.chat_template = chat_template
    training_chat_template = (
        get_training_chat_template(processing_class, require_prefix_preservation=False) or chat_template
    )
    stop_token_ids = get_stop_token_ids(api, repo)
    stop_token_ids.add(get_chat_template_end_of_turn_token_id(processing_class, chat_template=training_chat_template))
    messages, tools = (TOOL_MESSAGES, TOOLS) if supports_tool_calling(processing_class) else (MESSAGES, None)
    tokenizer = processing_class
    if isinstance(processing_class, ProcessorMixin):
        tokenizer = processing_class.tokenizer
        messages = prepare_multimodal_messages(messages)
    output = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        chat_template=training_chat_template,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    input_ids, mask = output["input_ids"], output["assistant_masks"]
    # The last token of each assistant turn (masked span), skipping trailing whitespace
    turn_ends = [
        next(t for t in reversed(input_ids[: i + 1]) if tokenizer.decode([t]).strip())
        for i in range(len(mask))
        if mask[i] and (i + 1 == len(mask) or not mask[i + 1])
    ]
    return [tokenizer.convert_ids_to_tokens(t) for t in turn_ends if t not in stop_token_ids]


def main():
    stored = {path.read_text(encoding="utf-8") for path in Path("trl/chat_templates").glob("*.jinja")}
    api = HfApi()
    failed = []
    for repo in REPOS:
        chat_template = get_chat_template(api, repo)
        if chat_template not in stored:
            print(f"{repo}: the chat template it ships is not stored in trl/chat_templates/")
            failed.append(repo)
        elif unstopped := get_unstopped_turn_ends(api, repo, chat_template):
            print(f"{repo}: the training chat template ends an assistant turn on {unstopped}, not a stop token")
            failed.append(repo)
    print(f"{len(REPOS) - len(failed)}/{len(REPOS)} reference repos pass")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
