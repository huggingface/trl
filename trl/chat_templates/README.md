# Chat Templates

Jinja2 chat templates stored here serve two purposes:

1. **Identity comparison**: detecting which model is being used (by comparing `tokenizer.chat_template` against known templates) to add the appropriate response schema (`add_response_schema`) or swap in a training template (`get_training_chat_template`).
2. **Training patches**: modified templates that fix training-specific issues (prefix-preservation for GRPO, `{% generation %}` markers for SFT assistant-only loss).

**Why prefix-preserving?** The GRPO tool call loop extracts tool response formatting tokens by comparing tokenizations with and without tool messages appended (`_get_tool_suffix_ids`). This requires the chat template to be *prefix-preserving*: appending messages must not change how earlier messages are rendered.

**Why generation-tagged?** SFT with `assistant_only_loss=True` requires the chat template to include `{% generation %}` / `{% endgeneration %}` markers around assistant output, so `return_assistant_tokens_mask=True` can produce correct masks. Most model templates don't include these markers natively.

**Why `_v2`?** Identity comparison is exact, so when a model repo changes its chat template, the new revision is stored next to the original as `<name>_v2.jinja` (then `_v3`, ...) and both are recognized. The suffix only orders revisions as they are added; each section below says where the revision comes from.

**How is drift detected?** A weekly CI job runs `scripts/check_chat_templates.py`, which fails when one of its reference Hub repos ships a chat template that is not stored here. For each stored template, `REPOS` in that script lists the repo it comes from and the most-downloaded chat checkpoint that ships it; when adding a template, add both.

## Original templates

Used for identity comparison only.

### `cohere.jinja`

Original Cohere chat template (as shipped by `CohereLabs/aya-expanse-8b`).

### `cohere2.jinja`

Original Cohere2 chat template (as shipped by `CohereLabs/tiny-aya-earth`).

### `deepseek_r1_distill.jinja`

DeepSeek-R1-Distill chat template, shipped byte-identically by every distill checkpoint (both the Qwen and the Llama ones) since February 2025 (for example `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` since [3865e12](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/commit/3865e12a1eb7cbd641ab3f9dfc28c588c6b0c1e9)). It prefills the assistant turn with `<｜Assistant｜><think>\n`, so the model's output starts inside the reasoning block; response parsing uses `deepseek_r1_distill_template`. Assistant turns are re-rendered without their reasoning (the template drops everything up to and including `</think>`), and `tool_calls` are silently dropped whenever `content` is set, so the template does not support tool calling.

### `deepseek_r1_distill_v2.jinja`

Original DeepSeek-R1-Distill chat template, as first shipped by the distill checkpoints (for example `deepseek-ai/DeepSeek-R1-Distill-Qwen-32B` up to [b950d47](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B/commit/b950d47742676362558ae821ef2202f847ac8109), and still by re-uploads such as `casperhansen/deepseek-r1-distill-qwen-32b-awq`). Same as `deepseek_r1_distill.jinja`, except that the generation prompt ends with `<｜Assistant｜>` instead of pre-filling `<｜Assistant｜><think>\n`, so the model generates the `<think>` opener itself.

### `deepseekv3.jinja`

Original DeepSeek-V3 chat template (as shipped by `deepseek-ai/DeepSeek-R1`). Renders tool-call arguments only as strings, so trainers swap in `deepseekv3_training.jinja` when tools are enabled. Response parsing uses `deepseekv3_template`.

### `deepseekv3_v2.jinja`

Later DeepSeek-R1 chat template (as shipped by `deepseek-ai/DeepSeek-R1-0528` and `deepseek-ai/DeepSeek-R1-0528-Qwen3-8B`). Unlike `deepseekv3.jinja`, it closes each user turn with `<｜Assistant｜>`, so the generation prompt adds nothing after a user message, and it renders `<｜tool▁outputs▁end｜>` at the start of the assistant turn that follows tool outputs. Tool-call arguments are still rendered only as strings, so trainers swap in `deepseekv3_v2_training.jinja` when tools are enabled. Response parsing uses `deepseekv3_template`.

### `deepseekv3_v3.jinja`

DeepSeek-V3 chat template (as shipped by `deepseek-ai/DeepSeek-V3`). Same as `deepseek_r1_distill.jinja`, except that it concatenates several system messages, keeps the reasoning in assistant content, and does not pre-fill `<think>` in the generation prompt. Like it, it renders `tool_calls` only when `content` is `None` and never closes a single-call turn, so `supports_tool_calling` rejects it.

### `deepseekv3_v4.jinja`

DeepSeek-V3-0324 chat template (as shipped by `deepseek-ai/DeepSeek-V3-0324` and `deepseek-ai/DeepSeek-Prover-V2-7B`). Same as `deepseekv3_v2.jinja`, except that it keeps the reasoning in assistant content. Tool-call arguments are rendered only as strings, so trainers swap in `deepseekv3_v4_training.jinja` when tools are enabled. Response parsing uses `deepseekv3_template`.

### `deepseekv3_v5.jinja`

DeepSeek-V3.1 chat template (as shipped by `deepseek-ai/DeepSeek-V3.1`, `deepseek-ai/DeepSeek-V3.1-Terminus` and `deepseek-ai/DeepSeek-V3.1-Base`). Unlike the earlier DeepSeek templates, it opens each assistant turn with `<｜Assistant｜>` followed by `</think>`, or by `<think>` in the generation prompt when `thinking=True`, and renders tool calls as `name<｜tool▁sep｜>arguments` with no type or JSON fence. It drops the reasoning from assistant content, and renders tool-call arguments only as strings, so trainers swap in `deepseekv3_v5_training.jinja` when tools are enabled. Response parsing uses `deepseekv3_v5_template`.

### `deepseekv3_v6.jinja`

DeepSeek-V3.2-Exp chat template (as shipped by `deepseek-ai/DeepSeek-V3.2-Exp` and `deepseek-ai/DeepSeek-V3.2-Exp-Base`). Same as `deepseekv3_v5.jinja`, except for the conditions under which it opens an assistant turn and renders the generation prompt (also after a system-only prompt, and the generation prompt also after an assistant message that is not a prefix). Like it, trainers swap in `deepseekv3_v6_training.jinja` when tools are enabled, and response parsing uses `deepseekv3_v5_template`.

### `deepseekv4_1_flash.jinja`

DeepSeek-V4.1-Flash chat template (as shipped by `deepseek-ai/DeepSeek-V4.1-Flash`).

### `deepseekv4_1_flash_1017.jinja`

DeepSeek-V4.1-Flash-1017 chat template (as shipped by `deepseek-ai/DeepSeek-V4.1-Flash-1017`). Same as `deepseekv4_1_flash.jinja`, plus `thinking=` and more `reasoning_effort` values as aliases, `content_blocks` messages, a user message holding only tool results no longer counted as a new user turn, and tool call arguments required to be dicts.

### `diffusion_gemma.jinja`

Original DiffusionGemma chat template (as shipped by `google/diffusiongemma-26B-A4B-it`).

### `gemma.jinja`

Original Gemma chat template. Used by both Gemma (v1) and Gemma2, which ship identical templates.

### `gemma3.jinja`

Original Gemma 3 chat template (as shipped by `google/gemma-3-*` checkpoints). Unlike `gemma.jinja`, this template supports system messages and renders multimodal `content` blocks (text and image) for VLM training.

### `gemma4.jinja`

Original Gemma 4 chat template (as shipped by `google/gemma-4-E2B-it` at [6b7e72c](https://huggingface.co/google/gemma-4-E2B-it/commit/6b7e72c67d3c4556f42b56d5a68b4b8e864c63b4); `google/gemma-4-E4B-it` went through the same revisions). Renders reasoning (`<|channel>thought\n...<channel|>`), assistant `tool_calls` (`<|tool_call>call:<name>{...}<tool_call|>` blocks), and multimodal `content` blocks. Response parsing uses `gemma4_template`.

### `gemma4_v2.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-E2B-it` at [4742fe8](https://huggingface.co/google/gemma-4-E2B-it/commit/4742fe843cc01b9aed62122f6e0ddd13ea48b3d3): the revision the model was released with. Unlike `gemma4.jinja`, it does not render reasoning in assistant turns that carry `tool_calls`. Response parsing reuses `gemma4_template`.

### `gemma4_v3.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-E2B-it` at [b446025](https://huggingface.co/google/gemma-4-E2B-it/commit/b446025c61ecea876162774ee247706056963aba): the revision between the release and `gemma4.jinja`. Unlike `gemma4_v2.jinja`, it renders reasoning in assistant turns that carry `tool_calls`. Response parsing reuses `gemma4_template`.

### `gemma4_v4.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-E2B-it` at [905e84b](https://huggingface.co/google/gemma-4-E2B-it/commit/905e84b50c4d2a365ebde34e685027578e6728db): the revision after `gemma4.jinja`. Differs from it only in emitting `<|image|>`, `<|audio|>` and `<|video|>` placeholders for multimodal tool responses. Response parsing reuses `gemma4_template`.

### `gemma4_v5.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-E2B-it` at [8995379](https://huggingface.co/google/gemma-4-E2B-it/commit/899537982545a3e55ce64d34462b2efa5af85232): the current revision. Unlike the earlier ones, it also renders the reasoning of a final assistant turn. Response parsing reuses `gemma4_template`.

### `gemma4_v6.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-31B-it` at [419b2ef](https://huggingface.co/google/gemma-4-31B-it/commit/419b2efe421994fdfd3394e621983d4cc511cd4f): the revision the model was released with; `google/gemma-4-26B-A4B-it` went through the same revisions. Same as `gemma4_v2.jinja`, except that with thinking disabled the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`). Response parsing reuses `gemma4_template`.

### `gemma4_v7.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-31B-it` at [e51e7dc](https://huggingface.co/google/gemma-4-31B-it/commit/e51e7dcdb6febd74c182fe0cb41c236363ae2ac5): the revision between the release and `gemma4_v8.jinja`. Same as `gemma4_v3.jinja`, except that with thinking disabled the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`). Response parsing reuses `gemma4_template`.

### `gemma4_v8.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-31B-it` at [145dc25](https://huggingface.co/google/gemma-4-31B-it/commit/145dc2508c480a64b47242f160d286cff94a2343): the revision between `gemma4_v7.jinja` and `gemma4_v9.jinja`. Same as `gemma4.jinja`, except that with thinking disabled the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`). Response parsing reuses `gemma4_template`.

### `gemma4_v9.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-31B-it` at [fcf2302](https://huggingface.co/google/gemma-4-31B-it/commit/fcf2302760ae9c6e528a8dbba9dd636e56848237): the revision after `gemma4_v8.jinja`, also shipped by `google/gemma-4-12B-it` at release. Same as `gemma4_v4.jinja`, except that with thinking disabled the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`). Response parsing reuses `gemma4_template`.

### `gemma4_v10.jinja`

Gemma 4 chat template as shipped by `google/gemma-4-31B-it` at [68abe48](https://huggingface.co/google/gemma-4-31B-it/commit/68abe48010cbe15293462fa11e901a60639a44e5): the current revision, also shipped by `google/gemma-4-12B-it`. Same as `gemma4_v5.jinja`, except that with thinking disabled the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`). Response parsing reuses `gemma4_template`.

### `glm4_7.jinja`

Original GLM-4.7 chat template (as shipped by `zai-org/GLM-4.7` and `zai-org/GLM-4.7-Flash`). Same as `glm5.jinja`, except for the whitespace control around the message loop. Response parsing uses `glm4moe_template`.

### `glm4moe.jinja`

Original GLM-4-MoE chat template.

### `glm5.jinja`

Original GLM-5 chat template (as shipped by `zai-org/GLM-5`). Same tool-call format and `<think>` pre-fill as `glm5_3_flash.jinja`, except that with thinking disabled the generation prompt pre-fills `</think>` alone. Response parsing uses `glm4moe_template`.

### `glm5_1.jinja`

Original GLM-5.1 chat template (as shipped by `zai-org/GLM-5.1`). Same as `glm5.jinja`, except that it leaves out tools marked `defer_loading`, renders an empty `<think></think>` in the assistant turns after the last user message, and accepts `tool_reference` tool responses. Response parsing uses `glm4moe_template`.

### `glm5_2.jinja`

Original GLM-5.2 chat template (as shipped by `zai-org/GLM-5.2`). Same as `glm5_1.jinja`, plus a reasoning-effort system line, and with thinking disabled the generation prompt pre-fills `<think></think>`. Response parsing uses `glm4moe_template`.

### `glm5_3.jinja`

GLM-5.3 chat template (as shipped by `zai-org/GLM-5.3` since [ba32f8c](https://huggingface.co/zai-org/GLM-5.3/commit/ba32f8c19c8738e2c57c71798c601d477a7bf844)). Same as `glm5_3_flash.jinja`, except that it is text-only: image, video and audio items render as a notice that the model cannot process them. Response parsing uses `glm4moe_template`.

### `glm5_3_v2.jinja`

Earlier GLM-5.3 chat template (as shipped by `zai-org/GLM-5.3` from [aca966e](https://huggingface.co/zai-org/GLM-5.3/commit/aca966e4e02791568aa6a4ced368624b3d897f42) until [ba32f8c](https://huggingface.co/zai-org/GLM-5.3/commit/ba32f8c19c8738e2c57c71798c601d477a7bf844)). Only the tool-result reordering differs from `glm5_3.jinja`. Response parsing uses `glm4moe_template`.

### `glm5_3_flash.jinja`

GLM-5.3-Flash chat template (as shipped by `zai-org/GLM-5.3-Flash` since [46a050b](https://huggingface.co/zai-org/GLM-5.3-Flash/commit/46a050bec13002ad29ee795c16e61cf4fa3c4a9c) and `zai-org/GLM-5.4`). Same tool-call format as `glm4moe.jinja`, without the newlines around the arguments (`<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>`), and the generation prompt pre-fills `<think>`, so the model's output starts inside the reasoning block. Response parsing uses `glm4moe_template`.

### `glm5_3_flash_v2.jinja`

Original GLM-5.3-Flash chat template (as shipped by `zai-org/GLM-5.3-Flash` before [690b705](https://huggingface.co/zai-org/GLM-5.3-Flash/commit/690b705278a3a58e538fcb37c2ca8b5f9511213c)). Differs from `glm5_3_flash.jinja` in the tool-result reordering, and renders a `None` message content as the text `None`. Response parsing uses `glm4moe_template`.

### `glm5_3_flash_v3.jinja`

Earlier GLM-5.3-Flash chat template (as shipped by `zai-org/GLM-5.3-Flash` from [690b705](https://huggingface.co/zai-org/GLM-5.3-Flash/commit/690b705278a3a58e538fcb37c2ca8b5f9511213c) until [46a050b](https://huggingface.co/zai-org/GLM-5.3-Flash/commit/46a050bec13002ad29ee795c16e61cf4fa3c4a9c), and by `zai-org/GLM-5.3-Flash-BF16` over the same period). Only the tool-result reordering differs from `glm5_3_flash.jinja`. Response parsing uses `glm4moe_template`.

### `gptoss.jinja`

Original GPT-OSS chat template.

### `idefics2.jinja`

Original Idefics2 chat template (as shipped by `HuggingFaceM4/idefics2-8b`). Does not support tool calling.

### `idefics3.jinja`

Original Idefics3 chat template (as shipped by `HuggingFaceM4/Idefics3-8B-Llama3`). Does not support tool calling.

### `inkling.jinja`

Original Inkling chat template (as shipped by `thinkingmachines/Inkling`, `thinkingmachines/Inkling-Small` and `thinkingmachines/Inkling-Small-NVFP4`). Each part of an assistant turn (reasoning, text, tool call) is its own `<|message_model|>` message, and the turn ends with `<|content_model_end_sampling|>`.

### `laguna.jinja`

Original Laguna chat template (as shipped by `poolside/Laguna-XS.2`). Wraps turns in `<user>` / `<assistant>` tags and writes tool calls in the same format as `glm4moe.jinja` (`<tool_call>name\n<arg_key>key</arg_key>\n<arg_value>value</arg_value>\n</tool_call>`). The generation prompt pre-fills `<think>` with `enable_thinking=True` and `</think>` otherwise. Its own `{% generation %}` markers open before `<assistant>`, so they train the generation prompt: TRL swaps in `laguna_training.jinja`. Response parsing uses `laguna_template`.

### `laguna_v2.jinja`

Laguna-M.1 chat template (as shipped by `poolside/Laguna-M.1`). Same as `laguna.jinja`, except that it has no default system message. Response parsing uses `laguna_template`.

### `laguna_v3.jinja`

Laguna 2.1 chat template (as shipped by `poolside/Laguna-XS-2.1`). Same as `laguna.jinja`, without the newlines around the turns, the reasoning and the tool-call arguments (`<tool_call>name<arg_key>key</arg_key><arg_value>value</arg_value></tool_call>`), and without the tool-call format instructions in the system message. It renders the reasoning of assistant turns only with `enable_thinking=True`. Response parsing uses `laguna_template`.

### `laguna_v4.jinja`

Laguna 2.1 chat template (as shipped by `poolside/Laguna-S-2.1`). Same as `laguna_v3.jinja`, except that thinking is enabled by default and `preserve_thinking=True` also renders the reasoning with thinking disabled. Response parsing uses `laguna_template`.

### `lfm2.jinja`

Original LFM2 chat template (as shipped by `LiquidAI/LFM2-*` checkpoints). ChatML-style. Renders `tools` into the system prompt wrapped in `<|tool_list_start|>` / `<|tool_list_end|>`, and wraps `tool` message content in `<|tool_response_start|>` / `<|tool_response_end|>`. It never reads `message['tool_calls']` though, so assistant tool calls are silently dropped: the model is trained to emit `<|tool_call_start|>` / `<|tool_call_end|>` as plain text inside `content`.

### `lfm2_v2.jinja`

Later revision of the LFM2 chat template (as shipped by `LiquidAI/LFM2-1.2B` since [40f3da0](https://huggingface.co/LiquidAI/LFM2-1.2B/commit/40f3da0d0164913923aee9462c23077868b816a3)). Unlike `lfm2.jinja`, it renders assistant `tool_calls`, in the same `<|tool_call_start|>[name(key=value, ...)]<|tool_call_end|>` format as `lfm2_2_5.jinja`, and tolerates a missing `content` alongside them. Response parsing reuses `lfm2_2_5_template`.

### `lfm2_v3.jinja`

LFM2 chat template shipped by `LiquidAI/LFM2-24B-A2B` from [6a74feb](https://huggingface.co/LiquidAI/LFM2-24B-A2B/commit/6a74febc3a311b88d84b3b58162ba7c7bb09c38f) until [a3bbacd](https://huggingface.co/LiquidAI/LFM2-24B-A2B/commit/a3bbacd91a678b97712f0e323e52f8c24ba29542), and still by its re-uploads (e.g., `lmstudio-community/LFM2-24B-A2B-MLX-4bit`). Like `lfm2.jinja`, it never reads `message['tool_calls']`. Unlike it, the tool list is not wrapped in `<|tool_list_start|>` / `<|tool_list_end|>`, tool message content is not wrapped in `<|tool_response_start|>` / `<|tool_response_end|>`, list content is flattened (`text` items concatenated, `image` items rendered as `<image>`), and assistant turns before the last one drop their reasoning (everything up to `</think>`) unless `keep_past_thinking` is set.

### `lfm2_2_5.jinja`

Original LFM2.5 chat template (as shipped by `LiquidAI/LFM2.5-230M` before [13a5383](https://huggingface.co/LiquidAI/LFM2.5-230M/commit/13a53837c4906b4f7405932532ba85d182bb013b), and still by `LiquidAI/LFM2.5-230M-Base`). Unlike `lfm2.jinja`, it renders assistant `tool_calls` — as a single `<|tool_call_start|>[name(key=value, ...)]<|tool_call_end|>` block holding a comma-separated list of Python-style calls — supports a `<think>` block (read off `message.thinking`), and already carries `{% generation %}` markers, so no training patch is needed. Response parsing uses `lfm2_2_5_template`.

### `lfm2_2_5_v2.jinja`

Later revision of the LFM2.5 chat template (as shipped by `LiquidAI/LFM2.5-230M` since [13a5383](https://huggingface.co/LiquidAI/LFM2.5-230M/commit/13a53837c4906b4f7405932532ba85d182bb013b)). Differs from `lfm2_2_5.jinja` only in reading the `<think>` block off `message.thinking`, falling back to `message.reasoning` and `message.reasoning_content`, and rendering it only when it is a non-empty string. Response parsing reuses `lfm2_2_5_template`.

### `lfm2_2_5_v3.jinja`

Later LFM2.5 chat template (as shipped by `LiquidAI/LFM2.5-24B-A2B` before [4d5edc9](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/commit/4d5edc994e9146ba9c02985c126b1c5c10be758e) and `LiquidAI/LFM2.5-2.6B` before [3048f29](https://huggingface.co/LiquidAI/LFM2.5-2.6B/commit/3048f2902ed66200b45e63a9610e026785fc3607)). Same tool-call format as `lfm2_2_5_v2.jinja`, with two rendering differences: the generation prompt pre-fills `<think>`, so the model's output starts inside the reasoning block, and string arguments are escaped (`\\`, `\'`, `\n`, `\r`) while lists render as JSON. Ships its own `{% generation %}` markers, which `get_training_chat_template` replaces with `lfm2_2_5_v3_training.jinja`. Response parsing uses `lfm2_2_5_v3_template`.

### `lfm2_2_5_v4.jinja`

LFM2.5 chat template shipped by `LiquidAI/LFM2.5-1.2B-Instruct` (since [df58c17](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/commit/df58c174f05ff733f83f8cae10ea9298224c8006)), `LiquidAI/LFM2.5-350M`, `LiquidAI/LFM2.5-1.2B-Thinking` and `LiquidAI/LFM2-24B-A2B`. Differs from `lfm2_2_5_v3.jinja` in two ways: the generation prompt does not pre-fill `<think>`, and only the last assistant turn keeps its reasoning, instead of every turn after the last user message. Already carries `{% generation %}` markers, so no training patch is needed. Response parsing reuses `lfm2_2_5_v3_template`.

### `lfm2_2_5_v5.jinja`

Later LFM2.5 chat template (as shipped by `LiquidAI/LFM2.5-24B-A2B` since [4d5edc9](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B/commit/4d5edc994e9146ba9c02985c126b1c5c10be758e) and `LiquidAI/LFM2.5-2.6B` since [3048f29](https://huggingface.co/LiquidAI/LFM2.5-2.6B/commit/3048f2902ed66200b45e63a9610e026785fc3607)). Same as `lfm2_2_5_v3_training.jinja` without its header comment: the Hub repos adopted its `{% generation %}` markers, so `get_training_chat_template` maps it to `lfm2_2_5_v3_training.jinja`. Response parsing reuses `lfm2_2_5_v3_template`.

### `lfm2_2_5_vl.jinja`

Original LFM2.5-VL chat template (as shipped by `LiquidAI/LFM2.5-VL-3B`). Identical to `lfm2_2_5_v3.jinja`, including the escaped string arguments and the multimodal `content` blocks (each `image` item renders as `<image>`), except that the generation prompt does not pre-fill `<think>`. Already carries `{% generation %}` markers, so no training patch is needed. Response parsing reuses `lfm2_2_5_v3_template`.

### `lfm2_2_5_vl_v2.jinja`

LFM2.5-VL chat template shipped by `LiquidAI/LFM2.5-VL-450M`. Same tool-call format as `lfm2_2_5_vl.jinja`, except that string arguments are double-quoted and not escaped, and lists render as Python literals instead of JSON. Only the last assistant turn keeps its reasoning: earlier turns drop their `thinking` and any reasoning left in their content. Already carries `{% generation %}` markers, so no training patch is needed. Response parsing reuses `lfm2_2_5_template`.

### `lfm3.jinja`

Original LFM3 chat template (as shipped by `LiquidAI/LFM3-1.7B` before [f72dfe9](https://huggingface.co/LiquidAI/LFM3-1.7B/commit/f72dfe953f), `LiquidAI/LFM3-1.7B-Base` before [9078183](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/commit/9078183e52) and `LiquidAI/LFM3-VL-2B` before [f0d0e1d](https://huggingface.co/LiquidAI/LFM3-VL-2B/commit/f0d0e1df7b)). ChatML-style. The generation prompt pre-fills `<think>`, or `<think></think>` with `enable_thinking=False`, and every assistant turn renders a think block, empty when it has no reasoning. Ships its own `{% generation %}` markers, which `get_training_chat_template` replaces with `lfm3_training.jinja`.

### `lfm3_v2.jinja`

LFM3 chat template (as shipped by `LiquidAI/LFM3-1.7B` since [f72dfe9](https://huggingface.co/LiquidAI/LFM3-1.7B/commit/f72dfe953f), `LiquidAI/LFM3-1.7B-Base` since [9078183](https://huggingface.co/LiquidAI/LFM3-1.7B-Base/commit/9078183e52) and `LiquidAI/LFM3-VL-2B` since [f0d0e1d](https://huggingface.co/LiquidAI/LFM3-VL-2B/commit/f0d0e1df7b)). Same as `lfm3_training.jinja` without its header comment: the Hub repos adopted its `{% generation %}` markers, so `get_training_chat_template` maps it to `lfm3_training.jinja`.

### `llama3.jinja`

Original Llama 3 chat template.

### `llama3_1.jinja` / `llama3_2.jinja`

Llama 3.1 / 3.2 chat templates (as shipped by `meta-llama/Llama-3.1-8B-Instruct` since [8c22764](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/commit/8c22764a7e3675c50d4c7c9a4edb474456022b16) and `meta-llama/Llama-3.2-1B-Instruct` since [0907763](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct/commit/0907763fe3a4b2e195d576cbc0144e38cdabdce5)). Both render tool calls as a single bare JSON object using the key `parameters` (instead of `arguments`) and support at most one tool call per assistant turn.

### `llama3_1_v2.jinja`

Llama 3.1 chat template shipped by `meta-llama/Llama-3.1-8B-Instruct` from [bedbcc3](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/commit/bedbcc3b91b656331bf7569fa6661dad0cec360f) until [b2a4d0f](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/commit/b2a4d0f33b41fcd59a6d31662cc63b8d53367e1e) (`meta-llama/Llama-3.1-70B-Instruct` and `meta-llama/Llama-3.1-405B-Instruct` went through the same revisions), and still by its re-uploads (e.g., `NousResearch/Meta-Llama-3.1-8B-Instruct`). Same as `llama3.jinja`, except that it always appends the generation prompt, whatever `add_generation_prompt` is. It renders no tools.

### `llava_next.jinja`

Original Llava-Next chat template (as shipped by `llava-hf/llava-v1.6-mistral-7b-hf`). Renders multimodal `content` blocks in the LLaVA / Mistral `[INST] ... [/INST]` format. Does not support tool calling.

### `minicpm5.jinja`

Original MiniCPM5 chat template (as shipped by `openbmb/MiniCPM5-2B`). ChatML format with an always-rendered thinking block (`<think>\n\n</think>\n\n` when the turn has no reasoning) and XML `<function>` tool calls. Unlike Qwen3, past assistant turns keep their reasoning, so the template is already prefix-preserving. Response parsing uses `minicpm5_template`.

### `minicpmv4_7.jinja`

Original MiniCPM-V 4.7 chat template (as shipped by `openbmb/MiniCPM-V-4.7-35B-A3B` and `openbmb/MiniCPM-V-4.7-1B`). Same format as `qwen3_5_nothink.jinja`, except that images and videos render as a bare `<|image_pad|>` / `<|video_pad|>` (without `<|vision_start|>` / `<|vision_end|>` or vision ids), the content parts are joined with `\n`, and assistant turns before the last user query (or with no reasoning) keep an empty `<think>\n\n</think>\n\n` block.

### `mistral.jinja`

Mistral chat template (as shipped by `mistralai/Mistral-7B-Instruct-v0.1`, `mistralai/Mistral-7B-Instruct-v0.2` and `mistralai/Mixtral-8x7B-Instruct-v0.1` from July 2024 until [f34bdf2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/commit/f34bdf28eac2f42ef39caa783a0790ca99ba9bc8)). Renders the `[INST] ... [/INST]` format, with the system message prepended to the first user turn, and requires the roles to alternate between user and assistant. Does not support tool calling.

### `mistral_v2.jinja`

Mistral chat template (as shipped by `mistralai/Mistral-7B-Instruct-v0.1`, `mistralai/Mistral-7B-Instruct-v0.2` and `mistralai/Mixtral-8x7B-Instruct-v0.1` since [f34bdf2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/commit/f34bdf28eac2f42ef39caa783a0790ca99ba9bc8)). Same format as `mistral.jinja`, plus every system or `developer` message merged into the system prompt, consecutive messages of the same role merged, content given as a list of text parts, an empty user message added before a conversation that starts with an assistant message, and an empty conversation, a single message other than a user or system one, or an empty assistant message rejected. It ships its own `{% generation %}` markers and `response_template`, so `get_training_chat_template` uses it as is.

### `mistral_v3.jinja`

Mistral chat template shipped by `mistralai/Mistral-7B-Instruct-v0.2` from [dca6e4b](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/commit/dca6e4b60aca009ed25ffa70c9bb65e46960a573) until [1296dc8](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2/commit/1296dc8fd9b21e6424c9c305c06db9ae60c03ace) and by `mistralai/Mixtral-8x7B-Instruct-v0.1` from [e177272](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/commit/e1772729e81114d6916dc5bb709738b07dae76e1) until [cdb3642](https://huggingface.co/mistralai/Mixtral-8x7B-Instruct-v0.1/commit/cdb3642376309383d09fcd55b4cc462f9dccefa9), and still by its re-uploads (e.g., `TheBloke/Mistral-7B-Instruct-v0.2-AWQ`). Same `[INST] ... [/INST]` format as `mistral.jinja`, without the system message, and without the space before the assistant content. Does not support tool calling.

### `mistral_7b_v0_3.jinja`

Original Mistral 7B v0.3 chat template (as shipped by `mistralai/Mistral-7B-Instruct-v0.3` and `mistralai/Mixtral-8x22B-Instruct-v0.1`). Renders the `[INST] ... [/INST]` format, with the system message prepended to the user turn only when it is the last message (a conversation that ends with an assistant turn drops it), and `[AVAILABLE_TOOLS]` / `[TOOL_CALLS]` / `[TOOL_RESULTS]` blocks for tool calling. It raises unless every tool call ID is a 9-character alphanumeric string, so `supports_tool_calling` reports that it does not support tool calling.

### `mistral_nemo.jinja`

Original Mistral Nemo chat template (as shipped by `mistralai/Mistral-Nemo-Instruct-2407`). Same as `mistral_7b_v0_3.jinja`, without the space after `[INST]`, `[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, `[TOOL_RESULTS]` and before the assistant content, which is not trimmed. `supports_tool_calling` also reports that it does not support tool calling, for the same reason.

### `mistral_large_4.jinja`

Original Mistral Large 4 chat template (as shipped by `mistralai/Mistral-Large-4-1T-A52B` before [6c0166e](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/commit/6c0166e17ab8a3d504ff1553804abec9fb0993dc)). Same format as `mistral_medium_3_5.jinja`, without the default system prompt, with `reasoning_effort` set to `low`, `medium` or `high` (defaults to `high`), and with `response_format` (JSON object or JSON schema) written into the `[MODEL_SETTINGS]` block.

### `mistral_large_4_v2.jinja`

Mistral Large 4 chat template (as shipped by `mistralai/Mistral-Large-4-1T-A52B` since [6c0166e](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/commit/6c0166e17ab8a3d504ff1553804abec9fb0993dc)). Same format as `mistral_large_4.jinja`, plus the `developer` role read as `system`, empty text parts dropped, missing tool `description` / `parameters` filled in, conversations of several messages allowed to start with an assistant message, and an empty conversation or a single message other than a user or system one rejected. It ships its own `{% generation %}` markers and `response_template`, so `get_training_chat_template` uses it as is.

### `mistral_medium_3_5.jinja`

Original Mistral Medium 3.5 chat template (as shipped by `mistralai/Mistral-Medium-3.5-128B` before [ff62230](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/commit/ff62230e1c990bdf05bbf6efa1c73fefe094ebf4)). Renders the Mistral `[INST] ... [/INST]` format with reasoning in `[THINK] ... [/THINK]`, tools in `[AVAILABLE_TOOLS]`, tool calls as `[TOOL_CALLS]name[ARGS]{...}` and tool results in `[TOOL_RESULTS]`, and writes the `reasoning_effort` into a `[MODEL_SETTINGS]` block before the first user turn.

### `mistral_medium_3_5_v2.jinja`

Mistral Medium 3.5 chat template (as shipped by `mistralai/Mistral-Medium-3.5-128B` since [ff62230](https://huggingface.co/mistralai/Mistral-Medium-3.5-128B/commit/ff62230e1c990bdf05bbf6efa1c73fefe094ebf4)). Same format as `mistral_medium_3_5.jinja`, plus today's and yesterday's dates filled in the default system prompt (the original prints `{today}` and `{yesterday}` literally), the `developer` role read as `system`, empty text parts dropped, missing tool `description` / `parameters` filled in, conversations of several messages allowed to start with an assistant message, and an empty conversation or a single message other than a user or system one rejected. It ships its own `{% generation %}` markers and `response_template`, so `get_training_chat_template` uses it as is.

### `muse_glimmer.jinja`

Original Muse Glimmer chat template (as shipped by `meta-models/Muse-Glimmer-30B` before [1297fd7](https://huggingface.co/meta-models/Muse-Glimmer-30B/commit/1297fd7dfe)). Renders the ATEM protocol: one `<|start|>assistant to=<recipient><|message|>...` block per channel, where the recipient is `self` for reasoning, a tool name for tool calls (`<atem:function_calls>` / `<atem:invoke>` / `<atem:parameter>` XML), and `user` for content. The checkpoint ships its own `response_template`, so `add_response_schema` leaves it alone.

### `muse_glimmer_v2.jinja`

Muse Glimmer chat template (as shipped by `meta-models/Muse-Glimmer-30B` since [1297fd7](https://huggingface.co/meta-models/Muse-Glimmer-30B/commit/1297fd7dfe)). Same as `muse_glimmer.jinja`, plus a system message line stating the JSON schema when `response_format` is a `json_schema`.

### `muse_spark.jinja`

Original Muse Spark Open chat template (as shipped by `meta-models/Muse-Spark-Open-816B-A42B` and its NVFP4 variant before [4c0e167](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/commit/4c0e167c8b)). Renders the same ATEM protocol as `muse_glimmer.jinja`, and ships its own `{% generation %}` / `{% endgeneration %}` markers and `response_template`, so `add_response_schema` leaves it alone.

### `muse_spark_v2.jinja`

Muse Spark Open chat template (as shipped by `meta-models/Muse-Spark-Open-816B-A42B` and its NVFP4 variant from [4c0e167](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/commit/4c0e167c8b) to [a604fa7](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/commit/a604fa753b)). Same as `muse_spark_training.jinja` without its header comment: the Hub repos adopted its `{% generation %}` markers, so `get_training_chat_template` maps it to `muse_spark_training.jinja`.

### `muse_spark_v3.jinja`

Muse Spark Open chat template (as shipped by `meta-models/Muse-Spark-Open-816B-A42B` and its NVFP4 variant since [a604fa7](https://huggingface.co/meta-models/Muse-Spark-Open-816B-A42B/commit/a604fa753b)). Same as `muse_spark_v2.jinja`, plus a system message line stating the JSON schema when `response_format` is a `json_schema`. It keeps the same `{% generation %}` markers, so `muse_spark_v3_training.jinja` only adds the header comment.

### `nemotron_3_nano.jinja`

Original Nemotron Nano chat template (as shipped by `nvidia/NVIDIA-Nemotron-3-Nano-*` checkpoints). Renders tool calls in the same Hermes-style `<function=...>` / `<parameter=...>` format as Qwen3.5, so it reuses `qwen3_5_schema` for response parsing.

### `nemotron_3_super.jinja`

Original Nemotron Super chat template (as shipped by `nvidia/NVIDIA-Nemotron-3-Super-*` checkpoints). Same as `nemotron_3_nano.jinja` except it adds a `low_effort` flag that appends a `{reasoning effort: low}` hint to the last user message. Tool calls use the same Hermes-style format, so it also reuses `qwen3_5_schema` for response parsing.

### `nemotron_3_ultra.jinja`

Original Nemotron Ultra chat template (as shipped by `nvidia/NVIDIA-Nemotron-3-Ultra-*` checkpoints). Same as `nemotron_3_nano.jinja` except it adds a `medium_effort` flag that appends a `{reasoning effort: efficient}` hint to the last user message, and tightens the whitespace around the `<think>` block. Tool calls use the same Hermes-style format, so it also reuses `qwen3_5_schema` for response parsing.

### `nemotron_3_5_lightning.jinja`

Original Nemotron 3.5 Lightning chat template (as shipped by `nvidia/NVIDIA-Nemotron-3.5-Lightning-*` checkpoints). Same as `nemotron_3_ultra.jinja` except it drops the `medium_effort` flag. Tool calls use the same Hermes-style format, so it also reuses `qwen3_5_schema` for response parsing.

### `olmo3_instruct.jinja`

OLMo 3 Instruct chat template (as shipped by `allenai/Olmo-3-7B-Instruct`). Supports tool calling: tool calls render as Python-style calls in `<function_calls>`, tool results as the `environment` role. Closes the last assistant turn with the EOS token instead of `<|im_end|>`. Response parsing uses `olmo3_template`.

### `olmo3_instruct_v2.jinja`

OLMo 3 Instruct chat template (as shipped by `allenai/Olmo-3-7B-Instruct-SFT`, `allenai/Olmo-3-7B-Instruct-DPO`, `allenai/Olmo-3.1-32B-Instruct-SFT` and `allenai/Olmo-3.1-32B-Instruct-DPO`). Same as `olmo3_instruct.jinja`, except that an empty `tools` list renders like no tools. Response parsing uses `olmo3_template`.

### `olmo3_instruct_v3.jinja`

OLMo 3.1 Instruct chat template (as shipped by `allenai/Olmo-3.1-32B-Instruct`). Same as `olmo3_instruct_v2.jinja`, with a different default system prompt. Response parsing uses `olmo3_template`.

### `olmo3_think.jinja`

OLMo 3 Think chat template (as shipped by `allenai/Olmo-3-7B-Think` and `allenai/Olmo-3-7B-Think-DPO`). Its generation prompt pre-fills `<think>`, and the reasoning is read inline in the assistant content. Does not support tool calling.

### `olmo3_think_v2.jinja`

OLMo 3 Think chat template (as shipped by `allenai/Olmo-3-7B-Think-SFT` and `allenai/Olmo-3.1-32B-Think`). Same as `olmo3_think.jinja`, with a different default system prompt.

### `olmo3_think_v3.jinja`

OLMo 3 Think chat template (as shipped by `allenai/Olmo-3-32B-Think`, `allenai/Olmo-3-32B-Think-SFT` and `allenai/Olmo-3-32B-Think-DPO`). Same as `olmo3_think.jinja`, with a different default system prompt.

### `phi3.jinja`

Original Phi-3 chat template.

### `phi3_5.jinja`

Original Phi-3.5 chat template.

### `phi4.jinja`

Original Phi-4 chat template (`microsoft/phi-4`). Does not support tool calling.

### `phi4_mini.jinja`

Original Phi-4-mini chat template (`microsoft/Phi-4-mini-instruct`, `microsoft/Phi-4-mini-flash-reasoning`). Tools are passed as a string in the system message, not through the `tools` argument.

### `phi4_mini_reasoning.jinja`

Original Phi-4-mini-reasoning chat template (`microsoft/Phi-4-mini-reasoning`). Same format as `phi4_mini.jinja`, with a fixed system prompt that any system message is appended to.

### `qwen2.jinja`

Original Qwen2 chat template, shipped by the Qwen2 and Qwen2-Math instruct checkpoints (`Qwen/Qwen2-7B-Instruct`, ...) and by the Qwen1.5 chat checkpoints (`Qwen/Qwen1.5-7B-Chat`, ...). Adds a default system prompt (`You are a helpful assistant.`) and does not support tool calling.

### `qwen2_base.jinja`

Qwen2 chat template shipped by the base checkpoints (`Qwen/Qwen2-7B`, `Qwen/Qwen1.5-7B`, `Qwen/Qwen2-Math-7B`, ...). Same as `qwen2.jinja`, except for the default system prompt (`You are a helpful assistant`, without the period).

### `qwen2_5.jinja`

Qwen2.5 chat template (as shipped by `Qwen/Qwen2.5-7B-Instruct` and the other Qwen2.5 instruct checkpoints since [acbd965](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/commit/acbd96531cda22292a3ceaa67e984955d3965282)).

### `qwen2_5_v2.jinja`

Qwen2.5 chat template shipped on release day by `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen2.5-Coder-7B-Instruct` and the other Qwen2.5 instruct checkpoints, before [acbd965](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/commit/acbd96531cda22292a3ceaa67e984955d3965282), and still by re-uploads such as `mlx-community/Qwen2.5-Coder-7B-Instruct-4bit`. Same as `qwen2_5.jinja`, except that the tool-calling instructions show the call format as `{{"name": ..., "arguments": ...}}` instead of `{"name": ..., "arguments": ...}`. Response parsing reuses `qwen3_template`, like `qwen2_5.jinja`.

### `qwen2_5_base.jinja`

Qwen2.5 chat template shipped by the base checkpoints (`Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B`, `Qwen/Qwen2.5-3B`, `Qwen/Qwen2.5-7B`, `Qwen/Qwen2.5-14B`, ...). Same as `qwen2_5.jinja`, except for the default system prompt (`You are a helpful assistant.`). Response parsing reuses `qwen3_template`, like `qwen2_5.jinja`.

### `qwen2_5_vl.jinja`

Original Qwen2.5-VL chat template. Also matches Qwen2-VL, which ships a byte-identical template. Does not support tool calling.

### `qwen3.jinja`

Qwen3 chat template (as shipped by `Qwen/Qwen3-8B` and the other Qwen3 checkpoints since [895c8d1](https://huggingface.co/Qwen/Qwen3-8B/commit/895c8d171bc03c30e113cd7a28c02494b5e068b7)).

### `qwen3_v2.jinja`

Original Qwen3 chat template (as shipped by `Qwen/Qwen3-8B` and the other Qwen3 checkpoints before [895c8d1](https://huggingface.co/Qwen/Qwen3-8B/commit/895c8d171bc03c30e113cd7a28c02494b5e068b7), and still by the Qwen3 base checkpoints such as `Qwen/Qwen3-8B-Base`). Unlike `qwen3.jinja`, it assumes string message content, and reads the reasoning from `reasoning_content` whenever it is set. Response parsing reuses `qwen3_template`.

### `qwen3_instruct_2507.jinja`

Qwen3-Instruct-2507 chat template (as shipped by `Qwen/Qwen3-4B-Instruct-2507` and the other Qwen3-Instruct-2507 checkpoints since [cdbee75](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commit/cdbee75f17c01a7cc42f958dc650907174af0554)). A simpler Qwen3 variant: unlike `qwen3.jinja`, it has no `reasoning_content` / `<think>` handling, no `multi_step_tool` tracking and no `enable_thinking` flag. Response parsing uses `qwen3_template`.

### `qwen3_instruct_2507_v2.jinja`

Original Qwen3-Instruct-2507 chat template (as shipped by `Qwen/Qwen3-4B-Instruct-2507` and the other Qwen3-Instruct-2507 checkpoints before [cdbee75](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/commit/cdbee75f17c01a7cc42f958dc650907174af0554), and still by re-uploads such as `unsloth/Qwen3-4B-Instruct-2507-unsloth-bnb-4bit`). Same as `qwen3.jinja`, without the `enable_thinking` flag. Response parsing reuses `qwen3_template`.

### `qwen3_thinking_2507.jinja`

Original Qwen3-Thinking-2507 chat template (as shipped by `Qwen/Qwen3-4B-Thinking-2507`, `Qwen/Qwen3-30B-A3B-Thinking-2507` and `Qwen/Qwen3-235B-A22B-Thinking-2507`). Same as `qwen3.jinja`, except that the generation prompt always pre-fills `<think>\n` (there is no `enable_thinking` flag). Response parsing reuses `qwen3_template` (new-style only: the legacy `qwen3_schema` does not handle the pre-fill).

### `qwen3_vl.jinja`

Original Qwen3-VL chat template. Unlike text-only Qwen3, this template is already prefix-preserving (no conditional thinking blocks), so no training patch is needed.

### `qwen3_5_think.jinja` / `qwen3_5_nothink.jinja`

Original Qwen3.5 chat templates. The two differ only in the default value of the `enable_thinking` flag in the generation-prompt block:

- `qwen3_5_think.jinja` — defaults to thinking enabled. Shipped by Qwen3.5-4B and larger.
- `qwen3_5_nothink.jinja` — defaults to thinking disabled. Shipped by Qwen3.5-2B and smaller.

### `qwen3_6.jinja`

Original Qwen3.6 chat template (shared across `Qwen3.6-27B`, `Qwen3.6-35B-A3B`, and their FP8 variants). Differs from `qwen3_5_think.jinja` by adding a `preserve_thinking` flag and tweaking how non-string tool-call argument values are stringified.

### `qwen3_6_v2.jinja`

Qwen3.6 chat template as shipped by `Qwen3.6-27B`, `Qwen3.6-35B-A3B` and their FP8 variants since 2026-11-07 (e.g., [345d467](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/commit/345d467b117d1fd5eda9b879a5988de9ae5f47a7)). Same rendered text as `qwen3_6.jinja`, with the assistant output wrapped in `{% generation %}` / `{% endgeneration %}`. Response parsing reuses `qwen3_5_schema`.

### `qwen3_8.jinja`

Original Qwen3.8 chat template (as shipped by `Qwen/Qwen3.8-27B` and its FP8 variant). Differs from `qwen3_6.jinja` by adding a `reasoning_effort` flag (`xhigh` — the default — `medium` or `low`) that prepends a reasoning-effort instruction to the system prompt, and by defaulting `preserve_thinking` to enabled. Tool calls use the same Hermes-style format, so it also reuses `qwen3_5_schema` for response parsing.

### `qwen3_8_v2.jinja`

Qwen3.8 chat template as shipped by `Qwen/Qwen3.8-27B` and its FP8 variant since 2026-11-07 (e.g., [3756181](https://huggingface.co/Qwen/Qwen3.8-27B/commit/37561816e66b5b9153b1b64c10968c18c1e6f4a0)). Same rendered text as `qwen3_8.jinja`, with the assistant output wrapped in `{% generation %}` / `{% endgeneration %}`. Response parsing reuses `qwen3_5_schema`.

### `qwen3_coder.jinja`

Qwen3-Coder chat template (as shipped by `Qwen/Qwen3-Coder-30B-A3B-Instruct` since [573fa39](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/commit/573fa3901e5799703b1e60825b0ec024a4c0f1d3), and by `Qwen/Qwen3-Coder-480B-A35B-Instruct`). Renders tool calls in the same XML format as `qwen3_5_think.jinja` (`<tool_call><function=name><parameter=key>value</parameter></function></tool_call>`), without a reasoning block. Response parsing reuses `qwen3_5_template`.

### `qwen3_coder_v2.jinja`

Original Qwen3-Coder chat template (as shipped by `Qwen/Qwen3-Coder-30B-A3B-Instruct` before [8110d98](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/commit/8110d98ad896c995124f3bc44b2f8dd695a4d252), and still by re-uploads of that revision such as `lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-MLX-4bit`). Same tool-call format as `qwen3_coder.jinja`; only the rendering of the tool definitions differs. Response parsing reuses `qwen3_5_template`.

### `qwen3_coder_next.jinja`

Qwen3-Coder-Next chat template (as shipped by `Qwen/Qwen3-Coder-Next`). Same as `qwen3_coder.jinja`, except that non-string tool-call arguments render as JSON and tool responses are wrapped with different newlines. Response parsing reuses `qwen3_5_template`.

### `smollm2.jinja`

Original SmolLM2 chat template (`HuggingFaceTB/SmolLM2-135M-Instruct`, `HuggingFaceTB/SmolLM2-360M-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`). Does not support tool calling.

### `smollm3.jinja`

Original SmolLM3 chat template (as shipped by `HuggingFaceTB/SmolLM3-3B` before [fcdab60](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/commit/fcdab60028)). Reads the reasoning inline in the assistant `content`, and ships its own `{% generation %}` / `{% endgeneration %}` markers.

### `smollm3_v2.jinja`

SmolLM3 chat template (as shipped by `HuggingFaceTB/SmolLM3-3B` since [fcdab60](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/commit/fcdab60028)). Same as `smollm3_training.jinja` without its header comment: the Hub repo adopted its `{% generation %}` markers, so `get_training_chat_template` maps it to `smollm3_training.jinja`.

### `smolvlm.jinja`

Original SmolVLM chat template. Also matches SmolVLM2 (as shipped by `HuggingFaceTB/SmolVLM2-2.2B-Instruct` before [be92141](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/commit/be92141c8d) and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` before [4cde9d2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/commit/4cde9d208e)), which shipped a byte-identical template. Does not support tool calling.

### `smolvlm_v2.jinja`

SmolVLM2 chat template (as shipped by `HuggingFaceTB/SmolVLM2-2.2B-Instruct` since [be92141](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/commit/be92141c8d) and `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` since [4cde9d2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/commit/4cde9d208e)). Same as `smolvlm.jinja`, except that string message content is rendered instead of dropped. Does not support tool calling.

### `tinyllama.jinja`

Original TinyLlama chat template (as shipped by `TinyLlama/TinyLlama-1.1B-Chat-v1.0` and `TinyLlama/TinyLlama-1.1B-Chat-v0.6`). Renders each message as `<|role|>\n{content}</s>\n`. Does not support tool calling.

## Training templates

Patched templates that fix training-specific issues. Swapped in at init when tools are enabled (GRPO) or when `assistant_only_loss=True` (SFT).

### `cohere_training.jinja`

Patched Cohere template. Diff vs `cohere.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `cohere2_training.jinja`

Patched Cohere2 template. Diff vs `cohere2.jinja`:

Move the trailing `<|END_OF_TURN_TOKEN|>` from after the role-dispatch `{% endif %}` into each role branch, so it can be wrapped together with the assistant content. Wrap the assistant branch (`<|START_RESPONSE|>...<|END_RESPONSE|><|END_OF_TURN_TOKEN|>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `deepseek_r1_distill_training.jinja`

Patched DeepSeek-R1-Distill template. Diff vs `deepseek_r1_distill.jinja`:

- Removes the `'</think>'` split on assistant content, so the reasoning block is always rendered. The original drops everything up to and including `</think>` — fine for inference history, but it would silently remove the reasoning from the SFT training target.
- Wraps assistant message output with `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss. The `<｜Assistant｜>` and `<｜tool▁outputs▁end｜>` that open an assistant turn, and the `<think>\n` that the generation prompt pre-fills after `<｜Assistant｜>`, stay outside the markers, since the prompt already ends with them.
- Reads the content with `message.get('content')` instead of `message['content']`, so that a tool-call message without a `content` key renders like one with `content=None` (transformers drops `None`-valued message keys since 5.23). The original crashes on the missing key.

### `deepseek_r1_distill_v2_training.jinja`

Patched original DeepSeek-R1-Distill template. Same diff as `deepseek_r1_distill_training.jinja`, applied to `deepseek_r1_distill_v2.jinja`, except that the `<think>\n` stays inside the markers: the generation prompt does not pre-fill it, so the model generates it and assistant-only loss trains it.

### `deepseekv3_training.jinja`

Patched DeepSeek-V3 template. Diff vs `deepseekv3.jinja`:

- Uses `| tojson` on `tool['function']['arguments']` so that `arguments` can be passed as a `dict` (the documented format per [transformers docs](https://huggingface.co/docs/transformers/en/chat_extras#tool-calling-example)). The original template uses raw string concatenation, which crashes on dict inputs.
- Removes the `'</think>'` split on assistant content, so the reasoning block is always rendered. The original drops everything up to and including `</think>`, which would silently remove the reasoning from the training target.
- Wraps assistant message output with `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss. The `<｜Assistant｜>` and `<｜tool▁outputs▁end｜>` that open an assistant turn, and the `<think>\n` that the generation prompt pre-fills after `<｜Assistant｜>`, stay outside the markers, since the prompt already ends with them.
- Reads the content with `message.get('content')` instead of `message['content']`, so that a tool-call message without a `content` key renders like one with `content=None` (transformers drops `None`-valued message keys since 5.23). The original crashes on the missing key.

### `deepseekv3_v2_training.jinja`

Patched DeepSeek-R1-0528 template. Diff vs `deepseekv3_v2.jinja`:

- Uses `| tojson` on `tool['function']['arguments']` so that `arguments` can be passed as a `dict`, as in `deepseekv3_training.jinja`.
- Removes the `'</think>'` split on assistant content, so the reasoning block is always rendered. The original drops everything up to and including `</think>`, which would silently remove the reasoning from the training target.
- Wraps assistant message output with `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss. The `<｜tool▁outputs▁end｜>` that opens an assistant turn after tool outputs stays outside the markers, since the prompt already ends with it.
- Reads the content with `message.get('content')` instead of `message['content']`, so that a tool-call message without a `content` key renders like one with `content=None` (transformers drops `None`-valued message keys since 5.23). The original crashes on the missing key.

### `deepseekv3_v3_training.jinja`

Patched DeepSeek-V3 template. Same diff as `deepseek_r1_distill_training.jinja`, applied to `deepseekv3_v3.jinja` (which has no `'</think>'` split to remove): `{% generation %}` / `{% endgeneration %}` markers around assistant message output for SFT assistant-only loss, with the `<｜Assistant｜>` and `<｜tool▁outputs▁end｜>` that open an assistant turn left outside them, and `message.get('content')` for the content checks.

### `deepseekv3_v4_training.jinja`

Patched DeepSeek-V3-0324 template. Same diff as `deepseekv3_v2_training.jinja`, applied to `deepseekv3_v4.jinja` (which has no `'</think>'` split to remove): `| tojson` on tool-call arguments, and `{% generation %}` / `{% endgeneration %}` markers around the assistant output, with the `<｜tool▁outputs▁end｜>` that opens an assistant turn after tool outputs left outside them, and `message.get('content')` for the content check.

### `deepseekv3_v5_training.jinja`

Patched DeepSeek-V3.1 template. Same diff as `deepseekv3_v2_training.jinja`, applied to `deepseekv3_v5.jinja`: `| tojson` on tool-call arguments, the `'</think>'` split removed, `{% generation %}` / `{% endgeneration %}` markers around the assistant output, with the `<｜Assistant｜>` and the think tag that open an assistant turn left outside them, and `message.get('content')` for the content check. It also opens the assistant turn with `<think>` whenever `thinking=True`, as the generation prompt does, where the original does so only for a prefix message.

### `deepseekv3_v6_training.jinja`

Patched DeepSeek-V3.2-Exp template. Same diff as `deepseekv3_v5_training.jinja`, applied to `deepseekv3_v6.jinja`.

### `deepseekv4_1_flash_training.jinja`

Patched DeepSeek-V4.1-Flash template. Diff vs `deepseekv4_1_flash.jinja`: wrap the assistant output (reasoning and `</think>`, content, tool calls and `<｜end▁of▁sentence｜>`) with `{% generation %}` / `{% endgeneration %}`, and, as `deepseekv4_1_flash_1017.jinja` does, don't count a user message holding only tool results as a new user turn: in the original, appending a tool result re-renders the earlier assistant turn without its thinking block when `drop_thinking` is on, which breaks prefix-preservation.

### `deepseekv4_1_flash_1017_training.jinja`

Patched DeepSeek-V4.1-Flash-1017 template. Diff vs `deepseekv4_1_flash_1017.jinja`: wrap the assistant output (reasoning and `</think>`, content, tool calls and `<｜end▁of▁sentence｜>`) with `{% generation %}` / `{% endgeneration %}`.

### `diffusion_gemma_training.jinja`

Patched DiffusionGemma template. Diff vs `diffusion_gemma.jinja`:

Wrap the parts of a model turn that the model emits (thinking channel, tool calls with the `<|tool_response>` that follows them, content, and the closing `<turn|>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. Tool responses embedded in the turn come from the environment and stay outside the generation block.

### `gemma_training.jinja`

Patched Gemma template, shared by Gemma (v1) and Gemma2 (which ship identical chat templates). Diff vs `gemma.jinja`:

Split the unified message output line into role-specific branches, so the `<start_of_turn>model\n` prompt cue sits outside the generation block (it is not generated by the model), while the assistant's content and `<end_of_turn>\n` (which the model must learn to produce and to stop on) sit inside. Wrap the assistant content with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `gemma3_training.jinja`

Patched Gemma 3 template. Same diff as `gemma_training.jinja` (split the unified output line into role-specific branches so the `<start_of_turn>model\n` prompt cue sits outside the generation block, and wrap the assistant content with `{% generation %}` / `{% endgeneration %}`), applied to the Gemma 3 base template that supports system messages and multimodal content blocks.

### `gemma4_training.jinja`

Patched Gemma 4 template. Diff vs `gemma4.jinja`: wrap the model output with `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss: the thought channel, the tool calls with the `<|tool_response>` the model emits after them, the content and the turn terminator. Tool responses, which the template renders inside the model turn, stay outside the markers.

### `gemma4_v3_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v3.jinja`.

### `gemma4_v4_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v4.jinja`.

### `gemma4_v5_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v5.jinja`. With thinking enabled, the generation prompt after a tool response pre-fills `<|channel>thought\n`, which stays outside the markers.

### `gemma4_v7_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v7.jinja`. With thinking disabled, the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`) that the original doesn't render in the conversation: the training template renders it outside the markers in a model turn after the last user message that has no thought, so the conversation continues the generation prompt.

### `gemma4_v8_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v8.jinja`. With thinking disabled, the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`) that the original doesn't render in the conversation: the training template renders it outside the markers in a model turn after the last user message that has no thought, so the conversation continues the generation prompt.

### `gemma4_v9_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v9.jinja`. With thinking disabled, the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`) that the original doesn't render in the conversation: the training template renders it outside the markers in a model turn after the last user message that has no thought, so the conversation continues the generation prompt.

### `gemma4_v10_training.jinja`

Patched Gemma 4 template. Same diff as `gemma4_training.jinja`, applied to `gemma4_v10.jinja`. With thinking disabled, the generation prompt pre-fills an empty thought channel (`<|channel>thought\n<channel|>`) that the original doesn't render in the conversation: the training template renders it outside the markers in a model turn after the last user message that has no thought, so the conversation continues the generation prompt. With thinking enabled, the generation prompt after a tool response pre-fills `<|channel>thought\n`, which stays outside the markers.

### `glm4moe_training.jinja`

Patched GLM-4-MoE template. Diff vs `glm4moe.jinja`:

Close each assistant turn inside the generation block with the role marker that opens the next turn (`<|observation|>` after tool calls, otherwise `<|user|>` or `<|system|>`). GLM's original template has no end-of-turn token: a turn is ended by the next message's role marker, and GLM declares `<|user|>` and `<|observation|>` as end-of-sequence tokens, so the training template appends the marker to the assistant turn to keep the stop token in the loss mask, and the following message no longer renders its own marker.

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. With `enable_thinking=False`, the thinking block stays outside the markers, since the generation prompt already ends with the empty `\n<think></think>`.

Render `None` content (e.g., an assistant tool-call turn with `content: None`) as empty text, as transformers >= 5.23 does, instead of the text `None`.

### `glm4_7_training.jinja` / `glm5_training.jinja` / `glm5_1_training.jinja` / `glm5_2_training.jinja` / `glm5_3_training.jinja` / `glm5_3_flash_training.jinja`

Patched GLM-4.7, GLM-5, GLM-5.1, GLM-5.2, GLM-5.3 and GLM-5.3-Flash templates. Same diff as `glm4moe_training.jinja`, applied to `glm4_7.jinja`, `glm5.jinja`, `glm5_1.jinja`, `glm5_2.jinja`, `glm5_3.jinja` and `glm5_3_flash.jinja`: each assistant turn is closed inside the generation block with the role marker that opens the next turn, and the assistant output is wrapped with `{% generation %}` / `{% endgeneration %}`. The generation prompt of these templates always pre-fills the start of the thinking block (`<think>`, or with thinking disabled `</think>` up to GLM-5.1 and `<think></think>` from GLM-5.2), so that part of a rendered thinking block stays outside the markers. With thinking disabled (GLM-4.7 to GLM-5.2), the whole thinking block stays outside them, like in `glm4moe_training.jinja`, since the generation prompt already ends after `</think>`. The GLM-4.7 to GLM-5.2 training templates also render `None` content as empty text, like `glm4moe_training.jinja` (the GLM-5.3 templates already do).

### `glm5_3_v2_training.jinja` / `glm5_3_flash_v2_training.jinja` / `glm5_3_flash_v3_training.jinja`

Patched earlier GLM-5.3 and GLM-5.3-Flash templates. Same diff as `glm5_3_training.jinja` and `glm5_3_flash_training.jinja`, applied to `glm5_3_v2.jinja`, `glm5_3_flash_v2.jinja` and `glm5_3_flash_v3.jinja`. `glm5_3_flash_v2_training.jinja` also renders `None` content as empty text, like the current GLM-5.3 templates.

### `gptoss_training.jinja`

Patched GPT-OSS template. Diff vs `gptoss.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `<|start|>assistant` that opens the turn stays outside the markers, since the generation prompt already ends with it.

### `idefics2_training.jinja`

Patched Idefics2 template. Diff vs `idefics2.jinja`:

Split the assistant message into its own branch so the `{% generation %}` / `{% endgeneration %}` markers wrap the assistant content. This enables `return_assistant_tokens_mask=True` to produce correct masks for SFT assistant-only loss.

### `idefics3_training.jinja`

Patched Idefics3 template. Diff vs `idefics3.jinja`:

Split the assistant message into its own branch so the `{% generation %}` / `{% endgeneration %}` markers wrap the assistant content. This enables `return_assistant_tokens_mask=True` to produce correct masks for SFT assistant-only loss.

### `inkling_training.jinja`

Patched Inkling template. Diff vs `inkling.jinja`:

Capture each assistant turn and wrap it with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The first `<|message_model|>` of the turn stays outside the markers, since the generation prompt already ends with it; the later ones (between reasoning, text and tool calls) and the closing `<|content_model_end_sampling|>` are generated by the model, so they stay inside.

### `laguna_training.jinja`

Patched Laguna template. Diff vs `laguna.jinja`: capture each assistant turn and emit `<assistant>\n` and the start of the thinking block that the generation prompt pre-fills (`<think>`) before `{% generation %}`, and with thinking disabled the whole thinking block, since the prompt already ends after `</think>`. The original opens its markers before `<assistant>`, so assistant-only loss trains the generation prompt.

### `laguna_v2_training.jinja`

Patched Laguna template. Same diff as `laguna_training.jinja`, applied to `laguna_v2.jinja`.

### `laguna_v3_training.jinja`

Patched Laguna template. Same diff as `laguna_training.jinja`, applied to `laguna_v3.jinja` (whose generation prompt starts with `<assistant>`, without a newline).

### `laguna_v4_training.jinja`

Patched Laguna template. Same diff as `laguna_training.jinja`, applied to `laguna_v4.jinja`.

### `lfm2_training.jinja`

Patched LFM2 template. Diff vs `lfm2.jinja`:

Split the unified message output line into role-specific branches, so the `<|im_start|>assistant\n` prompt cue sits outside the generation block (it is not generated by the model), while the assistant's content and `<|im_end|>\n` (which the model must learn to produce and to stop on) sit inside. Wrap the assistant content with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `lfm2_v2_training.jinja`

Patched LFM2 template, later revision. Diff vs `lfm2_v2.jinja`:

Wrap the assistant output with `{% generation %}` / `{% endgeneration %}`, in both the branch that renders `tool_calls` and the plain-content branch, so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `<|im_start|>assistant\n` prompt cue stays outside the generation block, while the content, the tool calls and `<|im_end|>\n` sit inside.

### `lfm2_v3_training.jinja`

Patched LFM2-24B-A2B template, earlier revision. Same diff as `lfm2_training.jinja`, applied to `lfm2_v3.jinja`.

### `lfm2_2_5_v3_training.jinja`

Patched later LFM2.5 template. Diff vs `lfm2_2_5_v3.jinja`: the original's `{% generation %}` markers also cover the `<think>` that opens a turn with reasoning, which the generation prompt already ends with. The training template emits it before the markers, so that `return_assistant_tokens_mask=True` doesn't train it. The rendered text is unchanged. Also used for `lfm2_2_5_v5.jinja`, which the Hub repos ship since they adopted this template.

### `lfm3_training.jinja`

Patched LFM3 template. Diff vs `lfm3.jinja`: the original's `{% generation %}` markers also cover the start of the think block, which the generation prompt already ends with (`<think>`, or `<think></think>` with `enable_thinking=False`). The training template emits it before the markers, so that `return_assistant_tokens_mask=True` doesn't train it. The rendered text is unchanged. Also used for `lfm3_v2.jinja`, which the Hub repos ship since they adopted this template.

### `llama3_training.jinja`

Patched Llama 3 template. Diff vs `llama3.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `llama3_1_training.jinja`

Patched Llama 3.1 template. Diff vs `llama3_1.jinja`: wrap the assistant output with `{% generation %}` / `{% endgeneration %}`, in both the plain-content branch and the tool-call branch, so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `<|start_header_id|>assistant<|end_header_id|>\n\n` prompt cue stays outside the generation block, while the content or the tool call and its `<|eot_id|>` / `<|eom_id|>` sit inside. The rendered text is unchanged.

### `llama3_1_v2_training.jinja`

Patched launch Llama 3.1 template. Same diff as `llama3_training.jinja`, applied to `llama3_1_v2.jinja`. The generation prompt it always appends stays outside the generation block.

### `llama3_2_training.jinja`

Patched Llama 3.2 template. Same diff as `llama3_1_training.jinja`, applied to `llama3_2.jinja`.

### `llava_next_training.jinja`

Patched Llava-Next template. Diff vs `llava_next.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `minicpm5_training.jinja`

Patched MiniCPM5 template. Diff vs `minicpm5.jinja`: wraps the assistant turn (thinking block, content, tool calls and `<|im_end|>\n`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss, and emits the part of the thinking block that the generation prompt pre-fills before `{% generation %}`: the whole block with `enable_thinking=False`, `<think>\n` with `enable_thinking=True` (`<think>\n\n` when the block is empty, since `\n\n` is a single token).

### `minicpmv4_7_training.jinja`

Patched MiniCPM-V 4.7 template. Diff vs `minicpmv4_7.jinja`: same as `qwen3_5_nothink_training.jinja` (always emit the thinking block, emit the part the generation prompt pre-fills before `{% generation %}`, and wrap the rest of the assistant turn, up to `<|im_end|>`, with `{% generation %}` / `{% endgeneration %}`) so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_training.jinja`

Patched Mistral template. Diff vs `mistral.jinja`: wraps the assistant turn (the space after `[/INST]`, the content and `</s>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_v3_training.jinja`

Patched earlier Mistral template. Diff vs `mistral_v3.jinja`: wraps the assistant turn (the content and `</s>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_7b_v0_3_training.jinja`

Patched Mistral 7B v0.3 template. Diff vs `mistral_7b_v0_3.jinja`: wraps both assistant branches (the `[TOOL_CALLS] [...]` block and the plain content, each with its `</s>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_nemo_training.jinja`

Patched Mistral Nemo template. Diff vs `mistral_nemo.jinja`: same change as `mistral_7b_v0_3_training.jinja`, wrapping both assistant branches (the `[TOOL_CALLS][...]` block and the plain content, each with its `</s>`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_large_4_training.jinja`

Patched Mistral Large 4 template. Diff vs `mistral_large_4.jinja`: same change as `mistral_medium_3_5_training.jinja`, wrapping the assistant turn (content, tool calls and the end-of-turn token) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `mistral_medium_3_5_training.jinja`

Patched Mistral Medium 3.5 template. Diff vs `mistral_medium_3_5.jinja`: the original is already prefix-preserving, so the only change is wrapping the assistant turn (content, tool calls and the end-of-turn token) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `muse_glimmer_training.jinja`

Patched Muse Glimmer template. Diff vs `muse_glimmer.jinja`:

Wrap the whole assistant branch — every ATEM channel of the turn — with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `<|start|>assistant` that opens the turn stays outside the markers, since the generation prompt already ends with it. Same treatment as `gptoss_training.jinja`, which shares the `<|start|>assistant` generation cue and the one-block-per-channel layout.

### `muse_glimmer_v2_training.jinja`

Patched Muse Glimmer template. Same diff as `muse_glimmer_training.jinja`, applied to `muse_glimmer_v2.jinja`.

### `muse_spark_training.jinja`

Patched Muse Spark Open template. Diff vs `muse_spark.jinja`: the original's `{% generation %}` markers also cover the `<|start|>assistant` that opens the turn, which the generation prompt already ends with. The training template emits it before the markers, so that `return_assistant_tokens_mask=True` doesn't train it. The rendered text is unchanged. Also used for `muse_spark_v2.jinja`, which the Hub repos ship since they adopted this template.

### `muse_spark_v3_training.jinja`

Patched Muse Spark Open template. Same as `muse_spark_v3.jinja` with the header comment of `muse_spark_training.jinja`: the Hub template already keeps the `<|start|>assistant` out of its `{% generation %}` markers.

### `nemotron_3_nano_training.jinja`

Patched Nemotron Nano template. Diff vs `nemotron_3_nano.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The part of the thinking block that the generation prompt pre-fills (`<think>\n`, or `<think></think>` with `enable_thinking=False`) stays outside the markers, since the prompt already ends with it.

### `nemotron_3_super_training.jinja`

Patched Nemotron Super template. Diff vs `nemotron_3_super.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The part of the thinking block that the generation prompt pre-fills (`<think>\n`, or `<think></think>` with `enable_thinking=False`) stays outside the markers, since the prompt already ends with it.

### `nemotron_3_ultra_training.jinja`

Patched Nemotron Ultra template. Diff vs `nemotron_3_ultra.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The part of the thinking block that the generation prompt pre-fills (`<think>\n`, or `<think></think>` with `enable_thinking=False`) stays outside the markers, since the prompt already ends with it.

### `nemotron_3_5_lightning_training.jinja`

Patched Nemotron 3.5 Lightning template. Diff vs `nemotron_3_5_lightning.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The part of the thinking block that the generation prompt pre-fills (`<think>\n`, or `<think></think>` with `enable_thinking=False`) stays outside the markers, since the prompt already ends with it.

### `olmo3_instruct_training.jinja`

Patched OLMo 3 Instruct template. Diff vs `olmo3_instruct.jinja`: close every assistant turn with `<|im_end|>\n`, where the original closes the last one with the EOS token (which breaks prefix-preservation), and wrap the assistant output with `{% generation %}` / `{% endgeneration %}`.

### `olmo3_instruct_v2_training.jinja`

Patched OLMo 3 Instruct template. Same diff as `olmo3_instruct_training.jinja`, applied to `olmo3_instruct_v2.jinja`.

### `olmo3_instruct_v3_training.jinja`

Patched OLMo 3 Instruct template. Same diff as `olmo3_instruct_training.jinja`, applied to `olmo3_instruct_v3.jinja`.

### `olmo3_think_training.jinja`

Patched OLMo 3 Think template. Diff vs `olmo3_think.jinja`: wrap the assistant output with `{% generation %}` / `{% endgeneration %}`, with the `<think>` that the generation prompt pre-fills left outside them.

### `olmo3_think_v2_training.jinja`

Patched OLMo 3 Think template. Same diff as `olmo3_think_training.jinja`, applied to `olmo3_think_v2.jinja`.

### `olmo3_think_v3_training.jinja`

Patched OLMo 3 Think template. Same diff as `olmo3_think_training.jinja`, applied to `olmo3_think_v3.jinja`.

### `phi3_training.jinja`

Patched Phi-3 template. Diff vs `phi3.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `phi3_5_training.jinja`

Patched Phi-3.5 template. Diff vs `phi3.5.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `phi4_training.jinja`

Patched Phi-4 template. Diff vs `phi4.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `phi4_mini_training.jinja`

Patched Phi-4-mini template. Diff vs `phi4_mini.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `phi4_mini_reasoning_training.jinja`

Patched Phi-4-mini-reasoning template. Diff vs `phi4_mini_reasoning.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `qwen2_training.jinja`

Patched Qwen2 template. Diff vs `qwen2.jinja`:

Split the assistant message into its own branch and wrap its content and `<|im_end|>` with `{% generation %}` / `{% endgeneration %}`, so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `\n` after `<|im_start|>assistant` stays outside the markers, since the generation prompt already ends with it.

### `qwen2_base_training.jinja`

Patched Qwen2 base template. Same diff as `qwen2_training.jinja`, applied to `qwen2_base.jinja`.

### `qwen2_5_training.jinja`

Patched Qwen2.5 template. Diff vs `qwen2_5.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `\n` after `<|im_start|>assistant` stays outside the markers, since the generation prompt already ends with it.

### `qwen2_5_v2_training.jinja`

Patched release-day Qwen2.5 template. Same diff as `qwen2_5_training.jinja`, applied to `qwen2_5_v2.jinja`.

### `qwen2_5_base_training.jinja`

Patched Qwen2.5 base template. Same diff as `qwen2_5_training.jinja`, applied to `qwen2_5_base.jinja`.

### `qwen2_5_vl_training.jinja`

Patched Qwen2.5-VL template (also used for Qwen2-VL, which ships a byte-identical template). Diff vs `qwen2_5_vl.jinja`:

Split the assistant message into its own branch so the `&#123;% generation %&#125;` / `&#123;% endgeneration %&#125;` markers wrap the assistant content.  This enables `return_assistant_tokens_mask=True` to produce correct masks for SFT assistant-only loss.

### `qwen3_training.jinja`

Patched Qwen3 template. Diff vs `qwen3.jinja`:

Always include the thinking block regardless of message position. The original conditionally omits it based on `loop.last`, which changes the assistant rendering when a tool message is appended — breaking prefix-preservation:

```diff
- {%- if loop.index0 > ns.last_query_index %}
-     {%- if loop.last or (not loop.last and reasoning_content) %}
-         {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
-     {%- else %}
-         {{- '<|im_start|>' + message.role + '\n' + content }}
-     {%- endif %}
- {%- else %}
-     {{- '<|im_start|>' + message.role + '\n' + content }}
- {%- endif %}
+ {{- '<|im_start|>' + message.role + '\n<think>\n' + reasoning_content.strip('\n') + '\n</think>\n\n' + content.lstrip('\n') }}
```

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The part of the thinking block that the generation prompt pre-fills (`<think>\n\n</think>\n\n` with `enable_thinking=False`) stays outside the markers, since the prompt already ends with it. The other Qwen3 training templates do the same with what their own generation prompt pre-fills, such as `<think>\n`.

### `qwen3_v2_training.jinja`

Patched original Qwen3 template. Same diff as `qwen3_training.jinja`, applied to `qwen3_v2.jinja`.

### `qwen3_instruct_2507_training.jinja`

Patched Qwen3-Instruct-2507 template. Diff vs `qwen3_instruct_2507.jinja`:

Wrap assistant message output with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `qwen3_instruct_2507_v2_training.jinja`

Patched original Qwen3-Instruct-2507 template. Same diff as `qwen3_training.jinja` (always include the thinking block for prefix-preservation, and `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss), applied to `qwen3_instruct_2507_v2.jinja`, without the `enable_thinking` pre-fill handling, since this template has no `enable_thinking` flag.

### `qwen3_thinking_2507_training.jinja`

Patched Qwen3-Thinking-2507 template. Same diff as `qwen3_training.jinja` (always include the thinking block for prefix-preservation, and `{% generation %}` / `{% endgeneration %}` markers for SFT assistant-only loss), applied to `qwen3_thinking_2507.jinja`.

### `qwen3_vl_training.jinja`

Patched Qwen3-VL template. Diff vs `qwen3_vl.jinja`:

Wrap assistant message output (both `content` and `tool_calls`) with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.

### `qwen3_5_think_training.jinja` / `qwen3_5_nothink_training.jinja`

Patched Qwen3.5 templates. Same diff as `qwen3_training.jinja` (drop the `loop.index0 > ns.last_query_index` conditional so the thinking block is always emitted, wrap assistant output in `{% generation %}` / `{% endgeneration %}`), applied to each of the two Qwen3.5 base templates. The two training variants differ only in the default value of the `enable_thinking` flag, inherited from their respective base templates.

### `qwen3_6_training.jinja`

Patched Qwen3.6 template. Same diff as `qwen3_training.jinja` (drop the `loop.index0 > ns.last_query_index` conditional so the thinking block is always emitted, wrap assistant output in `{% generation %}` / `{% endgeneration %}`), applied to the Qwen3.6 base template.

### `qwen3_8_training.jinja`

Patched Qwen3.8 template. Diff vs `qwen3_8.jinja`: drop the `preserve_thinking` / `loop.index0 > ns.last_query_index` conditional so the thinking block is always emitted (prefix-preservation holds even when the caller passes `preserve_thinking=False`), and wrap assistant output in `{% generation %}` / `{% endgeneration %}` for SFT assistant-only loss, with the part of the thinking block that the generation prompt pre-fills left outside them.

### `qwen3_coder_training.jinja`

Patched Qwen3-Coder template. Diff vs `qwen3_coder.jinja`:

Wrap assistant message output, including tool calls, with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss. The `\n` after `<|im_start|>assistant` stays outside the markers, since the generation prompt already ends with it.

### `qwen3_coder_v2_training.jinja`

Patched original Qwen3-Coder template. Same diff as `qwen3_coder_training.jinja`, applied to `qwen3_coder_v2.jinja`.

### `qwen3_coder_next_training.jinja`

Patched Qwen3-Coder-Next template. Same diff as `qwen3_coder_training.jinja`, applied to `qwen3_coder_next.jinja`.

### `smollm2_training.jinja`

Patched SmolLM2 template. Diff vs `smollm2.jinja`:

Split the assistant message into its own branch so the `{% generation %}` / `{% endgeneration %}` markers wrap the assistant content. This enables `return_assistant_tokens_mask=True` to produce correct masks for SFT assistant-only loss.

### `smollm3_training.jinja`

Patched SmolLM3 template. Diff vs `smollm3.jinja`: the original's `{% generation %}` markers also cover the `<|im_start|>assistant\n` that opens the turn and, with thinking off, the empty thinking block after it, which the generation prompt already ends with. The training template emits them before the markers, so that `return_assistant_tokens_mask=True` doesn't train them. The rendered text is unchanged. Also used for `smollm3_v2.jinja`, which the Hub repo ships since it adopted this template.

### `smolvlm_training.jinja`

Patched SmolVLM template (also used for SmolVLM2-2.2B-Instruct before [be92141](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct/commit/be92141c8d) and SmolVLM2-500M-Video-Instruct before [4cde9d2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/commit/4cde9d208e), which shipped a byte-identical template). Diff vs `smolvlm.jinja`:

Split the assistant message into its own branch so the `{% generation %}` / `{% endgeneration %}` markers wrap the assistant content. This enables `return_assistant_tokens_mask=True` to produce correct masks for SFT assistant-only loss.

### `smolvlm_v2_training.jinja`

Patched SmolVLM2 template. Same diff as `smolvlm_training.jinja`, applied to `smolvlm_v2.jinja`.

### `tinyllama_training.jinja`

Patched TinyLlama template. Diff vs `tinyllama.jinja`: wraps the assistant content and its `</s>` with `{% generation %}` / `{% endgeneration %}` so that `return_assistant_tokens_mask=True` produces correct masks for SFT assistant-only loss.
