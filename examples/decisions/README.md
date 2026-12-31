# Decision models

These examples use Transformers' native decision models and losses with TRL's `DecisionTrainer`.
The shared `DataCollatorForDecision` normalizes targets and uses the decision processor for each model to render requests and build batches.

## Jeva: BANKING77

Requires [Transformers #50614](https://github.com/huggingface/transformers/pull/50614).
The supplied config trains a Jeva head and encoder LoRA on BANKING77 with a stratified validation holdout.

```bash
python examples/decisions/jeva_banking77.py --config examples/decisions/jeva_banking77.yaml
```

`--mode` selects head, LoRA, or full training. LoRA saves a native `base_model` beside the adapter for reloads.

## CLM: typed decisions

Requires [Transformers #50649](https://github.com/huggingface/transformers/pull/50649).
Trains projection heads on a frozen SmolLM2-135M encoder using `LocalLLaMA/typed-decisions`.

```bash
python examples/decisions/clm_typed_decisions.py --config examples/decisions/clm_typed_decisions.yaml
```

CLM deduplicates candidates within each batch and builds soft targets for native bidirectional InfoNCE.
Validation holds out source-row IDs before expanding their questions. Negatives remain local to each microbatch;
gradient accumulation does not enlarge the pool.

## JEV: typed decisions

Requires [Transformers #51382](https://github.com/huggingface/transformers/pull/51382).
Each dataset row contains one question in `request` (JSON), or `state` / `questions`, plus one of `target_index`,
`target_probs`, `p_true`, or `score`. Supply `target_probs` by option name, or as a list starting with zero
followed by the probabilities in option order.

```bash
python examples/decisions/jev.py --model_name_or_path autotrust/JEV-9B \
    --dataset_name your/decision-requests --output_dir output/jev \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --activation_checkpointing false
```

Use batch size one and accumulation for more decisions per update. The model computes KL and ordinal RPS;
nullable decisions and activation checkpointing are unsupported by the current JEV model.


### Stream SWE-Decision routing

The JEV, Jeva, and CLM examples stream the [SWE-Decision](https://huggingface.co/datasets/uchicagobooth/SWE-Decision)
routing files and train on the dataset's soft target probabilities over model options. Use `datasets>=5.2.0`
and `pyarrow>=26` to read the Parquet JSON targets. Pass a training step budget and use the official validation
split for evaluation. All three examples evaluate on its first 128 rows by default.

To train a fresh JEV projection over a frozen text encoder, pass `--train_new_head`. JEV processes the state
and all candidates in one prompt, so the complete request must fit the backbone context window.
To fine-tune an existing JEV checkpoint, omit `--train_new_head` and supply its model ID.

```bash
python examples/decisions/jev.py --model_name_or_path Qwen/Qwen3-0.6B --train_new_head \
    --dataset_name uchicagobooth/SWE-Decision --dataset_streaming \
    --dataset_test_split validation --output_dir output/jev-swe-decision \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 4 --max_steps 1000 --eval_strategy steps --eval_steps 100 \
    --activation_checkpointing false
```

For SWE-Decision, CLM trains the projection heads and logit scale over a frozen encoder using soft cross-entropy
over each question's options. This matches the [official CLM trainer](https://github.com/Contrastive-LM/CLM/blob/458fa3d/src/clm/trainer.py)
with `--loss softce --targets soft`. The typed-decisions recipe uses CLM's default bidirectional InfoNCE.

```bash
python examples/decisions/clm_typed_decisions.py --config examples/decisions/clm_typed_decisions.yaml \
    --dataset_name uchicagobooth/SWE-Decision --dataset_streaming --dataset_test_split validation \
    --model_name_or_path Qwen/Qwen3-0.6B --per_device_train_batch_size 1 --per_device_eval_batch_size 1 \
    --output_dir output/clm-swe-decision --max_steps 1000 --gradient_accumulation_steps 4 \
    --eval_strategy steps --save_strategy steps --eval_steps 100 --save_steps 100 \
    --metric_for_best_model eval_loss --greater_is_better false
```

Jeva and CLM encode the state and each candidate separately. For SWE-Decision, they raise an error if a span
exceeds the encoder context window. Choose an encoder with enough context for the full descriptions.
For Jeva, use a single decision per microbatch and accumulate gradients to reduce padding.
Use `option_chunk_size` to limit how many candidates the encoder processes at once. Each candidate has its own
attention mask and pooled representation.

The stream can contain many variants of the same question. Check the number of distinct contexts in a small
validation sample before interpreting the results. Use validation loss and Brier score for soft targets.
The example's accuracy measures agreement with the most probable option in `target`, which can differ from
`gold_label`. The trainer's choice and candidate accuracy metrics only include hard labels.

```bash
python examples/decisions/jeva_banking77.py --config examples/decisions/jeva_banking77.yaml \
    --dataset_name uchicagobooth/SWE-Decision --dataset_streaming --dataset_test_split validation \
    --output_dir output/jeva-swe-decision --max_steps 1000 \
    --per_device_train_batch_size 1 --per_device_eval_batch_size 1 --gradient_accumulation_steps 4 --option_chunk_size 2
```

For synthetic null targets in Jeva, add `--withhold_fraction 0.2`. On 20% of routing rows in expectation,
the example hides one uniformly sampled candidate and transfers its probability to the null option.
The remaining rows assign zero probability to null. The same rule applies to validation. SWE-Decision
provides no abstention labels. This experiment measures missing probability mass, and candidate count
can reveal withholding because the original sets always contain 2, 4 or 8 candidates.

### Abstaining on uncertain routes

For a router trained on the original targets, keep the probability distribution and apply an optional
abstention threshold at inference. This example takes one SWE-Decision row and uses the same Jeva
processor and model as training.

```python
import math

import torch


@torch.inference_mode()
def route(model, processor, row, entropy_threshold=None):
    criteria = {option["id"]: option["text"] for option in row["options"]}
    question = {"type": "choice", "instructions": row["objective"], "criteria": criteria}
    request = {"state": row["env"], "questions": {"routing": question}}
    options = list(criteria)
    inputs = processor(request, truncation="error").to(model.device)
    logits = model(**inputs).logits[0].float()
    distribution = torch.distributions.Categorical(logits=logits)
    entropy = distribution.entropy().item() / math.log(len(options))
    choice = options[logits.argmax().item()]
    if entropy_threshold is not None and entropy >= entropy_threshold:
        choice = None
    return choice, dict(zip(options, distribution.probs.tolist())), entropy
```

Call `model.eval()` before routing. Normalized entropy ranges from zero for a certain choice to one
for a uniform distribution. A deferred route signals uncertainty. It does not imply that every candidate
would fail. Calibrate thresholds separately for each candidate count, keeping variants of the same
question together. Check agreement and retained coverage on separate contexts before enabling abstention.
