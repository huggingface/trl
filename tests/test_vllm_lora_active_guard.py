# Copyright 2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

import importlib

import pytest
import transformers
from packaging.version import Version
from transformers import AutoModelForCausalLM

from .testing_utils import require_peft


@pytest.mark.parametrize(
    "module_name",
    [
        "trl.generation.vllm_generation",
        pytest.param(
            "trl.trainer.async_grpo_trainer",
            marks=pytest.mark.skipif(
                Version(transformers.__version__) < Version("5.2.0"),
                reason="AsyncGRPOTrainer requires transformers>=5.2.0",
            ),
        ),
        "trl.experimental.async_distillation.async_distillation_trainer",
    ],
    ids=["generation", "async-grpo", "async-distillation"],
)
@pytest.mark.parametrize(
    "target_modules",
    [["lm_head"], r".*_head$", ["embed_tokens"], r".*embed.*"],
    ids=["head", "head-regex", "embedding", "embedding-regex"],
)
@require_peft
def test_vllm_sync_ignores_inactive_head_or_embedding_adapter(module_name, target_modules, tmp_path):
    from peft import LoraConfig, get_peft_model
    from peft.tuners.tuners_utils import BaseTunerLayer

    module = importlib.import_module(module_name)
    base = AutoModelForCausalLM.from_pretrained("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5")
    model = get_peft_model(base, LoraConfig(target_modules=["q_proj"]))
    model.add_adapter("blocked", LoraConfig(target_modules=target_modules, init_lora_weights=False))
    model.set_adapter("default")
    server = {"lora_config": {"max_lora_rank": 32, "max_loras": 8}, "parallel_config": {"data_parallel_size": 1}}
    if module_name == "trl.generation.vllm_generation":
        sync_arg = 0
    elif module_name == "trl.trainer.async_grpo_trainer":
        sync_arg = module.AsyncGRPOConfig(output_dir=str(tmp_path), report_to="none", max_staleness=0)
    else:
        sync_arg = module.AsyncDistillationConfig(output_dir=str(tmp_path), report_to="none", max_staleness=0)

    assert module.validate_lora_for_vllm_sync(model) is model.peft_config["default"]
    assert module.select_adapter_sync(server, model, sync_arg) is True

    model.set_adapter("blocked")
    with pytest.raises(ValueError, match="head or the embeddings"):
        module.validate_lora_for_vllm_sync(model)
    assert module.select_adapter_sync(server, model, sync_arg) is False

    # A previously merged head or embedding delta changes the base checkpoint even if another adapter is selected.
    model.set_adapter("default")
    layer = next(
        layer
        for layer in (model.get_output_embeddings(), model.get_input_embeddings())
        if isinstance(layer, BaseTunerLayer)
    )
    layer.merge(adapter_names=["blocked"])
    with pytest.raises(ValueError, match="head or the embeddings"):
        module.validate_lora_for_vllm_sync(model)
    assert module.select_adapter_sync(server, model, sync_arg) is False
