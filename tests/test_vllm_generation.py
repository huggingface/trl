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

import glob
import os
from unittest.mock import patch

import pytest
import torch
import transformers
from accelerate import Accelerator
from huggingface_hub import hf_hub_download
from packaging.version import Version
from safetensors import safe_open
from safetensors.torch import load_file
from torch.distributed.tensor import DeviceMesh, DTensor, Shard, distribute_tensor
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    is_bitsandbytes_available,
)
from transformers.testing_utils import torch_device
from transformers.utils import is_peft_available

from trl.generation.vllm_generation import VLLMGeneration
from trl.trainer.utils import create_model_from_path

from .testing_utils import TrlTestCase, require_bitsandbytes, require_peft, require_torch_accelerator, require_vllm


if is_bitsandbytes_available():
    import bitsandbytes as bnb

if is_peft_available():
    from peft import LoraConfig, get_peft_model
    from peft.tuners.lora import LoraLayer


class TestVLLMGenerationDTensor(TrlTestCase):
    @pytest.mark.parametrize("use_peft", [False, pytest.param(True, marks=require_peft)])
    def test_sync_weights_sharded_at_load(self, use_peft):
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        projection = model.model.layers[0].self_attn.q_proj
        expected = projection.weight.detach().clone()

        # Reproduce load-time sharding without enabling Accelerate's FSDP plugin.
        accelerator = Accelerator()
        torch.distributed.init_process_group("gloo", store=torch.distributed.HashStore(), rank=0, world_size=1)
        try:
            mesh = DeviceMesh("cpu", [0])
            projection.weight = torch.nn.Parameter(distribute_tensor(projection.weight.detach(), mesh, [Shard(0)]))
            if use_peft:
                model = get_peft_model(model, LoraConfig(target_modules=["q_proj"], init_lora_weights=False))
                layer = model.get_base_model().model.layers[0].self_attn.q_proj
                expected += layer.get_delta_weight("default").detach()

            received = {}
            with (
                # vLLM < 0.33: the weights go through `update_named_params`, which the mocked client records
                patch(
                    "trl.generation.vllm_generation.is_vllm_available",
                    side_effect=lambda min_version=None: min_version is None,
                ),
                patch("trl.generation.vllm_generation.VLLMClient") as client,
            ):
                client.return_value.update_named_params.side_effect = lambda metadata, params: received.update(params)
                # A server started without `--enable-lora`, so a PEFT model syncs merged weights
                client.return_value.get_server_info.return_value = {"lora_config": None}
                generation = VLLMGeneration(model, accelerator, tokenizer, mode="server")
                generation.sync_weights()

            weight = received["model.layers.0.self_attn.q_proj.weight"]
            assert not isinstance(weight, DTensor)
            torch.testing.assert_close(weight, expected)
        finally:
            torch.distributed.destroy_process_group()

    @require_peft
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.23.0"), reason="Inkling 2 requires transformers>=5.23.0"
    )
    def test_sync_merged_peft_weights_under_checkpoint_names(self):
        # An FP8 checkpoint, loaded dequantized, whose weights transformers renames on load (#9027)
        model_id = "trl-internal-testing/tiny-Inkling2ForConditionalGeneration"
        model = create_model_from_path(model_id, architecture=AutoModelForImageTextToText, dtype="float32")
        model = get_peft_model(model, LoraConfig(target_modules="all-linear"))
        processor = AutoProcessor.from_pretrained(model_id)

        received = {}
        with (
            # vLLM < 0.33: the weights go through `update_named_params`, which the mocked client records
            patch(
                "trl.generation.vllm_generation.is_vllm_available",
                side_effect=lambda min_version=None: min_version is None,
            ),
            patch("trl.generation.vllm_generation.VLLMClient") as client,
        ):
            client.return_value.update_named_params.side_effect = lambda metadata, params: received.update(params)
            # A server started without `--enable-lora`, so a PEFT model syncs merged weights
            client.return_value.get_server_info.return_value = {"lora_config": None}
            generation = VLLMGeneration(model, Accelerator(), processor, mode="server")
            generation.sync_weights()

        with safe_open(hf_hub_download(model_id, "model.safetensors"), "pt") as f:
            assert received and received.keys() <= set(f.keys())


@require_peft
@require_torch_accelerator
@require_vllm
class TestVLLMGenerationColocate(TrlTestCase):
    model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"

    @pytest.mark.parametrize("load_in_4bit", [False, pytest.param(True, marks=require_bitsandbytes)])
    def test_sync_weights_loads_merged_lora_weights(self, load_in_4bit):
        quantization_config = (
            BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16) if load_in_4bit else None
        )
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=torch.float32, quantization_config=quantization_config, device_map=torch_device
        )
        # Non-zero adapters, so that the merged weights differ from the base ones
        model = get_peft_model(model, LoraConfig(target_modules=["o_proj", "down_proj"], init_lora_weights=False))
        tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        vllm_generation = VLLMGeneration(model, Accelerator(), tokenizer, mode="colocate")

        # The weights vLLM must hold: the base weights, dequantized if 4-bit, with the LoRA deltas merged in
        expected = {}
        with torch.no_grad():
            for name, module in model.named_modules():
                if isinstance(module, LoraLayer):
                    weight = module.get_base_layer().weight
                    if load_in_4bit:
                        weight = bnb.functional.dequantize_4bit(weight.data, weight.quant_state)
                    merged = weight + module.get_delta_weight("default")
                    expected[name.removeprefix("base_model.model.") + ".weight"] = merged.cpu()

        vllm_generation.sync_weights()
        # A mixed-precision forward pass between two syncs, as in training: bitsandbytes casts the biases of a 4-bit
        # layer to the input dtype in place in it
        with torch.no_grad(), torch.autocast(torch_device, dtype=torch.bfloat16):
            model(**tokenizer("Hello, AI!", return_tensors="pt").to(torch_device))
        vllm_generation.sync_weights()

        # Read the weights back from the engine
        vllm_generation.llm.collective_rpc("save_sharded_state", args=(self.tmp_dir,))
        received = {}
        for path in glob.glob(os.path.join(self.tmp_dir, "*.safetensors")):
            received.update(load_file(path))
        for name, weight in expected.items():
            # In vLLM's dtype
            weight = weight.to(received[name].dtype)
            assert torch.equal(received[name], weight), f"vLLM holds a {name} that is not the merged weight."


@require_torch_accelerator
@require_vllm
class TestVLLMGenerationColocateConvertedModel(TrlTestCase):
    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.6.0"),
        reason="transformers renames Gemma 3's vision tower on load from transformers-5.6.0",
    )
    def test_sync_weights_loads_converted_weights(self):
        model_id = "trl-internal-testing/tiny-Gemma3ForConditionalGeneration"
        model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.float32, device_map=torch_device)
        with torch.no_grad():
            model.model.vision_tower.embeddings.position_embedding.weight.add_(1.0)
        processor = AutoProcessor.from_pretrained(model_id)
        vllm_generation = VLLMGeneration(model, Accelerator(), processor, mode="colocate")

        vllm_generation.sync_weights()

        vllm_generation.llm.collective_rpc("save_sharded_state", args=(self.tmp_dir,))
        received = {}
        for path in glob.glob(os.path.join(self.tmp_dir, "*.safetensors")):
            received.update(load_file(path))
        weight = model.model.vision_tower.embeddings.position_embedding.weight.cpu()
        received_weight = received["vision_tower.vision_model.embeddings.position_embedding.weight"]
        assert torch.equal(received_weight, weight.to(received_weight.dtype))
