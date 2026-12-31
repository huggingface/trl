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

import functools
import signal
import warnings
from collections.abc import Callable

import psutil
import pytest
import torch
from transformers import is_bitsandbytes_available, is_comet_available, is_wandb_available
from transformers.testing_utils import backend_device_count, torch_device
from transformers.utils import (
    is_kernels_available,
    is_peft_available,
    is_rich_available,
    is_torch_available,
    is_torch_bf16_gpu_available,
    is_torch_xla_available,
    is_triton_available,
    is_vision_available,
)

from trl.chat_template_utils import _SUPPORTS_RESPONSE_TEMPLATE
from trl.import_utils import (
    is_jmespath_available,
    is_math_verify_available,
    is_mergekit_available,
    is_openreward_available,
    is_requests_available,
    is_vllm_available,
)


# ============================================================================
# Tiny Model Revisions
# ============================================================================
# Tiny models are test fixtures: each one the tests load is pinned to a commit sha of its Hub repo, so that every TRL
# commit, PR and release keeps testing against the files it was written for, whatever is later pushed to the Hub.
#
# To update a tiny model:
# 1. Open a PR on its Hub repo (`--create-pr` in `scripts/generate_tiny_models`)
# 2. In a TRL PR, temporarily set the model's entry to the Hub PR ref (e.g., "refs/pr/5") to run CI against it
# 3. Once CI is green, merge the Hub PR
# 4. Replace the PR ref with the commit sha that the merge created on the Hub `main`, then merge the TRL PR
#
# A new tiny model is pushed directly to the Hub `main`: add its entry with that commit sha.
# ============================================================================

MODEL_REVISIONS = {
    "trl-internal-testing/small-Qwen2ForCausalLM-2.5": "b830994d3efdb531d8e2fda07d568895260700c9",
    "trl-internal-testing/small-Qwen3ForCausalLM": "fffedda96f7480b1feea394e5d32d6b0f999be18",
    "trl-internal-testing/tiny-BartModel": "3f66ee1917d23448af442a82b22601b65ef13957",
    "trl-internal-testing/tiny-BeamForCausalLM": "81bd596f7b53bc5d843d1218a4521119aae05d51",
    "trl-internal-testing/tiny-BeamForCausalLM-teacher": "02e7ac7d97f018510c5ec8a8b67be5682eaee19e",
    "trl-internal-testing/tiny-Cohere2ForCausalLM": "5ab7c17080fbe53a8f86417804dd1db29ee3e111",
    "trl-internal-testing/tiny-Cohere2ForCausalLM-teacher": "94521eca3d90856b1bc7a762c0296d1d61f4da57",
    "trl-internal-testing/tiny-CohereForCausalLM": "83a435edaadff74a1bbb4499f1b96c9c5725d43b",
    "trl-internal-testing/tiny-CohereForCausalLM-teacher": "98a6eccbcb63e7b865e21fe03e6f6bac538bf0f9",
    "trl-internal-testing/tiny-DeepseekV3ForCausalLM": "2fb366d060ad5cea8917909f28ec1219ccb1ad2d",
    "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528": "569162254a4c32144b6ad2adfc0e81cc943cbec9",
    "trl-internal-testing/tiny-DeepseekV3ForCausalLM-0528-teacher": "f4ad50ab7be412c19cc8082402f3d6ef7221b787",
    "trl-internal-testing/tiny-DeepseekV3ForCausalLM-teacher": "e891ab9fff9568cfa3244f6b53ca6d0873b71096",
    "trl-internal-testing/tiny-DiffusionGemmaForBlockDiffusion": "95af0b2bf27db2637cd62d086e27db3cc85c94ae",
    "trl-internal-testing/tiny-FalconMambaForCausalLM": "32e6aa438302dfac0af01c357d268d631c3467ab",
    "trl-internal-testing/tiny-FalconMambaForCausalLM-teacher": "b9d3eb7e34b470124c686775bef5bcbc5e6a5b7c",
    "trl-internal-testing/tiny-GPT2LMHeadModel": "ce0e1654a5f88d887cae3899ed6a73a2e452a8ce",
    "trl-internal-testing/tiny-GPTNeoXForCausalLM": "76f5e9019accfedbdc35b70518218ca2dac0909b",
    "trl-internal-testing/tiny-GPTNeoXForSequenceClassification": "24554e9fc0c179af69687fbb447a75598f2ee448",
    "trl-internal-testing/tiny-Gemma2ForCausalLM": "5b25f835b5ed059c0c282e79f7227f4a929ab235",
    "trl-internal-testing/tiny-Gemma3ForConditionalGeneration": "82a229b52bdddb50c4d1d79d723e48579a9b79f7",
    "trl-internal-testing/tiny-Gemma3ForConditionalGeneration-teacher": "06e02297cbeb4f09d71aaa209d0136c016bda4c8",
    "trl-internal-testing/tiny-Gemma4ForConditionalGeneration": "fadc3c94676f47c4164629c6bafa4d40268e8d05",
    "trl-internal-testing/tiny-Gemma4ForConditionalGeneration-26B-A4B": "dc158b424cdfd51c8ac42fef90e81cf47cd47b7d",
    "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration": "e6819c4484603f2eaa6922e16c051f2b4fceea25",
    "trl-internal-testing/tiny-Gemma4UnifiedForConditionalGeneration-teacher": "13ac1339bfb5f9bbd97bef8ec2e5b912cd5bfd70",
    "trl-internal-testing/tiny-GemmaForCausalLM": "08058fb469384b006af92d452849b0371f593a9a",
    "trl-internal-testing/tiny-Glm4MoeForCausalLM": "9c73ba05132e99afd6e5bc13468e1f72c10c7c1a",
    "trl-internal-testing/tiny-Glm4MoeForCausalLM-teacher": "b82e694543307cc55f7209f3301950e8ea32e7b1",
    "trl-internal-testing/tiny-Glm5NextForConditionalGeneration": "9339c1e41517bf775383d28e286be70bcaef8334",
    "trl-internal-testing/tiny-Glm5NextForConditionalGeneration-teacher": "2f711843998cf2a835c868fd96de6e431af02fb8",
    "trl-internal-testing/tiny-GlmMoeDsaForCausalLM": "63e79bf555786c95017516674a6a8f9a49c02ad5",
    "trl-internal-testing/tiny-GlmMoeDsaForCausalLM-teacher": "5390da66820251eeb87659dec7c237d4175056cd",
    "trl-internal-testing/tiny-GptOssForCausalLM": "cb95c03d6ab62791e09ef922fc28856d18b45909",
    "trl-internal-testing/tiny-GptOssForCausalLM-teacher": "40b12e2edd32bc2dab5ec6748512eaca0c6466a4",
    "trl-internal-testing/tiny-GraniteMoeForCausalLM": "76b45c5376916fcc17bdeb598df3337cd14a4f5e",
    "trl-internal-testing/tiny-GraniteMoeForCausalLM-teacher": "f4b6dcc0c0d2b5a1e7965aa958492f8ad356b6ca",
    "trl-internal-testing/tiny-GraniteMoeHybridForCausalLM": "20f5f5324121827dbddfb64e22b1f0b3a424cfa5",
    "trl-internal-testing/tiny-GraniteMoeHybridForCausalLM-teacher": "82e8481f8eca046aaff0b3230fc9c9859f6d06ca",
    "trl-internal-testing/tiny-Idefics2ForConditionalGeneration": "bbe4bfa56adba8cb4ddb138b2a67b6f0a63c7578",
    "trl-internal-testing/tiny-Idefics2ForConditionalGeneration-teacher": "f899fab9bb722e6ed70c4233492dac7271bd4ee1",
    "trl-internal-testing/tiny-Idefics3ForConditionalGeneration": "ae70d0c8b17b38347e1f7d15d064efc077048781",
    "trl-internal-testing/tiny-Idefics3ForConditionalGeneration-teacher": "4d3bf77f644a13143022ac27c57144a7d9164c81",
    "trl-internal-testing/tiny-Inkling2ForConditionalGeneration": "1a2b1ab00acccee552f1831b88300f3064cc9e30",
    "trl-internal-testing/tiny-Inkling2LoopForConditionalGeneration": "472c147e39d4b568f879ca4b7d88de09561d635b",
    "trl-internal-testing/tiny-InklingForConditionalGeneration": "0e2558582d4c6c8538d178db0c2df065ac5a9ac5",
    "trl-internal-testing/tiny-InternVLForConditionalGeneration": "99c02d42d51fd4f83e12f19850a126627d473109",
    "trl-internal-testing/tiny-InternVLForConditionalGeneration-teacher": "e8f8399055e89913727efffb98ac1ceff37b1669",
    "trl-internal-testing/tiny-LagunaForCausalLM": "5dfdec6ad858de57297e5b94aa0b4a4b225fb155",
    "trl-internal-testing/tiny-LagunaForCausalLM-teacher": "81b0a1adc0be114c1684d2931bd20d406530a63b",
    "trl-internal-testing/tiny-Lfm2ForCausalLM": "a8b729ddf80657a21272c71d36a7edc2be1bf6b4",
    "trl-internal-testing/tiny-Lfm2ForCausalLM-2.5": "1e9ac722a12cea565443504973060b960a328c37",
    "trl-internal-testing/tiny-Lfm2MoeForCausalLM-2.5": "af6b0e20385279de1530104e215a3a2f5155d182",
    "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5": "8fc8355b6992a35fdfdfde474e12023469624292",
    "trl-internal-testing/tiny-Lfm2VlForConditionalGeneration-2.5-teacher": "537ac18831dfdd43111c5a115cb6afa6ca9a3109",
    "trl-internal-testing/tiny-Lfm3ForCausalLM": "36bb5f37686ac8fc372df776284fe2b78c677eff",
    "trl-internal-testing/tiny-LlamaForCausalLM-3": "fed7bca1617c3a3835860260e81aa387e7afe07d",
    "trl-internal-testing/tiny-LlamaForCausalLM-3.1": "c234f265b635252535f848a9609c50852614ac84",
    "trl-internal-testing/tiny-LlamaForCausalLM-3.2": "ca56c655e3da5ec96243a4b470faf767a3085783",
    "trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5": "c021fcddfafe13c9cab5cf7ce806f677156e9ffe",
    "trl-internal-testing/tiny-LlamaForCausalLM-MiniCPM5-teacher": "6c0fe54442e90f6ae0056b6d472296c6f8897d36",
    "trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama": "841d4e454137362bba8311632ac2c9aadd9502c2",
    "trl-internal-testing/tiny-LlamaForCausalLM-TinyLlama-teacher": "a0daee17042fed02d3d247f018195c80f05e13b6",
    "trl-internal-testing/tiny-LlamaForSequenceClassification-3.2": "769052e57a412de8772065109aeb4d646985f5e6",
    "trl-internal-testing/tiny-LlavaForConditionalGeneration": "3738203c7cc82fe21eea97903905eda2c6263dba",
    "trl-internal-testing/tiny-LlavaForConditionalGeneration-teacher": "eba9dbd916888dc23b2558496801dce810bcbd02",
    "trl-internal-testing/tiny-LlavaNextForConditionalGeneration": "72fb4db2bcb1ed51e14535e02c2cf2579960c614",
    "trl-internal-testing/tiny-LlavaNextForConditionalGeneration-teacher": "d79d4cf43a9ea17218b6f3b04fde902bd2148da2",
    "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7": "c2207f4e1f533d2756cc65b2bc7f7a2d9e720ae5",
    "trl-internal-testing/tiny-MiniCPMV4_7ForConditionalGeneration-4.7-teacher": "43501f93ec3d2effd7195e7ae7af9ee835a9d1d7",
    "trl-internal-testing/tiny-Mistral3ForConditionalGeneration": "c8a2133eb87de190e95d4c06fe3073773965a001",
    "trl-internal-testing/tiny-Mistral3ForConditionalGeneration-teacher": "fc46b111f938158b4e39af3f31954ddf44e673b6",
    "trl-internal-testing/tiny-MistralForCausalLM-0.1": "d9e019faaeff83b77b8e047562a22325082a2a18",
    "trl-internal-testing/tiny-MistralForCausalLM-0.1-teacher": "38b74275a8f81364c6d83f6cf3be73a2be33b60d",
    "trl-internal-testing/tiny-MistralForCausalLM-0.2": "49f9e51102f6800add4544c2a6b62f3ed895dd5b",
    "trl-internal-testing/tiny-MistralForCausalLM-0.2-teacher": "89d327ccf769eabff24b439ad6f0b93374bb851e",
    "trl-internal-testing/tiny-MistralForCausalLM-0.3": "c13a38062672b0798abee01297a2f0e99a93c63d",
    "trl-internal-testing/tiny-MistralForCausalLM-0.3-teacher": "26483215dce7b0a783cdabfacd42ad58339008cf",
    "trl-internal-testing/tiny-MistralForCausalLM-Nemo": "90e0a3dc588c918776bc855aeea06fc6539c2269",
    "trl-internal-testing/tiny-MistralForCausalLM-Nemo-teacher": "9303e93b25d4a5cdd6518aa2df59831b3e7f140d",
    "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration": "9efab36397d8b57ee108bc0be71d8f1638bb4efc",
    "trl-internal-testing/tiny-MistralLarge4ForConditionalGeneration-teacher": "bea60f0dee2aac03af32083216d092aac8d0d840",
    "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration": "958ddba2004e280612427cb79c8f06b8b427b705",
    "trl-internal-testing/tiny-MuseGlimmerForConditionalGeneration-teacher": "f3dc5d1d48994ea46291c713bf66b469077f3a7d",
    "trl-internal-testing/tiny-MuseSparkForConditionalGeneration": "863d9b11f02412e980fcbd197665fe95e9ac52da",
    "trl-internal-testing/tiny-NemotronHForCausalLM-3.5-lightning": "09f64e9de4d6ef7402705b1d9d28ffd643223e62",
    "trl-internal-testing/tiny-NemotronHForCausalLM-nano": "b421d38563541cdcf5f06b82a62e278a66f1ff22",
    "trl-internal-testing/tiny-NemotronHForCausalLM-super": "b852b3273bd8c640def99637c2cd95f557138ec4",
    "trl-internal-testing/tiny-NemotronHForCausalLM-ultra": "3e65bde96d8b30a85c241ea088aaa2e3cf49c927",
    "trl-internal-testing/tiny-OPTForCausalLM": "b62ab91d8bf79cfb278e9461352b33761596a307",
    "trl-internal-testing/tiny-Olmo3ForCausalLM": "cb9b96ec80fe91efa16b1603292957296526745b",
    "trl-internal-testing/tiny-Olmo3ForCausalLM-teacher": "7ad79cb2193e0efb702bf657e791416c18f1c2e6",
    "trl-internal-testing/tiny-PeftModel": "0b1efa692a53354c185750da2477f2ec616e1409",
    "trl-internal-testing/tiny-PeftModel-2": "04c82ed36f7936065b195bce1a26ae5aa04a81d6",
    "trl-internal-testing/tiny-Phi3ForCausalLM-3": "e82e6bc7a65dc695e68b5c80fc92df026948b290",
    "trl-internal-testing/tiny-Phi3ForCausalLM-3.5": "52f76be6ee990d030045d3eba2e84cd355e02f11",
    "trl-internal-testing/tiny-PhimoeForCausalLM": "0cef461bfb86d74930dc206ffe11f97d4bb8671a",
    "trl-internal-testing/tiny-Qwen2ForCausalLM": "dd5ab240989845a18dc176c6116b02bd74c19a5a",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5": "edca82771e1fad8f0b7ce110ffe770c682043fec",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5-teacher": "51b8f6a277217516cfa8e5cef75cb7a9ab3b1c6b",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill": "8b7f1eaa6e327610d36ea8f8a677e26f3e3c2e4d",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-R1-Distill-teacher": "7fb3611951f8f32fa90277d111d82a92ff640711",
    "trl-internal-testing/tiny-Qwen2ForCausalLM-teacher": "58efa5928630eaa2f9c2581955cdae0506bb68de",
    "trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5": "58b5b1655194e908b2af57189fccd4254b894f20",
    "trl-internal-testing/tiny-Qwen2VLForConditionalGeneration": "c94ec1814fcc56a99924bf44690f924fdcb6d934",
    "trl-internal-testing/tiny-Qwen2_5_VLForConditionalGeneration": "a2ae4f40e2b25c3b89a204dc3ed798b4ebc20318",
    "trl-internal-testing/tiny-Qwen3ForCausalLM": "92ee0a3c801d3ffbec16626c3b9f5fe60e778253",
    "trl-internal-testing/tiny-Qwen3ForCausalLM-teacher": "14819c413e8990412ed804095631d640499f94e7",
    "trl-internal-testing/tiny-Qwen3ForCausalLM-Instruct-2507": "a7138d16d33439cd402a801d072bd5ee63a9d8cb",
    "trl-internal-testing/tiny-Qwen3ForSequenceClassification": "c892ea6c5849514ac3115d6e0df369279994e759",
    "trl-internal-testing/tiny-Qwen3MoeForCausalLM": "c3314bf03b67c8e547516e9c5fda87c08a88d480",
    "trl-internal-testing/tiny-Qwen3MoeForCausalLM-Coder": "41ed00c633513d258fb895034e1b8b32c002b101",
    "trl-internal-testing/tiny-Qwen3MoeForCausalLM-ResponseTemplate": "7437f810e325cc75beb536af291e99fa2dea5489",
    "trl-internal-testing/tiny-Qwen3NextForCausalLM-Coder-Next": "cf43fb018811873615cdc72180554037caf861dc",
    "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration": "de6ab9a29f6abaf816cf177b647ca89793c4aa98",
    "trl-internal-testing/tiny-Qwen3VLForConditionalGeneration-teacher": "141fc51fc5f3cd59d7c17e0e81949d5dbec0c935",
    "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-3.8": "52295e61bfae772c5db32892715bef185a953db1",
    "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-NoThink": "cea8b0bc1c755a5c7761acbb0d4b4ca820216643",
    "trl-internal-testing/tiny-Qwen3_5ForConditionalGeneration-Think": "20cf58a2b8a86f2e27d13d7d7db797b259f20dc4",
    "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6": "258c6174e4f85abfbbc6a81b54466d8a1b15cd5c",
    "trl-internal-testing/tiny-Qwen4ExpForConditionalGeneration": "158f7b462396e4e241e33fbc16f32ea47c253fe3",
    "trl-internal-testing/tiny-Qwen4MoeForConditionalGeneration": "0e09f18e51e451dfd5d54f9669139c0920614e17",
    "trl-internal-testing/tiny-RemoteForCausalLM": "e857b87273d2b5db9c3ee15a0229d715a2e307ce",
    "trl-internal-testing/tiny-SmolLM3ForCausalLM": "a93d8be3babaeb72402f6c9551689d1f9c2eb2ee",
    "trl-internal-testing/tiny-SmolLM3ForCausalLM-teacher": "d42ba2709b464f28498f7854ba63e9397a34365a",
    "trl-internal-testing/tiny-SmolVLMForConditionalGeneration": "df69fd5879c0ebef28b4da09f215fb81a71825e6",
    "trl-internal-testing/tiny-SmolVLMForConditionalGeneration-teacher": "f7a7d69140de7ea8a4a2ba4d6efc0d3f675a7796",
    "trl-internal-testing/tiny-T5ForConditionalGeneration": "1e80b8121ed01c2d3fc14fd85c7f70edcc4e925d",
}


require_bitsandbytes = pytest.mark.skipif(not is_bitsandbytes_available(), reason="test requires bitsandbytes")
require_comet = pytest.mark.skipif(not is_comet_available(), reason="test requires comet_ml")
require_kernels = pytest.mark.skipif(not is_kernels_available(), reason="test requires kernels")
require_math_latex = pytest.mark.skipif(not is_math_verify_available(), reason="test requires math_verify")
require_mergekit = pytest.mark.skipif(not is_mergekit_available(), reason="test requires mergekit")
require_openreward = pytest.mark.skipif(not is_openreward_available(), reason="test requires openreward")
require_peft = pytest.mark.skipif(not is_peft_available(), reason="test requires peft")
require_requests = pytest.mark.skipif(not is_requests_available(), reason="test requires requests")
# Response parsing needs jmespath only on transformers < 5.13, which ships the legacy `response_schema` parser; the
# new-style `response_template` parser doesn't use it. See `_SUPPORTS_RESPONSE_TEMPLATE`.
require_response_parsing = pytest.mark.skipif(
    not _SUPPORTS_RESPONSE_TEMPLATE and not is_jmespath_available(),
    reason="test requires jmespath for response parsing on transformers below 5.13.0",
)
require_rich = pytest.mark.skipif(not is_rich_available(), reason="test requires rich")
require_torch_accelerator = pytest.mark.skipif(
    torch_device is None or torch_device == "cpu", reason="test requires accelerator"
)
require_torch_multi_accelerator = pytest.mark.skipif(
    not is_torch_available() or backend_device_count(torch_device) <= 1, reason="test requires multiple accelerators"
)
require_triton = pytest.mark.skipif(not is_triton_available(), reason="test requires triton")
require_vision = pytest.mark.skipif(not is_vision_available(), reason="test requires vision")
require_vllm = pytest.mark.skipif(not is_vllm_available(), reason="test requires vllm")
require_wandb = pytest.mark.skipif(not is_wandb_available(), reason="test requires wandb")
require_no_wandb = pytest.mark.skipif(is_wandb_available(), reason="test requires no wandb")
_cudnn_sdpa = (
    torch.version.cuda is not None and torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)
)
require_cudnn_sdpa = pytest.mark.skipif(
    not _cudnn_sdpa, reason="test requires an NVIDIA GPU of compute capability 9.x or 10.x, where SDPA uses cuDNN"
)
require_no_cudnn_sdpa = pytest.mark.skipif(
    _cudnn_sdpa, reason="test requires no NVIDIA GPU of compute capability 9.x or 10.x, where SDPA uses cuDNN"
)
require_3_accelerators = pytest.mark.skipif(
    not (getattr(torch, torch_device, torch.cuda).device_count() >= 3),
    reason=f"test requires at least 3 {torch_device}s",
)


def is_ampere_or_newer(device_index=0):
    if not torch.cuda.is_available():
        return False

    # "Ampere" is an NVIDIA architecture; an AMD (ROCm) GPU is never Ampere. On ROCm,
    # torch.cuda.get_device_capability returns the gfx version, which would spuriously compare >= (8, 0).
    if torch.version.hip is not None:
        return False

    major, minor = torch.cuda.get_device_capability(device_index)
    # Ampere starts at compute capability 8.0 (e.g., A100 = 8.0, RTX 30xx = 8.6)
    return (major, minor) >= (8, 0)


def is_bf16_supported() -> bool:
    """Whether the current device has hardware bf16 support for `bf16=True` training.

    `is_torch_bf16_gpu_available` already covers CUDA (Ampere or newer), XPU, HPU, NPU, etc., and XLA devices are added
    via `is_torch_xla_available`. On a CPU or a pre-Ampere GPU (e.g., T4), `bf16=True` raises "Your setup doesn't
    support bf16/gpu", so tests should pass `bf16=is_bf16_supported()` instead of a hard-coded `True`.

    `transformers`' `TrainingArguments` validation also accepts `bf16=True` when `use_cpu=True` (CPU training is an
    explicit opt-in). This helper deliberately does not treat that as supported, since it reports hardware bf16
    capability; tests setting `use_cpu=True` should not rely on it.
    """
    return is_torch_bf16_gpu_available() or is_torch_xla_available()


class TrlTestCase:
    @pytest.fixture(autouse=True)
    def set_tmp_dir(self, tmp_path):
        self.tmp_dir = str(tmp_path)


def ignore_warnings(message: str | None = None, category: type[Warning] = Warning) -> Callable:
    """
    Decorator to ignore warnings with a specific message and/or category.

    Args:
        message (`str`, *optional*):
            Regex pattern for the warning message to ignore. If `None`, all messages are ignored.
        category (`type[Warning]`, *optional*, defaults to `Warning`):
            Warning class to ignore. Defaults to `Warning`, which ignores all warnings.
    """

    def decorator(test_func):
        @functools.wraps(test_func)
        def wrapper(*args, **kwargs):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=message, category=category)
                return test_func(*args, **kwargs)

        return wrapper

    return decorator


def kill_process(process):
    parent = psutil.Process(process.pid)
    children = parent.children(recursive=True)
    for child in children:
        try:
            child.send_signal(signal.SIGTERM)
            child.wait(timeout=5)
        except psutil.TimeoutExpired:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    try:
        process.terminate()
        process.wait(timeout=5)
    except psutil.TimeoutExpired:
        process.kill()
    except psutil.NoSuchProcess:
        pass
