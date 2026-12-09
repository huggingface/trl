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

import json
import os
import subprocess
from pathlib import Path

import pytest
import torch
import transformers
from datasets import load_dataset
from huggingface_hub import snapshot_download
from packaging.version import Version
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification

from trl import (
    DistillationConfig,
    DistillationTrainer,
    DPOConfig,
    DPOTrainer,
    GRPOConfig,
    GRPOTrainer,
    KTOConfig,
    KTOTrainer,
    RewardConfig,
    RewardTrainer,
    RLOOConfig,
    RLOOTrainer,
    SFTConfig,
    SFTTrainer,
)
from trl.trainer.utils import add_fused_lm_head

from ..testing_utils import (
    MODEL_REVISIONS,
    TrlTestCase,
    require_peft,
    require_torch_multi_accelerator,
    require_triton,
)


ROOT = Path(__file__).resolve().parents[2]


def run_command(command: list[str], env: dict[str, str]) -> None:
    result = subprocess.run(command, env=env, cwd=ROOT)
    assert result.returncode == 0


@pytest.fixture
def get_launch_args(lazy_shared_datadir):
    def _get_launch_args(config_name):
        if config_name == "ddp":
            return []
        if config_name == "fsdp2":
            return ["--fsdp", "--fsdp_config", str(lazy_shared_datadir / "fsdp2.json")]
        return ["--deepspeed", str(lazy_shared_datadir / f"{config_name}.json")]

    return _get_launch_args


@require_torch_multi_accelerator
class TestDistributed(TrlTestCase):
    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
        ],
    )
    def test_distillation_multi_teacher(self, config, lazy_shared_datadir):
        config_kwargs = {}
        if config in ("zero2", "zero3"):
            deepspeed_config = json.loads((lazy_shared_datadir / f"{config}.json").read_text())
            if config == "zero3":
                deepspeed_config["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True
            config_kwargs = {"deepspeed": deepspeed_config}
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                "tests/test_distillation_trainer.py",
                "-k",
                "test_distributed_teacher_routing",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "TRL_TEST_DISTILLATION_CONFIG": json.dumps(config_kwargs)},
        )

    @pytest.mark.parametrize(
        "test_file", ["test_async_grpo_trainer.py", "experimental/test_async_distillation_trainer.py"]
    )
    def test_async_checkpoint_saved_in_compute_dtype(self, test_file):
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                f"tests/{test_file}",
                "-k",
                "test_fsdp_checkpoint_body",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "TRL_TEST_FSDP_OUTPUT_DIR": self.tmp_dir},
        )

        checkpoint = os.path.join(self.tmp_dir, "checkpoint-1")
        with safe_open(os.path.join(checkpoint, "model.safetensors"), "pt") as f:
            assert {f.get_slice(key).get_dtype() for key in f.keys()} == {"BF16"}
        with open(os.path.join(checkpoint, "config.json")) as f:
            assert json.load(f)["dtype"] == "bfloat16"
        assert AutoModelForCausalLM.from_pretrained(checkpoint, dtype="auto").dtype == torch.bfloat16
        master = torch.load(os.path.join(checkpoint, "pytorch_model_fsdp.bin"), map_location="cpu", weights_only=True)
        assert {tensor.dtype for tensor in master.values() if tensor.is_floating_point()} == {torch.float32}

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.19.0"), reason="expert parallelism needs transformers>=5.19.0"
    )
    def test_async_grpo_expert_parallel(self):
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                "tests/test_async_grpo_trainer.py",
                "-k",
                "test_train_expert_parallel_body",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "TRL_TEST_EP_OUTPUT_DIR": self.tmp_dir},
        )

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.19.0"), reason="expert parallelism needs transformers>=5.19.0"
    )
    def test_async_grpo_expert_parallel_lora(self):
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                "tests/test_async_grpo_trainer.py",
                "-k",
                "test_train_expert_parallel_lora_body",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "TRL_TEST_EP_OUTPUT_DIR": self.tmp_dir},
        )

    @pytest.mark.skipif(
        Version(transformers.__version__) < Version("5.19.0"), reason="expert parallelism needs transformers>=5.19.0"
    )
    def test_async_grpo_expert_parallel_merged_lora_sync(self):
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                "tests/test_async_grpo_trainer.py",
                "-k",
                "test_expert_parallel_merged_sync_sends_merged_lora_weights_body",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "TRL_TEST_EP_OUTPUT_DIR": self.tmp_dir},
        )

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_sft(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/sft.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_language_modeling",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @require_peft
    @pytest.mark.parametrize("test_file", ["experimental/test_sdpo_trainer.py", "experimental/test_sdft_trainer.py"])
    def test_peft_ema_teacher_zero3(self, test_file, lazy_shared_datadir):
        deepspeed_config = json.loads((lazy_shared_datadir / "zero3.json").read_text())
        # Below the persistence threshold, ZeRO-3 keeps the tiny LoRA weights whole on every rank, and the teacher sync
        # would never have to gather them
        deepspeed_config["zero_optimization"]["stage3_param_persistence_threshold"] = 0
        deepspeed_config["zero_optimization"]["stage3_gather_16bit_weights_on_model_save"] = True
        config_file = Path(self.tmp_dir) / "zero3.json"
        config_file.write_text(json.dumps(deepspeed_config))
        run_command(
            [
                "torchrun",
                "--nproc_per_node",
                "2",
                "-m",
                "pytest",
                f"tests/{test_file}",
                "-k",
                "test_train_with_peft_model_and_ema_teacher_sync",
                "-x",
                "-q",
                "-p",
                "no:cacheprovider",
            ],
            {**os.environ, "ACCELERATE_USE_DEEPSPEED": "true", "ACCELERATE_DEEPSPEED_CONFIG_FILE": str(config_file)},
        )

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_sft_nll_loss(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/sft.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_language_modeling",
                "--loss_type", "nll",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_dpo(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/dpo.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_preference",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_dpo_precompute_ref_log_probs(self, config, get_launch_args):
        # `--eval_strategy epoch` passes an eval dataset, so reference log-probs are precomputed for both the train and
        # eval splits (two passes), which is what previously broke multi-GPU precompute (fingerprint cache mismatch, and
        # a corrupted ZeRO-3 parameter coordinator from re-initializing DeepSpeed on the policy model per pass).
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/dpo.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_preference",
                "--precompute_ref_log_probs",
                "--eval_strategy", "epoch",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_kto_precompute_ref_log_probs(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/kto.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_unpaired_preference",
                "--precompute_ref_log_probs",
                "--eval_strategy", "epoch",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_sft_dataset_streaming(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/sft.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_language_modeling",
                "--dataset_streaming",
                "--max_steps", "3",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    condition=Version("2.10") <= Version(torch.__version__)
                    and Version(transformers.__version__) < Version("5.1.0"),
                    reason="ZeRO 2 + PEFT was failing before transformers 5.1.0 on torch 2.10; see #4884",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    condition=Version("2.10") <= Version(torch.__version__)
                    and Version(transformers.__version__) < Version("5.1.0"),
                    reason="ZeRO 3 + PEFT was failing before transformers 5.1.0 on torch 2.10; see #4884",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_sft_peft(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/sft.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "standard_language_modeling",
                "--use_peft",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            "fsdp2",
        ],
    )
    def test_reward(self, config, get_launch_args):
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/reward.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "conversational_implicit_prompt_preference",
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version("5.0.0") <= Version(transformers.__version__) < Version("5.5.4"),
                    reason="ZeRO-3 fails with transformers >= 5.0.0 and < 5.5.4 (fixed in transformers#45414), see #4899",
                    strict=True,
                ),
            ),
            pytest.param(
                "fsdp2",
                marks=pytest.mark.skipif(
                    Version("5.4.0") <= Version(transformers.__version__) < Version("5.6.0"),
                    reason="Upstream issue: NaN weights on non-rank-0 FSDP processes (see #5386 and transformers#45050)",
                ),
            ),
        ],
    )
    def test_rloo(self, config, get_launch_args):
        reward_model_id = "trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5"
        # Local snapshot of the pinned reward model: by name, it would load from the Hub `main` (#8532)
        reward_model_path = snapshot_download(reward_model_id, revision=MODEL_REVISIONS[reward_model_id])
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/rloo.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "conversational_prompt_only",
                "--reward_model_name_or_path", reward_model_path,
            ],
            os.environ.copy(),
        )
        # fmt: on

    @pytest.mark.parametrize(
        "config",
        [
            "ddp",
            pytest.param(
                "zero2",
                marks=pytest.mark.xfail(
                    Version(transformers.__version__) == Version("5.1.0"),
                    reason="Upstream incompatibility: deepspeed and transformers==5.1.0 (see transformers#43780)",
                ),
            ),
            pytest.param(
                "zero3",
                marks=pytest.mark.xfail(
                    Version("5.0.0") <= Version(transformers.__version__) < Version("5.5.4"),
                    reason="ZeRO-3 fails with transformers >= 5.0.0 and < 5.5.4 (fixed in transformers#45414), see #4899",
                    strict=True,
                ),
            ),
            "fsdp2",
        ],
    )
    def test_grpo(self, config, get_launch_args):
        reward_model_id = "trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5"
        # Local snapshot of the pinned reward model: by name, it would load from the Hub `main` (#8532)
        reward_model_path = snapshot_download(reward_model_id, revision=MODEL_REVISIONS[reward_model_id])
        # fmt: off
        run_command(
            [
                "torchrun", "--nproc_per_node", "2", "trl/scripts/grpo.py", *get_launch_args(config),
                "--output_dir", self.tmp_dir,
                "--model_name_or_path", "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
                "--model_revision", MODEL_REVISIONS["trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"],
                "--dataset_name", "trl-internal-testing/zen",
                "--dataset_config", "conversational_prompt_only",
                "--reward_model_name_or_path", reward_model_path,
            ],
            os.environ.copy(),
        )
        # fmt: on


@require_torch_multi_accelerator
class TestModelParallel:
    @pytest.mark.parametrize("lm_head_device", [0, 1])
    def test_fused_lm_head(self, lm_head_device):
        """With the model split across two devices, the fused LM head matches the model on a single device."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": lm_head_device,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, device_map={"": 0})
        model_split = AutoModelForCausalLM.from_pretrained(model_id, device_map=device_map)
        add_fused_lm_head(model, outputs=("log_probs", "entropy"))
        add_fused_lm_head(model_split, outputs=("log_probs", "entropy"))
        input_ids = torch.randint(0, model.config.vocab_size, (2, 16), device=model.device)
        labels = input_ids.masked_fill(torch.arange(16, device=model.device) < 4, -100)

        out = model(input_ids=input_ids, labels=labels, fused_lm_head=True)
        out_split = model_split(input_ids=input_ids, labels=labels, fused_lm_head=True)

        assert out_split["log_probs"].device == model_split.lm_head.weight.device
        torch.testing.assert_close(out_split["log_probs"].to(out["log_probs"].device), out["log_probs"])
        torch.testing.assert_close(out_split["entropy"].to(out["entropy"].device), out["entropy"])
        out_split["loss"].backward()
        assert all(param.grad is not None and torch.isfinite(param.grad).all() for param in model_split.parameters())

    @require_triton
    @pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
    def test_triton_kernels_on_non_current_device(self, compiled):
        """Triton kernels launch on the input tensors' device even when device 0 is current."""
        from trl.kernels import ChunkedLogProbFunction, selective_log_softmax_and_entropy
        from trl.kernels.chunked_divergence import ChunkedDivergenceFunction
        from trl.kernels.sparse_attention import sparse_attention

        device_type = torch.accelerator.current_accelerator().type
        device_mod = torch.get_device_module(device_type)
        device = torch.device(device_type, 1)

        torch.manual_seed(0)
        logits = torch.randn(2, 4, 257, device=device, dtype=torch.bfloat16)
        index = torch.randint(257, (2, 4), device=device)
        row_mask = torch.tensor([[1, 0, 1, 1], [0, 1, 1, 0]], device=device, dtype=torch.bool)
        hidden = torch.randn(32, 32, device=device, dtype=torch.bfloat16)
        weight = torch.randn(128, 32, device=device, dtype=torch.bfloat16)
        teacher_hidden = torch.randn(32, 48, device=device, dtype=torch.bfloat16)
        teacher_weight = torch.randn(128, 48, device=device, dtype=torch.bfloat16)
        targets = torch.randint(128, (32,), device=device)

        def run_logprob_entropy(x):
            lp, ent = selective_log_softmax_and_entropy(x, index, temperature=0.8, row_mask=row_mask)
            return lp + 0.1 * ent

        def run_chunked_logprob(x):
            lp, ent, *_ = ChunkedLogProbFunction.apply(x, weight, None, targets, 0.7, 32, 30.0, 0.5)
            return lp + 0.1 * ent

        def run_chunked_divergence(x):
            div, _ = ChunkedDivergenceFunction.apply(
                x, weight, None, teacher_hidden, teacher_weight, None, 0.7, 0.7, 0.5, 30.0
            )
            return div

        def eval_with_grad(fn, x):
            x = x.detach().clone().requires_grad_(True)
            out = fn(x)
            out.sum().backward()
            return out.detach(), x.grad

        cases = [
            (run_logprob_entropy, logits, True),
            (run_chunked_logprob, hidden, False),
            (run_chunked_divergence, hidden, False),
        ]
        tol = {} if compiled else {"atol": 0, "rtol": 0}
        for fn, x, fullgraph in cases:
            torch._dynamo.reset()
            with device_mod.device(1):
                expected_out, expected_grad = eval_with_grad(fn, x)
            target_fn = torch.compile(fn, fullgraph=fullgraph) if compiled else fn
            with device_mod.device(0):
                out, grad = eval_with_grad(target_fn, x)
            assert out.device == device
            torch.testing.assert_close(out, expected_out, **tol)
            torch.testing.assert_close(grad, expected_grad, **tol)

        if not compiled:
            query = torch.randn(1, 4, 32, 64, device=device, dtype=torch.float32)
            key = torch.randn(1, 2, 32, 64, device=device, dtype=torch.float32)
            value = torch.randn(1, 2, 32, 64, device=device, dtype=torch.float32)
            indices = torch.arange(32, device=device).view(1, 32, 1)
            with device_mod.device(1):
                ref_q = query.detach().clone().requires_grad_(True)
                ref_out = sparse_attention(ref_q, key, value, indices, 64**-0.5)
                ref_out.sum().backward()
            with device_mod.device(0):
                q = query.detach().clone().requires_grad_(True)
                out = sparse_attention(q, key, value, indices, 64**-0.5)
                out.sum().backward()
            assert out.device == device
            torch.testing.assert_close(out, ref_out, atol=0, rtol=0)
            torch.testing.assert_close(q.grad, ref_q.grad, atol=0, rtol=0)

    def test_train_sft(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32", device_map=device_map)
        dataset = load_dataset("trl-internal-testing/zen", "standard_language_modeling", split="train")

        training_args = SFTConfig(output_dir=str(tmp_path), report_to="none")
        trainer = SFTTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_distillation(self, tmp_path):
        """A student and a teacher split across two devices train with the chunked divergence loss."""
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3ForCausalLM", dtype="float32", device_map=device_map
        )
        teacher_model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3MoeForCausalLM", dtype="float32", device_map=device_map
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = DistillationConfig(
            output_dir=str(tmp_path),
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            report_to="none",
        )
        trainer = DistillationTrainer(
            model=model, teacher_model=teacher_model, args=training_args, train_dataset=dataset
        )

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_distillation_heads_on_different_devices(self, tmp_path):
        """The chunked divergence loss needs the student and teacher heads on the same device, so training refuses."""
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3ForCausalLM", dtype="float32", device_map=device_map
        )
        # An untied teacher, so its head can sit on another device than its embeddings
        teacher_model = AutoModelForCausalLM.from_pretrained(
            "trl-internal-testing/tiny-Qwen3ForCausalLM", dtype="float32", device_map={"model": 0, "lm_head": 1}
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = DistillationConfig(
            output_dir=str(tmp_path),
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            report_to="none",
        )
        trainer = DistillationTrainer(
            model=model, teacher_model=teacher_model, args=training_args, train_dataset=dataset
        )

        with pytest.raises(ValueError, match="Place both on the same device"):
            trainer.train()

    def test_train_dpo(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32", device_map=device_map)
        dataset = load_dataset("trl-internal-testing/zen", "standard_preference", split="train")

        training_args = DPOConfig(
            output_dir=str(tmp_path),
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            report_to="none",
        )
        trainer = DPOTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_kto(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32", device_map=device_map)
        dataset = load_dataset("trl-internal-testing/zen", "standard_unpaired_preference", split="train")

        training_args = KTOConfig(
            output_dir=str(tmp_path),
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            report_to="none",
        )
        trainer = KTOTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_reward(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `score` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "score": 0,
        }
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id, num_labels=1, dtype="float32", device_map=device_map
        )
        dataset = load_dataset("trl-internal-testing/zen", "standard_implicit_prompt_preference", split="train")

        training_args = RewardConfig(output_dir=str(tmp_path), report_to="none")
        trainer = RewardTrainer(model=model, args=training_args, train_dataset=dataset)

        previous_trainable_params = {n: param.clone() for n, param in trainer.model.named_parameters()}

        trainer.train()

        assert trainer.state.log_history[-1]["train_loss"] is not None

        # Check that the params have changed
        for n, param in previous_trainable_params.items():
            new_param = trainer.model.get_parameter(n)
            assert not torch.equal(param, new_param), f"Parameter {n} has not changed."

    def test_train_grpo(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32", device_map=device_map)
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = GRPOConfig(
            output_dir=str(tmp_path),
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            report_to="none",
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs="trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5",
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

    def test_train_rloo(self, tmp_path):
        """A model split across two devices trains, since `Trainer` doesn't wrap it in `nn.DataParallel`."""
        model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
        # The layout documented for naive pipeline parallelism: layers split across devices, `lm_head` on device 0
        device_map = {
            "model.embed_tokens": 0,
            "model.layers.0": 0,
            "model.layers.1": 1,
            "model.norm": 1,
            "model.rotary_emb": 1,
            "lm_head": 0,
        }
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="float32", device_map=device_map)
        dataset = load_dataset("trl-internal-testing/zen", "standard_prompt_only", split="train")

        training_args = RLOOConfig(
            output_dir=str(tmp_path),
            learning_rate=0.1,  # use higher lr because gradients are tiny and default lr can stall updates
            per_device_train_batch_size=3,  # reduce the batch size to reduce memory usage
            num_generations=3,  # reduce the number of generations to reduce memory usage
            max_completion_length=8,  # reduce the completion length to reduce memory usage
            report_to="none",
        )
        trainer = RLOOTrainer(
            model=model,
            reward_funcs="trl-internal-testing/tiny-Qwen2ForSequenceClassification-2.5",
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
