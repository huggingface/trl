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

"""Weight sync over NIXL, for vLLM servers that have no weight-transfer engine, such as vllm-neuron.

The trainer stages its weights in host memory registered with NIXL, laid out as the data section of a safetensors file.
Each vLLM worker reads them with one RDMA READ into a safetensors file in `/dev/shm`, then loads that file with the
model's own `load_weights`, which fuses and shards each tensor for its rank, and copies the result into the live
parameters. The transfer goes over LIBFABRIC, the NIXL backend vllm-neuron uses for disaggregated inference: on EFA
across instances, and on any libfabric provider on a single one.
"""

import base64
import copy
import json
import math
import os
import struct
import tempfile
import uuid
from collections.abc import Iterator

import torch

from ..import_utils import is_nixl_available


if is_nixl_available():
    from nixl._api import nixl_agent, nixl_agent_config


_SAFETENSORS_DTYPES = {torch.float32: "F32", torch.bfloat16: "BF16", torch.float16: "F16"}


class NixlWeightSender:
    """
    Trainer side of the NIXL weight sync: holds the weights in host memory that the vLLM workers read.

    Args:
        metadata (`list[tuple[str, str, list[int]]]`):
            One `(name, dtype, shape)` triplet per tensor to send, with vLLM-style dtypes (`"bfloat16"`).
    """

    def __init__(self, metadata: list[tuple[str, str, list[int]]]):
        if not is_nixl_available():
            raise ImportError("NIXL is required for weight sync on Neuron. Install it with `pip install 'nixl<1.4'`.")
        # Wider dtypes first, so that every tensor starts at an offset aligned to its element size
        metadata = sorted(metadata, key=lambda item: -getattr(torch, item[1]).itemsize)
        self.header = {}
        self._slots = {}
        offset = 0
        for name, dtype_name, shape in metadata:
            dtype = getattr(torch, dtype_name)
            end = offset + math.prod(shape) * dtype.itemsize
            self.header[name] = {"dtype": _SAFETENSORS_DTYPES[dtype], "shape": shape, "data_offsets": [offset, end]}
            self._slots[name] = (offset, end, dtype, shape)
            offset = end
        self.buffer = torch.empty(offset, dtype=torch.uint8)
        self.agent = nixl_agent(f"trl-trainer-{uuid.uuid4()}", nixl_agent_config(backends=["LIBFABRIC"]))
        self.agent.register_memory(self.agent.get_reg_descs(self.buffer))
        descs = self.agent.get_xfer_descs(self.buffer)
        self.init_info = {
            "agent_metadata": base64.b64encode(self.agent.get_agent_metadata()).decode(),
            "descs": base64.b64encode(self.agent.get_serialized_descs(descs)).decode(),
            "header": self.header,
        }

    def write(self, named_params: Iterator[tuple[str, torch.Tensor]]) -> None:
        """Copy the tensors into the staging buffer. The workers read it on the next `/update_weights`."""
        for name, tensor in named_params:
            begin, end, dtype, shape = self._slots[name]
            self.buffer[begin:end].view(dtype).view(shape).copy_(tensor)


class NeuronNixlWorkerExtension:
    """
    vLLM worker extension that receives the trainer's weights over NIXL, for vllm-neuron.

    vLLM's weight-update HTTP endpoints (`/init_weight_transfer_engine`, `/start_weight_update`, `/update_weights`,
    `/finish_weight_update`) call the methods of the same name on every worker. vllm-neuron's workers have none, and
    this extension provides them. Start the server with `VLLM_SERVER_DEV_MODE=1` and
    `--worker-extension-cls trl.generation.nixl_weight_transfer.NeuronNixlWorkerExtension`, without
    `--weight-transfer-config`.
    """

    def init_weight_transfer_engine(self, init_info: dict) -> None:
        header = json.dumps(init_info["header"]).encode()
        header += b" " * (-len(header) % 8)  # safetensors aligns the data section to 8 bytes
        data_size = max(entry["data_offsets"][1] for entry in init_info["header"].values())
        file_size = 8 + len(header) + data_size
        self._weights_dir = tempfile.mkdtemp(prefix="trl-weights-", dir="/dev/shm")
        path = os.path.join(self._weights_dir, "model.safetensors")
        with open(path, "wb") as f:
            f.write(struct.pack("<Q", len(header)) + header)
            f.truncate(file_size)
        # The NIXL READ lands in the file itself, which `load_weights` then reads from the page cache
        weights = torch.from_file(path, shared=True, size=file_size, dtype=torch.uint8)[8 + len(header) :]

        self._nixl = nixl_agent(f"trl-vllm-{uuid.uuid4()}", nixl_agent_config(backends=["LIBFABRIC"]))
        self._nixl.register_memory(self._nixl.get_reg_descs(weights))
        self._local_descs = self._nixl.get_xfer_descs(weights)
        self._remote_descs = self._nixl.deserialize_descs(base64.b64decode(init_info["descs"]))
        self._remote_agent = self._nixl.add_remote_agent(base64.b64decode(init_info["agent_metadata"]))
        self._weights = weights  # keep the registered mapping alive
        self._tied = "lm_head.weight" not in init_info["header"]

    def start_weight_update(self) -> None:
        pass

    def update_weights(self, update_info: dict) -> None:
        from vllm.config import set_current_vllm_config

        handle = self._nixl.initialize_xfer("READ", self._local_descs, self._remote_descs, self._remote_agent)
        state = self._nixl.transfer(handle)
        while state == "PROC":
            state = self._nixl.check_xfer_state(handle)
        handle.release()
        if state != "DONE":
            raise RuntimeError(f"NIXL READ of the trainer's weights failed (state {state}).")

        # The live parameters lost their weight loaders in `load_state_dict(assign=True)`, so the file is loaded into
        # a fresh replica, built on `meta` like the original, and copied over: in place, so the compiled graphs keep
        # pointing at the same tensors.
        model = self.model_runner.model
        hf_config = copy.copy(self.vllm_config.model_config.hf_config)
        if self._tied:
            # vLLM unties the embeddings when the checkpoint on disk has an `lm_head` (e.g. Qwen3-0.6B), but the trainer
            # sends tied weights once. Tying them again loads the `lm_head` from the embeddings.
            hf_config.tie_word_embeddings = True
        with set_current_vllm_config(self.vllm_config):
            with torch.device("meta"):
                staged = type(model).from_configs(hf_config, self.model_runner.neuron_config)
            staged.load_weights(self._weights_dir, torch.device("cpu"), None)
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, tensor in staged.named_parameters():
                params[name].copy_(tensor)

    def finish_weight_update(self) -> None:
        pass
