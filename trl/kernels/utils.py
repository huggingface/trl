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

import torch


def device_ctx(device: torch.device):
    # Only guard eager launches: Inductor emits its own device guards, and tracing a device switch inside an
    # `autograd.Function` leaks side-effecting exchange nodes into the Dynamo graph.
    if torch.compiler.is_compiling() or device.type not in ("cuda", "xpu"):
        return contextlib.nullcontext()
    return torch.get_device_module(device).device(device)


def supports_tf32():
    # On AMD, it depends on the GPU and the Triton version, and Triton raises when it is not supported
    if not torch.version.hip or not torch.cuda.is_available():
        return True
    import triton
    from triton.compiler import make_backend

    backend = make_backend(triton.runtime.driver.active.get_current_target())
    return "tf32" in backend.parse_options({}).allowed_dot_input_precisions
