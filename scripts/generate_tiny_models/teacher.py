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

# Unlike the sibling scripts, this one does not build a model: it re-publishes an existing tiny model under
# `<model_id>-teacher`, with the same config, tokenizer or processor, and generation config, and perturbed
# weights. Deriving the checkpoint from the pinned student keeps it compatible with the student's transformers
# version. Only the floating-point weights that are not quantization metadata change.

import argparse
import os
import shutil
import tempfile

import torch
from huggingface_hub import CommitOperationAdd, snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

from ._common import SEED, api, set_seed


# Quantized checkpoints carry their scales alongside the weights. Perturbing a scale would invalidate the
# corresponding weights, so only the unquantized weights are touched.
_SCALE_SUFFIXES = ("weight_scale_inv", "activation_scale", "qscale_weight")


def perturb_state_dict(state_dict):
    """Return `state_dict` with deterministic noise added to its floating-point weights."""
    set_seed(SEED + 1)
    perturbed = {}
    for name in sorted(state_dict):
        tensor = state_dict[name]
        if (
            tensor.dtype in (torch.float32, torch.float16, torch.bfloat16)
            and tensor.numel() > 1
            and not name.endswith(_SCALE_SUFFIXES)
        ):
            flat = tensor.float()
            std = flat.std()
            if std > 0:
                tensor = (flat + 0.5 * std * torch.randn_like(flat)).to(tensor.dtype)
        perturbed[name] = tensor
    return perturbed


def main():
    from tests.testing_utils import MODEL_REVISIONS

    parser = argparse.ArgumentParser()
    parser.add_argument("student_id", help="Tiny model to derive the teacher from, at its pinned revision")
    parser.add_argument("--create-pr", action="store_true", help="Open a PR instead of skipping an existing repo")
    parser.add_argument("--revision", help="Add to this existing PR of the repo (e.g. refs/pr/3)")
    args = parser.parse_args()
    student_id = args.student_id
    revision = MODEL_REVISIONS[student_id]
    teacher_id = f"{student_id}-teacher"

    exists = api.repo_exists(teacher_id)
    if exists and not args.create_pr and args.revision is None:
        print(
            f"Model {teacher_id} already exists, skipping (pass --create-pr to open a PR, or --revision to update one)"
        )
        return
    if not exists:
        api.create_repo(teacher_id, exist_ok=True)

    with tempfile.TemporaryDirectory() as save_dir:
        snapshot_download(student_id, revision=revision, local_dir=save_dir)
        # `snapshot_download` keeps a metadata cache directory in `local_dir`; it is not part of the repo.
        cache_dir = os.path.join(save_dir, ".cache")
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)

        weights_path = os.path.join(save_dir, "model.safetensors")
        with safe_open(weights_path, "pt") as f:
            metadata = f.metadata()
            state_dict = {name: f.get_tensor(name) for name in f.keys()}
        save_file(perturb_state_dict(state_dict), weights_path, metadata=metadata)

        operations = [
            CommitOperationAdd(
                path_in_repo=os.path.relpath(os.path.join(root, name), save_dir),
                path_or_fileobj=os.path.join(root, name),
            )
            for root, _, files in os.walk(save_dir)
            for name in files
        ]
        commit_info = api.create_commit(
            repo_id=teacher_id,
            operations=operations,
            commit_message=f"Upload {student_id.split('/')[-1]} teacher",
            create_pr=exists and args.create_pr,
            revision=args.revision,
        )
        # The `MODEL_REVISIONS` entry in tests/testing_utils.py that loads what was just pushed
        if commit_info.pr_url:
            print(f"[push_to_hub] PR opened: {commit_info.pr_url}")
            print(f'[push_to_hub] Test it with: "{teacher_id}": "{commit_info.pr_revision}",')
        elif not exists:
            print(f'[push_to_hub] Pin it with: "{teacher_id}": "{commit_info.oid}",')


if __name__ == "__main__":
    main()
