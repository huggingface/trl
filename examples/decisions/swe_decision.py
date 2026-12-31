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

from datasets import load_dataset


SWE_DECISION_DATASET = "uchicagobooth/SWE-Decision"


def load_swe_decision():
    return load_dataset(
        SWE_DECISION_DATASET,
        streaming=True,
        data_files={split: f"data/{split}/routing-*.parquet" for split in ("train", "validation", "test")},
    )


def format_swe_decision(row):
    return {
        "request": {
            "state": row["env"],
            "questions": {
                "routing": {
                    "type": "choice",
                    "instructions": row["objective"],
                    "criteria": {option["id"]: option["text"] for option in row["options"]},
                }
            },
        },
        "target_probs": row["target"],
    }
