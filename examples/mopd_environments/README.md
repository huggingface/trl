# Fuse RL experts trained in different environments into one agent with MOPD

Say you trained one RL expert per environment, each good at its own kind of task, and you want one model that keeps what each of them learned. Multi-teacher on-policy distillation (MOPD) does that: the student works tasks from every environment, and the expert of each task's environment scores the student's episode token by token.

TRL already covers the two halves. [`distillation_data_analysis_env`](../distillation_data_analysis_env) distills an agent in an [OpenEnv](https://github.com/openenv/OpenEnv) environment from one teacher, with `environment_factory` ([#8453](https://github.com/huggingface/trl/pull/8453)). [`async_distillation_mopd`](../async_distillation_mopd) fuses several RL experts with MOPD on single-turn text, and `DistillationTrainer` takes several teachers since [#7215](https://github.com/huggingface/trl/pull/7215). This example puts them together: one [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) student, two OpenEnv environments, and one RL expert per environment, all in multi-turn agent episodes with tools.

- Data analysis: questions about real files in the [data-analysis environment](https://github.com/openenv/OpenEnv/tree/main/envs/data_analysis_env), with `run_python` and `submit_answer`.
- Coding: MBPP Python problems in the [coding environment](https://github.com/openenv/OpenEnv/tree/main/envs/coding_env), with `run_python`.

The flow has three steps, each a script in this folder.

## 1. Train one expert per environment

[`train_expert.py`](train_expert.py) trains an expert with [`GRPOTrainer`](https://huggingface.co/docs/trl/grpo_trainer) and `environment_factory`, from the same Qwen3.5-2B the student starts from. It uses the same session classes, tasks, prompts and turn limit as the distillation script, so each expert is trained on exactly what the student later sees in its domain. The reward is the session's `get_reward`: a correct answer sent with `submit_answer` on data analysis, the share of the problem's hidden tests passed on coding. Each step runs 4 tasks with 8 episodes each.

```sh
hf jobs uv run --flavor a100-large --timeout 6h --secrets HF_TOKEN \
    examples/mopd_environments/train_expert.py --environment data --push-to-hub
hf jobs uv run --flavor a100-large --timeout 8h --secrets HF_TOKEN \
    examples/mopd_environments/train_expert.py --environment code --push-to-hub
```

Each expert trains 120 steps (about 4.5 hours for the data expert on one A100). MBPP has 464 training problems, so 120 steps are about one pass over them. Both domains reward writing Python, running it with a tool and reading the output, so RL in one environment also helps in the other: the data expert gains 9 points on MBPP.

## 2. Fuse the experts with MOPD

[`mopd_environments.py`](mopd_environments.py) distills both experts into the student with [`DistillationTrainer`](https://huggingface.co/docs/trl/distillation_trainer). It takes `environment_factory` and `teacher_model` as dictionaries, and each row of the dataset picks one of each:

```python
trainer = DistillationTrainer(
    model="Qwen/Qwen3.5-2B",
    teacher_model={"data": data_expert, "code": code_expert},
    environment_factory={"data": DataAnalysisSession, "code": CodingSession},
    train_dataset=dataset,  # rows with `environment` and `teacher_id` columns
    ...
)
```

Each session class is a small wrapper around its environment's client: `reset()` starts the row's task in a fresh session, and its public methods are the student's tools. The student runs a whole episode, and its expert scores every token it wrote with the full episode as context, tool results included. The tool results are masked out of the loss, since the student did not write them. Half the training rows are of each domain, shuffled together, and rows carry the other domain's columns empty, so both kinds of tasks fit in one dataset.

```sh
hf jobs uv run --flavor h200 --timeout 3h --secrets HF_TOKEN \
    examples/mopd_environments/mopd_environments.py \
    --teacher-data <your-username>/Qwen3.5-2B-GRPO-Data --teacher-code <your-username>/Qwen3.5-2B-GRPO-Code --push-to-hub
```

One H200 holds the student, both teachers and vLLM (colocated). The 56 steps run 32 tasks each, half of all rows from each domain, in about 80 minutes.

Both scripts start their environment servers on the same machine. The data-analysis server runs each session's code as its own unprivileged user, which needs root on Linux (a container or [Hugging Face Jobs](https://huggingface.co/docs/huggingface_hub/guides/jobs)). The coding server runs code in coding_env's restricted interpreter, one worker process per session. Neither server gets a token.

Qwen3.5's default processor is multimodal, and `DistillationTrainer` doesn't support several teachers with vision-language models, so the script passes the tokenizer as `processing_class` (the tasks are text only). The saved student then has no image processor config: serve it with `vllm serve <model> --language-model-only`.

## 3. A bigger teacher from the same family

Teachers only need to share the student's tokenizer, not its size or how it was trained. Without `--teacher-data` and `--teacher-code`, both domains use [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) as teacher, and each flag swaps one domain's teacher for any model with the same tokenizer:

```sh
hf jobs uv run --flavor h200 --timeout 3h --secrets HF_TOKEN \
    examples/mopd_environments/mopd_environments.py --push-to-hub
```

## Evaluate

[`evaluate.py`](evaluate.py) runs the base model and the given models on both domains in one job, with the same prompts, tools, turn limit and tool-result caps as training, against its own local environment servers. Each model is served with vLLM and runs every data-analysis task `--data-samples` times (16 by default) and every MBPP problem `--code-samples` times (2 by default). It reports each model's mean reward per domain with a 95% bootstrap interval over tasks, and the paired difference between every two models, task by task:

```sh
hf jobs uv run --flavor a100-large --timeout 8h examples/mopd_environments/evaluate.py \
    --models data-expert=<data expert> code-expert=<coding expert> mopd=<student>
```

The data-analysis set is the 61 tasks of SmolDataEnvs `eval_verified` (checked answers, no data file shared with `train`), and the MBPP set is the 257 problems of its `sanitized` test split. Neither is used for training.

## Results

All models evaluated in the same `evaluate.py` job: mean reward with a 95% bootstrap interval over tasks.

| Model | Data analysis (61 tasks x 16) | MBPP (257 x 2) |
| --- | --- | --- |
| Qwen3.5-2B | 0.204 [0.137, 0.278] | 0.408 [0.364, 0.455] |
| Data expert ([model](https://huggingface.co/sergiopaniego/Qwen3.5-2B-GRPO-Data)) | 0.241 [0.168, 0.320] | 0.496 [0.446, 0.545] |
| Coding expert ([model](https://huggingface.co/sergiopaniego/Qwen3.5-2B-GRPO-Code)) | 0.211 [0.148, 0.278] | 0.594 [0.543, 0.647] |
| MOPD, both experts as teachers ([model](https://huggingface.co/sergiopaniego/Qwen3.5-2B-MOPD-Data-Code)) | 0.227 [0.154, 0.303] | 0.599 [0.550, 0.649] |
| MOPD, Qwen3.5-9B as teacher ([model](https://huggingface.co/sergiopaniego/Qwen3.5-2B-MOPD-9B)) | 0.334 [0.238, 0.433] | 0.688 [0.641, 0.735] |

![Results](https://huggingface.co/datasets/trl-lib/documentation-images/resolve/main/mopd_environments/results.png)

- Each expert improves its own domain: the coding expert gains 19 points on MBPP over the base model (+0.186 [+0.139, +0.233] paired), and the data expert 4 points on data analysis (+0.037 [+0.009, +0.066]).
- The MOPD student keeps both: it matches the coding expert on MBPP (+0.005 [-0.033, +0.043] paired) and the data expert on data analysis (-0.013 [-0.042, +0.014]).
- The student can only learn what its teachers know, and with Qwen3.5-9B as teacher it beats each expert in its own domain: +9.4 points on MBPP over the coding expert (+0.094 [+0.053, +0.135]) and +9.3 on data analysis over the data expert (+0.093 [+0.053, +0.136]).

The four models are also in [this collection](https://huggingface.co/collections/sergiopaniego/mopd-on-agents-with-trl-and-openenv-6b162d2d35f8a6a66b6d0cb2).
