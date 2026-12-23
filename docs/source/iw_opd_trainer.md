# IW-OPD

In the paper [On the Position Bias of On-Policy Distillation](https://huggingface.co/papers/2606.22600), the authors introduce Importance-Weighted On-Policy Distillation (IW-OPD). IW-OPD addresses position bias in on-policy distillation by reweighting sampled-token updates according to accumulated teacher-student prefix discrepancy. Early tokens keep larger weights, while later tokens after high drift are downweighted.

To use IW-OPD, you can use the [`experimental.iw_opd.IWOPDTrainer`] class in `trl.experimental.iw_opd`.

> [!NOTE]
> IW-OPD is currently part of the `trl.experimental` namespace. APIs may change without notice while the feature is iterated on.

## Usage

```python
from trl.experimental.iw_opd import IWOPDConfig, IWOPDTrainer

training_args = IWOPDConfig(
    distillation_objective="iw_opd",
    iw_opd_gamma=0.5,
)
trainer = IWOPDTrainer(
    model="Qwen/Qwen3-0.6B",
    teacher_model="...",
    train_dataset=...,
    args=training_args,
)
trainer.train()
```

IW-OPD is an on-policy objective: `distillation_objective="iw_opd"` requires `lmbda=1.0` (the default). `iw_opd_gamma` is the importance-weight amplification from Algorithm 1 of the paper.

## Logged metrics

While training and evaluating, we record the following metrics:

- `on_policy_loss`: The average loss over the batches of student-generated completions. Logged only during training, when `lmbda` is nonzero.
- `off_policy_loss`: The average loss over the batches of dataset completions. Logged only during training, when `lmbda` is below `1.0`.
- `completions/on_policy_mean_length`, `completions/on_policy_min_length`, `completions/on_policy_max_length`: The average, minimum and maximum length of the student-generated completions. Logged only during training, when `lmbda` is nonzero.
- `completions/off_policy_mean_length`, `completions/off_policy_min_length`, `completions/off_policy_max_length`: The same for the dataset completions. Logged only during training, when `lmbda` is below `1.0`.
- `completions/truncated_fraction`: The fraction of student-generated completions that reach `max_completion_length`. Logged only during training, when `lmbda` is nonzero.
- `iw_opd/mean_advantage`: The average weighted advantage, i.e. the importance weight times the difference between the teacher and student log-probabilities of the sampled token.
- `iw_opd/mean_abs_advantage`: The average absolute difference between the teacher and student log-probabilities of the sampled token, before weighting.
- `iw_opd/mean_weight`, `iw_opd/min_weight`, `iw_opd/max_weight`: The average, smallest and largest importance weight. Weights start at `1 + iw_opd_gamma` and decrease toward `1` along the completion, as the teacher-student discrepancy accumulates.

The `iw_opd/*` metrics are logged only when `distillation_objective="iw_opd"`.

## IWOPDTrainer

[[autodoc]] experimental.iw_opd.IWOPDTrainer
    - train
    - save_model
    - push_to_hub

## IWOPDConfig

[[autodoc]] experimental.iw_opd.IWOPDConfig
