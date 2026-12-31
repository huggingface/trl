//! `rollout_engine`: the Rust engine as a Python module. `await Engine.run_team(task)` runs one team on the engine's
//! tokio runtime and resolves to its result, with the members' rows as numpy arrays that take ownership of the Rust
//! buffers (no copy).

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyclass(name = "Engine")]
struct PyEngine {
    engine: engine::Engine,
}

#[pymethods]
impl PyEngine {
    /// `config`: dict with the `Cfg` fields (vllm_url, model, tokenizer, assets, tasks_root, docker_host, image, ...).
    /// One engine per process: its runtime is the one `run_team` futures run on.
    #[new]
    fn new(config: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut cfg = engine::Cfg::default();
        macro_rules! get {
            ($($field:ident),*) => {$(
                if let Some(value) = config.get_item(stringify!($field))? {
                    cfg.$field = value.extract()?;
                }
            )*};
        }
        get!(vllm_url, model, tokenizer, assets, tasks_root, agents, rounds, max_turns, max_tokens, context, num_sampler_logprobs,
             thinking, pin_engines, deadline_s, wall_s, bash_timeout, docker_host, image, boards_dir, exec_agent_dir, threads, log_completions);
        let engine = engine::Engine::new(cfg);
        pyo3_async_runtimes::tokio::init_with_runtime(engine.runtime)
            .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("one Engine per process"))?;
        Ok(PyEngine { engine })
    }

    /// `await run_team(task, model_version)`: one team on the task named `task`; `model_version` is the cache salt of
    /// its calls. Resolves to a dict: `ok`, `reward` (None if ungraded), `members`, and the team's stats: `calls`,
    /// `call_s`, `render_s`, `post_s` (summed), `prompt_tokens`, `completion_tokens`, `tool_calls`, `tool_failures`,
    /// and per call `tool_s`, `board_s`, `sandbox_start_s`. Each member that sampled anything is a dict of
    /// `prompt_len` (its first prompt) and its row as numpy arrays: `input_ids`, `completion_mask`, `old_log_probs`,
    /// `sampler_ids` and `sampler_log_probs` (T x K, K = 0 without `num_sampler_logprobs`), plus `messages` with
    /// log_completions.
    /// Cancelling the awaitable drops the team; its sandboxes go at `stop`.
    #[pyo3(signature = (task, model_version = 0))]
    fn run_team<'py>(&self, py: Python<'py>, task: String, model_version: i64) -> PyResult<Bound<'py, PyAny>> {
        let team = engine::team::run_team(self.engine.shared.clone(), task, model_version);
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            let out = team.await;
            Python::with_gil(|py| team_dict(py, out).map(|dict| dict.unbind()))
        })
    }

    /// Remove every sandbox this engine made (cancel the `run_team` awaitables first).
    fn stop(&self, py: Python<'_>) {
        py.allow_threads(|| self.engine.stop());
    }
}

fn team_dict(py: Python<'_>, out: engine::team::TeamOut) -> PyResult<Bound<'_, PyDict>> {
    let team = PyDict::new(py);
    team.set_item("ok", out.ok)?;
    team.set_item("reward", out.reward)?;
    let stats = out.stats;
    team.set_item("calls", stats.calls)?;
    team.set_item("call_s", stats.call_s)?;
    team.set_item("render_s", stats.render_s)?;
    team.set_item("post_s", stats.post_s)?;
    team.set_item("prompt_tokens", stats.prompt_tokens)?;
    team.set_item("completion_tokens", stats.completion_tokens)?;
    team.set_item("tool_calls", stats.tool_calls)?;
    team.set_item("tool_failures", stats.tool_failures)?;
    team.set_item("tool_s", stats.tool_s)?;
    team.set_item("board_s", stats.board_s)?;
    team.set_item("sandbox_start_s", stats.sandbox_start_s)?;
    let members = PyList::empty(py);
    for mut member in out.agents {
        if member.seq.trained_tokens() == 0 {
            continue;
        }
        let row = member.seq.row();
        let (row_len, width) = (row.input_ids.len(), row.width);
        let member_dict = PyDict::new(py);
        member_dict.set_item("prompt_len", member.seq.spans[0].0)?;
        member_dict.set_item("input_ids", PyArray1::from_vec(py, row.input_ids))?;
        member_dict.set_item("completion_mask", PyArray1::from_vec(py, row.completion_mask))?;
        member_dict.set_item("old_log_probs", PyArray1::from_vec(py, row.old_log_probs))?;
        member_dict.set_item("sampler_ids", PyArray1::from_vec(py, row.sampler_ids).reshape([row_len, width])?)?;
        member_dict.set_item("sampler_log_probs", PyArray1::from_vec(py, row.sampler_log_probs).reshape([row_len, width])?)?;
        if let Some(messages) = member.messages.take() {
            let message_list = PyList::empty(py);
            for (role, content) in messages {
                let message = PyDict::new(py);
                message.set_item("role", role)?;
                message.set_item("content", content)?;
                message_list.append(message)?;
            }
            member_dict.set_item("messages", message_list)?;
        }
        members.append(member_dict)?;
    }
    team.set_item("members", members)?;
    Ok(team)
}

#[pymodule]
fn rollout_engine(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyEngine>()?;
    Ok(())
}
