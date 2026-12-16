//! Rust rollout engine for teams of agents. See ../../README.md.
//!
//! One `Engine` per process: a tokio runtime and what every team shares (tokenizer, assets, the Docker client).
//! `team::run_team` is one team: sandboxes, the board, vLLM calls, tools, grading, and the members' token buffers and
//! the team's stats at the end. Admission, grouping, rewards and advantages are TRL's (rust_rollout.py at the example's root).

pub mod board;
pub mod docker;
pub mod exec_agent;
pub mod seq;
pub mod team;
pub mod tok;
pub mod vllm;

use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use team::Task;

pub struct Cfg {
    pub vllm_url: String,
    pub model: String,
    pub tokenizer: String,
    pub tasks_root: String,
    pub assets: String,
    pub agents: usize,
    pub rounds: usize,
    pub max_turns: u32,
    pub max_tokens: usize,
    pub context: usize,
    /// top log-probs per sampled token, for score centering (TRL's `num_sampler_logprobs`; 0: none)
    pub num_sampler_logprobs: u32,
    pub thinking: bool,
    pub pin_engines: u32,
    pub deadline_s: f64,
    pub wall_s: f64,
    pub bash_timeout: i64,
    /// dockerd's socket (`unix://...`) and the sandbox image (with rr-agent at /opt/rr/rr-agent): required
    pub docker_host: String,
    pub image: String,
    /// host dir of the boards' sockets (<team>/agent-00N.sock); each sandbox gets only its member's socket, read-only,
    /// at /run/legion-boards/<team>/agent-00N.sock
    pub boards_dir: String,
    /// host dir of the exec agents' sockets: each sandbox gets its own dir here, bind-mounted at /run/rr-agent
    pub exec_agent_dir: String,
    pub threads: usize,
    /// return every member's messages with the team (the trainer's `log_completions`)
    pub log_completions: bool,
}

impl Default for Cfg {
    fn default() -> Cfg {
        Cfg {
            vllm_url: "http://127.0.0.1:8000".into(),
            model: String::new(),
            tokenizer: String::new(),
            tasks_root: String::new(),
            assets: String::new(),
            agents: 4,
            rounds: 4,
            max_turns: 30,
            max_tokens: 12288,
            context: 32768,
            num_sampler_logprobs: 0,
            thinking: false,
            pin_engines: 0,
            deadline_s: 3600.0,
            wall_s: 3300.0,
            bash_timeout: 30,
            docker_host: String::new(),
            image: "rust-rollout-sandbox".into(),
            boards_dir: format!("/tmp/rr-boards-{}", std::env::var("USER").unwrap_or_default()),
            exec_agent_dir: String::new(),
            threads: 4,
            log_completions: false,
        }
    }
}

pub struct Shared {
    pub cfg: Cfg,
    pub tokenizer: tok::Tok,
    pub team_md: String,
    pub legion: Vec<String>,
    pub docker: docker::Docker,
    pub engine_round_robin: AtomicU64,
}

pub fn now_s() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64()
}

pub struct Engine {
    pub shared: Arc<Shared>,
    /// Leaked once per process: pyo3-async-runtimes runs `run_team` futures on it and needs it 'static.
    pub runtime: &'static tokio::runtime::Runtime,
}

pub fn load_task(root: &str, name: &str) -> Task {
    let dir = format!("{}/tasks/{}", root, name);
    let instruction = std::fs::read_to_string(format!("{}/instruction.md", dir)).expect("instruction.md");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(format!("{}/tests", dir)).expect("tests/").flatten() {
        if entry.path().is_file() {
            files.push((format!("tests/{}", entry.file_name().to_string_lossy()), std::fs::read(entry.path()).unwrap(), 0o755));
        }
    }
    Task { instruction, tests_tar: docker::tar(&files) }
}

impl Engine {
    /// Load the shared assets, start the runtime and remove the sandboxes of engines whose process is gone.
    pub fn new(cfg: Cfg) -> Engine {
        let tokenizer = tok::Tok::load(&cfg.tokenizer, cfg.thinking);
        let team_md = std::fs::read_to_string(format!("{}/team.md", cfg.assets)).expect("team.md");
        let legion = (1..=cfg.agents).map(|i| std::fs::read_to_string(format!("{}/legion_agent{}.txt", cfg.assets, i)).expect("legion text")).collect();
        assert!(!cfg.docker_host.is_empty() && !cfg.exec_agent_dir.is_empty(), "docker_host and exec_agent_dir are required");
        let docker = docker::Docker::new(&cfg.docker_host);
        std::fs::create_dir_all(&cfg.boards_dir).expect("boards_dir");
        std::fs::create_dir_all(&cfg.exec_agent_dir).expect("exec_agent_dir");
        let runtime: &'static _ = Box::leak(Box::new(
            tokio::runtime::Builder::new_multi_thread().worker_threads(cfg.threads).enable_all().thread_name("rollout").build().unwrap(),
        ));
        let shared = Arc::new(Shared { cfg, tokenizer, team_md, legion, docker, engine_round_robin: AtomicU64::new(0) });
        let removed = runtime.block_on(shared.docker.remove_orphans());
        if removed > 0 {
            eprintln!("removed {} sandboxes left by an engine that is gone", removed);
        }
        Engine { shared, runtime }
    }

    /// Remove every sandbox this engine made. Running teams end when their futures are dropped (cancelled).
    pub fn stop(&self) {
        self.runtime.block_on(self.shared.docker.remove_all());
    }
}
