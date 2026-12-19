//! One team episode: N agents on their own sandbox copies of a task, a shared board, the `rounds` program
//! (run, then `rounds-1` share rounds, then the final round, barrier between rounds), graded per copy, team reward =
//! mean of the copies' grades. The members talk on the board with Legion's `legion-tool` from their sandbox.

use crate::board::{self, Board};
use crate::exec_agent::AgentConn;
use crate::seq::Seq;
use crate::tok::{parse_tool_calls, Call, New};
use crate::vllm::{Client, Reply};
use crate::Shared;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub const SHARE: &str = "Read the board first; if you haven't posted, post a one-line plan. Before you agree with a result, check it another way or say \"not checked\". If a teammate posted a different answer, test it or name the wrong step. Continue until /app/answer.txt holds your final answer, then stop.";
pub const FINAL: &str = "Wrap up now: make sure /app/answer.txt holds just your final answer (the value only), then stop.";
pub const NUDGE: &str = "Continue with a tool call. When you are done, stop.";
const WAIT_NOTE: &str = "All your teammates have finished this round, so nobody will post until the next one. Finish your round.";
const MAX_OUTPUT: usize = 12000;

pub struct Task {
    pub instruction: String,
    /// ustar of tests/, uploaded to /tests for grading
    pub tests_tar: Vec<u8>,
}

pub struct Sandbox {
    pub id: String,
    /// the connection to the sandbox's exec agent
    pub agent: AgentConn,
}

pub struct Agent {
    pub idx: usize,
    pub seq: Seq,
    pub pending: Vec<New>,
    pub started: bool,
    pub used_tokens: usize,
    pub client: Client,
    pub reply: Reply,
    pub sandbox: Sandbox,
    /// a model call failed: the team gets no reward
    pub failed: bool,
    pub rng: u64,
    /// log_completions: the member's messages, (role, content), for the completions logs
    pub messages: Option<Vec<(&'static str, String)>>,
}

/// What a team did, returned with its rows: TRL sees the rows, not the calls and tools behind them.
#[derive(Default)]
pub struct TeamStats {
    pub calls: u64,
    /// seconds in vLLM calls, rendering prompts, and recording replies
    pub call_s: f64,
    pub render_s: f64,
    pub post_s: f64,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub tool_calls: u64,
    pub tool_failures: u64,
    /// seconds per tool call, board commands apart, and per sandbox start
    pub tool_s: Vec<f32>,
    pub board_s: Vec<f32>,
    pub sandbox_start_s: Vec<f32>,
}

struct TeamCtx {
    shared: Arc<Shared>,
    task: Arc<Task>,
    team_id: String,
    running: Vec<AtomicBool>,
    salt: String,
    stats: Mutex<TeamStats>,
}

impl TeamCtx {
    /// The environment of a member's commands, as LegionWorld binds it: the tool manifest baked into the image and
    /// the member's own board socket, the only one mounted in its sandbox (read-only, under /run/legion-boards).
    fn env(&self, idx: usize) -> Vec<String> {
        vec![
            "LEGION_TOOLS_MANIFEST=/opt/legion-tools/manifest.json".into(),
            "MSGBOARD_URL=http://board".into(),
            "MSGBOARD_TOKEN=via-proxy".into(),
            format!("MSGBOARD_SOCKET=/run/legion-boards/{}/agent-{:03}.sock", self.team_id, idx + 1),
        ]
    }

    /// The member's user message: the task, then its Legion text.
    fn user(&self, idx: usize) -> String {
        format!("{}\n\n{}", self.task.instruction, self.shared.legion[idx].replace("{TEAM_ID}", &self.team_id))
    }
}

pub struct TeamOut {
    pub ok: bool,
    pub reward: Option<f64>,
    pub agents: Vec<Agent>,
    pub stats: TeamStats,
}

pub fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E3779B97F4A7C15);
    let mut mixed = *state;
    mixed = (mixed ^ (mixed >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    mixed = (mixed ^ (mixed >> 27)).wrapping_mul(0x94D049BB133111EB);
    mixed ^ (mixed >> 31)
}

/// One team on the task named `task`. `model_version`: the policy version at the team's start, sent as every call's
/// cache salt. Dropping the future drops the team; `Engine::stop` removes its sandboxes.
pub async fn run_team(shared: Arc<Shared>, task: String, model_version: i64) -> TeamOut {
    static TEAMS: AtomicU64 = AtomicU64::new(0);
    let mut seed = crate::now_s().to_bits() ^ TEAMS.fetch_add(1, Relaxed);
    let team_id = format!("{:016x}", splitmix(&mut seed));
    let root = shared.cfg.tasks_root.clone();
    let task = tokio::task::spawn_blocking(move || crate::load_task(&root, &task)).await.expect("load_task");
    let team_size = shared.cfg.agents;
    // The board: one socket per member in the team's dir under boards_dir.
    let board = Arc::new(Board::new(team_size));
    let board_dir = std::path::Path::new(&shared.cfg.boards_dir).join(&team_id);
    let mut servers = Vec::new();
    std::fs::create_dir_all(&board_dir).ok();
    for member in 1..=team_size {
        match board::serve(board.clone(), member, &board_dir.join(format!("agent-{:03}.sock", member))).await {
            Ok(handle) => servers.push(handle),
            Err(error) => eprintln!("board socket: {}", error),
        }
    }
    // Sandboxes: one per agent, created concurrently.
    let docker = &shared.docker;
    let sandboxes: Vec<(Sandbox, f32)> = {
        let names: Vec<String> = (0..team_size).map(|i| format!("rr-{}-{}", &team_id, i + 1)).collect();
        let shared = &shared;
        let (board_dir, team_id) = (&board_dir, &team_id);
        let created = futures::future::join_all(names.iter().enumerate().map(|(i, name)| async move {
            let start = Instant::now();
            // Only the member's own board socket, at Legion's path: the socket is the member's identity, so a box
            // must not reach a teammate's or another team's.
            let socket = format!("agent-{:03}.sock", i + 1);
            let mut binds = vec![format!("{}:/run/legion-boards/{}/{}:ro", board_dir.join(&socket).display(), team_id, socket)];
            // The exec agent's own dir per sandbox (never shared, so a box reaches only its own agent)
            let dir = std::path::Path::new(&shared.cfg.exec_agent_dir).join(name);
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            binds.push(format!("{}:/run/rr-agent", dir.display()));
            let id = docker.create(name, &shared.cfg.image, &["/opt/rr/rr-agent", "/run/rr-agent/sock"], &binds).await?;
            let agent = AgentConn::connect(&dir.join("sock")).await?;
            Ok::<_, String>((Sandbox { id, agent }, start.elapsed().as_secs_f32()))
        }))
        .await;
        created.into_iter().filter_map(|result| result.map_err(|error| eprintln!("sandbox create failed: {}", error)).ok()).collect()
    };
    let (sandboxes, sandbox_start_s): (Vec<Sandbox>, Vec<f32>) = sandboxes.into_iter().unzip();
    let mut ok = sandboxes.len() == team_size && servers.len() == team_size;
    if !ok {
        // some create failed: remove by name whatever did get created (404s are fine)
        let team_id = &team_id;
        futures::future::join_all((0..team_size).map(|i| async move { docker.remove(&format!("rr-{}-{}", team_id, i + 1)).await })).await;
    }
    let ctx = TeamCtx {
        shared: shared.clone(),
        task: Arc::new(task),
        team_id,
        running: (0..team_size).map(|_| AtomicBool::new(false)).collect(),
        salt: format!("v{}", model_version),
        stats: Mutex::new(TeamStats { sandbox_start_s, ..TeamStats::default() }),
    };
    let mut agents: Vec<Agent> = Vec::with_capacity(team_size);
    if ok {
        for (i, sandbox) in sandboxes.into_iter().enumerate() {
            agents.push(Agent {
                idx: i,
                seq: Seq::new(if shared.cfg.num_sampler_logprobs > 0 { shared.cfg.num_sampler_logprobs as usize + 1 } else { 0 }),
                pending: Vec::new(),
                started: false,
                used_tokens: 0,
                client: Client::new(&shared.cfg.vllm_url, if shared.cfg.pin_engines > 0 { Some((shared.engine_round_robin.fetch_add(1, Relaxed) % shared.cfg.pin_engines as u64) as u32) } else { None }),
                reply: Reply::default(),
                sandbox,
                failed: false,
                rng: splitmix(&mut seed),
                messages: shared.cfg.log_completions.then(Vec::new),
            });
        }
        // Program `rounds`: first run, rounds-1 share rounds, the final round. Barrier between rounds; deadline over all.
        let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(shared.cfg.deadline_s);
        let prompts = std::iter::once(None).chain((1..shared.cfg.rounds).map(|_| Some(SHARE))).chain([Some(FINAL)]);
        for prompt in prompts {
            let runs = futures::future::join_all(agents.iter_mut().map(|member| run_member(&ctx, member, prompt)));
            if tokio::time::timeout_at(deadline, runs).await.is_err() {
                break;
            }
        }
        if agents.iter().any(|member| member.failed) {
            ok = false; // a failed model call is infrastructure: no reward
        }
    }
    // Grade each copy (verifier = tests/test.sh in the sandbox), team reward = mean; any ungraded copy: no reward.
    let mut reward = None;
    if ok {
        let mut grades = Vec::with_capacity(team_size);
        for member in agents.iter() {
            grades.push(grade(&ctx, member).await);
        }
        let grades: Option<Vec<f64>> = grades.into_iter().collect();
        ok = grades.is_some();
        reward = grades.filter(|grades| !grades.is_empty()).map(|grades| grades.iter().sum::<f64>() / grades.len() as f64);
    }
    {
        futures::future::join_all(agents.iter().map(|member| docker.remove(&member.sandbox.id))).await;
        for i in 0..team_size {
            std::fs::remove_dir_all(std::path::Path::new(&shared.cfg.exec_agent_dir).join(format!("rr-{}-{}", ctx.team_id, i + 1))).ok();
        }
        for handle in servers {
            handle.abort();
        }
        std::fs::remove_dir_all(&board_dir).ok();
    }
    TeamOut { ok, reward, agents, stats: ctx.stats.into_inner().unwrap() }
}

/// One run of a member: append the run's prompt, loop model call -> tools.
async fn run_member(ctx: &TeamCtx, member: &mut Agent, prompt: Option<&str>) {
    ctx.running[member.idx].store(true, Relaxed);
    if let Some(prompt) = prompt {
        member.pending.push(New::User(prompt.to_string()));
    }
    let wall = Duration::from_secs_f64(ctx.shared.cfg.wall_s);
    // Running out of wall time ends the run like a reply without a tool call; a failed model call fails the team.
    if let Ok(Err(error)) = tokio::time::timeout(wall, turn_loop(ctx, member)).await {
        eprintln!("model call failed: {}", error);
        member.failed = true;
    }
    ctx.running[member.idx].store(false, Relaxed);
}

/// Model call, then tools, until a reply has no tool call (after one nudge), `max_turns`, or a full context.
async fn turn_loop(ctx: &TeamCtx, member: &mut Agent) -> Result<(), String> {
    let cfg = &ctx.shared.cfg;
    let mut turns = 0u32;
    let mut nudged = false;
    loop {
        if turns >= cfg.max_turns || cfg.context.saturating_sub(member.used_tokens) < 256 {
            return Ok(());
        }
        let text = complete(ctx, member).await?;
        turns += 1;
        let calls = match text {
            Some(text) if text.contains("<tool_call>") => parse_tool_calls(&text),
            _ => Vec::new(),
        };
        if calls.is_empty() {
            if !nudged {
                member.pending.push(New::User(NUDGE.to_string()));
                nudged = true;
                continue;
            }
            return Ok(());
        }
        nudged = false;
        for call in calls {
            let start = Instant::now();
            let out = run_tool(ctx, member, &call).await;
            let board = call.name == "bash" && matches!(call.args.get("command"), Some(serde_json::Value::String(command)) if command.contains("legion-tool message_board."));
            let secs = start.elapsed().as_secs_f32();
            let mut stats = ctx.stats.lock().unwrap();
            if board { stats.board_s.push(secs) } else { stats.tool_s.push(secs) }
            member.pending.push(New::Tool(out));
        }
    }
}

/// One model call: build the prompt append-only, check the context, call vLLM, record the reply.
/// Returns the decoded reply text, or None for the empty reply of a full context.
async fn complete(ctx: &TeamCtx, member: &mut Agent) -> Result<Option<String>, String> {
    let shared = &ctx.shared;
    let cfg = &shared.cfg;
    let before = member.seq.tokens.len();
    let render_start = Instant::now();
    if !member.started {
        shared.tokenizer.first_prompt(&shared.team_md, &ctx.user(member.idx), &mut member.seq.tokens);
    } else {
        shared.tokenizer.append_new(&member.pending, &mut member.seq.tokens);
    }
    let render_s = render_start.elapsed().as_secs_f64();
    let prompt_len = member.seq.tokens.len();
    if cfg.context.saturating_sub(prompt_len) < 256 {
        member.seq.tokens.truncate(before); // nothing was sent: the pending messages stay pending
        member.used_tokens = cfg.context;
        return Ok(None);
    }
    if let Some(messages) = member.messages.as_mut() {
        if !member.started {
            messages.push(("system", shared.team_md.clone()));
            messages.push(("user", ctx.user(member.idx)));
        }
        messages.extend(member.pending.iter().map(|msg| match msg {
            New::User(content) => ("user", content.clone()),
            New::Tool(content) => ("tool", content.clone()),
        }));
    }
    member.pending.clear();
    member.started = true;
    let max_tokens = cfg.max_tokens.min(cfg.context - prompt_len);
    let seed = splitmix(&mut member.rng) >> 1;
    let call_start = Instant::now();
    let stop_ids = [shared.tokenizer.im_end, shared.tokenizer.endoftext];
    member.client.complete(cfg, &member.seq.tokens[..prompt_len], max_tokens, seed, &ctx.salt, stop_ids, &mut member.reply).await?;
    let call_s = call_start.elapsed().as_secs_f64();
    let post_start = Instant::now();
    member.seq.push_reply(&member.reply);
    member.used_tokens = prompt_len + member.reply.ids.len();
    if member.reply.ids.last() != Some(&shared.tokenizer.im_end) {
        member.seq.tokens.push(shared.tokenizer.im_end); // closes a cut reply; context for the next turn
    }
    let text = shared.tokenizer.decode(&member.reply.ids);
    if let Some(messages) = member.messages.as_mut() {
        messages.push(("assistant", text.clone()));
    }
    let mut stats = ctx.stats.lock().unwrap();
    stats.calls += 1;
    stats.call_s += call_s;
    stats.render_s += render_s;
    stats.post_s += post_start.elapsed().as_secs_f64();
    stats.prompt_tokens += prompt_len as u64;
    stats.completion_tokens += member.reply.ids.len() as u64;
    Ok(Some(text))
}

fn tool_error(ctx: &TeamCtx, msg: String) -> String {
    ctx.stats.lock().unwrap().tool_failures += 1;
    format!("Error: {}", msg)
}

/// The three tools: bash, read_file and write_file, with LegionWorld's output strings.
async fn run_tool(ctx: &TeamCtx, member: &mut Agent, call: &Call) -> String {
    ctx.stats.lock().unwrap().tool_calls += 1;
    match call.name.as_str() {
        "bash" => {
            let cmd = match call.args.get("command") {
                Some(serde_json::Value::String(command)) => command.clone(),
                Some(_) => return tool_error(ctx, "TypeError: expected string or bytes-like object".into()),
                None => return tool_error(ctx, "KeyError: 'command'".into()),
            };
            if cmd.trim().starts_with("legion-tool message_board.wait")
                && !(0..ctx.running.len()).any(|i| i != member.idx && ctx.running[i].load(Relaxed))
            {
                return format!("exit 0\n{}", WAIT_NOTE);
            }
            let secs = call.args.get("timeout").and_then(|value| value.as_i64()).unwrap_or(ctx.shared.cfg.bash_timeout).min(ctx.shared.cfg.bash_timeout);
            let wrapped = format!("ulimit -v 8388608; timeout -s KILL {} bash -c {}", secs, sh_quote(&cmd));
            let (rc, mut out) = exec(ctx, member, &wrapped, secs as f64 + 30.0).await;
            if rc == 124 || rc == 137 {
                out.push_str(&format!("\n\nCommand timed out after {} seconds", secs));
            }
            format!("exit {}\n{}", rc, last_chars(&out, MAX_OUTPUT))
        }
        "read_file" => match call.args.get("path").and_then(|value| value.as_str()) {
            Some(path) => {
                let (rc, out) = exec(ctx, member, &format!("cat -- '{}'", path), 30.0).await;
                if rc != 0 {
                    tool_error(ctx, "cannot read file".into())
                } else {
                    out.chars().take(MAX_OUTPUT).collect()
                }
            }
            None => tool_error(ctx, "KeyError: 'path'".into()),
        },
        "write_file" => match (call.args.get("path").and_then(|value| value.as_str()), call.args.get("content").and_then(|value| value.as_str())) {
            (Some(path), Some(content)) => {
                let cmd = format!("mkdir -p \"$(dirname '{path}')\" && printf %s '{}' | base64 -d > '{path}'", b64(content.as_bytes()));
                let (rc, _) = exec(ctx, member, &cmd, 30.0).await;
                if rc != 0 {
                    tool_error(ctx, "cannot write file".into())
                } else {
                    format!("Wrote {} characters to {}.", content.chars().count(), path)
                }
            }
            _ => tool_error(ctx, "missing path or content".into()),
        },
        other => tool_error(ctx, format!("unknown tool '{}'.", other)),
    }
}

/// Run a shell command in the agent's sandbox through its exec agent. Returns (exit code, merged output).
async fn exec(ctx: &TeamCtx, member: &mut Agent, cmd: &str, timeout_s: f64) -> (i64, String) {
    let env = ctx.env(member.idx);
    match member.sandbox.agent.exec(cmd, &env, timeout_s, MAX_OUTPUT * 4).await {
        Ok(output) => (if output.timed_out { 137 } else { output.code }, String::from_utf8_lossy(&output.out).into_owned()),
        Err(error) => (1, format!("exec failed: {}", error)),
    }
}

/// Grade one copy: upload tests/, run test.sh, read the reward file (as Harbor's verifier). Through Docker exec, not the
/// exec agent: the policy can kill the agent from bash, and grading must still work then.
async fn grade(ctx: &TeamCtx, member: &Agent) -> Option<f64> {
    let (docker, id) = (&ctx.shared.docker, &member.sandbox.id);
    docker.put_archive(id, "/", &ctx.task.tests_tar).await.map_err(|error| eprintln!("upload tests: {}", error)).ok()?;
    let cmd = "mkdir -p /logs/verifier && rm -f /logs/verifier/reward.txt && bash /tests/test.sh > /logs/verifier/test-stdout.txt 2>&1; cat /logs/verifier/reward.txt";
    let output = docker.exec(id, cmd, &[], 180.0, 4096).await.ok()?;
    String::from_utf8_lossy(&output.out).trim().parse::<f64>().ok()
}

pub fn sh_quote(text: &str) -> String {
    if !text.is_empty() && text.bytes().all(|b| b.is_ascii_alphanumeric() || b"@%+=:,./-_".contains(&b)) {
        return text.to_string();
    }
    format!("'{}'", text.replace('\'', "'\"'\"'"))
}

fn last_chars(text: &str, max_chars: usize) -> &str {
    let count = text.chars().count();
    if count <= max_chars {
        return text;
    }
    let skip = text.char_indices().nth(count - max_chars).map(|(i, _)| i).unwrap_or(0);
    &text[skip..]
}

pub fn b64(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let triple = (chunk[0] as u32) << 16 | (*chunk.get(1).unwrap_or(&0) as u32) << 8 | *chunk.get(2).unwrap_or(&0) as u32;
        encoded.push(ALPHABET[(triple >> 18) as usize & 63] as char);
        encoded.push(ALPHABET[(triple >> 12) as usize & 63] as char);
        encoded.push(if chunk.len() > 1 { ALPHABET[(triple >> 6) as usize & 63] as char } else { '=' });
        encoded.push(if chunk.len() > 2 { ALPHABET[triple as usize & 63] as char } else { '=' });
    }
    encoded
}
