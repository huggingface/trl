//! A team's message board, served the way LegionWorld serves it: Legion's msgboard HTTP API on one unix socket per
//! member, with Legion's rule proxy folded in. The member is whoever owns the socket (no tokens), the rules are
//! max_len 4000, min_post_gap 1 s and max_posts 40, and only the routes the in-sandbox
//! `legion-tool message_board.post|read|wait` uses are answered: `GET /v1/channels?name=`, `GET /v1/me`,
//! `GET /v1/channels/1/messages` (with long-poll), `GET /v1/activity` (with long-poll), `POST /v1/channels/1/messages`.
//! Replies follow msgboard's JSON (field order included, since the CLI prints what it parsed). One channel,
//! "general"; principal 1 is the operator, 2.. the agents, so a message's id is also its seq.

use std::fmt::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Request, Response};
use hyper_util::rt::TokioIo;
use tokio::net::UnixListener;
use tokio::sync::Notify;

const MAX_LEN: usize = 4000;
const MIN_POST_GAP_S: f64 = 1.0;
const MAX_POSTS: u32 = 40;
const GROUPS: [(&str, &[&str]); 5] =
    [("all", &["user", "agent", "system"]), ("agents", &["agent", "system"]), ("humans", &["user"]), ("people", &["user"]), ("everyone", &["user", "agent", "system"])];

struct Msg {
    sender: usize, // principal index: 0 operator, k agent k
    body: String,
    reply_to: Option<usize>,
    thread_id: Option<usize>,
    request_id: String,
    created_at: f64,
    mentions: Vec<(usize, String)>, // (principal index, text as written), in principal order
}

#[derive(Default)]
struct State {
    messages: Vec<Msg>,
    posts: Vec<u32>,
    last_post: Vec<Option<f64>>,
}

pub struct Board {
    agents: usize,
    state: Mutex<State>,
    posted: Notify,
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs_f64()
}

fn name(principal: usize) -> String {
    if principal == 0 { "operator".into() } else { format!("agent-{:03}", principal) }
}

fn kind(principal: usize) -> &'static str {
    if principal == 0 { "user" } else { "agent" }
}

fn json_string(text: &str) -> String {
    serde_json::to_string(text).unwrap()
}

fn json_option(value: Option<usize>) -> String {
    value.map_or("null".into(), |value| value.to_string())
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// msgboard's _record_mentions: `@name` of a teammate (longest name wins, ends at a word boundary), then @all,
/// @agents, ... fill in the channel's members of those kinds. The sender is never mentioned.
fn mentions(agents: usize, sender: usize, body: &str) -> Vec<(usize, String)> {
    let chars: Vec<char> = body.chars().collect();
    let lower: Vec<char> = chars.iter().map(|c| c.to_lowercase().next().unwrap()).collect();
    let mut candidates: Vec<(Vec<char>, usize)> = Vec::new();
    for principal in 0..=agents {
        let principal_name = name(principal);
        candidates.push((principal_name.chars().collect(), principal));
        if principal_name.contains('-') {
            candidates.push((principal_name.replace('-', " ").chars().collect(), principal));
        }
    }
    candidates.sort_by_key(|candidate| std::cmp::Reverse(candidate.0.len()));
    let mut found: Vec<(usize, String)> = Vec::new();
    let mut groups: Vec<&str> = Vec::new();
    for i in 0..chars.len() {
        if chars[i] != '@' || (i > 0 && (chars[i - 1].is_alphanumeric() || "@/_".contains(chars[i - 1]))) {
            continue;
        }
        let mut best = None;
        for (candidate, principal) in &candidates {
            if best.is_some_and(|best_len| candidate.len() < best_len) {
                break;
            }
            let end = i + 1 + candidate.len();
            if end <= chars.len() && lower[i + 1..end] == candidate[..] && (end == chars.len() || !is_word_char(chars[end])) {
                best = Some(candidate.len());
                if !found.iter().any(|mention| mention.0 == *principal) {
                    found.push((*principal, chars[i + 1..end].iter().collect()));
                }
            }
        }
        // GROUP_RE: the first alternative that matches, not followed by a word character or '-'
        for (group, _) in GROUPS {
            let end = i + 1 + group.len();
            if end <= chars.len() && lower[i + 1..end].iter().copied().eq(group.chars()) && (end == chars.len() || !(is_word_char(chars[end]) || chars[end] == '-')) {
                if !groups.contains(&group) {
                    groups.push(group);
                }
                break;
            }
        }
    }
    let mut out: Vec<(usize, String)> = found.into_iter().filter(|mention| mention.0 != sender).collect();
    if !groups.is_empty() {
        // the group with the most kinds names a kind (msgboard's tie order is a set's)
        let mut by_len: Vec<(&str, &[&str])> = GROUPS.iter().copied().filter(|(group, _)| groups.contains(group)).collect();
        by_len.sort_by_key(|(_, kinds)| kinds.len());
        for principal in 0..=agents {
            if principal == sender || out.iter().any(|mention| mention.0 == principal) {
                continue;
            }
            if let Some((group, _)) = by_len.iter().rev().find(|(_, kinds)| kinds.contains(&kind(principal))) {
                out.push((principal, group.to_string()));
            }
        }
    }
    out.sort_by_key(|mention| mention.0);
    out
}

impl Board {
    pub fn new(agents: usize) -> Board {
        let state = State { posts: vec![0; agents + 1], last_post: vec![None; agents + 1], ..Default::default() };
        Board { agents, state: Mutex::new(state), posted: Notify::new() }
    }

    fn principal(principal: usize, out: &mut String, role: bool) {
        write!(out, "{{\"id\": {}, \"external_id\": {}, \"identity_type\": \"{}\", \"display_name\": {}, \"avatar\": null, \"pattern\": null", principal + 1, json_string(&name(principal)), kind(principal), json_string(&name(principal))).unwrap();
        if role {
            out.push_str(", \"role\": \"member\"");
        }
        out.push('}');
    }

    /// msgboard's _message_json + thread summary (`replies`, in history reads) + mentions + reactions.
    fn message(state: &State, me: usize, i: usize, replies: bool, out: &mut String) {
        let msg = &state.messages[i];
        write!(out, "{{\"id\": {}, \"channel_id\": 1, \"seq\": {}, \"sender\": ", i + 1, i + 1).unwrap();
        Self::principal(msg.sender, out, true);
        write!(out, ", \"body\": {}, \"reply_to\": {}, \"thread_id\": {}, \"attachments\": [], \"request_id\": {}, \"created_at\": {}, \"edited_at\": null, \"history\": false, \"imported_from\": null",
            json_string(&msg.body), json_option(msg.reply_to), json_option(msg.thread_id), json_string(&msg.request_id), serde_json::to_string(&msg.created_at).unwrap()).unwrap();
        let id = i + 1;
        let thread: Vec<usize> = (0..state.messages.len()).filter(|&j| state.messages[j].thread_id == Some(id)).collect();
        if replies && msg.thread_id.is_none() && !thread.is_empty() {
            let last_at = thread.iter().map(|&j| state.messages[j].created_at).fold(f64::MIN, f64::max);
            // participants: the repliers, latest first; for_me_unread: replies for me (nothing is ever marked read)
            let mut people: Vec<usize> = Vec::new();
            for &j in thread.iter().rev() {
                if !people.contains(&state.messages[j].sender) {
                    people.push(state.messages[j].sender);
                }
            }
            let mine = Self::my_threads(state, me);
            let for_me = thread.iter().filter(|&&j| state.messages[j].sender != me && (state.messages[j].mentions.iter().any(|mention| mention.0 == me) || mine.contains(&id))).count();
            write!(out, ", \"replies\": {{\"count\": {}, \"last_at\": {}, \"participants\": [", thread.len(), serde_json::to_string(&last_at).unwrap()).unwrap();
            for (idx, &participant) in people.iter().take(5).enumerate() {
                if idx > 0 {
                    out.push_str(", ");
                }
                write!(out, "{{\"id\": {}, \"external_id\": {}, \"display_name\": {}, \"identity_type\": \"{}\", \"avatar\": null, \"pattern\": null, \"role\": \"member\"}}", participant + 1, json_string(&name(participant)), json_string(&name(participant)), kind(participant)).unwrap();
            }
            write!(out, "], \"for_me_unread\": {}}}", for_me).unwrap();
        }
        out.push_str(", \"mentions\": [");
        for (idx, (principal, text)) in msg.mentions.iter().enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            write!(out, "{{\"id\": {}, \"external_id\": {}, \"display_name\": {}, \"identity_type\": \"{}\", \"hf_username\": null, \"as\": {}}}", principal + 1, json_string(&name(*principal)), json_string(&name(*principal)), kind(*principal), json_string(text)).unwrap();
        }
        out.push_str("], \"reactions\": []");
    }

    /// MY_THREADS: my top-level posts and the threads I replied in
    fn my_threads(state: &State, me: usize) -> Vec<usize> {
        state.messages.iter().enumerate().filter(|(_, msg)| msg.sender == me).map(|(i, msg)| msg.thread_id.unwrap_or(i + 1)).collect()
    }

    /// `GET /v1/channels/1/messages`: messages with seq > after, oldest first.
    fn page(&self, me: usize, after: usize, limit: usize) -> (String, bool) {
        let state = self.state.lock().unwrap();
        let rows: Vec<usize> = (after.min(state.messages.len())..state.messages.len()).take(limit + 1).collect();
        let mut out = String::from("{\"messages\": [");
        for (idx, &i) in rows.iter().take(limit).enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            Self::message(&state, me, i, true, &mut out);
            out.push('}');
        }
        let shown = rows.len().min(limit);
        let cursor = if shown > 0 { rows[shown - 1] + 1 } else { after };
        write!(out, "], \"next_cursor\": {}, \"has_more\": {}}}", cursor, rows.len() > limit).unwrap();
        (out, shown > 0)
    }

    /// `GET /v1/activity` with `channels=joined`: everyone else's messages; newest first without a cursor.
    fn activity(&self, me: usize, after: Option<usize>, limit: usize) -> (String, bool, usize) {
        let state = self.state.lock().unwrap();
        let through = state.messages.len();
        let others = |i: &usize| state.messages[*i].sender != me;
        let rows: Vec<usize> = match after {
            None => (0..through).rev().filter(others).take(limit + 1).collect(),
            Some(after) => (after.min(through)..through).filter(others).take(limit + 1).collect(),
        };
        let has_more = rows.len() > limit;
        let mine = Self::my_threads(&state, me);
        let mut out = String::from("{\"messages\": [");
        for (idx, &i) in rows.iter().take(limit).enumerate() {
            if idx > 0 {
                out.push_str(", ");
            }
            Self::message(&state, me, i, false, &mut out);
            let msg = &state.messages[i];
            let reason = if msg.mentions.iter().any(|mention| mention.0 == me) { "mention" } else if msg.thread_id.is_some_and(|thread| mine.contains(&thread)) { "reply" } else { "channel" };
            write!(out, ", \"channel\": {{\"id\": 1, \"name\": \"general\", \"kind\": \"public\"}}, \"reason\": \"{}\", \"unread\": true}}", reason).unwrap();
        }
        let cursor = match after {
            None => through,
            Some(_) if has_more => rows[limit - 1] + 1,
            Some(after) => after.max(through),
        };
        write!(out, "], \"next_cursor\": {}, \"has_more\": {}}}", cursor, has_more).unwrap();
        (out, rows.len().min(limit) > 0, cursor)
    }

    /// The rule proxy's checks, then msgboard's post. Returns (status, JSON body).
    fn post(&self, me: usize, body: &[u8], request_id: &str) -> (u16, String) {
        let refused = |reason: String| (403, format!("{{\"error\": {{\"code\": \"refused\", \"message\": {}}}}}", json_string(&format!("refused: {}", reason))));
        let invalid = |reason: &str| (400, format!("{{\"error\": {{\"code\": \"invalid_request\", \"message\": {}}}}}", json_string(reason)));
        let Ok(serde_json::Value::Object(fields)) = serde_json::from_slice::<serde_json::Value>(if body.is_empty() { b"{}" } else { body }) else {
            return (400, String::new());
        };
        let mut state = self.state.lock().unwrap();
        let posted_at = now();
        // legion.comms.tools check_content, check_rate
        let text = fields.get("body").and_then(|body| body.as_str()).unwrap_or("");
        if crate::tok::py_strip(text).is_empty() {
            return refused("text is empty".into());
        }
        let char_count = text.chars().count();
        if char_count > MAX_LEN {
            return refused(format!("text is {} chars; max_len is {}. Shorten it and post again.", char_count, MAX_LEN));
        }
        if state.posts[me] >= MAX_POSTS {
            return refused(format!("you have used all {} posts (max_posts)", MAX_POSTS));
        }
        if let Some(last) = state.last_post[me] {
            if posted_at - last < MIN_POST_GAP_S {
                return refused(format!("wait {} s (min_post_gap 1s between your posts)", ((MIN_POST_GAP_S - (posted_at - last)).ceil() as i64).max(1)));
            }
        }
        // msgboard: an Idempotency-Key it has seen from this sender replays the message
        if let Some(i) = state.messages.iter().position(|msg| msg.sender == me && msg.request_id == request_id) {
            let mut out = String::new();
            Self::message(&state, me, i, false, &mut out);
            out.push('}');
            return (200, out);
        }
        let mut unknown: Vec<&String> = fields.keys().filter(|key| !["body", "reply_to", "attachments"].contains(&key.as_str())).collect();
        if !unknown.is_empty() {
            unknown.sort();
            return invalid(&format!("unknown fields: [{}]", unknown.iter().map(|key| format!("'{}'", key)).collect::<Vec<_>>().join(", ")));
        }
        let reply_to = match fields.get("reply_to") {
            None | Some(serde_json::Value::Null) => None,
            Some(value) => match value.as_u64() {
                Some(id) => Some(id as usize),
                None => return invalid("reply_to must be a message id"),
            },
        };
        let thread_id = match reply_to {
            None => None,
            Some(id) if id >= 1 && id <= state.messages.len() => Some(state.messages[id - 1].thread_id.unwrap_or(id)),
            Some(_) => return invalid("reply_to must reference a message in the same channel"),
        };
        let mentions = mentions(self.agents, me, text);
        state.messages.push(Msg { sender: me, body: text.to_string(), reply_to, thread_id, request_id: request_id.to_string(), created_at: posted_at, mentions });
        state.posts[me] += 1;
        state.last_post[me] = Some(posted_at);
        let mut out = String::new();
        Self::message(&state, me, state.messages.len() - 1, false, &mut out);
        out.push('}');
        drop(state);
        self.posted.notify_waiters();
        (201, out)
    }

    /// One request from member `me` (1-based). Returns (status, JSON body); 403 with no body for routes the rule
    /// proxy does not open, as Legion's proxy answers.
    async fn handle(&self, me: usize, method: &str, target: &str, idempotency_key: &str, body: &[u8]) -> (u16, String) {
        let (path, query) = target.split_once('?').unwrap_or((target, ""));
        let param = |name: &str| form_urlencoded::parse(query.as_bytes()).find(|(key, _)| key == name).map(|(_, value)| value.into_owned());
        let num_param = |name: &str, default: f64| param(name).and_then(|value| value.parse::<f64>().ok()).unwrap_or(default);
        match (method, path) {
            ("GET", "/v1/channels") => match param("name") {
                Some(name) if name != "general" => (200, "{\"channels\": []}".into()),
                _ => (200, "{\"channels\": [{\"id\": 1, \"name\": \"general\", \"kind\": \"public\"}]}".into()),
            },
            ("GET", "/v1/me") => {
                let mut out = String::new();
                Self::principal(me, &mut out, true);
                (200, out)
            }
            ("GET", "/v1/channels/1/messages") => {
                let (after, limit, wait) = (num_param("after", 0.0) as usize, num_param("limit", 100.0) as usize, num_param("wait", 0.0));
                let notified = self.posted.notified();
                tokio::pin!(notified);
                notified.as_mut().enable(); // before the read, so a post in between is not missed
                let (page, has_rows) = self.page(me, after, limit);
                if has_rows || wait <= 0.0 {
                    return (200, page);
                }
                let _ = tokio::time::timeout(Duration::from_secs_f64(wait), notified).await;
                (200, self.page(me, after, limit).0)
            }
            ("GET", "/v1/activity") => {
                let (mut after, limit, wait) = (param("after").and_then(|value| value.parse::<usize>().ok()), num_param("limit", 50.0) as usize, num_param("wait", 0.0));
                if wait > 0.0 && after.is_none() {
                    return (400, "{\"error\": {\"code\": \"invalid_request\", \"message\": \"wait needs a cursor: pass `after` (start from the next_cursor of a plain read)\"}}".into());
                }
                let deadline = tokio::time::Instant::now() + Duration::from_secs_f64(wait);
                loop {
                    let notified = self.posted.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    let (page, has_rows, cursor) = self.activity(me, after, limit);
                    if has_rows || tokio::time::Instant::now() >= deadline {
                        return (200, page);
                    }
                    if tokio::time::timeout_at(deadline, notified).await.is_ok() {
                        // let a burst of posts land, as msgboard does (1.5 s x 0.75..1.25)
                        let coalesce = Duration::from_secs_f64(1.5 * (0.75 + (now().fract() * 1e6).fract() / 2.0));
                        tokio::time::sleep_until(deadline.min(tokio::time::Instant::now() + coalesce)).await;
                    }
                    after = Some(cursor);
                }
            }
            ("POST", "/v1/channels/1/messages") => self.post(me, body, idempotency_key),
            _ => (403, String::new()),
        }
    }
}

/// Serve member `me`'s socket at `path` until the task is aborted (the team's end). HTTP/1.1 keep-alive via hyper.
pub async fn serve(board: Arc<Board>, me: usize, path: &Path) -> std::io::Result<tokio::task::JoinHandle<()>> {
    let _ = std::fs::remove_file(path);
    let listener = UnixListener::bind(path)?;
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o666))?;
    Ok(tokio::spawn(async move {
        let mut connections = tokio::task::JoinSet::new();
        while let Ok((stream, _)) = listener.accept().await {
            let board = board.clone();
            let service = service_fn(move |req: Request<Incoming>| {
                let board = board.clone();
                async move {
                    let target = req.uri().path_and_query().map(|path_query| path_query.as_str().to_string()).unwrap_or_default();
                    let method = req.method().as_str().to_string();
                    let idempotency_key = req.headers().get("idempotency-key").and_then(|value| value.to_str().ok()).unwrap_or("").to_string();
                    let body = req.into_body().collect().await?.to_bytes();
                    let (status, out) = board.handle(me, &method, &target, &idempotency_key, &body).await;
                    let mut resp = Response::builder().status(status);
                    if !out.is_empty() {
                        resp = resp.header("content-type", "application/json");
                    }
                    Ok::<_, hyper::Error>(resp.body(Full::new(Bytes::from(out))).unwrap())
                }
            });
            connections.spawn(http1::Builder::new().serve_connection(TokioIo::new(stream), service));
        }
    }))
}
