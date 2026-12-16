//! Client of `rr-agent` (crates/agent), the exec agent inside each sandbox: HTTP/1.1 over the sandbox's agent socket,
//! one keep-alive connection per sandbox, one `POST /exec` per command (request and reply in crates/agent/src/main.rs).
//! A tool call costs one fork in the sandbox instead of dockerd → containerd → shim → `runc exec`.

use crate::docker::ExecOut;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1::{self, SendRequest};
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio::net::UnixStream;

/// How long `connect` waits for the agent to listen after its container starts (it binds within milliseconds)
const STARTUP_DEADLINE: Duration = Duration::from_secs(10);
/// How often `connect` retries while the agent isn't listening yet
const CONNECT_RETRY_INTERVAL: Duration = Duration::from_millis(10);
/// The agent enforces each call's timeout; a call with no reply this long after it is treated as a hung agent
const HUNG_AGENT_GRACE_S: f64 = 10.0;

pub struct AgentConn {
    pub socket: PathBuf,
    sender: Option<SendRequest<Full<Bytes>>>,
}

#[derive(Deserialize)]
struct ExecReply {
    code: i64,
    output: String,
}

async fn open(socket: &Path) -> Result<SendRequest<Full<Bytes>>, String> {
    let stream = UnixStream::connect(socket).await.map_err(|error| error.to_string())?;
    let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.map_err(|error| error.to_string())?;
    tokio::spawn(connection);
    Ok(sender)
}

impl AgentConn {
    /// Connect to the agent of a container that just started, retrying until it listens or `STARTUP_DEADLINE` passes.
    pub async fn connect(socket: &Path) -> Result<AgentConn, String> {
        let deadline = Instant::now() + STARTUP_DEADLINE;
        loop {
            match open(socket).await {
                Ok(sender) => return Ok(AgentConn { socket: socket.to_path_buf(), sender: Some(sender) }),
                Err(error) if Instant::now() >= deadline => {
                    return Err(format!(
                        "exec agent: nothing listening on {} {:?} after the container started (last error: {})",
                        socket.display(),
                        STARTUP_DEADLINE,
                        error
                    ))
                }
                Err(_) => tokio::time::sleep(CONNECT_RETRY_INTERVAL).await,
            }
        }
    }

    /// Run `cmd` as `bash -c` in the sandbox, as `Docker::exec` does: the agent kills the command's process group at
    /// `timeout_s` and returns the last `max_output` bytes. `env` holds `NAME=value` strings. Any transport error fails
    /// the call and drops the connection; the next call reconnects once.
    pub async fn exec(&mut self, cmd: &str, env: &[String], timeout_s: f64, max_output: usize) -> Result<ExecOut, String> {
        let env: serde_json::Map<String, serde_json::Value> =
            env.iter().filter_map(|pair| pair.split_once('=')).map(|(name, value)| (name.to_string(), value.into())).collect();
        let body = serde_json::json!({"cmd": cmd, "timeout_s": timeout_s, "cap": max_output, "env": env});
        let request = Request::post("/exec")
            .header("host", "rr-agent")
            .header("content-type", "application/json")
            .body(Full::new(Bytes::from(serde_json::to_vec(&body).unwrap())))
            .unwrap();
        let mut sender = match self.sender.take() {
            Some(sender) => sender,
            None => open(&self.socket).await.map_err(|error| format!("exec agent {}: {}", self.socket.display(), error))?,
        };
        let call = async {
            let response = sender.send_request(request).await?;
            let status = response.status();
            let body = response.into_body().collect().await?.to_bytes();
            Ok::<_, hyper::Error>((status, body))
        };
        let (status, body) = match tokio::time::timeout(Duration::from_secs_f64(timeout_s + HUNG_AGENT_GRACE_S), call).await {
            Ok(Ok(reply)) => reply,
            Ok(Err(error)) => return Err(format!("exec agent: {}", error)),
            Err(_) => return Err(format!("exec agent: no reply {} s past the call's timeout", HUNG_AGENT_GRACE_S)),
        };
        if !status.is_success() {
            return Err(format!("exec agent: {} {}", status, String::from_utf8_lossy(&body)));
        }
        self.sender = Some(sender);
        let reply: ExecReply = serde_json::from_slice(&body).map_err(|error| format!("exec agent: bad reply: {}", error))?;
        Ok(ExecOut { code: reply.code, out: reply.output.into_bytes(), timed_out: reply.code == -1 })
    }
}
