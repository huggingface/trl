//! rr-agent: the exec agent of one sandbox. The container runs it under docker's init (`Init: true`) in place of
//! `sleep infinity`. It serves HTTP/1.1 on a unix socket in a host directory bind-mounted into this sandbox only, and
//! runs each command as `bash -c <cmd>`, as a Docker exec did, but without dockerd → containerd → shim → `runc exec`
//! per tool call: one fork+exec in the sandbox, nothing on the host.
//!
//! One route: `POST /exec` with `{"cmd": str, "timeout_s": float, "cap": int, "env": {name: value}}` returns
//! `{"code": int, "output": str}`. `code` is the exit code (128 + signal if killed) or -1 if the call timed out;
//! `output` is the last `cap` bytes, decoded as UTF-8 with invalid bytes replaced (as the engine decodes a Docker
//! exec's output). A request the agent can't run gets a 400 or 500 with the reason as text.
//!
//! As with Docker exec: stdin is /dev/null; the environment is the container's plus the request's; the working
//! directory is the container's; stdout and stderr share one pipe; the call ends when that pipe closes (a background
//! process that keeps it open holds the call at most 2 s past bash's exit). On timeout the command's whole process
//! group is killed.

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::convert::Infallible;
use std::io::Read;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;
use tokio::net::UnixListener;

/// How long a call waits for the output pipe to close once bash has exited, as containerd does for a Docker exec
const PIPE_CLOSE_GRACE: Duration = Duration::from_secs(2);

#[derive(Deserialize)]
struct ExecRequest {
    cmd: String,
    timeout_s: f64,
    cap: usize,
    env: HashMap<String, String>,
}

#[derive(Serialize)]
struct ExecReply {
    code: i64,
    output: String,
}

fn main() {
    let socket_path = std::env::args().nth(1).expect("usage: rr-agent <socket path>");
    unsafe { libc::umask(0) }; // a Docker exec starts with umask 0000 (the container's command gets 0022)
    let _ = std::fs::remove_file(&socket_path);
    let runtime = tokio::runtime::Builder::new_current_thread().enable_io().build().expect("tokio runtime");
    runtime.block_on(async {
        let listener = UnixListener::bind(&socket_path).expect("bind");
        loop {
            let Ok((stream, _)) = listener.accept().await else { continue };
            // the engine keeps one keep-alive connection per sandbox; calls on it are sequential
            tokio::spawn(http1::Builder::new().serve_connection(TokioIo::new(stream), service_fn(handle)));
        }
    });
}

async fn handle(request: Request<Incoming>) -> Result<Response<Full<Bytes>>, Infallible> {
    let text_response = |status: StatusCode, text: String| Response::builder().status(status).body(Full::new(Bytes::from(text))).unwrap();
    if request.method() != Method::POST || request.uri().path() != "/exec" {
        return Ok(text_response(StatusCode::NOT_FOUND, "rr-agent: only POST /exec".into()));
    }
    let body = match request.into_body().collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(error) => return Ok(text_response(StatusCode::BAD_REQUEST, format!("rr-agent: reading the request: {}", error))),
    };
    let exec_request: ExecRequest = match serde_json::from_slice(&body) {
        Ok(parsed) => parsed,
        Err(error) => return Ok(text_response(StatusCode::BAD_REQUEST, format!("rr-agent: malformed request: {}", error))),
    };
    let ran = tokio::task::spawn_blocking(move || run(&exec_request)).await.expect("exec thread panicked");
    Ok(match ran {
        Ok((code, output)) => {
            let reply = ExecReply { code, output: String::from_utf8_lossy(&output).into_owned() };
            let json = serde_json::to_vec(&reply).unwrap();
            Response::builder().header("content-type", "application/json").body(Full::new(Bytes::from(json))).unwrap()
        }
        Err(error) => text_response(StatusCode::INTERNAL_SERVER_ERROR, format!("rr-agent: {}", error)),
    })
}

/// Run one command; returns (exit code or -1 on timeout, the last `cap` bytes of its output)
fn run(request: &ExecRequest) -> std::io::Result<(i64, Vec<u8>)> {
    let (mut pipe_reader, pipe_writer) = std::io::pipe()?;
    let mut command = Command::new("bash");
    command.arg("-c").arg(&request.cmd).envs(&request.env);
    command.stdin(Stdio::null()).stdout(pipe_writer.try_clone()?).stderr(pipe_writer).process_group(0);
    let mut child = command.spawn()?;
    drop(command); // our copies of the write end: the pipe now closes when the command's processes close it
    // The reader keeps the last `cap` bytes in `output`, shared so a timed-out call still returns what was read
    let output = Arc::new(Mutex::new(VecDeque::new()));
    let (pipe_closed_tx, pipe_closed) = mpsc::channel();
    let reader_output = output.clone();
    let cap = request.cap;
    std::thread::spawn(move || {
        let mut buffer = vec![0u8; 64 * 1024];
        while let Ok(read @ 1..) = pipe_reader.read(&mut buffer) {
            let mut kept = reader_output.lock().unwrap();
            kept.extend(&buffer[..read]);
            let excess = kept.len().saturating_sub(cap);
            kept.drain(..excess);
        }
        let _ = pipe_closed_tx.send(());
    });
    let pid = child.id() as i32;
    let (exited_tx, exited) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = exited_tx.send(child.wait());
    });
    let code = match exited.recv_timeout(Duration::from_secs_f64(request.timeout_s)) {
        Ok(status) => {
            let status = status?;
            // As Docker exec (containerd) does: once bash exits, wait a little for the output pipe to close. A
            // background process still holding it is left running, and what it writes later is not returned.
            let _ = pipe_closed.recv_timeout(PIPE_CLOSE_GRACE);
            status.code().map(i64::from).unwrap_or_else(|| 128 + status.signal().unwrap_or(0) as i64)
        }
        Err(_) => {
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            let _ = exited.recv();
            let _ = pipe_closed.recv_timeout(Duration::from_secs(1));
            -1
        }
    };
    let output = Vec::from(std::mem::take(&mut *output.lock().unwrap()));
    Ok((code, output))
}
