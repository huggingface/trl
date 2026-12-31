//! Docker Engine API over the daemon's unix socket: create/start/remove a sandbox, exec a command, upload a tar.
//! No CLI, no compose, no fork on our side. Keep-alive connections are pooled for the small JSON calls; an exec's
//! output stream takes its own connection (the daemon closes it at the end of the exec).

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1::{self, SendRequest};
use hyper::Request;
use hyper_util::rt::TokioIo;
use std::sync::Mutex;
use tokio::net::UnixStream;

type Conn = SendRequest<Full<Bytes>>;

pub struct Docker {
    socket: String,
    pool: Mutex<Vec<Conn>>,
    /// value of the `rust-rollout` label on this engine's sandboxes, so `remove_all` finds exactly them
    label: String,
}

pub struct ExecOut {
    pub code: i64,
    /// stdout and stderr interleaved, as `docker exec` shows them
    pub out: Vec<u8>,
    pub timed_out: bool,
}

const API: &str = "/v1.43";

impl Docker {
    pub fn new(docker_host: &str) -> Docker {
        let label = format!("{}-{}", std::process::id(), crate::now_s());
        Docker { socket: docker_host.trim_start_matches("unix://").to_string(), pool: Mutex::new(Vec::new()), label }
    }

    async fn connect(&self) -> Result<Conn, String> {
        let stream = UnixStream::connect(&self.socket).await.map_err(|e| e.to_string())?;
        let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.map_err(|e| e.to_string())?;
        tokio::spawn(connection);
        Ok(sender)
    }

    fn request(method: &str, path: &str, content_type: &str, body: Bytes) -> Request<Full<Bytes>> {
        Request::builder().method(method).uri(format!("{}{}", API, path)).header("host", "docker").header("content-type", content_type).body(Full::new(body)).unwrap()
    }

    /// One small request/response on a pooled keep-alive connection; returns (status, body).
    async fn call(&self, method: &str, path: &str, body: &[u8], content_type: &str) -> Result<(u16, Vec<u8>), String> {
        let body = Bytes::copy_from_slice(body);
        for attempt in 0..2 {
            // a pooled connection the daemon has closed fails at once: retry once on a fresh one
            let pooled = if attempt == 0 { self.pool.lock().unwrap().pop() } else { None };
            let mut conn = match pooled {
                Some(conn) => conn,
                None => self.connect().await?,
            };
            match conn.send_request(Self::request(method, path, content_type, body.clone())).await {
                Ok(response) => {
                    let status = response.status().as_u16();
                    let response_body = response.into_body().collect().await.map_err(|e| e.to_string())?.to_bytes();
                    self.pool.lock().unwrap().push(conn);
                    return Ok((status, response_body.to_vec()));
                }
                Err(_) if attempt == 0 => continue,
                Err(error) => return Err(error.to_string()),
            }
        }
        unreachable!()
    }

    /// Create and start a sandbox container running `cmd` under docker's init: no network, 2 GiB, one CPU, `binds`
    /// mounted.
    pub async fn create(&self, name: &str, image: &str, cmd: &[&str], binds: &[String]) -> Result<String, String> {
        let body = serde_json::json!({
            "Image": image,
            "Cmd": cmd,
            "WorkingDir": "/app",
            "Labels": {"rust-rollout": self.label},
            "HostConfig": {"Binds": binds, "NetworkMode": "none", "Init": true, "Memory": 2i64 << 30, "NanoCpus": 1_000_000_000},
        });
        let (status, response) = self.call("POST", &format!("/containers/create?name={}", name), body.to_string().as_bytes(), "application/json").await?;
        if status != 201 {
            return Err(format!("create {}: {}", status, String::from_utf8_lossy(&response)));
        }
        let created: serde_json::Value = serde_json::from_slice(&response).map_err(|e| e.to_string())?;
        let id = created["Id"].as_str().ok_or("no Id")?.to_string();
        let (status, response) = self.call("POST", &format!("/containers/{}/start", id), b"", "application/json").await?;
        if status != 204 && status != 304 {
            return Err(format!("start {}: {}", status, String::from_utf8_lossy(&response)));
        }
        Ok(id)
    }

    /// Force-remove every sandbox this engine created and still holds (at stop: the teams in flight never reach their
    /// own cleanup).
    pub async fn remove_all(&self) {
        let ids = self.sandboxes().await.into_iter().filter(|(_, label)| *label == self.label).map(|(id, _)| id);
        futures::future::join_all(ids.map(|id| async move { self.remove(&id).await })).await;
    }

    /// Force-remove the sandboxes of engines on this host that are gone (a kill -9 runs no cleanup), at start.
    pub async fn remove_orphans(&self) -> usize {
        let dead = |label: &str| label.split('-').next().is_some_and(|pid| !std::path::Path::new(&format!("/proc/{}", pid)).exists());
        let ids: Vec<String> = self.sandboxes().await.into_iter().filter(|(_, label)| dead(label)).map(|(id, _)| id).collect();
        futures::future::join_all(ids.iter().map(|id| self.remove(id))).await;
        ids.len()
    }

    /// (id, value of the `rust-rollout` label = "<engine pid>-<start time>") of every container that has the label.
    async fn sandboxes(&self) -> Vec<(String, String)> {
        let filter = "%7B%22label%22%3A%5B%22rust-rollout%22%5D%7D"; // {"label":["rust-rollout"]}
        let Ok((200, response)) = self.call("GET", &format!("/containers/json?all=1&filters={}", filter), b"", "application/json").await else {
            return Vec::new();
        };
        let containers: serde_json::Value = serde_json::from_slice(&response).unwrap_or_default();
        let list = containers.as_array().map(|array| array.as_slice()).unwrap_or_default();
        list.iter().filter_map(|container| Some((container["Id"].as_str()?.to_string(), container["Labels"]["rust-rollout"].as_str()?.to_string()))).collect()
    }

    /// Force-remove a container and its volumes; errors are ignored.
    pub async fn remove(&self, id: &str) {
        let _ = self.call("DELETE", &format!("/containers/{}?force=true&v=true", id), b"", "application/json").await;
    }

    /// Upload a tar archive and extract it at `path` (what `docker cp` does, without the CLI).
    pub async fn put_archive(&self, id: &str, path: &str, tar: &[u8]) -> Result<(), String> {
        let (status, response) = self.call("PUT", &format!("/containers/{}/archive?path={}", id, path), tar, "application/x-tar").await?;
        if status != 200 {
            return Err(format!("archive {}: {}", status, String::from_utf8_lossy(&response)));
        }
        Ok(())
    }

    /// Run `cmd` in the container: create exec, start it attached, demux frames, read the exit code.
    /// 3 HTTP requests on unix sockets; the process tree on the host is dockerd's (runc exec), not ours.
    pub async fn exec(&self, id: &str, cmd: &str, env: &[String], timeout_s: f64, max_out: usize) -> Result<ExecOut, String> {
        let body = serde_json::json!({"AttachStdout": true, "AttachStderr": true, "Tty": false, "Cmd": ["bash", "-c", cmd], "Env": env});
        let (status, response) = self.call("POST", &format!("/containers/{}/exec", id), body.to_string().as_bytes(), "application/json").await?;
        if status != 201 {
            return Err(format!("exec create {}: {}", status, String::from_utf8_lossy(&response)));
        }
        let created: serde_json::Value = serde_json::from_slice(&response).map_err(|e| e.to_string())?;
        let exec_id = created["Id"].as_str().ok_or("no exec Id")?.to_string();
        // Start, attached, on its own connection: the body streams multiplexed frames until the process exits, then
        // the daemon closes.
        let mut conn = self.connect().await?;
        let started = conn
            .send_request(Self::request("POST", &format!("/exec/{}/start", exec_id), "application/json", Bytes::from_static(br#"{"Detach":false,"Tty":false}"#)))
            .await
            .map_err(|e| e.to_string())?;
        let mut body = started.into_body();
        let mut raw = Vec::with_capacity(16 * 1024);
        let read_all = async {
            while let Some(Ok(frame)) = body.frame().await {
                raw.extend_from_slice(frame.data_ref().map(|data| &data[..]).unwrap_or_default());
            }
        };
        let timed_out = tokio::time::timeout(std::time::Duration::from_secs_f64(timeout_s), read_all).await.is_err();
        // Demux the 8-byte-framed stdout/stderr.
        let mut out = Vec::new();
        let mut pos = 0;
        while pos + 8 <= raw.len() {
            let frame_len = u32::from_be_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
            let end = (pos + 8 + frame_len).min(raw.len());
            out.extend_from_slice(&raw[pos + 8..end]);
            pos += 8 + frame_len;
        }
        if out.len() > max_out * 4 {
            out.drain(..out.len() - max_out * 4);
        }
        let mut code = -1;
        if !timed_out {
            let (status, response) = self.call("GET", &format!("/exec/{}/json", exec_id), b"", "application/json").await?;
            if status == 200 {
                let inspect: serde_json::Value = serde_json::from_slice(&response).map_err(|e| e.to_string())?;
                code = inspect["ExitCode"].as_i64().unwrap_or(-1);
            }
        }
        Ok(ExecOut { code, out, timed_out })
    }
}

/// A ustar archive of regular files (name, bytes, mode), built in memory once per task and reused.
pub fn tar(files: &[(String, Vec<u8>, u32)]) -> Vec<u8> {
    let mut archive = Vec::new();
    for (name, data, mode) in files {
        let mut header = [0u8; 512];
        let name_bytes = name.as_bytes();
        header[..name_bytes.len().min(100)].copy_from_slice(&name_bytes[..name_bytes.len().min(100)]);
        let write_octal = |header: &mut [u8; 512], offset: usize, len: usize, value: u64| {
            let digits = format!("{:0width$o}", value, width = len - 1);
            header[offset..offset + len - 1].copy_from_slice(digits.as_bytes());
        };
        write_octal(&mut header, 100, 8, *mode as u64);
        write_octal(&mut header, 108, 8, 0);
        write_octal(&mut header, 116, 8, 0);
        write_octal(&mut header, 124, 12, data.len() as u64);
        write_octal(&mut header, 136, 12, 0);
        header[156] = b'0';
        header[257..263].copy_from_slice(b"ustar\0");
        header[263..265].copy_from_slice(b"00");
        header[148..156].copy_from_slice(b"        ");
        let sum: u32 = header.iter().map(|&byte| byte as u32).sum();
        let checksum = format!("{:06o}\0 ", sum);
        header[148..156].copy_from_slice(checksum.as_bytes());
        archive.extend_from_slice(&header);
        archive.extend_from_slice(data);
        let pad = (512 - data.len() % 512) % 512;
        archive.resize(archive.len() + pad, 0);
    }
    archive.resize(archive.len() + 1024, 0);
    archive
}
