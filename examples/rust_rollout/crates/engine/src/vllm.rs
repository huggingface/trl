//! vLLM `/v1/completions` client with token-id prompts. One persistent connection per agent (an agent has at most
//! one call in flight), request body written straight from the token buffer, reply parsed without building a DOM.
//!
//! The prompt is not echoed back: the sampled ids are read from `logprobs.tokens` ("token_id:<id>", via
//! `return_tokens_as_token_ids`), so no `return_token_ids` and no ~20k-id echo per call.

use crate::Cfg;
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1::{self, SendRequest};
use hyper::Request;
use hyper_util::rt::TokioIo;
use indexmap::IndexMap;
use serde::Deserialize;
use std::borrow::Cow;
use tokio::net::TcpStream;

/// One reply, appended into flat per-agent buffers by the caller.
#[derive(Default)]
pub struct Reply {
    pub ids: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// Top log-probs, `stride` slots per sampled token; `top_n[i]` of them used, the rest padding.
    pub top_n: Vec<u8>,
    pub top_ids: Vec<i32>,
    pub top_logprobs: Vec<f32>,
    pub stride: usize,
}

pub struct Client {
    addr: String,
    /// the `X-data-parallel-rank` pin, when the agent has one
    engine: Option<u32>,
    conn: Option<SendRequest<Full<Bytes>>>,
    /// request body, reused across calls
    request_body: Vec<u8>,
    /// response body, reused across calls
    response_body: Vec<u8>,
}

/// A keep-alive HTTP/1.1 connection: hyper's connection task runs until the server closes it or we drop the sender.
async fn connect<B: hyper::body::Body + Send + 'static>(addr: &str) -> Result<SendRequest<B>, String>
where
    B::Data: Send,
    B::Error: Into<Box<dyn std::error::Error + Send + Sync>>,
{
    let stream = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    stream.set_nodelay(true).ok();
    let (sender, connection) = http1::handshake(TokioIo::new(stream)).await.map_err(|e| e.to_string())?;
    tokio::spawn(connection);
    Ok(sender)
}

/// `host:port` of an `http://host:port/...` URL.
fn host(url: &str) -> &str {
    url.trim_start_matches("http://").split('/').next().unwrap()
}

impl Client {
    pub fn new(base_url: &str, engine: Option<u32>) -> Client {
        Client { addr: host(base_url).to_string(), engine, conn: None, request_body: Vec::with_capacity(256 * 1024), response_body: Vec::with_capacity(256 * 1024) }
    }

    /// The request body, written straight from the token buffer. Sampling is fixed: temperature 1, no top-p/top-k,
    /// stop on `stop_ids` (<|im_end|>, <|endoftext|>). `logprobs` asks for `num_sampler_logprobs` top log-probs per
    /// token, as TRL does; the sampled token's own log-prob comes back either way.
    fn build_body(&mut self, cfg: &Cfg, prompt: &[u32], max_tokens: usize, seed: u64, salt: &str, stop_ids: [u32; 2]) {
        use std::io::Write;
        let body = &mut self.request_body;
        body.clear();
        write!(body, "{{\"model\":\"{}\",\"prompt\":[", cfg.model).unwrap();
        let mut itoa_buf = itoa::Buffer::new();
        for (i, token) in prompt.iter().enumerate() {
            if i > 0 {
                body.push(b',');
            }
            body.extend_from_slice(itoa_buf.format(*token).as_bytes());
        }
        body.extend_from_slice(b"],\"return_tokens_as_token_ids\":true,");
        write!(
            body,
            "\"cache_salt\":\"{}\",\"max_tokens\":{},\"temperature\":1.0,\"top_p\":1.0,\"top_k\":0,\"repetition_penalty\":1.0,\"n\":1,\"logprobs\":{},\"stop_token_ids\":[{},{}],\"seed\":{}}}",
            salt, max_tokens, cfg.num_sampler_logprobs, stop_ids[0], stop_ids[1], seed
        )
        .unwrap();
    }

    /// One completion. Retries transport failures and 5xx, never 4xx.
    #[allow(clippy::too_many_arguments)]
    pub async fn complete(&mut self, cfg: &Cfg, prompt: &[u32], max_tokens: usize, seed: u64, salt: &str, stop_ids: [u32; 2], out: &mut Reply) -> Result<(), String> {
        self.build_body(cfg, prompt, max_tokens, seed, salt, stop_ids);
        for attempt in 1.. {
            match self.round_trip().await {
                Ok(status) if status < 400 => break,
                Ok(status) if status < 500 => {
                    let start = self.response_body.len().saturating_sub(300);
                    return Err(format!("status {}: {}", status, String::from_utf8_lossy(&self.response_body[start..])));
                }
                Ok(status) if attempt >= 30 => return Err(format!("status {}: 5xx after retries", status)),
                Err(error) if attempt >= 30 => return Err(error),
                _ => {
                    self.conn = None;
                    tokio::time::sleep(std::time::Duration::from_secs(1 << attempt.min(4))).await;
                }
            }
        }
        parse_reply(&self.response_body, cfg.num_sampler_logprobs > 0, out)
    }

    async fn round_trip(&mut self) -> Result<u16, String> {
        let body = Bytes::from(std::mem::take(&mut self.request_body));
        let result = self.send(&body).await;
        // Take the buffer back for the next call; hyper has dropped its reference once the response is read.
        self.request_body = body.try_into_mut().map(Vec::from).unwrap_or_else(|bytes| bytes.to_vec());
        result
    }

    async fn send(&mut self, body: &Bytes) -> Result<u16, String> {
        // A kept-alive connection may have been closed by the server (5 s keep-alive): one silent reconnect.
        for fresh in [false, true] {
            if self.conn.is_none() || fresh {
                self.conn = Some(connect(&self.addr).await?);
            }
            let mut req = Request::post("/v1/completions").header("host", &self.addr).header("content-type", "application/json");
            if let Some(engine) = self.engine {
                req = req.header("x-data-parallel-rank", engine);
            }
            let resp = match self.conn.as_mut().unwrap().send_request(req.body(Full::new(body.clone())).unwrap()).await {
                Ok(response) => response,
                Err(_) if !fresh => continue,
                Err(error) => {
                    self.conn = None;
                    return Err(error.to_string());
                }
            };
            let status = resp.status().as_u16();
            self.response_body.clear();
            let mut incoming = resp.into_body();
            while let Some(frame) = incoming.frame().await {
                match frame {
                    Ok(frame) => self.response_body.extend_from_slice(frame.data_ref().map(|data| &data[..]).unwrap_or_default()),
                    Err(error) => {
                        self.conn = None;
                        return Err(error.to_string());
                    }
                }
            }
            return Ok(status);
        }
        unreachable!()
    }
}

// --- reply parsing ---------------------------------------------------------------------------------------------

#[derive(Deserialize)]
struct RespJ<'a> {
    #[serde(borrow)]
    choices: Vec<ChoiceJ<'a>>,
}
#[derive(Deserialize)]
struct ChoiceJ<'a> {
    #[serde(borrow, default)]
    logprobs: Option<LogprobsJ<'a>>,
}
/// One position's top log-probs by `token_id:<id>` key
type TopLogprobs<'a> = IndexMap<Cow<'a, str>, f64>;

#[derive(Deserialize)]
struct LogprobsJ<'a> {
    token_logprobs: Vec<Option<f64>>,
    #[serde(borrow)]
    tokens: Vec<Cow<'a, str>>,
    /// One map per position in the server's order. A repeated key keeps its first position and its last value, as
    /// the Python dict does.
    #[serde(borrow, default)]
    top_logprobs: Option<Vec<Option<TopLogprobs<'a>>>>,
}

fn token_id(text: &str) -> Option<i32> {
    text.strip_prefix("token_id:")?.parse().ok()
}

/// `with_tops`: keep the top log-probs (score centering); otherwise only the sampled tokens' are read.
pub fn parse_reply(body: &[u8], with_tops: bool, out: &mut Reply) -> Result<(), String> {
    let response: RespJ = serde_json::from_slice(body).map_err(|e| e.to_string())?;
    let choice = response.choices.into_iter().next().ok_or("no choices")?;
    let logprobs = choice.logprobs.ok_or("no logprobs")?;
    out.ids.clear();
    for token in &logprobs.tokens {
        out.ids.push(token_id(token).ok_or("token is not token_id:<id>")? as u32);
    }
    let token_count = out.ids.len();
    if logprobs.token_logprobs.len() != token_count {
        return Err(format!("{} logprobs for {} tokens", logprobs.token_logprobs.len(), token_count));
    }
    out.logprobs.clear();
    out.logprobs.extend(logprobs.token_logprobs.iter().map(|logprob| logprob.unwrap_or(0.0) as f32));
    out.top_n.clear();
    out.top_ids.clear();
    out.top_logprobs.clear();
    let tops = if with_tops { logprobs.top_logprobs.unwrap_or_default() } else { Vec::new() };
    out.stride = tops.iter().map(|top| top.as_ref().map_or(0, |top| top.len())).max().unwrap_or(0);
    for top in tops.iter() {
        let top_count = top.as_ref().map_or(0, |top| top.len());
        out.top_n.push(top_count as u8);
        for (key, logprob) in top.iter().flatten() {
            out.top_ids.push(token_id(key).ok_or("top key is not token_id:<id>")?);
            out.top_logprobs.push(*logprob as f32);
        }
        out.top_ids.extend(std::iter::repeat_n(-1, out.stride - top_count));
        out.top_logprobs.extend(std::iter::repeat_n(f32::NEG_INFINITY, out.stride - top_count));
    }
    Ok(())
}
