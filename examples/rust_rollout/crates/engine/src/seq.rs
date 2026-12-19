//! Flat, append-only token buffers of one agent session, and the training row built from them.
//!
//! An agent's conversation is one growing token buffer: prompt tokens, then each sampled reply, then the rendered
//! tool results, and so on. Sampled spans carry their log-prob and top-k log-probs in parallel flat arrays (only
//! for sampled tokens; context positions are filled in when the row is built). No per-token objects anywhere.

pub struct Seq {
    pub tokens: Vec<u32>,
    /// [start, end) of each sampled reply in `tokens`
    pub spans: Vec<(u32, u32)>,
    /// per sampled token
    pub logprobs: Vec<f32>,
    pub top_n: Vec<u8>,
    pub top_ids: Vec<i32>, // `stride` per sampled token
    pub top_logprobs: Vec<f32>,
    pub stride: usize,
    /// end of the last sampled reply: the row ends here (later context tokens were never sent)
    pub row_end: usize,
}

/// One training row, in the dtypes `RolloutSample` holds, ready to become numpy arrays without conversion.
pub struct Row {
    pub input_ids: Vec<i64>,
    pub completion_mask: Vec<i64>,
    pub old_log_probs: Vec<f32>,
    pub sampler_ids: Vec<i64>, // T x width
    pub sampler_log_probs: Vec<f32>,
    pub width: usize,
}

impl Seq {
    pub fn new(stride: usize) -> Seq {
        Seq { tokens: Vec::with_capacity(32 * 1024), spans: Vec::new(), logprobs: Vec::new(), top_n: Vec::new(), top_ids: Vec::new(), top_logprobs: Vec::new(), stride, row_end: 0 }
    }

    /// Append a sampled reply (ids, log-probs, top-k with the reply's own stride, re-padded to ours).
    pub fn push_reply(&mut self, reply: &crate::vllm::Reply) {
        let start = self.tokens.len() as u32;
        self.tokens.extend_from_slice(&reply.ids);
        self.spans.push((start, self.tokens.len() as u32));
        self.logprobs.extend_from_slice(&reply.logprobs);
        for i in 0..reply.ids.len() {
            let top_count = if reply.top_n.is_empty() { 0 } else { reply.top_n[i] as usize };
            self.top_n.push(top_count.min(self.stride) as u8);
            for j in 0..self.stride {
                if j < top_count && j < reply.stride {
                    self.top_ids.push(reply.top_ids[i * reply.stride + j]);
                    self.top_logprobs.push(reply.top_logprobs[i * reply.stride + j]);
                } else {
                    self.top_ids.push(-1);
                    self.top_logprobs.push(f32::NEG_INFINITY);
                }
            }
        }
        self.row_end = self.tokens.len();
    }

    pub fn trained_tokens(&self) -> usize {
        self.spans.iter().map(|(start, end)| (end - start) as usize).sum()
    }

    /// The row `_chain_to_sequences` + `_score_group` would build: context mask 0 / logp 0 / tops -1,-inf, sampled
    /// tokens mask 1. Width is the widest top-k row (as `max(map(len, seq.sampler_logprobs))`).
    pub fn row(&self) -> Row {
        let row_len = self.row_end;
        let width = self.top_n.iter().copied().max().unwrap_or(0) as usize;
        let mut input_ids = Vec::with_capacity(row_len);
        input_ids.extend(self.tokens[..row_len].iter().map(|&token| token as i64));
        let mut completion_mask = vec![0i64; row_len];
        let mut old_log_probs = vec![0f32; row_len];
        let mut sampler_ids = vec![-1i64; row_len * width];
        let mut sampler_log_probs = vec![f32::NEG_INFINITY; row_len * width];
        let mut sampled = 0usize; // index over sampled tokens
        for &(start, end) in &self.spans {
            for pos in start as usize..end as usize {
                completion_mask[pos] = 1;
                old_log_probs[pos] = self.logprobs[sampled];
                let top_count = self.top_n[sampled] as usize;
                for j in 0..top_count.min(width) {
                    sampler_ids[pos * width + j] = self.top_ids[sampled * self.stride + j] as i64;
                    sampler_log_probs[pos * width + j] = self.top_logprobs[sampled * self.stride + j];
                }
                sampled += 1;
            }
        }
        Row { input_ids, completion_mask, old_log_probs, sampler_ids, sampler_log_probs, width }
    }
}
