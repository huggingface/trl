//! Tokenizer and Qwen3.5 chat template, hand-written for the two renders the token-turn path needs:
//! the first prompt (system with tools + one user message) and the append-only tail (tool results and user
//! messages after a sampled reply). Byte for byte what `apply_chat_template` renders for these messages.

use tokenizers::{DecodeOptions, EncodeOptions, Tokenizer};

/// One message rendered after a reply. Only these two roles follow an assistant reply in the team loop.
pub enum New {
    User(String),
    Tool(String),
}

pub struct Tok {
    pub tokenizer: Tokenizer,
    pub im_end: u32,
    /// `<|endoftext|>`: Qwen's pad token, the other id a finished reply can end on
    pub endoftext: u32,
    /// `<|im_start|>assistant\n<think>\n` (thinking on) or `...<think>\n\n</think>\n\n` (thinking off).
    pub gen_prompt: &'static str,
}

// Static tools block: `tools | tojson` with transformers' tojson (json.dumps, separators ", " / ": ", key order kept).
pub const TOOLS_JSON: [&str; 3] = [
    r#"{"type": "function", "function": {"name": "bash", "description": "Run a shell command in the task sandbox and return its exit code and output.", "parameters": {"type": "object", "properties": {"command": {"type": "string", "description": "the command (bash)"}, "timeout": {"type": "integer", "description": "seconds before it is stopped"}}, "required": ["command"]}}}"#,
    r#"{"type": "function", "function": {"name": "read_file", "description": "Read a file from the task sandbox.", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "absolute path, or relative to the working directory"}}, "required": ["path"]}}}"#,
    r#"{"type": "function", "function": {"name": "write_file", "description": "Write a file in the task sandbox (parent directories are created).", "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "absolute path, or relative to the working directory"}, "content": {"type": "string", "description": "the full file content"}}, "required": ["path", "content"]}}}"#,
];

const TOOLS_HEAD: &str = "# Tools\n\nYou have access to the following functions:\n\n<tools>";
const TOOLS_TAIL: &str = "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Python's `str.isspace()`: Unicode whitespace plus \x1c-\x1f.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python's `str.strip()` (what Jinja's `trim` calls).
pub fn py_strip(text: &str) -> &str {
    text.trim_matches(is_py_space)
}

impl Tok {
    pub fn load(path: &str, thinking: bool) -> Tok {
        let tokenizer = tokenizers::from_file(path).expect("tokenizer.json");
        let im_end = tokenizer.token_to_id("<|im_end|>").expect("<|im_end|>");
        let gen_prompt = if thinking {
            "<|im_start|>assistant\n<think>\n"
        } else {
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        };
        let endoftext = tokenizer
            .token_to_id("<|endoftext|>")
            .expect("<|endoftext|>");
        Tok {
            tokenizer,
            im_end,
            endoftext,
            gen_prompt,
        }
    }

    pub fn encode_into(&self, text: &str, out: &mut Vec<u32>) {
        let options = EncodeOptions::default().with_add_special_tokens(false);
        let mut tokens = Vec::with_capacity(text.len() / 3);
        self.tokenizer.encode_into(text, &options, &mut tokens).expect("encode");
        out.extend(tokens.iter().map(|token| token.id()));
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.tokenizer.decode(ids, &DecodeOptions::default()).unwrap_or_default()
    }

    /// The first prompt: `apply_chat_template([system, user], tools=TOOLS, add_generation_prompt=True)`.
    pub fn first_prompt(&self, system: &str, user: &str, out: &mut Vec<u32>) {
        self.encode_into(&self.first_prompt_text(system, user), out);
    }

    pub fn first_prompt_text(&self, system: &str, user: &str) -> String {
        let mut text = String::with_capacity(8192 + user.len());
        text.push_str("<|im_start|>system\n");
        text.push_str(TOOLS_HEAD);
        for tool in TOOLS_JSON {
            text.push('\n');
            text.push_str(tool);
        }
        text.push_str(TOOLS_TAIL);
        let system_text = py_strip(system);
        if !system_text.is_empty() {
            text.push_str("\n\n");
            text.push_str(system_text);
        }
        text.push_str("<|im_end|>\n<|im_start|>user\n");
        text.push_str(py_strip(user));
        text.push_str("<|im_end|>\n");
        text.push_str(self.gen_prompt);
        text
    }

    /// The tail after a reply that ends on <|im_end|>: "\n" + the new messages + the generation prompt, as the
    /// template renders them after an assistant turn.
    pub fn append_new(&self, msgs: &[New], out: &mut Vec<u32>) {
        self.encode_into(&self.tail_text(msgs), out);
    }

    pub fn tail_text(&self, msgs: &[New]) -> String {
        let mut text = String::with_capacity(
            256 + msgs
                .iter()
                .map(|msg| match msg {
                    New::User(content) | New::Tool(content) => content.len(),
                })
                .sum::<usize>(),
        );
        text.push('\n');
        for (i, msg) in msgs.iter().enumerate() {
            match msg {
                New::User(content) => {
                    text.push_str("<|im_start|>user\n");
                    text.push_str(py_strip(content));
                    text.push_str("<|im_end|>\n");
                }
                New::Tool(content) => {
                    let prev_tool = i > 0 && matches!(msgs[i - 1], New::Tool(_));
                    if !prev_tool {
                        text.push_str("<|im_start|>user");
                    }
                    text.push_str("\n<tool_response>\n");
                    text.push_str(py_strip(content));
                    text.push_str("\n</tool_response>");
                    let next_tool = i + 1 < msgs.len() && matches!(msgs[i + 1], New::Tool(_));
                    if !next_tool {
                        text.push_str("<|im_end|>\n");
                    }
                }
            }
        }
        text.push_str(self.gen_prompt);
        text
    }
}

/// One parsed tool call: name and the arguments we use (command / path / content / timeout).
pub struct Call {
    pub name: String,
    pub args: serde_json::Map<String, serde_json::Value>,
}

/// The tool calls of a reply: `<tool_call>` blocks as JSON or Qwen3.5 XML.
pub fn parse_tool_calls(text: &str) -> Vec<Call> {
    const OPEN: &str = "<tool_call>";
    const CLOSE: &str = "</tool_call>";
    let mut calls = Vec::new();
    let mut pos = 0;
    while let Some(offset) = text[pos..].find(OPEN) {
        let after = pos + offset + OPEN.len();
        let (body, end) = match text[after..].find(CLOSE) {
            Some(close) => (&text[after..after + close], after + close + CLOSE.len()),
            None => (&text[after..], text.len()),
        };
        calls.push(parse_body(py_strip(body)));
        pos = end;
    }
    calls
}

fn parse_body(body: &str) -> Call {
    use serde_json::Value;
    if let Ok(parsed) = serde_json::from_str::<Value>(body) {
        let call = parsed.as_object().and_then(|object| {
            let name = object.get("name")?.as_str()?.to_string();
            let args = match object.get("arguments") {
                None => serde_json::Map::new(),
                Some(Value::Object(arguments)) => arguments.clone(),
                Some(Value::String(json)) => serde_json::from_str(json).ok()?,
                _ => return None,
            };
            Some(Call { name, args })
        });
        return call.unwrap_or_else(|| malformed(body));
    }
    // XML: <function=NAME> ... (</function>|$), then <parameter=K> V </parameter>
    if let Some(function_at) = body.find("<function=") {
        let rest = &body[function_at + 10..];
        let name_end = rest
            .find(|c: char| c == '>' || is_py_space(c))
            .unwrap_or(rest.len());
        if name_end > 0 && rest[name_end..].starts_with('>') {
            let name = &rest[..name_end];
            let inner_all = &rest[name_end + 1..];
            let inner = inner_all
                .find("</function>")
                .map_or(inner_all, |end| &inner_all[..end]);
            let mut args = serde_json::Map::new();
            let mut pos = 0;
            while let Some(offset) = inner[pos..].find("<parameter=") {
                let key_start = pos + offset + 11;
                let key_end = inner[key_start..]
                    .find(|c: char| c == '>' || is_py_space(c))
                    .map(|len| key_start + len);
                match key_end {
                    Some(key_end) if key_end > key_start && inner[key_end..].starts_with('>') => {
                        let value_start = key_end + 1;
                        match inner[value_start..].find("</parameter>") {
                            Some(value_len) => {
                                let raw_value =
                                    py_strip(&inner[value_start..value_start + value_len]);
                                let value = serde_json::from_str::<Value>(raw_value)
                                    .unwrap_or_else(|_| Value::String(raw_value.to_string()));
                                args.insert(inner[key_start..key_end].to_string(), value);
                                pos = value_start + value_len + 12;
                            }
                            None => break,
                        }
                    }
                    _ => pos = pos + offset + 1,
                }
            }
            return Call {
                name: name.to_string(),
                args,
            };
        }
    }
    malformed(body)
}

fn malformed(body: &str) -> Call {
    let mut args = serde_json::Map::new();
    let cut: String = body.chars().take(500).collect();
    args.insert("__malformed__".into(), serde_json::Value::String(cut));
    Call {
        name: "__malformed__".into(),
        args,
    }
}
