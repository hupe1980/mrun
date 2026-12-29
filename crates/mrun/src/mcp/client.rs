//! A small MCP client: `initialize`, `tools/list` (with cursors) and `tools/call`, over
//! stdio (newline-delimited JSON-RPC to a caged child) or streamable HTTP (JSON or SSE answers,
//! `Mcp-Session-Id`, a new session when the server forgot the old one). A server is not trusted:
//! every wait and every read has a limit, and redirects stay on its origin. Env values reach a
//! child through its environment, never argv; they are masked in the stderr lines kept for
//! errors.

use super::cage::{self, Denial, Proc};
use super::config::{Server, Transport};
use crate::chat::image;
use crate::remote::sse::{boundary, data_json};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout};

/// How long the protocol's own requests wait.
pub const TIMEOUT: Duration = Duration::from_secs(60);
/// How long a tool call waits: past mrun's own `bash` limit (120 s).
pub const CALL_TIMEOUT: Duration = Duration::from_secs(150);
const PROTOCOL: &str = "2025-06-18";
/// The largest message a server may send.
const MAX_MESSAGE: usize = 16 << 20;
/// The most characters of a result the model gets.
const MAX_RESULT: usize = 100_000;
/// The most images of one result that are read (their bytes are within [`MAX_MESSAGE`]).
const MAX_IMAGES: usize = 4;

/// A tool as the server lists it.
#[derive(Clone, Debug, Serialize)]
pub struct Tool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// An image of a result, read whole: `data` is mrun's own base64 of its bytes, `media` what the
/// bytes are, whatever the server called them.
#[derive(Clone, Debug, Serialize)]
pub struct Picture {
    pub media: &'static str,
    pub data: String,
}

/// What a call returns to the model.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Outcome {
    pub text: String,
    pub is_error: bool,
    /// Its images, after the text; the chat replaces them by a note for a model that reads none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Picture>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub denials: Vec<Denial>,
}

impl Outcome {
    pub fn error(text: impl Into<String>) -> Self {
        Outcome {
            text: text.into(),
            is_error: true,
            ..Default::default()
        }
    }
}

/// Lines of at most [`MAX_MESSAGE`] bytes; safe to stop waiting on.
#[derive(Debug)]
struct Lines<R> {
    inner: BufReader<R>,
    line: Vec<u8>,
    /// The current line is too long: the rest of it is skipped.
    skipping: bool,
}

impl<R: AsyncRead + Unpin> Lines<R> {
    fn new(inner: R) -> Self {
        Self {
            inner: BufReader::new(inner),
            line: Vec::new(),
            skipping: false,
        }
    }

    /// The next line, `Some(Err)` for one too long, `None` at the end.
    async fn next(&mut self) -> Option<Result<String, String>> {
        loop {
            let chunk = self.inner.fill_buf().await.ok()?;
            if chunk.is_empty() {
                return None;
            }
            let end = chunk.iter().position(|&b| b == b'\n');
            let part = &chunk[..end.unwrap_or(chunk.len())];
            if self.line.len() + part.len() > MAX_MESSAGE {
                self.skipping = true;
                self.line = Vec::new();
            }
            if !self.skipping {
                self.line.extend_from_slice(part);
            }
            let used = part.len() + usize::from(end.is_some());
            self.inner.consume(used);
            if end.is_some() {
                let line = std::mem::take(&mut self.line);
                return Some(if std::mem::take(&mut self.skipping) {
                    Err(too_large())
                } else {
                    Ok(String::from_utf8_lossy(&line).into_owned())
                });
            }
        }
    }
}

fn too_large() -> String {
    format!("the answer is larger than {} MB", MAX_MESSAGE >> 20)
}

/// Redirects within the origin the user named; anything else is returned, not followed, so a
/// request with its keys goes nowhere else.
pub(super) fn same_origin() -> reqwest::redirect::Policy {
    reqwest::redirect::Policy::custom(|attempt| {
        let first = attempt.previous().first().map(reqwest::Url::origin);
        if first == Some(attempt.url().origin()) && attempt.previous().len() <= 10 {
            attempt.follow()
        } else {
            attempt.stop()
        }
    })
}

#[derive(Debug)]
enum Conn {
    Stdio {
        proc: Box<Proc>,
        stdin: ChildStdin,
        lines: Lines<ChildStdout>,
        stderr: Arc<Mutex<VecDeque<String>>>,
    },
    Http {
        url: String,
        headers: BTreeMap<String, String>,
        session: Option<String>,
        /// The server no longer knows the session it gave.
        expired: bool,
        http: reqwest::Client,
    },
}

/// A started server.
#[derive(Debug)]
pub struct Client {
    conn: Conn,
    next: u64,
    /// How long a tool call waits.
    call_timeout: Duration,
    pub tools: Vec<Tool>,
}

/// The program a stdio entry runs: `mrun` is this executable (its own tools), other bare names
/// are looked up on `PATH`.
pub fn program(command: &str) -> PathBuf {
    if command == "mrun"
        && let Ok(exe) = std::env::current_exe()
    {
        return exe;
    }
    let path = PathBuf::from(command);
    if path.components().count() > 1 {
        return super::config::expand(command);
    }
    crate::cli::which(command).unwrap_or(path)
}

impl Client {
    /// Starts `server` and lists its tools.
    pub async fn start(server: &Server) -> Result<Client, String> {
        let conn = match &server.transport {
            Transport::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let program = program(command);
                let mut cmd = tokio::process::Command::new(&program);
                cmd.args(args)
                    .envs(env)
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .kill_on_drop(true);
                if let Some(cwd) = cwd {
                    cmd.current_dir(cwd);
                }
                let mut names: Vec<String> = env.keys().cloned().collect();
                // mrun's own tools need no config file (and a cage would deny reading it).
                if program.file_name().is_some_and(|n| n == "mrun")
                    && args.first().is_some_and(|a| a == "mcp")
                {
                    cmd.env("MRUN_CONFIG", "");
                    names.push("MRUN_CONFIG".into());
                }
                let mut proc = cage::spawn(&mut cmd, server.sandbox.as_ref(), &program, &names)
                    .map_err(|e| format!("{command}: {e}"))?;
                let (stdin, stdout, errors) = proc.pipes();
                let stdin = stdin.ok_or("no stdin")?;
                let stdout = stdout.ok_or("no stdout")?;
                let stderr = Arc::new(Mutex::new(VecDeque::new()));
                if let Some(err) = errors {
                    let keep = stderr.clone();
                    let secrets: Vec<String> =
                        env.values().filter(|v| v.len() >= 4).cloned().collect();
                    tokio::spawn(async move {
                        let mut lines = Lines::new(err);
                        while let Some(line) = lines.next().await {
                            let Ok(mut line) = line else { continue };
                            for s in &secrets {
                                line = line.replace(s.as_str(), "•••");
                            }
                            let mut keep = keep.lock().unwrap_or_else(|e| e.into_inner());
                            if keep.len() == 20 {
                                keep.pop_front();
                            }
                            keep.push_back(line);
                        }
                    });
                }
                Conn::Stdio {
                    proc: Box::new(proc),
                    stdin,
                    lines: Lines::new(stdout),
                    stderr,
                }
            }
            Transport::Http { url, headers } => Conn::Http {
                url: url.clone(),
                headers: headers.clone(),
                session: None,
                expired: false,
                http: reqwest::Client::builder()
                    .timeout(CALL_TIMEOUT)
                    .redirect(same_origin())
                    .build()
                    .map_err(|e| e.to_string())?,
            },
        };
        let mut client = Client {
            conn,
            next: 0,
            call_timeout: CALL_TIMEOUT,
            tools: Vec::new(),
        };
        client.initialize().await?;
        client.tools = client.list().await?;
        Ok(client)
    }

    async fn initialize(&mut self) -> Result<(), String> {
        let hello = json!({
            "protocolVersion": PROTOCOL,
            "capabilities": {},
            "clientInfo": {"name": "mrun", "version": env!("CARGO_PKG_VERSION")},
        });
        self.exchange("initialize", hello).await?;
        self.notify("notifications/initialized", json!({})).await
    }

    async fn list(&mut self) -> Result<Vec<Tool>, String> {
        let mut tools = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..100 {
            let params = cursor.as_ref().map_or(json!({}), |c| json!({"cursor": c}));
            let page = self.request("tools/list", params).await?;
            for t in page["tools"].as_array().into_iter().flatten() {
                let Some(name) = t["name"].as_str() else {
                    continue;
                };
                tools.push(Tool {
                    name: name.into(),
                    description: t["description"].as_str().unwrap_or("").into(),
                    input_schema: match &t["inputSchema"] {
                        Value::Object(_) => t["inputSchema"].clone(),
                        _ => json!({"type": "object"}),
                    },
                });
            }
            cursor = page["nextCursor"].as_str().map(str::to_string);
            if cursor.is_none() {
                break;
            }
        }
        Ok(tools)
    }

    /// Calls `tool`; failures and timeouts come back as error outcomes. What the sandbox refused
    /// during the call comes with it, and with a failed call everything refused since the start.
    pub async fn call(&mut self, tool: &str, arguments: Value) -> Outcome {
        let args = if arguments.is_object() {
            arguments
        } else {
            json!({})
        };
        if let Conn::Stdio { proc, .. } = &mut self.conn {
            proc.denials(false);
        }
        let result = self
            .request("tools/call", json!({"name": tool, "arguments": args}))
            .await;
        let mut outcome = match result {
            // Off the async threads: images are decoded.
            Ok(r) => tokio::task::spawn_blocking(move || {
                let (text, images) = read(&r["content"]);
                Outcome {
                    text: super::serve::cut(text, MAX_RESULT),
                    is_error: r["isError"].as_bool().unwrap_or(false),
                    images,
                    denials: Vec::new(),
                }
            })
            .await
            .unwrap_or_else(|_| Outcome::error("the result could not be read")),
            Err(e) => Outcome::error(e),
        };
        if let Conn::Stdio { proc, .. } = &mut self.conn {
            outcome.denials = proc.denials(outcome.is_error);
        }
        outcome
    }

    async fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        let message = json!({"jsonrpc": "2.0", "method": method, "params": params});
        tokio::time::timeout(TIMEOUT, self.send(message, None))
            .await
            .map_err(|_| format!("{method}: not accepted in {} s", TIMEOUT.as_secs()))?
            .map(|_| ())
    }

    /// Sends a request; once more in a new session when the server forgot this one.
    async fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let answer = self.exchange(method, params.clone()).await;
        if let Conn::Http {
            session, expired, ..
        } = &mut self.conn
            && std::mem::take(expired)
        {
            *session = None;
            self.initialize().await?;
            return self.exchange(method, params).await;
        }
        answer
    }

    async fn exchange(&mut self, method: &str, params: Value) -> Result<Value, String> {
        self.next += 1;
        let id = self.next;
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        let limit = if method == "tools/call" {
            self.call_timeout
        } else {
            TIMEOUT
        };
        let Ok(reply) = tokio::time::timeout(limit, self.send(message, Some(id))).await else {
            // The server can stop working on it (`initialize` must not be cancelled).
            if method != "initialize" {
                let params = json!({"requestId": id, "reason": "timeout"});
                let cancel = self.notify("notifications/cancelled", params);
                let _ = tokio::time::timeout(Duration::from_secs(2), cancel).await;
            }
            return Err(format!("{method}: no answer in {} s", limit.as_secs()));
        };
        let reply = reply?.ok_or_else(|| format!("{method}: no answer"))?;
        if let Some(err) = reply.get("error") {
            return Err(err["message"].as_str().unwrap_or("error").to_string());
        }
        Ok(reply["result"].clone())
    }

    /// Sends one message; with `id`, returns the answer to it.
    async fn send(&mut self, message: Value, id: Option<u64>) -> Result<Option<Value>, String> {
        match &mut self.conn {
            Conn::Stdio {
                stdin,
                lines,
                stderr,
                ..
            } => {
                let died = |stderr: &Arc<Mutex<VecDeque<String>>>| {
                    let lines = stderr.lock().unwrap_or_else(|e| e.into_inner());
                    let tail: Vec<&str> = lines
                        .iter()
                        .rev()
                        .take(3)
                        .rev()
                        .map(String::as_str)
                        .collect();
                    if tail.is_empty() {
                        "the server stopped".to_string()
                    } else {
                        format!("the server stopped: {}", tail.join(" / "))
                    }
                };
                let mut line = message.to_string();
                line.push('\n');
                if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
                    return Err(died(stderr));
                }
                let Some(id) = id else { return Ok(None) };
                loop {
                    let Some(line) = lines.next().await else {
                        return Err(died(stderr));
                    };
                    let Ok(reply) = serde_json::from_str::<Value>(&line?) else {
                        continue;
                    };
                    if reply["id"].as_u64() == Some(id) && reply.get("method").is_none() {
                        return Ok(Some(reply));
                    }
                    if reply.get("method").is_some() && reply.get("id").is_some() {
                        // A request from the server: roots and sampling are not offered.
                        let mut answer = json!({"jsonrpc": "2.0", "id": reply["id"]});
                        if reply["method"] == "ping" {
                            answer["result"] = json!({});
                        } else {
                            answer["error"] = json!({"code": -32601, "message": "not supported"});
                        }
                        let _ = stdin.write_all(format!("{answer}\n").as_bytes()).await;
                    }
                }
            }
            Conn::Http {
                url,
                headers,
                session,
                expired,
                http,
            } => {
                let mut req = http
                    .post(url.as_str())
                    .header("Accept", "application/json, text/event-stream")
                    .header("MCP-Protocol-Version", PROTOCOL)
                    .json(&message);
                for (k, v) in headers.iter() {
                    req = req.header(k, v);
                }
                if let Some(s) = session.as_ref() {
                    req = req.header("Mcp-Session-Id", s);
                }
                let host = super::config::host_of(url);
                let mut resp = req
                    .send()
                    .await
                    .map_err(|e| format!("{host}: {}", e.without_url()))?;
                if let Some(s) = resp
                    .headers()
                    .get("mcp-session-id")
                    .and_then(|v| v.to_str().ok())
                {
                    *session = Some(s.to_string());
                }
                let status = resp.status();
                if !status.is_success() {
                    *expired = status == reqwest::StatusCode::NOT_FOUND && session.is_some();
                    return Err(format!("{host}: HTTP {}", status.as_u16()));
                }
                let Some(id) = id else { return Ok(None) };
                let sse = resp
                    .headers()
                    .get("content-type")
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|t| t.starts_with("text/event-stream"));
                // A stream may stay open after the answer: it is read event by event.
                let mut body = Vec::new();
                let mut done = false;
                while !done {
                    match resp.chunk().await {
                        Ok(Some(bytes)) => body.extend_from_slice(&bytes),
                        Ok(None) => done = true,
                        Err(e) => return Err(format!("{host}: {}", e.without_url())),
                    }
                    if body.len() > MAX_MESSAGE {
                        return Err(format!("{host}: {}", too_large()));
                    }
                    if sse && done {
                        body.extend_from_slice(b"\n\n");
                    }
                    while sse && let Some((at, len)) = boundary(&body) {
                        let event: Vec<u8> = body.drain(..at + len).collect();
                        let message = data_json(&String::from_utf8_lossy(&event));
                        if let Some(answer) = message.and_then(|m| answer_to(id, m)) {
                            return Ok(Some(answer));
                        }
                    }
                }
                serde_json::from_slice(&body)
                    .ok()
                    .and_then(|m| answer_to(id, m))
                    .map(Some)
                    .ok_or_else(|| format!("{host}: no answer"))
            }
        }
    }
}

/// The answer to request `id` in a message or batch.
fn answer_to(id: u64, message: Value) -> Option<Value> {
    let messages = match message {
        Value::Array(batch) => batch,
        one => vec![one],
    };
    messages
        .into_iter()
        .find(|m| m["id"].as_u64() == Some(id) && m.get("method").is_none())
}

/// Text parts joined, and the first [`MAX_IMAGES`] images; an image that is refused and any other
/// part is named in the text. Nothing a part links to is fetched.
fn read(content: &Value) -> (String, Vec<Picture>) {
    let mut images = Vec::new();
    let mut seen = 0;
    let parts: Vec<String> = content
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|p| match p["type"].as_str() {
            Some("text") => Some(p["text"].as_str().unwrap_or("").to_string()),
            Some("resource") if p["resource"]["text"].is_string() => {
                Some(p["resource"]["text"].as_str().unwrap_or("").to_string())
            }
            Some("image") => {
                // Refused ones count too: each costs a decode.
                seen += 1;
                let picture = if seen > MAX_IMAGES {
                    Err(format!("at most {MAX_IMAGES} per result"))
                } else {
                    picture(p["data"].as_str().unwrap_or(""))
                };
                match picture {
                    Ok(picture) => {
                        images.push(picture);
                        None
                    }
                    Err(why) => Some(format!("[image not shown: {why}]")),
                }
            }
            Some(kind) => Some(format!("[{kind} not shown]")),
            None => Some(String::new()),
        })
        .collect();
    (parts.join("\n"), images)
}

fn picture(data: &str) -> Result<Picture, String> {
    use base64::Engine;
    let bytes = image::base64_decode(data)?;
    Ok(Picture {
        media: image::verify(&bytes)?,
        data: base64::engine::general_purpose::STANDARD.encode(&bytes),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn content_parts_and_batches() {
        let content = json!([{"type": "text", "text": "a"}, {"type": "audio", "data": "…"}, {"type": "text", "text": "b"}]);
        assert_eq!(read(&content).0, "a\n[audio not shown]\nb");
        let batch = json!([{"method": "ping", "id": 2}, {"id": 2, "result": {}}]);
        assert_eq!(answer_to(2, batch), Some(json!({"id": 2, "result": {}})));
        assert_eq!(answer_to(3, json!({"id": 2, "result": {}})), None);
    }

    #[test]
    fn images_are_read_whole_and_the_rest_is_named() {
        use base64::Engine;
        let encode = |b: &[u8]| base64::engine::general_purpose::STANDARD.encode(b);
        let png = image::tests::png(64, 64, [1, 2, 3, 255]);
        let good = json!({"type": "image", "data": encode(&png), "mimeType": "image/svg+xml"});
        let (text, images) = read(&json!([good, {"type": "text", "text": "the page"}]));
        assert_eq!(text, "the page");
        assert_eq!(
            (images[0].media, &images[0].data),
            ("image/png", &encode(&png)),
            "the type is what the bytes are"
        );
        for (part, why) in [
            (
                json!({"type": "image", "data": encode(&png[..png.len() / 2])}),
                "unreadable",
            ),
            (
                json!({"type": "image", "data": encode(b"<svg onload='x'/>"), "mimeType": "image/png"}),
                "not a PNG",
            ),
            (
                json!({"type": "image", "data": "https://example.com/a.png"}),
                "not valid base64",
            ),
            (
                json!({"type": "image", "url": "https://example.com/a.png"}),
                "not a PNG",
            ),
        ] {
            let (text, images) = read(&json!([part]));
            assert!(images.is_empty());
            assert!(
                text.starts_with("[image not shown: ") && text.contains(why),
                "{text}"
            );
        }
        // Refused images use up the count: a server cannot make mrun decode without end.
        let bad = json!({"type": "image", "data": "?"});
        let (text, images) = read(&json!([bad, good, good, good, good, good]));
        assert_eq!(images.len(), MAX_IMAGES - 1);
        assert_eq!(text.matches("at most 4 per result").count(), 2);
    }

    #[tokio::test]
    async fn a_call_given_up_is_cancelled_and_the_server_stays_usable() {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("log");
        // Answers every request but the first call.
        let script = r#"while read -r line; do
            printf '%s\n' "$line" >> "$0"
            id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
            case "$line" in *'"slow"'*|*notifications*) continue;; esac
            printf '{"jsonrpc":"2.0","id":%s,"result":{"content":[{"type":"text","text":"ok"}]}}\n' "$id"
        done"#;
        let server = Server {
            name: "s".into(),
            transport: Transport::Stdio {
                command: "/bin/sh".into(),
                args: vec!["-c".into(), script.into(), log.display().to_string()],
                env: BTreeMap::new(),
                cwd: None,
            },
            sandbox: None,
        };
        let mut client = Client::start(&server).await.unwrap();
        client.call_timeout = Duration::from_millis(200);
        let slow = client.call("slow", json!({})).await;
        assert!(slow.is_error && slow.text.contains("no answer"), "{slow:?}");
        client.call_timeout = CALL_TIMEOUT;
        assert_eq!(client.call("fast", json!({})).await.text, "ok");
        let sent = std::fs::read_to_string(&log).unwrap();
        assert!(
            sent.contains(r#""method":"notifications/cancelled""#),
            "{sent}"
        );
        assert!(sent.contains(r#""requestId":3"#), "{sent}");
    }

    #[tokio::test]
    async fn a_line_too_long_is_skipped_whole() {
        let mut input = vec![b'x'; MAX_MESSAGE + 1];
        input.extend_from_slice(b"\nnext\ncut");
        let mut lines = Lines::new(&input[..]);
        assert_eq!(lines.next().await, Some(Err(too_large())));
        assert_eq!(lines.next().await, Some(Ok("next".into())));
        assert_eq!(lines.next().await, None);
    }

    #[test]
    fn mrun_is_this_executable() {
        assert_eq!(program("mrun"), std::env::current_exe().unwrap());
        assert_eq!(program("/bin/sh"), PathBuf::from("/bin/sh"));
    }
}
