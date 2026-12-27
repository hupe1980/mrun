//! mrun's own tools: a stdio MCP server in the binary. `workspace` reads, writes,
//! edits, finds and runs in one folder (every path inside it; mcp.json cages it there too);
//! `fetch` reads public web pages. Any MCP client can start them: `mrun mcp serve workspace --root DIR`.

use reqwest::Url;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

/// A `bash` command's limit.
pub const BASH_TIMEOUT: Duration = Duration::from_secs(120);
/// The most characters a result carries.
pub const MAX_CHARS: usize = 30_000;
/// The most bytes `fetch` reads.
pub const MAX_FETCH: usize = 1 << 20;
const SKIP: [&str; 4] = [".git", "node_modules", "target", ".venv"];

/// Which tools a server offers.
#[derive(Clone, Debug)]
pub enum Kit {
    Workspace(PathBuf),
    /// `allow_local`: also this Mac and the private network.
    Fetch {
        allow_local: bool,
    },
    Search(super::search::Provider),
}

impl Kit {
    pub fn name(&self) -> &'static str {
        match self {
            Kit::Workspace(_) => "workspace",
            Kit::Fetch { .. } => "fetch",
            Kit::Search(_) => "search",
        }
    }

    pub fn tools(&self) -> Value {
        let tool = |name: &str, description: &str, properties: Value, required: &[&str]| {
            json!({
                "name": name,
                "description": description,
                "inputSchema": {"type": "object", "properties": properties, "required": required},
            })
        };
        let s = |d: &str| json!({"type": "string", "description": d});
        let n = |d: &str| json!({"type": "integer", "description": d});
        match self {
            Kit::Workspace(_) => json!([
                tool(
                    "read",
                    "Read a text file of the workspace; lines are numbered.",
                    json!({"path": s("Path, relative to the workspace"), "offset": n("First line (1-based)"), "limit": n("Number of lines (default 2000)")}),
                    &["path"]
                ),
                tool(
                    "write",
                    "Create or overwrite a file of the workspace.",
                    json!({"path": s("Path, relative to the workspace"), "content": s("The whole new content")}),
                    &["path", "content"]
                ),
                tool(
                    "edit",
                    "Replace an exact string in a file. It must occur once, unless all is true.",
                    json!({"path": s("Path, relative to the workspace"), "old": s("The exact text to replace"), "new": s("The replacement"), "all": {"type": "boolean", "description": "Replace every occurrence"}}),
                    &["path", "old", "new"]
                ),
                tool(
                    "glob",
                    "List files matching a glob (`**/*.rs`, `src/*`), newest first.",
                    json!({"pattern": s("Glob, relative to the workspace")}),
                    &["pattern"]
                ),
                tool(
                    "grep",
                    "Search file contents with a regular expression; prints path:line:text.",
                    json!({"pattern": s("Regular expression"), "path": s("Folder or file to search (default the workspace)"), "glob": s("Only files matching this glob")}),
                    &["pattern"]
                ),
                tool(
                    "bash",
                    "Run a shell command in the workspace (120 s at most); prints its output and exit code.",
                    json!({"command": s("The command line")}),
                    &["command"]
                ),
            ]),
            Kit::Fetch { .. } => json!([tool(
                "fetch",
                "Read a web page you have the URL of (http or https) as text; HTML is reduced to its readable text. Without a URL, use search first; for pages that need JavaScript or clicks, use the browser tools. A redirect to another site is returned, not followed: fetch that URL to read it.",
                json!({"url": s("The URL")}),
                &["url"]
            ),]),
            Kit::Search(provider) => json!([tool(
                "search",
                &format!(
                    "Search the web through {} and get up to 8 results with title, URL, date and a passage. Use it when you do not know the URL or need current facts; the year is {}. Then fetch the best result to read it; use the browser tools only for pages that need JavaScript or interaction.",
                    provider.name(),
                    crate::chat::template::Date::server_start().ymd().0
                ),
                json!({"query": s("What to look for, as a description of the page you want"), "count": n("Results, 1-8 (default 8)")}),
                &["query"]
            ),]),
        }
    }

    /// Runs one tool: `Ok` text or `Err` text for an error result.
    pub async fn call(&self, tool: &str, args: &Value) -> Result<String, String> {
        let arg = |k: &str| args[k].as_str().ok_or_else(|| format!("{k} is missing"));
        match (self, tool) {
            (Kit::Workspace(root), "read") => {
                let path = inside(root, arg("path")?)?;
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{}: {e}", shown(root, &path)))?;
                let offset = args["offset"].as_u64().unwrap_or(1).max(1) as usize;
                let limit = args["limit"].as_u64().unwrap_or(2000) as usize;
                let lines: Vec<String> = text
                    .lines()
                    .enumerate()
                    .skip(offset - 1)
                    .take(limit)
                    .map(|(i, l)| format!("{:>6}\t{l}", i + 1))
                    .collect();
                Ok(cut(lines.join("\n"), MAX_CHARS))
            }
            (Kit::Workspace(root), "write") => {
                let path = inside(root, arg("path")?)?;
                let content = arg("content")?;
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                }
                std::fs::write(&path, content)
                    .map_err(|e| format!("{}: {e}", shown(root, &path)))?;
                Ok(format!(
                    "wrote {} ({} bytes)",
                    shown(root, &path),
                    content.len()
                ))
            }
            (Kit::Workspace(root), "edit") => {
                let path = inside(root, arg("path")?)?;
                let (old, new) = (arg("old")?, arg("new")?);
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| format!("{}: {e}", shown(root, &path)))?;
                let count = if old.is_empty() {
                    0
                } else {
                    text.matches(old).count()
                };
                let all = args["all"].as_bool().unwrap_or(false);
                match count {
                    0 => Err(format!(
                        "{}: the text to replace is not there; nothing changed",
                        shown(root, &path)
                    )),
                    n if n > 1 && !all => Err(format!(
                        "{}: the text occurs {n} times; give more context or all: true; nothing changed",
                        shown(root, &path)
                    )),
                    n => {
                        std::fs::write(&path, text.replace(old, new)).map_err(|e| e.to_string())?;
                        Ok(format!("edited {} ({n} replaced)", shown(root, &path)))
                    }
                }
            }
            (Kit::Workspace(root), "glob") => {
                let pattern = arg("pattern")?;
                let mut found: Vec<(std::time::SystemTime, String)> = files(root, root)
                    .into_iter()
                    .filter_map(|p| {
                        let rel = shown(root, &p);
                        glob(pattern, &rel).then(|| {
                            let t = std::fs::metadata(&p)
                                .and_then(|m| m.modified())
                                .unwrap_or(std::time::UNIX_EPOCH);
                            (t, rel)
                        })
                    })
                    .collect();
                found.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
                if found.is_empty() {
                    return Ok("no files match".into());
                }
                let paths: Vec<String> = found.into_iter().map(|(_, p)| p).collect();
                Ok(cut(paths.join("\n"), MAX_CHARS))
            }
            (Kit::Workspace(root), "grep") => {
                let re = regex::Regex::new(arg("pattern")?).map_err(|e| e.to_string())?;
                let start = match args["path"].as_str() {
                    Some(p) => inside(root, p)?,
                    None => root.clone(),
                };
                let only = args["glob"].as_str();
                let mut out = String::new();
                for path in if start.is_file() {
                    vec![start]
                } else {
                    files(root, &start)
                } {
                    let rel = shown(root, &path);
                    if only.is_some_and(|g| !glob(g, &rel) && !glob(g, file_name(&rel))) {
                        continue;
                    }
                    let Ok(text) = std::fs::read_to_string(&path) else {
                        continue;
                    };
                    for (i, line) in text.lines().enumerate() {
                        if re.is_match(line) {
                            out.push_str(&format!("{rel}:{}:{line}\n", i + 1));
                            if out.len() > MAX_CHARS {
                                return Ok(cut(out, MAX_CHARS));
                            }
                        }
                    }
                }
                Ok(if out.is_empty() {
                    "no matches".into()
                } else {
                    out
                })
            }
            (Kit::Workspace(root), "bash") => bash(root, arg("command")?, BASH_TIMEOUT).await,
            (Kit::Fetch { allow_local }, "fetch") => fetch(arg("url")?, *allow_local).await,
            (Kit::Search(provider), "search") => {
                let query = arg("query")?.trim();
                if query.is_empty() {
                    return Err("query is empty".into());
                }
                let count = args["count"]
                    .as_u64()
                    .map_or(super::search::MAX_RESULTS, |c| c as usize);
                let hits = provider.search(query, count).await?;
                Ok(cut(super::search::render(query, &hits), MAX_CHARS))
            }
            _ => Err(format!("no tool {tool}")),
        }
    }
}

/// `path` inside `root` (relative to it, or absolute within it), symlinks resolved: `..`, an
/// absolute path elsewhere or a link out of the root is refused.
pub fn inside(root: &Path, path: &str) -> Result<PathBuf, String> {
    let root = root
        .canonicalize()
        .map_err(|e| format!("{}: {e}", root.display()))?;
    let given = Path::new(path);
    let joined = if given.is_absolute() {
        given.to_path_buf()
    } else {
        root.join(given)
    };
    // Resolve the deepest part that exists; the rest must not climb.
    let mut existing = joined.as_path();
    let mut rest = Vec::new();
    while !existing.exists() {
        rest.push(existing.file_name().ok_or("not a path")?.to_owned());
        existing = existing.parent().ok_or("not a path")?;
    }
    let mut resolved = existing.canonicalize().map_err(|e| e.to_string())?;
    for part in rest.iter().rev() {
        if Path::new(part)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
        {
            return Err(format!("{path} is outside the workspace"));
        }
        resolved.push(part);
    }
    if resolved.starts_with(&root) {
        Ok(resolved)
    } else {
        Err(format!("{path} is outside the workspace"))
    }
}

fn shown(root: &Path, path: &Path) -> String {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    path.strip_prefix(&root)
        .unwrap_or(path)
        .display()
        .to_string()
}

fn file_name(rel: &str) -> &str {
    rel.rsplit('/').next().unwrap_or(rel)
}

/// The files under `dir` (not following links; skipping `.git`, `node_modules`, `target`).
fn files(root: &Path, dir: &Path) -> Vec<PathBuf> {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let mut out = Vec::new();
    let mut stack = vec![dir.canonicalize().unwrap_or_else(|_| dir.to_path_buf())];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let Ok(kind) = e.file_type() else { continue };
            let path = e.path();
            if kind.is_dir() {
                if !SKIP.iter().any(|s| e.file_name() == *s) {
                    stack.push(path);
                }
            } else if kind.is_file() && path.starts_with(&root) {
                out.push(path);
                if out.len() >= 100_000 {
                    return out;
                }
            }
        }
    }
    out
}

/// A glob over `/`-separated paths: `*` and `?` within a part, `**` over parts.
pub fn glob(pattern: &str, path: &str) -> bool {
    fn part(p: &[u8], s: &[u8]) -> bool {
        match (p.first(), s.first()) {
            (None, None) => true,
            (Some(b'*'), _) => part(&p[1..], s) || (!s.is_empty() && part(p, &s[1..])),
            (Some(b'?'), Some(_)) => part(&p[1..], &s[1..]),
            (Some(a), Some(b)) if a == b => part(&p[1..], &s[1..]),
            _ => false,
        }
    }
    fn parts(p: &[&str], s: &[&str]) -> bool {
        match (p.first(), s.first()) {
            (None, None) => true,
            (Some(&"**"), _) => parts(&p[1..], s) || (!s.is_empty() && parts(p, &s[1..])),
            (Some(a), Some(b)) => part(a.as_bytes(), b.as_bytes()) && parts(&p[1..], &s[1..]),
            _ => false,
        }
    }
    let p: Vec<&str> = pattern.trim_start_matches("./").split('/').collect();
    let s: Vec<&str> = path.split('/').collect();
    parts(&p, &s)
}

/// At most about `max` characters: the start and the end, where errors are, saying so between.
pub(super) fn cut(text: String, max: usize) -> String {
    let count = text.chars().count();
    if count <= max {
        return text;
    }
    let at = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(i, _)| i);
    format!(
        "{}\n[cut at {max} characters]\n{}",
        &text[..at(max / 2)],
        &text[at(count - max / 2)..]
    )
}

/// The start and the end of a command's output, however much it prints.
#[derive(Default)]
struct Output {
    head: Vec<u8>,
    tail: VecDeque<u8>,
}

impl Output {
    /// Kept of each end: more than `MAX_CHARS` of any text.
    const KEEP: usize = 4 * MAX_CHARS;

    fn push(&mut self, bytes: &[u8]) {
        let (head, rest) = bytes.split_at(bytes.len().min(Self::KEEP - self.head.len()));
        self.head.extend_from_slice(head);
        self.tail.extend(rest);
        self.tail
            .drain(..self.tail.len().saturating_sub(Self::KEEP));
    }

    fn text(&mut self) -> String {
        let mut bytes = self.head.clone();
        bytes.extend(self.tail.make_contiguous().iter());
        cut(String::from_utf8_lossy(&bytes).into_owned(), MAX_CHARS)
    }
}

async fn bash(root: &Path, command: &str, limit: Duration) -> Result<String, String> {
    let mut child = tokio::process::Command::new("/bin/sh")
        .arg("-c")
        .arg(command)
        .current_dir(root)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .process_group(0)
        .spawn()
        .map_err(|e| e.to_string())?;
    let pid = child.id();
    // The whole group: the command and what it started (killed while its leader is unreaped).
    let end_group = || {
        if let Some(pid) = pid {
            kill_group(pid);
        }
    };
    let output = Arc::new(Mutex::new(Output::default()));
    let mut readers = tokio::task::JoinSet::new();
    let mut read = |mut pipe: Box<dyn tokio::io::AsyncRead + Unpin + Send>| {
        let output = output.clone();
        readers.spawn(async move {
            let mut buf = [0; 8192];
            while let Ok(n @ 1..) = tokio::io::AsyncReadExt::read(&mut pipe, &mut buf).await {
                output
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(&buf[..n]);
            }
        });
    };
    if let (Some(out), Some(err)) = (child.stdout.take(), child.stderr.take()) {
        read(Box::new(out));
        read(Box::new(err));
    }
    let status = match tokio::time::timeout(limit, child.wait()).await {
        Ok(Ok(status)) => Some(status),
        Ok(Err(e)) => return Err(e.to_string()),
        Err(_) => {
            end_group();
            let _ = child.wait().await;
            None
        }
    };
    // A job left in the background keeps the pipes open: a moment, then it ends too. One that
    // left the group is not waited for: dropping the readers closes the pipes.
    for _ in 0..2 {
        let closed = async { while readers.join_next().await.is_some() {} };
        if tokio::time::timeout(Duration::from_secs(1), closed)
            .await
            .is_ok()
        {
            break;
        }
        end_group();
    }
    drop(readers);
    let text = output.lock().unwrap_or_else(|e| e.into_inner()).text();
    let text = text.trim_end();
    match status {
        None => Err(format!("{text}\n[stopped after {} s]", limit.as_secs())
            .trim_start()
            .to_string()),
        Some(status) => {
            let code = status
                .code()
                .map_or("a signal".to_string(), |c| c.to_string());
            let text = format!("{text}\n[exit {code}]");
            if status.success() {
                Ok(text)
            } else {
                Err(text)
            }
        }
    }
}

/// SIGKILL to the process group `pgid` leads, through `killpg`. Never a `kill` command: on Ubuntu,
/// procps' `kill -9 -<pid>` killed every process of the user (the CI runner's agent with it). A
/// group id of 0 or 1 (this group, everything) is never signalled.
#[allow(unsafe_code)]
fn kill_group(pgid: u32) {
    use std::ffi::c_int;
    unsafe extern "C" {
        fn killpg(pgrp: c_int, sig: c_int) -> c_int;
    }
    const SIGKILL: c_int = 9;
    let Ok(pgid) = c_int::try_from(pgid) else {
        return;
    };
    if pgid > 1 {
        // SAFETY: killpg only sends a signal, to the group of the command this function started.
        unsafe {
            killpg(pgid, SIGKILL);
        }
    }
}

/// The most redirects `fetch` follows on one host.
const MAX_REDIRECTS: usize = 10;

/// A public address: everything `fetch` may connect to without `--allow-local`. Not this Mac,
/// not the private network, not the ranges that lead back to either.
fn is_public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => {
            let [a, b, c, _] = ip.octets();
            !(ip.is_private()
                || ip.is_loopback()
                || ip.is_link_local()
                || ip.is_documentation()
                || matches!(
                    (a, b, c),
                    (0, ..) | (100, 64..=127, _) | (192, 0, 0) | (198, 18 | 19, _)
                )
                || a >= 224)
        }
        IpAddr::V6(ip) => {
            let s = ip.segments();
            let v4 = |hi: u16, lo: u16| {
                let ([a, b], [c, d]) = (hi.to_be_bytes(), lo.to_be_bytes());
                is_public(Ipv4Addr::new(a, b, c, d).into())
            };
            match s {
                // IPv4 in IPv6: mapped, NAT64, 6to4.
                [0, 0, 0, 0, 0, 0xffff, hi, lo] | [0x64, 0xff9b, 0, 0, 0, 0, hi, lo] => v4(hi, lo),
                [0x2002, hi, lo, ..] => v4(hi, lo),
                [0x2001, 0 | 0xdb8, ..] => false,
                _ => s[0] & 0xe000 == 0x2000,
            }
        }
    }
}

const LOCAL_REFUSED: &str = "is on this machine or the private network, which fetch does not read; `mrun mcp serve fetch --allow-local` does";

/// Resolves names to public addresses only. The connection uses what this returns, so a name
/// cannot pass the check with one address and connect to another.
struct PublicOnly;

impl reqwest::dns::Resolve for PublicOnly {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(async move {
            let mut found: Vec<SocketAddr> =
                tokio::net::lookup_host((name.as_str(), 0)).await?.collect();
            found.retain(|a| is_public(a.ip()));
            if found.is_empty() {
                return Err(format!("{} {LOCAL_REFUSED}", name.as_str()).into());
            }
            Ok(Box::new(found.into_iter()) as reqwest::dns::Addrs)
        })
    }
}

async fn fetch(url: &str, allow_local: bool) -> Result<String, String> {
    let parsed = Url::parse(url).map_err(|e| format!("{url}: {e}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err("only http and https URLs".into());
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err("URLs with a user name or password are refused".into());
    }
    // An address needs no resolver (`Url` has normalized its spelling).
    let address: Option<IpAddr> = parsed
        .host_str()
        .and_then(|h| h.trim_matches(['[', ']']).parse().ok());
    if let Some(ip) = address
        && !allow_local
        && !is_public(ip)
    {
        return Err(format!("{ip} {LOCAL_REFUSED}"));
    }
    // The card named this host: redirects stay on it (http → https allowed); another host is
    // returned to the model, so its own call names it.
    let host = parsed.host_str().map(str::to_string);
    let port = parsed.port_or_known_default();
    let policy = reqwest::redirect::Policy::custom(move |attempt| {
        let next = attempt.url();
        let same = next.host_str().map(str::to_string) == host
            && (next.port_or_known_default() == port || next.scheme() == "https");
        if attempt.previous().len() > MAX_REDIRECTS {
            attempt.error("more than 10 redirects")
        } else if same && next.username().is_empty() {
            attempt.follow()
        } else {
            attempt.stop()
        }
    });
    let mut client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .redirect(policy)
        .user_agent(concat!("mrun/", env!("CARGO_PKG_VERSION")));
    if !allow_local {
        // A proxy would look the name up again, unchecked.
        client = client.no_proxy().dns_resolver(PublicOnly);
    }
    let resp = client
        .build()
        .map_err(|e| e.to_string())?
        .get(parsed)
        .send()
        .await
        .map_err(crate::util::why)?;
    let status = resp.status();
    if status.is_redirection()
        && let Some(target) = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .and_then(|l| resp.url().join(l).ok())
    {
        return Ok(format!("redirected to {target}; fetch it to read it"));
    }
    let kind = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let textual = kind.is_empty()
        || kind.starts_with("text/")
        || ["json", "xml", "javascript", "yaml", "toml"]
            .iter()
            .any(|t| kind.contains(t));
    if !textual {
        return Err(format!("{kind} is not text"));
    }
    let mut body = Vec::new();
    let mut stream = resp.bytes_stream();
    use futures_util::StreamExt;
    while let Some(chunk) = stream.next().await {
        body.extend_from_slice(&chunk.map_err(|e| e.to_string())?);
        if body.len() >= MAX_FETCH {
            body.truncate(MAX_FETCH);
            break;
        }
    }
    let raw = String::from_utf8_lossy(&body);
    let text = if kind.contains("html") || (kind.is_empty() && raw.contains("<html")) {
        readable(&raw)
    } else {
        raw.into_owned()
    };
    let text = cut(text, MAX_CHARS);
    if status.is_success() {
        Ok(text)
    } else {
        Err(format!("HTTP {}\n{text}", status.as_u16()))
    }
}

/// The readable text of an HTML page: no scripts, styles or tags; paragraphs kept.
pub fn readable(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let mut out = String::new();
    let mut i = 0;
    let bytes = html.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &lower[i..];
            let skip = ["script", "style", "noscript", "svg", "head"]
                .into_iter()
                .find(|t| {
                    rest[1..].starts_with(t)
                        && rest[1 + t.len()..].starts_with(['>', ' ', '\n', '\t'])
                });
            let end = match skip {
                Some(t) => rest
                    .find(&format!("</{t}"))
                    .and_then(|e| rest[e..].find('>').map(|g| e + g)),
                None => rest.find('>'),
            };
            let Some(end) = end else { break };
            let tag = &rest[1..end.min(rest.len())];
            if [
                "p", "br", "div", "li", "h1", "h2", "h3", "h4", "tr", "/p", "/div", "/li", "pre",
                "/pre",
            ]
            .iter()
            .any(|t| tag == *t || tag.starts_with(&format!("{t} ")))
            {
                out.push('\n');
            }
            i += end + 1;
        } else {
            let next = html[i..].find('<').map_or(html.len(), |n| i + n);
            out.push_str(&html[i..next]);
            i = next;
        }
    }
    let decoded = out
        .replace("&nbsp;", " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    let mut lines: Vec<String> = Vec::new();
    for line in decoded.lines() {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if !line.is_empty() {
            lines.push(line);
        }
    }
    lines.join("\n").trim().to_string()
}

/// Serves `kit` on stdin and stdout until stdin closes.
pub async fn run(kit: Kit) -> std::io::Result<()> {
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut out = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        let Ok(msg) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        let Some(reply) = answer(&kit, &msg).await else {
            continue;
        };
        out.write_all(format!("{reply}\n").as_bytes()).await?;
        out.flush().await?;
    }
    Ok(())
}

/// The answer to one JSON-RPC message (none for notifications).
pub async fn answer(kit: &Kit, msg: &Value) -> Option<Value> {
    let id = msg.get("id")?.clone();
    let result = match msg["method"].as_str().unwrap_or("") {
        "initialize" => json!({
            "protocolVersion": msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18"),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": format!("mrun-{}", kit.name()), "version": env!("CARGO_PKG_VERSION")},
        }),
        "ping" => json!({}),
        "tools/list" => json!({"tools": kit.tools()}),
        "tools/call" => {
            let name = msg["params"]["name"].as_str().unwrap_or("");
            let (text, is_error) = match kit.call(name, &msg["params"]["arguments"]).await {
                Ok(t) => (t, false),
                Err(t) => (t, true),
            };
            json!({"content": [{"type": "text", "text": text}], "isError": is_error})
        }
        other => {
            return Some(
                json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("no method {other}")}}),
            );
        }
    };
    Some(json!({"jsonrpc": "2.0", "id": id, "result": result}))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOCAL: Kit = Kit::Fetch { allow_local: true };

    #[test]
    fn public_addresses() {
        for ip in [
            "93.184.215.14",
            "1.1.1.1",
            "2606:4700::1111",
            "64:ff9b::101:101",
            "::ffff:1.1.1.1",
        ] {
            assert!(is_public(ip.parse().unwrap()), "{ip}");
        }
        for ip in [
            "127.0.0.1",
            "0.0.0.0",
            "10.0.0.1",
            "172.16.3.4",
            "192.168.1.1",
            "169.254.169.254",
            "100.64.0.1",
            "192.0.0.8",
            "198.18.0.1",
            "224.0.0.1",
            "255.255.255.255",
            "::1",
            "::",
            "fe80::1",
            "fd00::1",
            "ff02::1",
            "::ffff:127.0.0.1",
            "::ffff:10.0.0.1",
            "64:ff9b::a00:1",
            "2002:7f00:1::",
            "::7f00:1",
            "2001:db8::1",
        ] {
            assert!(!is_public(ip.parse().unwrap()), "{ip}");
        }
    }

    #[tokio::test]
    async fn fetch_reads_no_local_address_unless_allowed() {
        let app = axum::Router::new().fallback(|| async { "admin page" });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await });
        let public = Kit::Fetch { allow_local: false };
        // A literal address in its odd spellings too, and a name that resolves to one.
        for host in [
            "127.0.0.1",
            "2130706433",
            "0x7f.1",
            "[::ffff:127.0.0.1]",
            "localhost",
        ] {
            let args = json!({"url": format!("http://{host}:{port}/")});
            let refused = public.call("fetch", &args).await.unwrap_err();
            assert!(refused.contains("--allow-local"), "{host}: {refused}");
        }
        let args = json!({"url": format!("http://localhost:{port}/")});
        assert_eq!(LOCAL.call("fetch", &args).await.unwrap(), "admin page");
    }

    #[tokio::test]
    async fn bash_keeps_both_ends_and_never_waits_for_a_job_that_got_away() {
        let (dir, _kit) = kit();
        let long = bash(
            dir.path(),
            "echo first; yes | head -c 50000000; echo; echo last",
            BASH_TIMEOUT,
        )
        .await
        .unwrap();
        assert!(long.starts_with("first\ny\n"), "{}", &long[..20]);
        assert!(long.ends_with("last\n[exit 0]"));
        assert!(long.len() < MAX_CHARS + 100);
        // Its own process group: the kill misses it, and it holds the pipe open.
        let started = std::time::Instant::now();
        let away = bash(
            dir.path(),
            "perl -e 'use POSIX; setsid; sleep 20' & echo done",
            BASH_TIMEOUT,
        )
        .await
        .unwrap();
        assert_eq!(away, "done\n[exit 0]");
        assert!(started.elapsed() < Duration::from_secs(10));
    }

    fn kit() -> (tempfile::TempDir, Kit) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/a.rs"), "fn a() {}\nfn b() {}\n").unwrap();
        let kit = Kit::Workspace(dir.path().to_path_buf());
        (dir, kit)
    }

    #[tokio::test]
    async fn read_write_edit_inside_the_root() {
        let (dir, kit) = kit();
        let got = kit
            .call("read", &json!({"path": "src/a.rs"}))
            .await
            .unwrap();
        assert_eq!(got, "     1\tfn a() {}\n     2\tfn b() {}");
        kit.call("write", &json!({"path": "new/b.txt", "content": "x x"}))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("new/b.txt")).unwrap(),
            "x x"
        );
        let twice = kit
            .call(
                "edit",
                &json!({"path": "new/b.txt", "old": "x", "new": "y"}),
            )
            .await
            .unwrap_err();
        assert!(twice.contains("2 times"), "{twice}");
        let missing = kit
            .call(
                "edit",
                &json!({"path": "new/b.txt", "old": "z", "new": "y"}),
            )
            .await
            .unwrap_err();
        assert!(missing.contains("not there"));
        assert_eq!(
            std::fs::read_to_string(dir.path().join("new/b.txt")).unwrap(),
            "x x",
            "nothing changed"
        );
        kit.call(
            "edit",
            &json!({"path": "new/b.txt", "old": "x", "new": "y", "all": true}),
        )
        .await
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("new/b.txt")).unwrap(),
            "y y"
        );
    }

    #[tokio::test]
    async fn paths_outside_the_root_are_refused() {
        let (dir, kit) = kit();
        let other = tempfile::tempdir().unwrap();
        std::fs::write(other.path().join("secret"), "s").unwrap();
        std::os::unix::fs::symlink(other.path(), dir.path().join("link")).unwrap();
        for path in [
            "../x",
            "src/../../x",
            "link/secret",
            other.path().join("secret").to_str().unwrap(),
        ] {
            let err = kit.call("read", &json!({"path": path})).await.unwrap_err();
            assert!(err.contains("outside the workspace"), "{path}: {err}");
            let err = kit
                .call("write", &json!({"path": path, "content": "x"}))
                .await
                .unwrap_err();
            assert!(err.contains("outside the workspace"), "{path}: {err}");
        }
        assert_eq!(
            std::fs::read_to_string(other.path().join("secret")).unwrap(),
            "s"
        );
        let abs = dir.path().join("src/a.rs");
        assert!(
            kit.call("read", &json!({"path": abs.to_str().unwrap()}))
                .await
                .is_ok(),
            "absolute inside is fine"
        );
    }

    #[tokio::test]
    async fn glob_grep_and_bash() {
        let (dir, kit) = kit();
        std::fs::create_dir_all(dir.path().join("target")).unwrap();
        std::fs::write(dir.path().join("target/x.rs"), "fn a() {}").unwrap();
        assert_eq!(
            kit.call("glob", &json!({"pattern": "**/*.rs"}))
                .await
                .unwrap(),
            "src/a.rs"
        );
        assert_eq!(
            kit.call("grep", &json!({"pattern": "fn b"})).await.unwrap(),
            "src/a.rs:2:fn b() {}\n"
        );
        assert_eq!(
            kit.call("grep", &json!({"pattern": "fn", "glob": "*.md"}))
                .await
                .unwrap(),
            "no matches"
        );
        let out = kit
            .call("bash", &json!({"command": "ls src && pwd"}))
            .await
            .unwrap();
        assert!(
            out.starts_with("a.rs\n") && out.ends_with("[exit 0]"),
            "{out}"
        );
        let failed = kit
            .call("bash", &json!({"command": "echo no >&2; exit 3"}))
            .await
            .unwrap_err();
        assert_eq!(failed, "no\n[exit 3]");
        let slow = bash(
            dir.path(),
            "echo started; sleep 5",
            Duration::from_millis(300),
        )
        .await
        .unwrap_err();
        assert_eq!(slow, "started\n[stopped after 0 s]");
        // A background job does not hold the result back.
        let started = std::time::Instant::now();
        let bg = bash(dir.path(), "sleep 30 & echo done", BASH_TIMEOUT)
            .await
            .unwrap();
        assert_eq!(bg, "done\n[exit 0]");
        assert!(started.elapsed() < Duration::from_secs(10));
        let long = kit
            .call("bash", &json!({"command": "yes | head -c 100000"}))
            .await
            .unwrap();
        assert!(long.contains("[cut at 30000 characters]"));
    }

    #[test]
    fn globs() {
        assert!(glob("**/*.rs", "a.rs"));
        assert!(glob("**/*.rs", "src/x/a.rs"));
        assert!(glob("src/*", "src/a.rs"));
        assert!(!glob("src/*", "src/x/a.rs"));
        assert!(glob("?.md", "a.md"));
        assert!(!glob("*.rs", "src/a.rs"));
    }

    #[test]
    fn html_becomes_readable_text() {
        let html = "<html><head><title>t</title><style>p{}</style></head><body><h1>Hi</h1><script>x()</script><p>a &amp; b</p><p>c</p></body></html>";
        assert_eq!(readable(html), "Hi\na & b\nc");
    }

    #[tokio::test]
    async fn fetch_stays_on_the_host_the_card_named() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        let other_hits = Arc::new(AtomicUsize::new(0));
        let hits = other_hits.clone();
        let other = axum::Router::new().fallback(move || {
            hits.fetch_add(1, Ordering::SeqCst);
            async { "secret admin page" }
        });
        // Another host name for the same machine: the policy compares hosts, not addresses.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let other_addr = format!("localhost:{}", listener.local_addr().unwrap().port());
        tokio::spawn(async move { axum::serve(listener, other).await });
        let target = format!("http://{other_addr}/admin");
        let app = axum::Router::new()
            .route(
                "/",
                axum::routing::get(|| async { axum::response::Redirect::temporary("/end") }),
            )
            .route("/end", axum::routing::get(|| async { "arrived" }))
            .route(
                "/away",
                axum::routing::get(
                    move || async move { axum::response::Redirect::temporary(&target) },
                ),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });
        let get = |path: &str| json!({"url": format!("http://{addr}{path}")});
        assert_eq!(LOCAL.call("fetch", &get("/")).await.unwrap(), "arrived");
        let away = LOCAL.call("fetch", &get("/away")).await.unwrap();
        assert_eq!(
            away,
            format!("redirected to http://{other_addr}/admin; fetch it to read it")
        );
        assert_eq!(
            other_hits.load(Ordering::SeqCst),
            0,
            "the other host is never contacted"
        );
        let creds = LOCAL
            .call("fetch", &json!({"url": format!("http://user:pw@{addr}/")}))
            .await
            .unwrap_err();
        assert!(creds.contains("user name or password"), "{creds}");
    }

    #[test]
    fn the_search_tool_states_the_year_and_the_tiers() {
        let kit = Kit::Search(super::super::search::Provider::new("exa", None, |_| None).unwrap());
        let tools = kit.tools();
        let d = tools[0]["description"].as_str().unwrap();
        assert!(d.contains("the year is 20"), "{d}");
        assert!(d.contains("fetch") && d.contains("browser"), "{d}");
    }

    #[tokio::test]
    async fn an_empty_search_is_an_argument_error() {
        let kit = Kit::Search(super::super::search::Provider::new("exa", None, |_| None).unwrap());
        assert_eq!(
            kit.call("search", &json!({"query": "  "}))
                .await
                .unwrap_err(),
            "query is empty"
        );
    }

    #[tokio::test]
    async fn fetch_reads_a_local_page() {
        let app = axum::Router::new()
            .route(
                "/",
                axum::routing::get(|| async { axum::response::Html("<p>hello</p>") }),
            )
            .route(
                "/bin",
                axum::routing::get(|| async { ([("content-type", "image/png")], vec![0u8; 4]) }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });
        assert_eq!(
            LOCAL
                .call("fetch", &json!({"url": format!("http://{addr}/")}))
                .await
                .unwrap(),
            "hello"
        );
        let bin = LOCAL
            .call("fetch", &json!({"url": format!("http://{addr}/bin")}))
            .await
            .unwrap_err();
        assert!(bin.contains("not text"));
        assert!(
            LOCAL
                .call("fetch", &json!({"url": "file:///etc/passwd"}))
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn speaks_mcp() {
        let (_dir, kit) = kit();
        let init = answer(&kit, &json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}})).await.unwrap();
        assert_eq!(init["result"]["serverInfo"]["name"], "mrun-workspace");
        assert!(
            answer(
                &kit,
                &json!({"jsonrpc": "2.0", "method": "notifications/initialized"})
            )
            .await
            .is_none()
        );
        let list = answer(
            &kit,
            &json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        )
        .await
        .unwrap();
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 6);
        let call = answer(&kit, &json!({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "read", "arguments": {"path": "../x"}}})).await.unwrap();
        assert_eq!(call["result"]["isError"], true);
    }
}
