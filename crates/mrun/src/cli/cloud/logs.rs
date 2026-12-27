//! The pod's full log: `cloud logs` reads or follows it, `up --verbose` follows it while
//! the pod starts, and a failed start saves it before the pod goes.

use super::account::client;
use super::{mrun_pods, note, token_of};
use crate::cli::info;
use crate::errors::{CliError, Code};
use crate::remote::AGENT_PORT;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, clap::Args)]
pub struct LogsArgs {
    /// Keep printing new lines until Ctrl-C.
    #[arg(long, short = 'f')]
    pub follow: bool,
    /// Only the last N lines [default: the whole log].
    #[arg(long, short = 'n', value_name = "N")]
    pub lines: Option<usize>,
}

/// A client for log reads and follows (no total timeout; a follow's keepalives come every 10 s).
pub(super) fn stream_http() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(mrun_runpod::USER_AGENT)
        .connect_timeout(Duration::from_secs(10))
        .read_timeout(Duration::from_secs(60))
        .build()
        .unwrap_or_default()
}

/// One `GET /mrun/logs?offset=` read: the bytes and the start, next and end offsets.
async fn read_log(
    http: &reqwest::Client,
    base: &str,
    token: &str,
    offset: u64,
) -> Result<(Vec<u8>, u64, u64, u64), String> {
    let response = http
        .get(format!("{base}/mrun/logs?offset={offset}"))
        .bearer_auth(token)
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if !response.status().is_success() {
        return Err(format!("the agent answered {}", response.status()));
    }
    let header = |name: &str| {
        response
            .headers()
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| v.parse::<u64>().ok())
    };
    let (Some(start), Some(next), Some(end)) = (
        header("x-mrun-log-start"),
        header("x-mrun-log-offset"),
        header("x-mrun-log-end"),
    ) else {
        return Err("the agent has no log route (an older agent?)".into());
    };
    let bytes = response.bytes().await.map_err(|e| e.to_string())?;
    Ok((bytes.to_vec(), start, next, end))
}

/// The log from `offset` to its end (several reads): the bytes, where they start and where
/// they end.
async fn download_log(
    http: &reqwest::Client,
    base: &str,
    token: &str,
    offset: u64,
) -> Result<(Vec<u8>, u64, u64), String> {
    let (mut out, start, mut next, mut end) = read_log(http, base, token, offset).await?;
    while next < end {
        let (bytes, _, n, e) = read_log(http, base, token, next).await?;
        if bytes.is_empty() {
            break;
        }
        out.extend_from_slice(&bytes);
        (next, end) = (n, e);
    }
    Ok((out, start, next))
}

/// Where a failed start's log is saved: `~/.mrun/logs/cloud-<pod id>.log`.
pub fn saved_log_path(pod_id: &str) -> PathBuf {
    let id: String = pod_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-')
        .collect();
    crate::cli::mrun_home()
        .join("logs")
        .join(format!("cloud-{id}.log"))
}

/// The last exception lines of a log (the root cause of a failed start), at most `n`.
fn exception_lines(text: &str, n: usize) -> Vec<String> {
    let lines: Vec<&str> = text
        .lines()
        .filter(|l| crate::agent::vllm::is_error_line(l))
        .collect();
    lines[lines.len().saturating_sub(n)..]
        .iter()
        .map(|l| l.to_string())
        .collect()
}

/// After a failed or interrupted start, before the pod goes: downloads the agent's full log to
/// `path` and prints where it is and its last exception lines. Best effort (at most a minute);
/// returns the path when saved.
pub(crate) async fn save_log(base: &str, token: &str, path: &Path) -> Option<PathBuf> {
    let http = stream_http();
    let downloaded =
        tokio::time::timeout(Duration::from_secs(60), download_log(&http, base, token, 0)).await;
    let bytes = match downloaded {
        Ok(Ok((bytes, ..))) if !bytes.is_empty() => bytes,
        Ok(Ok(_)) => {
            note("the pod's log is empty (the agent did not start)");
            return None;
        }
        Ok(Err(error)) => {
            note(&format!("could not download the pod's log: {error}"));
            return None;
        }
        Err(_) => {
            note("could not download the pod's log within a minute");
            return None;
        }
    };
    if let Err(error) = crate::util::write_private(path, &bytes) {
        note(&format!(
            "could not save the pod's log to {}: {error}",
            path.display()
        ));
        return None;
    }
    let text = String::from_utf8_lossy(&bytes);
    note(&format!(
        "full log ({:.1} MB): {}",
        bytes.len() as f64 / 1e6,
        path.display()
    ));
    let errors = exception_lines(&text, crate::agent::vllm::ERROR_LINES);
    if !errors.is_empty() {
        note("last exception lines:");
        for line in errors {
            note(&format!("    {line}"));
        }
    }
    Some(path.to_path_buf())
}

/// Follows the log from `offset` (`GET /mrun/logs?follow=1`), calling `line` for every line
/// (keepalives skipped); reconnects where it left off. Returns after `give_up` failed
/// connections in a row (never with `None`).
pub(super) async fn follow_log(
    base: String,
    token: String,
    mut offset: u64,
    give_up: Option<u32>,
    mut line: impl FnMut(&str) + Send,
) {
    let http = stream_http();
    let mut failures = 0u32;
    loop {
        let response = http
            .get(format!("{base}/mrun/logs?follow=1&offset={offset}"))
            .bearer_auth(&token)
            .send()
            .await;
        match response {
            Ok(mut response) if response.status().is_success() => {
                failures = 0;
                if let Some(start) = response
                    .headers()
                    .get("x-mrun-log-start")
                    .and_then(|v| v.to_str().ok())
                    .and_then(|v| v.parse().ok())
                {
                    offset = start;
                }
                let mut pending: Vec<u8> = Vec::new();
                while let Ok(Some(chunk)) = response.chunk().await {
                    pending.extend_from_slice(&chunk);
                    while let Some(i) = pending.iter().position(|&b| b == b'\n') {
                        let raw: Vec<u8> = pending.drain(..=i).collect();
                        // An empty line is a keepalive.
                        if raw.len() > 1 {
                            offset += raw.len() as u64;
                            line(String::from_utf8_lossy(&raw[..raw.len() - 1]).trim_end());
                        }
                    }
                }
            }
            _ => failures += 1,
        }
        if give_up.is_some_and(|n| failures >= n) {
            return;
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// `mrun cloud logs`: the running pod's log (all, or the last N lines), then with `-f` new
/// lines until Ctrl-C.
pub(super) async fn logs(args: LogsArgs) -> Result<(), CliError> {
    let client = client()?;
    let pods = mrun_pods(&client).await?;
    let Some(pod) = pods.iter().find(|p| p.is_running()) else {
        return Err(CliError::new(
            Code::InvalidArguments,
            if pods.is_empty() {
                "no mrun pod".to_string()
            } else {
                format!("pod {} is not running", pods[0].id)
            },
        )
        .hint("a failed start's log is saved in ~/.mrun/logs/"));
    };
    let token = token_of(pod);
    let base = client.proxy_url(pod, AGENT_PORT);
    let http = stream_http();
    let unreachable = |error: String| {
        CliError::new(
            Code::ServerUnreachable,
            format!("cannot read the log of pod {}: {error}", pod.id),
        )
        .hint("the agent may still be starting; 'mrun cloud status' shows its phase")
    };
    let (_, _, end, _) = read_log(&http, &base, &token, u64::MAX)
        .await
        .map_err(unreachable)?;
    let (text, next) = match args.lines {
        Some(n) => tail_lines(&http, &base, &token, end, n)
            .await
            .map_err(unreachable)?,
        None => {
            let (bytes, _, next) = download_log(&http, &base, &token, 0)
                .await
                .map_err(unreachable)?;
            (String::from_utf8_lossy(&bytes).into_owned(), next)
        }
    };
    {
        use std::io::Write;
        let mut out = std::io::stdout().lock();
        let _ = out.write_all(text.as_bytes());
        let _ = out.flush();
    }
    if args.follow {
        let follow = follow_log(base.clone(), token, next, Some(5), |line| {
            println!("{line}")
        });
        tokio::select! {
            () = follow => info("the pod's log is no longer reachable"),
            _ = tokio::signal::ctrl_c() => {}
        }
    }
    Ok(())
}

/// The last `n` lines (up to `end` or a little later): reads a window that grows until it
/// holds them. Returns them and the offset after them.
async fn tail_lines(
    http: &reqwest::Client,
    base: &str,
    token: &str,
    end: u64,
    n: usize,
) -> Result<(String, u64), String> {
    let mut window = (n as u64 * 256).max(64 * 1024);
    loop {
        let from = end.saturating_sub(window);
        let (bytes, start, next) = download_log(http, base, token, from).await?;
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let complete = start > from || from == 0;
        let lines: Vec<&str> = text.lines().collect();
        // The first line of a window is partial unless the window starts at the log's start.
        let usable = if complete {
            lines.len()
        } else {
            lines.len().saturating_sub(1)
        };
        if usable >= n || complete {
            let keep = &lines[lines.len() - usable.min(n)..];
            let mut out = keep.join("\n");
            if !out.is_empty() {
                out.push('\n');
            }
            return Ok((out, next));
        }
        window *= 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "0123456789abcdef0123456789abcdef";

    /// The log a failed vLLM start leaves: the root cause, then a long traceback.
    fn failed_log() -> String {
        let mut text = String::new();
        let stamp = "2026-10-19T09:02:22.123Z";
        text.push_str(&format!("{stamp} [agent] starting vllm serve x\n"));
        text.push_str(&format!(
            "{stamp} (EngineCore pid=1) ERROR 10-19 09:02:22 [core.py:1] ValueError: 9.4 GiB KV cache is needed\n"
        ));
        for i in 0..300 {
            text.push_str(&format!("{stamp}   File \"/x.py\", line {i}, in f\n"));
        }
        text.push_str(&format!(
            "{stamp} RuntimeError: Engine core initialization failed. See root cause above.\n"
        ));
        text.push_str(&format!("{stamp} [agent] vllm exited (exit status: 1)\n"));
        text
    }

    /// A mock agent whose `/mrun/logs` pages `log` 1000 bytes at a time (token required).
    async fn failed_agent(log: String) -> String {
        use axum::extract::{Query, State};
        use axum::http::{HeaderMap, StatusCode};
        use axum::response::IntoResponse;
        use axum::routing::get;
        async fn logs(
            State(log): State<std::sync::Arc<String>>,
            headers: HeaderMap,
            Query(query): Query<std::collections::BTreeMap<String, String>>,
        ) -> axum::response::Response {
            if headers.get("authorization").and_then(|v| v.to_str().ok())
                != Some(&format!("Bearer {TOKEN}"))
            {
                return StatusCode::UNAUTHORIZED.into_response();
            }
            let len = log.len() as u64;
            let start = query
                .get("offset")
                .and_then(|o| o.parse::<u64>().ok())
                .unwrap_or(0)
                .min(len);
            let next = (start + 1000).min(len);
            (
                [
                    ("x-mrun-log-start", start.to_string()),
                    ("x-mrun-log-offset", next.to_string()),
                    ("x-mrun-log-end", len.to_string()),
                ],
                log[start as usize..next as usize].to_string(),
            )
                .into_response()
        }
        let app = axum::Router::new()
            .route("/mrun/logs", get(logs))
            .with_state(std::sync::Arc::new(log));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });
        format!("http://{addr}")
    }

    #[tokio::test]
    async fn the_full_log_is_saved_and_its_tail_read_across_pages() {
        let log = failed_log();
        assert!(log.len() > 10_000, "several pages");
        let base = failed_agent(log.clone()).await;
        // What `up` does before terminating the pod.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("logs/cloud-pod1.log");
        assert_eq!(save_log(&base, TOKEN, &path).await, Some(path.clone()));
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            log,
            "the whole log"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        // The root cause is among the exception lines printed, the generic summary is not.
        let errors = exception_lines(&log, crate::agent::vllm::ERROR_LINES);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("ValueError: 9.4 GiB KV cache is needed"));
        // A wrong token saves nothing.
        let other = dir.path().join("logs/other.log");
        assert_eq!(save_log(&base, "wrong", &other).await, None);
        assert!(!other.exists());
        // `cloud logs -n 2`: the last two lines, across pages.
        let http = stream_http();
        let (tail, next) = tail_lines(&http, &base, TOKEN, log.len() as u64, 2)
            .await
            .unwrap();
        let want: Vec<&str> = log.lines().rev().take(2).collect();
        assert_eq!(tail, format!("{}\n{}\n", want[1], want[0]));
        assert_eq!(next, log.len() as u64);
        assert!(saved_log_path("abc123/../x").ends_with("logs/cloud-abc123x.log"));
    }
}
