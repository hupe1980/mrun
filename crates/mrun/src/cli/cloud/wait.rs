//! Waiting for a pod in stages, each with its own limit: a few minutes until anything in it
//! answers (the image pull), then for as long as it makes progress (the weights grow, or vLLM
//! logs something new). What ran out of time was the host, and another one may do.

use super::agent::AgentSource;
use super::{agent_get, http, note};
use crate::cli::info;
use crate::errors::{CliError, Code};
use crate::remote::human_duration;
use serde_json::{Value, json};
use std::io::Write;
use std::time::{Duration, Instant};
use tokio::sync::watch;

/// How long a pod may take.
#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    /// Until the first answer: scheduling and pulling the image (about 10 GB; 5 minutes on a good
    /// host).
    pub(super) start: Duration,
    /// Without an answer after that: a pod that is gone.
    pub(super) answer: Duration,
    /// Between two looks.
    pub(super) poll: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            start: Duration::from_secs(10 * 60),
            answer: Duration::from_secs(5 * 60),
            poll: Duration::from_secs(5),
        }
    }
}

/// How one candidate failed, by what helps.
#[derive(Debug)]
pub(super) enum Failure {
    /// Nothing was rented (sold out) or it cost too much: the next GPU.
    Skip(CliError),
    /// The host is stuck: another host, of this GPU or the next.
    Host(CliError),
    /// The model cannot start; it would not on another host either.
    Model(CliError),
    /// Interrupted, refused, or unclear what is rented.
    Stop(CliError),
}

impl Failure {
    pub(super) fn error(self) -> CliError {
        match self {
            Self::Skip(e) | Self::Host(e) | Self::Model(e) | Self::Stop(e) => e,
        }
    }
}

/// Ctrl-C, SIGTERM, or SIGHUP (a closed terminal) from here on only asks `up` to stop, so what it
/// rented is given back first. Requests to RunPod are never cut off half way.
#[derive(Clone, Debug)]
pub(super) struct Interrupt(watch::Sender<bool>);

impl Interrupt {
    pub(super) fn new() -> Self {
        Self(watch::channel(false).0)
    }

    /// Catches the signals for the rest of the process.
    pub(super) fn listen() -> std::io::Result<Self> {
        use tokio::signal::unix::{SignalKind, signal};
        let this = Self::new();
        for kind in [
            SignalKind::interrupt(),
            SignalKind::terminate(),
            SignalKind::hangup(),
        ] {
            let mut signals = signal(kind)?;
            let raised = this.clone();
            tokio::spawn(async move {
                while signals.recv().await.is_some() {
                    raised.raise();
                }
            });
        }
        Ok(this)
    }

    pub(super) fn raise(&self) {
        if !self.0.send_replace(true) {
            note("stopping; what was rented is given back first");
        }
    }

    pub(super) fn check(&self) -> Result<(), CliError> {
        if *self.0.borrow() {
            Err(CliError::new(Code::InvalidArguments, "interrupted"))
        } else {
            Ok(())
        }
    }

    /// Sleeps `duration`, or fails as soon as interrupted.
    async fn sleep(&self, duration: Duration) -> Result<(), CliError> {
        let mut raised = self.0.subscribe();
        tokio::select! {
            () = tokio::time::sleep(duration) => {}
            _ = raised.wait_for(|raised| *raised) => {}
        }
        self.check()
    }
}

/// What `up` says while it works: lines on stderr, and with `--json` events on stdout.
#[derive(Debug)]
pub(super) struct Progress {
    json: bool,
    /// The weights' size, when the catalog knows it.
    weights: u64,
    start: Instant,
    said: String,
    interrupt: Interrupt,
}

impl Progress {
    pub(super) fn new(json: bool, weights: u64, interrupt: Interrupt) -> Self {
        Self {
            json,
            weights,
            start: Instant::now(),
            said: String::new(),
            interrupt,
        }
    }

    pub(super) fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }

    /// One event line; the reader going away (the window quit) counts as an interruption, so no
    /// pod is left that nobody sees.
    pub(super) fn event(&self, value: Value) {
        if self.json && writeln!(std::io::stdout(), "{value}").is_err() {
            self.interrupt.raise();
        }
    }

    /// A step (`pod`, `agent`, `loading`, `ready`) and its line, once.
    pub(super) fn step(&mut self, step: &str, text: String, bytes: Option<u64>) {
        if self.said == text {
            return;
        }
        info(&format!(
            "  [{}] {text}",
            human_duration(self.elapsed().as_secs())
        ));
        let mut value = json!({"event": "step", "step": step, "text": text});
        if let Some(bytes) = bytes {
            value["bytes"] = json!(bytes);
            if self.weights > 0 {
                value["total"] = json!(self.weights);
            }
        }
        self.event(value);
        self.said = text;
    }
}

/// How the pod at `base` is reached.
#[derive(Debug)]
pub(super) struct Agent<'a> {
    pub(super) base: &'a str,
    pub(super) token: &'a str,
    /// The agent to upload with `--agent-file`.
    pub(super) source: Option<&'a AgentSource>,
}

/// Waits until the agent serves its model.
pub(super) async fn wait_ready(
    agent: &Agent<'_>,
    limits: Limits,
    interrupt: &Interrupt,
    progress: &mut Progress,
) -> Result<(), Failure> {
    let http = http();
    let mut upload = match agent.source {
        Some(AgentSource::File { bytes, .. }) => Some(bytes),
        _ => None,
    };
    let mut answered = Instant::now();
    let mut ever = false;
    // The last sign of progress, and when it changed.
    let mut sign = Value::Null;
    let mut moved = Instant::now();
    let mut shown = 0u64;
    progress.step("pod", "pod scheduled; pulling the image".into(), None);
    loop {
        interrupt.check().map_err(Failure::Stop)?;
        let health = agent_get(&http, agent.base, "/health", agent.token).await;
        let (now, stall) = match health {
            Some((200, body)) if body["status"] == "failed" && body["phase"].is_null() => {
                return Err(Failure::Host(CliError::new(
                    Code::ServerUnreachable,
                    format!(
                        "the pod could not start the agent: {}",
                        body["error"].as_str().unwrap_or("no reason given")
                    ),
                )));
            }
            Some((200, body)) if body["status"] == "bootstrap" => {
                answered = Instant::now();
                if let Some(bytes) = upload {
                    progress.step(
                        "agent",
                        format!("uploading the agent ({:.1} MB)", bytes.len() as f64 / 1e6),
                        None,
                    );
                    match put_agent(agent, bytes).await {
                        Ok(()) => upload = None,
                        Err(why) => progress.step(
                            "agent",
                            format!("agent upload failed ({why}); retrying"),
                            None,
                        ),
                    }
                    answered = Instant::now();
                } else {
                    progress.step("agent", "starting the agent".into(), None);
                }
                (json!({"bootstrap": upload.is_some()}), limits.answer)
            }
            Some((200, body)) if body["phase"].is_string() => {
                match agent_get(&http, agent.base, "/mrun/status", agent.token).await {
                    Some((401, _)) => {
                        return Err(Failure::Stop(CliError::new(
                            Code::Internal,
                            "the agent refused the pod token",
                        )));
                    }
                    Some((200, status)) => {
                        answered = Instant::now();
                        if serving(&status, progress, &mut shown)? {
                            return Ok(());
                        }
                        // The agent gives up on a stalled load itself; this is for one that hangs.
                        let stall = status["load_stall_s"].as_u64().unwrap_or(0) + 60;
                        let sign = json!([status["phase"], status["progress"]]);
                        (sign, Duration::from_secs(stall).max(limits.answer))
                    }
                    _ => (sign.clone(), Duration::MAX),
                }
            }
            _ => (sign.clone(), Duration::MAX),
        };
        ever |= !now.is_null();
        if now != sign {
            sign = now;
            moved = Instant::now();
        }
        let silence = if ever { limits.answer } else { limits.start };
        if answered.elapsed() >= silence || moved.elapsed() >= stall {
            let quiet = human_duration(moved.elapsed().max(answered.elapsed()).as_secs());
            return Err(Failure::Host(CliError::new(
                Code::ServerUnreachable,
                if ever {
                    format!("the pod made no progress for {quiet}")
                } else {
                    format!("the pod did not start within {quiet} (still pulling the image?)")
                },
            )));
        }
        interrupt.sleep(limits.poll).await.map_err(Failure::Stop)?;
    }
}

/// Shows the agent's phase; `true` once it serves.
fn serving(status: &Value, progress: &mut Progress, shown: &mut u64) -> Result<bool, Failure> {
    match status["phase"].as_str() {
        Some("ready") => {
            progress.step(
                "ready",
                format!(
                    "ready: {} ({}, context {})",
                    status["model"].as_str().unwrap_or("?"),
                    status["backend"].as_str().unwrap_or("?"),
                    status["max_model_len"]
                ),
                None,
            );
            Ok(true)
        }
        Some("failed") => {
            for line in status["log_tail"].as_array().into_iter().flatten() {
                note(&format!("    {}", line.as_str().unwrap_or_default()));
            }
            Err(if status["stalled"] == true {
                Failure::Host(CliError::new(
                    Code::ServerUnreachable,
                    "loading the model stalled",
                ))
            } else {
                Failure::Model(
                    CliError::new(
                        Code::Internal,
                        "the remote model failed to start (vLLM's last lines above)",
                    )
                    .hint("--keep-on-error keeps the pod for inspection"),
                )
            })
        }
        Some("stopping") => Err(Failure::Host(CliError::new(
            Code::ServerUnreachable,
            "the pod is stopping",
        ))),
        _ => {
            let bytes = status["weights_bytes"].as_u64().unwrap_or(0);
            if bytes == 0 {
                progress.step("agent", "agent up; vLLM starting".into(), None);
            } else if *shown == 0 || bytes >= *shown + 500_000_000 {
                *shown = bytes;
                progress.step(
                    "loading",
                    format!("loading: {:.1} GB of weights on disk", bytes as f64 / 1e9),
                    Some(bytes),
                );
            }
            Ok(false)
        }
    }
}

async fn put_agent(agent: &Agent<'_>, bytes: &[u8]) -> Result<(), String> {
    let response = reqwest::Client::builder()
        .user_agent(mrun_runpod::USER_AGENT)
        .timeout(Duration::from_secs(8 * 60))
        .build()
        .map_err(|e| e.to_string())?
        .put(format!("{}/mrun/agent", agent.base))
        .bearer_auth(agent.token)
        .body(bytes.to_vec())
        .send()
        .await
        .map_err(|e| e.to_string())?;
    if response.status().is_success() {
        Ok(())
    } else {
        Err(response.status().to_string())
    }
}
