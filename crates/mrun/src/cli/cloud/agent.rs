//! What a pod runs first: the bootstrap, the agent it gets (this version's release asset or an
//! uploaded build) and the environment both read.

use super::{UpArgs, http};
use crate::errors::{CliError, Code};
use crate::remote::AGENT_PORT;
use crate::util::hex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::time::Duration;

/// The bootstrap the pod runs first (fetch or receive the agent, check it, run it).
const BOOTSTRAP: &str = include_str!("bootstrap.py");
/// The pod stops itself when it has no agent after this long, whatever became of this Mac.
const BOOTSTRAP_LIMIT: Duration = Duration::from_secs(10 * 60);

/// How the pod gets the agent.
#[derive(Debug)]
pub(super) enum AgentSource {
    Url { url: String, sha256: String },
    File { bytes: Vec<u8>, sha256: String },
}

impl AgentSource {
    pub(super) fn sha256(&self) -> &str {
        match self {
            Self::Url { sha256, .. } | Self::File { sha256, .. } => sha256,
        }
    }
}

/// The release asset of this version (adds it to releases).
fn release_url() -> String {
    let v = env!("CARGO_PKG_VERSION");
    format!(
        "https://github.com/hupe1980/mrun/releases/download/v{v}/mrun-{v}-x86_64-unknown-linux-gnu"
    )
}

pub(super) async fn agent_source(args: &UpArgs) -> Result<AgentSource, CliError> {
    if let Some(path) = &args.agent_file {
        let bytes = std::fs::read(path).map_err(|e| {
            CliError::new(
                Code::InvalidArguments,
                format!("cannot read {}: {e}", path.display()),
            )
        })?;
        if bytes.get(..4) != Some(b"\x7fELF") {
            return Err(CliError::new(
                Code::InvalidArguments,
                format!("{} is not a Linux executable", path.display()),
            )
            .hint("cargo zigbuild --release --target x86_64-unknown-linux-gnu.2.28 --no-default-features -p mrun"));
        }
        let sha256 = hex(&Sha256::digest(&bytes));
        return Ok(AgentSource::File { bytes, sha256 });
    }
    let url = release_url();
    let missing = || {
        CliError::new(
            Code::Network,
            format!(
                "no agent release asset for mrun {} ({url})",
                env!("CARGO_PKG_VERSION")
            ),
        )
        .hint("a development build has no release asset: pass --agent-file with a Linux build (see the cloud docs)")
    };
    let text = http()
        .get(format!("{url}.sha256"))
        .send()
        .await
        .ok()
        .filter(|r| r.status().is_success())
        .ok_or_else(missing)?
        .text()
        .await
        .map_err(|_| missing())?;
    let sha256 = text
        .split_whitespace()
        .next()
        .filter(|s| s.len() == 64)
        .ok_or_else(missing)?
        .to_ascii_lowercase();
    Ok(AgentSource::Url { url, sha256 })
}

/// What the pod's environment carries (data model: pod env).
pub(super) struct PodEnv<'a> {
    pub(super) token: &'a str,
    pub(super) model: &'a str,
    pub(super) max_model_len: u32,
    pub(super) max_num_seqs: u32,
    pub(super) tool_parser: &'a str,
    pub(super) reasoning_parser: Option<&'a str>,
    pub(super) idle_stop: Duration,
    pub(super) max_runtime: Duration,
    pub(super) source: &'a AgentSource,
    pub(super) stub: bool,
    pub(super) volume: bool,
    /// The model's own vLLM environment and flags (catalog).
    pub(super) vllm_env: &'a [(&'static str, &'static str)],
    pub(super) vllm_args: &'a [&'static str],
    /// `--keep-on-error`: a failed pod is not stopped early (only the idle stop applies).
    pub(super) keep_on_error: bool,
}

/// The bootstrap with its constants: RunPod's v2 API (the pod stops itself there, with the
/// pod-scoped key RunPod injects) and how long it may take to start the agent.
fn bootstrap(v2: &str, limit: Duration) -> String {
    BOOTSTRAP
        .replace("@USER_AGENT@", mrun_runpod::USER_AGENT)
        .replace("@V2@", v2)
        .replace("@LIMIT@", &limit.as_secs_f64().to_string())
}

/// The pod's environment. It never holds the account key: RunPod injects the pod's
/// own scoped key for self-stop.
pub(super) fn pod_env(spec: &PodEnv) -> BTreeMap<String, String> {
    let mut env = BTreeMap::from([
        ("MRUN_POD_TOKEN".to_string(), spec.token.to_string()),
        ("MRUN_MODEL".to_string(), spec.model.to_string()),
        (
            "MRUN_MAX_MODEL_LEN".to_string(),
            spec.max_model_len.to_string(),
        ),
        (
            "MRUN_MAX_NUM_SEQS".to_string(),
            spec.max_num_seqs.to_string(),
        ),
        ("MRUN_TOOL_PARSER".to_string(), spec.tool_parser.to_string()),
        (
            "MRUN_IDLE_STOP".to_string(),
            format!("{}s", spec.idle_stop.as_secs()),
        ),
        (
            "MRUN_MAX_RUNTIME".to_string(),
            format!("{}s", spec.max_runtime.as_secs()),
        ),
        ("MRUN_AGENT_PORT".to_string(), AGENT_PORT.to_string()),
        (
            "MRUN_AGENT_SHA256".to_string(),
            spec.source.sha256().to_string(),
        ),
        (
            "MRUN_BOOTSTRAP".to_string(),
            bootstrap(&mrun_runpod::Endpoints::default().v2, BOOTSTRAP_LIMIT),
        ),
    ]);
    if let Some(parser) = spec.reasoning_parser {
        env.insert("MRUN_REASONING_PARSER".into(), parser.to_string());
    }
    if let AgentSource::Url { url, .. } = spec.source {
        env.insert("MRUN_AGENT_URL".into(), url.clone());
    }
    if spec.stub {
        env.insert("MRUN_AGENT_STUB".into(), "true".into());
    }
    if spec.volume {
        env.insert("HF_HOME".into(), "/workspace/hf".into());
    }
    if spec.keep_on_error {
        env.insert("MRUN_FAILED_STOP".into(), "0s".into());
    }
    for (name, value) in spec.vllm_env {
        env.insert(name.to_string(), value.to_string());
    }
    if !spec.vllm_args.is_empty() {
        env.insert(
            "MRUN_VLLM_ARGS".into(),
            serde_json::to_string(spec.vllm_args).unwrap_or_default(),
        );
    }
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pod_env_carries_the_token_but_never_the_account_key() {
        let source = AgentSource::File {
            bytes: vec![],
            sha256: "ab".repeat(32),
        };
        let env = pod_env(&PodEnv {
            token: "t0ken",
            model: "Qwen/Qwen3-4B-Instruct-2507",
            max_model_len: 65_536,
            max_num_seqs: 16,
            tool_parser: "hermes",
            reasoning_parser: None,
            idle_stop: Duration::from_secs(600),
            max_runtime: Duration::from_secs(3600),
            source: &source,
            stub: false,
            volume: false,
            vllm_env: &[("VLLM_PLE_CPU_OFFLOAD", "1")],
            vllm_args: &["--gpu-memory-utilization", "0.92"],
            keep_on_error: false,
        });
        assert_eq!(env["MRUN_POD_TOKEN"], "t0ken");
        assert_eq!(env["MRUN_IDLE_STOP"], "600s");
        assert_eq!(env["MRUN_MAX_NUM_SEQS"], "16");
        assert_eq!(env["MRUN_AGENT_SHA256"], "ab".repeat(32));
        assert!(!env.contains_key("MRUN_AGENT_URL") && !env.contains_key("MRUN_AGENT_STUB"));
        assert!(!env.contains_key("RUNPOD_API_KEY"));
        // The values never carry a key either (the account key is only inside `Client`).
        let all: String = env.values().cloned().collect();
        assert!(!all.contains("rpa_"), "no RunPod key format in the pod env");
        assert!(env["MRUN_BOOTSTRAP"].contains(mrun_runpod::USER_AGENT));
        assert_eq!(env["VLLM_PLE_CPU_OFFLOAD"], "1");
        assert!(
            !env.contains_key("MRUN_FAILED_STOP"),
            "the agent's default applies"
        );
        assert_eq!(
            env["MRUN_VLLM_ARGS"],
            r#"["--gpu-memory-utilization","0.92"]"#
        );
    }

    #[test]
    fn a_catalog_model_can_give_its_load_more_time() {
        let flash = super::super::catalog::find("primitive-ai/Qwen3.8-Flash-Next-NVFP4").unwrap();
        assert!(flash.vllm_env.contains(&("MRUN_LOAD_STALL", "30m")));
    }

    /// Runs the bootstrap as the pod does, with `script` as the agent of a RunPod whose v2 API
    /// is `v2`. The agent file is the real `/tmp/mrun-agent`, so the constant is replaced.
    #[cfg(unix)]
    fn run_bootstrap(
        dir: &std::path::Path,
        v2: &str,
        limit: Duration,
        sha256: &str,
    ) -> (std::process::Child, u16) {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .and_then(|l| l.local_addr())
            .unwrap()
            .port();
        let code =
            bootstrap(v2, limit).replace("/tmp/mrun-agent", dir.join("agent").to_str().unwrap());
        assert!(!code.contains('@'), "every constant is filled in");
        let child = std::process::Command::new("python3")
            .args(["-c", "import os; exec(os.environ['MRUN_BOOTSTRAP'])"])
            .env("MRUN_BOOTSTRAP", code)
            .env("MRUN_AGENT_SHA256", sha256)
            .env("MRUN_AGENT_PORT", port.to_string())
            .env("MRUN_POD_TOKEN", "t0ken")
            .env("RUNPOD_POD_ID", "pod1")
            .env("RUNPOD_API_KEY", "pod-key")
            .env("NO_PROXY", "*")
            .env_remove("MRUN_AGENT_URL")
            .spawn()
            .unwrap();
        (child, port)
    }

    /// A v2 API that reports each `POST /pods/<id>/action`: its path, key and body.
    #[cfg(unix)]
    async fn stop_api() -> (String, tokio::sync::mpsc::UnboundedReceiver<String>) {
        use axum::http::{HeaderMap, Uri};
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let app = axum::Router::new().fallback(
            move |uri: Uri, headers: HeaderMap, body: String| async move {
                let key = headers["authorization"].to_str().unwrap().to_string();
                let _ = tx.send(format!("{uri} {key} {body}"));
            },
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        (base, rx)
    }

    #[cfg(unix)]
    const STOPPED: &str = r#"/pods/pod1/action Bearer pod-key {"action":"stop"}"#;

    #[cfg(unix)]
    #[tokio::test]
    async fn a_pod_that_never_gets_its_agent_stops_itself() {
        let dir = tempfile::tempdir().unwrap();
        let (v2, mut stops) = stop_api().await;
        let (mut child, port) =
            run_bootstrap(dir.path(), &v2, Duration::from_secs(2), &"ab".repeat(32));
        let base = format!("http://127.0.0.1:{port}");
        let mut seen = Vec::new();
        for _ in 0..600 {
            if let Some((200, body)) =
                super::super::agent_get(&http(), &base, "/health", "t0ken").await
            {
                let status = body["status"].as_str().unwrap().to_string();
                if seen.last() != Some(&status) {
                    seen.push(status);
                }
                if seen.len() == 2 {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        let stop = tokio::time::timeout(Duration::from_secs(30), stops.recv()).await;
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(seen, ["bootstrap", "failed"]);
        assert_eq!(stop.unwrap().unwrap(), STOPPED);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_uploaded_agent_is_checked_and_run_and_the_pod_stops_when_it_exits() {
        let dir = tempfile::tempdir().unwrap();
        let (v2, mut stops) = stop_api().await;
        let ran = dir.path().join("ran");
        let script = format!("#!/bin/sh\necho $1 > {}\nexit 3\n", ran.display());
        let sha256 = hex(&Sha256::digest(script.as_bytes()));
        let (mut child, port) = run_bootstrap(dir.path(), &v2, Duration::from_secs(20), &sha256);
        let put = |body: String, token: &'static str| {
            http()
                .put(format!("http://127.0.0.1:{port}/mrun/agent"))
                .bearer_auth(token)
                .body(body)
                .send()
        };
        let mut wrong = put("other".into(), "t0ken").await;
        for _ in 0..600 {
            if wrong.is_ok() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
            wrong = put("other".into(), "t0ken").await;
        }
        let refused = put(script.clone(), "wrong").await;
        let right = put(script, "t0ken").await;
        let stop = tokio::time::timeout(Duration::from_secs(30), stops.recv()).await;
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(wrong.unwrap().status(), 400);
        assert_eq!(refused.unwrap().status(), 401);
        assert_eq!(right.unwrap().status(), 200);
        assert_eq!(std::fs::read_to_string(ran).unwrap(), "agent\n");
        assert_eq!(stop.unwrap().unwrap(), STOPPED);
    }
}
