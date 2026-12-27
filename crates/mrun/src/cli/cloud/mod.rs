//! `mrun cloud`: remote GPU mode on RunPod.
//!
//! `up` ([`up`]) creates one pod (vLLM image pinned by digest, the agent pinned by sha256, one
//! exposed HTTP port, a random pod token in its env), waits through the phases ([`wait`]) and
//! starts the local relay (`mrun serve --relay`) with the token in the relay's environment only.
//!
//! While `up` waits, a marker (`cloud-starting-<port>.json` in `MRUN_HOME`, its pid and model)
//! tells `mrun launch` to wait for the relay instead of offering a local model.

mod account;
mod agent;
pub mod catalog;
mod logs;
mod plan;
mod status;
mod up;
mod wait;

pub(crate) use logs::save_log;
pub use logs::{LogsArgs, saved_log_path};
pub use status::{DownArgs, ListArgs, ModelsArgs, StatusArgs};

use crate::cli::server::{self, Health};
use crate::errors::{CliError, Code};
use crate::remote;
use account::api_error;
use mrun_runpod::{Client, Pod};
use serde_json::{Value, json};
use std::io::Write;
use std::path::PathBuf;
use std::time::Duration;

/// The vLLM image, pinned by digest (v0.32.0, CUDA 13.0, 2026-10-18). Not the
/// `-cu129` variant: its torchcodec is built for CUDA 13 and vLLM fails at import.
pub const VLLM_IMAGE: &str = "vllm/vllm-openai:v0.32.0@sha256:befccf0e7e4089aa23926bb6f887a85c0d46c2a99e6de5c5ffdf5cb7957c5b34";
/// The image of CPU test pods (the agent serves its stub upstream).
pub const CPU_IMAGE: &str = "python:3.12-slim";
/// Prefix of every pod and volume mrun creates.
pub const PREFIX: &str = "mrun-";

#[derive(Debug, clap::Subcommand)]
pub enum CloudCommand {
    /// Create a pod for a model, wait until it serves, and serve it on 127.0.0.1.
    Up(Box<UpArgs>),
    /// Terminate mrun's pods and stop the local relay.
    Down(DownArgs),
    /// The pod, its cost and the agent's phase.
    Status(StatusArgs),
    /// GPU types with VRAM and prices.
    Gpus(ListArgs),
    /// Curated models with the smallest GPU each fits on, or one Hugging Face repo's.
    Models(ModelsArgs),
    /// The running pod's full log (vLLM's output and the agent's lines).
    Logs(LogsArgs),
    /// Store the RunPod API key in the macOS Keychain (read from stdin, or asked for).
    Login,
    /// Remove the stored RunPod API key from the Keychain.
    Logout,
}

#[derive(Debug, Clone, clap::Args)]
pub struct UpArgs {
    /// Hugging Face repo to serve (see 'mrun cloud models').
    pub model: String,
    /// GPU type, id or display name ('mrun cloud gpus') [default: the cheapest that fits, then
    /// the next ones up to --max-price].
    #[arg(long)]
    pub gpu: Option<String>,
    /// Also look in Community Cloud (cheaper, hosts run by third parties), not only in Secure
    /// Cloud.
    #[arg(long)]
    pub community: bool,
    /// Most $/h to rent at [default: the named --gpu's price, else 1.5 times the cheapest that
    /// fits].
    #[arg(long, value_name = "USD")]
    pub max_price: Option<f64>,
    /// The pod stops itself after this long without a request.
    #[arg(long, default_value = "30m", value_parser = remote::parse_duration)]
    pub idle_stop: Duration,
    /// The pod stops itself after this long regardless.
    #[arg(long, default_value = "8h", value_parser = remote::parse_duration)]
    pub max_runtime: Duration,
    /// Context in tokens [default: the catalog's, else 65,536].
    #[arg(long)]
    pub max_model_len: Option<u32>,
    /// Most requests vLLM runs at once (hybrid models fail to start above their Mamba cache
    /// blocks).
    #[arg(long, value_name = "N", default_value_t = crate::agent::DEFAULT_MAX_NUM_SEQS,
        value_parser = clap::value_parser!(u32).range(1..))]
    pub max_num_seqs: u32,
    /// vLLM tool-call parser [default: the catalog's, else hermes].
    #[arg(long)]
    pub tool_parser: Option<String>,
    /// vLLM reasoning parser [default: the catalog's].
    #[arg(long)]
    pub reasoning_parser: Option<String>,
    /// Port of the local server on 127.0.0.1.
    #[arg(long, env = "MRUN_PORT", default_value_t = crate::cli::serve::DEFAULT_PORT)]
    pub port: u16,
    /// Cache the weights on a network volume in this data center (e.g. EU-RO-1); the pod then
    /// runs there.
    #[arg(long, value_name = "DC")]
    pub volume_dc: Option<String>,
    /// Leave a pod whose model failed to start running, for inspection.
    #[arg(long)]
    pub keep_on_error: bool,
    /// Print the pod's full log (vLLM's output) live while it starts.
    #[arg(long, short = 'v')]
    pub verbose: bool,
    /// Progress as JSON lines on stdout (`step` events, then `done`); needs `--yes`.
    #[arg(long)]
    pub json: bool,
    /// Do not ask.
    #[arg(long, short = 'y')]
    pub yes: bool,
    /// Upload this local Linux build of mrun as the agent (a development build has no release
    /// asset for the pod to fetch).
    #[arg(long, value_name = "PATH", hide = true)]
    pub agent_file: Option<PathBuf>,
    /// A CPU pod ($0.06/h) for the transport checks: with the model `stub` its agent serves a fake
    /// model; with another model vLLM fails to start (the failure path).
    #[arg(long, hide = true)]
    pub cpu: bool,
}

pub fn run(command: CloudCommand) -> u8 {
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => return CliError::new(Code::Internal, error.to_string()).report(),
    };
    let result = runtime.block_on(async move {
        match command {
            CloudCommand::Up(args) => up::up(*args).await,
            CloudCommand::Down(args) => status::down(args).await,
            CloudCommand::Status(args) => status::status(args).await,
            CloudCommand::Gpus(args) => status::gpus(args).await,
            CloudCommand::Models(args) => status::models(args).await,
            CloudCommand::Logs(args) => logs::logs(args).await,
            CloudCommand::Login => account::login().await,
            CloudCommand::Logout => account::logout(),
        }
    });
    crate::cli::exit(result)
}

/// Prints a line on stderr, also with `--quiet`. Unlike `eprintln!` it does not panic when the
/// terminal is gone, so what a run rented is still given back.
fn note(message: &str) {
    let _ = writeln!(std::io::stderr(), "{message}");
}

/// Pods mrun created (name prefix) that are not terminated.
async fn mrun_pods(client: &Client) -> Result<Vec<Pod>, CliError> {
    Ok(client
        .list_pods()
        .await
        .map_err(api_error)?
        .into_iter()
        .filter(|p| p.name.starts_with(PREFIX) && p.status != "TERMINATED")
        .collect())
}

/// What a pod computes on, for status: RunPod's GPU type, else the GPU `cloud up` chose (the
/// API omits the GPU of a stopped pod, and of one still starting), "CPU" only for CPU pods, else
/// "GPU unknown".
fn pod_compute(pod: &Pod) -> String {
    if let Some(gpu) = &pod.gpu {
        return gpu.id.clone();
    }
    if pod.cpu.is_some() {
        return "CPU".into();
    }
    match pod.env.get("MRUN_GPU").filter(|g| !g.is_empty()) {
        Some(gpu) if gpu.starts_with("CPU") => "CPU".into(),
        Some(gpu) => gpu.clone(),
        None => "GPU unknown".into(),
    }
}

/// `mrun-<repo name>` in lowercase with `[a-z0-9-]` only.
pub fn slug(repo: &str) -> String {
    let name = repo.rsplit('/').next().unwrap_or(repo).to_ascii_lowercase();
    let cleaned: String = name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    format!("{PREFIX}{}", cleaned.trim_matches('-'))
}

/// An HTTP client for the pod's proxy URL.
fn http() -> reqwest::Client {
    reqwest::Client::builder()
        .user_agent(mrun_runpod::USER_AGENT)
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(20))
        .build()
        .unwrap_or_default()
}

/// `GET <base><path>` with the pod token: status and JSON body (`Null` when not JSON).
async fn agent_get(
    http: &reqwest::Client,
    base: &str,
    path: &str,
    token: &str,
) -> Option<(u16, Value)> {
    let response = http
        .get(format!("{base}{path}"))
        .bearer_auth(token)
        .send()
        .await
        .ok()?;
    let status = response.status().as_u16();
    let body = response.json::<Value>().await.unwrap_or(Value::Null);
    Some((status, body))
}

/// The pod token `up` put in the pod's environment.
fn token_of(pod: &Pod) -> String {
    pod.env.get("MRUN_POD_TOKEN").cloned().unwrap_or_default()
}

/// The agent URL of the relay on `port`, if a relay runs there.
fn local_relay(port: u16) -> Option<String> {
    if server::health(port) == Health::Down {
        return None;
    }
    let (_, status) = server::request(port, "GET", "/mrun/status").ok()?;
    status["pod"]["url"].as_str().map(str::to_string)
}

/// A `cloud up` that is starting a pod for a port: its model and pid.
#[derive(Clone, Debug, PartialEq)]
pub struct Starting {
    pub model: String,
    pub pid: u32,
}

fn starting_file(port: u16) -> PathBuf {
    crate::cli::mrun_home().join(format!("cloud-starting-{port}.json"))
}

/// The `cloud up` starting a pod for `port`, if one runs (a marker left by a killed one is
/// ignored: its pid is no mrun process).
pub fn starting(port: u16) -> Option<Starting> {
    read_starting(&starting_file(port)).filter(|s| crate::cli::stop::is_mrun_process(s.pid))
}

fn read_starting(path: &std::path::Path) -> Option<Starting> {
    let value: Value = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
    Some(Starting {
        model: value["model"].as_str()?.to_string(),
        pid: u32::try_from(value["pid"].as_u64()?).ok()?,
    })
}

/// The marker of a starting `cloud up`, removed when `up` returns (ready, failed or interrupted).
struct StartingMark(PathBuf);

impl StartingMark {
    fn at(path: PathBuf, model: &str) -> Self {
        let body = json!({"model": model, "pid": std::process::id()}).to_string();
        if let Err(e) = crate::util::write_private(&path, body.as_bytes()) {
            note(&format!("warning: could not write {}: {e}", path.display()));
        }
        Self(path)
    }
}

impl Drop for StartingMark {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gpu_pod_is_never_labelled_cpu() {
        let mut pod = Pod {
            gpu: Some(mrun_runpod::PodGpu {
                id: "NVIDIA RTX PRO 6000 Blackwell Workstation Edition".into(),
                ..Default::default()
            }),
            ..Pod::default()
        };
        assert_eq!(
            pod_compute(&pod),
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
        );
        // Stopped: RunPod omits the GPU; the one `cloud up` chose is in the pod's env.
        pod.gpu = None;
        pod.env.insert(
            "MRUN_GPU".into(),
            "NVIDIA RTX PRO 6000 Blackwell Server Edition".into(),
        );
        assert_eq!(
            pod_compute(&pod),
            "NVIDIA RTX PRO 6000 Blackwell Server Edition"
        );
        pod.env.clear();
        assert_eq!(pod_compute(&pod), "GPU unknown");
        pod.env
            .insert("MRUN_GPU".into(), "CPU (cpu3c, 2 vCPU)".into());
        assert_eq!(pod_compute(&pod), "CPU");
        let cpu = Pod {
            cpu: Some(Default::default()),
            ..Pod::default()
        };
        assert_eq!(pod_compute(&cpu), "CPU");
    }

    #[test]
    fn the_starting_marker_names_model_and_pid_and_goes_with_up() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("cloud-starting-8484.json");
        {
            let _mark = StartingMark::at(path.clone(), "Qwen/Qwen3-Coder-Next-FP8");
            assert_eq!(
                read_starting(&path),
                Some(Starting {
                    model: "Qwen/Qwen3-Coder-Next-FP8".into(),
                    pid: std::process::id(),
                })
            );
        }
        assert!(!path.exists(), "removed when up returns");
        std::fs::write(&path, "{}").unwrap();
        assert_eq!(read_starting(&path), None);
    }

    #[test]
    fn the_vllm_image_is_pinned_by_digest() {
        assert!(VLLM_IMAGE.contains("@sha256:"));
    }

    #[test]
    fn pod_names_are_slugs_with_the_prefix() {
        assert_eq!(slug("Qwen/Qwen3.6-35B-A3B-FP8"), "mrun-qwen3-6-35b-a3b-fp8");
        assert_eq!(slug("stub"), "mrun-stub");
    }

    #[derive(clap::Parser)]
    struct Up {
        #[command(flatten)]
        args: UpArgs,
    }

    /// `mrun cloud up <argv>`, parsed.
    pub(super) fn up_args(argv: &[&str]) -> UpArgs {
        use clap::Parser;
        Up::try_parse_from([&["up"], argv].concat()).unwrap().args
    }
}
