//! `cloud up`: plan, ask, then rent the first candidate whose pod serves the model. From the
//! answer on nothing that bills is left behind: every path out of [`rent`] but success
//! terminates its pod, signals included, and a create whose answer got lost is looked up by the
//! pod's unique name.

use super::account::{api_error, client};
use super::agent::{AgentSource, PodEnv, agent_source, pod_env};
use super::catalog::{self, Offer};
use super::logs::{follow_log, save_log, saved_log_path};
use super::plan::{Candidate, Consent, Plan, alternatives, consent_lines};
use super::wait::{Agent, Failure, Interrupt, Limits, Progress, wait_ready};
use super::{
    CPU_IMAGE, UpArgs, VLLM_IMAGE, local_relay, mrun_pods, note, pod_compute, slug, token_of,
};
use crate::cli::server::{self, Health};
use crate::cli::{confirm, info};
use crate::errors::{CliError, Code};
use crate::remote::{self, AGENT_PORT, human_duration};
use mrun_runpod::{Client, NetworkVolume, Pod, PodCreate};
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::io::IsTerminal;

use std::time::{Duration, SystemTime};

/// The oldest CUDA version of a host's driver that runs the images.
const MIN_CUDA: &str = "13.0";
/// A network volume's price, $/GB/month (RunPod, 2026-10).
const VOLUME_PRICE_GB_MONTH: f64 = 0.07;
/// Stuck hosts one `cloud up` pays for before it gives up.
const MAX_STUCK: u32 = 3;

pub(super) async fn up(args: UpArgs) -> Result<(), CliError> {
    if args.json && !args.yes {
        return Err(CliError::new(Code::InvalidArguments, "--json needs --yes")
            .hint("JSON output cannot ask for confirmation"));
    }
    let client = client()?;
    let limits = Limits::default();
    let (offer, max_model_len, tool_parser, reasoning_parser) = offer_for(&args);
    let model = args.model.as_str();
    let mut replaces = port_owner(args.port)?;

    // One pod per account (v1): attach to the same model, clear a stopped one away, refuse others.
    let pods = mrun_pods(&client).await?;
    let same = |pod: &&Pod| pod.env.get("MRUN_MODEL").is_some_and(|m| m == model);
    if let Some(pod) = pods.iter().find(|p| !same(p)) {
        return Err(CliError::new(
            Code::InvalidArguments,
            format!(
                "pod {} ({}, {}) already exists; mrun keeps one pod per account",
                pod.id, pod.name, pod.status
            ),
        )
        .hint("'mrun cloud down' terminates it"));
    }
    if let Some(pod) = pods.iter().find(|p| p.is_running()) {
        return attach(&args, &client, pod, limits).await;
    }
    for pod in &pods {
        replaces.push(format!("the stopped pod {} ({})", pod.id, pod.name));
    }

    let plan = if args.cpu {
        Plan::cpu()
    } else {
        let gpus = client.gpu_types().await.map_err(api_error)?;
        if offer.is_none() {
            info(&format!(
                "{model} is not in the catalog: no fit check; context {max_model_len}, tool parser {tool_parser}"
            ));
        }
        Plan::new(&args, offer.as_ref(), &gpus)?
    };
    let source = agent_source(&args).await?;
    let volume = match &args.volume_dc {
        Some(dc) => Some(Volume::find(&client, model, dc, offer.as_ref()).await?),
        None => None,
    };

    // Consent; values from the config file are marked.
    let consent = Consent {
        model,
        plan: &plan,
        community: args.community,
        idle_stop: args.idle_stop,
        max_runtime: args.max_runtime,
        max_model_len,
        max_num_seqs: args.max_num_seqs,
        host_ram: offer.filter(|o| o.host_bytes > 0).map(|o| {
            format!(
                "{:.0} GB of the weights stay in host RAM; the pod gets at least {} GB",
                o.host_bytes as f64 / 1e9,
                o.min_ram_gb
            )
        }),
        image: offer
            .and_then(|o| o.image)
            .map(|image| image.split('@').next().unwrap_or(image).to_string()),
        volume: volume.as_ref().map(Volume::describe),
        replaces,
    };
    let from_file = |arg: &str| crate::config::from_file("cloud up", arg).is_some();
    for line in consent_lines(&consent, &from_file) {
        note(&line);
    }
    if !confirm("Create the pod?", args.yes)? {
        return Err(CliError::new(Code::InvalidArguments, "cancelled"));
    }

    let interrupt = Interrupt::listen()
        .map_err(|e| CliError::new(Code::Internal, format!("cannot catch signals: {e}")))?;
    let _mark = super::StartingMark::at(super::starting_file(args.port), model);
    for pod in &pods {
        client.terminate_pod(&pod.id).await.map_err(api_error)?;
        info(&format!("removed the stopped pod {}", pod.id));
    }
    // A volume this run creates goes again if the start fails, so it never bills by the month
    // for nothing.
    let mut created_volume = None;
    let volume = match volume {
        Some(volume) => {
            let new = volume.existing.is_none();
            let volume = volume.ensure(&client).await?;
            created_volume = new.then(|| volume.id.clone());
            Some(volume)
        }
        None => None,
    };

    let token = remote::random_hex(32).map_err(|e| CliError::new(Code::Internal, e.to_string()))?;
    let env = pod_env(&PodEnv {
        token: &token,
        model,
        max_model_len,
        max_num_seqs: args.max_num_seqs,
        tool_parser: &tool_parser,
        reasoning_parser: reasoning_parser.as_deref(),
        idle_stop: args.idle_stop,
        max_runtime: args.max_runtime,
        source: &source,
        // A CPU pod serves the stub; with another model it starts vLLM, which fails there
        // (the failure path, tested with `--cpu <repo>`).
        stub: args.cpu && model == "stub",
        volume: volume.is_some(),
        vllm_env: offer.map_or(&[], |o| o.vllm_env),
        vllm_args: offer.map_or(&[], |o| o.vllm_args),
        keep_on_error: args.keep_on_error,
    });
    let image = if args.cpu {
        CPU_IMAGE
    } else {
        offer.and_then(|o| o.image).unwrap_or(VLLM_IMAGE)
    };
    let order = Order {
        create: PodCreate {
            name: String::new(),
            image: image.to_string(),
            compute: plan.candidates[0].compute.clone(),
            container_disk_gb: match (&volume, args.cpu) {
                (_, true) => 10,
                (Some(_), _) => 40,
                (None, _) => 40 + offer.map_or(60, |o| o.disk_gb()),
            },
            data_center_ids: volume.iter().map(|v| v.data_center_id.clone()).collect(),
            network_volume_id: volume.map(|v| v.id),
            ports: vec![format!("{AGENT_PORT}/http")],
            env,
            entrypoint: vec![
                "python3".into(),
                "-c".into(),
                "import os; exec(os.environ['MRUN_BOOTSTRAP'])".into(),
            ],
            min_cuda_version: (!args.cpu).then(|| MIN_CUDA.to_string()),
            min_ram_per_gpu_gb: offer.filter(|o| o.min_ram_gb > 0).map(|o| o.min_ram_gb),
            stop_at: None,
        },
        slug: slug(model),
        token,
        source,
        max_price: plan.max_price,
        max_runtime: args.max_runtime,
        keep_on_error: args.keep_on_error,
        verbose: args.verbose,
    };
    debug_assert!(!order.create.env.contains_key(mrun_runpod::KEY_VARIABLE));

    let mut progress = Progress::new(
        args.json,
        offer.map_or(0, |o| o.weights_bytes),
        interrupt.clone(),
    );
    let since = crate::api::sse::unix_now();
    let mut result = rent(
        &client,
        &order,
        &plan.candidates,
        limits,
        &interrupt,
        &mut progress,
        &|pod, candidate, price| {
            serve_locally(
                &args,
                &client.proxy_url(pod, AGENT_PORT),
                pod,
                &order.token,
                (&candidate.id, price),
                Some(since),
            )
        },
    )
    .await;
    if let Err(error) = &mut result {
        if error.hint.is_none()
            && let Some(offer) = offer
            && let Ok(gpus) = client.gpu_types().await
            && let Some(flags) = alternatives(&offer, &gpus, &plan.candidates)
        {
            error.hint = Some(format!("in stock and large enough: {flags}"));
        }
        if let Some(id) = created_volume {
            drop_volume(&client, &id, limits.poll).await;
        }
        progress.event(json!({"event": "error", "message": error.message}));
        return result;
    }
    info(&format!(
        "ready after {}",
        human_duration(progress.elapsed().as_secs())
    ));
    Ok(())
}

/// The model's serving settings: the catalog's, flags override.
fn offer_for(args: &UpArgs) -> (Option<Offer>, u32, String, Option<String>) {
    let offer = if args.cpu {
        (args.model == "stub").then_some(catalog::STUB)
    } else {
        catalog::find(&args.model)
    };
    let len = args
        .max_model_len
        .or(offer.map(|o| o.max_model_len))
        .unwrap_or(65_536);
    let tool = args
        .tool_parser
        .clone()
        .or(offer.map(|o| o.tool_parser.to_string()))
        .unwrap_or_else(|| "hermes".into());
    let reasoning = args
        .reasoning_parser
        .clone()
        .or(offer.and_then(|o| o.reasoning_parser.map(str::to_string)));
    (offer, len, tool, reasoning)
}

/// What the relay will replace on `port`: nothing or an mrun server, which keeps serving until
/// the pod is ready. Another program's port is refused before anything is rented.
fn port_owner(port: u16) -> Result<Vec<String>, CliError> {
    let taken = |what: &str| {
        CliError::new(
            Code::InvalidArguments,
            format!("{what} already uses 127.0.0.1:{port}"),
        )
        .hint("pass --port, or stop it")
    };
    if server::health(port) == Health::Down {
        return match std::net::TcpListener::bind(("127.0.0.1", port)) {
            Ok(_) => Ok(vec![]),
            Err(_) => Err(taken("another program")),
        };
    }
    match server::request(port, "GET", "/mrun/status") {
        Ok((200, status)) if status["pid"].is_u64() => Ok(vec![format!(
            "the local server on 127.0.0.1:{port}{}, once the pod is ready",
            status["model"]["id"]
                .as_str()
                .map(|id| format!(" ({id})"))
                .unwrap_or_default()
        )]),
        _ => Err(taken("another server")),
    }
}

/// A pod that already runs this model: wait for it and serve it here. It is not this run's, so a
/// failure or Ctrl-C leaves it running, and says so.
async fn attach(args: &UpArgs, client: &Client, pod: &Pod, limits: Limits) -> Result<(), CliError> {
    let _mark = super::StartingMark::at(super::starting_file(args.port), &args.model);
    info(&format!(
        "pod {} ({}, ${:.2}/h) already runs {}; attaching",
        pod.id, pod.name, pod.cost_per_hr, args.model
    ));
    let token = token_of(pod);
    let base = client.proxy_url(pod, AGENT_PORT);
    let interrupt = Interrupt::new();
    let mut progress = Progress::new(args.json, 0, interrupt.clone());
    let agent = Agent {
        base: &base,
        token: &token,
        source: None,
    };
    let done = match wait_ready(&agent, limits, &interrupt, &mut progress).await {
        Ok(()) => serve_locally(
            args,
            &base,
            pod,
            &token,
            (&pod_compute(pod), pod.cost_per_hr),
            None,
        )
        .map(|done| progress.event(done)),
        Err(failure) => {
            save_log(&base, &token, &saved_log_path(&pod.id)).await;
            Err(failure.error())
        }
    };
    done.map_err(|error| {
        error.hint(format!(
            "pod {} still runs and bills; 'mrun cloud down' terminates it",
            pod.id
        ))
    })
}

/// What is created, the same for every candidate but the GPU.
#[derive(Debug)]
struct Order {
    create: PodCreate,
    /// The pods' name without its unique end.
    slug: String,
    token: String,
    source: AgentSource,
    max_price: f64,
    max_runtime: Duration,
    keep_on_error: bool,
    verbose: bool,
}

/// Makes a ready pod useful (the local relay); its answer is the `done` event.
type Serve<'a> = &'a dyn Fn(&Pod, &Candidate, f64) -> Result<Value, CliError>;

/// Tries the candidates in order until one serves: a sold-out one costs nothing, a stuck host is
/// given up within minutes, and its GPU gets a second host after the others.
async fn rent(
    client: &Client,
    order: &Order,
    candidates: &[Candidate],
    limits: Limits,
    interrupt: &Interrupt,
    progress: &mut Progress,
    serve: Serve<'_>,
) -> Result<(), CliError> {
    let mut queue: VecDeque<(&Candidate, bool)> = candidates.iter().map(|c| (c, true)).collect();
    let mut stuck = 0;
    let mut last = None;
    while let Some((candidate, again)) = queue.pop_front() {
        interrupt.check()?;
        progress.step(
            "pod",
            format!("renting {} at ${:.2}/h", candidate.name, candidate.price),
            None,
        );
        match attempt(client, order, candidate, limits, interrupt, progress, serve).await {
            Ok(done) => {
                progress.event(done);
                return Ok(());
            }
            Err(Failure::Skip(error)) => {
                info(&format!("  {}: {}", candidate.name, error.message));
                last.get_or_insert(error);
            }
            Err(Failure::Host(error)) => {
                info(&format!("  {}: {}", candidate.name, error.message));
                last = Some(error);
                stuck += 1;
                if stuck == MAX_STUCK {
                    break;
                }
                if again {
                    queue.push_back((candidate, false));
                }
            }
            Err(Failure::Model(error) | Failure::Stop(error)) => return Err(error),
        }
    }
    Err(last.unwrap_or_else(|| CliError::new(Code::Internal, "no GPU to try")))
}

/// Rents `candidate` and serves its model. On any failure the pod is gone when this returns, or
/// the error is [`Failure::Stop`] and names it.
async fn attempt(
    client: &Client,
    order: &Order,
    candidate: &Candidate,
    limits: Limits,
    interrupt: &Interrupt,
    progress: &mut Progress,
    serve: Serve<'_>,
) -> Result<Value, Failure> {
    let unique = remote::random_hex(3)
        .map_err(|e| Failure::Stop(CliError::new(Code::Internal, e.to_string())))?;
    let mut create = order.create.clone();
    create.name = format!("{}-{unique}", order.slug);
    create.stop_at = Some(stop_at(order.max_runtime));
    create.compute = candidate.compute.clone();
    create.env.insert("MRUN_GPU".into(), candidate.id.clone());
    create
        .env
        .insert("MRUN_COST_PER_HR".into(), candidate.price.to_string());
    let pod = create_pod(client, &create, limits.poll).await?;
    info(&format!(
        "pod {} created ({}); Ctrl-C terminates it",
        pod.id, create.name
    ));
    let base = client.proxy_url(&pod, AGENT_PORT);
    let failure = match use_pod(
        client, order, candidate, &pod, &base, limits, interrupt, progress, serve,
    )
    .await
    {
        Ok(done) => return Ok(done),
        Err(failure) => failure,
    };
    // The full log first: terminating the pod deletes it.
    if !matches!(failure, Failure::Skip(_)) {
        save_log(&base, &order.token, &saved_log_path(&pod.id)).await;
    }
    if order.keep_on_error && matches!(failure, Failure::Model(_)) {
        note(&format!(
            "keeping pod {} (--keep-on-error); 'mrun cloud down' terminates it",
            pod.id
        ));
        return Err(failure);
    }
    release(client, &pod, limits.poll)
        .await
        .map_err(Failure::Stop)?;
    Err(failure)
}

/// When RunPod itself stops a pod whose agent did not: after the agent's `--max-runtime` and the
/// time a pod may take to start it.
fn stop_at(max_runtime: Duration) -> String {
    let spare = Duration::from_secs(30 * 60);
    crate::api::record::rfc3339_of(SystemTime::now() + max_runtime + spare)
}

/// Checks the price, waits until the model serves, then hands the pod to `serve`.
#[allow(clippy::too_many_arguments)]
async fn use_pod(
    client: &Client,
    order: &Order,
    candidate: &Candidate,
    pod: &Pod,
    base: &str,
    limits: Limits,
    interrupt: &Interrupt,
    progress: &mut Progress,
    serve: Serve<'_>,
) -> Result<Value, Failure> {
    // The answer to a create may lack the price; the listed one stands in when RunPod has none.
    let mut price = pod.cost_per_hr;
    if price <= 0.0 {
        price = client.get_pod(&pod.id).await.map_or(0.0, |p| p.cost_per_hr);
    }
    if price <= 0.0 {
        price = candidate.price;
    }
    if !Plan::allows(order.max_price, price) {
        return Err(Failure::Skip(CliError::new(
            Code::InvalidArguments,
            format!(
                "RunPod bills ${price:.2}/h for it, above the limit of ${:.2}/h",
                order.max_price
            ),
        )));
    }
    let follower = order.verbose.then(|| {
        let dim = std::io::stderr().is_terminal();
        tokio::spawn(follow_log(
            base.to_string(),
            order.token.clone(),
            0,
            None,
            move |line| {
                let line = crate::cli::printable(line);
                note(&if dim {
                    format!("\x1b[2m    {line}\x1b[0m")
                } else {
                    format!("    {line}")
                })
            },
        ))
    });
    let agent = Agent {
        base,
        token: &order.token,
        source: Some(&order.source),
    };
    let waited = wait_ready(&agent, limits, interrupt, progress).await;
    if let Some(follower) = follower {
        follower.abort();
    }
    waited?;
    // The window may have gone, or Ctrl-C come, with the last step.
    interrupt.check().map_err(Failure::Stop)?;
    serve(pod, candidate, price).map_err(Failure::Stop)
}

/// Creates the pod; when the answer is lost or unreadable, looks for the pod by its name.
async fn create_pod(client: &Client, create: &PodCreate, poll: Duration) -> Result<Pod, Failure> {
    let error = match client.create_pod(create).await {
        Ok(pod) => return Ok(pod),
        Err(error @ mrun_runpod::Error::SoldOut { .. }) => {
            return Err(Failure::Skip(CliError::new(
                Code::Network,
                error.to_string(),
            )));
        }
        Err(error) if error.is_unconfirmed() => error,
        Err(error) => return Err(Failure::Stop(api_error(error))),
    };
    info("RunPod did not confirm the pod; looking for it");
    for wait in [0, 1, 2, 4] {
        tokio::time::sleep(poll * wait).await;
        if let Ok(pods) = client.list_pods().await
            && let Some(pod) = pods
                .into_iter()
                .find(|p| p.name == create.name && p.status != "TERMINATED")
        {
            return Ok(pod);
        }
    }
    Err(Failure::Stop(api_error(error).hint(format!(
        "no pod {} is listed; if it still appears in 'mrun cloud status', 'mrun cloud down' terminates it",
        create.name
    ))))
}

/// Terminates a pod of this run; retried, because it bills until this works.
async fn release(client: &Client, pod: &Pod, poll: Duration) -> Result<(), CliError> {
    let mut attempt = 0;
    loop {
        match client.terminate_pod(&pod.id).await {
            Ok(()) => {
                note(&format!("terminated pod {}", pod.id));
                return Ok(());
            }
            Err(error) if attempt == 4 => {
                return Err(CliError::new(
                    Code::Network,
                    format!(
                        "pod {} still runs and bills: it could not be terminated ({error})",
                        pod.id
                    ),
                )
                .hint("run 'mrun cloud down', or terminate it at https://console.runpod.io/pods"));
            }
            Err(_) => tokio::time::sleep(poll).await,
        }
        attempt += 1;
    }
}

/// Replaces the server on the port with `mrun serve --relay` to the ready pod, the token in the
/// relay's environment only.
fn serve_locally(
    args: &UpArgs,
    url: &str,
    pod: &Pod,
    token: &str,
    (gpu, price): (&str, f64),
    since_unix: Option<u64>,
) -> Result<Value, CliError> {
    let model = &args.model;
    let done = json!({"event": "done", "model": model, "gpu": gpu, "cost_per_hr": price,
        "pod": pod.id, "idle_stop_s": args.idle_stop.as_secs()});
    if local_relay(args.port).as_deref() == Some(url) {
        info(&format!("127.0.0.1:{} already serves it", args.port));
        return Ok(done);
    }
    if server::health(args.port) != Health::Down {
        crate::cli::stop::stop(args.port)?;
        info(&format!(
            "stopped the local server on 127.0.0.1:{}",
            args.port
        ));
    }
    let mut child_args: Vec<std::ffi::OsString> = [
        "serve",
        "--relay",
        url,
        "--port",
        &args.port.to_string(),
        "--relay-pod",
        &pod.id,
        "--relay-gpu",
        gpu,
        "--relay-cost",
        &price.to_string(),
    ]
    .iter()
    .map(Into::into)
    .collect();
    if let Some(since) = since_unix {
        child_args.extend(["--relay-since".into(), since.to_string().into()]);
    }
    crate::cli::serve::start_detached(
        args.port,
        &child_args,
        &format!("{model} on {gpu}"),
        &[(crate::api::relay::TOKEN_VARIABLE, token)],
    )
    .map_err(|error| match error {
        crate::cli::serve::StartError::Error(error) => error,
        crate::cli::serve::StartError::Exit(code) => CliError::new(
            Code::Internal,
            format!("the local relay exited with code {code}"),
        ),
    })?;
    info(&format!(
        "  remote: {model} on pod {} (${price:.2}/h; stops itself after {} idle); 'mrun cloud down' terminates it",
        pod.id,
        human_duration(args.idle_stop.as_secs())
    ));
    Ok(done)
}

/// The network volume of `--volume-dc`.
#[derive(Debug)]
struct Volume {
    name: String,
    data_center: String,
    size_gb: u32,
    existing: Option<NetworkVolume>,
}

impl Volume {
    async fn find(
        client: &Client,
        model: &str,
        dc: &str,
        offer: Option<&Offer>,
    ) -> Result<Self, CliError> {
        let mut volume = Self {
            name: slug(model),
            data_center: dc.to_string(),
            size_gb: offer.map_or(60, |o| o.disk_gb()),
            existing: None,
        };
        volume.existing = volume.lookup(client).await?;
        Ok(volume)
    }

    async fn lookup(&self, client: &Client) -> Result<Option<NetworkVolume>, CliError> {
        let volumes = client.list_volumes().await.map_err(api_error)?;
        Ok(volumes
            .into_iter()
            .find(|v| v.name == self.name && v.data_center_id == self.data_center))
    }

    fn describe(&self) -> String {
        let size = self.existing.as_ref().map_or(self.size_gb, |v| v.size_gb);
        format!(
            "{} in {}, {size} GB (${:.2}/month, kept by 'cloud down'){}",
            self.name,
            self.data_center,
            f64::from(size) * VOLUME_PRICE_GB_MONTH,
            if self.existing.is_some() {
                ", reused"
            } else {
                ""
            }
        )
    }

    /// The existing volume, or a new one; one whose answer got lost is found by its name.
    async fn ensure(self, client: &Client) -> Result<NetworkVolume, CliError> {
        if let Some(volume) = self.existing {
            return Ok(volume);
        }
        match client
            .create_volume(&self.name, self.size_gb, &self.data_center)
            .await
        {
            Ok(volume) => Ok(volume),
            Err(error) if error.is_unconfirmed() => {
                self.lookup(client).await?.ok_or_else(|| api_error(error))
            }
            Err(error) => Err(api_error(error)),
        }
    }
}

/// Deletes the network volume a failed `cloud up` created (an existing one is never touched).
/// RunPod may still see a just-terminated pod attached, so the delete is retried a few times.
async fn drop_volume(client: &Client, id: &str, poll: Duration) {
    for attempt in 0..5 {
        match client.delete_volume(id).await {
            Ok(()) => {
                note(&format!("deleted the volume this run created ({id})"));
                return;
            }
            Err(e) if attempt == 4 => note(&format!(
                "warning: could not delete volume {id}: {e}; 'mrun cloud down --volume' deletes it"
            )),
            Err(_) => tokio::time::sleep(poll).await,
        }
    }
}

#[cfg(test)]
mod tests;
