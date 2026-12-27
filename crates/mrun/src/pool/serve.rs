//! Serving a model across the pool: the host plans from every Mac's own spec,
//! sends each member its layer range and the ring's key over the pinned connection, and loads its
//! own part on the engine worker; when every member is ready the ring forms and the server's model
//! becomes the pool's. A member loads its part on a thread of its own and runs [`serve_stage`]
//! until the host stops.
//!
//! A member reads the model from its own store; one that lacks its layers downloads them first.
//!
//! A pool loads one plan at a time ([`Pool::serve`]). A Mac that leaves, is lost or comes back
//! meanwhile makes it start over after; a member that forgot its part or stops making progress
//! fails the load instead of holding it up.

use super::engine::{PoolEngine, connect, serve_stage};
use super::link;
use super::plan::{self, Holds, LayerCost, MacSpec, ModelCost, Plan};
use super::{Pool, PoolError};
use crate::cli::model::OpenModel;
use crate::cli::serve::{Loaded, Readiness, ServerState};
use crate::errors::{CliError, Code};
use crate::runtime::handle::{DEFAULT_STALL_TIMEOUT, EngineHandle};
use axum::Json;
use axum::extract::{ConnectInfo, State};
use axum::http::StatusCode;
use mrun_engine::{LayerKind, NuvecEngine, Part};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::hub::download::layer_of;

fn expert(name: &str) -> bool {
    name.contains("switch_mlp") || name.contains(".experts.")
}

/// The model's shape (layers, heads) from its `config.json`, as the engine reads it; a pulled
/// model's own info holds only what the budget needs.
pub fn shape(model: &OpenModel) -> mrun_engine::ModelInfo {
    std::fs::read_to_string(model.dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(&t).ok())
        .and_then(|c| mrun_engine::models::FamilyConfig::from_config(&c).ok())
        .map_or_else(
            || model.info.clone(),
            |f| f.model_info(String::new(), Vec::new()),
        )
}

/// What each layer of `model` costs, from its files and config.
pub fn model_cost(model: &OpenModel) -> ModelCost {
    let dir = &model.dir;
    let info = &shape(model);
    let config: Value = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let text = config.get("text_config").unwrap_or(&config);
    let experts = text["num_experts"].as_f64().unwrap_or(0.0);
    let active_share = match (experts, text["num_experts_per_tok"].as_f64()) {
        (e, Some(k)) if e > 0.0 => k / e,
        _ => 1.0,
    };
    let footprint = |keep: &dyn Fn(&str) -> bool| {
        mrun_engine::tensor::weights_footprint(dir, |n| {
            !mrun_engine::load::unused_tensor(n) && keep(n)
        })
        .unwrap_or(0)
    };
    let attention_kv = 2 * u64::from(info.kv_heads) * u64::from(info.head_dim) * 2;
    // Each stage holds its layers' share of the live state and the checkpoints kept beside it.
    let linear = info.layer_kinds.iter().filter(|&&k| k == LayerKind::Linear);
    let recurrent = mrun_engine::budget::position_bound_reserve(info.recurrent_bytes, 1)
        / (linear.count() as u64).max(1);
    let layers = (0..info.layer_kinds.len())
        .map(|i| {
            let dense = footprint(&|n| layer_of(n) == Some(i) && !expert(n));
            let sparse = footprint(&|n| layer_of(n) == Some(i) && expert(n));
            LayerCost {
                weights: dense + sparse,
                active: dense + (sparse as f64 * active_share) as u64,
                kv_per_token: match info.layer_kinds[i] {
                    LayerKind::FullAttention => attention_kv,
                    LayerKind::Linear => 0,
                },
                recurrent: match info.layer_kinds[i] {
                    LayerKind::FullAttention => 0,
                    LayerKind::Linear => recurrent,
                },
            }
        })
        .collect();
    let head = footprint(&|n| layer_of(n).is_none());
    ModelCost {
        name: model.name.clone(),
        layers,
        head,
        head_active: head / 2,
        max_position: info.max_position,
    }
}

/// This Mac as a plan sees it: its own budget for a model of `weights` bytes.
pub fn local_spec(pool: &Pool) -> Result<MacSpec, PoolError> {
    let device = crate::hub::device_memory()
        .ok_or_else(|| PoolError::internal("this Mac reports no GPU memory"))?;
    let budget = mrun_engine::budget::plan(device, mrun_engine::budget::Overrides::default())
        .map_err(|e| PoolError::internal(e.to_string()))?;
    Ok(MacSpec {
        mac_id: pool.identity()?.mac_id(),
        name: pool.config.name.clone(),
        chip: pool.config.chip.clone(),
        budget: budget.budget,
        gpu_family: mrun_engine::tensor::numerics().gpu_arch,
        power: crate::runtime::power::power_source().into(),
        link: None,
    })
}

/// What this Mac holds of `model`: the whole model, a part, or nothing.
pub fn holds(model: &str) -> Holds {
    match crate::hub::resolve(&crate::hub::Ctx::from_env().paths, model) {
        Ok(local) => match local.manifest.and_then(|m| m.part) {
            Some(part) => Holds::Part(part),
            None => Holds::Whole,
        },
        Err(_) => Holds::Nothing,
    }
}

/// A free TCP port on this Mac for its end of the ring.
fn free_port() -> Result<u16, PoolError> {
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| PoolError::internal(e.to_string()))
}

/// A member's stage, as the host polls it.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct StageState {
    /// `idle`, `downloading`, `loading`, `connecting`, `serving` or `failed`.
    pub state: &'static str,
    /// While downloading: the share of the file in flight.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub progress: Option<f64>,
    pub first: usize,
    pub end: usize,
    pub state_tokens: u64,
    pub error: Option<String>,
}

/// This Mac's stage when it lends its memory to a pool.
#[derive(Debug, Default)]
pub struct Stage {
    state: Mutex<StageState>,
    /// Its end of the ring while it serves (closed to stop it).
    pipe: Mutex<Option<mrun_engine::Pipe>>,
    /// The thread that loads and serves it.
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
    /// Counts loads: a stopped stage's thread no longer writes the state.
    generation: std::sync::atomic::AtomicU64,
}

impl Stage {
    fn set(&self, f: impl FnOnce(&mut StageState)) {
        f(&mut self.state.lock().unwrap_or_else(PoisonError::into_inner));
    }

    /// [`Stage::set`] from the thread of load `generation`, unless a later load replaced it.
    fn set_for(&self, generation: u64, f: impl FnOnce(&mut StageState)) {
        if self.current(generation) {
            self.set(f);
        }
    }

    /// Whether load `generation` is still the last one, and not stopped.
    fn current(&self, generation: u64) -> bool {
        self.generation.load(std::sync::atomic::Ordering::SeqCst) == generation
    }

    /// Stops the stage: its ring closes and its thread ends (the host serves again, or the
    /// pool is over for this Mac). Returns the generation of a load that follows.
    pub fn stop(&self) -> u64 {
        let generation = self
            .generation
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
            + 1;
        self.set(|s| *s = StageState::default());
        if let Some(pipe) = self
            .pipe
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            pipe.close();
        }
        generation
    }

    pub fn get(&self) -> StageState {
        let state = self
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        StageState {
            state: if state.state.is_empty() {
                "idle"
            } else {
                state.state
            },
            ..state
        }
    }
}

/// What the host tells a member to load.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
pub struct LoadRequest {
    pub model: String,
    pub first: usize,
    pub end: usize,
    pub rank: usize,
    pub nodes: Vec<Vec<String>>,
    /// Hex, 32 bytes: the ring's key for this serving.
    pub key: String,
    /// The pool's ring is not encrypted (its host's choice).
    #[serde(default)]
    pub unencrypted: bool,
}

fn key_of(hex: &str) -> Result<[u8; 32], PoolError> {
    crate::remote::from_hex(hex)
        .and_then(|b| b.try_into().ok())
        .ok_or_else(|| PoolError::usage("the ring key is not 32 bytes of hex"))
}

fn load_part(model: &OpenModel, part: Part) -> Result<NuvecEngine, String> {
    let mut options = mrun_engine::LoadOptions {
        identity: model.identity.value.clone(),
        overrides: mrun_engine::budget::Overrides::default(),
        fallback_device: crate::hub::device_memory(),
        backend: mrun_engine::tensor::Backend::Auto,
        calibration: mrun_engine::calibration::default_path(),
        part: Some(part),
        lanes: Some(1),
        // Images need the whole model on one Mac, and so does a drafter.
        no_vision: true,
        drafter: None,
    };
    if std::env::var_os("MRUN_POOL_CPU").is_some() {
        options.backend = mrun_engine::tensor::Backend::Cpu;
        options.calibration = None;
    }
    NuvecEngine::load(&model.dir, options).map_err(|e| e.to_string())
}

/// `GET /pool/v1/spec` (from the pool's host): this Mac's spec, a port for its end of the ring, and the
/// address the host is seen from.
pub async fn spec(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<super::tls::Peer>,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Result<Json<Value>, PoolError> {
    let model = q.get("model").cloned();
    let (spec, holds) = tokio::task::spawn_blocking({
        let pool = pool.clone();
        move || Ok::<_, PoolError>((local_spec(&pool)?, model.as_deref().map(holds)))
    })
    .await
    .map_err(|e| PoolError::internal(e.to_string()))??;
    Ok(Json(json!({
        "spec": spec,
        "holds": holds,
        "ring_port": free_port()?,
        "host_ip": peer.addr.ip().to_string(),
    })))
}

/// Pull progress lines (JSON) into the stage's state.
struct Downloading {
    stage: Arc<Stage>,
    generation: u64,
    line: Vec<u8>,
}

impl std::io::Write for Downloading {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.line.extend_from_slice(bytes);
        while let Some(at) = self.line.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.line.drain(..=at).collect();
            if let Ok(event) = serde_json::from_slice::<Value>(&line)
                && event["event"] == "progress"
            {
                let share = event["bytes"].as_f64().unwrap_or(0.0)
                    / event["total"].as_f64().unwrap_or(1.0).max(1.0);
                self.stage
                    .set_for(self.generation, |s| s.progress = Some(share.min(1.0)));
            }
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// `POST /pool/v1/load` (from the pool's host): loads this Mac's part and joins the ring, in the
/// background.
pub async fn load(
    State(pool): State<Arc<Pool>>,
    Json(request): Json<LoadRequest>,
) -> Result<Json<Value>, PoolError> {
    let key = key_of(&request.key)?;
    // The memory goes to the pool: this Mac's own model makes room first.
    pool.drop_own_model();
    let stage = pool.stage.clone();
    // A part already serving (the host serves again) stops first.
    let generation = stage.stop();
    let previous = stage
        .thread
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    stage.set(|s| {
        *s = StageState {
            state: "loading",
            first: request.first,
            end: request.end,
            ..StageState::default()
        }
    });
    let thread_stage = stage.clone();
    let runtime = tokio::runtime::Handle::current();
    let thread = std::thread::spawn(move || {
        let stage = thread_stage;
        if let Some(previous) = previous {
            let _ = previous.join();
        }
        let failed =
            |e: String| stage.set_for(generation, |s| (s.state, s.error) = ("failed", Some(e)));
        // A Mac that lacks the layers downloads only their files (a part in its store).
        if !holds(&request.model).covers(request.first, request.end) {
            stage.set_for(generation, |s| s.state = "downloading");
            let report = crate::hub::progress::Report::Json(crate::hub::progress::JsonLines::to(
                Downloading {
                    stage: stage.clone(),
                    generation,
                    line: Vec::new(),
                },
            ));
            let ctx = crate::hub::Ctx::from_env();
            let pull = crate::hub::download::pull_part(
                &ctx,
                &request.model,
                request.first,
                request.end,
                &report,
            );
            let stopped = async {
                while stage.current(generation) {
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
            };
            let pulled = runtime.block_on(async {
                tokio::select! {
                    pulled = pull => Some(pulled),
                    () = stopped => None,
                }
            });
            match pulled {
                Some(Ok(_)) => {}
                Some(Err(e)) => {
                    return failed(format!(
                        "cannot download its layers of {}: {}",
                        request.model, e.message
                    ));
                }
                None => return,
            }
            stage.set_for(generation, |s| (s.state, s.progress) = ("loading", None));
        }
        let model = match crate::cli::model::open_stage(&request.model) {
            Ok(model) => model,
            Err(e) => {
                return failed(format!(
                    "{}; pull it on this Mac first (mrun pull {})",
                    e.message, request.model
                ));
            }
        };
        let part = Part {
            first: request.first,
            end: request.end,
            head: false,
        };
        let mut engine = match load_part(&model, part) {
            Ok(engine) => engine,
            Err(e) => return failed(e),
        };
        let tokens = engine.state_tokens();
        stage.set_for(generation, |s| {
            (s.state, s.state_tokens) = ("connecting", tokens)
        });
        // The host connects when every member has loaded, however long another one downloads.
        let stopped = || !stage.current(generation);
        match connect(
            &request.nodes,
            request.rank,
            &key,
            request.unencrypted,
            stopped,
        ) {
            Ok(pipe) => {
                *stage.pipe.lock().unwrap_or_else(PoisonError::into_inner) = Some(pipe.clone());
                if stopped() {
                    return pipe.close();
                }
                engine.set_pipe(Some(pipe));
            }
            Err(e) => return failed(e),
        }
        stage.set_for(generation, |s| s.state = "serving");
        match serve_stage(&mut engine) {
            Ok(()) => stage.set_for(generation, |s| *s = StageState::default()),
            Err(e) => failed(e),
        }
        if let Some(pipe) = engine.pipe() {
            pipe.close();
        }
    });
    *stage.thread.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread);
    Ok(Json(json!({"loading": true})))
}

/// `GET /pool/v1/stage` (from the pool's host).
pub async fn stage(State(pool): State<Arc<Pool>>) -> Json<StageState> {
    Json(pool.stage.get())
}

/// How long a member's part may show no progress while the host waits for it. Generous: a big
/// part from a slow disk loads for minutes without a sign.
const STALLED: Duration = Duration::from_secs(600);
/// How long the ring may take to form once every member is connecting.
const RING_FORMS: Duration = Duration::from_secs(60);

/// A member's answer to the host's spec request.
struct MemberSpec {
    member: super::Member,
    holds: Holds,
    spec: MacSpec,
    ring_port: u16,
    host_ip: String,
    client: reqwest::Client,
}

/// `work` off the async threads.
async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, PoolError> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|e| PoolError::internal(e.to_string()))
}

/// The body `name` answered with; a refusal or no answer is E060 naming it.
async fn answer(name: &str, request: reqwest::RequestBuilder) -> Result<Value, PoolError> {
    let gone = |e: reqwest::Error| {
        PoolError::new(
            StatusCode::BAD_GATEWAY,
            "E060",
            format!("{name} stopped answering: {}", crate::util::why(e)),
        )
    };
    let response = request
        .timeout(Duration::from_secs(10))
        .send()
        .await
        .map_err(gone)?;
    if !response.status().is_success() {
        let refused = super::refusal(response).await;
        return Err(PoolError::new(
            StatusCode::BAD_GATEWAY,
            "E060",
            format!("{name}: {}", refused.message),
        ));
    }
    response.json().await.map_err(gone)
}

/// The plan for `cost` on the host and `members`, with what each still downloads.
fn planned(cost: &ModelCost, host: MacSpec, members: &[MemberSpec]) -> Plan {
    let mut macs = vec![host];
    macs.extend(members.iter().map(|m| m.spec.clone()));
    let mut holds = vec![Holds::Whole];
    holds.extend(members.iter().map(|m| m.holds));
    let mut plan = plan::plan(cost, &macs);
    plan::with_downloads(&mut plan, cost, &holds);
    plan
}

async fn cost_of(opened: &Arc<OpenModel>) -> Result<ModelCost, PoolError> {
    let opened = opened.clone();
    blocking(move || model_cost(&opened)).await
}

impl Pool {
    /// Every Mac's spec, links measured, in stage order (the host first).
    async fn specs(self: &Arc<Self>, model: &str) -> Result<(MacSpec, Vec<MemberSpec>), PoolError> {
        let pool = self.clone();
        let host = blocking(move || local_spec(&pool)).await??;
        let mut members = Vec::new();
        for member in self.live_members() {
            let client = self.client_for(&member.mac_id)?;
            let url = reqwest::Url::parse_with_params(
                &format!("https://{}/pool/v1/spec", member.address),
                [("model", model)],
            )
            .map_err(|e| PoolError::internal(e.to_string()))?;
            let answer = answer(&member.name, client.get(url)).await?;
            let mut spec: MacSpec = serde_json::from_value(answer["spec"].clone())
                .map_err(|e| PoolError::internal(e.to_string()))?;
            spec.link = Some(
                link::measure(&client, &member.address)
                    .await
                    .map_err(|e| PoolError::new(StatusCode::BAD_GATEWAY, "E060", e))?,
            );
            members.push(MemberSpec {
                holds: serde_json::from_value(answer["holds"].clone()).unwrap_or_default(),
                ring_port: answer["ring_port"].as_u64().unwrap_or(0) as u16,
                host_ip: answer["host_ip"]
                    .as_str()
                    .unwrap_or("127.0.0.1")
                    .to_string(),
                member,
                spec,
                client,
            });
        }
        Ok((host, members))
    }

    /// The plan for `model` on the pool's Macs now.
    pub async fn plan(self: &Arc<Self>, model: &str) -> Result<Plan, PoolError> {
        let cost = cost_of(&Arc::new(open(model).await?)).await?;
        let (host, members) = self.specs(model).await?;
        Ok(planned(&cost, host, &members))
    }

    /// Serves `model` across the pool: plan, every member loads its part, the host its own, the
    /// ring forms, and the server's model becomes the pool's. One at a time, on a task of its
    /// own: a caller that stops waiting does not stop it.
    pub async fn serve(
        self: &Arc<Self>,
        state: &ServerState,
        model: &str,
    ) -> Result<Value, PoolError> {
        let started = {
            let mut inner = self.inner();
            let hosting = inner
                .hosting
                .as_mut()
                .ok_or_else(|| PoolError::usage("this Mac hosts no pool (mrun pool start)"))?;
            if hosting.replanning {
                return Err(PoolError::usage("the pool is loading a model already"));
            }
            hosting.replanning = true;
            hosting.again = false;
            hosting.started
        };
        let (pool, state, model) = (self.clone(), state.clone(), model.to_string());
        tokio::spawn(async move { pool.settle(&state, &model, started).await })
            .await
            .map_err(|e| PoolError::internal(e.to_string()))?
    }

    /// Loads `model` until no Mac left, was lost or came back meanwhile, and records how it
    /// ended. `started` tells the pool it works for from a later one.
    async fn settle(
        self: &Arc<Self>,
        state: &ServerState,
        model: &str,
        started: Instant,
    ) -> Result<Value, PoolError> {
        loop {
            let again = self.hosts(started, |h| h.model.as_deref() == Some(model));
            if again == Some(true) {
                self.close_ring("the pool is serving again on the Macs answering now");
            }
            let attempt = {
                let (pool, state, model) = (self.clone(), state.clone(), model.to_string());
                tokio::spawn(async move { pool.load(&state, &model).await }).await
            };
            let result = attempt.unwrap_or_else(|e| Err(PoolError::internal(e.to_string())));
            let smaller = match &result {
                Err(e) if e.code == "E062" && again == Some(true) => self.smaller(model).await,
                _ => None,
            };
            let mut dropped = matches!(*state.ready.borrow(), Readiness::Loading);
            let done = self.hosts(started, |hosting| {
                let restart = std::mem::take(&mut hosting.again);
                match result {
                    Ok((loaded, plan)) => {
                        state.ready.send_replace(Readiness::Ready(Arc::new(loaded)));
                        hosting.model = Some(model.to_string());
                        hosting.plan = Some(json!(plan));
                        hosting.server = Some(state.clone());
                        hosting.degraded = None;
                        hosting.recovery = None;
                        hosting.waiting_for = None;
                        dropped = false;
                        if restart {
                            return None;
                        }
                        hosting.replanning = false;
                        Some(Ok(json!({"serving": model, "plan": plan})))
                    }
                    Err(_) if restart && hosting.model.is_some() => None,
                    Err(error) => {
                        hosting.replanning = false;
                        // The model it served goes on when another was refused before it had to
                        // make room; without one, this Mac's own comes back (below).
                        if hosting.model.is_some() && (dropped || again == Some(true)) {
                            dropped = false;
                            failed(hosting, state, model, &error, smaller);
                        }
                        Some(Err(error))
                    }
                }
            });
            match done {
                Some(None) => continue,
                Some(Some(result)) => {
                    if dropped {
                        self.restore_own_model();
                    }
                    return result;
                }
                None => {
                    self.close_ring("the pool ended");
                    self.restore_own_model();
                    return Err(PoolError::usage("the pool ended"));
                }
            }
        }
    }

    /// `f` of the pool this Mac started at `started`, unless it ended.
    fn hosts<T>(&self, started: Instant, f: impl FnOnce(&mut super::Hosting) -> T) -> Option<T> {
        self.inner()
            .hosting
            .as_mut()
            .filter(|h| h.started == started)
            .map(f)
    }

    /// One try: `model` loaded on the Macs answering now, and its plan.
    async fn load(
        self: &Arc<Self>,
        state: &ServerState,
        model: &str,
    ) -> Result<(Loaded, Plan), PoolError> {
        let opened = Arc::new(open(model).await?);
        let cost = cost_of(&opened).await?;
        let (host, members) = self.specs(model).await?;
        let plan = planned(&cost, host, &members);
        if !plan.fits {
            return Err(PoolError::new(
                StatusCode::UNPROCESSABLE_ENTITY,
                "E062",
                plan.refusal.clone().unwrap_or_default(),
            ));
        }
        // The host's memory goes to the pool's model (its own model comes back after).
        self.drop_own_model();
        let end = plan.stages[0].end;
        let engine_model = opened.clone();
        if members.is_empty() {
            // Every member left: the whole model, no ring.
            let factory = move || load_part(&engine_model, Part::whole(end));
            return Ok((loaded(state, opened, model, factory).await?, plan));
        }
        let mut nodes = vec![vec![format!("{}:{}", members[0].host_ip, free_port()?)]];
        for m in &members {
            let ip = m
                .member
                .address
                .rsplit_once(':')
                .map_or("", |(ip, _)| ip)
                .to_string();
            nodes.push(vec![format!("{ip}:{}", m.ring_port)]);
        }
        let unencrypted = self.unencrypted();
        let key =
            super::identity::random_secret().map_err(|e| PoolError::internal(e.to_string()))?;
        let key_hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
        for (i, m) in members.iter().enumerate() {
            let stage = &plan.stages[i + 1];
            let request = LoadRequest {
                model: model.to_string(),
                first: stage.first,
                end: stage.end,
                rank: i + 1,
                nodes: nodes.clone(),
                key: key_hex.clone(),
                unencrypted,
            };
            let url = format!("https://{}/pool/v1/load", m.member.address);
            answer(&m.member.name, m.client.post(url).json(&request)).await?;
        }
        let watch: Vec<(String, String, reqwest::Client)> = members
            .into_iter()
            .map(|m| (m.member.name, m.member.address, m.client))
            .collect();
        let runtime = tokio::runtime::Handle::current();
        let ring = self.ring.clone();
        let reason = self.ring_reason.clone();
        *reason.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let factory = move || -> Result<PoolEngine, String> {
            let host = load_part(
                &engine_model,
                Part {
                    first: 0,
                    end,
                    head: true,
                },
            )?;
            // Every member loaded and connecting: the ring forms when the host connects.
            let tokens = runtime.block_on(ready(&watch, STALLED))?;
            let start = Instant::now();
            let give_up = || start.elapsed() > RING_FORMS;
            let pipe = connect(&nodes, 0, &key, unencrypted, give_up)?;
            *ring.lock().unwrap_or_else(PoisonError::into_inner) = Some(pipe.clone());
            Ok(PoolEngine::new(
                host,
                pipe,
                tokens.saturating_mul(9) / 10,
                reason,
            ))
        };
        Ok((loaded(state, opened, model, factory).await?, plan))
    }

    /// Serves the pool's model again on the Macs answering now (a Mac left, was removed or
    /// lost). When the rest cannot hold it, the pool waits for the lost Mac, offering the
    /// largest pulled model that fits the rest.
    pub async fn replan(self: Arc<Self>) -> Result<Value, PoolError> {
        let (state, model) = {
            let inner = self.inner();
            let hosting = inner
                .hosting
                .as_ref()
                .ok_or_else(|| PoolError::usage("this Mac hosts no pool"))?;
            let (Some(state), Some(model)) = (hosting.server.clone(), hosting.model.clone()) else {
                return Err(PoolError::usage(
                    "the pool serves no model yet (mrun pool serve <model>)",
                ));
            };
            (state, model)
        };
        self.serve(&state, &model).await
    }

    /// The largest whole pulled model (by weight bytes) that fits the Macs answering now.
    async fn smaller(self: &Arc<Self>, current: &str) -> Option<String> {
        let (host, members) = self.specs(current).await.ok()?;
        let mut macs = vec![host];
        macs.extend(members.into_iter().map(|m| m.spec));
        let paths = crate::hub::Ctx::from_env().paths;
        let mut pulled: Vec<(u64, String)> = crate::hub::manifests(&paths)
            .into_iter()
            .filter(|m| m.name() != current)
            .map(|m| (m.loaded_weights(), m.name().to_string()))
            .collect();
        pulled.sort_by_key(|p| std::cmp::Reverse(p.0));
        for (_, name) in pulled {
            let Ok(opened) = open(&name).await else {
                continue;
            };
            let cost = cost_of(&Arc::new(opened)).await.ok()?;
            if plan::plan(&cost, &macs).fits {
                return Some(name);
            }
        }
        None
    }
}

/// `model` on an engine made by `factory`, as the server serves it.
async fn loaded<E: mrun_engine::Engine + 'static>(
    state: &ServerState,
    opened: Arc<OpenModel>,
    model: &str,
    factory: impl FnOnce() -> Result<E, String> + Send + 'static,
) -> Result<Loaded, PoolError> {
    let (tokenizer, args) = (opened.tokenizer.clone(), state.args.clone());
    let handle = blocking(move || {
        let policy = crate::cli::serve::cache_policy(&args);
        EngineHandle::spawn_with(factory, tokenizer, DEFAULT_STALL_TIMEOUT, policy)
    })
    .await?
    .map_err(|e| PoolError::new(StatusCode::BAD_GATEWAY, "E060", e))?;
    let grammar =
        crate::chat::constrain::GrammarEnv::new(&opened.tokenizer, &handle.info().eos_tokens)
            .ok()
            .map(Arc::new);
    handle.queue().set_capacity(state.args.queue);
    Ok(Loaded {
        model_id: model.to_string(),
        syntax: opened.syntax(),
        supports_thinking: opened.supports_thinking(),
        defaults: opened.defaults,
        grammar,
        handle,
        tokenizer: opened.tokenizer.clone(),
        template: opened.template.clone(),
    })
}

/// Records why the pool cannot serve `model` now: for the requests, and for the pool's status.
fn failed(
    hosting: &mut super::Hosting,
    state: &ServerState,
    model: &str,
    error: &PoolError,
    smaller: Option<String>,
) {
    let code = if error.code == "E062" {
        Code::PoolDoesNotFit
    } else {
        Code::PoolMemberLost
    };
    state.ready.send_replace(Readiness::Failed(CliError::new(
        code,
        format!("the pool cannot serve {model} now: {}", error.message),
    )));
    let lost = hosting.members.iter().find(|m| m.state == "lost");
    hosting.degraded = Some(lost.map_or_else(
        || error.message.clone(),
        |m| format!("{} stopped answering", m.name),
    ));
    hosting.recovery = Some(json!({"wait": lost.map(|m| &m.name), "smaller": smaller}));
    hosting.waiting_for = lost.map(|m| m.mac_id.clone());
}

/// Waits until every member's stage is connecting; their smallest state capacity. A member that
/// failed, lost its part or shows no progress for `stalled` ends the wait.
async fn ready(
    members: &[(String, String, reqwest::Client)],
    stalled: Duration,
) -> Result<u64, String> {
    let mut tokens = u64::MAX;
    for (name, address, client) in members {
        let mut last = Value::Null;
        let mut since = Instant::now();
        loop {
            let request = client.get(format!("https://{address}/pool/v1/stage"));
            let stage = answer(name, request).await.map_err(|e| e.message)?;
            match stage["state"].as_str() {
                Some("connecting" | "serving") => {
                    tokens = tokens.min(stage["state_tokens"].as_u64().unwrap_or(0));
                    break;
                }
                Some("failed") => {
                    let error = stage["error"].as_str().unwrap_or_default();
                    return Err(format!("{name}: {error}"));
                }
                // The load was accepted, so it is no longer: its mrun restarted or it left.
                Some("idle") => return Err(format!("{name} stopped loading its layers")),
                _ => {}
            }
            if stage != last {
                (last, since) = (stage, Instant::now());
            } else if since.elapsed() > stalled {
                return Err(format!(
                    "{name} made no progress loading its layers for {} minutes",
                    stalled.as_secs() / 60
                ));
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    Ok(tokens)
}

async fn open(model: &str) -> Result<OpenModel, PoolError> {
    let name = model.to_string();
    tokio::task::spawn_blocking(move || crate::cli::model::open(&name))
        .await
        .map_err(|e| PoolError::internal(e.to_string()))?
        .map_err(|e| PoolError::new(StatusCode::NOT_FOUND, "E031", e.message))
}

/// The loopback routes for plans and serving.
pub mod routes {
    use super::super::PoolError;
    use crate::cli::serve::ServerState;
    use axum::Json;
    use axum::extract::{Query, State};
    use axum::response::{IntoResponse, Response};

    #[derive(Debug, serde::Deserialize)]
    pub struct Model {
        model: String,
    }

    fn reply(result: Result<serde_json::Value, PoolError>) -> Response {
        match result {
            Ok(value) => Json(value).into_response(),
            Err(error) => error.into_response(),
        }
    }

    /// `GET /mrun/pool/plan?model=`.
    pub async fn plan(State(state): State<ServerState>, Query(q): Query<Model>) -> Response {
        reply(
            state
                .pool
                .plan(&q.model)
                .await
                .map(|p| serde_json::json!(p)),
        )
    }

    /// `POST /mrun/pool/replan`: the pool's model again on the Macs answering now.
    pub async fn replan(State(state): State<ServerState>) -> Response {
        reply(state.pool.clone().replan().await)
    }

    /// `POST /mrun/pool/serve {model}`.
    pub async fn serve(State(state): State<ServerState>, Json(body): Json<Model>) -> Response {
        let pool = state.pool.clone();
        reply(pool.serve(&state, &body.model).await)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keychain::Vault;
    use crate::pool::{identity::Identity, tls};

    /// What the host makes of a member that answers `GET /pool/v1/stage` with `stage`.
    async fn waits_for(stage: Result<Value, StatusCode>) -> Result<u64, String> {
        let dir = tempfile::tempdir().unwrap();
        let identity = Identity::load_or_create(&Vault::dir(dir.path())).unwrap();
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap().to_string();
        let listener = tls::Listener::new(tcp, tls::server_config(&identity).unwrap());
        let route = axum::routing::get(move || async move { stage.map(Json) });
        let app = axum::Router::new()
            .route("/pool/v1/stage", route)
            .into_make_service_with_connect_info::<tls::Peer>();
        let member = tokio::spawn(async move { axum::serve(listener, app).await });
        let client = tls::client(&identity, Some(identity.certificate.clone())).unwrap();
        let members = [("Anna's Mac".to_string(), address, client)];
        let wait = ready(&members, Duration::from_millis(500));
        let result = tokio::time::timeout(Duration::from_secs(20), wait).await;
        member.abort();
        result.expect("the host waits for ever")
    }

    #[tokio::test]
    async fn a_member_that_cannot_get_ready_ends_the_wait() {
        let connecting = json!({"state": "connecting", "state_tokens": 512});
        assert_eq!(waits_for(Ok(connecting)).await, Ok(512));
        for (stage, why) in [
            (
                Ok(json!({"state": "failed", "error": "no space"})),
                "no space",
            ),
            (Ok(json!({"state": "idle"})), "stopped loading"),
            (Ok(json!({"state": "loading"})), "no progress"),
            (Err(StatusCode::FORBIDDEN), "Anna's Mac"),
        ] {
            let error = waits_for(stage).await.unwrap_err();
            assert!(error.contains(why), "{error}");
        }
    }
}
