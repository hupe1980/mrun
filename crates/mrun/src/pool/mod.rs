//! Mac pool: one model as a pipeline across several Macs, colleagues' included. The host
//! holds the endpoint, tokenizer and prefix cache; every Mac runs a contiguous range of layers.
//!
//! This module holds the pool's lifecycle: hosting (announced, accepting joins on the pool port)
//! or being a member, the join itself ([`join`]), and leaving. Without a pool nothing listens
//! beyond loopback. The pool port serves TLS between mrun servers only ([`tls`]); the
//! loopback routes under `/mrun/pool` are what `mrun pool` and the window call.

pub mod discovery;
#[cfg(feature = "engine")]
pub mod engine;
pub mod identity;
pub mod join;
pub mod link;
pub mod plan;
pub mod relay;
#[cfg(feature = "engine")]
pub mod serve;
pub mod tls;

use crate::keychain::Vault;
use axum::Json;
use axum::extract::{ConnectInfo, Request, State};
use axum::http::StatusCode;
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use identity::{Identity, Members, Membership, Role};
use join::{Hello, Refused, Waiting, Welcome};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// The pool port's default.
pub const DEFAULT_PORT: u16 = 8486;

/// The header that names the member a relayed request came from, set by the host's pool port
/// from the member's certificate.
pub const MEMBER_HEADER: &str = "x-mrun-member";

/// Where this Mac's pool lives and how it presents itself.
#[derive(Clone, Debug)]
pub struct PoolConfig {
    pub home: PathBuf,
    pub vault: Vault,
    /// The pool port (0: any, tests).
    pub port: u16,
    /// Where the pool port listens: every interface, or loopback (tests).
    pub bind: IpAddr,
    /// Announce on the local network (off in tests that run several Macs in one process).
    pub announce: bool,
    pub name: String,
    pub chip: String,
    pub memory_bytes: u64,
}

impl PoolConfig {
    /// This Mac, with its name, chip and memory.
    pub fn system(port: u16) -> Self {
        let machine = crate::bench::machine::machine();
        Self {
            home: crate::cli::mrun_home(),
            vault: Vault::system(),
            port,
            bind: IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            announce: true,
            name: computer_name().unwrap_or_else(|| "This Mac".into()),
            chip: machine.chip,
            memory_bytes: machine.memory_bytes,
        }
    }
}

/// The Mac's name as Sharing settings show it.
fn computer_name() -> Option<String> {
    let out = std::process::Command::new("/usr/sbin/scutil")
        .args(["--get", "ComputerName"])
        .output()
        .ok()?;
    let name = String::from_utf8(out.stdout).ok()?.trim().to_string();
    (out.status.success() && !name.is_empty()).then_some(name)
}

/// A Mac in this pool, as the host sees it.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Member {
    pub mac_id: String,
    pub name: String,
    pub chip: String,
    pub memory_bytes: u64,
    pub power: String,
    pub address: String,
    /// `joined`, a stage state (`loading`, `connecting`, `serving`, `failed`), or `lost`.
    pub state: String,
    /// Heartbeats missed in a row.
    #[serde(skip)]
    pub missed: u32,
}

#[derive(Debug)]
struct Hosting {
    /// Tells this pool from a later one, for work that outlasts it.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    started: Instant,
    name: String,
    /// The model the pool serves.
    model: Option<String>,
    /// Why the pool cannot serve now (a member lost), if so.
    degraded: Option<String>,
    /// The plan of the model it serves.
    plan: Option<Value>,
    /// While degraded because the rest cannot hold the model: whom the pool waits for, and the
    /// largest pulled model that fits the Macs answering (`{wait, smaller}`).
    recovery: Option<Value>,
    /// The lost Mac the pool waits for (its return serves the model again).
    waiting_for: Option<String>,
    /// Loading its model on the Macs answering now (after a leave, a removal or a loss, or the
    /// first time).
    replanning: bool,
    /// A Mac left, was lost or came back meanwhile: serve once more after.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    again: bool,
    /// The model's ring traffic is not encrypted (the host chose so when starting it).
    unencrypted: bool,
    /// The server the pool's model serves on, kept to serve again when a Mac leaves.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    server: Option<crate::cli::serve::ServerState>,
    members: Vec<Member>,
    /// The hellos of the last [`join::JOIN_WINDOW`].
    asked: Vec<join::Asked>,
    waiting: Vec<Waiting>,
    announcement: Option<discovery::Announcement>,
    /// The watch over the members; it ends with the pool.
    _health: tokio::task::JoinSet<()>,
}

impl Hosting {
    /// `mac_id` is in the pool (again), as it described itself.
    fn include(&mut self, peer: &tls::Peer, hello: Hello) {
        self.members.retain(|m| m.mac_id != peer.mac_id);
        self.members.push(Member {
            mac_id: peer.mac_id.clone(),
            name: hello.name,
            chip: hello.chip,
            memory_bytes: hello.memory_bytes,
            power: hello.power,
            address: SocketAddr::new(peer.addr.ip(), hello.port).to_string(),
            state: "joined".into(),
            missed: 0,
        });
    }

    /// Whether `mac_id`'s return is a reason to serve again: the pool waits for it, or is
    /// planning without it right now.
    fn awaits(&self, mac_id: &str) -> bool {
        self.replanning || self.waiting_for.as_deref() == Some(mac_id)
    }
}

/// The pool port while this Mac hosts or is a member.
#[derive(Debug)]
struct Listening {
    addr: SocketAddr,
    server: tokio::task::JoinHandle<()>,
}

#[derive(Debug)]
struct Joined {
    pool: String,
    /// The pool's model traffic is not encrypted.
    unencrypted: bool,
    host: Membership,
    address: String,
}

#[derive(Debug)]
struct Joining {
    welcome: Welcome,
    address: String,
    certificate: Vec<u8>,
    client: reqwest::Client,
    code: String,
}

#[derive(Debug, Default)]
struct Inner {
    listening: Option<Listening>,
    hosting: Option<Hosting>,
    joined: Option<Joined>,
    joining: Option<Joining>,
}

/// A pool error for the loopback routes and the CLI: an E06x code and a sentence.
#[derive(Debug)]
pub struct PoolError {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
}

impl PoolError {
    fn new(status: StatusCode, code: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            code,
            message: message.into(),
        }
    }

    fn usage(message: impl Into<String>) -> Self {
        Self::new(StatusCode::CONFLICT, "E061", message)
    }

    fn internal(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "E001", message)
    }
}

impl IntoResponse for PoolError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(json!({"error": {"code": self.code, "message": self.message}})),
        )
            .into_response()
    }
}

type Result<T> = std::result::Result<T, PoolError>;

/// This Mac's side of every pool.
#[derive(Debug)]
pub struct Pool {
    config: PoolConfig,
    /// The ring while the pool serves (closed when a member is lost, so waiting transfers fail).
    #[cfg(feature = "engine")]
    ring: Arc<Mutex<Option<mrun_engine::Pipe>>>,
    /// Why the ring was closed (the lost member), for the requests that fail on it.
    #[cfg(feature = "engine")]
    ring_reason: engine::RingReason,
    members: Members,
    /// A client for each Mac this one talks to, pinned to its certificate.
    clients: Mutex<HashMap<String, reqwest::Client>>,
    /// Towards this Mac's own API server.
    local: reqwest::Client,
    /// This Mac's API server: its loopback port and request history.
    server: Mutex<Option<(u16, Arc<crate::api::status::Tracker>)>>,
    /// Replaces this Mac's served model (a member lending its memory drops its own).
    ready: Mutex<Option<Arc<tokio::sync::watch::Sender<crate::cli::serve::Readiness>>>>,
    /// This Mac's server settings (its own model comes back with them).
    args: Mutex<Option<Arc<crate::cli::serve::ServeArgs>>>,
    /// What this Mac served before the pool took its memory (a model, or why it had none), to
    /// come back after.
    own: Mutex<Option<std::result::Result<String, crate::errors::CliError>>>,
    /// This Mac's part while it lends its memory to a pool.
    #[cfg(feature = "engine")]
    stage: Arc<serve::Stage>,
    identity: Mutex<Option<Identity>>,
    inner: Mutex<Inner>,
    /// This pool itself, for work it starts in the background.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    this: std::sync::Weak<Pool>,
}

impl Pool {
    pub fn new(config: PoolConfig) -> Arc<Self> {
        Arc::new_cyclic(|this| Self {
            this: this.clone(),
            #[cfg(feature = "engine")]
            ring: Arc::default(),
            #[cfg(feature = "engine")]
            ring_reason: Arc::default(),
            members: Members::at(&config.home, config.vault.clone()),
            clients: Mutex::default(),
            local: reqwest::Client::builder()
                .no_proxy()
                .build()
                .unwrap_or_default(),
            server: Mutex::new(None),
            ready: Mutex::new(None),
            args: Mutex::new(None),
            own: Mutex::new(None),
            #[cfg(feature = "engine")]
            stage: Arc::default(),
            config,
            identity: Mutex::new(None),
            inner: Mutex::default(),
        })
    }

    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    fn me(&self) -> Option<Arc<Self>> {
        self.this.upgrade()
    }

    /// Closes the ring the pool serves on (every Mac's part stops; requests on it fail with
    /// `reason`).
    #[cfg(feature = "engine")]
    fn close_ring(&self, reason: &str) {
        if let Some(ring) = self
            .ring
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            *self
                .ring_reason
                .lock()
                .unwrap_or_else(PoisonError::into_inner) = Some(reason.to_string());
            ring.close();
        }
    }

    fn inner(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// This Mac's identity, made on first use.
    pub fn identity(&self) -> Result<Identity> {
        let mut slot = self.identity.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(identity) = slot.as_ref() {
            return Ok(identity.clone());
        }
        let identity = Identity::load_or_create(&self.config.vault).map_err(PoolError::internal)?;
        *slot = Some(identity.clone());
        Ok(identity)
    }

    pub fn memberships(&self) -> &Members {
        &self.members
    }

    /// Records this Mac's API server, which relayed member requests go to.
    pub fn attach_server(
        &self,
        port: u16,
        tracker: Arc<crate::api::status::Tracker>,
        ready: Arc<tokio::sync::watch::Sender<crate::cli::serve::Readiness>>,
        args: Arc<crate::cli::serve::ServeArgs>,
    ) {
        *self.server.lock().unwrap_or_else(PoisonError::into_inner) = Some((port, tracker));
        *self.ready.lock().unwrap_or_else(PoisonError::into_inner) = Some(ready);
        *self.args.lock().unwrap_or_else(PoisonError::into_inner) = Some(args);
    }

    /// Whether this Mac lends its memory to a pool's model now (it stays awake meanwhile).
    pub fn lending(&self) -> bool {
        #[cfg(feature = "engine")]
        return matches!(self.stage.get().state, "loading" | "connecting" | "serving");
        #[cfg(not(feature = "engine"))]
        false
    }

    /// Drops this Mac's own model (its memory goes to the pool) and remembers it, to load it
    /// again when the pool is over.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    fn drop_own_model(&self) {
        use crate::cli::serve::Readiness;
        let ready = self.ready.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(ready) = ready.as_ref() else {
            return;
        };
        let before = match ready.send_replace(Readiness::Loading) {
            Readiness::Ready(loaded) => Ok(loaded.model_id.clone()),
            Readiness::Failed(error) => Err(error),
            Readiness::Loading => return,
        };
        // A pool's own model (re-planned) is not this Mac's.
        if !self.serves_pool() {
            self.own
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(before);
        }
    }

    /// Whether this Mac's server serves the pool's model now (it hosts one).
    fn serves_pool(&self) -> bool {
        self.inner()
            .hosting
            .as_ref()
            .is_some_and(|h| h.model.is_some())
    }

    /// The pool is over for this Mac: its part stops and the model it served before comes back
    /// (or the server says it has none).
    pub fn restore_own_model(&self) {
        #[cfg(feature = "engine")]
        self.stage.stop();
        let ready = self
            .ready
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let args = self
            .args
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let own = self
            .own
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let (Some(ready), Some(args), Some(own)) = (ready, args, own) else {
            return;
        };
        let name = match own {
            Ok(name) => name,
            Err(none) => {
                ready.send_replace(crate::cli::serve::Readiness::Failed(none));
                return;
            }
        };
        ready.send_replace(crate::cli::serve::Readiness::Loading);
        std::thread::spawn(move || {
            let state = match crate::cli::serve::load_named(&args, &name) {
                Ok(loaded) => {
                    loaded.handle.queue().set_capacity(args.queue);
                    crate::cli::serve::Readiness::Ready(Arc::new(loaded))
                }
                Err(error) => crate::cli::serve::Readiness::Failed(error),
            };
            ready.send_replace(state);
        });
    }

    /// Whether this server relays to a remote GPU: a pool and remote mode exclude each
    /// other.
    fn relaying(&self) -> bool {
        self.args
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_ref()
            .is_some_and(|a| a.relay.is_some())
    }

    fn server(&self) -> Option<(u16, Arc<crate::api::status::Tracker>)> {
        self.server
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Where this member's agents' requests go now: the host, while this Mac lends its memory
    /// to the pool's model.
    pub fn relay_target(&self) -> Option<(reqwest::Client, String)> {
        let address = self
            .inner()
            .joined
            .as_ref()
            .map(|j| (j.host.mac_id.clone(), j.address.clone()))?;
        #[cfg(feature = "engine")]
        if self.stage.get().state != "serving" {
            return None;
        }
        let client = self.client_for(&address.0).ok()?;
        Some((client, address.1))
    }

    /// The pool port's address while it listens.
    pub fn pool_addr(&self) -> Option<SocketAddr> {
        self.inner().listening.as_ref().map(|l| l.addr)
    }

    /// Opens the pool port (TLS, client certificates asked for) unless it is open.
    async fn listen(self: &Arc<Self>) -> Result<SocketAddr> {
        if let Some(addr) = self.pool_addr() {
            return Ok(addr);
        }
        let identity = self.identity()?;
        let config = tls::server_config(&identity).map_err(PoolError::internal)?;
        let tcp = tokio::net::TcpListener::bind((self.config.bind, self.config.port))
            .await
            .map_err(|e| {
                PoolError::internal(format!(
                    "cannot listen on the pool port {}: {e}",
                    self.config.port
                ))
            })?;
        let addr = tcp
            .local_addr()
            .map_err(|e| PoolError::internal(e.to_string()))?;
        let app = self
            .clone()
            .router()
            .into_make_service_with_connect_info::<tls::Peer>();
        let listener = tls::Listener::new(tcp, config);
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        self.inner().listening = Some(Listening { addr, server });
        Ok(addr)
    }

    /// Closes the pool port (nothing beyond loopback without a pool).
    fn close(inner: &mut Inner) {
        if let Some(listening) = inner.listening.take() {
            listening.server.abort();
        }
    }

    /// [`Pool::close`], unless this Mac is in a pool or joining one.
    fn close_unused(&self) {
        let mut inner = self.inner();
        if inner.joined.is_none() && inner.hosting.is_none() && inner.joining.is_none() {
            Self::close(&mut inner);
        }
    }

    /// Refuses when this Mac is in a pool already, or relays to a remote GPU.
    fn refuse_second(&self) -> Result<()> {
        let inner = self.inner();
        if inner.hosting.is_some() {
            return Err(PoolError::usage(
                "this Mac hosts a pool; end it first (mrun pool leave)",
            ));
        }
        if inner.joined.is_some() {
            return Err(PoolError::usage(
                "this Mac is in a pool; leave it first (mrun pool leave)",
            ));
        }
        drop(inner);
        self.refuse_relaying()
    }

    /// The members answering now (hosting), in stage order after the host.
    pub fn live_members(&self) -> Vec<Member> {
        self.inner()
            .hosting
            .as_ref()
            .map(|h| {
                h.members
                    .iter()
                    .filter(|m| m.state != "lost")
                    .cloned()
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The public pool summary for status polling. Never opens the credential store.
    pub(crate) fn summary(&self) -> Value {
        Self::pool_snapshot(&mut self.inner())
    }

    fn pool_snapshot(inner: &mut Inner) -> Value {
        let now = Instant::now();
        if let Some(h) = inner.hosting.as_mut() {
            h.waiting.retain(|w| !w.expired(now));
        }
        let address = inner.listening.as_ref().map(|l| l.addr.to_string());
        if let Some(h) = &inner.hosting {
            json!({
                "role": "host",
                "name": h.name,
                "model": h.model,
                "degraded": h.degraded,
                "recovery": h.recovery,
                "replanning": h.replanning,
                "unencrypted": h.unencrypted,
                "plan": h.plan,
                "address": address,
                "members": h.members,
                "waiting": h.waiting.iter().map(Waiting::json).collect::<Vec<_>>(),
            })
        } else if let Some(j) = &inner.joined {
            json!({
                "role": "member",
                "name": j.pool,
                "host": {"mac_id": j.host.mac_id, "name": j.host.name},
                "address": j.address,
                "unencrypted": j.unencrypted,
            })
        } else {
            Value::Null
        }
    }

    /// `GET /mrun/pool`.
    pub fn status(&self) -> Value {
        let me = self.identity().ok().map(|i| i.mac_id());
        let mut inner = self.inner();
        let pool = Self::pool_snapshot(&mut inner);
        json!({
            "this": {"mac_id": me, "name": self.config.name, "chip": self.config.chip,
                "memory_bytes": self.config.memory_bytes},
            "pool": pool,
            "joining": inner.joining.as_ref().map(|j| json!({
                "pool": j.welcome.pool, "host": j.welcome.host, "code": j.code,
                "unencrypted": j.welcome.unencrypted})),
            // A member out of its pool (lost, or the host restarted) rejoins it without a code.
            "rejoin": (inner.hosting.is_none() && inner.joined.is_none())
                .then(|| self.last_host().map(|h| json!({"host": h.name, "mac_id": h.mac_id})))
                .flatten(),
            "memberships": self.members.list(),
        })
    }

    /// Starts hosting: the pool port listens and the pool is announced.
    pub async fn start(self: &Arc<Self>, name: Option<String>, unencrypted: bool) -> Result<Value> {
        self.refuse_second()?;
        let identity = self.identity()?;
        let addr = self.listen().await?;
        let name = name.unwrap_or_else(|| format!("{}'s pool", short_name(&self.config.name)));
        let announced = discovery::Announced {
            name: name.clone(),
            host: self.config.name.clone(),
            host_id: identity.mac_id(),
            members: 1,
            model: None,
            protocol: discovery::PROTOCOL,
            addresses: Vec::new(),
        };
        let announcement = if self.config.announce {
            Some(
                discovery::Announcement::start(&announced, addr.port())
                    .map_err(PoolError::internal)?,
            )
        } else {
            None
        };
        let mut watch = tokio::task::JoinSet::new();
        watch.spawn(health(self.clone()));
        let mut inner = self.inner();
        inner.joining = None;
        inner.hosting = Some(Hosting {
            started: Instant::now(),
            name,
            model: None,
            degraded: None,
            recovery: None,
            waiting_for: None,
            replanning: false,
            again: false,
            unencrypted,
            server: None,
            plan: None,
            members: Vec::new(),
            asked: Vec::new(),
            waiting: Vec::new(),
            announcement,
            _health: watch,
        });
        drop(inner);
        Ok(self.status())
    }

    /// How this Mac describes itself to a host.
    fn hello(&self, port: u16, commitment: String) -> Hello {
        Hello {
            name: self.config.name.clone(),
            chip: self.config.chip.clone(),
            memory_bytes: self.config.memory_bytes,
            power: crate::runtime::power::power_source().into(),
            protocol: discovery::PROTOCOL,
            commitment,
            port,
        }
    }

    /// Asks the pool at `address` (`host:port`) to join; returns the code to compare.
    pub async fn join(self: &Arc<Self>, address: &str) -> Result<Value> {
        self.refuse_second()?;
        self.inner().joining = None;
        let port = self.listen().await?.port();
        let asked = self.ask(address, port).await;
        let answer = asked.map(|joining| {
            let answer = json!({"pool": joining.welcome.pool, "host": joining.welcome.host,
                "code": joining.code, "unencrypted": joining.welcome.unencrypted});
            self.inner().joining = Some(joining);
            answer
        });
        self.close_unused();
        answer
    }

    /// The member's side of [`join`], up to the code.
    async fn ask(&self, address: &str, port: u16) -> Result<Joining> {
        let identity = self.identity()?;
        let nonce = join::nonce().map_err(|e| PoolError::internal(e.to_string()))?;
        let commitment = join::commitment(&identity.certificate, &nonce);
        let unreachable = |e: reqwest::Error| {
            PoolError::new(
                StatusCode::BAD_GATEWAY,
                "E060",
                format!(
                    "cannot reach the pool at {address}: {}",
                    crate::util::why(e)
                ),
            )
        };
        let response = tls::client(&identity, None)
            .map_err(PoolError::internal)?
            .post(format!("https://{address}/pool/v1/hello"))
            .json(&self.hello(port, commitment))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(unreachable)?;
        let certificate = tls::server_certificate(&response)
            .ok_or_else(|| PoolError::internal("the pool sent no certificate"))?;
        if !response.status().is_success() {
            return Err(refusal(response).await);
        }
        let welcome: Welcome = response.json().await.map_err(unreachable)?;
        if ![&welcome.pool, &welcome.host]
            .iter()
            .all(|t| join::printable(t))
        {
            return Err(PoolError::usage(
                "the pool's name or its host's has characters mrun does not show",
            ));
        }
        // From here on only with the Mac that sent this nonce: its certificate is in the code.
        let client =
            tls::client(&identity, Some(certificate.clone())).map_err(PoolError::internal)?;
        let revealed = client
            .post(format!("https://{address}/pool/v1/reveal"))
            .json(&json!({"nonce": nonce}))
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(unreachable)?;
        if !revealed.status().is_success() {
            return Err(refusal(revealed).await);
        }
        Ok(Joining {
            code: join::code(&certificate, &identity.certificate, &welcome.nonce, &nonce),
            welcome,
            address: address.to_string(),
            certificate,
            client,
        })
    }

    /// The member's answer to its join: `yes` waits until the host decided. With `code`, the
    /// answer counts only when it is the code this Mac shows (the person read the host's); a
    /// wrong one ends the join.
    pub async fn confirm(&self, yes: bool, code: Option<&str>) -> Result<Value> {
        let Some(joining) = self.inner().joining.take() else {
            return Err(PoolError::usage(
                "no join is waiting for an answer (mrun pool join)",
            ));
        };
        let answered = self.answer(joining, yes, code).await;
        self.close_unused();
        answered
    }

    async fn answer(&self, joining: Joining, yes: bool, code: Option<&str>) -> Result<Value> {
        let same = code.is_none_or(|code| code.replace(' ', "") == joining.code);
        let confirm = joining
            .client
            .post(format!("https://{}/pool/v1/confirm", joining.address))
            .json(&json!({"yes": yes && same}));
        if !(yes && same) {
            let _ = confirm.timeout(Duration::from_secs(3)).send().await;
            if !same {
                return Err(PoolError::usage(
                    "the codes differ: this is not the Mac you meant to join, or someone is in between",
                ));
            }
            return Ok(json!({"joined": false, "reason": "declined"}));
        }
        let response = confirm
            .timeout(join::JOIN_WINDOW + Duration::from_secs(5))
            .send()
            .await
            .map_err(|e| PoolError::new(StatusCode::BAD_GATEWAY, "E060", e.to_string()))?;
        if !response.status().is_success() {
            return Err(refusal(response).await);
        }
        let host = Membership {
            mac_id: identity::mac_id(&joining.certificate),
            name: joining.welcome.host.clone(),
            chip: String::new(),
            memory_bytes: 0,
            role: Role::Member,
            joined_at: crate::api::record::rfc3339_now(),
            address: Some(joining.address.clone()),
        };
        self.members
            .add(host.clone(), &joining.certificate)
            .map_err(PoolError::internal)?;
        self.inner().joined = Some(Joined {
            unencrypted: joining.welcome.unencrypted,
            pool: joining.welcome.pool.clone(),
            host,
            address: joining.address,
        });
        Ok(json!({"joined": true, "pool": joining.welcome.pool}))
    }

    /// The host's decision on a waiting join.
    pub fn admit(&self, mac_id: &str, yes: bool) -> Result<Value> {
        let inner = self.inner();
        let waiting = inner
            .hosting
            .as_ref()
            .and_then(|h| h.waiting.iter().find(|w| w.mac_id == mac_id))
            .ok_or_else(|| PoolError::usage("no Mac with that id is waiting to join"))?;
        waiting.decision.send_replace(Some(yes));
        Ok(json!({"admitted": yes, "mac_id": mac_id}))
    }

    /// A client towards `mac_id`, pinned to its certificate; one for all requests to it.
    fn client_for(&self, mac_id: &str) -> Result<reqwest::Client> {
        let mut clients = self.clients.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(client) = clients.get(mac_id) {
            return Ok(client.clone());
        }
        let pin = self
            .members
            .pin(mac_id)
            .ok_or_else(|| PoolError::usage("this Mac is not paired with that Mac"))?;
        let client = tls::client(&self.identity()?, Some(pin)).map_err(PoolError::internal)?;
        clients.insert(mac_id.to_string(), client.clone());
        Ok(client)
    }

    /// Forgets the membership with `mac_id`; `false` when there was none.
    fn forget(&self, mac_id: &str) -> Result<bool> {
        self.clients
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(mac_id);
        self.members.remove(mac_id).map_err(PoolError::internal)
    }

    /// Leaves: a member leaves its pool and forgets it; the host ends its pool for everyone
    /// (memberships stay, so members can rejoin a restarted pool).
    pub async fn leave(&self) -> Result<Value> {
        let (hosting, joined) = {
            let mut inner = self.inner();
            inner.joining = None;
            Self::close(&mut inner);
            (inner.hosting.take(), inner.joined.take())
        };
        if let Some(joined) = joined {
            if let Ok(client) = self.client_for(&joined.host.mac_id) {
                let _ = client
                    .post(format!("https://{}/pool/v1/bye", joined.address))
                    .timeout(Duration::from_secs(3))
                    .send()
                    .await;
            }
            self.forget(&joined.host.mac_id)?;
            self.restore_own_model();
            return Ok(json!({"left": joined.pool}));
        }
        if let Some(hosting) = hosting {
            for member in &hosting.members {
                if let Ok(client) = self.client_for(&member.mac_id) {
                    let _ = client
                        .post(format!("https://{}/pool/v1/ended", member.address))
                        .timeout(Duration::from_secs(3))
                        .send()
                        .await;
                }
            }
            drop(hosting.announcement);
            #[cfg(feature = "engine")]
            self.close_ring("the pool ended");
            if hosting.model.is_some() {
                self.restore_own_model();
            }
            return Ok(json!({"ended": hosting.name}));
        }
        Err(PoolError::usage("this Mac is in no pool"))
    }

    /// The host removes a member: both Macs forget the membership.
    pub async fn remove(&self, mac_id: &str) -> Result<Value> {
        let member = {
            let mut inner = self.inner();
            let hosting = inner
                .hosting
                .as_mut()
                .ok_or_else(|| PoolError::usage("this Mac hosts no pool"))?;
            let at = hosting.members.iter().position(|m| m.mac_id == mac_id);
            at.map(|i| hosting.members.remove(i))
        };
        if let Some(member) = &member
            && let Ok(client) = self.client_for(mac_id)
        {
            let _ = client
                .post(format!("https://{}/pool/v1/bye", member.address))
                .timeout(Duration::from_secs(3))
                .send()
                .await;
        }
        let known = self.forget(mac_id)?;
        if member.is_none() && !known {
            return Err(PoolError::usage("no member with that id"));
        }
        if member.is_some() {
            self.serve_again();
        }
        Ok(json!({"removed": mac_id}))
    }

    /// Whether this Mac hosts an unencrypted pool.
    #[cfg_attr(not(feature = "engine"), allow(dead_code))]
    fn unencrypted(&self) -> bool {
        self.inner().hosting.as_ref().is_some_and(|h| h.unencrypted)
    }

    /// A member's place in its pool's queue, asked of the host (counts only).
    pub async fn place(&self) -> Option<Value> {
        let (host, address) = {
            let inner = self.inner();
            let joined = inner.joined.as_ref()?;
            (joined.host.mac_id.clone(), joined.address.clone())
        };
        let client = self.client_for(&host).ok()?;
        client
            .get(format!("https://{address}/pool/v1/queue"))
            .timeout(Duration::from_secs(1))
            .send()
            .await
            .ok()?
            .json()
            .await
            .ok()
    }

    /// Refuses a pool while this server relays to a remote GPU.
    fn refuse_relaying(&self) -> Result<()> {
        if self.relaying() {
            return Err(PoolError::usage(
                "this Mac relays to a remote GPU (mrun cloud); stop that first (mrun cloud down)",
            ));
        }
        Ok(())
    }

    /// The host this Mac joined last (a membership it keeps to rejoin).
    fn last_host(&self) -> Option<Membership> {
        self.members
            .list()
            .into_iter()
            .filter(|m| m.role == Role::Member && m.address.is_some())
            .max_by(|a, b| a.joined_at.cmp(&b.joined_at))
    }

    /// Rejoins the pool this Mac was in (after a loss, or its host's restart): the membership
    /// is the credential, no new code.
    pub async fn rejoin(self: &Arc<Self>) -> Result<Value> {
        self.refuse_second()?;
        let host = self.last_host().ok_or_else(|| {
            PoolError::usage("this Mac was in no pool to rejoin (mrun pool join <pool>)")
        })?;
        let address = host.address.clone().unwrap_or_default();
        let client = self.client_for(&host.mac_id)?;
        let port = self.listen().await?.port();
        let answer = client
            .post(format!("https://{address}/pool/v1/rejoin"))
            .json(&self.hello(port, String::new()))
            .timeout(Duration::from_secs(10))
            .send()
            .await;
        let answer = match answer {
            Ok(r) if r.status().is_success() => Ok(r.json::<Value>().await.unwrap_or_default()),
            Ok(r) => Err(refusal(r).await),
            Err(e) => Err(PoolError::new(
                StatusCode::BAD_GATEWAY,
                "E060",
                format!("{} does not answer: {}", host.name, crate::util::why(e)),
            )),
        };
        let welcome = match answer {
            Ok(welcome) => welcome,
            Err(error) => {
                self.close_unused();
                return Err(error);
            }
        };
        let pool = welcome["pool"].as_str().unwrap_or_default().to_string();
        self.inner().joined = Some(Joined {
            unencrypted: welcome["unencrypted"] == true,
            pool: pool.clone(),
            host,
            address,
        });
        Ok(json!({"joined": true, "pool": pool}))
    }

    /// Serves the pool's model again on the Macs answering now, in the background (a Mac left,
    /// was removed, was lost or came back while the pool served). While it is doing that, it
    /// starts over after.
    fn serve_again(&self) {
        #[cfg(feature = "engine")]
        {
            if let Some(hosting) = self.inner().hosting.as_mut()
                && hosting.replanning
            {
                hosting.again = true;
                return;
            }
            if let Some(pool) = self.me() {
                tokio::spawn(async move {
                    let _ = pool.replan().await;
                });
            }
        }
    }

    /// The pool port's routes, by who may call them. TLS lets any Mac connect; each group checks
    /// the peer's certificate and its role now before a body is read.
    fn router(self: Arc<Self>) -> axum::Router {
        // Anyone: the join's own code decides.
        let joining = axum::Router::new()
            .route("/pool/v1/hello", post(hello))
            .route("/pool/v1/reveal", post(reveal))
            .route("/pool/v1/confirm", post(confirm))
            .layer(axum::extract::DefaultBodyLimit::max(16 << 10));
        let paired = axum::Router::new()
            .route("/pool/v1/bye", post(bye))
            .route("/pool/v1/rejoin", post(rejoin));
        // The host of the pool this Mac is in.
        let from_host = axum::Router::new()
            .route("/pool/v1/ended", post(ended))
            .route("/pool/v1/heartbeat", get(heartbeat))
            .route("/pool/v1/echo", post(echo))
            .merge(Self::stage_routes())
            .layer(axum::extract::DefaultBodyLimit::max(8 << 20));
        // The members of the pool this Mac hosts.
        let from_member = axum::Router::new()
            .route("/v1/chat/completions", post(relay_in))
            .route("/v1/messages", post(relay_in))
            .route("/v1/messages/count_tokens", post(relay_in))
            .route("/v1/responses", post(relay_in))
            .route("/v1/models", get(relay_in))
            .route("/v1/models/{id}", get(relay_in))
            .route("/pool/v1/sessions", get(member_sessions))
            .route("/pool/v1/queue", get(member_queue))
            .route("/pool/v1/excerpt/{id}", get(member_excerpt));
        joining
            .merge(self.only(paired, Self::pinned))
            .merge(self.only(from_host, Self::is_host))
            .merge(self.only(from_member, Self::is_member))
            .with_state(self)
    }

    /// `routes`, for the Macs `allowed` accepts.
    fn only(
        self: &Arc<Self>,
        routes: axum::Router<Arc<Self>>,
        allowed: fn(&Self, &tls::Peer) -> bool,
    ) -> axum::Router<Arc<Self>> {
        let check = move |State(pool): State<Arc<Self>>,
                          ConnectInfo(peer): ConnectInfo<tls::Peer>,
                          request: Request,
                          next: Next| async move {
            if allowed(&pool, &peer) {
                return next.run(request).await;
            }
            PoolError::new(
                StatusCode::FORBIDDEN,
                "E061",
                "this Mac may not ask that of this pool",
            )
            .into_response()
        };
        routes.route_layer(middleware::from_fn_with_state(self.clone(), check))
    }

    #[cfg(feature = "engine")]
    fn stage_routes() -> axum::Router<Arc<Self>> {
        axum::Router::new()
            .route("/pool/v1/spec", get(serve::spec))
            .route("/pool/v1/load", post(serve::load))
            .route("/pool/v1/stage", get(serve::stage))
    }

    #[cfg(not(feature = "engine"))]
    fn stage_routes() -> axum::Router<Arc<Self>> {
        axum::Router::new()
    }

    /// Whether `peer` is a Mac this one is paired with.
    fn pinned(&self, peer: &tls::Peer) -> bool {
        self.members
            .pin(&peer.mac_id)
            .is_some_and(|pin| pin == peer.certificate)
    }

    /// Whether `peer` hosts the pool this Mac is in now.
    fn is_host(&self, peer: &tls::Peer) -> bool {
        let joined = self
            .inner()
            .joined
            .as_ref()
            .is_some_and(|j| j.host.mac_id == peer.mac_id);
        joined && self.pinned(peer)
    }

    /// Whether `peer` is in the pool this Mac hosts now.
    fn is_member(&self, peer: &tls::Peer) -> bool {
        let member = self
            .inner()
            .hosting
            .as_ref()
            .is_some_and(|h| h.members.iter().any(|m| m.mac_id == peer.mac_id));
        member && self.pinned(peer)
    }
}

/// "Ben" from "Ben's MacBook Pro"; the whole name otherwise.
fn short_name(name: &str) -> &str {
    name.split_once("'s ")
        .or_else(|| name.split_once("’s "))
        .map_or(name, |(owner, _)| owner)
}

async fn refusal(response: reqwest::Response) -> PoolError {
    let status = response.status();
    // mrun before protocol 2 cannot read today's hello at all.
    if status == StatusCode::UNPROCESSABLE_ENTITY {
        return other_version("the pool's host");
    }
    let body: Value = response.json().await.unwrap_or_default();
    PoolError::new(
        status,
        match body["error"]["code"].as_str() {
            Some("E063") => "E063",
            Some("E060") => "E060",
            _ => "E061",
        },
        body["error"]["message"]
            .as_str()
            .unwrap_or("the pool refused the join")
            .to_string(),
    )
}

fn other_version(who: &str) -> PoolError {
    PoolError::new(
        StatusCode::CONFLICT,
        "E063",
        format!("{who} runs another mrun version; update mrun on both Macs"),
    )
}

/// The hello in `body`, when it is of this protocol (checked first: another one's hello may have
/// other fields).
fn read_hello(body: Value) -> Result<Hello> {
    if body["protocol"] != discovery::PROTOCOL {
        return Err(other_version("the joining Mac"));
    }
    serde_json::from_value(body)
        .ok()
        .filter(Hello::printable)
        .ok_or_else(|| PoolError::usage("this is no request to join a pool"))
}

/// A Mac asks to join: it commits to its nonce and gets this Mac's.
async fn hello(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    Json(body): Json<Value>,
) -> Result<Json<Welcome>> {
    let hello = read_hello(body)?;
    let mut inner = pool.inner();
    let hosting = inner
        .hosting
        .as_mut()
        .ok_or_else(|| PoolError::new(StatusCode::NOT_FOUND, "E061", "this Mac hosts no pool"))?;
    let nonce = join::ask(&mut hosting.asked, &peer.certificate, hello, Instant::now())
        .map_err(|e| PoolError::internal(e.to_string()))?
        .ok_or_else(|| {
            PoolError::new(
                StatusCode::TOO_MANY_REQUESTS,
                "E061",
                "too many Macs asked to join; try again in 2 minutes",
            )
        })?;
    Ok(Json(Welcome {
        pool: hosting.name.clone(),
        host: pool.config.name.clone(),
        nonce,
        unencrypted: hosting.unencrypted,
    }))
}

/// The joining Mac reveals its nonce: the one it committed to, or there is no join. Now both
/// show the code.
async fn reveal(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let identity = pool.identity()?;
    let mut inner = pool.inner();
    let hosting = inner
        .hosting
        .as_mut()
        .ok_or_else(|| PoolError::new(StatusCode::NOT_FOUND, "E061", "this Mac hosts no pool"))?;
    let (hello, code) = join::reveal(
        &mut hosting.asked,
        &identity.certificate,
        &peer.certificate,
        body["nonce"].as_str().unwrap_or_default(),
        Instant::now(),
    )
    .ok_or_else(|| PoolError::usage("this is not the join this Mac began; ask to join again"))?;
    hosting
        .waiting
        .retain(|w| w.certificate != peer.certificate);
    hosting.waiting.push(Waiting {
        mac_id: peer.mac_id,
        certificate: peer.certificate,
        hello,
        code,
        since: Instant::now(),
        decision: tokio::sync::watch::channel(None).0,
    });
    Ok(Json(json!({"waiting": true})))
}

/// The member's answer; with yes, waits for the host's.
async fn confirm(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    Json(answer): Json<Value>,
) -> Result<Json<Value>> {
    // Its join, taken off the list.
    let take = || {
        let mut inner = pool.inner();
        let waiting = &mut inner.hosting.as_mut()?.waiting;
        let at = waiting
            .iter()
            .position(|w| w.certificate == peer.certificate)?;
        Some(waiting.remove(at))
    };
    if answer["yes"] != true {
        take();
        return Ok(Json(json!({"joined": false})));
    }
    let (decision, since) = pool
        .inner()
        .hosting
        .as_ref()
        .and_then(|h| h.waiting.iter().find(|w| w.certificate == peer.certificate))
        .map(|w| (w.decision.subscribe(), w.since))
        .ok_or_else(|| PoolError::usage("no join from this Mac is waiting"))?;
    let decided = join::decided(decision, since).await;
    let waiting = take();
    if let Err(refused) = decided {
        let message = match refused {
            Refused::Declined => "the host declined the join",
            Refused::Expired => "nobody answered within 2 minutes",
        };
        return Err(PoolError::new(StatusCode::FORBIDDEN, "E061", message));
    }
    let hello = waiting
        .ok_or_else(|| PoolError::usage("the pool ended"))?
        .hello;
    let membership = Membership {
        mac_id: peer.mac_id.clone(),
        name: hello.name.clone(),
        chip: hello.chip.clone(),
        memory_bytes: hello.memory_bytes,
        role: Role::Host,
        joined_at: crate::api::record::rfc3339_now(),
        address: None,
    };
    pool.members
        .add(membership, &peer.certificate)
        .map_err(PoolError::internal)?;
    if let Some(hosting) = pool.inner().hosting.as_mut() {
        hosting.include(&peer, hello);
    }
    Ok(Json(json!({"joined": true})))
}

/// The other Mac leaves (a member) or removes this one (the host): forget the membership.
async fn bye(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
) -> Result<Json<Value>> {
    let (left, removed) = {
        let mut inner = pool.inner();
        let left = inner.hosting.as_mut().is_some_and(|h| {
            let before = h.members.len();
            h.members.retain(|m| m.mac_id != peer.mac_id);
            h.members.len() < before && h.model.is_some()
        });
        let removed = inner
            .joined
            .as_ref()
            .is_some_and(|j| j.host.mac_id == peer.mac_id);
        if removed {
            inner.joined = None;
            Pool::close(&mut inner);
        }
        (left, removed)
    };
    pool.forget(&peer.mac_id)?;
    if left {
        pool.serve_again();
    }
    if removed {
        pool.restore_own_model();
    }
    Ok(Json(json!({"bye": true})))
}

/// The host ended its pool: this member is out of it, and keeps the membership to rejoin.
async fn ended(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
) -> Json<Value> {
    let ended = {
        let mut inner = pool.inner();
        let ended = inner
            .joined
            .as_ref()
            .is_some_and(|j| j.host.mac_id == peer.mac_id);
        if ended {
            inner.joined = None;
            Pool::close(&mut inner);
        }
        ended
    };
    if ended {
        pool.restore_own_model();
    }
    Json(json!({"ended": true}))
}

/// A member is back (after a loss, or this host's restart): pinned, so no code.
async fn rejoin(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    Json(body): Json<Value>,
) -> Result<Json<Value>> {
    let hello = read_hello(body)?;
    if pool
        .members
        .get(&peer.mac_id)
        .is_none_or(|m| m.role != Role::Host)
    {
        return Err(PoolError::new(
            StatusCode::FORBIDDEN,
            "E061",
            "this Mac is not a member of the pool",
        ));
    }
    let (answer, awaited) = {
        let mut inner = pool.inner();
        let hosting = inner.hosting.as_mut().ok_or_else(|| {
            PoolError::new(StatusCode::NOT_FOUND, "E061", "this Mac hosts no pool now")
        })?;
        hosting.include(&peer, hello);
        (
            json!({"pool": hosting.name, "unencrypted": hosting.unencrypted}),
            hosting.awaits(&peer.mac_id),
        )
    };
    if awaited {
        pool.serve_again();
    }
    Ok(Json(answer))
}

/// A member's heartbeat: its stage and power.
async fn heartbeat(State(pool): State<Arc<Pool>>) -> Json<Value> {
    #[cfg(feature = "engine")]
    let stage = json!(pool.stage.get());
    #[cfg(not(feature = "engine"))]
    let stage = json!({"state": "idle"});
    let _ = &pool;
    Json(json!({"ok": true, "stage": stage, "power": crate::runtime::power::power_source()}))
}

/// Heartbeats missed in a row before a member counts as lost (within 5 s; three
/// beats and a wait take at most 4).
const MISSES: u32 = 3;
const BEAT: Duration = Duration::from_secs(1);
const BEAT_WAIT: Duration = Duration::from_millis(900);

/// The host's watch over its members while it hosts: a heartbeat each second to all at once; a
/// member that misses [`MISSES`] is lost, the ring closes (requests on it fail at once) and the
/// pool is degraded until it returns.
async fn health(pool: Arc<Pool>) {
    let mut beats = tokio::time::interval(BEAT);
    loop {
        beats.tick().await;
        let members = pool
            .inner()
            .hosting
            .as_ref()
            .map(|h| h.members.clone())
            .unwrap_or_default();
        let answers =
            futures_util::future::join_all(members.iter().map(|member| beat(&pool, member))).await;
        for (member, answer) in members.iter().zip(answers) {
            pool.heard(&member.mac_id, answer.as_ref());
        }
    }
}

/// One heartbeat of `member`: its answer in time.
async fn beat(pool: &Pool, member: &Member) -> Option<Value> {
    let client = pool.client_for(&member.mac_id).ok()?;
    let answer = client
        .get(format!("https://{}/pool/v1/heartbeat", member.address))
        .timeout(BEAT_WAIT)
        .send()
        .await
        .ok()?;
    answer.error_for_status().ok()?.json().await.ok()
}

impl Pool {
    /// Records a member's answer to a heartbeat, or a missed one.
    fn heard(&self, mac_id: &str, beat: Option<&Value>) {
        let mut lost = None;
        let mut back = false;
        if let Some(h) = self.inner().hosting.as_mut()
            && let Some(at) = h.members.iter().position(|m| m.mac_id == mac_id)
        {
            let awaited = h.awaits(mac_id);
            let m = &mut h.members[at];
            if let Some(b) = beat {
                m.missed = 0;
                back = m.state == "lost" && awaited;
                if let Some(state) = b["stage"]["state"].as_str() {
                    m.state = if state == "idle" { "joined" } else { state }.into();
                }
                if let Some(power) = b["power"].as_str() {
                    m.power = power.into();
                }
                // Nothing served: a Mac back is all the pool waited for.
                if h.model.is_none() && h.members.iter().all(|m| m.state != "lost") {
                    h.degraded = None;
                }
            } else {
                m.missed += 1;
                if m.missed == MISSES {
                    m.state = "lost".into();
                    let reason = format!("{} stopped answering", m.name);
                    h.degraded = Some(reason.clone());
                    lost = Some(reason);
                }
            }
        }
        if let Some(reason) = &lost {
            #[cfg(feature = "engine")]
            self.close_ring(reason);
            #[cfg(not(feature = "engine"))]
            let _ = reason;
        }
        // The rest may still hold the model: serve it on them, else wait.
        if back || (lost.is_some() && self.serves_pool()) {
            self.serve_again();
        }
    }
}

/// The address of `uri` (a path this port routes) on this Mac's own server. `None` when URL
/// rules read another path in it: they resolve `..`, `%2e%2e` and `\`, which routing does not,
/// and the rest of that server is for this Mac alone.
fn own_url(port: u16, uri: &axum::http::Uri) -> Option<String> {
    let url = format!("http://127.0.0.1:{port}{}", uri.path_and_query()?);
    let parsed = reqwest::Url::parse(&url).ok()?;
    (parsed.path() == uri.path()).then(|| parsed.into())
}

/// A member's API call: to this Mac's own server, naming the member.
async fn relay_in(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    request: Request,
) -> Response {
    let Some((port, _)) = pool.server() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let (parts, body) = request.into_parts();
    let Some(url) = own_url(port, &parts.uri) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    relay::forward(
        &pool.local,
        parts.method,
        url,
        &parts.headers,
        Some((MEMBER_HEADER, &peer.mac_id)),
        body,
    )
    .await
}

/// A member's own sessions on this host (counters; its excerpts below).
async fn member_sessions(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
) -> Response {
    let Some((_, tracker)) = pool.server() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let history = tracker
        .history
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    Json(history.json_for(Some(&peer.mac_id), tracker.uptime_ms())).into_response()
}

/// A member's place in the pool's queue: whether its request runs now, how many of its own
/// wait, and how many of others' wait.
async fn member_queue(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
) -> Response {
    let Some((_, tracker)) = pool.server() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    Json(own_place(&tracker.pool_queue(), &peer.mac_id)).into_response()
}

/// `queue` (the host's) as `member` sees it: only counts, no other member named.
fn own_place(queue: &Value, member: &str) -> Value {
    let mine = |v: &Value| v["member"] == member;
    let waiting = queue["waiting"].as_array().cloned().unwrap_or_default();
    let count = |own: bool| -> u64 {
        waiting
            .iter()
            .filter(|w| mine(w) == own)
            .map(|w| w["waiting"].as_u64().unwrap_or(0))
            .sum()
    };
    json!({
        "running": queue["running"].is_object(),
        "yours_running": mine(&queue["running"]),
        "yours_waiting": count(true),
        "others_waiting": count(false),
    })
}

/// The text around a divergence of one of the member's own requests (decoded on the host, where
/// the tokens are).
async fn member_excerpt(
    State(pool): State<Arc<Pool>>,
    ConnectInfo(peer): ConnectInfo<tls::Peer>,
    axum::extract::Path(id): axum::extract::Path<u64>,
) -> Response {
    let Some((port, _)) = pool.server() else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let url = format!("http://127.0.0.1:{port}/mrun/requests/{id}/excerpt");
    match pool
        .local
        .get(url)
        .header(MEMBER_HEADER, &peer.mac_id)
        .send()
        .await
    {
        Ok(r) => (
            StatusCode::from_u16(r.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            Json(r.json::<Value>().await.unwrap_or_default()),
        )
            .into_response(),
        Err(_) => StatusCode::BAD_GATEWAY.into_response(),
    }
}

/// The link measurement's transfer: the bytes received.
async fn echo(body: axum::body::Bytes) -> Json<Value> {
    Json(json!({"bytes": body.len()}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polling_the_pool_summary_does_not_create_an_identity() {
        let home = tempfile::tempdir().unwrap();
        let vault = home.path().join("vault");
        let pool = Pool::new(PoolConfig {
            home: home.path().to_owned(),
            vault: Vault::dir(vault.clone()),
            port: 0,
            bind: IpAddr::V4(Ipv4Addr::LOCALHOST),
            announce: false,
            name: "test".into(),
            chip: "test".into(),
            memory_bytes: 0,
        });
        assert!(pool.summary().is_null());
        assert!(pool.identity.lock().unwrap().is_none());
        assert!(!vault.exists());
    }

    /// Routing sees one segment after `/v1/models/`; a URL parser may see its way out of it.
    #[test]
    fn a_relayed_path_is_the_one_that_was_routed() {
        let own = |path: &str| own_url(8484, &path.parse().unwrap());
        for path in [
            "/v1/messages?beta=true",
            "/v1/models/org%2Fname",
            "/v1/models/a..b",
        ] {
            assert_eq!(own(path), Some(format!("http://127.0.0.1:8484{path}")));
        }
        for path in [
            "/v1/../mrun/pool/remove",
            "/v1/%2e%2e/mrun/pool/remove",
            "/v1/.%2E/mrun/pool/remove",
            "/v1/models/..",
            "/v1/models/%2e%2E",
            "/v1/models/..\\..\\mrun\\sessions",
        ] {
            assert_eq!(own(path), None, "{path}");
        }
    }

    fn pool(home: &std::path::Path, name: &str) -> Arc<Pool> {
        Pool::new(PoolConfig {
            home: home.join(name),
            vault: Vault::dir(home.join(name).join("keychain")),
            port: 0,
            bind: IpAddr::V4(Ipv4Addr::LOCALHOST),
            announce: false,
            name: name.into(),
            chip: "test".into(),
            memory_bytes: 0,
        })
    }

    /// Asleep Macs accept nothing and refuse nothing: each heartbeat waits its whole time.
    #[tokio::test]
    async fn several_silent_members_are_all_lost_within_five_seconds() {
        let home = tempfile::tempdir().unwrap();
        let ben = pool(home.path(), "Ben's Mac");
        ben.start(None, false).await.unwrap();
        let mut silent = Vec::new();
        for i in 0..4 {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let certificate = pool(home.path(), &i.to_string())
                .identity()
                .unwrap()
                .certificate;
            let peer = tls::Peer {
                mac_id: identity::mac_id(&certificate),
                certificate,
                addr: listener.local_addr().unwrap(),
            };
            let member = pool(home.path(), &i.to_string());
            let membership = Membership {
                mac_id: peer.mac_id.clone(),
                name: i.to_string(),
                chip: String::new(),
                memory_bytes: 0,
                role: Role::Host,
                joined_at: String::new(),
                address: None,
            };
            ben.members.add(membership, &peer.certificate).unwrap();
            let hello = member.hello(peer.addr.port(), String::new());
            ben.inner().hosting.as_mut().unwrap().include(&peer, hello);
            silent.push(listener);
        }
        tokio::time::sleep(Duration::from_secs(5)).await;
        assert_eq!(ben.live_members().len(), 0, "{}", ben.summary());
        ben.leave().await.unwrap();
    }

    /// What changes while the pool loads its model is not dropped: it starts over after.
    #[cfg(feature = "engine")]
    #[tokio::test]
    async fn a_mac_lost_or_back_during_a_load_makes_the_pool_serve_again() {
        let home = tempfile::tempdir().unwrap();
        let (ben, anna) = (pool(home.path(), "Ben"), pool(home.path(), "Anna"));
        ben.start(None, false).await.unwrap();
        let certificate = anna.identity().unwrap().certificate;
        let peer = tls::Peer {
            mac_id: identity::mac_id(&certificate),
            certificate,
            addr: "127.0.0.1:1".parse().unwrap(),
        };
        let change = |f: &dyn Fn(&mut Hosting)| f(ben.inner().hosting.as_mut().unwrap());
        change(&|h| {
            h._health.abort_all();
            h.include(&peer, anna.hello(1, String::new()));
            (h.model, h.replanning) = (Some("m".into()), true);
        });
        let again = || std::mem::take(&mut ben.inner().hosting.as_mut().unwrap().again);
        for _ in 0..MISSES {
            assert!(!again());
            ben.heard(&peer.mac_id, None);
        }
        assert!(again(), "lost during the load");
        // Back before the pool even waits for it.
        ben.heard(&peer.mac_id, Some(&json!({"stage": {"state": "idle"}})));
        assert!(again(), "back during the load");
        ben.heard(&peer.mac_id, Some(&json!({"stage": {"state": "idle"}})));
        assert!(!again(), "nothing changed");
        ben.leave().await.unwrap();
    }

    /// A Mac without a model of its own says so again after lending its memory, instead of
    /// loading for ever.
    #[cfg(feature = "engine")]
    #[test]
    fn a_mac_without_a_model_says_so_again_after_the_pool() {
        use crate::cli::serve::{Readiness, ServeArgs};
        use clap::Parser;
        #[derive(Parser)]
        struct Wrap {
            #[command(flatten)]
            serve: ServeArgs,
        }
        let home = tempfile::tempdir().unwrap();
        let anna = pool(home.path(), "Anna");
        let none = crate::errors::CliError::new(crate::errors::Code::Internal, "no model");
        let ready = Arc::new(tokio::sync::watch::channel(Readiness::Failed(none)).0);
        let args = Arc::new(Wrap::parse_from(["mrun"]).serve);
        anna.attach_server(1, Arc::default(), ready.clone(), args);
        anna.drop_own_model();
        assert!(matches!(*ready.borrow(), Readiness::Loading));
        anna.restore_own_model();
        assert!(matches!(&*ready.borrow(), Readiness::Failed(e) if e.message == "no model"));
    }

    #[test]
    fn a_member_sees_its_place_and_counts_only() {
        let queue = json!({
            "running": {"member": "anna"},
            "waiting": [{"member": null, "waiting": 2}, {"member": "anna", "waiting": 1},
                {"member": "chris", "waiting": 3}],
        });
        assert_eq!(
            own_place(&queue, "anna"),
            json!({"running": true, "yours_running": true, "yours_waiting": 1, "others_waiting": 5})
        );
        assert_eq!(own_place(&queue, "dana")["yours_running"], false);
        assert!(!own_place(&queue, "dana").to_string().contains("chris"));
    }

    #[test]
    fn short_names_take_the_owner() {
        assert_eq!(short_name("Ben's MacBook Pro"), "Ben");
        assert_eq!(short_name("Anna’s Mac mini"), "Anna");
        assert_eq!(short_name("Studio"), "Studio");
    }
}

/// The loopback routes `mrun pool` and the window call (contracts/server.md).
pub mod routes {
    use super::{Pool, PoolError};
    use crate::cli::serve::ServerState;
    use axum::Json;
    use axum::extract::{Query, State};
    use axum::response::{IntoResponse, Response};
    use serde_json::{Value, json};
    use std::sync::Arc;

    fn pool(state: &ServerState) -> Arc<Pool> {
        state.pool.clone()
    }

    fn reply(result: Result<Value, PoolError>) -> Response {
        match result {
            Ok(value) => Json(value).into_response(),
            Err(error) => error.into_response(),
        }
    }

    #[derive(Debug, serde::Deserialize)]
    pub struct Browse {
        #[serde(default)]
        browse: bool,
    }

    /// `GET /mrun/pool[?browse=true]`: this Mac's pool, waiting joins and (browsing 2 s) the
    /// pools nearby.
    pub async fn status(State(state): State<ServerState>, Query(q): Query<Browse>) -> Response {
        let pool = pool(&state);
        let mut body = pool.status();
        if body["pool"]["role"] == "member"
            && let Some(place) = pool.place().await
        {
            body["pool"]["place"] = place;
        }
        if q.browse {
            let found = tokio::task::spawn_blocking(|| {
                super::discovery::browse(std::time::Duration::from_secs(2))
            })
            .await
            .ok()
            .and_then(Result::ok)
            .unwrap_or_default();
            let me = body["this"]["mac_id"].clone();
            body["nearby"] = found
                .into_iter()
                .filter(|p| json!(p.host_id) != me)
                .map(|p| json!(p))
                .collect();
        }
        Json(body).into_response()
    }

    #[derive(Debug, Default, serde::Deserialize)]
    pub struct Start {
        name: Option<String>,
        #[serde(default)]
        unencrypted: bool,
    }

    pub async fn start(State(state): State<ServerState>, body: Option<Json<Start>>) -> Response {
        let body = body.map(|Json(b)| b).unwrap_or_default();
        let name = body.name.filter(|n| !n.trim().is_empty());
        reply(pool(&state).start(name, body.unencrypted).await)
    }

    #[derive(Debug, serde::Deserialize)]
    pub struct Join {
        address: String,
    }

    pub async fn join(State(state): State<ServerState>, Json(body): Json<Join>) -> Response {
        reply(pool(&state).join(&body.address).await)
    }

    #[derive(Debug, serde::Deserialize)]
    pub struct Answer {
        yes: bool,
        #[serde(default)]
        mac_id: Option<String>,
        #[serde(default)]
        code: Option<String>,
    }

    pub async fn confirm(State(state): State<ServerState>, Json(body): Json<Answer>) -> Response {
        reply(pool(&state).confirm(body.yes, body.code.as_deref()).await)
    }

    pub async fn admit(State(state): State<ServerState>, Json(body): Json<Answer>) -> Response {
        let Some(mac_id) = body.mac_id else {
            return PoolError::usage("which Mac? (mac_id)").into_response();
        };
        reply(pool(&state).admit(&mac_id, body.yes))
    }

    pub async fn rejoin(State(state): State<ServerState>) -> Response {
        reply(pool(&state).rejoin().await)
    }

    pub async fn leave(State(state): State<ServerState>) -> Response {
        reply(pool(&state).leave().await)
    }

    #[derive(Debug, serde::Deserialize)]
    pub struct Remove {
        mac_id: String,
    }

    pub async fn remove(State(state): State<ServerState>, Json(body): Json<Remove>) -> Response {
        reply(pool(&state).remove(&body.mac_id).await)
    }
}
