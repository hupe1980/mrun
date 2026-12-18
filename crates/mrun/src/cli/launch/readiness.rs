//! A single bounded observation. No client invocation, Hub, settings or redirects.
use super::{Client, Ctx, LaunchArgs, hub, names_match, server};
use crate::errors::{CliError, Code};
use std::time::{Duration, Instant};

#[derive(Debug, PartialEq, serde::Deserialize)]
pub(super) struct Snapshot {
    pub pid: u32,
    pub(super) generation: u64,
    pub model: Option<String>,
    pub context: Option<u32>,
}

impl Snapshot {
    pub(super) fn stop_if_unchanged(
        &self,
        current: Option<Self>,
        stop: impl FnOnce(u32) -> Result<bool, CliError>,
    ) -> Result<(), CliError> {
        if current.as_ref() != Some(self) || !stop(self.pid)? {
            return Err(changed());
        }
        Ok(())
    }
}

pub(super) fn changed() -> CliError {
    CliError::new(
        Code::ServerUnreachable,
        "the launch destination or model changed or could not be verified",
    )
    .hint("review 'mrun ps' and check the launch again")
}

// A reported pid alone is not evidence that the process owns this port.
#[cfg(target_os = "macos")]
fn owns_port(pid: u32, port: u16) -> bool {
    std::process::Command::new("/usr/sbin/lsof")
        .args([
            "-nP",
            "-a",
            "-p",
            &pid.to_string(),
            &format!("-iTCP:{port}"),
            "-sTCP:LISTEN",
            "-Fp",
        ])
        .output()
        .is_ok_and(|o| {
            o.status.success()
                && String::from_utf8_lossy(&o.stdout)
                    .lines()
                    .any(|l| l == format!("p{pid}"))
        })
}

#[cfg(target_os = "linux")]
fn owns_port(pid: u32, port: u16) -> bool {
    let Ok(tcp) = std::fs::read_to_string("/proc/net/tcp") else {
        return false;
    };
    let Ok(fds) = std::fs::read_dir(format!("/proc/{pid}/fd")) else {
        return false;
    };
    let addr = format!("0100007F:{port:04X}");
    let sockets: Vec<_> = tcp
        .lines()
        .filter_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.nth(1)? == addr && fields.nth(1)? == "0A")
                .then_some(format!("socket:[{}]", fields.nth(5)?))
        })
        .collect();
    fds.flatten().any(|fd| {
        std::fs::read_link(fd.path())
            .is_ok_and(|p| sockets.iter().any(|s| p == std::path::Path::new(s)))
    })
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn owns_port(_: u32, _: u16) -> bool {
    false
}

/// Only a refused TCP connection means absent. All protocol and timeout errors fail closed.
pub(super) fn probe(port: u16) -> Result<Option<Snapshot>, CliError> {
    let deadline = Instant::now() + Duration::from_millis(550);
    let Some(body) =
        server::bounded_get(port, "/mrun/launch", 16 * 1024, deadline).map_err(|_| changed())?
    else {
        return Ok(None);
    };
    let snap: Snapshot = serde_json::from_value(body).map_err(|_| changed())?;
    if snap.pid <= 1 || snap.generation == 0 || !owns_port(snap.pid, port) {
        return Err(changed());
    }
    Ok(Some(snap))
}

#[derive(serde::Serialize)]
pub(super) struct Report {
    schema_version: u8,
    client: &'static str,
    model: &'static str,
    destination: &'static str,
    port: u16,
    state: &'static str,
    reason: &'static str,
    action: &'static str,
    required_tokens: u32,
    context_tokens: Option<u32>,
    provenance: &'static str,
}
fn public(model: Option<&str>) -> &'static str {
    model.map_or("unknown", |m| {
        hub::aliases::named(m).map_or("custom", |a| a.name)
    })
}
impl Report {
    fn unknown(client: Client, port: u16) -> Self {
        Self {
            schema_version: 1,
            client: client.name(),
            model: "unknown",
            destination: "unverified",
            port,
            state: "unknown",
            reason: "destination_unverified",
            action: "Review the port and destination with mrun ps.",
            required_tokens: client.min_context(),
            context_tokens: None,
            provenance: "missing",
        }
    }
    fn verdict(mut self, state: &'static str, reason: &'static str, action: &'static str) -> Self {
        self.state = state;
        self.reason = reason;
        self.action = action;
        self
    }
    fn short(self) -> Self {
        self.verdict(
            "blocked",
            "insufficient_context",
            "Choose a smaller model or increase the context budget.",
        )
    }
}

pub(super) fn check(client: Client, args: LaunchArgs) -> Report {
    let mut r = Report::unknown(client, args.port);
    r.model = public(args.model.as_deref());
    if crate::cli::which(client.binary()).is_none() {
        return r.verdict("blocked", "client_missing", client.install_hint());
    }
    let Ok(current) = probe(args.port) else {
        return r;
    };
    r.destination = "local";
    if let Some(s) = &current {
        if args.model.is_none() {
            r.model = public(s.model.as_deref())
        }
        let Some(n) = s.context else {
            return r.verdict(
                "action_required",
                "loading",
                "Wait for loading to finish and check again.",
            );
        };
        let Some(id) = s.model.as_deref().filter(|s| !s.is_empty()) else {
            return Report::unknown(client, args.port);
        };
        if args.model.as_deref().is_none_or(|m| names_match(m, id)) {
            r.context_tokens = Some(n);
            r.provenance = "observed";
            if n < r.required_tokens {
                return r.short();
            }
            return r.verdict("ready", "compatible", "Launch for one session.");
        }
    }
    let ctx = Ctx::local();
    let Some(name) = args.model.or_else(|| hub::default_model(&ctx).ok()) else {
        return r.verdict(
            "unknown",
            "model_unknown",
            "Select a model and check again.",
        );
    };
    r.model = public(Some(&name));
    let Ok(settings) = super::serve_settings(args.port, &name) else {
        return r.verdict(
            "blocked",
            "invalid_settings",
            "Review the local server settings with mrun config.",
        );
    };
    let ctx = ctx.with_budget(settings.budget_gib);
    let (fit, installed) = if let Some(alias) = hub::aliases::get(&name) {
        let state = super::options::installation(&ctx, alias);
        (
            super::options::estimate(&ctx, alias, state, &settings),
            state == "installed",
        )
    } else {
        // resolve() may refresh a manifest on disk. Check a private copy only.
        let mut local = hub::find_manifest(&ctx.paths, &name).ok();
        let manifest = local.as_mut().filter(|m| m.part.is_none()).and_then(|m| {
            let dir = m.dir(&ctx.paths);
            (hub::verify::fast_check(m, &dir) == hub::verify::Status::Ready).then_some(m)
        });
        (
            ctx.device.zip(manifest).map(|(device, m)| m.fit(device)),
            true,
        )
    };
    let Some(fit) = fit else {
        return r.verdict(
            "unknown",
            "metadata_missing",
            "Review the local model files and memory budget.",
        );
    };
    let cap = settings.context;
    r.context_tokens = Some(cap.unwrap_or(fit.max_context).min(fit.max_context));
    r.provenance = "estimated";
    if !fit.fits
        || cap.is_some_and(|n| n > fit.max_context)
        || r.context_tokens.is_some_and(|n| n < r.required_tokens)
    {
        return r.short();
    }
    if !installed {
        r.verdict(
            "action_required",
            "download_required",
            "Pull the model and check again.",
        )
    } else if current.is_some() {
        r.verdict(
            "action_required",
            "replacement_required",
            "Review the running model before replacing it.",
        )
    } else {
        r.verdict(
            "action_required",
            "start_required",
            "Start the local server.",
        )
    }
}

pub(super) fn run(args: LaunchArgs) -> u8 {
    let client = args.client.expect("clap requires a named client");
    let (port, json) = (args.port, args.json);
    // Include filesystem and OS process lookups in the overall CLI deadline.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(check(client, args));
    });
    let r = rx
        .recv_timeout(Duration::from_millis(1100))
        .unwrap_or_else(|_| Report::unknown(client, port));
    if json {
        println!("{}", serde_json::to_string(&r).unwrap())
    } else {
        println!(
            "{} · {} · {} · {} on port {}",
            r.client,
            r.state.replace('_', " "),
            r.model,
            r.destination,
            r.port
        );
        println!(
            "Context {} ({}) · {} required",
            r.context_tokens
                .map_or_else(|| "unknown".into(), |n| n.to_string()),
            r.provenance,
            r.required_tokens
        );
        if let Some(tokens) = r.context_tokens.filter(|&n| n < r.required_tokens) {
            println!("{} tokens short", r.required_tokens - tokens);
            if r.provenance == "observed" {
                println!(
                    "Review local options with mrun launch {} --port {} --check --options",
                    r.client, r.port
                );
            }
        }
        println!("{}. {}", r.reason.replace('_', " "), r.action);
    }
    u8::from(r.state != "ready")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[tokio::test]
    async fn same_port_rebind_invalidates_approval() {
        use tokio::net::TcpListener;

        async fn observe(listener: &TcpListener, generation: u64) -> Snapshot {
            let port = listener.local_addr().unwrap().port();
            let check = tokio::task::spawn_blocking(move || probe(port));
            use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = BufReader::new(&mut socket).lines();
            assert_eq!(
                request.next_line().await.unwrap().as_deref(),
                Some("GET /mrun/launch HTTP/1.1")
            );
            while request
                .next_line()
                .await
                .unwrap()
                .is_some_and(|line| !line.is_empty())
            {}
            let body = serde_json::json!({
                "pid": std::process::id(), "generation": generation,
                "model": "qwen3.6", "context": 65536
            });
            socket
                .write_all(format!("HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n{body}").as_bytes())
                .await
                .unwrap();
            drop(socket);
            check.await.unwrap().unwrap().unwrap()
        }

        // Reserve the replacement before closing the old listener. A concurrent
        // test must never be able to claim the port between these two probes.
        let bind = |port| {
            let socket = tokio::net::TcpSocket::new_v4().unwrap();
            socket.set_reuseaddr(true).unwrap();
            socket.set_reuseport(true).unwrap();
            socket.bind(([127, 0, 0, 1], port).into()).unwrap();
            socket.listen(1).unwrap()
        };
        let first = bind(0);
        let addr = first.local_addr().unwrap();
        let approved = observe(&first, 1).await;
        let replacement = bind(addr.port());
        drop(first);
        let latest = observe(&replacement, 2).await;
        assert!(
            approved
                .stop_if_unchanged(Some(latest), |_| panic!("unexpected stop"))
                .is_err()
        );
        assert_eq!(observe(&replacement, 2).await.generation, 2);
    }

    #[test]
    fn replacement_is_bound_to_the_confirmed_generation() {
        let snapshot = |generation| Snapshot {
            pid: 42,
            generation,
            model: Some("qwen3.6".into()),
            context: Some(65536),
        };
        let approved = snapshot(1);
        for latest in [
            None,
            Some(snapshot(2)),
            Some(Snapshot {
                pid: 43,
                ..snapshot(1)
            }),
            Some(Snapshot {
                context: None,
                ..snapshot(1)
            }),
            Some(Snapshot {
                model: Some("other".into()),
                ..snapshot(1)
            }),
        ] {
            assert!(
                approved
                    .stop_if_unchanged(latest, |_| panic!("stale approval stopped a server"))
                    .is_err()
            );
        }
        approved
            .stop_if_unchanged(Some(snapshot(1)), |pid| Ok(pid == 42))
            .unwrap();
    }
}
