//! Read-only alternatives. No directory enumeration, downloads or server actions.
use super::{Client, Ctx, LaunchArgs, hub, readiness, serve_settings};
use hub::aliases::{ALIASES, Alias};
use serde_json::{Value, json};
use std::io::Read;
use std::time::Duration;

pub(super) fn installation(ctx: &Ctx, a: &Alias) -> &'static str {
    let mut found = false;
    for stem in [a.name.to_owned(), a.repo.replace('/', "--")] {
        let path = ctx.paths.manifests().join(format!("{stem}.toml"));
        let meta = match std::fs::symlink_metadata(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Ok(m) if m.is_file() && m.len() <= 65536 => m,
            _ => return "unusable",
        };
        let mut text = String::new();
        if found
            || std::fs::File::open(path)
                .and_then(|f| f.take(65537).read_to_string(&mut text))
                .ok()
                != Some(meta.len() as usize)
        {
            return "unusable";
        }
        let Ok(m) = toml::from_str::<hub::Manifest>(&text) else {
            return "unusable";
        };
        if !intact(ctx, a, &m) {
            return "unusable";
        }
        found = true;
    }
    if found { "installed" } else { "download" }
}

// The check is metadata-only. A changed timestamp needs a separate verification, never
// a multi-gigabyte rehash on the interactive path.
fn intact(ctx: &Ctx, a: &Alias, m: &hub::Manifest) -> bool {
    if m.validate().is_err()
        || m.part.is_some()
        || m.repo != a.repo
        || m.revision != a.revision
        || m.alias_name() != Some(a.name)
        || m.family != a.family
        || m.files.len() != a.blobs.len()
        || m.max_position != a.max_position
        || m.state_bytes_per_token != a.kv_bytes_per_token
        || m.checkpoint_bytes != a.recurrent_bytes
    {
        return false;
    }
    if m.files
        .iter()
        .try_fold(0u64, |sum, f| sum.checked_add(f.size))
        != Some(a.size)
        || m.files
            .iter()
            .filter(|f| f.path.ends_with(".safetensors"))
            .map(|f| f.size)
            .sum::<u64>()
            != a.weights
    {
        return false;
    }
    let dir = m.dir(&ctx.paths);
    a.blobs.iter().all(|&(path, blob)| {
        m.files.iter().find(|f| f.path == path).is_some_and(|f| {
            f.size > 0
                && (blob.len() != 64 || blob == f.sha256)
                && std::fs::symlink_metadata(dir.join(path)).is_ok_and(|meta| {
                    meta.is_file()
                        && Some(meta.len()) == f.size.checked_add(u64::from(f.pad))
                        && hub::verify::mtime_ns(&meta) == f.mtime_ns
                })
        })
    })
}

fn classify(max: u32, cap: Option<u32>, ceiling: u32, required: u32) -> &'static str {
    if cap.is_some_and(|n| n > max || n == 0) {
        "invalid_cap"
    } else if ceiling < required {
        "model_limit"
    } else if max < required {
        "memory"
    } else if cap.is_some_and(|n| n < required) {
        "capped"
    } else {
        "eligible"
    }
}

pub(super) fn estimate(
    ctx: &Ctx,
    a: &Alias,
    state: &str,
    settings: &crate::cli::serve::ServeArgs,
) -> Option<hub::Fit> {
    use crate::cli::serve::Speculation;
    // A forced drafter needs compatibility checks that require opening the checkpoint.
    if state == "unusable" || settings.speculation == Speculation::Dflash {
        return None;
    }
    let mut device = ctx.device?;
    if let Some(cap) = settings.budget_gib {
        device.recommended_working_set = device.recommended_working_set.min(cap);
    }
    let drafts = settings.speculation == Speculation::Auto
        && (state == "download" || hub::drafter::pulled(&ctx.paths, a).is_some());
    Some(
        a.fit_for(
            device,
            settings
                .context
                .unwrap_or(hub::aliases::DEFAULT_MIN_CONTEXT),
            &settings.vision,
            drafts.then_some(u64::from(settings.lanes.unwrap_or(1))),
        ),
    )
}

fn review(client: Client, port: u16) -> Option<(Value, String)> {
    if port == 0 || crate::cli::which(client.binary()).is_none() {
        return None;
    }
    let s = readiness::probe(port).ok()??;
    let ctx = Ctx::local();
    build_review(client, port, &s, |a| {
        let install = installation(&ctx, a);
        let settings = serve_settings(port, a.name).ok();
        let cap = settings.as_ref().and_then(|s| s.context);
        let max = settings
            .as_ref()
            .and_then(|s| estimate(&ctx, a, install, s))
            .map(|f| f.max_context);
        let policy = settings.as_ref().map(|s| {
            json!([
                s.budget_gib,
                s.vision,
                s.lanes,
                format!("{:?}", s.speculation)
            ])
        });
        Estimate {
            install,
            cap,
            max,
            policy,
            revision: a.revision,
        }
    })
}

struct Estimate {
    install: &'static str,
    cap: Option<u32>,
    max: Option<u32>,
    policy: Option<Value>,
    revision: &'static str,
}

fn build_review(
    client: Client,
    port: u16,
    s: &readiness::Snapshot,
    estimate: impl Fn(&Alias) -> Estimate,
) -> Option<(Value, String)> {
    let observed = s.context?;
    let required = client.min_context();
    let model = s.model.as_deref().filter(|s| !s.is_empty())?;
    if observed == 0 || observed >= required {
        return None;
    }
    let mut rows = Vec::new();
    // Only for stale-response detection. No path, generation or raw model leaves the host.
    let mut binding = vec![json!([s.generation, model, client.name(), port, observed])];
    for a in &ALIASES {
        let Estimate {
            install,
            cap,
            max,
            policy,
            revision,
        } = estimate(a);
        let decision = max.map_or("unknown", |m| classify(m, cap, a.max_position, required));
        let usable = max.map(|m| m.min(cap.unwrap_or(m)));
        binding.push(json!([revision, policy, cap, install, decision]));
        rows.push(json!({"alias":a.name,"preview":a.preview.is_some(),"installation":install,"max_tokens":max,
            "cap_tokens":cap,"usable_tokens":usable,"decision":decision}));
    }
    rows.sort_by_key(|r| {
        (
            if r["decision"] != "eligible" {
                2
            } else if r["installation"] == "installed" {
                0
            } else {
                1
            },
            r["alias"].to_string(),
        )
    });
    let key = hub::verify::sha256_bytes(&serde_json::to_vec(&binding).ok()?);
    Some((
        json!({"schema_version":1,"destination":"local","client":client.name(),"port":port,
        "observed_alias":hub::aliases::named(model).map_or("custom",|a|a.name),"provenance":"observed",
        "observed_tokens":observed,"required_tokens":required,"deficit_tokens":required-observed,
        "reason":"insufficient_context","options":rows}),
        key,
    ))
}

fn selectable(value: &Value, key: &str, alias: &str, expected: &str) -> bool {
    key == expected
        && value["options"].as_array().is_some_and(|rows| {
            rows.iter().any(|r| {
                r["alias"] == alias
                    && r["installation"] == "installed"
                    && r["decision"] == "eligible"
            })
        })
}

pub(crate) fn window(client: Client, port: u16, choice: Option<(String, String)>) -> Option<Value> {
    if std::env::var_os("MRUN_MODEL").is_some_and(|s| !s.is_empty()) {
        return None;
    }
    let (mut value, key) = review(client, port)?;
    let Some((alias, expected)) = choice else {
        value["review"] = key.into();
        return Some(value);
    };
    if !selectable(&value, &key, &alias, &expected) {
        return None;
    }
    let result = readiness::check(
        client,
        LaunchArgs {
            client: Some(client),
            port,
            check: true,
            options: false,
            json: true,
            model: Some(alias),
            dry_run: false,
            yes: false,
            client_args: vec![],
        },
    );
    let (_, current) = review(client, port)?;
    (key == current).then(|| json!(result))
}

pub(super) fn run(args: LaunchArgs) -> u8 {
    if args.model.as_deref().is_some_and(|m| !m.is_empty()) || args.port == 0 {
        eprintln!("Use a nonzero port, omit --model and unset MRUN_MODEL when reviewing options.");
        return 2;
    }
    let client = args.client.expect("check requires client");
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(review(client, args.port));
    });
    let Ok(Some((v, _))) = rx.recv_timeout(Duration::from_millis(1800)) else {
        eprintln!(
            "Options require an installed client and a verified local context shortfall. Check again."
        );
        return 1;
    };
    if args.json {
        println!("{v}");
        return 0;
    }
    println!(
        "{} · local port {} · {} observed · {} required · {} tokens short",
        client.name(),
        args.port,
        v["observed_tokens"],
        v["required_tokens"],
        v["deficit_tokens"]
    );
    for r in v["options"].as_array().unwrap() {
        let alias = r["alias"].as_str().unwrap();
        let n = |k: &str| r[k].as_u64().map_or_else(|| "—".into(), |n| n.to_string());
        println!(
            "{}{} · {} · {} · {} estimated tokens (max {}, cap {})",
            alias,
            if r["preview"] == true {
                " (preview)"
            } else {
                ""
            },
            r["installation"].as_str().unwrap(),
            r["decision"].as_str().unwrap().replace('_', " "),
            n("usable_tokens"),
            n("max_tokens"),
            n("cap_tokens")
        );
        if r["alias"] == v["observed_alias"] && r["decision"] == "eligible" {
            println!("  Current server. A new allocation would require a restart.");
        } else if r["installation"] == "installed" && r["decision"] == "eligible" {
            println!(
                "  mrun launch {} --check --model {} --port {}",
                client.name(),
                alias,
                args.port
            );
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shortfall_boundaries() {
        for c in Client::ALL {
            let n = c.min_context();
            assert_eq!(classify(n - 1, None, n + 1, n), "memory");
            assert_eq!(classify(n, None, n + 1, n), "eligible");
            assert_eq!(classify(n + 1, None, n + 1, n), "eligible");
            assert_eq!(classify(n, Some(n - 1), n, n), "capped");
            assert_eq!(classify(n, Some(n + 1), n, n), "invalid_cap");
            assert_eq!(classify(n - 1, None, n - 1, n), "model_limit");
        }
    }

    #[test]
    fn stale_review() {
        let observation = |change: &str| {
            let s = readiness::Snapshot {
                pid: 42,
                generation: if change == "restart" { 2 } else { 1 },
                context: Some(32000),
                model: Some(
                    if change == "alias" {
                        "qwen3.5"
                    } else {
                        "qwen3.6"
                    }
                    .into(),
                ),
            };
            let client = if change == "client" {
                Client::OpenCode
            } else {
                Client::Codex
            };
            let port = if change == "port" { 1234 } else { 8484 };
            build_review(client, port, &s, |a| Estimate {
                install: "installed",
                max: Some(if change == "budget" { 31000 } else { 65536 }),
                cap: (change == "settings").then_some(48000),
                policy: None,
                revision: if change == "revision" {
                    "other"
                } else {
                    a.revision
                },
            })
            .unwrap()
        };
        let (original, expected) = observation("");
        assert!(selectable(&original, &expected, "qwen3.5", &expected));
        assert!(!selectable(&original, &expected, "qwen3.5;exit", &expected));
        for change in [
            "restart", "alias", "client", "port", "budget", "settings", "revision",
        ] {
            let (new, key) = observation(change);
            assert!(!selectable(&new, &key, "qwen3.5", &expected), "{change}");
        }
    }

    #[test]
    fn options_matrix() {
        let s = readiness::Snapshot {
            pid: 42,
            generation: 1,
            context: Some(48000),
            model: Some("PRIVATE_SENTINEL".into()),
        };
        for (install, cap, max, expected) in [
            ("installed", None, Some(65536), "eligible"),
            ("download", None, Some(65536), "eligible"),
            ("installed", Some(48000), Some(65536), "capped"),
            ("installed", Some(70000), Some(65536), "invalid_cap"),
            ("installed", None, None, "unknown"),
            ("unusable", None, None, "unknown"),
            ("installed", None, Some(48000), "memory"),
            ("installed", None, Some(100000), "eligible"),
        ] {
            let (v, key) = build_review(Client::OpenCode, 8484, &s, |a| Estimate {
                install,
                cap,
                max,
                policy: None,
                revision: a.revision,
            })
            .unwrap();
            assert_eq!(v["options"][0]["decision"], expected);
            assert_eq!(v["options"][0]["alias"], "qwen3.5");
            assert_eq!(v["deficit_tokens"], 17536);
            assert_eq!(
                selectable(&v, &key, "qwen3.5", &key),
                install == "installed" && expected == "eligible"
            );
            assert!(!v.to_string().contains("PRIVATE_SENTINEL"));
        }
    }
}
