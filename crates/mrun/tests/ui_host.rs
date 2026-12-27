//! The UI host (contracts/ui-host.md): security refusals, the page without its key, the
//! proxy to the server, and actions that run exactly the command Copy as Command shows.

use axum::Router;
use axum::routing::{get, post};
use mrun::ui::host::{Host, router};
use mrun::ui::store::Store;
use std::time::Duration;

const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

async fn serve(app: Router) -> u16 {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    port
}

/// A host on a free port, showing the server on `server_port`, with its home in `dir`.
async fn host(dir: &std::path::Path, server_port: u16) -> (u16, Host) {
    host_with(dir, server_port, None).await
}

async fn host_with(
    dir: &std::path::Path,
    server_port: u16,
    cli: Option<std::path::PathBuf>,
) -> (u16, Host) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut host = Host::new(TOKEN.into(), port, server_port, Store::open(dir));
    if let Some(cli) = cli {
        host.cli = std::sync::Arc::new(cli);
    }
    host.downloads = std::sync::Arc::new(dir.join("Downloads"));
    host.reveal = false;
    host.mcp = std::sync::Arc::new(mrun::mcp::Registry::new(dir.to_path_buf()));
    let app = router(host.clone());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (port, host)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().build().unwrap()
}

fn get_with(port: u16, path: &str, token: Option<&str>) -> reqwest::RequestBuilder {
    let mut request = client().get(format!("http://127.0.0.1:{port}{path}"));
    if let Some(token) = token {
        request = request.bearer_auth(token);
    }
    request
}

#[tokio::test]
async fn controls_need_the_key_and_the_page_never_carries_it() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), 1).await;
    for path in [
        "/app/state",
        "/app/launch-check/codex",
        "/app/chats",
        "/mrun/status",
        "/health",
        "/v1/models",
    ] {
        let none = get_with(port, path, None).send().await.unwrap();
        assert_eq!(none.status(), 401, "{path} without the key");
        let wrong = get_with(port, path, Some(&"f".repeat(64)))
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), 401, "{path} with a wrong key");
    }
    let page = get_with(port, "/", None).send().await.unwrap();
    assert_eq!(page.status(), 200);
    let csp = page.headers()["content-security-policy"]
        .to_str()
        .unwrap()
        .to_string();
    assert!(
        csp.contains("default-src 'self'") && csp.contains("frame-ancestors 'none'"),
        "{csp}"
    );
    let html = page.text().await.unwrap();
    assert!(!html.contains(TOKEN));
    let state = get_with(port, "/app/state", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(state.status(), 200);
    assert_eq!(state.headers()["cache-control"], "no-store");
    let body: serde_json::Value = state.json().await.unwrap();
    assert_eq!(body["server"]["running"], false);
    assert_eq!(body["prefs"]["keep_chats"], serde_json::Value::Null);
}

#[tokio::test]
async fn other_hosts_and_origins_are_refused_even_with_the_key() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), 1).await;
    // DNS rebinding: a name that resolves to 127.0.0.1 but is not this host's address.
    let rebound = get_with(port, "/app/state", Some(TOKEN))
        .header("Host", format!("evil.example:{port}"))
        .send()
        .await
        .unwrap();
    assert_eq!(rebound.status(), 403);
    let foreign = get_with(port, "/app/state", Some(TOKEN))
        .header("Origin", "http://evil.example")
        .send()
        .await
        .unwrap();
    assert_eq!(foreign.status(), 403);
    let other_port = get_with(port, "/app/state", Some(TOKEN))
        .header("Origin", "http://127.0.0.1:1")
        .send()
        .await
        .unwrap();
    assert_eq!(other_port.status(), 403);
    let own = get_with(port, "/app/state", Some(TOKEN))
        .header("Origin", format!("http://127.0.0.1:{port}"))
        .send()
        .await
        .unwrap();
    assert_eq!(own.status(), 200);
}

#[tokio::test]
async fn the_proxy_streams_the_server_and_reports_it_down() {
    let server = Router::new()
        .route("/mrun/status", get(|| async { axum::Json(serde_json::json!({"schema_version": 1})) }))
        .route("/mrun/sessions", get(|| async { axum::Json(serde_json::json!({"sessions": []})) }))
        .route(
            "/mrun/requests/{id}/excerpt",
            get(|axum::extract::Path(id): axum::extract::Path<u64>| async move {
                axum::Json(serde_json::json!({"id": id}))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(|headers: axum::http::HeaderMap| async move {
                axum::Json(serde_json::json!({"ua": headers["user-agent"].to_str().unwrap()}))
            }),
        )
        .route(
            "/v1/messages",
            post(|| async {
                (
                    [("content-type", "text/event-stream"), ("x-mrun-cache-cached", "7")],
                    ": mrun {\"cached\":7,\"processed\":3}\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                )
            }),
        )
        .route(
            "/v1/messages/count_tokens",
            post(|| async { axum::Json(serde_json::json!({"input_tokens": 12})) }),
        );
    let server_port = serve(server).await;
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), server_port).await;
    let status: serde_json::Value = get_with(port, "/mrun/status", Some(TOKEN))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(status["schema_version"], 1);
    // Session replay's two routes, behind the key.
    let get_json = |path: &'static str| async move {
        let response = get_with(port, path, Some(TOKEN)).send().await.unwrap();
        response.json::<serde_json::Value>().await.unwrap()
    };
    assert_eq!(
        get_json("/mrun/sessions?since=3").await["sessions"],
        serde_json::json!([])
    );
    assert_eq!(get_json("/mrun/requests/7/excerpt").await["id"], 7);
    let unkeyed = get_with(port, "/mrun/requests/7/excerpt", None)
        .send()
        .await
        .unwrap();
    assert_eq!(unkeyed.status(), 401);
    // The window's chats are classed as the window's.
    let chat: serde_json::Value = client()
        .post(format!("http://127.0.0.1:{port}/v1/chat/completions"))
        .bearer_auth(TOKEN)
        .body("{}")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        chat["ua"].as_str().unwrap().starts_with("mrun-ui/"),
        "{chat}"
    );
    let stream = client()
        .post(format!("http://127.0.0.1:{port}/v1/messages"))
        .bearer_auth(TOKEN)
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(stream.headers()["content-type"], "text/event-stream");
    assert_eq!(stream.headers()["x-mrun-cache-cached"], "7");
    let text = stream.text().await.unwrap();
    assert!(text.starts_with(": mrun {\"cached\":7"), "{text}");
    // The chat's token counts.
    let counted: serde_json::Value = client()
        .post(format!("http://127.0.0.1:{port}/v1/messages/count_tokens"))
        .bearer_auth(TOKEN)
        .header("content-type", "application/json")
        .body("{}")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(counted["input_tokens"], 12);
    let unkeyed = client()
        .post(format!("http://127.0.0.1:{port}/v1/messages/count_tokens"))
        .body("{}")
        .send()
        .await
        .unwrap();
    assert_eq!(unkeyed.status(), 401);
    // Nothing listens on the server port: 502, never a connection elsewhere.
    let (down, _) = host(dir.path(), 1).await;
    let response = get_with(down, "/mrun/status", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 502);
}

#[tokio::test]
async fn chats_are_refused_until_keeping_is_chosen() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), 1).await;
    let chat = serde_json::json!({"id": "0123456789abcdef", "title": "t", "updated": "2026-11-01"});
    let put = |port| {
        client()
            .put(format!(
                "http://127.0.0.1:{port}/app/chats/0123456789abcdef"
            ))
            .bearer_auth(TOKEN)
            .json(&chat)
    };
    assert_eq!(put(port).send().await.unwrap().status(), 409);
    let prefs = client()
        .put(format!("http://127.0.0.1:{port}/app/prefs"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"keep_chats": true, "last_model": "--evil"}))
        .send()
        .await
        .unwrap();
    assert_eq!(prefs.status(), 200);
    let prefs: serde_json::Value = prefs.json().await.unwrap();
    assert_eq!(
        prefs["last_model"],
        serde_json::Value::Null,
        "the page cannot set last_model"
    );
    assert_eq!(put(port).send().await.unwrap().status(), 204);
    // A chat with images is larger than axum's 2 MB default.
    let large = serde_json::json!({"id": "0123456789abcdef", "title": "t", "updated": "2026-11-01",
        "messages": [{"image": "A".repeat(4 << 20)}]});
    assert_eq!(put(port).json(&large).send().await.unwrap().status(), 204);
    let list: serde_json::Value = get_with(port, "/app/chats", Some(TOKEN))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(list[0]["id"], "0123456789abcdef");
}

/// A fake `mrun` that records its arguments, prints a pull's JSON lines and a listing for `ls`.
#[cfg(unix)]
fn fake_cli(dir: &std::path::Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-mrun");
    let log = dir.join("argv.log");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\necho \"$@\" >> {log}\ncase \"$1 $2 $3\" in\n  'launch codex --port') echo '{{\"schema_version\":1,\"client\":\"codex\",\"port\":1,\"state\":\"blocked\"}}'; exit 1;;\n  'pull org/bad --dry-run') echo '{{\"event\":\"error\",\"code\":\"E040\",\"message\":\"unsupported architecture\",\"hint\":\"pick another\"}}'; exit 5;;\n  *--dry-run) echo '{{\"event\":\"plan\",\"model\":\"org/ok\",\"family\":\"qwen3\",\"bytes\":10}}'; exit 0;;\n  'connect zed '*|'connect crush '*) echo \"{{\\\"client\\\":\\\"$2\\\",\\\"blocks\\\":[]}}\"; exit 0;;\nesac\ncase \"$1\" in\n  pull) echo '{{\"event\":\"progress\",\"file\":\"a\",\"bytes\":5,\"total\":10,\"rate\":5}}'; echo '{{\"event\":\"done\",\"model\":\"m\"}}';;\n  rm) echo 'error: no such model' >&2; exit 3;;\n  ls) echo '[{{\"name\":\"m\",\"serving\":false}}]';;\nesac\nexit 0\n",
            log = log.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

#[cfg(unix)]
#[tokio::test]
async fn actions_run_exactly_the_command_they_show() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host_with(dir.path(), 1, Some(fake_cli(dir.path()))).await;
    for (kind, target) in [
        ("pull", "qwen3.6"),
        ("connect", "claude-code"),
        ("remove", "qwen3.5"),
    ] {
        let shown: serde_json::Value = get_with(
            port,
            &format!("/app/command?kind={kind}&target={target}"),
            Some(TOKEN),
        )
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
        let started: serde_json::Value = client()
            .post(format!("http://127.0.0.1:{port}/app/actions"))
            .bearer_auth(TOKEN)
            .json(&serde_json::json!({"kind": kind, "target": target}))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let id = started["job"]["id"].as_str().unwrap().to_string();
        // Up to 10 s: under load the job's process can take seconds to start.
        let mut job = serde_json::Value::Null;
        for _ in 0..200 {
            job = get_with(port, &format!("/app/jobs/{id}"), Some(TOKEN))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            if job["state"] != "running" {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_ne!(job["state"], "running", "{kind}: the job never finished");
        let ran = std::fs::read_to_string(dir.path().join("argv.log")).unwrap();
        let last = ran.lines().last().unwrap().to_string();
        let argv: Vec<String> = shown["argv"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|a| a.as_str().unwrap().to_string())
            .collect();
        assert_eq!(
            last,
            argv.join(" "),
            "{kind}: ran what Copy as Command shows"
        );
        assert_eq!(shown["text"], format!("mrun {}", argv.join(" ")));
        match kind {
            "pull" => {
                assert_eq!(job["state"], "done");
                assert_eq!(job["progress"]["bytes"], 5);
            }
            "remove" => {
                assert_eq!(job["state"], "failed");
                assert_eq!(job["error"], "error: no such model");
            }
            _ => assert_eq!(job["state"], "done"),
        }
    }
    let bad = client()
        .post(format!("http://127.0.0.1:{port}/app/actions"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"kind": "pull", "target": "--help"}))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
}

/// How often the fake CLI ran `ls`.
#[cfg(unix)]
fn ls_runs(dir: &std::path::Path) -> usize {
    std::fs::read_to_string(dir.join("argv.log"))
        .unwrap_or_default()
        .lines()
        .filter(|l| l.starts_with("ls "))
        .count()
}

#[cfg(unix)]
async fn wait_job(port: u16, id: &str) -> serde_json::Value {
    let mut job = serde_json::Value::Null;
    for _ in 0..50 {
        job = get_with(port, &format!("/app/jobs/{id}"), Some(TOKEN))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if job["state"] != "running" {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    job
}

/// Models runs `ls` for the window's server port, answers from its cache
/// while refreshing, `fresh=1` waits for a run, and a finished pull drops the cache.
#[cfg(unix)]
#[tokio::test]
async fn listings_answer_from_the_cache_and_refresh() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host_with(dir.path(), 9123, Some(fake_cli(dir.path()))).await;
    let shown: serde_json::Value = get_with(port, "/app/command?kind=models", Some(TOKEN))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(shown["text"], "mrun ls --json --all --port 9123");
    let models = || get_with(port, "/app/models", Some(TOKEN)).send();

    let first = models().await.unwrap();
    assert_eq!(first.status(), 200);
    assert!(
        first.headers().get("x-mrun-stale").is_none(),
        "nothing cached yet"
    );
    let body: serde_json::Value = first.json().await.unwrap();
    assert_eq!(body[0]["name"], "m");
    assert_eq!(ls_runs(dir.path()), 1);
    let ran = std::fs::read_to_string(dir.path().join("argv.log")).unwrap();
    assert_eq!(ran.lines().last(), Some("ls --json --all --port 9123"));

    let second = models().await.unwrap();
    assert_eq!(second.headers()["x-mrun-stale"], "1");
    let body: serde_json::Value = second.json().await.unwrap();
    assert_eq!(body[0]["name"], "m");
    for _ in 0..50 {
        if ls_runs(dir.path()) == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(ls_runs(dir.path()), 2, "one background refresh");

    let fresh = get_with(port, "/app/models?fresh=1", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert!(fresh.headers().get("x-mrun-stale").is_none());
    assert_eq!(ls_runs(dir.path()), 3, "fresh=1 waits for a run");

    let started: serde_json::Value = client()
        .post(format!("http://127.0.0.1:{port}/app/actions"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"kind": "pull", "target": "qwen3.6"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let job = wait_job(port, started["job"]["id"].as_str().unwrap()).await;
    assert_eq!(job["state"], "done");
    let before = ls_runs(dir.path());
    let after = models().await.unwrap();
    assert!(
        after.headers().get("x-mrun-stale").is_none(),
        "a finished pull drops the cached listing"
    );
    assert_eq!(ls_runs(dir.path()), before + 1);

    // Agents: cached the same way.
    let agents = || get_with(port, "/app/agents", Some(TOKEN)).send();
    assert!(
        agents()
            .await
            .unwrap()
            .headers()
            .get("x-mrun-stale")
            .is_none()
    );
    assert_eq!(agents().await.unwrap().headers()["x-mrun-stale"], "1");
}

/// The plan is `pull <repo> --dry-run --json`'s event, a refusal is its error
/// event, and Copy as Command shows the dry run.
#[cfg(unix)]
#[tokio::test]
async fn the_plan_is_the_clis_dry_run() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host_with(dir.path(), 1, Some(fake_cli(dir.path()))).await;
    let ran = || {
        std::fs::read_to_string(dir.path().join("argv.log"))
            .unwrap_or_default()
            .lines()
            .last()
            .map(str::to_string)
    };
    let plan = get_with(port, "/app/plan?model=org/ok@main", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(plan.status(), 200);
    let plan: serde_json::Value = plan.json().await.unwrap();
    assert_eq!(plan["event"], "plan");
    assert_eq!(plan["family"], "qwen3");
    assert_eq!(ran().as_deref(), Some("pull org/ok@main --dry-run --json"));

    let refused = get_with(port, "/app/plan?model=org/bad", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(refused.status(), 422);
    let refused: serde_json::Value = refused.json().await.unwrap();
    assert_eq!(refused["error"], "unsupported architecture");
    assert_eq!(refused["hint"], "pick another");

    let runs = std::fs::read_to_string(dir.path().join("argv.log"))
        .unwrap()
        .lines()
        .count();
    for bad in ["--help", "", "a%20b", "x;rm"] {
        let response = get_with(port, &format!("/app/plan?model={bad}"), Some(TOKEN))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 400, "{bad:?}");
    }
    assert_eq!(
        std::fs::read_to_string(dir.path().join("argv.log"))
            .unwrap()
            .lines()
            .count(),
        runs,
        "a bad target never runs"
    );

    let shown: serde_json::Value =
        get_with(port, "/app/command?kind=plan&target=org/ok", Some(TOKEN))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    assert_eq!(shown["text"], "mrun pull org/ok --dry-run");
    assert_eq!(
        shown["argv"],
        serde_json::json!([["pull", "org/ok", "--dry-run"]])
    );
    let bad = get_with(port, "/app/command?kind=plan&target=--help", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(bad.status(), 400);
}

/// Other apps are `connect <app> --port <port> --json` of Zed and Crush.
#[cfg(unix)]
#[tokio::test]
async fn other_apps_are_the_print_only_targets() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host_with(dir.path(), 9123, Some(fake_cli(dir.path()))).await;
    let apps: serde_json::Value = get_with(port, "/app/apps", Some(TOKEN))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        apps,
        serde_json::json!([
            {"client": "zed", "blocks": []},
            {"client": "crush", "blocks": []},
        ])
    );
    let ran = std::fs::read_to_string(dir.path().join("argv.log")).unwrap();
    assert_eq!(
        ran.lines().collect::<Vec<_>>(),
        [
            "connect zed --port 9123 --json",
            "connect crush --port 9123 --json"
        ]
    );
}

/// An export lands in the downloads directory whatever its name, is
/// numbered when the name is taken, and is refused over 10 MB.
#[tokio::test]
async fn exports_stay_in_downloads_and_are_numbered() {
    let dir = tempfile::tempdir().unwrap();
    let (port, host) = host(dir.path(), 1).await;
    let downloads = host.downloads.to_path_buf();
    let export = |name: &str, text: String| {
        client()
            .post(format!("http://127.0.0.1:{port}/app/export"))
            .bearer_auth(TOKEN)
            .json(&serde_json::json!({"name": name, "text": text}))
            .send()
    };
    let saved = |response: reqwest::Response| async move {
        assert_eq!(response.status(), 200);
        let body: serde_json::Value = response.json().await.unwrap();
        std::path::PathBuf::from(body["path"].as_str().unwrap())
    };
    for (name, file) in [
        ("../../etc/passwd", "etcpasswd.md"),
        ("/abs", "abs.md"),
        ("", "Chat.md"),
        ("..", "Chat 2.md"),
        (".hidden: a/b?", "hidden ab.md"),
    ] {
        let path = saved(export(name, "# t\n".into()).await.unwrap()).await;
        assert_eq!(path, downloads.join(file), "{name:?}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "# t\n");
    }
    let long = saved(export(&"x".repeat(200), String::new()).await.unwrap()).await;
    assert_eq!(long, downloads.join(format!("{}.md", "x".repeat(80))));

    let first = saved(export("Plan", "one".into()).await.unwrap()).await;
    let second = saved(export("Plan", "two".into()).await.unwrap()).await;
    let third = saved(export("Plan", "three".into()).await.unwrap()).await;
    assert_eq!(first, downloads.join("Plan.md"));
    assert_eq!(second, downloads.join("Plan 2.md"));
    assert_eq!(third, downloads.join("Plan 3.md"));
    assert_eq!(std::fs::read_to_string(&first).unwrap(), "one");

    let big = export("Big", "a".repeat(10 * 1024 * 1024 + 1))
        .await
        .unwrap();
    assert_eq!(big.status(), 413);
    assert!(!downloads.join("Big.md").exists());
    let entries = std::fs::read_dir(&downloads).unwrap().count();
    assert_eq!(entries, 9, "nothing outside the downloads directory");
    assert!(!dir.path().join("etc").exists());
}

/// A fake `mrun` for the cloud section: the three reads, and `cloud login` keeping its stdin.
#[cfg(unix)]
fn fake_cloud_cli(dir: &std::path::Path) -> std::path::PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let script = dir.join("fake-mrun");
    let body = r#"#!/bin/sh
echo "$@" >> DIR/argv.log
case "$1 $2" in
  'cloud models') echo '[{"repo":"Qwen/Qwen3-4B","weights_bytes":8000000000}]';;
  'cloud gpus') echo '[{"id":"NVIDIA L40S","memory_gb":48,"secure_per_hr":0.86}]';;
  'cloud status') echo '{"pods":[],"relay":null,"key":"keychain"}';;
  'cloud login') read key; echo "$key" > DIR/stdin.txt; echo 'key stored in the Keychain' >&2;;
esac
exit 0
"#;
    std::fs::write(&script, body.replace("DIR", &dir.display().to_string())).unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script
}

/// 024: `/app/cloud` gathers the catalog, the GPUs, the status and the added models; the key
/// reaches `cloud login` on its stdin only, never its argv or the job.
#[cfg(unix)]
#[tokio::test]
async fn the_cloud_section_and_the_key_on_stdin() {
    let dir = tempfile::tempdir().unwrap();
    let (port, host) = host_with(dir.path(), 1, Some(fake_cloud_cli(dir.path()))).await;
    host.store
        .update(&serde_json::json!({"cloud_models": [{"repo": "org/mine", "weights_bytes": 3}]}))
        .unwrap();
    let cloud: serde_json::Value = get_with(port, "/app/cloud", Some(TOKEN))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(cloud["offers"][0]["repo"], "Qwen/Qwen3-4B");
    assert_eq!(cloud["gpus"][0]["memory_gb"], 48);
    assert_eq!(cloud["status"]["key"], "keychain");
    assert_eq!(cloud["added"][0]["repo"], "org/mine");

    let post = |body: serde_json::Value| {
        client()
            .post(format!("http://127.0.0.1:{port}/app/actions"))
            .bearer_auth(TOKEN)
            .json(&body)
            .send()
    };
    let refused = post(serde_json::json!({"kind": "cloud-login"}))
        .await
        .unwrap();
    assert_eq!(refused.status(), 400);
    let started: serde_json::Value =
        post(serde_json::json!({"kind": "cloud-login", "secret": "rpa_SECRET123"}))
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
    let id = started["job"]["id"].as_str().unwrap().to_string();
    let job = wait_job(port, &id).await;
    assert_eq!(job["state"], "done");
    assert!(!job.to_string().contains("rpa_SECRET123"));
    let stdin = std::fs::read_to_string(dir.path().join("stdin.txt")).unwrap();
    assert_eq!(stdin.trim(), "rpa_SECRET123");
    let argv = std::fs::read_to_string(dir.path().join("argv.log")).unwrap();
    assert!(argv.lines().any(|l| l == "cloud login"));
    assert!(!argv.contains("rpa_SECRET123"));
}

/// Quitting ejects the model the window started (`mrun stop`), never one started elsewhere.
#[cfg(unix)]
#[tokio::test]
async fn quitting_ejects_only_the_model_the_window_started() {
    use mrun::ui::host::StartedBy;
    let dir = tempfile::tempdir().unwrap();
    let (_, host) = host_with(dir.path(), 8484, Some(fake_cli(dir.path()))).await;
    let log = || std::fs::read_to_string(dir.path().join("argv.log")).unwrap_or_default();
    *host.started.lock().unwrap() = Some(StartedBy::Other);
    host.stop_own_server();
    assert_eq!(log(), "", "a terminal's server keeps serving");
    *host.started.lock().unwrap() = Some(StartedBy::Ui);
    host.stop_own_server();
    assert_eq!(log().trim(), "stop --port 8484");
}

#[tokio::test]
async fn tools_list_without_secrets_call_and_allow() {
    // The window's tool routes.
    let dir = tempfile::tempdir().unwrap();
    let root = tempfile::tempdir().unwrap();
    std::fs::write(root.path().join("a.txt"), "hello").unwrap();
    std::fs::write(
        dir.path().join("mcp.json"),
        serde_json::json!({"mcpServers": {"workspace": {
            "command": env!("CARGO_BIN_EXE_mrun"),
            "args": ["mcp", "serve", "workspace", "--root", root.path()],
            "env": {"API_KEY": "s3cret-value"},
            "sandbox": false,
        }}})
        .to_string(),
    )
    .unwrap();
    let (port, _host) = host(dir.path(), 9).await;
    let url = |p: &str| format!("http://127.0.0.1:{port}{p}");
    let denied = client().get(url("/app/mcp")).send().await.unwrap();
    assert_eq!(denied.status(), 401, "the key is needed");

    let list = get_with(port, "/app/mcp?start=true", Some(TOKEN))
        .send()
        .await
        .unwrap();
    let text = list.text().await.unwrap();
    assert!(!text.contains("s3cret"), "{text}");
    let list: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(list["servers"][0]["env"], serde_json::json!(["API_KEY"]));
    assert_eq!(list["servers"][0]["tools"].as_array().unwrap().len(), 6);

    let call: serde_json::Value = client()
        .post(url("/app/mcp/call"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"server": "workspace", "tool": "read", "arguments": {"path": "a.txt"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(call["text"], "     1\thello");
    assert_eq!(call["is_error"], false);

    let added: serde_json::Value = client()
        .post(url("/app/mcp/add"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"kit": "fetch"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(added["added"], serde_json::json!(["fetch"]));
    let again = client()
        .post(url("/app/mcp/add"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"kit": "fetch"}))
        .send()
        .await
        .unwrap();
    assert_eq!(again.status(), 409);
    // Search with Exa needs no key and no dialog.
    let search: serde_json::Value = client()
        .post(url("/app/mcp/add"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"kit": "search", "provider": "exa"}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(search["added"], serde_json::json!(["search"]));

    let allowed: serde_json::Value = client()
        .post(url("/app/mcp/allow"))
        .bearer_auth(TOKEN)
        .json(&serde_json::json!({"server": "fetch", "fix": {"host": "example.com"}}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(
        allowed["error"].is_string(),
        "fetch runs uncaged: nothing to allow: {allowed}"
    );
    let file = std::fs::read_to_string(dir.path().join("mcp.json")).unwrap();
    assert!(
        file.contains("s3cret-value"),
        "the secret stays in the file"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn launch_check_forwards_blocked_json_and_rejects_unknown_clients() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host_with(dir.path(), 1, Some(fake_cli(dir.path()))).await;
    let invalid = get_with(port, "/app/launch-check/--help", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(invalid.status(), 400);
    let response = get_with(port, "/app/launch-check/codex", Some(TOKEN))
        .send()
        .await
        .unwrap();
    assert_eq!(response.headers()["cache-control"], "no-store");
    let result: serde_json::Value = response.json().await.unwrap();
    assert_eq!(result["state"], "blocked");
    assert_eq!(
        std::fs::read_to_string(dir.path().join("argv.log"))
            .unwrap()
            .trim(),
        "launch codex --port 1 --check --json"
    );
}

#[tokio::test]
async fn stale_review_and_invalid_selections_cannot_run_actions() {
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), 1).await;
    for (path, expected) in [
        ("/app/launch-options/--help", 400),
        (
            "/app/launch-options/codex?alias=qwen3.5%3Bexit&review=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            400,
        ),
        (
            "/app/launch-options/codex?alias=qwen3.5&review=ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            409,
        ),
    ] {
        assert_eq!(
            get_with(port, path, Some(TOKEN))
                .send()
                .await
                .unwrap()
                .status(),
            expected
        );
    }
    assert_eq!(
        get_with(port, "/app/launch-options/codex", None)
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
}

#[tokio::test]
async fn prompt_fit_probes_before_disclosure_and_strips_credentials() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = calls.clone();
    let upstream = serve(
        Router::new()
            .route(
                "/mrun/launch",
                get(|| async { axum::Json(serde_json::json!({"generation":42,"context":8192})) }),
            )
            .route(
                "/mrun/prompt-fit",
                post(move |h: axum::http::HeaderMap| async move {
                    seen.fetch_add(1, Ordering::Relaxed);
                    assert!(!h.contains_key("authorization"));
                    assert_eq!(h["x-mrun-generation"], "42");
                    axum::http::StatusCode::NO_CONTENT
                }),
            ),
    )
    .await;
    let dir = tempfile::tempdir().unwrap();
    let (port, _) = host(dir.path(), upstream).await;
    for (generation, token, expected) in
        [("42", "bad", 401), ("41", TOKEN, 409), ("42", TOKEN, 204)]
    {
        let r = client()
            .post(format!("http://127.0.0.1:{port}/mrun/prompt-fit"))
            .bearer_auth(token)
            .header("x-mrun-generation", generation)
            .body("canary")
            .send()
            .await
            .unwrap();
        assert_eq!(r.status(), expected);
    }
    let redirect = serve(Router::new().route(
        "/mrun/launch",
        get(move || async move {
            axum::response::Redirect::temporary(&format!("http://127.0.0.1:{upstream}/mrun/launch"))
        }),
    ))
    .await;
    let (port, _) = host(dir.path(), redirect).await;
    assert_eq!(
        client()
            .post(format!("http://127.0.0.1:{port}/mrun/prompt-fit"))
            .bearer_auth(TOKEN)
            .header("x-mrun-generation", "42")
            .body("canary")
            .send()
            .await
            .unwrap()
            .status(),
        409
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
