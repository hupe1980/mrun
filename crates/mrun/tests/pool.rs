//! Mac pool: three Macs as three servers on loopback homes. A member joins with the
//! code both show, a stranger is refused before any body, a declined join stores nothing, and
//! Leave and Remove drop the membership on both sides. Nothing listens on the pool port before a
//! pool starts.

use mrun::api::run::Timing;
use mrun::chat::template::ChatTemplate;
use mrun::chat::tokenizer::test_support::byte_tokenizer;
use mrun::cli::serve::{self, EngineFactory, Loaded, RunningServer, ServeArgs};
use mrun::keychain::Vault;
use mrun::pool::identity::Identity;
use mrun::pool::join::commitment;
use mrun::pool::{PoolConfig, tls};
use mrun::runtime::handle::{DEFAULT_STALL_TIMEOUT, EngineHandle};
use mrun::runtime::scripted::ScriptedEngine;
use mrun_engine::{Sampling, SyntaxId};
use serde_json::{Value, json};
use std::sync::Arc;

fn args() -> ServeArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct Wrap {
        #[command(flatten)]
        serve: ServeArgs,
    }
    let mut serve = Wrap::parse_from(["mrun"]).serve;
    serve.port = 0;
    serve
}

fn scripted() -> EngineFactory {
    Box::new(|_| {
        let tokenizer = Arc::new(byte_tokenizer());
        let handle = EngineHandle::spawn(
            || Ok(ScriptedEngine::new(Vec::new(), 4096)),
            tokenizer.clone(),
            DEFAULT_STALL_TIMEOUT,
        )?;
        Ok(Loaded {
            model_id: "scripted".into(),
            handle,
            tokenizer,
            template: Arc::new(ChatTemplate::new("{{ messages[0].content }}".into()).unwrap()),
            syntax: SyntaxId::Hermes,
            supports_thinking: false,
            defaults: Sampling::GREEDY,
            grammar: None,
        })
    })
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

struct Mac {
    server: RunningServer,
    _home: tempfile::TempDir,
    port: u16,
}

impl Mac {
    async fn new(name: &str) -> Self {
        let home = tempfile::tempdir().unwrap();
        let port = free_port();
        let config = PoolConfig {
            home: home.path().to_path_buf(),
            vault: Vault::dir(home.path().join("keychain")),
            port,
            bind: "127.0.0.1".parse().unwrap(),
            announce: false,
            name: name.into(),
            chip: "Apple M4 Pro".into(),
            memory_bytes: 48 << 30,
        };
        let args = args();
        let timing = Timing::from_args(&args);
        let server = serve::start_with_pool(args, scripted(), timing, config)
            .await
            .unwrap();
        Self {
            server,
            _home: home,
            port,
        }
    }

    async fn get(&self, path: &str) -> Value {
        reqwest::get(format!("http://{}{path}", self.server.addr))
            .await
            .unwrap()
            .json()
            .await
            .unwrap()
    }

    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let response = reqwest::Client::new()
            .post(format!("http://{}{path}", self.server.addr))
            .json(&body)
            .send()
            .await
            .unwrap();
        (response.status().as_u16(), response.json().await.unwrap())
    }

    fn pool_address(&self) -> String {
        format!("127.0.0.1:{}", self.port)
    }

    fn listening(&self) -> bool {
        std::net::TcpStream::connect(self.pool_address()).is_ok()
    }
}

/// `who` asks to join `host`'s pool and both say yes; returns `who`'s id.
async fn join(host: &Mac, who: &Mac) -> String {
    let (status, asked) = who
        .post("/mrun/pool/join", json!({"address": host.pool_address()}))
        .await;
    assert_eq!(status, 200, "{asked}");
    let code = asked["code"].as_str().unwrap().to_string();
    let waiting = &host.get("/mrun/pool").await["pool"]["waiting"][0];
    assert_eq!(
        waiting["code"],
        code.as_str(),
        "both Macs show the same code"
    );
    let id = waiting["mac_id"].as_str().unwrap().to_string();
    let member = who.post("/mrun/pool/join/confirm", json!({"yes": true}));
    let admit = async {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        host.post("/mrun/pool/admit", json!({"mac_id": id, "yes": true}))
            .await
    };
    let ((status, joined), (admitted, _)) = tokio::join!(member, admit);
    assert_eq!((status, admitted), (200, 200), "{joined}");
    assert_eq!(joined["joined"], true);
    id
}

#[tokio::test]
async fn macs_join_with_the_code_and_strangers_are_refused() {
    let (ben, anna, mallory) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Anna's MacBook Pro").await,
        Mac::new("Mallory's Mac").await,
    );
    // No pool, nothing on the pool port.
    assert!(!ben.listening());
    let (status, started) = ben.post("/mrun/pool/start", json!({})).await;
    assert_eq!(status, 200, "{started}");
    assert_eq!(started["pool"]["name"], "Ben's pool");
    assert!(ben.listening());

    let anna_id = join(&ben, &anna).await;
    let host_view = ben.get("/mrun/pool").await;
    assert_eq!(
        host_view["pool"]["members"][0]["name"],
        "Anna's MacBook Pro"
    );
    assert_eq!(host_view["memberships"][0]["role"], "host");
    let member_view = anna.get("/mrun/pool").await;
    assert_eq!(member_view["pool"]["role"], "member");
    assert_eq!(member_view["pool"]["host"]["name"], "Ben's MacBook Pro");
    assert!(
        !serde_json::to_string(&host_view)
            .unwrap()
            .contains("secret"),
        "no secret in the status"
    );

    // A member's agents reach the host's model through the pool port; the host names the
    // member from its certificate, and keeps its sessions apart.
    let anna_vault = Vault::dir(anna._home.path().join("keychain"));
    let anna_identity = mrun::pool::identity::Identity::load_or_create(&anna_vault).unwrap();
    let host_id = member_view["pool"]["host"]["mac_id"].as_str().unwrap();
    let pin = mrun::pool::identity::Members::at(anna._home.path(), anna_vault.clone())
        .pin(host_id)
        .unwrap();
    let relay = mrun::pool::tls::client(&anna_identity, Some(pin)).unwrap();
    let answer = relay
        .post(format!(
            "https://{}/v1/chat/completions",
            ben.pool_address()
        ))
        .header("user-agent", "claude-cli/2.1.3")
        .json(&json!({"model": "scripted", "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]}))
        .send()
        .await
        .unwrap();
    assert_eq!(answer.status(), 200);
    let sessions = ben.get("/mrun/sessions").await;
    assert_eq!(
        sessions["requests"][0]["member"],
        anna_id.as_str(),
        "{sessions}"
    );
    assert_eq!(sessions["sessions"][0]["member"], anna_id.as_str());
    assert_eq!(sessions["sessions"][0]["label"], "Claude Code");
    let own: Value = relay
        .get(format!("https://{}/pool/v1/sessions", ben.pool_address()))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(
        own["requests"].as_array().unwrap().len(),
        1,
        "a member sees its own requests"
    );

    // A stranger's own certificate reaches no member route: refused before any body.
    let stranger = mrun::pool::identity::Identity::load_or_create(&Vault::dir(
        mallory._home.path().join("keychain"),
    ))
    .unwrap();
    let client = mrun::pool::tls::client(&stranger, None).unwrap();
    // A 403, or the connection closed while the client still writes the body.
    match client
        .post(format!("https://{}/pool/v1/bye", ben.pool_address()))
        .body(vec![b'x'; 1 << 20])
        .send()
        .await
    {
        Ok(refused) => assert_eq!(refused.status(), 403),
        Err(e) => assert!(e.is_request() || e.is_body(), "{e:?}"),
    }

    // A declined join stores nothing.
    let (_, asked) = mallory
        .post("/mrun/pool/join", json!({"address": ben.pool_address()}))
        .await;
    assert!(asked["code"].is_string());
    let waiting: Vec<Value> = ben.get("/mrun/pool").await["pool"]["waiting"]
        .as_array()
        .unwrap()
        .clone();
    let mallory_id = waiting[0]["mac_id"].as_str().unwrap().to_string();
    let confirm = mallory.post("/mrun/pool/join/confirm", json!({"yes": true}));
    let decline = async {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        ben.post(
            "/mrun/pool/admit",
            json!({"mac_id": mallory_id, "yes": false}),
        )
        .await
    };
    let ((status, body), _) = tokio::join!(confirm, decline);
    assert_eq!(status, 403, "{body}");
    assert_eq!(body["error"]["code"], "E061");
    assert_eq!(
        ben.get("/mrun/pool").await["memberships"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    assert_eq!(mallory.get("/mrun/pool").await["memberships"], json!([]));

    // Leave: both Macs forget.
    let (status, _) = anna.post("/mrun/pool/leave", json!({})).await;
    assert_eq!(status, 200);
    assert_eq!(ben.get("/mrun/pool").await["pool"]["members"], json!([]));
    assert_eq!(ben.get("/mrun/pool").await["memberships"], json!([]));
    assert_eq!(anna.get("/mrun/pool").await["memberships"], json!([]));

    // Remove: both Macs forget too.
    let again = join(&ben, &anna).await;
    assert_eq!(again, anna_id, "the same Mac, the same id");
    let (status, _) = ben
        .post("/mrun/pool/remove", json!({"mac_id": anna_id}))
        .await;
    assert_eq!(status, 200);
    assert_eq!(anna.get("/mrun/pool").await["pool"], Value::Null);
    assert_eq!(anna.get("/mrun/pool").await["memberships"], json!([]));

    // Ending the pool closes the pool port.
    let (status, _) = ben.post("/mrun/pool/leave", json!({})).await;
    assert_eq!(status, 200);
    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    assert!(!ben.listening());
    for mac in [ben, anna, mallory] {
        mac.server.shutdown().await.unwrap();
    }
}

/// A Mac whose whole mrun goes away at once (its runtime dropped): lid closed, cable pulled.
fn mac_on_its_own(name: &'static str) -> (Mac, std::sync::mpsc::Sender<()>) {
    let (tx, rx) = std::sync::mpsc::channel::<Mac>();
    let (stop, stopped) = std::sync::mpsc::channel::<()>();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .build()
            .unwrap();
        let mac = runtime.block_on(Mac::new(name));
        tx.send(mac).unwrap();
        let _ = stopped.recv();
        runtime.shutdown_background();
    });
    (rx.recv().unwrap(), stop)
}

#[tokio::test(flavor = "multi_thread")]
async fn a_mac_that_vanishes_is_shown_lost_within_five_seconds() {
    let ben = Mac::new("Ben's MacBook Pro").await;
    let (anna, vanish) = mac_on_its_own("Anna's MacBook Pro");
    ben.post("/mrun/pool/start", json!({})).await;
    join(&ben, &anna).await;
    tokio::time::sleep(std::time::Duration::from_millis(1500)).await;
    assert_eq!(
        ben.get("/mrun/status").await["pool"]["members"][0]["state"],
        "joined"
    );
    let gone = std::time::Instant::now();
    vanish.send(()).unwrap();
    std::mem::forget(anna); // its runtime is gone; nothing to shut down
    loop {
        let status = ben.get("/mrun/status").await;
        if status["pool"]["members"][0]["state"] == "lost" {
            assert_eq!(
                status["pool"]["degraded"],
                "Anna's MacBook Pro stopped answering"
            );
            break;
        }
        assert!(
            gone.elapsed() < std::time::Duration::from_secs(5),
            "not lost within 5 s: {status}"
        );
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    }
    ben.server.shutdown().await.unwrap();
}

/// Constitution 9.0.0 IV: a host may start its pool unencrypted; the joining Mac learns it before
/// it confirms, and both Macs' status says it.
#[tokio::test]
async fn an_unencrypted_pool_says_so_before_anyone_joins() {
    let (ben, anna) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Anna's MacBook Pro").await,
    );
    let (status, started) = ben
        .post("/mrun/pool/start", json!({"unencrypted": true}))
        .await;
    assert_eq!(status, 200, "{started}");
    assert_eq!(started["pool"]["unencrypted"], true);
    let (_, asked) = anna
        .post("/mrun/pool/join", json!({"address": ben.pool_address()}))
        .await;
    assert_eq!(
        asked["unencrypted"], true,
        "told before confirming: {asked}"
    );
    assert_eq!(anna.get("/mrun/pool").await["joining"]["unencrypted"], true);
    let id = ben.get("/mrun/pool").await["pool"]["waiting"][0]["mac_id"]
        .as_str()
        .unwrap()
        .to_string();
    let member = anna.post("/mrun/pool/join/confirm", json!({"yes": true}));
    let admit = async {
        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        ben.post("/mrun/pool/admit", json!({"mac_id": id, "yes": true}))
            .await
    };
    let ((status, _), _) = tokio::join!(member, admit);
    assert_eq!(status, 200);
    assert_eq!(anna.get("/mrun/status").await["pool"]["unencrypted"], true);
    for mac in [ben, anna] {
        mac.server.shutdown().await.unwrap();
    }
}

impl Mac {
    /// This Mac's identity and what it pinned, for a client that is not mrun.
    fn identity(&self) -> Identity {
        Identity::load_or_create(&self.vault()).unwrap()
    }

    fn vault(&self) -> Vault {
        Vault::dir(self._home.path().join("keychain"))
    }

    /// Sends `target` to `to`'s pool port as this Mac, byte for byte (URL parsers would resolve
    /// dot segments first); the answer's status and body.
    async fn raw(&self, to: &Mac, method: &str, target: &str, body: &str) -> (u16, Value) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let config = tls::client_config(&self.identity(), None).unwrap();
        let connector = tokio_rustls::TlsConnector::from(Arc::new(config));
        let tcp = tokio::net::TcpStream::connect(to.pool_address())
            .await
            .unwrap();
        let name = "mrun-pool".try_into().unwrap();
        let mut stream = connector.connect(name, tcp).await.unwrap();
        let request = format!(
            "{method} {target} HTTP/1.1\r\nhost: mrun-pool\r\nconnection: close\r\n\
             content-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(request.as_bytes()).await.unwrap();
        let mut answer = Vec::new();
        let _ = stream.read_to_end(&mut answer).await;
        let answer = String::from_utf8_lossy(&answer);
        let (head, body) = answer.split_once("\r\n\r\n").unwrap();
        let status = head[9..12].parse().unwrap();
        (status, serde_json::from_str(body).unwrap_or_default())
    }
}

/// A member reaches the host's model API and nothing else of its server: routing reads a dot
/// segment as a name, the URL parser of the relay's client as a way up.
#[tokio::test]
async fn a_member_cannot_reach_the_hosts_own_api() {
    let (ben, anna) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Anna's MacBook Pro").await,
    );
    ben.post("/mrun/pool/start", json!({})).await;
    join(&ben, &anna).await;
    for path in [
        "/v1/../mrun/pool/leave",
        "/v1/%2e%2e/mrun/pool/leave",
        "/v1/.%2E/mrun/pool/leave",
        "/v1/..\\mrun\\pool\\leave",
        "/v1/models/..\\..\\mrun\\pool\\leave",
        "/mrun/pool/leave",
    ] {
        let (status, body) = anna.raw(&ben, "POST", path, "").await;
        assert!(matches!(status, 404 | 405), "{path}: {status} {body}");
    }
    for path in [
        "/v1/../mrun/sessions",
        "/v1/%2E%2e/mrun/sessions",
        "/v1/models/..\\..\\mrun\\sessions",
        "/v1/models/%2e%2e\\..\\metrics",
        "/v1/models/%2e%2e",
    ] {
        let (status, body) = anna.raw(&ben, "GET", path, "").await;
        assert_eq!(status, 404, "{path}: {body}");
    }
    assert_eq!(ben.get("/mrun/pool").await["pool"]["role"], "host");
    // The API itself, with a query, still works; with the methods it has.
    let chat = r#"{"model":"scripted","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}"#;
    let (status, _) = anna.raw(&ben, "POST", "/v1/messages?beta=true", chat).await;
    assert_eq!(status, 200);
    let (status, _) = anna.raw(&ben, "GET", "/v1/models", "").await;
    assert_eq!(status, 200);
    let (status, _) = anna.raw(&ben, "DELETE", "/v1/models", "").await;
    assert_eq!(status, 405);
    for mac in [ben, anna] {
        mac.server.shutdown().await.unwrap();
    }
}

/// Every route asks for the peer's role in this pool now, not only for a known certificate.
#[tokio::test]
async fn routes_answer_only_the_mac_whose_role_they_are_for() {
    let (ben, anna, chris, mallory) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Anna's MacBook Pro").await,
        Mac::new("Chris's MacBook Pro").await,
        Mac::new("Mallory's Mac").await,
    );
    // Chris was in a pool of Anna's: she still pins him, and he her.
    anna.post("/mrun/pool/start", json!({})).await;
    join(&anna, &chris).await;
    anna.post("/mrun/pool/leave", json!({})).await;
    ben.post("/mrun/pool/start", json!({})).await;
    join(&ben, &anna).await;

    let chat = r#"{"model":"scripted","max_tokens":1,"messages":[{"role":"user","content":"hi"}]}"#;
    let from_host = [
        ("GET", "/pool/v1/heartbeat"),
        ("POST", "/pool/v1/echo"),
        ("POST", "/pool/v1/ended"),
        #[cfg(feature = "engine")]
        ("GET", "/pool/v1/stage"),
        #[cfg(feature = "engine")]
        ("GET", "/pool/v1/spec"),
        #[cfg(feature = "engine")]
        ("POST", "/pool/v1/load"),
    ];
    let from_member = [
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/messages"),
        ("POST", "/v1/messages/count_tokens"),
        ("POST", "/v1/responses"),
        ("GET", "/v1/models"),
        ("GET", "/v1/models/scripted"),
        ("GET", "/pool/v1/sessions"),
        ("GET", "/pool/v1/queue"),
        ("GET", "/pool/v1/excerpt/1"),
    ];
    for (method, path) in from_host {
        // Ben hosts: nobody loads anything on his Mac, his member included.
        for (who, to) in [
            (&anna, &ben),
            (&chris, &anna),
            (&mallory, &anna),
            (&mallory, &ben),
        ] {
            let (status, body) = who.raw(to, method, path, chat).await;
            assert_eq!(status, 403, "{method} {path}: {body}");
        }
    }
    for (method, path) in from_member {
        // Anna hosts nothing now: neither her host nor her former member uses her server.
        for (who, to) in [
            (&ben, &anna),
            (&chris, &anna),
            (&mallory, &anna),
            (&mallory, &ben),
        ] {
            let (status, body) = who.raw(to, method, path, chat).await;
            assert_eq!(status, 403, "{method} {path}: {body}");
        }
    }
    for path in ["/pool/v1/bye", "/pool/v1/rejoin"] {
        assert_eq!(mallory.raw(&ben, "POST", path, "{}").await.0, 403, "{path}");
    }
    // The right Macs get through, and nothing above changed anything.
    assert_eq!(ben.raw(&anna, "GET", "/pool/v1/heartbeat", "").await.0, 200);
    assert_eq!(anna.raw(&ben, "POST", "/v1/messages", chat).await.0, 200);
    assert_eq!(anna.raw(&ben, "GET", "/pool/v1/queue", "").await.0, 200);
    assert_eq!(anna.get("/mrun/pool").await["pool"]["role"], "member");
    assert_eq!(ben.get("/health").await["status"], "ok");

    // Removed, a member keeps its certificate and loses the rest.
    let id = anna.identity().mac_id();
    ben.post("/mrun/pool/remove", json!({"mac_id": id})).await;
    assert_eq!(anna.raw(&ben, "GET", "/v1/models", "").await.0, 403);
    for mac in [ben, anna, chris, mallory] {
        mac.server.shutdown().await.unwrap();
    }
}

/// Mallory answers for Ben on the network and passes the join on, with her own certificate (she
/// has no other key) and her own nonce: Anna and Ben see different codes. Passing on Anna's
/// commitment instead gets no code from Ben at all.
#[tokio::test]
async fn a_relay_between_two_macs_shows_different_codes() {
    let (ben, anna, mallory) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Anna's MacBook Pro").await,
        Mac::new("Mallory's Mac").await,
    );
    ben.post("/mrun/pool/start", json!({})).await;
    for own_nonce in [true, false] {
        let identity = mallory.identity();
        let to_ben = tls::client(&identity, None).unwrap();
        let commitment = commitment(&identity.certificate, "mallory's nonce");
        let ben_at = ben.pool_address();
        let pass_on = move |uri: axum::http::Uri, axum::Json(mut body): axum::Json<Value>| {
            if own_nonce && body["commitment"].is_string() {
                body["commitment"] = json!(commitment);
            } else if own_nonce && body["nonce"].is_string() {
                body["nonce"] = json!("mallory's nonce");
            }
            let request = to_ben.post(format!("https://{ben_at}{}", uri.path()));
            async move {
                let answer = request.json(&body).send().await.unwrap();
                let status = answer.status();
                (status, axum::Json(answer.json::<Value>().await.unwrap()))
            }
        };
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = tcp.local_addr().unwrap().to_string();
        let listener = tls::Listener::new(tcp, tls::server_config(&identity).unwrap());
        let app = axum::Router::new()
            .fallback(pass_on)
            .into_make_service_with_connect_info::<tls::Peer>();
        let relay = tokio::spawn(async move { axum::serve(listener, app).await });
        let (status, asked) = anna
            .post("/mrun/pool/join", json!({"address": address}))
            .await;
        let waiting = &ben.get("/mrun/pool").await["pool"]["waiting"];
        if own_nonce {
            assert_eq!(status, 200, "{asked}");
            assert_eq!(
                waiting[0]["name"], "Anna's MacBook Pro",
                "it looks like her"
            );
            assert_ne!(waiting[0]["code"], asked["code"]);
            // Anna sees another code at Ben's and says no.
            let (status, _) = anna
                .post(
                    "/mrun/pool/join/confirm",
                    json!({"yes": true, "code": waiting[0]["code"]}),
                )
                .await;
            assert_eq!(status, 409);
            assert_eq!(anna.get("/mrun/pool").await["joining"], Value::Null);
            assert!(!anna.listening(), "no join, no pool port");
        } else {
            assert_eq!(status, 409, "{asked}");
            assert_eq!(*waiting, json!([]), "no code to admit");
        }
        relay.abort();
    }
    for mac in [ben, anna, mallory] {
        mac.server.shutdown().await.unwrap();
    }
}

/// Hellos are counted, not codes; another protocol is told so, whatever fields its hello has.
#[tokio::test]
async fn a_host_limits_hellos_and_names_another_version() {
    let (ben, mallory) = (
        Mac::new("Ben's MacBook Pro").await,
        Mac::new("Mallory's Mac").await,
    );
    ben.post("/mrun/pool/start", json!({})).await;
    let old = json!({"name": "Old", "chip": "", "memory_bytes": 0, "power": "adapter",
        "protocol": 1, "nonce": "00", "port": 1});
    let (status, body) = mallory
        .raw(&ben, "POST", "/pool/v1/hello", &old.to_string())
        .await;
    assert_eq!((status, &body["error"]["code"]), (409, &json!("E063")));

    let nonce = "mallory's nonce";
    let mut hello = old.clone();
    hello["protocol"] = json!(mrun::pool::discovery::PROTOCOL);
    hello["commitment"] = json!(commitment(&mallory.identity().certificate, nonce));
    let hello = hello.to_string();
    let reveal = |nonce: &str| json!({"nonce": nonce}).to_string();
    let (status, _) = mallory.raw(&ben, "POST", "/pool/v1/hello", &hello).await;
    assert_eq!(status, 200);
    assert_eq!(
        ben.get("/mrun/pool").await["pool"]["waiting"],
        json!([]),
        "nothing to admit before the reveal"
    );
    // A changed nonce is refused, and the try is over.
    for nonce in ["another", nonce] {
        let (status, _) = mallory
            .raw(&ben, "POST", "/pool/v1/reveal", &reveal(nonce))
            .await;
        assert_eq!(status, 409);
    }
    let yes = r#"{"yes":true}"#;
    assert_eq!(
        mallory.raw(&ben, "POST", "/pool/v1/confirm", yes).await.0,
        409
    );
    for _ in 1..mrun::pool::join::MAX_ASKED {
        let (status, _) = mallory.raw(&ben, "POST", "/pool/v1/hello", &hello).await;
        assert_eq!(status, 200);
    }
    let (status, body) = mallory.raw(&ben, "POST", "/pool/v1/hello", &hello).await;
    assert_eq!(status, 429, "{body}");
    for mac in [ben, mallory] {
        mac.server.shutdown().await.unwrap();
    }
}
