//! `rent` against a fake RunPod whose pods' agents answer as their GPU's name says.

use super::*;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use mrun_runpod::{ApiKey, CloudType, Compute, Endpoints};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

const TOKEN: &str = "0123456789abcdef0123456789abcdef";

#[derive(Default)]
struct RunPod {
    /// The pods that exist, as RunPod lists them.
    pods: Mutex<Vec<Value>>,
    /// The GPU of every create, refused ones too.
    creates: Mutex<Vec<String>>,
    deletes: AtomicU32,
    /// Deletes that fail before one works.
    refuse_deletes: AtomicU32,
    /// How long a create takes.
    slow: Duration,
}

type Fake = State<Arc<RunPod>>;

async fn create(State(fake): Fake, body: axum::Json<Value>) -> Response {
    let gpu = body["gpu"]["id"].as_str().unwrap().to_string();
    fake.creates.lock().unwrap().push(gpu.clone());
    if gpu == "sold out" {
        let message =
            "There are no longer any instances available with the requested specifications.";
        return (
            StatusCode::INTERNAL_SERVER_ERROR,
            axum::Json(json!({"title": "Error", "status": 500, "detail": message})),
        )
            .into_response();
    }
    if gpu == "no answer" {
        return StatusCode::BAD_GATEWAY.into_response();
    }
    tokio::time::sleep(fake.slow).await;
    let id = format!("pod{}", fake.creates.lock().unwrap().len());
    let price = if gpu == "dear" { 9.0 } else { 1.0 };
    let pod = json!({"id": id, "name": body["name"], "status": "RUNNING",
        "cost": price, "env": body["env"]});
    fake.pods.lock().unwrap().push(pod.clone());
    if gpu == "lost answer" {
        return StatusCode::BAD_GATEWAY.into_response();
    }
    (StatusCode::CREATED, axum::Json(pod)).into_response()
}

async fn list(State(fake): Fake) -> axum::Json<Value> {
    axum::Json(json!({"pods": *fake.pods.lock().unwrap(),
        "pagination": {"nextCursor": null, "hasNextPage": false}}))
}

async fn remove(State(fake): Fake, Path(id): Path<String>) -> StatusCode {
    let refused = fake
        .refuse_deletes
        .try_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1));
    if refused.is_ok() {
        return StatusCode::SERVICE_UNAVAILABLE;
    }
    fake.deletes.fetch_add(1, Ordering::SeqCst);
    fake.pods.lock().unwrap().retain(|p| p["id"] != id.as_str());
    StatusCode::NO_CONTENT
}

/// The agent of pod `id`; a stuck host has none.
async fn agent(State(fake): Fake, Path((id, path)): Path<(String, String)>) -> Response {
    let pods = fake.pods.lock().unwrap();
    let Some(pod) = pods.iter().find(|p| p["id"] == id.as_str()) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let status = match pod["env"]["MRUN_GPU"].as_str().unwrap() {
        "stuck" => return StatusCode::BAD_GATEWAY.into_response(),
        "broken" => json!({"phase": "failed", "log_tail": ["ValueError: no"]}),
        "stalls" => json!({"phase": "failed", "stalled": true}),
        _ => json!({"phase": "ready", "model": "m", "backend": "stub 1"}),
    };
    if path == "health" || path == "mrun/status" {
        axum::Json(status).into_response()
    } else {
        StatusCode::NOT_FOUND.into_response()
    }
}

async fn runpod(fake: RunPod) -> (Client, Arc<RunPod>) {
    let fake = Arc::new(fake);
    let app = axum::Router::new()
        .route("/v2/pods", post(create).get(list))
        .route("/v2/pods/{id}", delete(remove))
        .route("/pod/{id}/{*path}", get(agent))
        .with_state(fake.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    let endpoints = Endpoints {
        graphql: format!("{base}/graphql"),
        v2: format!("{base}/v2"),
        proxy: format!("{base}/pod/{{id}}"),
    };
    let client = Client::with_endpoints(ApiKey::new("test"), endpoints).unwrap();
    (client, fake)
}

fn order(keep_on_error: bool) -> Order {
    Order {
        create: PodCreate {
            name: String::new(),
            image: VLLM_IMAGE.into(),
            compute: gpu("").compute,
            container_disk_gb: 20,
            network_volume_id: None,
            data_center_ids: vec![],
            ports: vec![],
            env: Default::default(),
            entrypoint: vec![],
            min_cuda_version: None,
            min_ram_per_gpu_gb: None,
            stop_at: None,
        },
        slug: "mrun-m".into(),
        token: TOKEN.into(),
        source: AgentSource::Url {
            url: "https://example.invalid".into(),
            sha256: "ab".repeat(32),
        },
        max_price: 2.0,
        max_runtime: Duration::from_secs(3600),
        keep_on_error,
        verbose: false,
    }
}

fn gpu(name: &str) -> Candidate {
    Candidate {
        compute: Compute::Gpu {
            type_id: name.into(),
            cloud: CloudType::Secure,
        },
        id: name.into(),
        name: name.into(),
        price: 1.0,
    }
}

const FAST: Limits = Limits {
    start: Duration::from_millis(400),
    answer: Duration::from_millis(400),
    poll: Duration::from_millis(20),
};

/// Rents from `gpus`; returns the pod that serves.
async fn try_rent(
    client: &Client,
    gpus: &[&str],
    keep_on_error: bool,
    interrupt: &Interrupt,
) -> Result<String, CliError> {
    let candidates: Vec<Candidate> = gpus.iter().map(|name| gpu(name)).collect();
    let served = Mutex::new(String::new());
    let mut progress = Progress::new(false, 0, interrupt.clone());
    rent(
        client,
        &order(keep_on_error),
        &candidates,
        FAST,
        interrupt,
        &mut progress,
        &|pod, _, _| {
            *served.lock().unwrap() = pod.id.clone();
            Ok(json!({}))
        },
    )
    .await?;
    Ok(served.into_inner().unwrap())
}

fn left(fake: &RunPod) -> usize {
    fake.pods.lock().unwrap().len()
}

#[tokio::test]
async fn a_sold_out_or_stuck_gpu_gives_way_to_the_next_and_leaves_no_pod() {
    let (client, fake) = runpod(RunPod::default()).await;
    let pod = try_rent(
        &client,
        &["sold out", "stuck", "stalls", "good"],
        false,
        &Interrupt::new(),
    )
    .await
    .unwrap();
    assert_eq!(
        *fake.creates.lock().unwrap(),
        ["sold out", "stuck", "stalls", "good"]
    );
    let pods = fake.pods.lock().unwrap();
    assert_eq!(pods.len(), 1, "only the one that serves is left");
    assert_eq!(pods[0]["id"], pod.as_str());
    let name = pods[0]["name"].as_str().unwrap();
    assert!(name.starts_with("mrun-m-") && name.len() == 13, "{name}");
}

#[tokio::test]
async fn a_gpu_with_a_stuck_host_gets_a_second_one_and_then_it_ends() {
    let (client, fake) = runpod(RunPod::default()).await;
    let error = try_rent(&client, &["stuck"], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(error.message.contains("did not start within"), "{error}");
    assert_eq!(fake.creates.lock().unwrap().len(), 2);
    assert_eq!(left(&fake), 0);
    // More GPUs: at most MAX_STUCK hosts are paid for.
    let gpus = ["stuck"; 5];
    let _ = try_rent(&client, &gpus, false, &Interrupt::new()).await;
    assert_eq!(fake.creates.lock().unwrap().len(), 2 + MAX_STUCK as usize);
    assert_eq!(left(&fake), 0);
}

#[tokio::test]
async fn everything_sold_out_ends_with_that_and_rents_nothing() {
    let (client, fake) = runpod(RunPod::default()).await;
    let error = try_rent(&client, &["sold out"; 3], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(
        error.message.contains("no longer any instances available"),
        "{error}"
    );
    assert_eq!(fake.creates.lock().unwrap().len(), 3);
}

#[tokio::test]
async fn a_pod_whose_create_answer_was_lost_is_found_by_its_name() {
    let (client, fake) = runpod(RunPod::default()).await;
    let pod = try_rent(&client, &["lost answer"], false, &Interrupt::new())
        .await
        .unwrap();
    assert_eq!(pod, "pod1");
    assert_eq!(left(&fake), 1);
    // Nothing was created: no second pod is rented on a guess.
    let error = try_rent(&client, &["no answer", "good"], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(error.hint.unwrap().contains("mrun cloud down"));
    assert_eq!(fake.creates.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn an_interrupt_during_the_create_still_terminates_the_pod() {
    let (client, fake) = runpod(RunPod {
        slow: Duration::from_millis(300),
        ..RunPod::default()
    })
    .await;
    let interrupt = Interrupt::new();
    let raiser = interrupt.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        raiser.raise();
    });
    let error = try_rent(&client, &["good", "good"], false, &interrupt)
        .await
        .unwrap_err();
    assert_eq!(error.message, "interrupted");
    assert_eq!(fake.deletes.load(Ordering::SeqCst), 1);
    assert_eq!(left(&fake), 0);
}

#[cfg(unix)]
#[tokio::test]
async fn a_closed_terminal_interrupts_instead_of_killing() {
    let interrupt = Interrupt::listen().unwrap();
    let pid = std::process::id().to_string();
    let sent = std::process::Command::new("/bin/kill")
        .args(["-HUP", &pid])
        .status()
        .unwrap();
    assert!(sent.success());
    for _ in 0..200 {
        if interrupt.check().is_err() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("SIGHUP was not noticed");
}

#[tokio::test]
async fn a_pod_billed_above_the_limit_goes_back_and_the_next_gpu_is_tried() {
    let (client, fake) = runpod(RunPod::default()).await;
    let pod = try_rent(&client, &["dear", "good"], false, &Interrupt::new())
        .await
        .unwrap();
    assert_eq!(pod, "pod2");
    assert_eq!(left(&fake), 1);
    let error = try_rent(&client, &["dear"], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(error.message.contains("$9.00/h"), "{error}");
}

#[tokio::test]
async fn a_model_that_cannot_start_ends_it_and_only_keep_on_error_keeps_the_pod() {
    let (client, fake) = runpod(RunPod::default()).await;
    let error = try_rent(&client, &["broken", "good"], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(error.message.contains("failed to start"), "{error}");
    assert_eq!(fake.creates.lock().unwrap().len(), 1, "no other host");
    assert_eq!(left(&fake), 0);
    let _ = try_rent(&client, &["broken"], true, &Interrupt::new()).await;
    assert_eq!(left(&fake), 1, "kept for inspection");
    // A stuck host is not worth keeping.
    fake.pods.lock().unwrap().clear();
    let _ = try_rent(&client, &["stuck"], true, &Interrupt::new()).await;
    assert_eq!(left(&fake), 0);
}

#[tokio::test]
async fn terminating_is_retried_and_a_pod_that_stays_ends_the_run_naming_it() {
    let (client, fake) = runpod(RunPod {
        refuse_deletes: AtomicU32::new(3),
        ..RunPod::default()
    })
    .await;
    let pod = try_rent(&client, &["dear", "good"], false, &Interrupt::new())
        .await
        .unwrap();
    assert_eq!(pod, "pod2");
    fake.refuse_deletes.store(100, Ordering::SeqCst);
    let error = try_rent(&client, &["dear", "good"], false, &Interrupt::new())
        .await
        .unwrap_err();
    assert!(
        error.message.contains("pod3 still runs and bills"),
        "{error}"
    );
    assert_eq!(
        fake.creates.lock().unwrap().len(),
        3,
        "nothing more is rented while one is stuck"
    );
}

#[tokio::test]
async fn down_terminates_every_pod_even_when_one_fails() {
    let (client, fake) = runpod(RunPod::default()).await;
    for id in ["a", "b", "c"] {
        fake.pods
            .lock()
            .unwrap()
            .push(json!({"id": id, "name": "mrun-x", "status": "RUNNING"}));
    }
    fake.pods
        .lock()
        .unwrap()
        .push(json!({"id": "other", "name": "mine", "status": "RUNNING"}));
    fake.refuse_deletes.store(1, Ordering::SeqCst);
    let failed = crate::cli::cloud::status::terminate_all(&client)
        .await
        .unwrap();
    assert_eq!(failed.len(), 1);
    assert!(failed[0].starts_with("pod a: "), "{failed:?}");
    assert_eq!(left(&fake), 2, "a, and the pod that is not mrun's");
}

#[tokio::test]
async fn a_volume_created_by_a_failed_up_is_deleted_again() {
    // RunPod may still see the just-terminated pod attached: the first delete is refused.
    let calls = Arc::new(AtomicU32::new(0));
    let seen = calls.clone();
    let app = axum::Router::new().route(
        "/network-volumes/{id}",
        delete(move || async move {
            if seen.fetch_add(1, Ordering::SeqCst) == 0 {
                StatusCode::CONFLICT
            } else {
                StatusCode::NO_CONTENT
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let v2 = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    let endpoints = Endpoints {
        v2,
        ..Endpoints::default()
    };
    let client = Client::with_endpoints(ApiKey::new("test"), endpoints).unwrap();
    drop_volume(&client, "vol1", FAST.poll).await;
    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[test]
fn a_foreign_program_on_the_port_is_refused_before_anything_is_rented() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    // It answers nothing: closes every connection.
    std::thread::spawn(move || listener.incoming().for_each(drop));
    let error = port_owner(port).unwrap_err();
    assert!(error.message.contains("already uses"), "{error}");
}
