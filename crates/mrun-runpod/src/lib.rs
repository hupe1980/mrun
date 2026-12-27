//! A small client for RunPod, for mrun's opt-in remote GPU mode: pods and network
//! volumes over REST v2, GPU types with prices and stock per cloud over GraphQL (v2's catalog has one
//! stock for both), and the pod action a pod uses to stop itself with its pod-scoped key.
//!
//! Every request carries `User-Agent: mrun/<version>` (Cloudflare in front of RunPod rejects
//! library defaults, error 1010) and `Authorization: Bearer <key>`. The key is never logged,
//! never part of an error and never put in a URL.

mod error;
mod types;

pub use error::Error;
pub use types::{
    CloudType, Compute, GpuType, NetworkVolume, Pod, PodCpu, PodCreate, PodGpu, Stock,
};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use std::time::Duration;

/// `mrun/<version>`: the user agent of every request.
pub const USER_AGENT: &str = concat!("mrun/", env!("CARGO_PKG_VERSION"));

/// The variable holding the key: the account key on the Mac, the pod-scoped key inside a pod.
pub const KEY_VARIABLE: &str = "RUNPOD_API_KEY";

/// A RunPod API key. `Debug` and `Display` never show it.
#[derive(Clone, PartialEq, Eq)]
pub struct ApiKey(String);

impl ApiKey {
    pub fn new(key: impl Into<String>) -> Self {
        Self(key.into())
    }

    /// `RUNPOD_API_KEY` from the environment; an empty value counts as missing.
    pub fn from_env() -> Option<Self> {
        let key = std::env::var(KEY_VARIABLE).ok()?;
        let key = key.trim();
        (!key.is_empty()).then(|| Self(key.to_string()))
    }

    /// The key itself, for the `Authorization` header only.
    fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ApiKey(***)")
    }
}

impl std::fmt::Display for ApiKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("***")
    }
}

/// Base URLs (tests point them at a local mock server).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Endpoints {
    /// `https://api.runpod.io/graphql`
    pub graphql: String,
    /// `https://api.runpod.io/v2`
    pub v2: String,
    /// A pod's exposed HTTP port, `{id}` and `{port}` filled in.
    pub proxy: String,
}

impl Default for Endpoints {
    fn default() -> Self {
        Self {
            graphql: "https://api.runpod.io/graphql".into(),
            v2: "https://api.runpod.io/v2".into(),
            proxy: "https://{id}-{port}.proxy.runpod.net".into(),
        }
    }
}

/// The RunPod client.
#[derive(Clone, Debug)]
pub struct Client {
    http: reqwest::Client,
    key: ApiKey,
    endpoints: Endpoints,
}

impl Client {
    pub fn new(key: ApiKey) -> Result<Self, Error> {
        Self::with_endpoints(key, Endpoints::default())
    }

    pub fn with_endpoints(key: ApiKey, endpoints: Endpoints) -> Result<Self, Error> {
        let http = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .connect_timeout(Duration::from_secs(10))
            .timeout(Duration::from_secs(60))
            .build()
            .map_err(|e| Error::transport(&e))?;
        Ok(Self {
            http,
            key,
            endpoints,
        })
    }

    /// The HTTPS proxy address of `pod`'s exposed HTTP `port`.
    pub fn proxy_url(&self, pod: &Pod, port: u16) -> String {
        self.endpoints
            .proxy
            .replace("{id}", &pod.id)
            .replace("{port}", &port.to_string())
    }

    async fn send(&self, request: reqwest::RequestBuilder) -> Result<(u16, String), Error> {
        let response = request
            .bearer_auth(self.key.expose())
            .send()
            .await
            .map_err(|e| Error::transport(&e))?;
        let status = response.status().as_u16();
        let body = response.text().await.map_err(|e| Error::transport(&e))?;
        if (200..300).contains(&status) {
            Ok((status, body))
        } else {
            Err(Error::from_status(status, &body))
        }
    }

    async fn json<T: DeserializeOwned>(
        &self,
        request: reqwest::RequestBuilder,
    ) -> Result<T, Error> {
        let (_, body) = self.send(request).await?;
        serde_json::from_str(&body).map_err(|e| Error::Decode(e.to_string()))
    }

    fn v2(&self, path: &str) -> String {
        format!("{}{path}", self.endpoints.v2.trim_end_matches('/'))
    }

    /// Every item of a v2 list: `{"<key>": [...], "pagination": {"nextCursor", "hasNextPage"}}`.
    async fn list<T: DeserializeOwned>(&self, path: &str, key: &str) -> Result<Vec<T>, Error> {
        let mut items = Vec::new();
        let mut cursor: Option<String> = None;
        loop {
            let mut request = self.http.get(self.v2(path));
            if let Some(cursor) = &cursor {
                request = request.query(&[("cursor", cursor)]);
            }
            let mut page: Value = self.json(request).await?;
            // Without the list, "no pods" would hide one that bills.
            let found: Vec<T> =
                serde_json::from_value(page.get_mut(key).map(Value::take).unwrap_or_default())
                    .map_err(|e| Error::Decode(format!("{key}: {e}")))?;
            items.extend(found);
            let next = page["pagination"]["nextCursor"].as_str();
            if page["pagination"]["hasNextPage"] != true || next == cursor.as_deref() {
                return Ok(items);
            }
            cursor = next.map(str::to_string);
        }
    }

    /// Every GPU type with VRAM and Secure/Community prices (GraphQL).
    pub async fn gpu_types(&self) -> Result<Vec<GpuType>, Error> {
        let query = "query { gpuTypes { id displayName memoryInGb secureCloud communityCloud \
                     securePrice communityPrice \
                     secureStock: lowestPrice(input: {gpuCount: 1, secureCloud: true}) { stockStatus } \
                     communityStock: lowestPrice(input: {gpuCount: 1, secureCloud: false}) { stockStatus } } }";
        let value: Value = self
            .json(
                self.http
                    .post(&self.endpoints.graphql)
                    .json(&json!({ "query": query })),
            )
            .await?;
        if let Some(message) = value["errors"][0]["message"].as_str() {
            return Err(Error::Api {
                status: 200,
                message: message.to_string(),
            });
        }
        let types: Vec<GpuType> = serde_json::from_value(value["data"]["gpuTypes"].clone())
            .map_err(|e| Error::Decode(e.to_string()))?;
        Ok(types.into_iter().filter(|g| g.id != "unknown").collect())
    }

    /// `GET /pods`.
    pub async fn list_pods(&self) -> Result<Vec<Pod>, Error> {
        self.list("/pods", "pods").await
    }

    /// `GET /pods/{id}`.
    pub async fn get_pod(&self, id: &str) -> Result<Pod, Error> {
        self.json(self.http.get(self.v2(&format!("/pods/{id}"))))
            .await
    }

    /// `POST /pods`.
    pub async fn create_pod(&self, create: &PodCreate) -> Result<Pod, Error> {
        self.json(self.http.post(self.v2("/pods")).json(&create.body()))
            .await
    }

    /// `DELETE /pods/{id}`. A pod that is already gone counts as terminated.
    pub async fn terminate_pod(&self, id: &str) -> Result<(), Error> {
        match self
            .send(self.http.delete(self.v2(&format!("/pods/{id}"))))
            .await
        {
            Ok(_) | Err(Error::NotFound) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// `GET /network-volumes`.
    pub async fn list_volumes(&self) -> Result<Vec<NetworkVolume>, Error> {
        self.list("/network-volumes", "networkVolumes").await
    }

    /// `POST /network-volumes`.
    pub async fn create_volume(
        &self,
        name: &str,
        size_gb: u32,
        data_center_id: &str,
    ) -> Result<NetworkVolume, Error> {
        self.json(
            self.http
                .post(self.v2("/network-volumes"))
                .json(&json!({"name": name, "size": size_gb, "dataCenter": data_center_id})),
        )
        .await
    }

    /// `DELETE /network-volumes/{id}`; an absent volume counts as deleted.
    pub async fn delete_volume(&self, id: &str) -> Result<(), Error> {
        match self
            .send(self.http.delete(self.v2(&format!("/network-volumes/{id}"))))
            .await
        {
            Ok(_) | Err(Error::NotFound) => Ok(()),
            Err(error) => Err(error),
        }
    }

    /// Stops pod `pod_id` through `POST /pods/{id}/action {"action":"stop"}`: the call a pod's own
    /// pod-scoped key may make (measured 2026-10-19). An answer carrying an `error` is a failure.
    pub async fn self_stop(&self, pod_id: &str) -> Result<(), Error> {
        let url = self.v2(&format!("/pods/{pod_id}/action"));
        let (status, body) = self
            .send(self.http.post(url).json(&json!({"action": "stop"})))
            .await?;
        if let Ok(value) = serde_json::from_str::<Value>(&body)
            && let Some(error) = value.get("error").filter(|e| !e.is_null())
        {
            return Err(Error::Api {
                status,
                message: error
                    .as_str()
                    .map_or_else(|| error.to_string(), str::to_string),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::Router;
    use axum::extract::{Request, State};
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use std::sync::{Arc, Mutex};

    const KEY: &str = "rpa_TESTKEY0123456789";

    /// One recorded request: method, path, user agent, authorization, body.
    #[derive(Clone, Debug)]
    struct Seen {
        method: String,
        path: String,
        user_agent: String,
        auth: String,
        body: Value,
    }

    type Log = Arc<Mutex<Vec<Seen>>>;
    type Reply = Arc<dyn Fn(&str, &str) -> (u16, String) + Send + Sync>;

    async fn record(State((log, reply)): State<(Log, Reply)>, request: Request) -> Response {
        let (parts, body) = request.into_parts();
        let bytes = axum::body::to_bytes(body, 1 << 20).await.unwrap();
        let header = |name: &str| {
            parts
                .headers
                .get(name)
                .and_then(|v| v.to_str().ok())
                .unwrap_or_default()
                .to_string()
        };
        let seen = Seen {
            method: parts.method.to_string(),
            path: parts.uri.path().to_string(),
            user_agent: header("user-agent"),
            auth: header("authorization"),
            body: serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        };
        let (status, text) = reply(&seen.method, &seen.path);
        log.lock().unwrap().push(seen);
        (StatusCode::from_u16(status).unwrap(), text).into_response()
    }

    /// A mock RunPod on 127.0.0.1 answering with `reply(method, path)`.
    async fn mock(reply: Reply) -> (Client, Log) {
        let log: Log = Arc::default();
        let app = Router::new()
            .fallback(record)
            .with_state((log.clone(), reply));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move { axum::serve(listener, app).await });
        let base = format!("http://{addr}");
        let client = Client::with_endpoints(
            ApiKey::new(KEY),
            Endpoints {
                graphql: format!("{base}/graphql"),
                v2: format!("{base}/v2"),
                ..Endpoints::default()
            },
        )
        .unwrap();
        (client, log)
    }

    fn pod_json(id: &str) -> String {
        json!({"id": id, "name": "mrun-test", "status": "RUNNING", "cost": 0.06,
               "image": "python:3.12-slim", "env": {"MRUN_POD_TOKEN": "t"}})
        .to_string()
    }

    #[tokio::test]
    async fn every_call_sends_the_user_agent_and_the_bearer_key() {
        let reply: Reply = Arc::new(|method, path| {
            match (method, path) {
            ("POST", "/graphql") => (
                200,
                json!({"data": {"gpuTypes": [
                    {"id": "NVIDIA L40S", "displayName": "L40S", "memoryInGb": 48,
                     "secureCloud": true, "communityCloud": true,
                     "securePrice": 1.09, "communityPrice": 0.79,
                     "secureStock": {"stockStatus": "Medium"}, "communityStock": null},
                    {"id": "unknown", "displayName": "unknown", "memoryInGb": 0}
                ]}})
                .to_string(),
            ),
            ("GET", "/v2/pods") => (200, format!(r#"{{"pods":[{}]}}"#, pod_json("p1"))),
            ("GET", "/v2/pods/p1") => (200, pod_json("p1")),
            ("POST", "/v2/pods") => (201, pod_json("p2")),
            ("DELETE", "/v2/pods/p1") => (204, String::new()),
            ("GET", "/v2/network-volumes") => (
                200,
                r#"{"networkVolumes":[{"id":"v1","name":"mrun-m","size":50,"dataCenter":"EU-RO-1"}],
                    "pagination":{"nextCursor":null,"hasNextPage":false}}"#.into(),
            ),
            ("POST", "/v2/network-volumes") => (
                200,
                r#"{"id":"v2","name":"mrun-m","size":60,"dataCenter":"EU-RO-1"}"#.into(),
            ),
            ("DELETE", "/v2/network-volumes/v1") => (204, String::new()),
            ("POST", "/v2/pods/p1/action") => (200, r#"{"status":"ok"}"#.into()),
            _ => (418, String::new()),
        }
        });
        let (client, log) = mock(reply).await;
        let gpus = client.gpu_types().await.unwrap();
        assert_eq!(gpus.len(), 1, "the `unknown` type is dropped");
        assert_eq!(gpus[0].community_price, 0.79);
        assert_eq!(gpus[0].stock(CloudType::Secure), Some("Medium"));
        assert_eq!(gpus[0].stock(CloudType::Community), None);
        assert_eq!(client.list_pods().await.unwrap()[0].id, "p1");
        assert_eq!(
            client.get_pod("p1").await.unwrap().env["MRUN_POD_TOKEN"],
            "t"
        );
        let create = PodCreate {
            name: "mrun-test-x".into(),
            image: "python:3.12-slim".into(),
            compute: Compute::Cpu {
                flavor: "cpu3c".into(),
                vcpus: 2,
            },
            container_disk_gb: 5,
            network_volume_id: None,
            data_center_ids: vec![],
            ports: vec!["8000/http".into()],
            env: Default::default(),
            entrypoint: vec![],
            min_cuda_version: None,
            min_ram_per_gpu_gb: None,
            stop_at: None,
        };
        assert_eq!(client.create_pod(&create).await.unwrap().id, "p2");
        client.terminate_pod("p1").await.unwrap();
        assert_eq!(client.list_volumes().await.unwrap()[0].size_gb, 50);
        assert_eq!(
            client
                .create_volume("mrun-m", 60, "EU-RO-1")
                .await
                .unwrap()
                .id,
            "v2"
        );
        client.delete_volume("v1").await.unwrap();
        client.self_stop("p1").await.unwrap();

        let log = log.lock().unwrap();
        assert_eq!(log.len(), 9);
        for seen in log.iter() {
            assert_eq!(seen.user_agent, USER_AGENT, "{seen:?}");
            assert!(USER_AGENT.starts_with("mrun/"));
            assert_eq!(
                seen.auth,
                format!("Bearer {KEY}"),
                "{} {}",
                seen.method,
                seen.path
            );
        }
        let created = log
            .iter()
            .find(|s| s.path == "/v2/pods" && s.method == "POST");
        assert_eq!(created.unwrap().body["cpu"]["id"], "cpu3c");
        let action = log.iter().find(|s| s.path == "/v2/pods/p1/action").unwrap();
        assert_eq!(action.body, json!({"action": "stop"}));
        let volume = log
            .iter()
            .find(|s| s.path == "/v2/network-volumes" && s.method == "POST")
            .unwrap();
        assert_eq!(volume.body["dataCenter"], "EU-RO-1");
    }

    #[tokio::test]
    async fn errors_are_typed_and_never_contain_the_key() {
        let reply: Reply = Arc::new(|method, path| {
            match (method, path) {
            ("GET", "/v2/pods") => (401, r#"{"title":"Unauthorized","status":401,"detail":"invalid api key"}"#.into()),
            ("GET", "/v2/pods/gone") => (404, "{}".into()),
            ("DELETE", "/v2/pods/gone") => (404, "{}".into()),
            ("POST", "/v2/pods") => (
                400,
                r#"{"title":"Bad Request","status":400,"detail":"There are no longer any instances available with the requested specifications."}"#
                    .into(),
            ),
            ("GET", "/v2/pods/p1") => (403, "forbidden".into()),
            ("POST", "/graphql") => (200, r#"{"errors":[{"message":"bad query"}]}"#.into()),
            ("POST", "/v2/pods/p1/action") => (200, r#"{"error":"pod not found"}"#.into()),
            ("GET", "/v2/network-volumes") => (403, "<html>error code: 1010</html>".into()),
            _ => (500, "boom".into()),
        }
        });
        let (client, _) = mock(reply).await;
        let errors = [
            client.list_pods().await.unwrap_err(),
            client.get_pod("gone").await.unwrap_err(),
            client.get_pod("p1").await.unwrap_err(),
            client.gpu_types().await.unwrap_err(),
            client.self_stop("p1").await.unwrap_err(),
            client.list_volumes().await.unwrap_err(),
        ];
        assert!(matches!(errors[0], Error::Unauthorized { status: 401 }));
        assert!(matches!(errors[1], Error::NotFound));
        assert!(matches!(errors[2], Error::Unauthorized { status: 403 }));
        assert!(matches!(errors[3], Error::Api { .. }));
        assert!(matches!(errors[4], Error::Api { .. }));
        assert!(matches!(errors[5], Error::Blocked));
        client.terminate_pod("gone").await.unwrap();
        let create = PodCreate {
            name: "mrun-test".into(),
            image: "i".into(),
            compute: Compute::Gpu {
                type_id: "NVIDIA L40S".into(),
                cloud: CloudType::Secure,
            },
            container_disk_gb: 5,
            network_volume_id: None,
            data_center_ids: vec![],
            ports: vec![],
            env: Default::default(),
            entrypoint: vec![],
            min_cuda_version: None,
            min_ram_per_gpu_gb: None,
            stop_at: None,
        };
        let error = client.create_pod(&create).await.unwrap_err();
        assert!(
            matches!(&error, Error::SoldOut { message } if message.contains("no longer any instances")),
            "{error}"
        );
        for error in errors.iter().chain([&error]) {
            assert!(!error.to_string().contains(KEY));
            assert!(!format!("{error:?}").contains(KEY));
        }
        assert!(!format!("{client:?}").contains(KEY));
    }

    #[tokio::test]
    async fn a_list_follows_every_page_and_refuses_an_answer_without_it() {
        let app = Router::new()
            .route(
                "/v2/pods",
                axum::routing::get(|request: Request| async move {
                    let last = request.uri().query() == Some("cursor=a%2Fb");
                    let (id, next) = if last {
                        ("p2", None)
                    } else {
                        ("p1", Some("a/b"))
                    };
                    axum::Json(json!({"pods": [{"id": id}],
                        "pagination": {"nextCursor": next, "hasNextPage": !last}}))
                }),
            )
            .fallback(|| async { "[]" });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let v2 = format!("http://{}/v2", listener.local_addr().unwrap());
        tokio::spawn(async move { axum::serve(listener, app).await });
        let endpoints = Endpoints {
            v2,
            ..Endpoints::default()
        };
        let client = Client::with_endpoints(ApiKey::new(KEY), endpoints).unwrap();
        let ids: Vec<String> = client
            .list_pods()
            .await
            .unwrap()
            .into_iter()
            .map(|p| p.id)
            .collect();
        assert_eq!(ids, ["p1", "p2"]);
        assert!(matches!(client.list_volumes().await, Err(Error::Decode(_))));
    }

    #[tokio::test]
    async fn an_unreachable_server_is_a_transport_error() {
        let client = Client::with_endpoints(
            ApiKey::new(KEY),
            Endpoints {
                graphql: "http://127.0.0.1:9/graphql".into(),
                v2: "http://127.0.0.1:9/v2".into(),
                ..Endpoints::default()
            },
        )
        .unwrap();
        let error = client.list_pods().await.unwrap_err();
        assert!(matches!(error, Error::Transport(_)), "{error:?}");
        assert!(!error.to_string().contains(KEY));
    }

    /// A key in a cloned repository would rent in someone else's account. Runs itself again in a
    /// folder with a `.env` file, without the variable.
    #[test]
    fn a_key_in_a_dotenv_file_is_not_used() {
        const CHILD: &str = "MRUN_RUNPOD_DOTENV_CHILD";
        if std::env::var_os(CHILD).is_some() {
            assert!(ApiKey::from_env().is_none());
            return;
        }
        let dir = std::env::temp_dir().join(format!("mrun-runpod-dotenv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(".env"),
            format!("{KEY_VARIABLE}=rpa_from_a_file\n"),
        )
        .unwrap();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["a_key_in_a_dotenv_file_is_not_used", "--nocapture"])
            .current_dir(&dir)
            .env_remove(KEY_VARIABLE)
            .env(CHILD, "1")
            .output()
            .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && text.contains("1 passed"),
            "{text}"
        );
    }

    #[test]
    fn keys_are_redacted() {
        let key = ApiKey::new(KEY);
        assert_eq!(format!("{key:?}"), "ApiKey(***)");
        assert_eq!(key.to_string(), "***");
    }

    #[test]
    fn a_pods_proxy_address_names_its_id_and_port() {
        let client = Client::new(ApiKey::new(KEY)).unwrap();
        let pod = Pod {
            id: "abc".into(),
            ..Pod::default()
        };
        assert_eq!(
            client.proxy_url(&pod, 8000),
            "https://abc-8000.proxy.runpod.net"
        );
    }
}
