//! The members' way to the pool's model: a member's agents keep talking to their
//! own Mac on loopback; its server forwards their API calls to the host over the pinned pool
//! connection, and the host's pool port hands them to its own loopback server, naming the member
//! (from its certificate) in [`super::MEMBER_HEADER`]. Responses stream back as they come.

use axum::body::Body;
use axum::http::{HeaderMap, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};

/// The API paths a member forwards.
pub fn relayed(path: &str) -> bool {
    path.starts_with("/v1/")
}

/// Forwards one request to `url` with `client` and streams the answer back.
pub async fn forward(
    client: &reqwest::Client,
    method: Method,
    url: String,
    headers: &HeaderMap,
    extra: Option<(&str, &str)>,
    body: Body,
) -> Response {
    let Ok(body) = axum::body::to_bytes(body, crate::api::MAX_BODY_BYTES).await else {
        return (StatusCode::PAYLOAD_TOO_LARGE, "request too large").into_response();
    };
    let mut upstream = client.request(method, &url).body(body);
    for name in [header::CONTENT_TYPE, header::ACCEPT, header::USER_AGENT] {
        if let Some(value) = headers.get(&name) {
            upstream = upstream.header(name, value);
        }
    }
    for name in [
        "anthropic-version",
        "anthropic-beta",
        "x-mrun-ignore-eos",
        // The host's queue puts side requests first.
        "x-claude-code-request-class",
    ] {
        if let Some(value) = headers.get(name) {
            upstream = upstream.header(name, value);
        }
    }
    if let Some((name, value)) = extra {
        upstream = upstream.header(name, value);
    }
    let response = match upstream.send().await {
        Ok(response) => response,
        Err(e) => {
            return (
                StatusCode::BAD_GATEWAY,
                axum::Json(serde_json::json!({"error": {"code": "E060",
                    "message": format!("the pool's host stopped answering: {}", crate::util::why(e))}})),
            )
                .into_response();
        }
    };
    let mut out = Response::builder().status(response.status().as_u16());
    for (name, value) in response.headers() {
        let keep = name == header::CONTENT_TYPE
            || name == header::CACHE_CONTROL
            || name == header::RETRY_AFTER
            || name.as_str().starts_with("x-mrun-");
        if keep {
            out = out.header(name, value);
        }
    }
    out.body(Body::from_stream(response.bytes_stream()))
        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the host's API reads from a request arrives there; a member cannot name another.
    #[tokio::test]
    async fn the_headers_the_host_reads_are_forwarded() {
        let echo = |headers: HeaderMap| async move {
            let named = |n: &str| headers.get(n).map(|v| v.to_str().unwrap().to_string());
            axum::Json(serde_json::json!({
                "class": named("x-claude-code-request-class"),
                "agent": named("user-agent"),
                "member": named(crate::pool::MEMBER_HEADER),
                "cookie": named("cookie"),
            }))
        };
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/messages", tcp.local_addr().unwrap());
        let app = axum::Router::new().route("/v1/messages", axum::routing::post(echo));
        let host = tokio::spawn(async move { axum::serve(tcp, app).await });
        let mut headers = HeaderMap::new();
        for (name, value) in [
            ("x-claude-code-request-class", "auxiliary"),
            ("user-agent", "claude-cli/2.1.3"),
            (crate::pool::MEMBER_HEADER, "somebody else"),
            ("cookie", "private"),
        ] {
            headers.insert(name, value.parse().unwrap());
        }
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let extra = Some((crate::pool::MEMBER_HEADER, "anna"));
        let answer = forward(&client, Method::POST, url, &headers, extra, Body::empty()).await;
        let body = axum::body::to_bytes(answer.into_body(), 1 << 10)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            serde_json::json!({"class": "auxiliary", "agent": "claude-cli/2.1.3",
                "member": "anna", "cookie": null})
        );
        host.abort();
    }
}
