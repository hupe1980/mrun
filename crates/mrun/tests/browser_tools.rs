//! `mrun mcp serve browser`: pageon's tools from the mrun binary, with its sandbox started as
//! `mrun content` (the server starts the caged content process before it answers).
#![cfg(all(feature = "browser", any(target_os = "macos", target_os = "linux")))]

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

#[test]
fn the_browser_lists_its_tools_from_a_caged_content_process() {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mrun"))
        .args(["mcp", "serve", "browser"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":1,"method":"initialize","params":{{"protocolVersion":"2025-06-18","capabilities":{{}},"clientInfo":{{"name":"t","version":"0"}}}}}}"#
    )
    .unwrap();
    writeln!(stdin, r#"{{"jsonrpc":"2.0","id":2,"method":"tools/list"}}"#).unwrap();
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{{"name":"browser_open","arguments":{{"url":"http://127.0.0.1:9/"}}}}}}"#
    )
    .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut next =
        || serde_json::from_str::<serde_json::Value>(&lines.next().unwrap().unwrap()).unwrap();
    assert_eq!(next()["result"]["serverInfo"]["name"], "pageon");
    let tools = next();
    let names: Vec<&str> = tools["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|t| t["name"].as_str())
        .collect();
    for name in [
        "browser_open",
        "browser_click",
        "browser_type",
        "browser_screenshot",
    ] {
        assert!(names.contains(&name), "{names:?}");
    }
    let refused = next();
    assert_eq!(refused["result"]["isError"], true);
    assert!(
        refused["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("private network"),
        "{refused}"
    );
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

/// One JSON-RPC exchange with `mrun mcp serve browser <flags>`: the reply text of each call.
fn calls(flags: &[&str], urls: &[String]) -> Vec<String> {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mrun"))
        .args(["mcp", "serve", "browser"])
        .args(flags)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    writeln!(
        stdin,
        r#"{{"jsonrpc":"2.0","id":0,"method":"initialize","params":{{"protocolVersion":"2025-06-18","capabilities":{{}},"clientInfo":{{"name":"t","version":"0"}}}}}}"#
    )
    .unwrap();
    for (i, url) in urls.iter().enumerate() {
        let call = serde_json::json!({"jsonrpc": "2.0", "id": i + 1, "method": "tools/call",
            "params": {"name": "browser_open", "arguments": {"url": url}}});
        writeln!(stdin, "{call}").unwrap();
    }
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    lines.next();
    let out = (0..urls.len())
        .map(|_| {
            let v: serde_json::Value =
                serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            v["result"]["content"][0]["text"]
                .as_str()
                .unwrap_or_default()
                .to_string()
        })
        .collect();
    drop(stdin);
    let _ = child.wait();
    out
}

#[test]
fn local_servers_open_only_when_allowed_and_origins_fence_the_rest() {
    // A dev server on this Mac.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let mut s = stream;
            let mut buf = [0u8; 2048];
            let _ = std::io::Read::read(&mut s, &mut buf);
            let body =
                "<html><head><title>Dev</title></head><body><h1>local app</h1></body></html>";
            let _ = write!(
                s,
                "HTTP/1.1 200 OK\r\ncontent-type: text/html\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    let local = format!("http://{addr}/");
    let refused = calls(&[], std::slice::from_ref(&local));
    assert!(refused[0].contains("private network"), "{}", refused[0]);
    let opened = calls(&["--allow-local"], std::slice::from_ref(&local));
    assert!(opened[0].starts_with("ok open"), "{}", opened[0]);
    assert!(opened[0].contains("local app"), "{}", opened[0]);
    // Fenced to the dev server: another site is refused without a request.
    let fenced = calls(
        &["--allow-local", "--origin", &local],
        &[local.clone(), "https://example.com/".into()],
    );
    assert!(fenced[0].starts_with("ok open"), "{}", fenced[0]);
    assert!(!fenced[1].starts_with("ok open"), "{}", fenced[1]);
}

/// A screenshot goes through mrun's own MCP client as an image a chat can pass on.
#[tokio::test(flavor = "multi_thread")]
async fn a_screenshot_reaches_the_chat_as_an_image() {
    let app = axum::Router::new().route(
        "/",
        axum::routing::get(|| async {
            axum::response::Html("<html><body style='background:red'><h1>red</h1></body></html>")
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, app).await });
    let home = tempfile::tempdir().unwrap();
    std::fs::write(
        home.path().join("mcp.json"),
        serde_json::json!({"mcpServers": {"browser": {
            "command": env!("CARGO_BIN_EXE_mrun"),
            "args": ["mcp", "serve", "browser", "--allow-local"],
            "sandbox": false}}})
        .to_string(),
    )
    .unwrap();
    let registry = mrun::mcp::Registry::new(home.path().to_path_buf());
    let opened = registry
        .call("browser", "browser_open", serde_json::json!({"url": url}))
        .await;
    assert!(!opened.is_error, "{}", opened.text);
    let shot = registry
        .call("browser", "browser_screenshot", serde_json::json!({}))
        .await;
    assert!(!shot.is_error, "{}", shot.text);
    assert_eq!(shot.images.len(), 1, "{}", shot.text);
    assert!(!shot.text.contains("not shown"), "{}", shot.text);
}
