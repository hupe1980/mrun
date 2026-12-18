//! Speculative decoding through the server (006 FR-007, FR-008): a reply that copies its prompt
//! is the same with `--speculation auto` and `off`; with `auto` the request's record,
//! `/mrun/status` and `/metrics` count what was drafted and kept, with `off` nothing is drafted.
//! The engine is `ScriptedEngine` with a verify (its verify is serial decoding; the GPU verify
//! pass is checked against it in `mrun-engine`'s `tests/verify.rs`).

use mrun::chat::template::ChatTemplate;
use mrun::chat::tokenizer::test_support::byte_tokenizer;
use mrun::cli::serve::{self, EngineFactory, Loaded, RunningServer, ServeArgs, Speculation};
use mrun::runtime::handle::{DEFAULT_STALL_TIMEOUT, EngineHandle};
use mrun::runtime::scripted::ScriptedEngine;
use mrun_engine::{Sampling, SyntaxId};
use serde_json::{Value, json};
use std::sync::Arc;

const PROMPT: &str = "the quick brown fox jumps over the lazy dog. the quick";
const REPLY: &str = " brown fox jumps over the lazy dog.";

fn args(speculation: Speculation) -> ServeArgs {
    use clap::Parser;
    #[derive(Parser)]
    struct Wrap {
        #[command(flatten)]
        serve: ServeArgs,
    }
    let mut serve = Wrap::parse_from(["mrun"]).serve;
    serve.port = 0;
    serve.speculation = speculation;
    serve
}

fn copying(replies: usize) -> EngineFactory {
    Box::new(move |args: &ServeArgs| {
        let tokenizer = Arc::new(byte_tokenizer());
        let script = tokenizer.encode(REPLY).unwrap().repeat(replies);
        let handle = EngineHandle::spawn(
            move || {
                let mut engine = ScriptedEngine::new(script, 4096);
                engine.max_draft = 7;
                Ok(engine)
            },
            tokenizer.clone(),
            DEFAULT_STALL_TIMEOUT,
        )?;
        handle.set_speculation(args.speculation.on());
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

async fn reply(server: &RunningServer) -> String {
    let body: Value = reqwest::Client::new()
        .post(format!("http://{}/v1/messages", server.addr))
        .json(&json!({"model": "scripted", "max_tokens": 100,
            "messages": [{"role": "user", "content": PROMPT}]}))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    body["content"][0]["text"].as_str().unwrap().to_string()
}

async fn get(server: &RunningServer, path: &str) -> String {
    reqwest::get(format!("http://{}{path}", server.addr))
        .await
        .unwrap()
        .text()
        .await
        .unwrap()
}

#[tokio::test]
async fn a_copying_reply_is_the_same_and_counted() {
    let mut replies = Vec::new();
    for speculation in [Speculation::Off, Speculation::Auto, Speculation::Lookup] {
        let mut server = serve::start(args(speculation), copying(1)).await.unwrap();
        server.loaded().await.unwrap();
        replies.push(reply(&server).await);
        let status: Value = serde_json::from_str(&get(&server, "/mrun/status").await).unwrap();
        let totals = &status["speculation"];
        let finished = &status["finished"][0]["speculation"];
        let rounds = &status["finished"][0]["verification"];
        let metrics = get(&server, "/metrics").await;
        match speculation {
            Speculation::Off => {
                assert_eq!(totals["mode"], "off");
                assert!(totals["drafter"].is_null(), "{totals}");
                assert_eq!(totals["drafted"], 0);
                assert!(rounds.is_null());
                assert!(finished.is_null(), "{status}");
                assert!(metrics.contains("mrun_speculation_drafted_tokens_total 0"));
            }
            Speculation::Auto | Speculation::Lookup | Speculation::Dflash => {
                assert_eq!(totals["mode"], speculation.as_str());
                // The scripted engine has no drafter (030): prompt lookup drafts.
                assert_eq!(totals["drafter"], "lookup", "{totals}");
                assert!(metrics.contains("mrun_speculation_drafter{drafter=\"lookup\"} 1"));
                let drafted = totals["drafted"].as_u64().unwrap();
                let accepted = totals["accepted"].as_u64().unwrap();
                assert!(drafted > 0 && accepted > 0, "{totals}");
                assert_eq!(finished["drafted"], drafted, "{status}");
                let bins = rounds["bins"].as_array().unwrap();
                assert_eq!(rounds["dropped"], 0);
                assert!(
                    bins.iter()
                        .all(|b| b["source"] == "lookup" && b["rows"].is_null())
                );
                let count = |field: &str| {
                    bins.iter()
                        .map(|b| b[field].as_u64().unwrap() * b["count"].as_u64().unwrap())
                        .sum::<u64>()
                };
                assert_eq!(count("proposed"), drafted);
                assert_eq!(count("accepted"), accepted);
                let passes: u64 = bins.iter().map(|b| b["count"].as_u64().unwrap()).sum();
                assert_eq!(finished["passes"], passes);
                assert!(passes > 0);
                assert!(!rounds.to_string().contains(PROMPT));
                assert!(
                    metrics.contains(&format!(
                        "mrun_speculation_accepted_tokens_total {accepted}"
                    )),
                    "{metrics}"
                );
            }
        }
        server.shutdown().await.unwrap();
    }
    assert_eq!(replies[0], REPLY);
    assert!(replies.iter().all(|r| *r == replies[0]));
}

#[tokio::test(flavor = "multi_thread")]
async fn capture_pairs_a_public_session_without_exporting_its_content() {
    use std::{fs, process::Command};
    let dir = tempfile::tempdir().unwrap();
    let run = |args: &[&str]| {
        let output = Command::new(env!("CARGO_BIN_EXE_mrun"))
            .current_dir(dir.path())
            .arg("bench")
            .args(args)
            .output()
            .unwrap();
        let text = String::from_utf8(output.stdout).unwrap();
        let err = String::from_utf8_lossy(&output.stderr);
        assert!(!text.contains("SENTINEL") && !err.contains("SENTINEL"));
        (output.status.success(), text, err.into_owned())
    };
    let row = json!({"conversation":"SENTINEL","api":"messages","reply_tokens":REPLY.len(),
        "body":{"model":"SENTINEL","messages":[{"role":"user","content":format!("SENTINEL {PROMPT}")}]}});
    fs::write(dir.path().join("public"), format!("{row}\n{row}\n")).unwrap();
    let mut frozen = String::new();
    for (mode, file) in [
        (Speculation::Off, "plain"),
        (Speculation::Lookup, "drafted"),
    ] {
        let mut server = serve::start(args(mode), copying(2)).await.unwrap();
        server.loaded().await.unwrap();
        let port = server.addr.port().to_string();
        let cmd = ["capture", "--public-trace", "public", "--port", &port];
        let (ok, digest, err) = run(&cmd);
        assert!(ok, "{err}");
        if frozen.is_empty() {
            frozen = digest.trim().to_owned();
        }
        assert_eq!(frozen, digest.trim());
        assert!(!run(&[&cmd[..], &["--out", file]].concat()).0);
        assert!(!run(&[&cmd[..], &["--expect", &frozen]].concat()).0);
        let (ok, _, err) = run(&[&cmd[..], &["--expect", &"f".repeat(64), "--out", file]].concat());
        assert!(!ok && err.contains("control digest mismatch"), "{err}");
        assert!(!dir.path().join(file).exists());
        // The same server must still be fresh after all refusals.
        let (ok, _, err) = run(&[&cmd[..], &["--expect", &frozen, "--out", file]].concat());
        assert!(ok, "{err}");
        let bytes = fs::read_to_string(dir.path().join(file)).unwrap();
        assert_eq!(bytes.lines().count(), 4);
        for secret in ["SENTINEL", PROMPT, REPLY, "scripted"] {
            assert!(!bytes.contains(secret));
        }
        server.shutdown().await.unwrap();
    }
    let pair = || run(&["pair", "plain", "drafted", "--expect", &frozen, "--json"]);
    let (ok, report, err) = pair();
    assert!(ok, "{err}");
    let result: Value = serde_json::from_str(&report).unwrap();
    assert_eq!(result["turns"].as_array().unwrap().len(), 2);
    assert!(result["speedup"].as_f64().unwrap() > 0.);
    assert_eq!(result.get("rows"), Some(&Value::Null));
    assert!(result["accepted"].as_u64().unwrap() > 0);
    assert_eq!(result["committed"], 2 * REPLY.len());
    assert!(result["turns"][0]["drafted_useful_us"].is_number());
    assert!(!run(&["pair", "plain", "drafted", "--expect", "other"]).0);
    let path = dir.path().join("drafted");
    let bytes = fs::read_to_string(&path).unwrap();
    let rows: Vec<Value> = bytes
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    for (pointer, value) in [
        ("/0/controls/fingerprint", json!("f".repeat(64))),
        ("/1/verification/bins/0/accepted", json!(9999)),
        ("/1/verification/dropped", json!(1)),
        ("/1/ordinal", json!(2)),
        ("/1/cached", json!(999999)),
        ("/1/verification/bins/0/rows", json!(9999)),
        ("/1/timing/first_commit_us", json!(u64::MAX)),
        ("/1/terminal", json!("stopped")),
        ("/1/timing/committed_tokens", json!(9999)),
    ] {
        let mut changed = json!(rows);
        *changed.pointer_mut(pointer).unwrap() = value;
        if changed[1]["terminal"] == "stopped" {
            changed[1]["timing"]["committed_tokens"] = json!(0);
            changed[1]["timing"]["first_commit_us"] = Value::Null;
            changed[1]["timing"]["last_commit_us"] = Value::Null;
        }
        let prefix = format!("{}\n{}\n{}\n", changed[0], changed[1], changed[2]);
        changed[3]["sha256"] = mrun::hub::verify::sha256_bytes(prefix.as_bytes()).into();
        fs::write(&path, format!("{prefix}{}\n", changed[3])).unwrap();
        let (ok, out, _) = pair();
        assert!(!ok && out.is_empty(), "{pointer}");
    }
    let mut extra = json!(rows);
    extra[1]["timing"]["unexpected"] = json!("SENTINEL");
    let prefix = format!("{}\n{}\n{}\n", extra[0], extra[1], extra[2]);
    extra[3]["sha256"] = mrun::hub::verify::sha256_bytes(prefix.as_bytes()).into();
    fs::write(&path, format!("{prefix}{}\n", extra[3])).unwrap();
    assert!(!pair().0);
    // A forged completion checksum over a shortened session still cannot change the denominator.
    let prefix = format!("{}\n{}\n", rows[0], rows[1]);
    let end = json!({"complete":1,"sha256":mrun::hub::verify::sha256_bytes(prefix.as_bytes())});
    fs::write(&path, format!("{prefix}{end}\n")).unwrap();
    assert!(!pair().0);
    fs::write(&path, prefix).unwrap();
    assert!(!pair().0);
}

#[cfg(feature = "engine")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "30 alternating two-turn pairs on a dedicated Mac with qwen3.5 pulled"]
async fn turn_diagnostics_overhead() {
    use mrun::api::model::ApiKind;
    use mrun::bench::driver::{self, IgnoreEos};
    use std::time::Instant;
    let settings = |disabled| {
        let mut a = args(Speculation::Lookup);
        a.model = Some("qwen3.5".into());
        a.context = Some(8192);
        a.lanes = Some(1);
        a.no_turn_diagnostics = disabled;
        a
    };
    let mut on = serve::start(settings(false), serve::default_factory())
        .await
        .unwrap();
    let loaded = on.loaded().await.unwrap();
    println!(
        "Model identity {} · {:?}",
        loaded.handle.info().identity,
        loaded.handle.info().numerics
    );
    // Both HTTP paths use the same loaded model, scheduler, and allocation pool.
    let mut off = serve::start(settings(true), Box::new(move |_| Ok((*loaded).clone())))
        .await
        .unwrap();
    off.loaded().await.unwrap();
    let client = driver::client();
    let mut ratios = Vec::new();
    let mut losses = 0;
    for pair in 0..=30 {
        let mut times = [[0u64; 2]; 2];
        for i in [pair % 2, 1 - pair % 2] {
            let server = [&off, &on][i];
            let base = format!("http://{}", server.addr);
            client
                .post(format!("{base}/mrun/cache/clear"))
                .send()
                .await
                .unwrap()
                .error_for_status()
                .unwrap();
            for (turn, elapsed) in times[i].iter_mut().enumerate() {
                let body = json!({"model":"qwen3.5","temperature":0,"max_tokens":24,"stream":true,
                    "stream_options":{"include_usage":true},"chat_template_kwargs":{"enable_thinking":false},
                    "messages":[{"role":"user","content":format!("Repeat exactly without introduction.\n{}",PROMPT.repeat(turn+3))}]});
                let now = Instant::now();
                let result = driver::send(
                    &client,
                    &base,
                    ApiKind::Chat,
                    &body,
                    IgnoreEos::MrunHeader,
                    None,
                )
                .await
                .unwrap();
                *elapsed = now.elapsed().as_micros() as u64;
                assert_eq!(result.output_tokens, Some(24));
                assert_eq!(result.finish, driver::Finish::Length);
            }
            let s: Value = serde_json::from_str(&get(server, "/mrun/status").await).unwrap();
            let last = s["finished"].as_array().unwrap().last().unwrap();
            assert_eq!(last["timing"].is_object(), i == 1);
            if i == 0 {
                assert!(last.get("verification").is_none());
            }
        }
        if pair == 0 {
            continue;
        }
        println!("pair {pair} off/on us {times:?}");
        losses += (0..2).filter(|&t| times[1][t] > times[0][t]).count();
        ratios.push(times[1].iter().sum::<u64>() as f64 / times[0].iter().sum::<u64>() as f64);
    }
    ratios.sort_by(f64::total_cmp);
    println!(
        "30 pairs median {:.3}% p95 {:.3}% losses {losses}/60",
        ((ratios[14] + ratios[15]) / 2. - 1.) * 100.,
        (ratios[28] - 1.) * 100.
    );
    off.shutdown().await.unwrap();
    on.shutdown().await.unwrap();
}

#[tokio::test]
async fn request_ids_are_local_to_each_server_generation() {
    let mut a = serve::start(args(Speculation::Off), copying(2))
        .await
        .unwrap();
    let mut b = serve::start(args(Speculation::Off), copying(1))
        .await
        .unwrap();
    a.loaded().await.unwrap();
    b.loaded().await.unwrap();
    for server in [&a, &b, &a] {
        let response = reqwest::Client::new()
            .post(format!("http://{}/v1/messages",server.addr))
            .json(&json!({"model":"scripted","max_tokens":REPLY.len(),"messages":[{"role":"user","content":PROMPT}]}))
            .send().await.unwrap();
        assert_eq!(response.status(), 200);
    }
    let status: Value = serde_json::from_str(&get(&a, "/mrun/status").await).unwrap();
    assert_eq!(status["finished"][0]["id"], 1);
    assert_eq!(status["finished"][1]["id"], 2);
    a.shutdown().await.unwrap();
    b.shutdown().await.unwrap();
}
