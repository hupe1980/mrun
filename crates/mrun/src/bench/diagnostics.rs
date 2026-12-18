//! Single-session replay. Only numeric observations and closed enums cross the export boundary.
use super::{driver, result::TurnClass, trace};
use crate::hub::verify::sha256_bytes as digest;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    path::Path,
    time::{Duration, Instant},
};

const MAX_FILE: usize = 64 << 20;
const MAX_LINE: usize = 64 << 10;
type Result<T> = std::result::Result<T, &'static str>;
const INVALID: &str = "invalid or incomplete capture";
const CONTROL_MISMATCH: &str = "control digest mismatch, check model, engine, trace, cache, lanes, context and exact memory budget";
const MISMATCH: &str = "incompatible replay controls or incomplete turn, no ratio";

#[derive(Serialize, Deserialize, PartialEq, Debug)]
#[serde(deny_unknown_fields)]
struct Controls {
    // Includes model content identity, engine build, numerics and public trace digest.
    fingerprint: String,
    budget_bytes: u64,
    context: u64,
    lanes: u32,
    turns: u32,
}
impl Controls {
    fn digest(&self) -> String {
        digest(&serde_json::to_vec(self).expect("numeric controls"))
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Header {
    version: u8,
    run: String,
    controls: Controls,
    drafted: bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct End {
    complete: u32,
    sha256: String,
}
#[derive(Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "lowercase")]
enum Source {
    Lookup,
    Model,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bin {
    source: Source,
    proposed: u32,
    checked: u32,
    rows: Option<u32>,
    accepted: u32,
    count: u32,
}
#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Verification {
    bins: Vec<Bin>,
    dropped: u32,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Timing {
    queue_us: u64,
    prefill_us: u64,
    worker_ttft_us: u64,
    total_us: u64,
    committed_tokens: u32,
    first_commit_us: Option<u64>,
    last_commit_us: Option<u64>,
    client_useful_us: Option<u64>,
}
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
enum Terminal {
    End,
    Stopped,
    Error,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Turn {
    ordinal: u32,
    terminal: Terminal,
    prompt: u32,
    cached: u32,
    generated: u32,
    elapsed_us: u64,
    timing: Timing,
    verification: Verification,
}
impl Turn {
    fn validate(&self, ordinal: u32, drafted: bool) -> Result<()> {
        let t = &self.timing;
        let v = &self.verification;
        let commits = match (t.first_commit_us, t.last_commit_us) {
            (Some(a), Some(b)) => {
                t.committed_tokens > 0
                    && t.worker_ttft_us <= a
                    && a <= b
                    && b <= t.total_us.saturating_sub(t.queue_us)
            }
            (None, None) => t.committed_tokens == 0,
            _ => false,
        };
        if self.ordinal != ordinal
            || !matches!(self.terminal, Terminal::End)
            || self.prompt == 0
            || self.cached > self.prompt
            || self.generated == 0
            || t.committed_tokens > self.generated
            || !commits
            || self.elapsed_us == 0
            || t.prefill_us > t.worker_ttft_us
            || t.queue_us > t.total_us
            || t.worker_ttft_us > t.total_us - t.queue_us
            || t.client_useful_us.is_some_and(|u| u > self.elapsed_us)
            || v.dropped != 0
            || v.bins.len() > 128
            || (!drafted && !v.bins.is_empty())
        {
            return Err(MISMATCH);
        }
        let mut rounds = 0u64;
        for b in &v.bins {
            if b.count == 0
                || b.checked == 0
                || b.checked > b.proposed
                || b.accepted > b.checked
                || b.rows
                    .is_some_and(|r| r != b.checked && r.checked_sub(1) != Some(b.checked))
            {
                return Err(INVALID);
            }
            rounds += u64::from(b.count);
        }
        if rounds > u64::from(self.generated) + 1 {
            return Err(INVALID);
        }
        Ok(())
    }
}

fn line(out: &mut Vec<u8>, value: &impl Serialize) -> Result<()> {
    let start = out.len();
    serde_json::to_writer(&mut *out, value).map_err(|_| INVALID)?;
    out.push(b'\n');
    if out.len() - start > MAX_LINE || out.len() > MAX_FILE {
        return Err("capture exceeds size limit");
    }
    Ok(())
}

fn read(path: &Path, expect: &str, drafted: bool) -> Result<(Header, Vec<Turn>)> {
    if !path.is_file() {
        return Err("expected a regular capture file");
    }
    let file = std::fs::File::open(path).map_err(|_| "cannot open capture")?;
    let meta = file.metadata().map_err(|_| INVALID)?;
    if !meta.is_file() || meta.len() > MAX_FILE as u64 {
        return Err("expected a regular file up to 64 MiB");
    }
    let mut bytes = Vec::new();
    file.take(MAX_FILE as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| INVALID)?;
    if bytes.len() > MAX_FILE || !bytes.ends_with(b"\n") {
        return Err(INVALID);
    }
    let mut lines = bytes.split_inclusive(|&b| b == b'\n');
    if lines.clone().any(|l| l.len() > MAX_LINE) {
        return Err("capture line exceeds 64 KiB");
    }
    let header: Header =
        serde_json::from_slice(lines.next().ok_or(INVALID)?).map_err(|_| INVALID)?;
    let footer = lines.next_back().ok_or(INVALID)?;
    let end: End = serde_json::from_slice(footer).map_err(|_| INVALID)?;
    if header.version != 1
        || header.drafted != drafted
        || header.run.len() != 32
        || !header.run.bytes().all(|b| b.is_ascii_hexdigit())
        || header.controls.turns > 4096
        || header.controls.lanes == 0
        || header.controls.fingerprint.len() != 64
        || !header
            .controls
            .fingerprint
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
        || end.complete == 0
        || end.complete != header.controls.turns
        || end.sha256 != digest(&bytes[..bytes.len() - footer.len()])
    {
        return Err(MISMATCH);
    }
    if header.controls.digest() != expect {
        return Err(CONTROL_MISMATCH);
    }
    let mut turns = Vec::new();
    for l in lines {
        let t: Turn = serde_json::from_slice(l).map_err(|_| INVALID)?;
        t.validate(turns.len() as u32 + 1, drafted)?;
        turns.push(t);
    }
    if turns.len() != end.complete as usize {
        return Err(INVALID);
    }
    Ok((header, turns))
}

pub(super) fn pair(plain: &Path, drafted: &Path, expect: &str, machine: bool) -> Result<()> {
    let (a, left) = read(plain, expect, false)?;
    let (b, right) = read(drafted, expect, true)?;
    if a.run == b.run || a.controls != b.controls {
        return Err(MISMATCH);
    }
    if !right.iter().any(|t| !t.verification.bins.is_empty()) {
        return Err("no verification rounds in drafted run, no ratio");
    }
    let (mut baseline, mut candidate) = (0u64, 0u64);
    let mut losses = 0;
    let mut ties = 0;
    let mut rows = Vec::new();
    for (x, y) in left.iter().zip(right.iter()) {
        if (x.prompt, x.generated, x.timing.committed_tokens)
            != (y.prompt, y.generated, y.timing.committed_tokens)
        {
            return Err(MISMATCH);
        }
        baseline = baseline.checked_add(x.elapsed_us).ok_or(INVALID)?;
        candidate = candidate.checked_add(y.elapsed_us).ok_or(INVALID)?;
        losses += usize::from(y.elapsed_us > x.elapsed_us);
        ties += usize::from(y.elapsed_us == x.elapsed_us);
        if machine {
            rows.push(json!({
                "turn":x.ordinal, "plain_us":x.elapsed_us, "drafted_us":y.elapsed_us,
                "plain_useful_us":x.timing.client_useful_us, "drafted_useful_us":y.timing.client_useful_us,
                "prompt":x.prompt,"plain_cached":x.cached,"drafted_cached":y.cached,
                "generated":x.generated, "committed":x.timing.committed_tokens, "verification":y.verification
            }));
        }
    }
    let speedup = baseline as f64 / candidate as f64;
    let bins = || right.iter().flat_map(|t| &t.verification.bins);
    let sum = |get: fn(&Bin) -> u32| {
        bins()
            .map(|b| u128::from(get(b)) * u128::from(b.count))
            .sum::<u128>()
    };
    let proposed = sum(|b| b.proposed);
    let checked = sum(|b| b.checked);
    let accepted = sum(|b| b.accepted);
    let physical = bins()
        .all(|b| b.rows.is_some())
        .then(|| sum(|b| b.rows.unwrap_or_default()));
    let committed = right
        .iter()
        .map(|t| u64::from(t.timing.committed_tokens))
        .sum::<u64>();
    if committed == 0
        || proposed > u128::from(u64::MAX)
        || physical.is_some_and(|n| n > u128::from(u64::MAX))
    {
        return Err(INVALID);
    }
    if machine {
        println!(
            "{}",
            json!({"version":1,"plain_us":baseline,"drafted_us":candidate,"speedup":speedup,"losses":losses,"ties":ties,
            "proposed":proposed,"checked":checked,"accepted":accepted,"rows":physical,
            "committed":committed,"turns":rows})
        );
    } else {
        let useful = |t: &Turn| {
            t.timing
                .client_useful_us
                .map_or_else(|| "n/a".into(), |u| format!("{:.2}", u as f64 / 1000.))
        };
        println!("Turn   Plain (ms)   Drafted (ms)   Change (ms)    First useful (ms)");
        println!("                                                 plain → drafted");
        for (x, y) in left.iter().zip(right.iter()) {
            let (p, d) = (x.elapsed_us as f64 / 1000., y.elapsed_us as f64 / 1000.);
            println!(
                "{:>4} {p:>12.2} {d:>14.2} {:>13.2} {:>9} → {}",
                x.ordinal,
                d - p,
                useful(x),
                useful(y)
            );
        }
        println!(
            "Serial replay   {speedup:.3}×   {losses}/{} slower   {ties} tied",
            left.len()
        );
        let width = physical.map_or_else(|| "n/a".to_owned(), |v| v.to_string());
        println!(
            "Drafts   {proposed} proposed · {checked} checked · {accepted} accepted · {width} target rows"
        );
        println!("Output   {committed} tokens committed by the worker in each run");
    }
    Ok(())
}

const FRESH: &str = "use a fresh, idle local mrun server with recording disabled";
async fn status(client: &reqwest::Client, base: &str) -> Result<Value> {
    let mut res = client
        .get(format!("{base}/mrun/status"))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .map_err(|_| FRESH)?;
    if res.status() != 200 {
        return Err(FRESH);
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = res.chunk().await.map_err(|_| FRESH)? {
        if bytes.len() + chunk.len() > 4 << 20 {
            return Err(FRESH);
        }
        bytes.extend_from_slice(&chunk);
    }
    let s: Value = serde_json::from_slice(&bytes).map_err(|_| FRESH)?;
    if s["turn_diagnostics"] != true {
        return Err("capture requires turn diagnostics on the server");
    }
    if s["schema_version"] != 1
        || s["model"]["identity"].as_str().is_none_or(str::is_empty)
        || s["recording"] != false
        || !s["pool"].is_null()
        || !s["pod"].is_null()
        || s["requests"] != json!([])
        || s["pid"].as_u64().is_none()
        || s["queued"] != 0
    {
        return Err(FRESH);
    }
    Ok(s)
}
fn controls(s: &Value, workload: &str, turns: u32) -> Result<Controls> {
    let fingerprint = digest(
        &serde_json::to_vec(&json!([
            workload,
            s["version"],
            s["engine"],
            s["numerics"],
            s["model"]["identity"],
            s["model"]["syntax"],
            s["prefix_cache"],
            s["budget"]["kv_bytes_per_token"]
        ]))
        .map_err(|_| INVALID)?,
    );
    let num = |n: &Value| n.as_u64().ok_or(FRESH);
    Ok(Controls {
        fingerprint,
        turns,
        budget_bytes: num(&s["budget"]["budget"])?,
        context: num(&s["budget"]["kv_capacity_tokens"])?,
        lanes: num(&s["lanes"]["configured"])?
            .try_into()
            .map_err(|_| FRESH)?,
    })
}
pub(super) async fn capture(
    path: &Path,
    session: usize,
    port: u16,
    out: Option<(&Path, &str)>,
) -> Result<()> {
    let bad = "expected a public trace with a nonempty serial session and positive reply lengths";
    let mut names = std::collections::HashMap::new();
    let mut records = Vec::new();
    let mut size = 0;
    trace::visit(path, 8 << 20, |row: trace::TraceRecord| {
        let next = names.len() + 1;
        let index = *names.entry(row.conversation.clone()).or_insert(next);
        if names.len() > 4096 || row.conversation.len() > 4096 {
            return Err(bad.into());
        }
        if index == session {
            size += serde_json::to_vec(&row).map_err(|_| bad.to_owned())?.len();
            if records.len() >= 4096
                || size > MAX_FILE
                || row.class != TurnClass::Main
                || row.offset_ms.is_some()
                || row.reply_tokens == 0
                || !row.body.is_object()
            {
                return Err(bad.into());
            }
            records.push(row);
        }
        Ok(())
    })
    .map_err(|_| bad)?;
    if records.is_empty() {
        return Err(bad);
    }
    let workload = digest(&serde_json::to_vec(&records).map_err(|_| bad)?);
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(600))
        .build()
        .map_err(|_| FRESH)?;
    let base = format!("http://127.0.0.1:{port}");
    let initial = status(&client, &base).await?;
    if initial["finished"] != json!([]) {
        return Err(FRESH);
    }
    let model = initial["model"]["id"].as_str().ok_or(FRESH)?;
    let n = records.len() as u32;
    let header = Header {
        version: 1,
        run: crate::remote::random_hex(16).map_err(|_| INVALID)?,
        controls: controls(&initial, &workload, n)?,
        drafted: match initial["speculation"]["mode"].as_str() {
            Some("off") => false,
            Some("lookup" | "auto" | "dflash") => true,
            _ => return Err(FRESH),
        },
    };
    let Some((path, expected)) = out else {
        println!("{}", header.controls.digest());
        return Ok(());
    };
    if header.controls.digest() != expected {
        return Err(CONTROL_MISMATCH);
    }
    if path.exists() {
        return Err("choose a new output file");
    }
    let mut data = Vec::new();
    line(&mut data, &header)?;
    let mut previous = None;
    for (i, row) in records.iter().enumerate() {
        let api = trace::parse_api(&row.api).ok_or(bad)?;
        let mut body = driver::prepare(
            api,
            &row.body,
            Some(model),
            row.reply_tokens,
            driver::IgnoreEos::MrunHeader,
        );
        body["temperature"] = 0.into();
        let start = Instant::now();
        let result = driver::send(
            &client,
            &base,
            api,
            &body,
            driver::IgnoreEos::MrunHeader,
            None,
        )
        .await
        .map_err(|_| "replay request failed, no capture written")?;
        let elapsed_us = start.elapsed().as_micros() as u64;
        if result.finish != driver::Finish::Length || result.output_tokens != Some(row.reply_tokens)
        {
            return Err(MISMATCH);
        }
        let s = status(&client, &base).await?;
        if initial["pid"] != s["pid"]
            || initial["speculation"]["mode"] != s["speculation"]["mode"]
            || controls(&s, &workload, n)? != header.controls
        {
            return Err(MISMATCH);
        }
        let rows = s["finished"].as_array().ok_or(FRESH)?;
        let r = rows.last().ok_or(FRESH)?;
        let id = r["id"].as_u64().ok_or(FRESH)?;
        if result
            .prompt_tokens
            .is_some_and(|p| r["prompt_tokens"] != p)
            || rows.len() != (i + 1).min(crate::api::status::FINISHED)
            || previous.is_some_and(|p| Some(p) != id.checked_sub(1))
            || r["api"] != api.as_str()
            || r["generated"] != row.reply_tokens
        {
            return Err(MISMATCH);
        }
        previous = Some(id);
        let mut timing: Timing =
            serde_json::from_value(r["timing"].clone()).map_err(|_| INVALID)?;
        timing.client_useful_us = result.tfut_ms.map(|ms| (ms * 1000.) as u64);
        let verification = if r["verification"].is_null() {
            Verification::default()
        } else {
            serde_json::from_value(r["verification"].clone()).map_err(|_| INVALID)?
        };
        let count = |key: &str| serde_json::from_value::<u32>(r[key].clone()).map_err(|_| INVALID);
        let turn = Turn {
            ordinal: i as u32 + 1,
            terminal: serde_json::from_value(r["stop"].clone()).map_err(|_| INVALID)?,
            prompt: count("prompt_tokens")?,
            cached: count("cached")?,
            generated: count("generated")?,
            elapsed_us,
            timing,
            verification,
        };
        turn.validate(turn.ordinal, header.drafted)?;
        line(&mut data, &turn)?;
    }
    let end = End {
        complete: n,
        sha256: digest(&data),
    };
    line(&mut data, &end)?;
    let mut file = std::fs::File::create_new(path).map_err(|_| "cannot create capture file")?;
    file.write_all(&data).map_err(|_| "capture write failed")?;
    println!("Captured {n} turns · controls {}", header.controls.digest());
    Ok(())
}
