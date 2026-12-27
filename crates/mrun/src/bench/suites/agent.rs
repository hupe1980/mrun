//! Agent trace replay.
//!
//! **Timing pass**: the recorded requests are sent in order, unchanged except for the output
//! limit (`reply_tokens`, ignore-EOS where supported) and streaming, once per repetition after a
//! cache reset. The history in every request is the *recorded* conversation, including the
//! recorded replies, not the system's own: every system sees byte-identical prompts, and reuse
//! is measured up to the start of the previous reply, equally for all. A repetition is one
//! session; session time = Σ (TTFT + fixed-length decode).
//!
//! **Own replies** (`--replies own`): the reply a server just gave stands in its next
//! prompt where the recorded one stood, as with a live agent ([`History`]). Turns stop naturally,
//! because a reply stretched to a recorded length would fill the history with noise, so these
//! cells measure time to first token and no session time. Every session is followed by its own
//! canary requests, because its prompts are its own.
//!
//! **Concurrent class**: auxiliary requests recorded with an offset after a main
//! request are sent at that offset beside it, in parallel; the cell reports main-turn and
//! auxiliary TTFT separately. Traces without offsets replay sequentially.
//!
//! **Natural-stop pass**: one more replay after a reset with the client's own output limit and
//! no ignore-EOS, the canary at the start of every prompt. Quality signals (malformed tool calls,
//! empty replies at end-of-sequence) come from this pass only: forced-length decoding makes a
//! model run past where it would stop and invalidates them. For mrun it also measures the
//! splice hit rate per client from `/mrun/status` `cache.spliced_tokens_total`.
//!
//! **Validity**: a session with any failed turn (an error, no content), a turn that
//! ended early (more than 10 % short of the forced length) or a truncated turn (the
//! canary check against the natural-stop pass) is excluded as a whole and listed in
//! `incomplete` with the reason; skipping a turn would make the session look faster. The cell's
//! samples, turns and session times come from complete sessions only.

use crate::api::model::ApiKind;
use crate::bench::canary::{self, Check, Count};
use crate::bench::driver::{self, Finish, IgnoreEos, Outcome};
use crate::bench::machine;
use crate::bench::result::{
    Cell, CellStatus, Failure, OwnReplies, Quality, Replies, SessionTime, SpliceRate, Turn,
    TurnClass, TurnKind,
};
use crate::bench::stats;
use crate::bench::suites::{Ctx, not_run};
use crate::bench::systems::System;
use crate::bench::trace::{TraceRecord, holds_earlier_reply, parse_api};
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

/// `new` for a conversation's first request, `repeated` when the previous request was from the
/// same conversation, `branching` otherwise (data model).
pub fn kinds(records: &[TraceRecord]) -> Vec<TurnKind> {
    let mut seen = std::collections::HashSet::new();
    let mut previous: Option<&str> = None;
    records
        .iter()
        .map(|r| {
            let kind = if seen.insert(r.conversation.as_str()) {
                TurnKind::New
            } else if previous == Some(r.conversation.as_str()) {
                TurnKind::Repeated
            } else {
                TurnKind::Branching
            };
            previous = Some(&r.conversation);
            kind
        })
        .collect()
}

/// The replay groups: a main request with the auxiliary requests recorded at an offset after
/// it (sent beside it), or a single request. Indices into the records, in order.
pub fn groups(records: &[TraceRecord]) -> Vec<Vec<usize>> {
    let mut out: Vec<Vec<usize>> = Vec::new();
    for (i, record) in records.iter().enumerate() {
        let joins = record.class == TurnClass::Auxiliary
            && record.replay_delay().is_some()
            && out
                .last()
                .and_then(|group| group.first())
                .is_some_and(|&first| records[first].class == TurnClass::Main);
        match out.last_mut() {
            Some(group) if joins => group.push(i),
            _ => out.push(vec![i]),
        }
    }
    out
}

/// One conversation replayed with the server's own replies.
#[derive(Debug, Default)]
struct History {
    /// The latest recorded history, without cache markers (clients move them every turn).
    recorded: Vec<Value>,
    /// What replaces a recorded item, by position: the own reply, or nothing for the rest of the
    /// recorded one.
    replaced: BTreeMap<usize, Vec<Value>>,
    /// Recorded call ids → the server's.
    ids: HashMap<String, String>,
    /// The server's latest reply, until the next turn places it.
    reply: Vec<Value>,
}

impl History {
    /// The next request of the conversation: `body` with the server's own replies. The recorded
    /// reply stays, counted as forced, when the server's calls other tools (the recorded results
    /// would not answer it) or the client rewrote the history.
    fn next(&mut self, api: ApiKind, body: &Value, count: &mut OwnReplies) -> Value {
        let key = match api {
            ApiKind::Responses => "input",
            _ => "messages",
        };
        let Some(items) = body[key].as_array() else {
            return body.clone();
        };
        let plain: Vec<Value> = items.iter().map(without_cache_marker).collect();
        let first = self.recorded.is_empty();
        if !plain.starts_with(&self.recorded) {
            *self = Self::default();
        }
        let is_reply = |item: &Value| {
            item["role"] == "assistant"
                || matches!(item["type"].as_str(), Some("function_call" | "reasoning"))
        };
        let new = self.recorded.len()..plain.len();
        let places: Vec<usize> = new.filter(|&i| is_reply(&plain[i])).collect();
        let own = std::mem::take(&mut self.reply);
        if let (false, Some(&start), Some(&end)) = (first, places.first(), places.last()) {
            let theirs = calls(api, &plain[start..=end]);
            let ours = calls(api, &own);
            let same = theirs.len() == ours.len()
                && theirs
                    .iter()
                    .zip(&ours)
                    .all(|(a, b)| a.1 == b.1 && !b.0.is_empty());
            // One reply is one run of items; more hold a turn the recording lacks.
            if !own.is_empty() && same && end - start + 1 == places.len() {
                count.carried += 1;
                let ids = theirs.into_iter().zip(ours);
                self.ids.extend(ids.map(|(a, b)| (a.0, b.0)));
                self.replaced.extend(places.iter().map(|&i| (i, vec![])));
                self.replaced.insert(start, own);
            } else {
                count.forced += 1;
            }
        }
        self.recorded = plain;
        let sent = items.iter().enumerate().flat_map(|(i, item)| {
            self.replaced.get(&i).cloned().unwrap_or_else(|| {
                let mut item = item.clone();
                self.map_ids(&mut item);
                vec![item]
            })
        });
        let mut body = body.clone();
        body[key] = sent.collect();
        body
    }

    /// Points a tool result at the id the server gave its call.
    fn map_ids(&self, item: &mut Value) {
        for key in ["tool_call_id", "call_id", "tool_use_id"] {
            if let Some(id) = item.get_mut(key)
                && let Some(own) = id.as_str().and_then(|id| self.ids.get(id))
            {
                *id = own.as_str().into();
            }
        }
        // Messages: results are blocks of a user message.
        let blocks = item.get_mut("content").and_then(Value::as_array_mut);
        for block in blocks.into_iter().flatten() {
            self.map_ids(block);
        }
    }
}

fn without_cache_marker(item: &Value) -> Value {
    let mut item = item.clone();
    let blocks = item.get_mut("content").and_then(Value::as_array_mut);
    for block in blocks.into_iter().flatten() {
        if let Some(block) = block.as_object_mut() {
            block.remove("cache_control");
        }
    }
    item
}

/// `(id, tool)` of the calls in reply items, in order.
fn calls(api: ApiKind, items: &[Value]) -> Vec<(String, String)> {
    let pair = |id: &Value, name: &Value| {
        let text = |v: &Value| v.as_str().unwrap_or_default().to_string();
        (text(id), text(name))
    };
    let of = |item: &Value| -> Vec<(String, String)> {
        let list = |key: &str| item[key].as_array().into_iter().flatten();
        match api {
            ApiKind::Chat => list("tool_calls")
                .map(|c| pair(&c["id"], &c["function"]["name"]))
                .collect(),
            ApiKind::Messages => list("content")
                .filter(|b| b["type"] == "tool_use")
                .map(|b| pair(&b["id"], &b["name"]))
                .collect(),
            ApiKind::Responses if item["type"] == "function_call" => {
                vec![pair(&item["call_id"], &item["name"])]
            }
            ApiKind::Responses => Vec::new(),
        }
    };
    items.iter().flat_map(of).collect()
}

/// One timing repetition.
#[derive(Debug, Default)]
struct Session {
    turns: Vec<Turn>,
    counts: Vec<Count>,
    own: OwnReplies,
    /// Own replies: the prompts as sent, in the order of `counts`, and their counts with the
    /// canary.
    sent: Vec<Value>,
    canaried: Vec<Option<Count>>,
    /// The first invalid turn ends the session.
    error: Option<String>,
    ms: f64,
    short: u32,
}

/// The natural-stop pass: quality counts, each turn's count with the canary and, for mrun,
/// the splice hit rate per client.
async fn natural_pass(
    ctx: &mut Ctx,
    system: &System,
    api: ApiKind,
    records: &[TraceRecord],
) -> (Quality, Vec<Option<Count>>, Option<Vec<SpliceRate>>) {
    ctx.reset(system, 0).await;
    let mut quality = Quality {
        complete: true,
        ..Quality::default()
    };
    let mut splices: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    let mut counts = Vec::with_capacity(records.len());
    for (i, record) in records.iter().enumerate() {
        let canaried = canary::insert(api, &record.body, &ctx.canary);
        let body = canaried.as_ref().unwrap_or(&record.body);
        let request = driver::prepare_natural(api, body, Some(&system.model));
        let eligible = system.is_mrun() && holds_earlier_reply(api, &record.body);
        let before = if eligible {
            spliced_total(ctx, system).await
        } else {
            None
        };
        let outcome = driver::send(
            &ctx.client,
            &system.url,
            api,
            &request,
            IgnoreEos::None,
            None,
        )
        .await;
        match outcome {
            Ok(out) => {
                if eligible {
                    let after = spliced_total(ctx, system).await;
                    let spliced = match (before, after) {
                        (Some(before), Some(after)) => after > before,
                        _ => out.spliced.is_some_and(|n| n > 0),
                    };
                    let entry = splices.entry(record.client.clone()).or_default();
                    entry.0 += 1;
                    entry.1 += u32::from(spliced);
                }
                quality.turns += 1;
                quality.malformed_tool_calls +=
                    driver::malformed_calls(api, &record.body, &out.tool_calls);
                quality.early_eos += u32::from(out.empty_reply());
                quality.length_capped += u32::from(out.finish == Finish::Length);
                counts.push(canaried.is_some().then(|| canary::of(&out)));
            }
            Err(error) => {
                quality.complete = false;
                quality.failures.push(Failure {
                    rep: 0,
                    error: format!("turn {}: {error}", i + 1),
                });
                counts.push(None);
            }
        }
    }
    let splice_rate = system.is_mrun().then(|| {
        splices
            .into_iter()
            .map(|(client, (eligible, spliced))| SpliceRate {
                client,
                eligible,
                spliced,
                rate: (eligible > 0).then(|| f64::from(spliced) / f64::from(eligible)),
            })
            .collect()
    });
    (quality, counts, splice_rate)
}

/// `/mrun/status` `cache.spliced_tokens_total`, when the server reports it.
async fn spliced_total(ctx: &Ctx, system: &System) -> Option<u64> {
    let response = ctx
        .client
        .get(format!("{}/mrun/status", system.url))
        .timeout(Duration::from_secs(5))
        .send()
        .await
        .ok()?;
    let status: serde_json::Value = response.json().await.ok()?;
    status["cache"]["spliced_tokens_total"].as_u64()
}

/// The counts of `bodies` with the canary at the start, one output token each (own replies: the
/// natural-stop pass sends other prompts).
async fn canary_counts(
    ctx: &Ctx,
    system: &System,
    api: ApiKind,
    bodies: &[Value],
) -> Vec<Option<Count>> {
    let mut counts = Vec::with_capacity(bodies.len());
    for body in bodies {
        let mut count = None;
        if let Some(body) = canary::insert(api, body, &ctx.canary) {
            let eos = IgnoreEos::None;
            let request = driver::prepare(api, &body, Some(&system.model), 1, eos);
            let sent = driver::send(&ctx.client, &system.url, api, &request, eos, None).await;
            count = sent.ok().map(|out| canary::of(&out));
        }
        counts.push(count);
    }
    counts
}

/// Sends one timed request, `delay` after the group started: `body` at the recorded reply length,
/// or to its natural stop with own replies.
async fn timed(
    ctx: &Ctx,
    system: &System,
    api: ApiKind,
    body: &Value,
    reply_tokens: u32,
    delay: Duration,
) -> Result<Outcome, String> {
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
    let model = Some(system.model.as_str());
    let (request, eos) = match ctx.replies {
        Replies::Recorded => {
            let eos = system.ignore_eos();
            (driver::prepare(api, body, model, reply_tokens, eos), eos)
        }
        Replies::Own => (driver::prepare_natural(api, body, model), IgnoreEos::None),
    };
    driver::send(&ctx.client, &system.url, api, &request, eos, None).await
}

/// One timing repetition over every group; returns the session and whether a group ran
/// concurrently.
async fn session(
    ctx: &Ctx,
    system: &System,
    api: ApiKind,
    records: &[TraceRecord],
    kinds: &[TurnKind],
    rep: u32,
) -> (Session, bool) {
    let mut session = Session::default();
    let mut concurrent = false;
    let own = ctx.replies == Replies::Own;
    let mut histories: HashMap<&str, History> = HashMap::new();
    for group in groups(records) {
        concurrent |= group.len() > 1;
        let bodies: Vec<Cow<Value>> = group
            .iter()
            .map(|&i| {
                let record = &records[i];
                if !own {
                    return Cow::Borrowed(&record.body);
                }
                let history = histories.entry(&record.conversation).or_default();
                Cow::Owned(history.next(api, &record.body, &mut session.own))
            })
            .collect();
        let sends = group.iter().zip(&bodies).map(|(&i, body)| {
            let record = &records[i];
            let delay = if i == group[0] {
                Duration::ZERO
            } else {
                record.replay_delay().unwrap_or_default()
            };
            timed(ctx, system, api, body, record.reply_tokens, delay)
        });
        let outcomes = futures_util::future::join_all(sends).await;
        let mut group_ms: f64 = 0.0;
        for ((&i, body), outcome) in group.iter().zip(bodies).zip(outcomes) {
            let record = &records[i];
            let mut out = match outcome {
                Ok(out) => out,
                Err(error) => {
                    session.error = Some(format!("turn {}: {error}", i + 1));
                    return (session, concurrent);
                }
            };
            let Some(ttft) = out.ttft_ms else {
                session.error = Some(format!("turn {}: no content", i + 1));
                return (session, concurrent);
            };
            if own {
                if out.finish == Finish::Unknown {
                    session.error = Some(format!("turn {}: the reply was cut off", i + 1));
                    return (session, concurrent);
                }
                if let Some(history) = histories.get_mut(record.conversation.as_str()) {
                    history.reply = std::mem::take(&mut out.reply);
                }
                session.sent.push(body.into_owned());
            } else if out.ended_early(record.reply_tokens) {
                session.error = Some(format!(
                    "turn {} ended early ({} of {} tokens)",
                    i + 1,
                    out.output_tokens(),
                    record.reply_tokens
                ));
                return (session, concurrent);
            }
            session.short += u32::from(!own && out.stopped_short(record.reply_tokens));
            let offset = (i != group[0]).then(|| record.offset_ms.unwrap_or(0.0));
            // A concurrent group takes as long as its longest request (from the group start).
            group_ms = group_ms.max(offset.unwrap_or(0.0) + out.total_ms().unwrap_or(ttft));
            session.counts.push(canary::of(&out));
            session.turns.push(Turn {
                n: i as u32 + 1,
                conversation: record.conversation.clone(),
                kind: kinds[i],
                ttft_ms: ttft,
                tfut_ms: out.tfut_ms.unwrap_or(ttft),
                input: out.prompt_tokens.unwrap_or(0),
                cached: out.cached_tokens.unwrap_or(0),
                output: out.output_tokens(),
                cause: out.cause,
                message_index: out.message_index,
                message_role: out.message_role,
                gap: out.gap,
                unreused: out.unreused,
                rep: Some(rep),
                class: record.class,
                offset_ms: offset,
            });
        }
        session.ms += group_ms;
    }
    (session, concurrent)
}

pub async fn run(
    ctx: &mut Ctx,
    system: &System,
    name: &str,
    records: &[TraceRecord],
    reps: u32,
) -> Cell {
    let cell_name = format!("agent/{name}");
    let api = records
        .first()
        .and_then(|r| parse_api(&r.api))
        .unwrap_or(ApiKind::Chat);
    let unsupported = if !system.runs("agent") {
        Some("the profile runs synthetic cells only")
    } else if !system.apis.contains(&api) {
        Some("the system lacks this API")
    } else {
        None
    };
    if let Some(reason) = unsupported {
        let mut cell = not_run(&system.name, &cell_name, api.as_str(), "ms", reason);
        cell.status = CellStatus::NotApplicable;
        return cell;
    }
    let kinds = kinds(records);
    let own = ctx.replies == Replies::Own;
    let mut own_replies = OwnReplies::default();
    let mut cell = Cell {
        system: system.name.clone(),
        cell: cell_name,
        api: api.as_str().into(),
        unit: "ms".into(),
        thermal_start: machine::thermal(),
        ..Cell::default()
    };
    let mut sessions = Vec::new();
    let mut concurrent = false;
    for rep in 1..=reps {
        ctx.reset(system, rep).await;
        let (mut one, parallel) = session(ctx, system, api, records, &kinds, rep).await;
        concurrent |= parallel;
        if own && one.error.is_none() {
            one.canaried = canary_counts(ctx, system, api, &one.sent).await;
            one.sent.clear();
        }
        sessions.push(one);
    }
    let measured = ctx.canary(system, api).await;
    let (quality, canaried, splice_rate) = natural_pass(ctx, system, api, records).await;
    cell.thermal_end = machine::thermal();

    let mut verified = 0;
    let mut complete = 0;
    let mut times = Vec::new();
    let mut turns = Vec::new();
    for (rep, session) in (1..).zip(sessions) {
        if let Some(error) = session.error {
            cell.failures.push(Failure {
                rep,
                error: error.clone(),
            });
            cell.incomplete.push(Failure { rep, error });
            continue;
        }
        let mut truncated = None;
        let mut session_verified = 0;
        let canaried = if own { &session.canaried } else { &canaried };
        for (i, plain) in session.counts.iter().enumerate() {
            let check = match canaried.get(i).copied().flatten() {
                Some(with) => measured.check(with, *plain),
                None => Check::Unverified("no canary count".into()),
            };
            session_verified += u32::from(check == Check::Complete);
            if let Some(reason) = check.reason(i + 1) {
                truncated = Some(reason);
                break;
            }
        }
        if let Some(reason) = truncated {
            cell.failures.push(Failure {
                rep,
                error: reason.clone(),
            });
            cell.incomplete.push(Failure { rep, error: reason });
            continue;
        }
        verified += session_verified;
        cell.short_replies += session.short;
        own_replies.carried += session.own.carried;
        own_replies.forced += session.own.forced;
        complete += 1;
        if !own {
            times.push(session.ms / 1000.0);
            cell.session_times.push(SessionTime {
                rep,
                s: session.ms / 1000.0,
            });
        }
        cell.samples.extend(session.turns.iter().map(|t| t.ttft_ms));
        turns.extend(session.turns);
    }
    let checked = turns.len() as u32;
    cell.truncation_check = Some(match &measured.unverified {
        Some(reason) => format!("unverified: {reason}"),
        None if verified < checked => format!(
            "canary ({} of {checked} turns unverified)",
            checked - verified
        ),
        None => "canary".into(),
    });
    if concurrent {
        let median_of = |class: TurnClass| {
            let ttfts: Vec<f64> = turns
                .iter()
                .filter(|t| t.class == class)
                .map(|t| t.ttft_ms)
                .collect();
            stats::median(&ttfts)
        };
        cell.main_ttft = median_of(TurnClass::Main);
        cell.aux_ttft = median_of(TurnClass::Auxiliary);
    }
    cell.class = Some(
        if concurrent {
            "concurrent"
        } else {
            "sequential"
        }
        .into(),
    );
    cell.complete_sessions = Some(complete);
    cell.own_replies = own.then_some(own_replies);
    cell.session_s = stats::median(&times);
    cell.turns = Some(turns);
    cell.quality = Some(quality);
    cell.splice_hit_rate = splice_rate;
    if cell.samples.is_empty() {
        cell.status = CellStatus::Failed;
    }
    cell.summarize();
    cell
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn record(conversation: &str) -> TraceRecord {
        TraceRecord {
            api: "chat".into(),
            conversation: conversation.into(),
            body: json!({}),
            reply_tokens: 8,
            ..TraceRecord::default()
        }
    }

    /// Messages and Responses in their own shapes; cache markers move, and a rewritten history
    /// falls back to the recording.
    #[test]
    fn own_replies_replace_the_recorded_ones_in_every_shape() {
        let mut count = OwnReplies::default();
        let mut history = History::default();
        let user = |marked: bool| {
            let mut block = json!({"type": "text", "text": "fix it"});
            if marked {
                block["cache_control"] = json!({"type": "ephemeral"});
            }
            json!({"role": "user", "content": [block]})
        };
        let call = |id: &str, path: &str| {
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": id,
                "name": "read", "input": {"path": path}}]})
        };
        let result = |id: &str| {
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": id,
                "content": "ok"}]})
        };
        let body = |messages: Value| json!({"messages": messages, "max_tokens": 9});
        let first = body(json!([user(true)]));
        assert_eq!(history.next(ApiKind::Messages, &first, &mut count), first);
        history.reply = vec![call("own", "b")];
        let next = body(json!([user(false), call("rec", "a"), result("rec")]));
        assert_eq!(
            history.next(ApiKind::Messages, &next, &mut count),
            body(json!([user(false), call("own", "b"), result("own")]))
        );
        assert_eq!((count.carried, count.forced), (1, 0));
        // The client rewrote the start: the recorded reply stays.
        history.reply = vec![call("own2", "b")];
        let rewritten = body(json!([result("x"), call("rec", "a"), result("rec")]));
        assert_eq!(
            history.next(ApiKind::Messages, &rewritten, &mut count),
            rewritten
        );
        assert_eq!((count.carried, count.forced), (1, 1));

        let mut history = History::default();
        let user = json!({"role": "user", "content": "fix it"});
        let text = |t: &str| json!({"type": "message", "role": "assistant", "content": t});
        let call = |id: &str| json!({"type": "function_call", "call_id": id, "name": "read"});
        let output = |id: &str| json!({"type": "function_call_output", "call_id": id});
        let reasoning = json!({"type": "reasoning", "summary": []});
        history.next(ApiKind::Responses, &json!({"input": [user]}), &mut count);
        history.reply = vec![reasoning.clone(), call("own")];
        let next = json!({"input": [user, text("hm"), call("rec"), output("rec")]});
        assert_eq!(
            history.next(ApiKind::Responses, &next, &mut count),
            json!({"input": [user, reasoning, call("own"), output("own")]})
        );
    }

    /// A server that answers like the recording gets every bundled trace unchanged, with no reply
    /// forced.
    #[test]
    fn the_bundled_traces_replay_with_own_replies() {
        for name in ["codex", "opencode", "concurrent"] {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/traces");
            let path = std::path::Path::new(dir).join(format!("{name}.jsonl"));
            let records = crate::bench::trace::load(&path).unwrap();
            let mut count = OwnReplies::default();
            let mut histories: HashMap<&str, History> = HashMap::new();
            for (i, r) in records.iter().enumerate() {
                let api = parse_api(&r.api).unwrap();
                let items = |r: &TraceRecord| match api {
                    ApiKind::Responses => r.body["input"].as_array().cloned().unwrap(),
                    _ => r.body["messages"].as_array().cloned().unwrap(),
                };
                let history = histories.entry(&r.conversation).or_default();
                assert_eq!(history.next(api, &r.body, &mut count), r.body);
                let next = records[i + 1..]
                    .iter()
                    .find(|n| n.conversation == r.conversation);
                history.reply = next.map_or_else(Vec::new, |n| {
                    let new = items(n).into_iter().skip(items(r).len());
                    new.take_while(|m| m["role"] == "assistant" || m["type"] == "function_call")
                        .collect()
                });
            }
            assert!(count.carried > 0, "{name}");
            assert_eq!(count.forced, 0, "{name}");
        }
    }

    #[test]
    fn turn_kinds() {
        let r: Vec<_> = ["a", "a", "b", "a", "b"].into_iter().map(record).collect();
        use TurnKind::*;
        assert_eq!(kinds(&r), vec![New, Repeated, New, Branching, Branching]);
    }

    #[test]
    fn the_generated_trace_runs_three_helpers_beside_the_main_conversation() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/bench/traces/concurrent.jsonl");
        let records = crate::bench::trace::load(std::path::Path::new(path)).unwrap();
        assert!(crate::bench::trace::secrets(&records).is_empty());
        let sizes: Vec<usize> = groups(&records).iter().map(Vec::len).collect();
        assert_eq!(sizes, [1, 1, 4, 4, 4, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn auxiliary_requests_with_an_offset_join_the_main_turn_before_them() {
        let aux = |offset: Option<f64>| TraceRecord {
            class: TurnClass::Auxiliary,
            offset_ms: offset,
            ..record("t")
        };
        let r = vec![
            record("a"),
            aux(Some(100.0)),
            aux(Some(300.0)),
            record("a"),
            aux(None),
            aux(Some(5.0)),
        ];
        // An auxiliary request without an offset replays alone, as does one after it.
        assert_eq!(groups(&r), vec![vec![0, 1, 2], vec![3], vec![4], vec![5]]);
        assert_eq!(groups(&[record("a"), record("a")]), vec![vec![0], vec![1]]);
    }
}
