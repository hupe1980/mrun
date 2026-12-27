//! Lanes are exact: on every tiny fixture, on the CPU and on Metal, greedy
//! and seeded, a batched decode step of 2–4 lanes at different depths gives every lane the
//! log-probabilities and tokens it gets decoding alone, bit for bit, pipelined steps included;
//! and a prefill chunk run a layer at a time between another lane's decode steps leaves the
//! state a whole chunk leaves.

#![cfg(feature = "engine")]

mod common;

use common::{Device, Reference, assert_bitwise, load, logprobs, on_each_device, prefill};
use mrun_engine::budget::position_bound_reserve;
use mrun_engine::{
    CancelToken, ChunkProgress, Engine, EngineError, FailPoint, NuvecEngine, Pick, Sampling,
};

const FAMILIES: [&str; 4] = [
    "tiny_qwen3_moe",
    "tiny_qwen3_5",
    "tiny_qwen3_5_moe",
    "tiny_qwen3_5_moe_hf",
];
const STEPS: usize = 10;
const LIMIT: u32 = 96;

fn seeded() -> Sampling {
    Sampling {
        temperature: 0.9,
        top_p: 0.95,
        repetition_penalty: 1.3,
        seed: Some(11),
        ..Sampling::GREEDY
    }
}

/// Lane `b`'s prompt: the fixture's body cut shorter per lane (different depths), and its last
/// token.
fn prompt(name: &str, b: usize) -> (Vec<u32>, u32) {
    let r = Reference::read(name);
    let body = r.body();
    let cut = body.len().saturating_sub(3 * b).max(1);
    (
        body[..cut].to_vec(),
        body.get(cut).copied().unwrap_or(r.last()),
    )
}

/// Decoding alone: each step's log-probabilities and the sampled tokens.
fn solo(name: &str, device: Device, b: usize, sampling: &Sampling) -> (Vec<Vec<f32>>, Vec<u32>) {
    let mut engine = load(name, device);
    engine.set_limit(LIMIT).unwrap();
    let (body, mut token) = prompt(name, b);
    prefill(&mut engine, &body, &[]);
    let (mut rows, mut tokens) = (Vec::new(), Vec::new());
    for _ in 0..STEPS {
        let step = engine.forward(token).unwrap();
        rows.push(logprobs(&mut engine, &step));
        token = engine.sample(step, sampling, None).unwrap();
        tokens.push(token);
    }
    (rows, tokens)
}

fn lanes_engine(name: &str, device: Device, lanes: usize) -> NuvecEngine {
    let mut engine = load(name, device);
    engine.force_lanes(lanes);
    assert_eq!(engine.lanes(), lanes);
    engine
}

fn batched_rows_are_solo_rows(device: Device) {
    for name in FAMILIES {
        for sampling in [Sampling::GREEDY, seeded()] {
            let solos: Vec<_> = (0..4).map(|b| solo(name, device, b, &sampling)).collect();
            for width in 2..=4 {
                let what = |b: usize, i: usize| {
                    format!("{name} {device:?} {sampling:?}: {width} lanes, lane {b}, step {i}")
                };
                let mut engine = lanes_engine(name, device, width);
                let mut last = Vec::new();
                for b in 0..width {
                    engine.select(b);
                    engine.set_limit(LIMIT).unwrap();
                    let (body, token) = prompt(name, b);
                    prefill(&mut engine, &body, &[]);
                    last.push(token);
                }
                engine.select(0);
                for i in 0..STEPS {
                    let rows: Vec<(usize, u32)> = (0..width).map(|b| (b, last[b])).collect();
                    let steps = engine.forward_lanes(&rows).unwrap();
                    for (b, step) in steps.iter().enumerate() {
                        engine.select(b);
                        assert_bitwise(&logprobs(&mut engine, step), &solos[b].0[i], &what(b, i));
                    }
                    let picks = steps
                        .into_iter()
                        .enumerate()
                        .map(|(lane, step)| Pick {
                            lane,
                            step,
                            sampling: &sampling,
                            mask: None,
                        })
                        .collect();
                    for (b, token) in engine.sample_lanes(picks).into_iter().enumerate() {
                        let token = token.unwrap();
                        assert_eq!(token, solos[b].1[i], "{}", what(b, i));
                        last[b] = token;
                    }
                }
            }
        }
    }
}

fn an_interleaved_chunk_is_a_whole_chunk(device: Device) {
    for name in FAMILIES {
        let sampling = Sampling::GREEDY;
        let (rows0, tokens0) = solo(name, device, 0, &sampling);
        let (rows1, _) = solo(name, device, 1, &sampling);
        let (rows2, _) = solo(name, device, 2, &sampling);
        let mut engine = lanes_engine(name, device, 3);
        let (body0, mut token0) = prompt(name, 0);
        engine.set_limit(LIMIT).unwrap();
        prefill(&mut engine, &body0, &[]);
        // Lane 0 decodes between layers; lane 1 starts its chunk, lane 2 takes over after one
        // layer and finishes first, then lane 1 resumes where it paused.
        let mut i = 0;
        let mut decode = |engine: &mut NuvecEngine| {
            if i >= STEPS {
                return;
            }
            let step = engine.forward_lanes(&[(0, token0)]).unwrap().remove(0);
            engine.select(0);
            assert_bitwise(
                &logprobs(engine, &step),
                &rows0[i],
                &format!("{name} {device:?}: lane 0, step {i}"),
            );
            token0 = engine.sample(step, &sampling, None).unwrap();
            assert_eq!(token0, tokens0[i]);
            i += 1;
        };
        let (body1, token1) = prompt(name, 1);
        let (body2, token2) = prompt(name, 2);
        let mut run = |engine: &mut NuvecEngine, lane: usize, layers: usize| loop {
            engine.select(lane);
            let progress = engine.advance_chunk(1, &CancelToken::new()).unwrap();
            decode(engine);
            if progress == ChunkProgress::Done {
                return true;
            }
            if layers == 1 {
                return false;
            }
        };
        engine.select(1);
        engine.set_limit(LIMIT).unwrap();
        engine.begin_chunk(&body1).unwrap();
        assert!(!run(&mut engine, 1, 1), "lane 1 paused after a layer");
        engine.select(2);
        engine.set_limit(LIMIT).unwrap();
        engine.begin_chunk(&body2).unwrap();
        assert!(run(&mut engine, 2, usize::MAX));
        assert!(run(&mut engine, 1, usize::MAX));
        for (lane, token, rows) in [(1, token1, &rows1), (2, token2, &rows2)] {
            engine.select(lane);
            let step = engine.forward(token).unwrap();
            assert_bitwise(
                &logprobs(&mut engine, &step),
                &rows[0],
                &format!("{name} {device:?}: lane {lane} after interleaved chunks"),
            );
        }
        // A cancelled interleaved chunk leaves the lane as it was.
        engine.select(1);
        let before = engine.len();
        engine.begin_chunk(&[1, 2, 3]).unwrap();
        let cancel = CancelToken::new();
        engine.advance_chunk(1, &cancel).unwrap();
        cancel.cancel();
        assert_eq!(
            engine.advance_chunk(usize::MAX, &cancel).unwrap(),
            ChunkProgress::Cancelled
        );
        assert_eq!(engine.len(), before);
    }
}

/// A batched step whose second row needs memory steps no row: the first one's pending step is
/// still there, so the retry (with the memory found) feeds every token once.
fn a_row_without_memory_steps_no_row(device: Device) {
    for name in FAMILIES {
        let sampling = Sampling::GREEDY;
        let solos: Vec<_> = (0..2).map(|b| solo(name, device, b, &sampling)).collect();
        let mut engine = lanes_engine(name, device, 3);
        let mut last = Vec::new();
        for b in 0..3 {
            engine.select(b);
            let (body, token) = prompt(name, b);
            // Lane 1 has room for two steps, then grows.
            let room = body.len() as u32 + 2;
            engine.set_limit(if b == 1 { room } else { LIMIT }).unwrap();
            prefill(&mut engine, &body, &[]);
            engine.set_limit(LIMIT).unwrap();
            last.push(token);
        }
        // Lane 2 holds the memory lane 1's growth needs.
        let kv = engine.info().kv_bytes_per_token;
        let reserve = position_bound_reserve(engine.info().recurrent_bytes, 1);
        let held = (engine.allocated() - reserve).div_ceil(kv);
        engine.cap_state_tokens(held);
        let mut failed = 0;
        for i in 0..STEPS {
            let rows = [(0, last[0]), (1, last[1])];
            let steps = match engine.forward_lanes(&rows) {
                Ok(steps) => steps,
                Err((row, error)) => {
                    assert_eq!(row, 1, "{name}: {error}");
                    assert!(matches!(error, EngineError::NeedsMemory { .. }), "{error}");
                    failed += 1;
                    engine.select(2);
                    engine.reset();
                    engine.forward_lanes(&rows).unwrap()
                }
            };
            for (b, step) in steps.iter().enumerate() {
                engine.select(b);
                let what = format!("{name} {device:?}: lane {b}, step {i}");
                assert_eq!(
                    engine.len() as usize,
                    prompt(name, b).0.len() + i + 1,
                    "{what}"
                );
                assert_bitwise(&logprobs(&mut engine, step), &solos[b].0[i], &what);
            }
            let picks = steps
                .into_iter()
                .enumerate()
                .map(|(lane, step)| Pick {
                    lane,
                    step,
                    sampling: &sampling,
                    mask: None,
                })
                .collect();
            for (b, token) in engine.sample_lanes(picks).into_iter().enumerate() {
                last[b] = token.unwrap();
                assert_eq!(
                    last[b], solos[b].1[i],
                    "{name} {device:?}: lane {b}, step {i}"
                );
            }
        }
        assert_eq!(failed, 1, "{name}: lane 1 had to grow once");
    }
}

#[test]
fn a_failed_batched_step_is_retried_without_feeding_a_token_twice() {
    on_each_device(a_row_without_memory_steps_no_row);
}

#[test]
fn a_batched_step_gives_every_lane_its_solo_rows() {
    on_each_device(batched_rows_are_solo_rows);
}

#[test]
fn a_chunk_between_other_lanes_steps_is_a_whole_chunk() {
    on_each_device(an_interleaved_chunk_is_a_whole_chunk);
}

#[test]
fn a_lane_count_that_does_not_fit_is_refused_with_its_numbers() {
    use mrun_engine::budget::{DeviceMemory, GIB};
    use mrun_engine::{LoadOptions, NuvecLoadError};
    let load = |lanes| {
        NuvecEngine::load(
            &common::fixture("tiny_qwen3_5_moe"),
            LoadOptions {
                identity: "tiny".into(),
                backend: mrun_engine::tensor::Backend::Cpu,
                fallback_device: Some(DeviceMemory {
                    physical: 16 * GIB,
                    recommended_working_set: 16 * GIB,
                    available: None,
                    source: mrun_engine::budget::MemorySource::Metal,
                }),
                lanes,
                ..LoadOptions::default()
            },
        )
    };
    // The fixture holds 4,096 positions: one lane, automatic or asked for.
    assert_eq!(load(None).unwrap().lanes(), 1);
    assert_eq!(load(Some(1)).unwrap().lanes(), 1);
    match load(Some(2)) {
        Err(
            error @ NuvecLoadError::Lanes {
                requested: 2,
                capacity,
                fits: 1,
            },
        ) => {
            let message = error.to_string();
            assert!(message.contains("2 lanes need 65536 tokens"), "{message}");
            assert!(message.contains(&capacity.to_string()), "{message}");
            assert!(message.ends_with("; 1 lane fits"), "{message}");
        }
        other => panic!("{:?}", other.map(|e| e.lanes())),
    }
}

/// Random rounds over three lanes: any subset steps, in any order; a step may fail (after it was
/// built, or for want of room) and is retried; a request may be cancelled and its lane restarted.
/// Every lane still gets the rows and tokens it gets alone.
fn random_interleavings_are_solo_runs(device: Device) {
    const LANES: usize = 3;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 32) % n
    };
    for name in FAMILIES {
        let sampling = Sampling::GREEDY;
        let solos: Vec<_> = (0..LANES)
            .map(|b| solo(name, device, b, &sampling))
            .collect();
        let mut engine = lanes_engine(name, device, LANES);
        let mut last = [0; LANES];
        // Steps done; a lane that is due starts (again) from its prompt.
        let mut done = [STEPS; LANES];
        let mut short = [false; LANES];
        let (mut failed, mut full, mut cancelled) = (0, 0, 0);
        for round in 0..60 {
            for b in 0..LANES {
                let cancel = done[b] < STEPS && random(12) == 0;
                if done[b] == STEPS || cancel {
                    cancelled += u32::from(cancel);
                    engine.select(b);
                    engine.reset();
                    let (body, token) = prompt(name, b);
                    // Without room a sample computes no next row, and the step after it fails.
                    short[b] = random(2) == 0;
                    let room = body.len() as u32 + random(STEPS as u64) as u32;
                    let limit = if short[b] { room } else { LIMIT };
                    engine.set_limit(limit).unwrap();
                    prefill(&mut engine, &body, &[]);
                    (last[b], done[b]) = (token, 0);
                }
            }
            let mut order = [0, 1, 2];
            order.swap(0, random(3) as usize);
            order.swap(1, 1 + random(2) as usize);
            let rows: Vec<(usize, u32)> = order[..1 + random(3) as usize]
                .iter()
                .map(|&b| (b, last[b]))
                .collect();
            let what = |b: usize| format!("{name} {device:?}: round {round}, lane {b}");
            if random(3) == 0 {
                engine.fail_next(FailPoint::Forward);
            }
            let steps = loop {
                match engine.forward_lanes(&rows) {
                    Ok(steps) => break steps,
                    Err((row, EngineError::ReservationExceeded { .. })) => {
                        full += 1;
                        assert!(short[rows[row].0], "{}", what(rows[row].0));
                        engine.select(rows[row].0);
                        engine.set_limit(LIMIT).unwrap();
                        short[rows[row].0] = false;
                    }
                    Err((_, EngineError::Backend(_))) => failed += 1,
                    Err((_, error)) => panic!("{error}"),
                }
            };
            let mut picks = Vec::new();
            for (&(b, _), step) in rows.iter().zip(steps) {
                engine.select(b);
                let depth = prompt(name, b).0.len() + done[b] + 1;
                assert_eq!(engine.len() as usize, depth, "{}", what(b));
                assert_bitwise(
                    &logprobs(&mut engine, &step),
                    &solos[b].0[done[b]],
                    &what(b),
                );
                picks.push(Pick {
                    lane: b,
                    step,
                    sampling: &sampling,
                    mask: None,
                });
            }
            for (&(b, _), token) in rows.iter().zip(engine.sample_lanes(picks)) {
                last[b] = token.unwrap();
                assert_eq!(last[b], solos[b].1[done[b]], "{}", what(b));
                done[b] += 1;
            }
        }
        assert!(
            failed > 0 && full > 0 && cancelled > 0,
            "{name}: {failed} failed, {full} full, {cancelled} cancelled"
        );
    }
}

#[test]
fn random_interleavings_give_every_lane_its_solo_run() {
    on_each_device(random_interleavings_are_solo_runs);
}
