//! Speculative decoding is exact on real models (006 SC-001): a copy-heavy request decodes the
//! same tokens with speculation off and on, greedy and seeded, through the runtime's loop on
//! the GPU, and speculation drafts and keeps tokens on the way.
//!
//! Ignored by default (a few minutes on the GPU; the models must be pulled):
//! `cargo test -p mrun --test speculation_exact -- --ignored` (`MRUN_SPEC_EXACT_MODELS`,
//! comma-separated, default `qwen3.5,qwen3.6`). A pulled DFlash drafter (030) drafts as `serve`
//! would load it; `MRUN_SPEC_DRAFTER=off` measures prompt lookup alone.

#![cfg(feature = "engine")]

#[path = "common/qualification.rs"]
mod qualification;

use mrun::cache::{CacheMode, PrefixStore};
use mrun::chat::prompt::RenderedPrompt;
use mrun::runtime::generate::{Event, EventSink, FinishReason, GenerateRequest, Stats, generate};
use mrun::runtime::pressure::PressureGauge;
use mrun_engine::{Engine, Sampling};

/// Collects the output token ids.
struct Tokens(Vec<u32>);

impl EventSink for Tokens {
    fn send(&mut self, event: Event) -> bool {
        if let Event::Token { id, .. } = event {
            self.0.push(id);
        }
        true
    }
}

const SOURCE: &str = r#"fn parse(line: &str) -> Option<(String, u32)> {
    let (name, count) = line.split_once('=')?;
    let count = count.trim().parse().ok()?;
    Some((name.trim().to_string(), count))
}

fn total(lines: &[&str]) -> u32 {
    lines.iter().filter_map(|l| parse(l)).map(|(_, c)| c).sum()
}
"#;

/// A copy-heavy request: rewrite the code with one rename.
const COPY: &str =
    "Repeat this Rust code exactly, renaming `total` to `sum_counts`, and nothing else:";
/// A request that copies nothing.
const PROSE: &str =
    "Write a short story about a lighthouse keeper who finds a message in a bottle.";
/// New code (030 SC-002): nothing to copy from the prompt.
const CODE: &str = "Write a Rust function that parses an ISO 8601 date like 2026-11-16 into a \
     (year, month, day) tuple, returning None on invalid input, with unit tests.";
/// The prompt of nuvec's `scripts/bench_dflash.py` (030 SC-003: nuvec-lm 0.14.0 keeps 200 of 388
/// drafts on `qwen3.5` with this drafter).
const NUVEC: &str = "Natalia sold clips to 48 of her friends in April, and then she sold half as \
     many clips in May. How many clips did Natalia sell altogether in April and May?";

fn prompt(model: &mrun::cli::model::OpenModel, ask: &str) -> Vec<u32> {
    let body = if ask == COPY {
        format!("{ask}\n\n{SOURCE}")
    } else {
        ask.to_string()
    };
    let text = format!(
        "<|im_start|>user\n{body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
    model.tokenizer.encode(&text).unwrap()
}

/// A model loaded once (a fresh 18 GB load per run would wait for the last one's memory).
struct Loaded {
    model: mrun::cli::model::OpenModel,
    engine: mrun_engine::NuvecEngine,
    drafter_sha256: Option<String>,
}

fn load(name: &str) -> Loaded {
    let output = qualification::Output::from_env().unwrap();
    let unavailable = |missing| {
        if let Some(out) = &output {
            for task in ["copy-greedy", "copy-seeded", "code-greedy", "code-seeded"] {
                out.unavailable(task, missing).unwrap();
            }
        }
    };
    let model = mrun::cli::model::open(name).unwrap_or_else(|e| {
        unavailable(e.code == mrun::errors::Code::ModelNotFound);
        panic!("{name}: {e}");
    });
    let choice = match std::env::var("MRUN_SPEC_DRAFTER").as_deref() {
        Ok("off") => mrun::cli::serve::Speculation::Lookup,
        Ok("dflash") => mrun::cli::serve::Speculation::Dflash,
        _ => mrun::cli::serve::Speculation::Auto,
    };
    let budget = qualification::budget_limit().unwrap();
    let drafter = mrun::cli::model::drafter(&model, choice, false, budget.map(|n| n >> 30), None)
        .unwrap_or_else(|e| {
            unavailable(false);
            panic!("{name}: {e}");
        });
    let drafter_sha256 = if output.is_some() {
        drafter.as_ref().map(|dir| {
            let cache = tempfile::tempdir().unwrap();
            mrun_engine::identity::identify(dir, &cache.path().join("hashes.toml"))
                .unwrap()
                .value
        })
    } else {
        None
    };
    let factory = mrun::cli::model::engine_factory(
        &model,
        mrun::cli::model::overrides(budget, None),
        Some(1),
        false,
        drafter,
    );
    let engine = factory().unwrap_or_else(|e| {
        unavailable(false);
        panic!("{name}: {e}");
    });
    assert!(engine.max_draft() > 0, "{name}: the GPU verifies");
    eprintln!(
        "{name}: drafter {}",
        engine
            .info()
            .drafter
            .as_ref()
            .map_or("none (prompt lookup)", |d| d.name.as_str())
    );
    Loaded {
        model,
        engine,
        drafter_sha256,
    }
}

/// One request from empty state (no reuse between runs).
fn decode(
    loaded: &mut Loaded,
    ask: &str,
    sampling: Sampling,
    speculate: bool,
) -> (Vec<u32>, Stats) {
    loaded.engine.reset_all();
    let mut store = PrefixStore::new(CacheMode::Off);
    let prompt = prompt(&loaded.model, ask);
    let mut request = GenerateRequest::new(RenderedPrompt::from_tokens(prompt), 256);
    request.sampling = sampling;
    request.speculate = speculate;
    let mut tokens = Tokens(Vec::new());
    let finished = generate(
        &mut loaded.engine,
        &mut store,
        &mut loaded.model.tokenizer.stream(),
        request,
        &mut tokens,
        &PressureGauge::default(),
    );
    assert!(
        matches!(
            finished.reason,
            FinishReason::Stop { .. } | FinishReason::Length | FinishReason::Repetition
        ),
        "generation terminated abnormally: {:?}",
        finished.reason
    );
    assert!(!tokens.0.is_empty(), "no tokens decoded");
    (tokens.0, finished.stats)
}

#[test]
#[ignore = "a few minutes on the GPU with pulled models (the Mac may be shared)"]
fn speculation_decodes_what_plain_decoding_decodes() {
    let names =
        std::env::var("MRUN_SPEC_EXACT_MODELS").unwrap_or_else(|_| "qwen3.5,qwen3.6".into());
    let output = qualification::Output::from_env().unwrap();
    if output.is_some() {
        assert!(!names.contains(','), "one model per qualification cell");
    }
    let seeded = Sampling {
        temperature: 0.6,
        top_p: 0.95,
        top_k: 20,
        seed: Some(11),
        ..Sampling::GREEDY
    };
    for name in names.split(',') {
        let mut loaded = load(name);
        let suite = qualification::sha256(&[include_bytes!("speculation_exact.rs")]);
        let identity = output.as_ref().map(|_| {
            let mut identity = qualification::Build::current()
                .unwrap()
                .identity(&loaded.model.identity.value, &suite);
            identity.insert(
                "budget_bytes".into(),
                loaded.engine.budget().budget.to_string(),
            );
            if let Some(digest) = &loaded.drafter_sha256 {
                identity.insert("drafter_sha256".into(), digest.clone());
            }
            identity
        });
        let mut valid = true;
        for (task, sampling, ask) in [
            ("copy-greedy", Sampling::GREEDY, COPY),
            ("copy-seeded", seeded, COPY),
            ("code-greedy", Sampling::GREEDY, CODE),
            ("code-seeded", seeded, CODE),
        ] {
            let (plain, _) = decode(&mut loaded, ask, sampling, false);
            let (spec, stats) = decode(&mut loaded, ask, sampling, true);
            let differences = token_differences(&plain, &spec);
            if let (Some(out), Some(identity)) = (&output, &identity) {
                out.measured(task, identity, serde_json::json!({"cases":1, "exercised_tokens":stats.accepted,"differences":differences})).unwrap();
            }
            valid &= differences == 0 && stats.accepted > 0;
            if differences > 0 || stats.accepted == 0 {
                eprintln!(
                    "{name} {task}: {differences} differing positions, {} accepted draft tokens",
                    stats.accepted
                );
            }
            eprintln!(
                "{name} {}: {} tokens, {} of {} drafted kept in {} passes",
                if sampling.is_greedy() {
                    "greedy"
                } else {
                    "seeded"
                },
                spec.len(),
                stats.accepted,
                stats.drafted,
                stats.passes
            );
        }
        assert!(
            valid,
            "{name}: speculative equality or exercise gate failed"
        );
    }
}

fn token_differences(a: &[u32], b: &[u32]) -> usize {
    a.len().abs_diff(b.len()) + a.iter().zip(b).filter(|(a, b)| a != b).count()
}

#[test]
fn counts_mismatched_tokens_and_truncated_sequences() {
    assert_eq!(token_differences(&[7, 8], &[7, 8]), 0);
    assert_eq!(token_differences(&[7, 8], &[7, 9]), 1);
    assert_eq!(token_differences(&[7, 8], &[7]), 1);
}

/// SC-002/SC-003: decode speed with speculation off and on, per reply kind. Plain and speculative
/// runs alternate and the median of their ratios is reported, so a shared Mac's load drifts out.
#[test]
#[ignore = "about 10 minutes on the GPU with pulled models (the Mac must be idle)"]
fn speculation_speed() {
    let names =
        std::env::var("MRUN_SPEC_EXACT_MODELS").unwrap_or_else(|_| "qwen3.5,qwen3.6".into());
    for name in names.split(',') {
        let mut loaded = load(name);
        for (label, ask) in [
            ("copy", COPY),
            ("code", CODE),
            ("prose", PROSE),
            ("nuvec", NUVEC),
        ] {
            let mut runs = Vec::new();
            for _ in 0..5 {
                let (plain_tokens, plain) = decode(&mut loaded, ask, Sampling::GREEDY, false);
                let (spec_tokens, spec) = decode(&mut loaded, ask, Sampling::GREEDY, true);
                assert_eq!(spec_tokens, plain_tokens, "{name} {label}");
                runs.push((spec.decode_tps / plain.decode_tps, plain.decode_tps, spec));
            }
            runs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (ratio, plain, stats) = runs.swap_remove(2);
            eprintln!(
                "{name} {label}: {} tokens, {ratio:.2}× (plain {plain:.1} tok/s), {} of {} \
                 drafted kept in {} passes",
                stats.generated_tokens, stats.accepted, stats.drafted, stats.passes
            );
        }
    }
}
