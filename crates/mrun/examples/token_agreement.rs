//! Greedy-token agreement between two engine builds.
//!
//! ```text
//! # with one build: greedy tokens and top-2 gaps for the client-gate prompts
//! cargo run --release -p mrun --example token_agreement -- record <model-dir> <a.json> [tokens]
//! # with the other build: the same prompts, fed `a.json`'s tokens (teacher forcing)
//! cargo run --release -p mrun --example token_agreement \
//!     -- follow <model-dir> <a.json> <report.json>
//! ```
//!
//! Prompts are the client-gate tasks (`tests/clients/tasks/*/PROMPT.txt`), each as one user
//! message through the model's chat template. `follow` feeds the recorded tokens, so every
//! position is compared, not only those before the first divergence: a position agrees when
//! this build's greedy choice is the recorded token. A disagreement is a near-tie when the top-2
//! log-probability gap is at most one bf16 step in either build, the step taken
//! at the smallest logit magnitude seen ([`bf16_step`]), so the rule can only count fewer ties,
//! never more. Passes at 95 % raw agreement. The private baseline record includes
//! token ids. The follow report contains aggregate counts and content/build digests.
//!
//! `identify MODEL [tokens]` prints the preflight identity and expected task IDs without
//! loading weights into the GPU. MODEL may be a local alias or a directory. Set
//! `MRUN_QUALIFICATION_BUDGET_BYTES` to the same physical ceiling for record and follow.
//! During follow, set `MRUN_QUALIFICATION_MANIFEST` (frozen manifest SHA-256),
//! `MRUN_QUALIFICATION_CELL` and `MRUN_QUALIFICATION_OUT` for one allowlisted JSON file
//! per executed task. The baseline and candidate must use the v1 producer.

#[path = "../tests/common/qualification.rs"]
mod qualification;

use mrun::chat::template::RenderOptions;
use mrun::cli::model::{self, OpenModel};
use mrun_engine::{CancelToken, Engine, LoadOptions, NuvecEngine, Sampling, TokenMask};
use qualification::{Build, Output};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const PREFILL_STEP: usize = 2048;
const MAX_RECORD_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Run {
    task: String,
    prompt: Vec<u32>,
    tokens: Vec<u32>,
    gaps: Vec<f32>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    schema_version: u32,
    build: Build,
    model_sha256: String,
    suite_sha256: String,
    max_tokens: u32,
    budget_bytes: u64,
    runs: Vec<Run>,
}

struct Corpus {
    digest: String,
    prompts: Vec<(String, Vec<u32>)>,
}

fn corpus(model: &OpenModel, tokens: u32) -> Result<Corpus, String> {
    if !(1..=4096).contains(&tokens) {
        return Err("token cap must be between 1 and 4096".into());
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/clients/tasks");
    let mut paths: Vec<PathBuf> = std::fs::read_dir(root)
        .map_err(|e| e.to_string())?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    paths.retain(|path| path.is_dir());
    paths.sort();
    if paths.is_empty() {
        return Err("no qualification prompts".into());
    }
    let mut prompts = Vec::new();
    let mut sources = Vec::new();
    for dir in paths {
        let task = dir
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid task id")?
            .to_owned();
        let source = std::fs::read_to_string(dir.join("PROMPT.txt")).map_err(|e| e.to_string())?;
        let text = model
            .template
            .render(
                &json!([{ "role": "user", "content": source.trim() }]),
                &RenderOptions {
                    add_generation_prompt: true,
                    enable_thinking: true,
                    tools: None,
                    preserve_thinking: false,
                },
            )
            .map_err(|e| e.to_string())?;
        let ids = model.tokenizer.encode(&text).map_err(|e| e.to_string())?;
        if ids.is_empty() {
            return Err(format!("{task}: empty prompt"));
        }
        sources.push((task.clone(), source));
        prompts.push((task, ids));
    }
    let content = serde_json::to_vec(&sources).map_err(|e| e.to_string())?;
    let digest = qualification::sha256(&[
        b"mrun-agreement-v1/greedy/thinking/prefill2048",
        &tokens.to_be_bytes(),
        &content,
    ]);
    Ok(Corpus { digest, prompts })
}

fn load(model: &OpenModel) -> Result<NuvecEngine, String> {
    NuvecEngine::load(
        &model.dir,
        LoadOptions {
            identity: model.identity.value.clone(),
            lanes: Some(1),
            no_vision: true,
            overrides: model::overrides(qualification::budget_limit()?, None),
            ..LoadOptions::default()
        },
    )
    .map_err(|e| e.to_string())
}

/// One bf16 step at the smallest logit magnitude behind `gaps`: the largest power of two (from
/// 2^-10 to 2^3) that divides every finite, nonzero gap.
fn bf16_step(gaps: impl IntoIterator<Item = f32>) -> f32 {
    let gaps: Vec<f32> = gaps
        .into_iter()
        .filter(|g| g.is_finite() && *g > 0.0)
        .collect();
    (-10..=3)
        .rev()
        .map(|k| 2f32.powi(k))
        .find(|step| gaps.iter().all(|g| (g / step).fract() == 0.0))
        .unwrap_or(2f32.powi(-10))
}

/// The gap between the two most likely tokens of `top` (log-probabilities).
fn gap(top: &[(u32, f32)]) -> f32 {
    match top {
        [(_, a), (_, b), ..] => a - b,
        _ => f32::INFINITY,
    }
}

/// Prefills all prompt tokens but the last, then feeds the last: the first decode step.
fn start(engine: &mut NuvecEngine, ids: &[u32], total: u32) -> Result<mrun_engine::Step, String> {
    let error = |e: mrun_engine::EngineError| e.to_string();
    engine.trim(0).map_err(error)?;
    engine.set_limit(total).map_err(error)?;
    let (last, body) = ids.split_last().ok_or("empty prompt")?;
    let cancel = CancelToken::new();
    for chunk in body.chunks(PREFILL_STEP) {
        if !engine.prefill_chunk(chunk, &cancel).map_err(error)? {
            return Err("prefill interrupted".into());
        }
    }
    engine.forward(*last).map_err(error)
}

fn record(model: &OpenModel, out: &Path, tokens: u32) -> Result<(), String> {
    let corpus = corpus(model, tokens)?;
    let mut engine = load(model)?;
    let eos = engine.info().eos_tokens.clone();
    let mut runs = Vec::new();
    for (task, prompt) in corpus.prompts {
        let mut step = start(&mut engine, &prompt, checked_len(&prompt, tokens)?)?;
        let mut run = Run {
            task,
            prompt,
            tokens: Vec::new(),
            gaps: Vec::new(),
        };
        for _ in 0..tokens {
            let top = engine.top_logprobs(&step, 2).map_err(|e| e.to_string())?;
            let delta = gap(&top);
            if !delta.is_finite() || delta < 0.0 {
                return Err("invalid top-two gap".into());
            }
            let id = engine
                .sample(step, &Sampling::GREEDY, None)
                .map_err(|e| e.to_string())?;
            run.tokens.push(id);
            run.gaps.push(delta);
            if eos.contains(&id) || run.tokens.len() == tokens as usize {
                break;
            }
            step = engine.forward(id).map_err(|e| e.to_string())?;
        }
        eprintln!("{}: {} positions", run.task, run.tokens.len());
        runs.push(run);
    }
    let record = Record {
        schema_version: 1,
        build: Build::current()?,
        model_sha256: model.identity.value.clone(),
        suite_sha256: corpus.digest,
        max_tokens: tokens,
        budget_bytes: engine.budget().budget,
        runs,
    };
    write_json(out, &record)
}

fn checked_len(prompt: &[u32], tokens: u32) -> Result<u32, String> {
    u32::try_from(prompt.len())
        .ok()
        .and_then(|len| len.checked_add(tokens))
        .ok_or_else(|| "context length overflow".into())
}

fn write_json(path: &Path, data: &impl Serialize) -> Result<(), String> {
    let mut tmp = tempfile::NamedTempFile::new_in(
        path.parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new(".")),
    )
    .map_err(|e| e.to_string())?;
    serde_json::to_writer_pretty(tmp.as_file_mut(), data).map_err(|e| e.to_string())?;
    tmp.persist(path).map_err(|e| e.to_string())?;
    Ok(())
}

fn validate(
    record: &Record,
    expected: &Corpus,
    model: &str,
    vocab: u32,
    eos: &[u32],
) -> Result<(), String> {
    if record.schema_version != 1
        || !qualification::digest(&record.build.sha256)
        || !(record.build.nuvec.split('.').count() == 3
            && record
                .build
                .nuvec
                .split('.')
                .all(|part| part.parse::<u32>().is_ok()))
        || record.model_sha256 != model
        || record.suite_sha256 != expected.digest
        || record.runs.len() != expected.prompts.len()
        || record.runs.is_empty()
    {
        return Err("unsupported record or mismatched model, build or prompt corpus".into());
    }
    for (run, (name, prompt)) in record.runs.iter().zip(&expected.prompts) {
        if run.task != *name
            || run.prompt != *prompt
            || run.prompt.is_empty()
            || run.tokens.is_empty()
            || run.tokens.len() > record.max_tokens as usize
            || run.tokens.len() != run.gaps.len()
            || run.prompt.iter().chain(&run.tokens).any(|&id| id >= vocab)
            || run.gaps.iter().any(|g| !g.is_finite() || *g < 0.0)
        {
            return Err(format!("invalid or incomplete task {name}"));
        }
        let (last, previous) = run.tokens.split_last().expect("validated nonempty");
        if previous.iter().any(|id| eos.contains(id))
            || (run.tokens.len() < record.max_tokens as usize && !eos.contains(last))
        {
            return Err(format!("invalid termination for {name}"));
        }
    }
    Ok(())
}

fn follow(model: &OpenModel, recorded: &Path, report: &Path) -> Result<bool, String> {
    let file = std::fs::File::open(recorded).map_err(|e| e.to_string())?;
    if file.metadata().map_err(|e| e.to_string())?.len() > MAX_RECORD_BYTES {
        return Err("agreement record exceeds size limit".into());
    }
    let record: Record = serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| format!("invalid v1 agreement record: {e}"))?;
    let expected = corpus(model, record.max_tokens)?;
    let mut engine = load(model)?;
    let vocab = engine.info().vocab;
    validate(
        &record,
        &expected,
        &engine.info().identity,
        vocab,
        &engine.info().eos_tokens,
    )?;
    let build = Build::current()?;
    if build.numerics != record.build.numerics || build.kernel_mode != record.build.kernel_mode {
        return Err("numerics class or kernel mode differs from baseline".into());
    }
    let destination = Output::from_env()?;
    if destination.is_some() && engine.budget().budget != record.budget_bytes {
        return Err("physical budget differs from the recorded baseline".into());
    }
    let mut identity = build.identity(&model.identity.value, &expected.digest);
    identity.insert("budget_bytes".into(), engine.budget().budget.to_string());
    identity.insert("baseline_sha256".into(), record.build.sha256.clone());
    identity.insert("baseline_nuvec".into(), record.build.nuvec.clone());
    identity.insert("baseline_numerics".into(), record.build.numerics.clone());
    identity.insert(
        "baseline_kernel_mode".into(),
        record.build.kernel_mode.clone(),
    );
    let near = bf16_step(record.runs.iter().flat_map(|r| r.gaps.iter().copied()));
    let (mut matches, mut total, mut ties) = (0_u64, 0_u64, 0_u64);
    let mut tasks = Vec::new();
    for run in record.runs {
        let mut step = start(
            &mut engine,
            &run.prompt,
            checked_len(&run.prompt, run.tokens.len() as u32)?,
        )?;
        let (mut same, mut near_ties) = (0_u64, 0_u64);
        let positions = run.tokens.len() as u64;
        for (i, (&want, gap_a)) in run.tokens.iter().zip(&run.gaps).enumerate() {
            let top = engine.top_logprobs(&step, 2).map_err(|e| e.to_string())?;
            let gap_b = gap(&top);
            if !gap_b.is_finite() || gap_b < 0.0 {
                return Err("invalid candidate top-two gap".into());
            }
            if top[0].0 == want {
                same += 1;
            } else if gap_a.min(gap_b) <= near {
                near_ties += 1;
            }
            if i + 1 == run.tokens.len() {
                break;
            }
            let mut mask = TokenMask::none_allowed(vocab);
            mask.allow(want);
            engine
                .sample(step, &Sampling::GREEDY, Some(&mask))
                .map_err(|e| e.to_string())?;
            step = engine.forward(want).map_err(|e| e.to_string())?;
        }
        let metrics = json!({"matches":same,"positions":positions,"near_ties":near_ties,"other_divergences":positions-same-near_ties});
        if let Some(out) = &destination {
            out.measured(&run.task, &identity, metrics.clone())?;
        }
        tasks.push(json!({"task":run.task,"metrics":metrics}));
        matches += same;
        ties += near_ties;
        total += positions;
        eprintln!("{}: {same}/{positions}", run.task);
    }
    let pass = passes(matches, total);
    write_json(
        report,
        &json!({"schema_version":1,"identity":identity,"matches":matches,"positions":total,
        "near_ties":ties,"other_divergences":total-matches-ties,"tasks":tasks,"pass":pass}),
    )?;
    println!("{matches}/{total} positions agree; {ties} near ties; pass={pass}");
    Ok(pass)
}

fn passes(matches: u64, total: u64) -> bool {
    total > 0 && u128::from(matches) * 100 >= u128::from(total) * 95
}

fn run() -> Result<bool, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let model = args.get(1).ok_or("missing model directory or alias")?;
    let model = model::open(model).map_err(|e| e.to_string())?;
    let cap = |rest: &[String]| match rest {
        [] => Ok(256),
        [n] => n.parse::<u32>().map_err(|e| e.to_string()),
        _ => Err("too many arguments".into()),
    };
    match args.first().map(String::as_str) {
        Some("identify") => {
            let corpus = corpus(&model, cap(&args[2..])?)?;
            println!("{}", json!({"identity":Build::current()?.identity(&model.identity.value, &corpus.digest), "tasks":corpus.prompts.iter().map(|(name,_)|name).collect::<Vec<_>>() }));
            Ok(true)
        }
        Some("record") if args.len() >= 3 => record(&model, Path::new(&args[2]), cap(&args[3..])?).map(|()| true),
        Some("follow") if args.len() == 4 => follow(&model, Path::new(&args[2]), Path::new(&args[3])),
        _ => Err("usage: token_agreement identify MODEL [tokens] | record MODEL OUT [tokens] | follow MODEL RECORD REPORT".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn incomplete_records_cannot_pass() {
        let build = Build {
            sha256: "a".repeat(64),
            nuvec: "0.14.0".into(),
            kernel_mode: "precompiled".into(),
            numerics: "gpu/nuvec".into(),
        };
        let expected = Corpus {
            digest: "b".repeat(64),
            prompts: vec![("known".into(), vec![0])],
        };
        let mut record = Record {
            schema_version: 1,
            build,
            model_sha256: "c".repeat(64),
            suite_sha256: expected.digest.clone(),
            max_tokens: 3,
            budget_bytes: 100,
            runs: vec![Run {
                task: "known".into(),
                prompt: vec![0],
                tokens: vec![2, 1],
                gaps: vec![0.1, 0.0],
            }],
        };
        let check = |r: &Record| validate(r, &expected, &"c".repeat(64), 4, &[1]);
        assert!(check(&record).is_ok());
        record.runs[0].tokens[1] = 2;
        assert!(check(&record).is_err(), "truncated without EOS");
        record.runs[0].tokens = vec![4, 1];
        assert!(check(&record).is_err(), "out-of-range ID");
        record.runs.clear();
        assert!(check(&record).is_err(), "missing case");
        assert!(
            serde_json::from_str::<Record>(r#"{"runs":[]}"#).is_err(),
            "legacy record"
        );
        assert!(
            serde_json::from_str::<Run>(
                r#"{"task":"known","prompt":[0],"tokens":[4294967296],"gaps":[0]}"#
            )
            .is_err(),
            "integer overflow"
        );
        assert!(!passes(0, 0));
        assert!(passes(19, 20));
        assert!(!passes(94, 100));
    }

    #[test]
    fn the_step_is_the_finest_power_of_two_dividing_every_gap() {
        // Logits in [16, 32): gaps in steps of 0.125.
        assert_eq!(bf16_step([0.125, 0.25, 0.375, 1.0, 3.5]), 0.125);
        // One logit in [8, 16) makes the step finer.
        assert_eq!(bf16_step([0.125, 0.0625, 0.5]), 0.0625);
        // [32, 64): 0.25.
        assert_eq!(bf16_step([0.25, 0.75, 2.0]), 0.25);
        // Zero, infinite and NaN gaps say nothing about the step.
        assert_eq!(bf16_step([0.0, f32::INFINITY, f32::NAN, 0.5, 1.5]), 0.5);
        assert_eq!(bf16_step([]), 8.0);
    }
}
