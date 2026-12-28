//! What the allocator holds follows the ledger: after
//! prefill chunks, a checkpoint, a moved branch and decode steps on real models, the bytes nuvec
//! holds stay within the ledger's count. Before, a Gated DeltaNet state kept its chunk's output
//! alive and the conv tail its chunk's whole input: 2.7× the count on `qwen3.6`.
//!
//! `MRUN_TEST_MODELS=qwen3.6 cargo test --release -p mrun-engine --features engine,test-support
//! --test memory_ledger -- --ignored`

#![cfg(feature = "engine")]

mod common;

use mrun_engine::tensor::memory;
use mrun_engine::{CancelToken, Engine, Sampling};

/// Allocator slack the ledger does not count: small arrays (logits, a step's token) and
/// alignment.
const SLACK: u64 = 8 << 20;

#[test]
#[ignore = "real models (MRUN_TEST_MODELS)"]
fn the_allocator_holds_what_the_ledger_counts() {
    for (name, dir) in common::real_models() {
        let mut e = common::load_real(&dir);
        // Empty lanes are counted with their recurrent state before they hold any.
        let empty = (e.lanes() as u64 - 1) * e.info().recurrent_bytes;
        // Metal maps the weights; CUDA holds a copy, which the budget counts apart from the state.
        let weights = memory::active_allocated();
        let check = |e: &mrun_engine::NuvecEngine, what: &str| {
            memory::clear_cache();
            let (held, counted) = (
                memory::active_allocated().saturating_sub(weights),
                e.allocated(),
            );
            assert!(
                held <= counted + SLACK,
                "{name} {what}: {} MiB held, {} MiB counted",
                held >> 20,
                counted >> 20
            );
            assert!(
                counted.saturating_sub(empty) <= held + SLACK + (64 << 20),
                "{name} {what}: the count is far above what is held"
            );
        };
        e.set_limit(30_000).unwrap();
        let tokens: Vec<u32> = (0..6000).map(|i| 100 + (i * 37) % 5000).collect();
        for chunk in tokens.chunks(2048) {
            e.prefill_chunk(chunk, &CancelToken::new()).unwrap();
            check(&e, "after a chunk");
        }
        let checkpoint = e.checkpoint().unwrap();
        check(&e, "after a checkpoint");
        let segment = e.detach_tail(2000).unwrap();
        check(&e, "after a detach");
        e.attach(segment.id).unwrap();
        let mut token = 7;
        for _ in 0..4 {
            let step = e.forward(token).unwrap();
            token = e.sample(step, &Sampling::GREEDY, None).unwrap();
        }
        e.trim(e.len() - 1).unwrap();
        check(&e, "after decode steps");
        e.drop_checkpoint(checkpoint.id);
    }
}

/// A long prompt read beside a drafter, then drafted rounds: the allocator's peak stays within what
/// the budget set aside for state, scratch and the drafter.
#[test]
#[ignore = "about a minute on the GPU: Qwen3.5-9B with its pulled drafter"]
fn a_drafted_32k_prompt_stays_in_its_budget() {
    let pulled = |repo| common::in_mrun_store(repo).unwrap_or_else(|| panic!("pull {repo} first"));
    let drafter = pulled("z-lab/Qwen3.5-9B-DFlash");
    let mut e = common::load_real_with(&pulled("mlx-community/Qwen3.5-9B-4bit"), Some(drafter));
    let drafter = e.info().drafter.clone().expect("a drafter");
    e.set_limit(33_000).unwrap();
    memory::clear_cache();
    let loaded = memory::active_allocated();
    memory::reset_peak();
    let tokens: Vec<u32> = (0..32_768)
        .map(|i| 1000 + (i * 7919 + 13) % 30_000)
        .collect();
    common::prefill_plan(&mut e, &tokens[..32_767], None);
    let read = memory::peak_allocated() - loaded;
    let mut last = tokens[32_767];
    let mut drafted = 0;
    for _ in 0..16 {
        let draft = e.draft(last, 3).unwrap();
        drafted += draft.len();
        let kept = e.verify(last, &draft, &Sampling::GREEDY).unwrap();
        last = *kept.tokens.last().unwrap();
    }
    assert!(drafted > 0, "the drafter proposed nothing");
    let peak = memory::peak_allocated() - loaded;
    let budget = e.budget();
    let planned = e.allocated() + budget.scratch;
    let total = budget.weights + planned;
    eprintln!(
        "peak above the loaded model: {} MiB read, {} MiB with drafts; state {} MiB + scratch {} MiB \
         planned; drafter context {} MiB; whole plan {} MiB, {:.1} % above the peak",
        read >> 20,
        peak >> 20,
        e.allocated() >> 20,
        budget.scratch >> 20,
        drafter.context_bytes >> 20,
        total >> 20,
        (planned as f64 - peak as f64) / (budget.weights + peak) as f64 * 100.0,
    );
    assert!(peak <= planned, "{peak} bytes held, {planned} planned");
}
