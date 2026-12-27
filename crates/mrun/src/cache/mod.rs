//! Prefix cache v3: the only reuse policy, used by `mrun serve` and `mrun run`.
//!
//! The engine's live state is the *trunk*. Other conversations are *branches*: each holds its full
//! token sequence, the trunk position `at` it was detached at, and an engine segment with
//! positions `[at, end)` (plus, for hybrid models, the position-bound state at `end` and its
//! checkpoints above `at`). Branches are flat: a branch is reachable while the trunk or another
//! branch (its holder chain) holds its prefix `[0, at)`; branches that lose it are dropped.
//!
//! A request moves state, never copies it: the trunk's tail is detached where the request leaves
//! it (kept as a branch when at least [`MIN_BRANCH`] tokens, else dropped), the matched branch's
//! chain is attached, and the trunk is cut back to the match. Eviction drops one-shot conversations
//! (branches and idle lanes' trunks alike) before *protected* ones — those that ran two or more
//! turns and were used within the last [`PROTECT_REQUESTS`] requests (the parent a subagent
//! returns to); a conversation's turn count moves with its state — and least recently used first
//! within each group. Checkpoints go last, the thinnest first. Reply records
//! for splicing live on the path holding their tokens. Nothing is written to disk.

pub mod chunks;
pub mod miss;
pub mod schedule;

use crate::chat::prompt::{RenderedPrompt, Role};
use crate::chat::splice::{HeldPath, Ledger, Record};
use crate::runtime::pressure::Pressure;
use miss::{Excerpt, Found, MissReport};
use mrun_engine::{Checkpoint, CheckpointId, Engine, EngineError, Segment, SegmentId};
use schedule::Schedule;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, PoisonError};

/// Shortest tail kept as a branch when the trunk is cut; shorter tails are dropped.
pub const MIN_BRANCH: u32 = 256;
/// Requests a multi-turn branch stays protected after its last use.
pub const PROTECT_REQUESTS: u64 = 16;
/// Dropped paths remembered for the `evicted` cause and `unreused`.
pub const DROPPED_RING: usize = 1024;
/// Spacing of the prefix hashes a ring entry keeps beyond its drop point.
const RING_STEP: usize = 256;
/// Share of the state capacity stored checkpoints may use (hybrid models).
const CHECKPOINT_SHARE: u64 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CacheMode {
    Cached,
    /// `--no-cache`: every request starts from an empty state.
    Off,
}

/// `mrun ps` and `/mrun/status` figures.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CacheStats {
    pub live_tokens: u32,
    pub branches: u32,
    pub branch_tokens: u64,
    pub buffer_bytes: u64,
    pub checkpoints: u32,
    pub checkpoint_bytes: u64,
    pub prompt_tokens_total: u64,
    pub cached_tokens_total: u64,
    /// Sum of the requests' `unreused` tokens.
    pub unreused_tokens_total: u64,
    pub evicted_total: u64,
    /// The dropped-path ring has overwritten entries since the last clear.
    pub ring_wrapped: bool,
    /// Reply records on stored paths.
    pub records: u32,
    pub pressure_events: u64,
    pub last: Option<MissReport>,
}

/// Result of `mrun cache clear` (runs between requests).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ClearReport {
    pub branches_dropped: u32,
    pub bytes_freed: u64,
}

/// What `prepare` leaves for the generation loop.
#[derive(Clone, Debug, PartialEq)]
pub struct Prepared {
    /// Prompt tokens the live state holds; prefill starts here.
    pub resume: u32,
    /// Ends of the prefill chunks ([`chunks::plan`]).
    pub chunk_ends: Vec<u32>,
    /// Positions where a checkpoint is captured after the chunk ending there (hybrids).
    pub checkpoints: Vec<u32>,
    pub miss: MissReport,
    /// The tokens around a divergence from the closest stored path.
    pub excerpt: Option<Arc<Excerpt>>,
}

/// The mark a checkpoint was captured at.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mark {
    /// End of system + tools.
    Anchor,
    /// The last chunk end before sessions part inside their system prompt ([`PrefixStore::fork`]).
    Fork,
    /// Start of a user message with non-tool-result content.
    User,
    /// Start of the last tool result.
    Tool,
    /// Start of the generation header: the next turn re-renders the reply from here (splices
    /// only the current turn), so a follow-up resumes here instead of at its user message.
    Reply,
    /// The prompt end − 1.
    End,
}

#[derive(Debug)]
struct Branch {
    at: u32,
    /// The whole conversation: `tokens[..at]` is shared with the trunk.
    tokens: Arc<Vec<u32>>,
    segment: Segment,
    /// By position.
    checkpoints: Vec<Checkpoint>,
    /// Replies whose end lies above `at`.
    records: Vec<Record>,
    /// Forward schedule of the whole path; `[..at]` is the prefix it was computed on.
    schedule: Schedule,
    last_used: u64,
    turns: u32,
}

impl Branch {
    fn bytes(&self) -> u64 {
        self.segment.bytes + self.checkpoints.iter().map(|c| c.bytes).sum::<u64>()
    }
}

/// A stored path: a lane's trunk or a branch (by index).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Path {
    Lane(usize),
    Branch(usize),
}

/// Lookup result.
#[derive(Debug, Default)]
struct Plan {
    matched: u32,
    /// Where the prefill starts on this path: `matched` (at most the prompt's last token), or
    /// for position-bound state the deepest state held at or below it.
    resume: u32,
    /// Segment ids of the branches to attach, in order (empty: the trunk is the best match).
    chain: Vec<u64>,
    /// The matched path has a token at `matched` that differs from the prompt.
    diverges: bool,
}

/// A dropped path: `(length, hash)` of its prefixes one token past the drop point, at every
/// multiple of [`RING_STEP`] above it, and at its full length.
#[derive(Debug)]
struct Dropped {
    points: Vec<(u32, u64)>,
}

/// A lane's trunk: the conversation its live state holds.
#[derive(Debug, Default)]
struct Trunk {
    /// Tokens the live state holds (while a request runs: the ones it resumed from).
    tokens: Vec<u32>,
    /// Consecutive turns the conversation has run.
    turns: u32,
    /// The current request extends the path it resumed (decided in `prepare`).
    continues: bool,
    /// By position; while a request runs, those it captured lie beyond `tokens`.
    checkpoints: Vec<Checkpoint>,
    /// Forward schedule of the live state.
    schedule: Schedule,
    /// `prepare`'s resume position and chunk ends, for `commit` to record.
    planned: Option<(u32, Vec<u32>)>,
    /// Reply records on the trunk.
    records: Vec<Record>,
    /// Running a request (never evicted).
    busy: bool,
    /// The request count when the lane was last used.
    used: u64,
}

impl Trunk {
    /// Deepest checkpoint at or below `at`.
    fn checkpoint_at_or_below(&self, at: u32) -> Option<Checkpoint> {
        deepest(&self.checkpoints, at)
    }

    /// Keeps `tokens[..len]` with their schedule and the records they hold.
    fn truncate(&mut self, len: u32) {
        schedule::truncate(&mut self.schedule, &self.tokens, len);
        self.tokens.truncate(len as usize);
        self.records.retain(|r| r.end <= len);
    }

    /// Drops checkpoints above `at`.
    fn retain_checkpoints(&mut self, engine: &mut dyn Engine, at: u32) {
        self.checkpoints.retain(|c| {
            if c.position > at {
                engine.drop_checkpoint(c.id);
            }
            c.position <= at
        });
    }

    fn add_checkpoint(&mut self, c: Checkpoint) {
        self.checkpoints.push(c);
        self.checkpoints.sort_by_key(|c| c.position);
    }

    /// Forgets the conversation; the lane must be selected in the engine.
    fn reset(&mut self, engine: &mut dyn Engine) {
        engine.reset();
        self.truncate(0);
        self.turns = 0;
        for c in self.checkpoints.drain(..) {
            engine.drop_checkpoint(c.id);
        }
    }
}

/// Deepest of `checkpoints` at or below `at`.
fn deepest(checkpoints: &[Checkpoint], at: u32) -> Option<Checkpoint> {
    checkpoints
        .iter()
        .filter(|c| c.position <= at)
        .max_by_key(|c| c.position)
        .copied()
}

/// One trunk per lane; requests run on the selected lane's. Branches belong to no lane and
/// move between lanes.
#[derive(Debug)]
pub struct PrefixStore {
    mode: CacheMode,
    trunks: Vec<Trunk>,
    /// The selected lane.
    lane: usize,
    branches: Vec<Branch>,
    /// Marks of stored checkpoints (trunks and branches).
    marks: HashMap<CheckpointId, Mark>,
    dropped: VecDeque<Dropped>,
    ring_wrapped: bool,
    ledger: Arc<Mutex<Ledger>>,
    requests: u64,
    stats: CacheStats,
}

fn common(a: &[u32], b: &[u32]) -> u32 {
    a.iter().zip(b).take_while(|(x, y)| x == y).count() as u32
}

const HASH_SEED: u64 = 0xcbf2_9ce4_8422_2325;

fn hash_step(h: u64, token: u32) -> u64 {
    (h ^ u64::from(token)).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Rolling hashes of every prefix: `h[i]` covers `tokens[..i]`.
fn prefix_hashes(tokens: &[u32]) -> Vec<u64> {
    let mut hashes = Vec::with_capacity(tokens.len() + 1);
    let mut h = HASH_SEED;
    hashes.push(h);
    for &t in tokens {
        h = hash_step(h, t);
        hashes.push(h);
    }
    hashes
}

/// Adds `record` unless an equal one is there.
fn add_record(records: &mut Vec<Record>, record: Record) {
    if !records.contains(&record) {
        records.push(record);
    }
}

impl PrefixStore {
    pub fn new(mode: CacheMode) -> Self {
        Self {
            mode,
            trunks: vec![Trunk::default()],
            lane: 0,
            branches: Vec::new(),
            marks: HashMap::new(),
            dropped: VecDeque::new(),
            ring_wrapped: false,
            ledger: Arc::new(Mutex::new(Ledger::default())),
            requests: 0,
            stats: CacheStats::default(),
        }
    }

    /// Sets the number of lanes (before any request); lane 0 is selected.
    pub fn set_lanes(&mut self, lanes: usize) {
        self.lane = 0;
        self.trunks = (0..lanes.max(1)).map(|_| Trunk::default()).collect();
    }

    pub fn lanes(&self) -> usize {
        self.trunks.len()
    }

    /// The selected lane.
    pub fn lane(&self) -> usize {
        self.lane
    }

    /// Selects `lane` here and in the engine.
    pub fn select(&mut self, engine: &mut dyn Engine, lane: usize) {
        engine.select(lane);
        self.lane = lane;
    }

    /// Marks `lane` as running a request (or idle again).
    pub fn set_busy(&mut self, lane: usize, busy: bool) {
        self.trunks[lane].busy = busy;
        self.trunks[lane].used = self.requests;
    }

    /// The selected lane's trunk.
    fn live(&self) -> &Trunk {
        &self.trunks[self.lane]
    }

    fn live_mut(&mut self) -> &mut Trunk {
        &mut self.trunks[self.lane]
    }

    /// The free lane to run `prompt` on: where it has the least left to read (on the
    /// lane's own trunk or a branch attachable on it); ties go to the lane cheapest to give up:
    /// an empty one, then fewest turns, then least recently used.
    pub fn best_lane(&self, engine: &dyn Engine, prompt: &[u32], free: &[usize]) -> usize {
        *free
            .iter()
            .max_by_key(|&&lane| {
                let trunk = &self.trunks[lane];
                let resume = self.lookup_on(trunk, Self::hybrid(engine), prompt).resume;
                (
                    // A few shared tokens (a BOS) are worth no move.
                    if resume < MIN_BRANCH { 0 } else { resume },
                    trunk.tokens.is_empty(),
                    std::cmp::Reverse(trunk.turns),
                    std::cmp::Reverse(trunk.used),
                    std::cmp::Reverse(lane),
                )
            })
            .expect("a free lane")
    }

    /// The reply records the api layer splices from; shared with the renderer.
    pub fn ledger(&self) -> Arc<Mutex<Ledger>> {
        self.ledger.clone()
    }

    /// Tokens the live state holds (tests check it against the engine).
    pub fn live_tokens(&self) -> &[u32] {
        &self.live().tokens
    }

    /// Checkpoints along the live state, by position.
    pub fn checkpoints(&self) -> &[Checkpoint] {
        &self.live().checkpoints
    }

    /// Forward schedule of the live state, for the exactness oracle.
    #[cfg(any(test, feature = "test-support"))]
    pub fn schedule(&self) -> &[schedule::Span] {
        &self.live().schedule
    }

    /// Stored branches as `(at, len)`, sorted, for tests.
    pub fn branches(&self) -> Vec<(u32, u32)> {
        let mut out: Vec<(u32, u32)> = self
            .branches
            .iter()
            .map(|b| (b.at, b.tokens.len() as u32))
            .collect();
        out.sort_unstable();
        out
    }

    /// Asserts the data-model invariants 1–3, 5, 8 and 9 (and 4's bound between operations);
    /// the suites call it after every request.
    #[cfg(any(test, feature = "test-support"))]
    pub fn assert_invariants(&self, engine: &dyn Engine) {
        let live = self.live();
        let len = live.tokens.len() as u32;
        assert_eq!(engine.len(), len, "1: the store mirrors the live state");
        let mut segments = Vec::new();
        for (b, reachable) in self.branches.iter().zip(self.reachable()) {
            let end = b.tokens.len() as u32;
            assert!(reachable, "2: the branch at {} is reachable", b.at);
            assert_eq!(
                (b.segment.start, b.segment.end),
                (b.at, end),
                "2: the segment covers the branch's range"
            );
            segments.push(b.segment.id);
            for c in &b.checkpoints {
                assert!(c.position > b.at && c.position <= end, "5: on its range");
            }
            for r in &b.records {
                assert!(
                    r.start < r.end && r.end > b.at && r.end <= end,
                    "9: on its range"
                );
            }
            assert!(
                schedule::is_contiguous(&b.schedule, end),
                "8: the branch's schedule covers it: {:?}",
                b.schedule
            );
        }
        segments.sort_unstable();
        segments.dedup();
        assert_eq!(
            segments.len(),
            self.branches.len(),
            "3: one segment per branch"
        );
        assert!(
            engine.allocated() <= engine.budget().state_capacity_bytes,
            "4: within the state capacity"
        );
        for c in &live.checkpoints {
            assert!(c.position <= len, "5: trunk checkpoints lie on the trunk");
        }
        let checkpoint_bytes = self.checkpoint_bytes();
        assert!(
            checkpoint_bytes <= engine.budget().state_capacity_bytes / CHECKPOINT_SHARE,
            "5: checkpoints within their budget"
        );
        for r in &live.records {
            assert!(
                r.start < r.end && r.end <= len,
                "9: trunk records lie on the trunk"
            );
        }
        assert!(
            schedule::is_contiguous(&live.schedule, len),
            "8: the trunk's schedule covers it: {:?}",
            live.schedule
        );
    }

    /// Consecutive turns of the trunk's conversation and of each branch, for tests.
    pub fn turns(&self) -> (u32, Vec<u32>) {
        (
            self.live().turns,
            self.branches.iter().map(|b| b.turns).collect(),
        )
    }

    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    fn hybrid(engine: &dyn Engine) -> bool {
        engine.info().recurrent_bytes > 0
    }

    /// Whether some lane's trunk leads to each branch.
    fn reachable(&self) -> Vec<bool> {
        let mut out = vec![false; self.branches.len()];
        for trunk in &self.trunks {
            for (o, chain) in out.iter_mut().zip(self.holders_on(trunk)) {
                *o |= chain.is_some();
            }
        }
        out
    }

    /// For each branch, the branches to attach, in order, before it can be attached to `trunk`:
    /// none when the trunk holds its prefix, else the shortest chain of a branch that holds it.
    /// `None` when neither does. One pass in order of detach position (a holder detaches before
    /// what it holds).
    fn holders_on(&self, trunk: &Trunk) -> Vec<Option<Vec<u64>>> {
        let mut order: Vec<usize> = (0..self.branches.len()).collect();
        order.sort_by_key(|&i| self.branches[i].at);
        let mut chains: Vec<Option<Vec<u64>>> = vec![None; self.branches.len()];
        for &b in &order {
            let branch = &self.branches[b];
            let at = branch.at as usize;
            let own = schedule::prefix(&branch.schedule, &branch.tokens, branch.at);
            // A holder has the prefix's tokens and computed them by the same forward passes.
            let holds = |tokens: &[u32], sched: &[schedule::Span]| {
                tokens.len() >= at
                    && tokens[..at] == branch.tokens[..at]
                    && schedule::prefix(sched, tokens, branch.at) == own
            };
            chains[b] = if holds(&trunk.tokens, &trunk.schedule) {
                Some(Vec::new())
            } else {
                self.branches
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.at < branch.at && holds(&c.tokens, &c.schedule))
                    .filter_map(|(i, c)| {
                        let mut chain = chains[i].clone()?;
                        chain.push(c.segment.id.0);
                        Some(chain)
                    })
                    .min_by_key(Vec::len)
            };
        }
        chains
    }

    /// The best path for `prompt` on the selected lane ([`Self::lookup_on`]).
    fn lookup(&self, engine: &dyn Engine, prompt: &[u32]) -> Plan {
        self.lookup_on(self.live(), Self::hybrid(engine), prompt)
    }

    /// The path over `trunk` and the branches (through their holders) that leaves the least to
    /// read, then the one sharing the most tokens; equals keep the shorter move (the trunk over
    /// any branch, fewer attaches over more).
    fn lookup_on(&self, trunk: &Trunk, hybrid: bool, prompt: &[u32]) -> Plan {
        let plan = |tokens: &[u32], chain: Vec<u64>| {
            let matched = common(tokens, prompt);
            let limit = matched.min((prompt.len() as u32).saturating_sub(1));
            Plan {
                matched,
                resume: if hybrid {
                    self.state_below(trunk, &chain, limit)
                } else {
                    limit
                },
                chain,
                diverges: (matched as usize) < tokens.len() && (matched as usize) < prompt.len(),
            }
        };
        let mut best = plan(&trunk.tokens, Vec::new());
        for (b, chain) in self.branches.iter().zip(self.holders_on(trunk)) {
            let Some(mut chain) = chain else {
                continue;
            };
            chain.push(b.segment.id.0);
            let found = plan(&b.tokens, chain);
            if found.matched <= b.at {
                continue;
            }
            let key = |p: &Plan| (p.resume, p.matched, std::cmp::Reverse(p.chain.len()));
            if key(&found) > key(&best) {
                best = found;
            }
        }
        best
    }

    /// The deepest position at or below `limit` whose position-bound state is held once `chain`
    /// is attached to `trunk`: a checkpoint, or the end of the last path.
    fn state_below(&self, trunk: &Trunk, chain: &[u64], limit: u32) -> u32 {
        let position = |c: Option<Checkpoint>| c.map_or(0, |c| c.position);
        let (mut checkpoints, mut end) = (&trunk.checkpoints, trunk.tokens.len() as u32);
        let mut held = 0;
        for id in chain {
            let b = self.branch(*id).expect("a stored branch");
            held = position(deepest(checkpoints, b.at)).max(held);
            (checkpoints, end) = (&b.checkpoints, b.tokens.len() as u32);
        }
        if end <= limit {
            return end;
        }
        position(deepest(checkpoints, limit)).max(held)
    }

    fn branch(&self, id: u64) -> Option<&Branch> {
        self.branches.iter().find(|b| b.segment.id.0 == id)
    }

    /// Against the dropped-path ring: whether the prompt continues a dropped path beyond
    /// `matched` (`evicted`), and the longest prefix it shares with one (to [`RING_STEP`]).
    /// A request reuses at most `P − 1` tokens, so a loss past that costs nothing.
    fn scan_dropped(&self, prompt: &[u32], matched: u32) -> (bool, u32) {
        if self.dropped.is_empty() {
            return (false, 0);
        }
        let reusable = (prompt.len() as u32).saturating_sub(1);
        let hashes = prefix_hashes(prompt);
        let (mut evicted, mut shared) = (false, 0);
        for entry in &self.dropped {
            // Prefix matches are monotone: every point up to the longest shared one matches.
            let n = entry.points.partition_point(|&(len, hash)| {
                (len as usize) < hashes.len() && hashes[len as usize] == hash
            });
            if n == 0 {
                continue;
            }
            // The entry continues past the match at any of its points: the prompt continues
            // state that was dropped.
            shared = shared.max(entry.points[n - 1].0);
            evicted |= entry.points[n - 1].0.min(reusable) > matched;
        }
        (evicted, shared)
    }

    /// Remembers that the path `tokens` lost its state from `from` on: a later prompt that
    /// matches it one token beyond `from` continues dropped state.
    fn remember_dropped(&mut self, tokens: &[u32], from: u32) {
        let first = from as usize + 1;
        if first > tokens.len() {
            return;
        }
        let mut points = Vec::new();
        let mut h = HASH_SEED;
        for (i, &t) in tokens.iter().enumerate() {
            h = hash_step(h, t);
            let len = i + 1;
            if len == first || (len > first && (len % RING_STEP == 0 || len == tokens.len())) {
                points.push((len as u32, h));
            }
        }
        if self.dropped.len() == DROPPED_RING {
            self.dropped.pop_front();
            self.ring_wrapped = true;
        }
        self.dropped.push_back(Dropped { points });
        self.stats.evicted_total += 1;
    }

    /// Eviction rank of a stored conversation: one-shot or stale ones first, then least recently
    /// used.
    fn rank(&self, turns: u32, last_used: u64) -> (bool, u64) {
        let protected = turns >= 2 && self.requests - last_used < PROTECT_REQUESTS;
        (protected, last_used)
    }

    fn drop_branch(&mut self, engine: &mut dyn Engine, index: usize) {
        let b = self.branches.swap_remove(index);
        engine.drop_segment(b.segment.id);
        for c in &b.checkpoints {
            engine.drop_checkpoint(c.id);
        }
        self.remember_dropped(&b.tokens, b.at);
    }

    /// Drops stored conversations, branches (never one in `keep`) and the trunks of idle lanes
    /// other than the selected one, lowest rank first, until `bytes` are freed.
    /// Never a busy lane.
    fn evict_paths(&mut self, engine: &mut dyn Engine, bytes: u64, keep: &[u64]) -> u64 {
        let selected = self.lane;
        let before = engine.allocated();
        loop {
            let freed = before.saturating_sub(engine.allocated());
            if freed >= bytes {
                return freed;
            }
            let branches = self
                .branches
                .iter()
                .enumerate()
                .filter(|(_, b)| !keep.contains(&b.segment.id.0))
                .map(|(i, b)| (self.rank(b.turns, b.last_used), Path::Branch(i)));
            let idle = self
                .trunks
                .iter()
                .enumerate()
                .filter(|&(l, t)| l != selected && !t.busy && !t.tokens.is_empty())
                .map(|(l, t)| (self.rank(t.turns, t.used), Path::Lane(l)));
            match branches.chain(idle).min_by_key(|&(rank, _)| rank) {
                None => return freed,
                Some((_, Path::Branch(i))) => self.drop_branch(engine, i),
                Some((_, Path::Lane(l))) => {
                    let tokens = self.trunks[l].tokens.clone();
                    self.select(engine, l);
                    self.live_mut().reset(engine);
                    self.select(engine, selected);
                    self.remember_dropped(&tokens, 0);
                }
            }
            // What only the dropped path led to can never be attached again.
            self.prune(engine);
        }
    }

    /// Leaves position-bound state at the trunk's end: the deepest checkpoint at or below it
    /// (evicting branches when restoring needs memory), or an empty state.
    fn resume_state(&mut self, engine: &mut dyn Engine) -> Result<(), EngineError> {
        let at = self.live().tokens.len() as u32;
        if let Some(c) = self.live().checkpoint_at_or_below(at) {
            let mut restored = engine.restore(c.id);
            if let Err(EngineError::NeedsMemory { bytes }) = restored
                && self.evict_paths(engine, bytes, &[]) > 0
            {
                restored = engine.restore(c.id);
            }
            match restored {
                Ok(()) => {
                    self.live_mut().truncate(c.position);
                    return Ok(());
                }
                Err(EngineError::NeedsMemory { .. }) => {}
                Err(error) => return Err(error),
            }
        }
        engine.trim(0)?;
        self.live_mut().truncate(0);
        Ok(())
    }

    /// Cuts the trunk to `at`. A tail of at least [`MIN_BRANCH`] tokens becomes a branch (with
    /// the trunk's turn count and the records above `at`); otherwise it is dropped. With
    /// `attach_follows` the tail is always detached (an attach supplies position-bound state
    /// next); otherwise models with such state resume from a checkpoint. Branches in `keep_ids`
    /// are never evicted to find memory. Returns whether the live position-bound state went with
    /// the tail.
    fn cut(
        &mut self,
        engine: &mut dyn Engine,
        at: u32,
        attach_follows: bool,
        keep_ids: &[u64],
    ) -> Result<bool, EngineError> {
        let len = self.live().tokens.len() as u32;
        if at >= len {
            return Ok(false);
        }
        let hybrid = Self::hybrid(engine);
        // Without an attach, a hybrid trunk resumes from the deepest checkpoint at or below `at`
        // (or from 0): the tail is detached there, or the trunk would no longer hold its prefix
        // and the branch would be pruned as an orphan right away (the live Claude Code run: a
        // side request sharing 3 tokens dropped the main conversation).
        // The prompt shares the dropped path up to `shared`: the miss classification counts a
        // continuation of it from there (the re-prefilled `[at, shared)` is not lost).
        let shared = at;
        let at = if hybrid && !attach_follows {
            self.live()
                .checkpoint_at_or_below(at)
                .map_or(0, |c| c.position)
        } else {
            at
        };
        let keep = self.mode == CacheMode::Cached && len - at >= MIN_BRANCH;
        if keep || (attach_follows && hybrid) {
            let mut detached = engine.detach_tail(at);
            if let Err(EngineError::NeedsMemory { bytes }) = detached
                && self.evict_paths(engine, bytes, keep_ids) > 0
            {
                detached = engine.detach_tail(at);
            }
            match detached {
                Ok(segment) => {
                    let trunk = &mut self.trunks[self.lane];
                    let (stay, moved): (Vec<_>, Vec<_>) =
                        trunk.checkpoints.drain(..).partition(|c| c.position <= at);
                    trunk.checkpoints = stay;
                    let (stay, records): (Vec<_>, Vec<_>) =
                        trunk.records.drain(..).partition(|r| r.end <= at);
                    trunk.records = stay;
                    let tokens = trunk.tokens.clone();
                    let schedule = trunk.schedule.clone();
                    let turns = std::mem::take(&mut trunk.turns);
                    trunk.truncate(at);
                    if keep {
                        self.branches.push(Branch {
                            at,
                            tokens: Arc::new(tokens),
                            segment,
                            checkpoints: moved,
                            records,
                            schedule,
                            last_used: self.requests,
                            turns,
                        });
                    } else {
                        engine.drop_segment(segment.id);
                        for c in &moved {
                            engine.drop_checkpoint(c.id);
                        }
                        self.remember_dropped(&tokens, at);
                    }
                    return Ok(hybrid);
                }
                Err(EngineError::NeedsMemory { .. }) if !attach_follows => {}
                Err(error) => return Err(error),
            }
        }
        let dropped = self.live().tokens.clone();
        self.remember_dropped(&dropped, shared);
        let trunk = self.live_mut();
        trunk.retain_checkpoints(engine, at);
        trunk.turns = 0;
        trunk.truncate(at);
        if hybrid {
            self.resume_state(engine)?;
        } else {
            engine.trim(at)?;
        }
        Ok(false)
    }

    /// Attaches the branch with segment `id` at the trunk's end; the trunk takes its turn count
    /// and records. Branches in `keep` are never evicted to find memory. `false` when memory
    /// could not be found.
    fn attach(
        &mut self,
        engine: &mut dyn Engine,
        id: u64,
        keep: &[u64],
    ) -> Result<bool, EngineError> {
        let id = SegmentId(id);
        let mut attached = engine.attach(id);
        if let Err(EngineError::NeedsMemory { bytes }) = attached
            && self.evict_paths(engine, bytes, keep) > 0
        {
            attached = engine.attach(id);
        }
        match attached {
            Ok(()) => {
                let index = self
                    .branches
                    .iter()
                    .position(|b| b.segment.id == id)
                    .expect("kept");
                let b = self.branches.swap_remove(index);
                let trunk = self.live_mut();
                trunk.tokens = Arc::unwrap_or_clone(b.tokens);
                // The holder chain guarantees the trunk's prefix schedule is the branch's.
                trunk.schedule = b.schedule;
                trunk.checkpoints.extend(b.checkpoints);
                trunk.checkpoints.sort_by_key(|c| c.position);
                for record in b.records {
                    add_record(&mut trunk.records, record);
                }
                trunk.turns = b.turns;
                Ok(true)
            }
            Err(EngineError::NeedsMemory { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    /// Drops branches that no path leads to any more (orphans) or that the trunk retraces
    /// entirely (their records then belong to the trunk).
    fn prune(&mut self, engine: &mut dyn Engine) {
        loop {
            let reachable = self.reachable();
            let trunk = &self.live().tokens;
            let retraced = |b: &Branch| trunk.starts_with(&b.tokens);
            let Some(i) =
                (0..self.branches.len()).find(|&i| !reachable[i] || retraced(&self.branches[i]))
            else {
                break;
            };
            if !retraced(&self.branches[i]) {
                self.drop_branch(engine, i);
                continue;
            }
            let b = self.branches.swap_remove(i);
            engine.drop_segment(b.segment.id);
            for c in &b.checkpoints {
                engine.drop_checkpoint(c.id);
            }
            for record in b.records {
                add_record(&mut self.live_mut().records, record);
            }
        }
    }

    /// The mark of a checkpoint position in `prompt`.
    fn mark_of(prompt: &RenderedPrompt, position: u32) -> Mark {
        if position == prompt.system_tools_end {
            return Mark::Anchor;
        }
        if position == prompt.generation_start {
            return Mark::Reply;
        }
        match prompt.messages.iter().find(|m| m.start == position) {
            Some(m) if m.role == Role::User => Mark::User,
            Some(m) if m.role == Role::Tool => Mark::Tool,
            _ if position < prompt.system_tools_end => Mark::Fork,
            _ => Mark::End,
        }
    }

    /// Where a hybrid keeps an extra state when `prompt` left a stored path inside the system prompt
    /// or tools. Agents write the working directory or the date near their end, so sessions share
    /// thousands of tokens but not the mark after them; the next such session resumes here. It is
    /// a planned chunk end, so the plan stays a function of the prompt alone.
    fn fork(prompt: &RenderedPrompt, chunk_ends: &[u32], miss: &MissReport) -> Option<u32> {
        let at = miss.divergence.filter(|&at| at < prompt.system_tools_end)?;
        chunk_ends.iter().copied().filter(|&end| end <= at).max()
    }

    /// Checkpoints to capture during this prefill (hybrids only), at API-neutral marks: the end
    /// of system and tools, each user message with non-tool-result content (tool results are
    /// `Role::Tool` marks whatever the API), the last tool result's start (retried tool calls
    /// resume there), the generation header's start (follow-ups, whose re-rendered reply
    /// diverges right after it) and the prompt end − 1 (retries and regenerations). These
    /// marks end chunks. A function of the prompt only; a request captures the marks above its resume.
    pub fn checkpoint_marks(engine: &dyn Engine, prompt: &RenderedPrompt) -> Vec<u32> {
        if !Self::hybrid(engine) {
            return Vec::new();
        }
        let last_tool = prompt
            .messages
            .iter()
            .rev()
            .find(|m| m.role == Role::Tool)
            .map(|m| m.start);
        let mut at: Vec<u32> = prompt
            .messages
            .iter()
            .filter(|m| m.role == Role::User)
            .map(|m| m.start)
            .chain(last_tool)
            .chain([
                prompt.system_tools_end,
                prompt.generation_start,
                prompt.len().saturating_sub(1),
            ])
            .filter(|&p| p > 0 && p < prompt.len())
            .collect();
        at.sort_unstable();
        at.dedup();
        at
    }

    /// The protected checkpoints of one path: its system + tools anchor, the fork before it, its
    /// newest user message and its newest generation header.
    fn protected_on(&self, checkpoints: &[Checkpoint]) -> [Option<CheckpointId>; 4] {
        let of = |mark: Mark| {
            checkpoints
                .iter()
                .filter(|c| self.marks.get(&c.id) == Some(&mark))
                .max_by_key(|c| c.position)
                .map(|c| c.id)
        };
        [
            of(Mark::Anchor),
            of(Mark::Fork),
            of(Mark::User),
            of(Mark::Reply),
        ]
    }

    /// The checkpoint to drop next, never one in `keep`: unprotected ones by the smallest gap to
    /// their predecessor on their path; then (`protected_too`) protected ones, least recently
    /// used path first (the selected trunk last), so the protected set shrinks to fit.
    /// `(path, index)`.
    fn thinnest(&self, protected_too: bool, keep: &[CheckpointId]) -> Option<(Path, usize)> {
        let trunks = self.trunks.iter().enumerate().map(|(l, t)| {
            let recency = if l == self.lane { u64::MAX } else { t.used };
            (Path::Lane(l), &t.checkpoints, recency)
        });
        let branches = self.branches.iter().enumerate();
        let paths =
            trunks.chain(branches.map(|(i, b)| (Path::Branch(i), &b.checkpoints, b.last_used)));
        // `((protected, path recency, gap), path, index)`; the smallest key goes first.
        type Candidate = ((bool, u64, u32), Path, usize);
        let mut best: Option<Candidate> = None;
        for (owner, checkpoints, recency) in paths {
            let protected = self.protected_on(checkpoints);
            let mut previous = 0;
            for (i, c) in checkpoints.iter().enumerate() {
                let gap = c.position.saturating_sub(previous);
                previous = c.position;
                if keep.contains(&c.id) {
                    continue;
                }
                let key = if protected.contains(&Some(c.id)) {
                    if !protected_too {
                        continue;
                    }
                    (true, recency, gap)
                } else {
                    (false, 0, gap)
                };
                if best.as_ref().is_none_or(|(k, _, _)| key < *k) {
                    best = Some((key, owner, i));
                }
            }
        }
        best.map(|(_, owner, i)| (owner, i))
    }

    /// Drops checkpoints of any path, the thinnest first ([`Self::thinnest`]), until `bytes` are
    /// freed; returns the bytes freed.
    fn thin(
        &mut self,
        engine: &mut dyn Engine,
        bytes: u64,
        protected_too: bool,
        keep: &[CheckpointId],
    ) -> u64 {
        let mut freed = 0;
        while freed < bytes
            && let Some((path, i)) = self.thinnest(protected_too, keep)
        {
            let c = match path {
                Path::Lane(l) => self.trunks[l].checkpoints.remove(i),
                Path::Branch(b) => self.branches[b].checkpoints.remove(i),
            };
            engine.drop_checkpoint(c.id);
            freed += c.bytes;
        }
        freed
    }

    /// Every stored checkpoint: every lane's trunk's and the branches'.
    fn all_checkpoints(&self) -> impl Iterator<Item = &Checkpoint> {
        self.trunks
            .iter()
            .flat_map(|t| &t.checkpoints)
            .chain(self.branches.iter().flat_map(|b| &b.checkpoints))
    }

    /// Bytes of the stored checkpoints (every lane's and the branches').
    fn checkpoint_bytes(&self) -> u64 {
        self.all_checkpoints().map(|c| c.bytes).sum()
    }

    /// Before a capture: the planned captures (positions with their marks) that fit the
    /// checkpoint budget. Each capture that would exceed it first drops the unprotected
    /// checkpoint with the smallest gap; with none left, a capture of an unprotected mark (last
    /// tool result, prompt end − 1) is skipped. Captures of protected marks (system + tools,
    /// user messages, the generation header) are kept: `commit` then shrinks the protected set
    /// to fit.
    fn admit_captures(
        &mut self,
        engine: &mut dyn Engine,
        prompt: &RenderedPrompt,
        planned: Vec<u32>,
    ) -> Vec<u32> {
        let each = engine.info().recurrent_bytes;
        let limit = engine.budget().state_capacity_bytes / CHECKPOINT_SHARE;
        let mut total = self.checkpoint_bytes();
        let mut admitted = Vec::new();
        for position in planned {
            total -= self.thin(engine, (total + each).saturating_sub(limit), false, &[]);
            let protected = matches!(
                Self::mark_of(prompt, position),
                Mark::Anchor | Mark::Fork | Mark::User | Mark::Reply
            );
            if total + each <= limit || protected {
                total += each;
                admitted.push(position);
            }
        }
        admitted
    }

    /// Places replies recorded since the last call on the path holding their tokens; a reply
    /// no stored path holds is dropped.
    fn adopt_records(&mut self) {
        let pending = self
            .ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_pending();
        for (tokens, record) in pending {
            let end = record.end as usize;
            let holds = |path: &[u32]| path.len() >= end && path[..end] == tokens[..];
            if let Some(t) = self.trunks.iter_mut().find(|t| holds(&t.tokens)) {
                add_record(&mut t.records, record);
            } else if let Some(b) = self
                .branches
                .iter_mut()
                .find(|b| (b.at as usize) < end && holds(&b.tokens))
            {
                add_record(&mut b.records, record);
            }
        }
    }

    /// Places pending replies, then publishes the paths that carry records to the ledger the
    /// renderer splices from.
    fn publish_records(&mut self) {
        self.adopt_records();
        let mut paths = Vec::new();
        for t in self.trunks.iter().filter(|t| !t.records.is_empty()) {
            paths.push(HeldPath {
                tokens: Arc::new(t.tokens.clone()),
                records: t.records.clone(),
            });
        }
        for b in self.branches.iter().filter(|b| !b.records.is_empty()) {
            paths.push(HeldPath {
                tokens: b.tokens.clone(),
                records: b.records.clone(),
            });
        }
        self.ledger
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .publish(paths);
    }

    fn refresh_stats(&mut self) {
        let live: Vec<CheckpointId> = self.all_checkpoints().map(|c| c.id).collect();
        self.marks.retain(|id, _| live.contains(id));
        let live_tokens = self.trunks.iter().map(|t| t.tokens.len() as u32).sum();
        let (count, bytes) = self
            .all_checkpoints()
            .fold((0, 0), |(n, b), c| (n + 1, b + c.bytes));
        let trunk_records: usize = self.trunks.iter().map(|t| t.records.len()).sum();
        let s = &mut self.stats;
        s.live_tokens = live_tokens;
        s.branches = self.branches.len() as u32;
        s.branch_tokens = self
            .branches
            .iter()
            .map(|b| u64::from(b.segment.end - b.segment.start))
            .sum();
        s.buffer_bytes = self.branches.iter().map(|b| b.segment.bytes).sum();
        s.checkpoints = count;
        s.checkpoint_bytes = bytes;
        s.ring_wrapped = self.ring_wrapped;
        s.records =
            (trunk_records + self.branches.iter().map(|b| b.records.len()).sum::<usize>()) as u32;
    }

    /// Engine failure during a move: drop everything (the state is unknown). `reset_all` also
    /// clears an engine poisoned by the failed move.
    fn fail(&mut self, engine: &mut dyn Engine, error: EngineError) -> EngineError {
        self.clear(engine);
        engine.reset_all();
        engine.select(self.lane);
        error
    }

    /// Frees stored state, aiming for `bytes`: conversations by rank, then any lane's or branch's
    /// checkpoints; never the path `protect` would reuse (its whole holder chain) nor the
    /// checkpoint it would resume from. A running request loses no state it needs: its live
    /// state is past every checkpoint. Returns the bytes freed.
    pub fn evict(
        &mut self,
        engine: &mut dyn Engine,
        bytes: u64,
        protect: Option<&RenderedPrompt>,
    ) -> u64 {
        let plan = protect.map(|p| self.lookup(engine, &p.tokens));
        let (chain, resume) = plan.map_or((Vec::new(), None), |p| (p.chain, Some(p.resume)));
        let resumed: Vec<CheckpointId> = std::iter::once(&self.live().checkpoints)
            .chain(
                chain
                    .iter()
                    .filter_map(|&id| self.branch(id))
                    .map(|b| &b.checkpoints),
            )
            .flatten()
            .filter(|c| Some(c.position) == resume)
            .map(|c| c.id)
            .collect();
        let mut freed = self.evict_paths(engine, bytes, &chain);
        freed += self.thin(engine, bytes.saturating_sub(freed), true, &resumed);
        self.refresh_stats();
        freed
    }

    /// Captures the live state at a mark of `prompt`. A checkpoint only saves later work: when
    /// memory for it cannot be found it is skipped.
    pub fn capture(
        &mut self,
        engine: &mut dyn Engine,
        prompt: &RenderedPrompt,
    ) -> Result<(), EngineError> {
        loop {
            match engine.checkpoint() {
                Ok(c) => {
                    self.marks.insert(c.id, Self::mark_of(prompt, c.position));
                    self.live_mut().add_checkpoint(c);
                    return Ok(());
                }
                Err(EngineError::NeedsMemory { bytes }) => {
                    if self.evict(engine, bytes, None) == 0 {
                        return Ok(());
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }

    /// Switches the live state to the closest stored path, limits growth to `total` and plans
    /// the prefill of the rest.
    pub fn prepare(
        &mut self,
        engine: &mut dyn Engine,
        prompt: &RenderedPrompt,
        total: u32,
    ) -> Result<Prepared, EngineError> {
        self.requests += 1;
        engine.set_limit(total)?;
        self.adopt_records();
        let len = prompt.len();
        if self.mode == CacheMode::Off {
            self.live_mut().reset(engine);
            let miss = miss::classify(
                prompt,
                Found {
                    disabled: true,
                    ..Found::default()
                },
            );
            return self.prepared(engine, prompt, 0, miss);
        }
        let plan = self.lookup(engine, &prompt.tokens);
        // The stored path's tokens exist nowhere else once the switch moves state: keep them now.
        let excerpt = plan.diverges.then(|| {
            let stored = match plan.chain.last() {
                Some(id) => self.branch(*id).map(|b| &b.tokens[..]),
                None => Some(&self.live().tokens[..]),
            };
            Arc::new(Excerpt::at(
                stored.unwrap_or(&[]),
                &prompt.tokens,
                plan.matched,
            ))
        });
        let matched = plan.matched.min(len.saturating_sub(1));
        let (evicted, dropped_shared) = self.scan_dropped(&prompt.tokens, plan.matched);

        let mut stateless = false;
        for (k, id) in plan.chain.iter().enumerate() {
            // The rest of the chain must survive this step's memory search.
            let keep = &plan.chain[k..];
            let Some(at) = self.branch(*id).map(|b| b.at) else {
                break;
            };
            stateless = match self.cut(engine, at, true, keep) {
                Ok(stateless) => stateless,
                // No memory to move the tail out without evicting the chain: stop the switch.
                Err(EngineError::NeedsMemory { .. }) => break,
                Err(e) => return Err(self.fail(engine, e)),
            };
            if self.live().tokens.len() as u32 != at
                || !self
                    .attach(engine, *id, keep)
                    .map_err(|e| self.fail(engine, e))?
            {
                break;
            }
            stateless = false;
        }
        // The request continues the conversation it resumed when it extends that whole path;
        // the turn count, which moved with the state through the switch, grows at commit.
        let shared = common(&self.live().tokens, &prompt.tokens);
        self.live_mut().continues = shared as usize >= self.live().tokens.len();
        // Cut to what the trunk really shares with the prompt: a switch that stopped early (no
        // memory for an attach) leaves a different path than the plan's.
        let shared = shared.min(matched);
        if (self.live().tokens.len() as u32) > shared {
            stateless |= self
                .cut(engine, shared, false, &[])
                .map_err(|e| self.fail(engine, e))?;
        }
        if stateless {
            self.resume_state(engine)
                .map_err(|e| self.fail(engine, e))?;
        }
        let resume = self.live().tokens.len() as u32;
        self.live_mut().retain_checkpoints(engine, resume);
        self.prune(engine);
        let found = Found {
            matched,
            resume,
            diverges: plan.diverges,
            evicted,
            disabled: false,
            shared: plan.matched.max(dropped_shared),
            ring_wrapped: self.ring_wrapped,
        };
        let miss = miss::classify(prompt, found);
        let mut prepared = self.prepared(engine, prompt, resume, miss)?;
        prepared.excerpt = excerpt;
        Ok(prepared)
    }

    fn prepared(
        &mut self,
        engine: &mut dyn Engine,
        prompt: &RenderedPrompt,
        resume: u32,
        miss: MissReport,
    ) -> Result<Prepared, EngineError> {
        self.stats.prompt_tokens_total += u64::from(prompt.len());
        self.stats.cached_tokens_total += u64::from(miss.cached);
        self.stats.unreused_tokens_total += u64::from(miss.unreused);
        self.stats.last = Some(miss);
        self.refresh_stats();
        let marks = Self::checkpoint_marks(engine, prompt);
        let chunk_ends = chunks::above(&chunks::plan(engine.info(), prompt, &marks), resume);
        self.live_mut().planned = Some((resume, chunk_ends.clone()));
        let mut wanted: Vec<u32> = marks.iter().copied().filter(|&m| m > resume).collect();
        if Self::hybrid(engine)
            && let Some(fork) = Self::fork(prompt, &chunk_ends, &miss)
            && !wanted.contains(&fork)
        {
            wanted.push(fork);
            wanted.sort_unstable();
        }
        // The live state already sits at a mark (a tool result right after the reply): capture
        // it now, before prefill moves past it.
        let at_mark = self.mode == CacheMode::Cached
            && marks.contains(&resume)
            && engine.len() == resume
            && !self.live().checkpoints.iter().any(|c| c.position == resume);
        if at_mark {
            wanted.insert(0, resume);
        }
        let mut checkpoints = self.admit_captures(engine, prompt, wanted);
        if checkpoints.first() == Some(&resume) {
            checkpoints.remove(0);
            self.capture(engine, prompt)?;
        }
        self.refresh_stats();
        Ok(Prepared {
            resume,
            chunk_ends,
            checkpoints,
            miss,
            excerpt: None,
        })
    }

    /// Sheds stored state under memory pressure; the live state only when `idle`.
    pub fn on_pressure(&mut self, engine: &mut dyn Engine, level: Pressure, idle: bool) {
        self.stats.pressure_events += 1;
        match level {
            Pressure::Warning => {
                let branches: u64 = self.branches.iter().map(Branch::bytes).sum();
                self.evict_paths(engine, branches.div_ceil(2), &[]);
            }
            Pressure::Critical => {
                self.evict_paths(engine, u64::MAX, &[]);
                // Every remaining conversation keeps the one checkpoint nearest its end.
                let last = self.trunks.iter().filter_map(|t| t.checkpoints.last());
                let last: Vec<CheckpointId> = last.map(|c| c.id).collect();
                self.thin(engine, u64::MAX, true, &last);
                if idle {
                    self.live_mut().reset(engine);
                }
            }
        }
        self.refresh_stats();
        self.publish_records();
    }

    /// Records a finished request: the engine holds `committed[..target]` (possibly more); the
    /// trunk is cut to a prefix of `committed`. Returns its length.
    pub fn commit(
        &mut self,
        engine: &mut dyn Engine,
        prompt: &RenderedPrompt,
        committed: &[u32],
        target: u32,
    ) -> u32 {
        let reached = if engine.trim(target).is_ok() {
            target
        } else if let Some(c) = self.live().checkpoint_at_or_below(target)
            && engine.restore(c.id).is_ok()
        {
            c.position
        } else {
            engine.reset();
            0
        };
        // The forward passes this request ran: the planned chunks it committed, then one
        // decode step per position from the last prompt token on.
        let trunk = self.live_mut();
        let held = trunk.tokens.len() as u32;
        let (_, ends) = trunk.planned.take().unwrap_or_default();
        let decode_from = prompt.len().saturating_sub(1);
        schedule::push_chunks(
            &mut trunk.schedule,
            ends.into_iter()
                .filter(|&e| e > held && e <= target.min(decode_from)),
        );
        if target > decode_from {
            schedule::push_steps(&mut trunk.schedule, target);
        }
        let ran = schedule::len(&trunk.schedule) as usize;
        debug_assert!(
            ran >= reached as usize,
            "every held position has a forward pass"
        );
        // The trunk held a prefix of `committed`; records above `reached` lose their tokens.
        trunk.tokens = committed[..ran].to_vec();
        trunk.truncate(reached);
        trunk.turns = if trunk.continues { trunk.turns + 1 } else { 1 };
        trunk.retain_checkpoints(engine, reached);
        let limit = engine.budget().state_capacity_bytes / CHECKPOINT_SHARE;
        let over = self.checkpoint_bytes().saturating_sub(limit);
        self.thin(engine, over, true, &[]);
        self.prune(engine);
        if self.mode == CacheMode::Off {
            self.live_mut().reset(engine);
        }
        self.adopt_records();
        self.refresh_stats();
        self.publish_records();
        self.live().tokens.len() as u32
    }

    /// Forgets all state, every lane's (after an engine error or a panic, or `mrun run`'s
    /// `/clear`).
    pub fn clear(&mut self, engine: &mut dyn Engine) {
        let selected = self.lane;
        for lane in 0..self.lanes() {
            self.select(engine, lane);
            self.live_mut().reset(engine);
        }
        self.select(engine, selected);
        for b in self.branches.drain(..) {
            engine.drop_segment(b.segment.id);
            for c in &b.checkpoints {
                engine.drop_checkpoint(c.id);
            }
        }
        self.dropped.clear();
        self.ring_wrapped = false;
        self.marks.clear();
        self.refresh_stats();
        self.publish_records();
    }

    /// `mrun cache clear`: drops every branch, checkpoint and the live state.
    pub fn clear_cache(&mut self, engine: &mut dyn Engine) -> ClearReport {
        let branches_dropped = self.branches.len() as u32;
        let before = engine.allocated();
        self.clear(engine);
        ClearReport {
            branches_dropped,
            bytes_freed: before.saturating_sub(engine.allocated()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protection_needs_two_turns_and_expires_after_sixteen_requests() {
        let mut store = PrefixStore::new(CacheMode::Cached);
        store.requests = 10;
        assert_eq!(store.rank(1, 10), (false, 10), "one turn");
        assert_eq!(store.rank(2, 10), (true, 10));
        store.requests = 10 + PROTECT_REQUESTS - 1;
        assert!(store.rank(2, 10).0, "still within the window");
        store.requests = 10 + PROTECT_REQUESTS;
        assert!(!store.rank(2, 10).0, "expired");
    }

    #[test]
    fn the_dropped_ring_wraps_and_measures_shared_prefixes() {
        let mut store = PrefixStore::new(CacheMode::Cached);
        let path: Vec<u32> = (0..1000).collect();
        store.remember_dropped(&path, 100);
        let points: Vec<u32> = store.dropped[0].points.iter().map(|p| p.0).collect();
        assert_eq!(points, [101, 256, 512, 768, 1000]);
        // Shares 600 tokens: evicted past a match of 50, shared to the 512 point.
        let mut prompt: Vec<u32> = (0..600).collect();
        prompt.push(7);
        assert_eq!(store.scan_dropped(&prompt, 50), (true, 512));
        // Past the drop point but short of what the dropped path still shares: evicted.
        assert_eq!(store.scan_dropped(&prompt, 200), (true, 512));
        // Past every point the prompt shares: not evicted, still shared.
        assert_eq!(store.scan_dropped(&prompt, 512), (false, 512));
        assert_eq!(store.scan_dropped(&[5, 6], 0), (false, 0));
        assert!(!store.ring_wrapped);
        for n in 0..DROPPED_RING as u32 {
            store.remember_dropped(&[n + 5000, 1], 0);
        }
        assert!(store.ring_wrapped, "the first entry was overwritten");
        assert_eq!(store.dropped.len(), DROPPED_RING);
        assert_eq!(store.scan_dropped(&prompt, 50), (false, 0));
    }
}

#[cfg(test)]
mod lane_tests {
    //! One trunk per lane in one store.
    use super::*;
    use crate::chat::splice::{Reply, ReplyParts};
    use crate::chat::tokenizer::test_support::byte_tokenizer;
    use crate::runtime::generate::{FinishReason, GenerateRequest, generate};
    use crate::runtime::pressure::PressureGauge;
    use crate::runtime::scripted::ScriptedEngine;

    fn run(engine: &mut ScriptedEngine, store: &mut PrefixStore, lane: usize, prompt: &[u32]) {
        run_prompt(
            engine,
            store,
            lane,
            RenderedPrompt::from_tokens(prompt.to_vec()),
        );
    }

    fn run_prompt(
        engine: &mut ScriptedEngine,
        store: &mut PrefixStore,
        lane: usize,
        prompt: RenderedPrompt,
    ) -> FinishReason {
        store.select(engine, lane);
        store.set_busy(lane, true);
        let tokenizer = byte_tokenizer();
        let request = GenerateRequest::new(prompt, 3);
        let finished = generate(
            engine,
            store,
            &mut tokenizer.stream(),
            request,
            &mut Vec::new(),
            &PressureGauge::default(),
        );
        store.set_busy(lane, false);
        store.assert_invariants(engine);
        finished.reason
    }

    const RB: u64 = 2_000;

    fn hybrid_lanes(capacity: Option<u64>) -> (ScriptedEngine, PrefixStore) {
        let mut engine = ScriptedEngine::new_hybrid(vec![7, 8, 9], 100_000, RB).with_lanes(2);
        if let Some(bytes) = capacity {
            engine = engine.with_state_capacity_bytes(bytes);
        }
        let mut store = PrefixStore::new(CacheMode::Cached);
        store.set_lanes(2);
        (engine, store)
    }

    /// `tokens` with a system prompt of `system` tokens (a protected checkpoint).
    fn with_system(tokens: Vec<u32>, system: u32) -> RenderedPrompt {
        let mut prompt = RenderedPrompt::from_tokens(tokens);
        prompt.system_tools_end = system;
        prompt
    }

    fn lanes(capacity: u32) -> (ScriptedEngine, PrefixStore) {
        let engine = ScriptedEngine::new(vec![7, 8, 9], capacity).with_lanes(2);
        let mut store = PrefixStore::new(CacheMode::Cached);
        store.set_lanes(2);
        (engine, store)
    }

    #[test]
    fn a_reply_on_an_idle_lane_is_spliced_from_there() {
        let (mut engine, mut store) = lanes(100_000);
        let a: Vec<u32> = (100..900).collect();
        let b: Vec<u32> = (2_000..2_600).collect();
        run(&mut engine, &mut store, 0, &a);
        run(&mut engine, &mut store, 1, &b);
        // Lane 0's reply is recorded while lane 1 is selected: it lands on lane 0's trunk.
        store.ledger().lock().unwrap().record(Reply {
            prompt: a.clone(),
            generation_start: 790,
            generated: vec![7, 8],
            eos: 1,
            canonical: ReplyParts::of_message(&[]).canonical(&[]),
        });
        run(&mut engine, &mut store, 1, &[&b[..], &[5]].concat());
        assert_eq!(store.stats().records, 1, "kept on lane 0's trunk");
        // Lane 0: its prompt and two fed tokens; lane 1 (its script ended): its prompt.
        assert_eq!(
            store.stats().live_tokens as usize,
            a.len() + 2 + b.len() + 1
        );
    }

    #[test]
    fn the_free_lane_is_the_one_holding_the_prompt_else_an_empty_one() {
        let (mut engine, mut store) = lanes(100_000);
        let a: Vec<u32> = (100..900).collect();
        run(&mut engine, &mut store, 0, &a);
        let follow_up = [&a[..], &[7, 8, 9, 1]].concat();
        assert_eq!(
            store.best_lane(&engine, &follow_up, &[0, 1]),
            0,
            "its own conversation"
        );
        let other: Vec<u32> = (3_000..3_400).collect();
        assert_eq!(
            store.best_lane(&engine, &other, &[0, 1]),
            1,
            "an empty lane over a full one"
        );
        assert_eq!(store.best_lane(&engine, &other, &[0]), 0);
    }

    #[test]
    fn memory_is_found_in_idle_lanes_after_branches_never_in_busy_ones() {
        let (mut engine, mut store) = lanes(2_000);
        let a: Vec<u32> = (100..1_000).collect();
        run(&mut engine, &mut store, 0, &a);
        // Lane 1 needs more than what is free beside lane 0's idle state: lane 0 is shed.
        let b: Vec<u32> = (2_000..3_500).collect();
        run(&mut engine, &mut store, 1, &b);
        store.select(&mut engine, 0);
        assert_eq!(engine.len(), 0, "the idle lane gave its memory");
        // A busy lane keeps its state.
        store.select(&mut engine, 1);
        let held = engine.len();
        assert!(held > 0);
        store.set_busy(1, true);
        store.select(&mut engine, 0);
        assert_eq!(store.evict_paths(&mut engine, u64::MAX, &[]), 0);
        store.select(&mut engine, 1);
        assert_eq!(engine.len(), held, "never a busy lane");
    }

    #[test]
    fn a_lane_finds_memory_in_a_busy_lanes_checkpoints_and_skips_its_own_capture() {
        let first: Vec<u32> = (100..1_500).collect();
        let second: Vec<u32> = (2_000..4_000).collect();
        let both = |capacity: Option<u64>| {
            let (mut engine, mut store) = hybrid_lanes(capacity);
            run(&mut engine, &mut store, 0, &first);
            assert_eq!(store.stats().checkpoints, 1);
            store.set_busy(0, true);
            let prompt = RenderedPrompt::from_tokens(second.clone());
            let reason = run_prompt(&mut engine, &mut store, 1, prompt);
            (engine, store, reason)
        };
        let (engine, store, _) = both(None);
        assert_eq!(store.stats().checkpoints, 2);
        // Room for both conversations, but for neither checkpoint.
        let (mut engine, mut store, reason) = both(Some(engine.allocated() - 2 * RB));
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(store.stats().checkpoints, 0);
        store.select(&mut engine, 0);
        assert!(
            engine.tokens().starts_with(&first),
            "the busy lane keeps its state"
        );
    }

    #[test]
    fn the_free_lane_is_the_one_that_can_resume_not_the_one_that_only_matches() {
        let (mut engine, mut store) = hybrid_lanes(None);
        let on = |tail: u32| with_system((100..1_600).chain(tail..tail + 200).collect(), 1_500);
        run_prompt(&mut engine, &mut store, 0, on(5_000));
        run_prompt(&mut engine, &mut store, 1, on(6_000));
        let next = on(7_000).tokens;
        assert_eq!(
            store.best_lane(&engine, &next, &[0, 1]),
            0,
            "both resume at the system prompt: the least recently used"
        );
        store.trunks[0].retain_checkpoints(&mut engine, 0);
        assert_eq!(store.best_lane(&engine, &next, &[0, 1]), 1);
    }

    #[test]
    fn eviction_drops_the_checkpoint_worth_least_and_keeps_the_anchor() {
        let (mut engine, mut store) = hybrid_lanes(None);
        let prompt = with_system((100..1_600).collect(), 300);
        run_prompt(&mut engine, &mut store, 0, prompt);
        let at = |s: &PrefixStore| {
            s.checkpoints()
                .iter()
                .map(|c| c.position)
                .collect::<Vec<_>>()
        };
        assert_eq!(at(&store), [300, 1_499]);
        assert_eq!(store.evict(&mut engine, 1, None), RB);
        assert_eq!(at(&store), [300]);
    }

    #[test]
    fn a_protected_branch_outlives_an_idle_one_shot_lane() {
        let (mut engine, mut store) = lanes(100_000);
        let main: Vec<u32> = (100..1_000).collect();
        run(&mut engine, &mut store, 0, &main);
        run(
            &mut engine,
            &mut store,
            0,
            &[&main[..], &[7, 8, 5]].concat(),
        );
        let sub: Vec<u32> = (3_000..3_400).collect();
        run(&mut engine, &mut store, 0, &sub);
        assert_eq!(store.turns(), (1, vec![2]), "the main turn is a branch");
        let title: Vec<u32> = (5_000..5_500).collect();
        run(&mut engine, &mut store, 1, &title);
        store.select(&mut engine, 0);
        assert!(store.evict(&mut engine, 1, None) > 0);
        assert_eq!(store.turns(), (1, vec![2]), "it stays");
        store.select(&mut engine, 1);
        assert_eq!(engine.len(), 0, "the title's lane went");
    }

    #[test]
    fn without_a_cache_a_new_request_leaves_the_other_lanes_alone() {
        let mut engine = ScriptedEngine::new(vec![7, 8, 9], 100_000).with_lanes(2);
        let mut store = PrefixStore::new(CacheMode::Off);
        store.set_lanes(2);
        // Lane 0 is in the middle of its prompt.
        store.set_busy(0, true);
        let prompt = RenderedPrompt::from_tokens((0..500).collect());
        store.prepare(&mut engine, &prompt, 510).unwrap();
        engine
            .prefill_chunk(&prompt.tokens, &Default::default())
            .unwrap();
        run(&mut engine, &mut store, 1, &[1, 2, 3]);
        store.select(&mut engine, 0);
        assert_eq!(engine.len(), 500);
    }
}
