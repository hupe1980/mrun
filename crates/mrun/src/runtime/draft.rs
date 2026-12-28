//! Speculative decoding's runtime side: the prompt-lookup [`Drafter`] and the [`Pace`]
//! that decides how much of a draft pays on this request.
//!
//! Agents resend their history, so the prompt holds the files and replies a reply copies from.
//! The drafter finds the latest, longest earlier occurrence of the text's end in the prompt and
//! the reply so far and proposes what followed. Whatever it proposes, the engine's verify keeps
//! only what plain decoding would produce: the drafter and the pace trade speed, never output.

use std::collections::HashMap;
use std::time::Duration;

/// Positions kept per 2-gram (the latest).
const CANDIDATES: usize = 8;
/// Longest backward match measured.
const MATCH_LIMIT: usize = 32;

/// The latest positions of one 2-gram, oldest first (a ring of [`CANDIDATES`]).
#[derive(Clone, Copy, Default)]
struct Slots {
    ends: [u32; CANDIDATES],
    len: u8,
    next: u8,
}

impl Slots {
    fn push(&mut self, end: u32) {
        self.ends[self.next as usize] = end;
        self.next = (self.next + 1) % CANDIDATES as u8;
        self.len = (self.len + 1).min(CANDIDATES as u8);
    }

    /// Newest first.
    fn latest(&self) -> impl Iterator<Item = u32> + '_ {
        (1..=self.len as usize)
            .map(move |back| self.ends[(self.next as usize + CANDIDATES - back) % CANDIDATES])
    }
}

/// Prompt lookup over the prompt and the reply so far.
pub struct Drafter {
    tokens: Vec<u32>,
    /// 2-gram → the positions of its second token.
    index: HashMap<u64, Slots>,
}

impl std::fmt::Debug for Drafter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Drafter")
            .field("tokens", &self.tokens.len())
            .field("keys", &self.index.len())
            .finish()
    }
}

fn key(a: u32, b: u32) -> u64 {
    (u64::from(a) << 32) | u64::from(b)
}

impl Drafter {
    pub fn new(prompt: &[u32]) -> Self {
        let mut drafter = Self {
            tokens: Vec::with_capacity(prompt.len() + 1024),
            index: HashMap::with_capacity(prompt.len()),
        };
        for &token in prompt {
            drafter.push(token);
        }
        drafter
    }

    /// Appends a committed token.
    pub fn push(&mut self, token: u32) {
        if let Some(&before) = self.tokens.last() {
            let end = self.tokens.len() as u32;
            self.index.entry(key(before, token)).or_default().push(end);
        }
        self.tokens.push(token);
    }

    /// The longest earlier match of the text's end (at least 2 tokens; the newest wins a tie).
    pub fn find(&self) -> Option<Match> {
        let n = self.tokens.len();
        if n < 2 {
            return None;
        }
        let slots = self
            .index
            .get(&key(self.tokens[n - 2], self.tokens[n - 1]))?;
        let mut best: Option<Match> = None;
        for end in slots.latest().map(|e| e as usize) {
            // The end itself, and matches with nothing after them, propose nothing.
            if end + 1 >= n {
                continue;
            }
            let matched = (0..MATCH_LIMIT.min(end + 1))
                .take_while(|&back| self.tokens[end - back] == self.tokens[n - 1 - back])
                .count();
            if best.is_none_or(|b| matched > b.matched) {
                best = Some(Match { end, matched });
            }
        }
        best
    }

    /// Up to `len` tokens that followed `found`.
    pub fn draft(&self, found: Match, len: usize) -> Vec<u32> {
        // Image tokens are inputs only: a draft ends before one.
        self.tokens[found.end + 1..]
            .iter()
            .copied()
            .take(len)
            .take_while(|&t| !crate::chat::media::is_image(t))
            .collect()
    }
}

/// An earlier occurrence of the text's end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Match {
    /// Position of its last token.
    end: usize,
    /// Tokens that match, up to [`MATCH_LIMIT`].
    pub matched: usize,
}

/// Where a draft comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Prompt lookup, with the number of matching tokens.
    Lookup(usize),
    /// The engine's drafter model.
    Model,
}

/// Longest draft with a cost of its own; an engine verifies at most this many.
const LONGEST: usize = 7;
/// Match lengths from which a longer class of lookups begins.
const CLASSES: [usize; 3] = [3, 5, 9];
/// Expected chance that a drafted token is kept: per class of lookup, then the drafter model.
const CHANCE: [f64; 5] = [0.35, 0.5, 0.7, 0.85, 0.75];
/// Drafted tokens the expectation counts as, and the most a class remembers.
const EXPECTED: f64 = 6.0;
const REMEMBERED: f64 = 24.0;
/// How far a refused class returns to its expectation each time, so that it is tried again.
const RETURN: f64 = 0.01;
/// Expected cost of a round in plain steps, without and with a plain step before it (whose next
/// step is under way already), and of each drafted token.
const ROUND: [f64; 2] = [0.9, 1.9];
const TOKEN: f64 = 0.25;
/// Weight of a new time in the moving ones, and what a neighbouring length takes of it.
const WEIGHT: f64 = 0.3;
const NEAR: f64 = 0.6;

/// How much of a draft pays on this request. It learns how long a plain step and a round with each
/// draft length take, and how often each [`Source`]'s tokens are kept, and drafts the length with
/// the most expected tokens per second, or none when a plain step has more.
#[derive(Debug)]
pub struct Pace {
    /// Seconds of a plain step.
    step: Option<f64>,
    /// Cost of a round in plain steps, by source (lookup, model), by whether a plain step came
    /// before it, and by drafted tokens.
    cost: [[[f64; LONGEST + 1]; 2]; 2],
    /// Drafted tokens per class that were kept, and that were decided.
    kept: [(f64, f64); CHANCE.len()],
    /// The last round was a plain step.
    after_step: bool,
}

impl Default for Pace {
    fn default() -> Self {
        let cost = ROUND.map(|round| std::array::from_fn(|n| round + TOKEN * n as f64));
        Self {
            step: None,
            cost: [cost; 2],
            kept: CHANCE.map(|p| (p * EXPECTED, EXPECTED)),
            after_step: false,
        }
    }
}

impl Source {
    fn class(self) -> usize {
        match self {
            Self::Lookup(matched) => CLASSES.iter().filter(|&&from| matched >= from).count(),
            Self::Model => CHANCE.len() - 1,
        }
    }
}

impl Pace {
    /// Whether drafting may start: once a plain step has set the time to beat.
    pub fn ready(&self) -> bool {
        self.step.is_some()
    }

    /// The draft length up to `max` that pays best, with its expected speed over plain decoding;
    /// `None` when none pays.
    pub fn choose(&mut self, source: Source, max: usize) -> Option<(usize, f64)> {
        let class = source.class();
        let cost = &self.cost[usize::from(source == Source::Model)][usize::from(self.after_step)];
        let (kept, decided) = self.kept[class];
        let chance = kept / decided;
        let (mut tokens, mut all) = (1.0, 1.0);
        let mut best = None;
        for (n, cost) in cost.iter().enumerate().take(max + 1).skip(1) {
            all *= chance;
            tokens += all;
            let gain = tokens / cost;
            if gain > best.map_or(1.0, |(_, g)| g) {
                best = Some((n, gain));
            }
        }
        if best.is_none() {
            self.kept[class].0 += RETURN * (CHANCE[class] * decided - kept);
        }
        best
    }

    /// A plain step of `took`.
    pub fn plain(&mut self, took: Duration) {
        let took = took.as_secs_f64();
        // The step after a round could not start early: it says nothing about the others.
        if took > 0.0 && (self.after_step || self.step.is_none()) {
            self.step = Some(self.step.map_or(took, |step| mix(step, took)));
        }
        self.after_step = true;
    }

    /// A round that kept `kept` of `drafted` tokens in `took`.
    pub fn round(&mut self, source: Source, drafted: usize, kept: usize, took: Duration) {
        let (before, now) = &mut self.kept[source.class()];
        *before += kept as f64;
        // What follows the first wrong token is undecided.
        *now += (kept + 1).min(drafted) as f64;
        if *now > REMEMBERED {
            *before *= REMEMBERED / *now;
            *now = REMEMBERED;
        }
        let cost =
            &mut self.cost[usize::from(source == Source::Model)][usize::from(self.after_step)];
        self.after_step = false;
        let (Some(step), took) = (self.step, took.as_secs_f64()) else {
            return;
        };
        let drafted = drafted.min(LONGEST);
        let off = mix(cost[drafted], took / step) - cost[drafted];
        for (n, cost) in cost.iter_mut().enumerate() {
            *cost += off * NEAR.powi(n.abs_diff(drafted) as i32);
        }
    }
}

/// The moving average with a new `sample`, of which an outlier counts as twice the average.
fn mix(average: f64, sample: f64) -> f64 {
    average + WEIGHT * (sample.min(2.0 * average) - average)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Up to `max` tokens after the text's end.
    fn draft(d: &Drafter, max: usize) -> Vec<u32> {
        d.find().map_or_else(Vec::new, |found| d.draft(found, max))
    }

    #[test]
    fn drafts_stop_before_image_tokens() {
        let key = crate::chat::media::FIRST_KEY;
        // "a b" then an image, later "a b" again: the continuation would be the image.
        let d = Drafter::new(&[1, 2, key, key + 1, 3, 1, 2]);
        assert!(draft(&d, 4).is_empty(), "no image token is ever drafted");
        let d = Drafter::new(&[1, 2, 7, key, 3, 1, 2]);
        assert_eq!(draft(&d, 4), [7]);
    }

    #[test]
    fn a_copy_is_found_and_continued() {
        let d = Drafter::new(&[1, 2, 3, 4, 5, 6, 9, 1, 2, 3]);
        assert_eq!(d.find().unwrap().matched, 3);
        assert_eq!(draft(&d, 3), [4, 5, 6]);
        // The cap.
        assert_eq!(draft(&d, 1), [4]);
        assert!(draft(&d, 0).is_empty());
    }

    #[test]
    fn the_longest_match_wins_and_the_newest_breaks_ties() {
        // "7 1 2" then "8 1 2 …" earlier; the end "8 1 2" matches the second one longer.
        let d = Drafter::new(&[7, 1, 2, 3, 8, 1, 2, 4, 9, 8, 1, 2]);
        assert_eq!(draft(&d, 7)[0], 4);
        // Equal matches: the newest.
        let d = Drafter::new(&[1, 2, 3, 1, 2, 4, 1, 2]);
        assert_eq!(draft(&d, 1), [4]);
    }

    #[test]
    fn nothing_below_two_tokens_and_appends_extend_the_index() {
        let mut d = Drafter::new(&[1, 2, 3, 4]);
        assert!(draft(&d, 7).is_empty(), "the end is new");
        d.push(1);
        assert!(draft(&d, 7).is_empty(), "one matching token is not enough");
        d.push(2);
        assert_eq!(draft(&d, 7), [3, 4, 1, 2], "as far as known");
        d.push(3);
        assert_eq!(draft(&d, 7), [4, 1, 2, 3]);
    }

    #[test]
    fn long_matches_draft_up_to_the_cap() {
        let text: Vec<u32> = (0..40).collect();
        let mut d = Drafter::new(&text);
        for t in 0..20 {
            d.push(t);
        }
        assert_eq!(draft(&d, 7), (20..27).collect::<Vec<_>>());
    }

    const MS: Duration = Duration::from_millis(1);

    fn paced() -> Pace {
        let mut pace = Pace::default();
        assert!(!pace.ready(), "a plain step first sets the time to beat");
        pace.plain(20 * MS);
        assert!(pace.ready());
        pace
    }

    #[test]
    fn longer_matches_draft_more() {
        let mut pace = paced();
        let mut len = |matched| {
            pace.choose(Source::Lookup(matched), 7)
                .map_or(0, |(n, _)| n)
        };
        assert_eq!(len(2), 0, "a short match is not worth a round after a step");
        assert!(len(5) < len(32), "{} {}", len(5), len(32));
        assert_eq!(pace.choose(Source::Lookup(32), 2).unwrap().0, 2, "the cap");
        assert_eq!(pace.choose(Source::Lookup(32), 0), None);
    }

    #[test]
    fn a_round_after_a_round_is_cheaper() {
        let mut pace = paced();
        let after_step = pace.choose(Source::Lookup(9), 7).unwrap().1;
        pace.round(Source::Lookup(9), 7, 7, 60 * MS);
        assert!(pace.choose(Source::Lookup(9), 7).unwrap().1 > after_step);
    }

    #[test]
    fn a_class_that_misses_stops_and_is_tried_again() {
        let mut pace = paced();
        let mut rounds = 0;
        while let Some((n, _)) = pace.choose(Source::Lookup(9), 7) {
            pace.round(Source::Lookup(9), n, 0, 60 * MS);
            pace.plain(20 * MS);
            rounds += 1;
        }
        assert!((1..=8).contains(&rounds), "{rounds}");
        assert!(pace.choose(Source::Model, 3).is_some(), "the others go on");
        let refused = (1..).find(|_| pace.choose(Source::Lookup(9), 7).is_some());
        assert!((10..200).contains(&refused.unwrap()), "{refused:?}");
    }

    #[test]
    fn rounds_that_cost_too_much_stop() {
        let mut pace = paced();
        let mut rounds = 0;
        while let Some((n, _)) = pace.choose(Source::Lookup(4), 7) {
            // One of two kept, at the cost of six steps.
            pace.round(Source::Lookup(4), n, n / 2, 120 * MS);
            rounds += 1;
            assert!(rounds < 10);
        }
        // One slow round does not stop a source that pays.
        let mut pace = paced();
        pace.round(Source::Lookup(9), 7, 7, 60 * MS);
        pace.round(Source::Lookup(9), 7, 7, 2000 * MS);
        assert!(pace.choose(Source::Lookup(9), 7).is_some());
    }
}
