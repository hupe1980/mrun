//! The per-request decode hook running on the engine thread: token masks
//! and `ignore_eos`. It never forces tokens, but at the end of the thinking budget the only one
//! allowed is `</think>`.
//!
//! Masks for step n+1 are computed in `on_token(n)`, on the CPU while the engine runs the
//! pipelined forward pass of token n.

use crate::chat::constrain::{GrammarEnv, mask_of};
use crate::runtime::generate::DecodeHook;
use llguidance::Matcher;
use mrun_engine::TokenMask;
use std::sync::Arc;

/// When the answer grammar takes over.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Arm {
    /// From the first token.
    Now,
    /// The prompt opened a reasoning block: after the token that closes it (`</think>`).
    AfterReasoning { end: u32 },
    /// Thinking is on and the model opens the block itself (Qwen3): the first token may be
    /// `open` instead of the grammar's, and then the grammar arms after `end`.
    OptionalThink { open: u32, end: u32 },
    /// The grammar is one call's (`strict` tools under `auto`): it arms after each `open` token
    /// and ends with `close`. Everything else is free.
    EachCall { open: u32, close: u32 },
}

/// The grammar of one request.
pub struct Constraint {
    pub env: Arc<GrammarEnv>,
    pub grammar: Matcher,
    pub arm: Arm,
}

impl std::fmt::Debug for Constraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Constraint")
            .field("arm", &self.arm)
            .finish()
    }
}

/// `budget_tokens`: how long the reasoning block may still get.
#[derive(Clone, Debug)]
pub struct ThinkingBudget {
    /// The token that opens the block, when the prompt did not.
    pub open: u32,
    /// Tokens that end it: `</think>`, or a call's opener.
    pub ends: [Option<u32>; 2],
    /// The mask of `</think>`.
    pub end_only: TokenMask,
    pub left: u32,
    /// Inside the block.
    pub thinking: bool,
}

/// `parallel_tool_calls: false` under `auto`: after the first call's closer only EOS is allowed.
#[derive(Clone, Debug)]
pub struct SingleCall {
    pub closer: u32,
    pub eos_only: TokenMask,
}

#[derive(Debug)]
enum State {
    /// Before the grammar arms (or without one).
    Waiting,
    /// The grammar constrains every step.
    Active,
    /// The grammar was abandoned.
    Done,
}

/// What a request asks of the decode loop beyond sampling.
#[derive(Debug)]
pub struct RequestHook {
    /// EOS tokens are ordinary output; only the output limit ends generation.
    pub ignore_eos: bool,
    pub constraint: Option<Constraint>,
    /// Fixed mask banning the call opener (`tool_choice: none`).
    pub ban: Option<TokenMask>,
    pub single_call: Option<SingleCall>,
    pub budget: Option<ThinkingBudget>,
    state: State,
    /// Tokens seen so far.
    seen: u32,
    /// The single call ended: only EOS from now on.
    ended: bool,
}

impl RequestHook {
    pub fn new(
        ignore_eos: bool,
        constraint: Option<Constraint>,
        ban: Option<TokenMask>,
        single_call: Option<SingleCall>,
    ) -> Self {
        Self {
            ignore_eos,
            constraint,
            ban,
            single_call,
            budget: None,
            state: State::Waiting,
            seen: 0,
            ended: false,
        }
    }

    /// `None` when the request needs nothing from the hook, so decode stays unhooked.
    pub fn boxed(self) -> Option<Box<dyn DecodeHook>> {
        let masks = self.constraint.is_some()
            || self.ban.is_some()
            || self.single_call.is_some()
            || self.budget.is_some();
        (self.ignore_eos || masks).then(|| Box::new(self) as Box<dyn DecodeHook>)
    }

    /// The mask the next step needs: EOS only after the single call, `</think>` only when the
    /// thinking budget is used up, the active grammar's (EOS once it is complete), else the
    /// fixed ban.
    fn next_mask(&mut self) -> Option<TokenMask> {
        if self.ended {
            return self.single_call.as_ref().map(|s| s.eos_only.clone());
        }
        if let Some(budget) = &self.budget
            && budget.thinking
            && budget.left == 0
        {
            return Some(budget.end_only.clone());
        }
        if let (State::Active, Some(constraint)) = (&self.state, &mut self.constraint) {
            let vocab = constraint.env.vocab();
            let mut mask = mask_of(&mut constraint.grammar, vocab);
            // Before the first token, Qwen3 may open its reasoning block instead.
            if let (0, Arm::OptionalThink { open, .. }, Some(mask)) =
                (self.seen, constraint.arm, mask.as_mut())
            {
                mask.allow(open);
            }
            return mask;
        }
        self.ban.clone()
    }
}

impl DecodeHook for RequestHook {
    /// Up to the token after which a mask applies: that one can only be the sample that ends the
    /// verify, never a kept draft.
    fn unmasked(&self, draft: &[u32]) -> usize {
        if self.ban.is_some() || self.ended || self.seen == 0 {
            return 0;
        }
        let mut free = draft.len();
        let mut before = |token: u32| {
            free = free.min(draft.iter().position(|&t| t == token).unwrap_or(free));
        };
        match (&self.state, self.constraint.as_ref().map(|c| c.arm)) {
            (State::Active, _) => return 0,
            (State::Waiting, Some(Arm::AfterReasoning { end })) => before(end),
            (State::Waiting, Some(Arm::EachCall { open, .. })) => before(open),
            (State::Waiting, Some(Arm::Now | Arm::OptionalThink { .. })) => return 0,
            (State::Waiting, None) | (State::Done, _) => {}
        }
        if let Some(single) = &self.single_call {
            before(single.closer);
        }
        match &self.budget {
            // The sample after the draft uses the budget too.
            Some(b) if b.thinking => free.min(b.left.saturating_sub(1) as usize),
            _ => free,
        }
    }

    fn first_mask(&mut self) -> Option<TokenMask> {
        if let Some(constraint) = &self.constraint
            && matches!(constraint.arm, Arm::Now | Arm::OptionalThink { .. })
        {
            self.state = State::Active;
        }
        self.next_mask()
    }

    fn on_token(&mut self, id: u32) -> Option<TokenMask> {
        let first = self.seen == 0;
        self.seen += 1;
        if let Some(single) = &self.single_call
            && single.closer == id
        {
            self.ended = true;
        }
        if let Some(budget) = &mut self.budget {
            if budget.thinking {
                budget.left = budget.left.saturating_sub(1);
                budget.thinking = !budget.ends.contains(&Some(id));
            } else {
                budget.thinking = first && id == budget.open;
            }
        }
        if let Some(constraint) = &mut self.constraint {
            match (&self.state, constraint.arm) {
                (State::Active, Arm::OptionalThink { open, end }) if first && id == open => {
                    // The model thinks first: the grammar waits for the block's end.
                    constraint.arm = Arm::AfterReasoning { end };
                    self.state = State::Waiting;
                }
                (State::Active, _) => {
                    if constraint.grammar.consume_token(id).is_err() {
                        // A token outside the grammar (EOS under `ignore_eos`): stop constraining.
                        eprintln!("mrun: grammar-abandoned");
                        self.state = State::Done;
                    } else if matches!(constraint.arm, Arm::EachCall { close, .. } if id == close) {
                        self.state = match constraint.grammar.reset() {
                            Ok(()) => State::Waiting,
                            Err(_) => State::Done,
                        };
                    }
                }
                (State::Waiting, Arm::EachCall { open, .. }) if id == open => {
                    self.state = State::Active;
                }
                (State::Waiting, Arm::AfterReasoning { end }) if id == end => {
                    self.state = State::Active;
                }
                _ => {}
            }
        }
        self.next_mask()
    }

    fn ignore_eos(&self) -> bool {
        self.ignore_eos
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::model::{ApiKind, ChatRequest, ResponseFormat};
    use crate::chat::constrain::plan;
    use crate::chat::tokenizer::test_support::byte_tokenizer;
    use mrun_engine::SyntaxId;

    fn json_hook(arm: Arm) -> (RequestHook, crate::chat::tokenizer::Tokenizer) {
        let tokenizer = byte_tokenizer();
        let env = Arc::new(GrammarEnv::new(&tokenizer, &[]).unwrap());
        let mut request = ChatRequest::new(ApiKind::Chat);
        request.response_format = ResponseFormat::JsonObject;
        let lark = plan(&request, SyntaxId::Hermes, &env, true).answer.unwrap();
        let grammar = env.matcher(&lark).unwrap();
        let constraint = Constraint { env, grammar, arm };
        (
            RequestHook::new(false, Some(constraint), None, None),
            tokenizer,
        )
    }

    /// Feeds `text`; returns whether every token was allowed by the mask before it.
    fn allowed(
        hook: &mut RequestHook,
        tokenizer: &crate::chat::tokenizer::Tokenizer,
        text: &str,
    ) -> bool {
        let mut mask = hook.first_mask();
        for id in tokenizer.encode(text).unwrap() {
            if mask.as_ref().is_some_and(|m| !m.is_allowed(id)) {
                return false;
            }
            mask = hook.on_token(id);
        }
        true
    }

    #[test]
    fn grammar_masks_from_the_first_token() {
        let (mut hook, tokenizer) = json_hook(Arm::Now);
        assert!(allowed(&mut hook, &tokenizer, "{\"a\": 1}"));
        let (mut hook, tokenizer) = json_hook(Arm::Now);
        assert!(!allowed(&mut hook, &tokenizer, "Sure: {}"));
    }

    #[test]
    fn qwen3_may_think_before_the_grammar() {
        let think = |text: &str| {
            let (mut hook, tokenizer) = json_hook(Arm::OptionalThink {
                open: byte_tokenizer().token_id("<think>").unwrap(),
                end: byte_tokenizer().token_id("</think>").unwrap(),
            });
            allowed(&mut hook, &tokenizer, text)
        };
        assert!(think(
            "<think>\nplan: prose is fine here\n</think>\n\n{\"a\": 1}"
        ));
        assert!(think("{\"a\": 1}"), "or answer at once");
        assert!(
            !think("<think>\nx\n</think>\n\nSure."),
            "the answer is still constrained"
        );
    }

    #[test]
    fn grammar_arms_after_an_open_reasoning_block() {
        let tokenizer = byte_tokenizer();
        let end = tokenizer.token_id("</think>").unwrap();
        let (mut hook, tokenizer) = json_hook(Arm::AfterReasoning { end });
        assert!(allowed(&mut hook, &tokenizer, "free text</think>{}"));
        let (mut hook, tokenizer) = json_hook(Arm::AfterReasoning { end });
        assert!(!allowed(&mut hook, &tokenizer, "free text</think>no"));
    }

    #[test]
    fn a_strict_call_is_masked_and_the_text_around_it_free() {
        let run = |text: &str| {
            let tokenizer = byte_tokenizer();
            let env = Arc::new(GrammarEnv::new(&tokenizer, &[]).unwrap());
            let mut request = ChatRequest::new(ApiKind::Chat);
            request.tools = vec![crate::api::model::ToolDef {
                name: "f".into(),
                schema: serde_json::json!({"type": "object", "properties": {"n": {"type": "integer"}},
                    "required": ["n"], "additionalProperties": false}),
                strict: true,
                ..Default::default()
            }];
            let lark = plan(&request, SyntaxId::Hermes, &env, true).call.unwrap();
            let grammar = env.matcher(&lark).unwrap();
            let token = |t: &str| tokenizer.token_id(t).unwrap();
            let arm = Arm::EachCall {
                open: token("<tool_call>"),
                close: token("</tool_call>"),
            };
            let constraint = Constraint { env, grammar, arm };
            let mut hook = RequestHook::new(false, Some(constraint), None, None);
            allowed(&mut hook, &tokenizer, text)
        };
        let good = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"n\": 1}}\n</tool_call>";
        let bad = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"n\": \"x\"}}\n</tool_call>";
        assert!(run(&format!(
            "<think>hm</think>Any {{text.\n{good}\nmore\n{good} end"
        )));
        assert!(!run(&format!("Any text.\n{bad}")));
        assert!(!run(&format!("{good}\n{bad}")), "also the second call");
    }

    #[test]
    fn a_used_up_thinking_budget_allows_only_the_end_of_the_block() {
        let tokenizer = byte_tokenizer();
        let token = |t: &str| tokenizer.token_id(t).unwrap();
        let (open, end) = (token("<think>"), token("</think>"));
        let hook = |left: u32, thinking: bool| {
            let mut end_only = TokenMask::none_allowed(tokenizer.vocab_size());
            end_only.allow(end);
            let mut hook = RequestHook::new(false, None, None, None);
            hook.budget = Some(ThinkingBudget {
                open,
                ends: [Some(end), Some(token("<tool_call>"))],
                end_only,
                left,
                thinking,
            });
            hook
        };
        assert!(allowed(
            &mut hook(3, true),
            &tokenizer,
            "abc</think>a long answer"
        ));
        assert!(allowed(
            &mut hook(3, true),
            &tokenizer,
            "a</think>a long answer"
        ));
        assert!(!allowed(&mut hook(3, true), &tokenizer, "abcd"));
        // The model opens the block itself, or does not think at all.
        assert!(allowed(
            &mut hook(3, false),
            &tokenizer,
            "<think>abc</think>answer"
        ));
        assert!(!allowed(&mut hook(3, false), &tokenizer, "<think>abcd"));
        assert!(allowed(&mut hook(3, false), &tokenizer, "a long answer"));
        assert!(allowed(
            &mut hook(3, true),
            &tokenizer,
            "a<tool_call>long call"
        ));
    }

    /// At every position of `text` without a mask, the next tokens as a draft: none that
    /// `unmasked` lets through is followed by a mask, and the next one is.
    fn drafts_stop_at_masks(hook: impl Fn() -> RequestHook, text: &str) {
        let ids = byte_tokenizer().encode(text).unwrap();
        let mut whole = hook();
        let mut masked = vec![whole.first_mask().is_some()];
        masked.extend(ids.iter().map(|&id| whole.on_token(id).is_some()));
        assert!(masked.contains(&true), "the hook masks at some point");
        let (mut hook, mut drafted) = (hook(), 0);
        hook.first_mask();
        for at in 0..ids.len() {
            let draft = &ids[at..ids.len().min(at + 7)];
            // The first step and a masked one draft nothing.
            if at > 0 && !masked[at] {
                let free = hook.unmasked(draft);
                let after = &masked[at + 1..];
                assert!(!after[..free].contains(&true), "{text}: {free} at {at}");
                assert!(free == draft.len() || after[free], "{text}: {free} at {at}");
                drafted += free;
            }
            hook.on_token(ids[at]);
        }
        assert!(drafted > 0);
    }

    #[test]
    fn drafts_run_up_to_the_first_mask() {
        let tokenizer = byte_tokenizer();
        let token = |t: &str| tokenizer.token_id(t).unwrap();
        let (open, end) = (token("<think>"), token("</think>"));
        let (call, closer) = (token("<tool_call>"), token("</tool_call>"));
        let none = || TokenMask::none_allowed(tokenizer.vocab_size());
        drafts_stop_at_masks(
            || json_hook(Arm::AfterReasoning { end }).0,
            "a longer thought</think>{\"a\": 1}",
        );
        drafts_stop_at_masks(
            || json_hook(Arm::OptionalThink { open, end }).0,
            "<think>a longer thought</think>{\"a\": 1}",
        );
        let each = Arm::EachCall {
            open: call,
            close: closer,
        };
        drafts_stop_at_masks(
            || json_hook(each).0,
            "Some words first.<tool_call>{\"a\": 1}",
        );
        let single = || {
            let eos_only = none();
            RequestHook::new(false, None, None, Some(SingleCall { closer, eos_only }))
        };
        drafts_stop_at_masks(single, "text<tool_call>one call</tool_call>more");
        let budget = || {
            let mut hook = RequestHook::new(false, None, None, None);
            hook.budget = Some(ThinkingBudget {
                open,
                ends: [Some(end), None],
                end_only: none(),
                left: 12,
                thinking: true,
            });
            hook
        };
        drafts_stop_at_masks(budget, "a thought that is longer than that");
    }

    #[test]
    fn single_call_allows_only_eos_after_the_closer() {
        let tokenizer = byte_tokenizer();
        let closer = tokenizer.token_id("</tool_call>").unwrap();
        let mut eos_only = TokenMask::none_allowed(tokenizer.vocab_size());
        eos_only.allow(3);
        let mut hook = RequestHook::new(false, None, None, Some(SingleCall { closer, eos_only }));
        assert!(hook.first_mask().is_none());
        assert!(hook.on_token(5).is_none());
        let mask = hook.on_token(closer).unwrap();
        assert!(mask.is_allowed(3) && !mask.is_allowed(5));
        assert!(hook.on_token(3).is_some());
    }
}
