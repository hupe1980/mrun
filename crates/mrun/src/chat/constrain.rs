//! Constrained decoding with llguidance: grammars for tool choices,
//! JSON response formats and `strict` tools, in each family's own syntax.
//!
//! Nothing is constrained by default, and nothing is ever forced: a grammar only masks. The
//! answer grammar arms at the start of the answer; with thinking on, after the reasoning block
//! (the decode hook lets a Qwen3 `<think>` block precede it). Under `auto`, `strict` tools need
//! no grammar for the text: one call's grammar arms at each `<tool_call>`. `tool_choice: none`
//! bans the opener token with a fixed mask.

use crate::api::model::{ChatRequest, ResponseFormat, ToolChoice, ToolDef};
use crate::chat::syntax::schema;
use crate::chat::tokenizer::Tokenizer;
use llguidance::api::TopLevelGrammar;
use llguidance::{Matcher, ParserFactory};
use mrun_engine::{SyntaxId, TokenMask};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokenizers::DecoderWrapper;
use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

/// A model's grammar environment: the llguidance parser factory over its vocabulary.
pub struct GrammarEnv {
    factory: ParserFactory,
    vocab: u32,
    /// Added tokens by text (`<tool_call>`, `</think>`, ...).
    specials: HashMap<String, u32>,
}

impl std::fmt::Debug for GrammarEnv {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GrammarEnv")
            .field("vocab", &self.vocab)
            .finish()
    }
}

impl GrammarEnv {
    /// Builds the environment for a byte-level BPE tokenizer (Qwen).
    pub fn new(tokenizer: &Tokenizer, eos: &[u32]) -> Result<Self, String> {
        let hf = tokenizer.inner();
        if !matches!(hf.get_decoder(), Some(DecoderWrapper::ByteLevel(_))) {
            return Err("constrained decoding needs a byte-level tokenizer".into());
        }
        let vocab = hf.get_vocab_size(true) as u32;
        let mut eos: Vec<u32> = eos.iter().copied().filter(|&id| id < vocab).collect();
        for end in ["<|im_end|>", "<|return|>", "<|endoftext|>"] {
            if eos.is_empty()
                && let Some(id) = hf.token_to_id(end)
            {
                eos.push(id);
            }
        }
        let mut info = TokRxInfo::new(vocab, eos.first().copied().unwrap_or(0));
        let char_map = byte_level_chars();
        let mut specials = HashMap::new();
        let added: HashSet<u32> = hf.get_added_tokens_decoder().keys().copied().collect();
        let mut token_bytes = vec![Vec::new(); vocab as usize];
        for id in 0..vocab {
            let Some(name) = hf.id_to_token(id) else {
                continue;
            };
            token_bytes[id as usize] = if added.contains(&id) {
                specials.insert(name.clone(), id);
                let mut bytes = name.into_bytes();
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
                bytes
            } else {
                match name.chars().map(|c| char_map.get(&c).copied()).collect() {
                    Some(bytes) => bytes,
                    None => continue,
                }
            };
        }
        if let Some(&end) = specials.get("<|im_end|>") {
            info.tok_end_of_turn = Some(end);
        }
        let mut trie = TokTrie::from(&info, &token_bytes);
        if eos.len() > 1 {
            trie = trie.with_eos_tokens(&eos);
        }
        let env: TokEnv = Arc::new(TrieEnv {
            trie,
            tokenizer: tokenizer.clone(),
        });
        let factory = ParserFactory::new_simple(&env).map_err(|e| e.to_string())?;
        Ok(Self {
            factory,
            vocab,
            specials,
        })
    }

    pub fn special(&self, text: &str) -> Option<u32> {
        self.specials.get(text).copied()
    }

    pub fn vocab(&self) -> u32 {
        self.vocab
    }

    /// Compiles a Lark grammar into a matcher; `Err` is logged `unenforced` with the field.
    pub fn matcher(&self, lark: &str) -> Result<Matcher, String> {
        let parser = self
            .factory
            .create_parser(TopLevelGrammar::from_lark(lark.to_string()))
            .map_err(|e| e.to_string())?;
        let matcher = Matcher::new(Ok(parser));
        match matcher.get_error() {
            Some(error) => Err(error),
            None => Ok(matcher),
        }
    }
}

struct TrieEnv {
    trie: TokTrie,
    tokenizer: Tokenizer,
}

impl TokenizerEnv for TrieEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, bytes: &[u8]) -> Vec<TokenId> {
        self.trie
            .tokenize_with_greedy_fallback(bytes, |s| self.tokenizer.encode(s).unwrap_or_default())
    }
}

/// The GPT-2 byte-level alphabet: printable bytes map to themselves, the rest to U+0100+.
fn byte_level_chars() -> HashMap<char, u8> {
    let mut map = HashMap::new();
    let mut next = 0x100u32;
    for byte in 0..=255u8 {
        let c = byte as char;
        if matches!(c, '!'..='~' | '\u{A1}'..='\u{AC}' | '\u{AE}'..='\u{FF}') {
            map.insert(c, byte);
        } else {
            map.insert(char::from_u32(next).expect("valid char"), byte);
            next += 1;
        }
    }
    map
}

/// What a request needs from the decode hook.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Plan {
    /// Grammar of the whole answer (required/named calls, JSON formats).
    pub answer: Option<String>,
    /// Grammar of each call after its opener (`strict` tools under `auto`).
    pub call: Option<String>,
    /// Ban the tool-call opener (`tool_choice: none`).
    pub ban_opener: bool,
    /// The fields the grammar enforces, logged `unenforced` when there is none for this syntax
    /// or it does not compile.
    pub fields: Vec<&'static str>,
}

/// The field of `strict` tools in the log.
pub const STRICT: &str = "tools[].strict";

/// Largest and deepest tool schema a grammar is built for.
const MAX_STRICT_BYTES: usize = 64 * 1024;
const MAX_STRICT_DEPTH: usize = 64;

/// Opener token of a tool call (both 0.1 syntaxes wrap calls in `<tool_call>`).
pub const OPENER: &str = "<tool_call>";

/// Closer token of a tool call.
pub const CLOSER: &str = "</tool_call>";

/// Whitespace the model may write before a constrained answer (after `</think>`).
const LEAD: &str = "lead: /[ \\n]*/";

/// Lark string literal.
fn lit(text: &str) -> String {
    serde_json::to_string(text).expect("strings serialize")
}

/// Plans constraints for `request`; grammar text refers to special tokens by id. `strict` off
/// plans as if no tool were strict (for a strict schema that does not compile).
pub fn plan(request: &ChatRequest, syntax: SyntaxId, env: &GrammarEnv, strict: bool) -> Plan {
    let mut plan = Plan::default();
    let strict = |tool: &ToolDef| strict && tool.strict;
    let too_large = |tool: &ToolDef| {
        schema::depth(&tool.schema) > MAX_STRICT_DEPTH
            || tool.schema.to_string().len() > MAX_STRICT_BYTES
    };
    let format = match &request.response_format {
        ResponseFormat::Text => None,
        ResponseFormat::JsonObject => Some(json!({"type": "object"})),
        ResponseFormat::JsonSchema(schema) => Some(schema.clone()),
    };
    if format.is_some() {
        plan.fields.push(crate::api::log::format_field(request.api));
    }
    let json = |format: Value| format!("start: lead %json{format}\n{LEAD}");
    let tools: Vec<&ToolDef> = match &request.tool_choice {
        ToolChoice::None => {
            plan.ban_opener = env.special(OPENER).is_some();
            plan.answer = format.map(json);
            return plan;
        }
        ToolChoice::Named(name) => request.tools.iter().filter(|t| &t.name == name).collect(),
        ToolChoice::Auto | ToolChoice::Required => request.tools.iter().collect(),
    };
    let forced = request.tool_choice != ToolChoice::Auto;
    if forced {
        // A call must come, so there is no text to format.
        plan.fields = vec!["tool_choice"];
    }
    if tools.iter().any(|t| t.strict) {
        plan.fields.push(STRICT);
    }
    if tools.iter().any(|t| strict(t) && too_large(t)) {
        return plan;
    }
    let (Some(open), Some(close), false) =
        (env.special(OPENER), env.special(CLOSER), tools.is_empty())
    else {
        plan.answer = format.filter(|_| !forced).map(json);
        return plan;
    };
    let body = || call_body(syntax, &tools, close, forced, strict);
    if forced || format.is_some() {
        let calls = if request.parallel_tool_calls {
            "call (\"\\n\" call)*"
        } else {
            "call"
        };
        let answer = match format.filter(|_| !forced) {
            Some(format) => format!("({calls} | json)\njson: %json{format}"),
            None => calls.to_string(),
        };
        plan.answer = Some(format!(
            "start: lead {answer}\n{LEAD}\ncall: <[{open}]> body\n{}",
            body()
        ));
    } else if tools.iter().any(|t| strict(t)) {
        plan.call = Some(format!("start: body\n{}", body()));
    }
    plan
}

/// Rules `body` (one call after its opener, through the closer) and helpers. Arguments of a
/// strict tool follow its schema; any other tool's are well-formed only.
fn call_body(
    syntax: SyntaxId,
    tools: &[&ToolDef],
    close: u32,
    forced: bool,
    strict: impl Fn(&ToolDef) -> bool,
) -> String {
    let mut rules = String::new();
    let mut alts = Vec::new();
    for (i, tool) in tools.iter().enumerate() {
        match syntax {
            SyntaxId::Hermes => {
                let head = format!("{{\"name\": {}, \"arguments\": ", lit(&tool.name));
                let schema = if strict(tool) {
                    tool.schema.clone()
                } else {
                    json!({"type": "object"})
                };
                rules.push_str(&format!("c{i}: {} %json{schema} \"}}\"\n", lit(&head)));
            }
            SyntaxId::QwenXml => {
                let params = if strict(tool) {
                    xml_params(i, &tool.schema, &mut rules)
                } else if forced && tool.schema["required"][0].is_string() {
                    // A forced call would otherwise tend to end at once, without arguments.
                    "param+ ".into()
                } else {
                    "param* ".into()
                };
                rules.push_str(&format!(
                    "c{i}: {} {params}{}\n",
                    lit(&format!("<function={}>\n", tool.name)),
                    lit("</function>")
                ));
            }
        }
        alts.push(format!("c{i}"));
    }
    if syntax == SyntaxId::QwenXml {
        rules.push_str(
            "param: \"<parameter=\" /[^>\\n]+/ \">\\n\" value\n\
             value[suffix=\"\\n</parameter>\\n\"]: /(.|\\n)*/\n",
        );
    }
    format!(
        "body: \"\\n\" ({}) \"\\n\" <[{close}]>\n{rules}",
        alts.join(" | ")
    )
}

/// A strict tool's Qwen XML parameters in declared order: required ones always, optional ones
/// may be skipped. Strings run until `\n</parameter>\n`; other types are JSON of their schema.
fn xml_params(i: usize, root: &Value, rules: &mut String) -> String {
    let empty = serde_json::Map::new();
    let properties = root["properties"].as_object().unwrap_or(&empty);
    let required: HashSet<&str> = root["required"]
        .as_array()
        .map(|r| r.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let mut parts = String::new();
    for (k, (name, prop)) in properties.iter().enumerate() {
        let rule = format!("p{i}_{k}");
        let open = lit(&format!("<parameter={name}>\n"));
        let resolved = schema::resolve(root, prop);
        let types = schema::types(root, prop);
        let options = match (&resolved["enum"], resolved.get("const")) {
            (Value::Array(options), _) => Some(options.clone()),
            (_, Some(only)) => Some(vec![only.clone()]),
            _ => None,
        };
        let value = if let Some(options) = options {
            let options: Vec<String> = options
                .iter()
                .map(|v| match v {
                    Value::String(s) => lit(s),
                    other => lit(&other.to_string()),
                })
                .collect();
            format!("({}) \"\\n</parameter>\\n\"", options.join(" | "))
        } else if types.is_empty() || types.iter().any(|t| t == "string") {
            "value".into()
        } else {
            // A reference inside the property still points into the tool's schema.
            let mut prop = resolved.clone();
            for definitions in ["$defs", "definitions"] {
                if let Some(d) = root.get(definitions) {
                    prop[definitions] = d.clone();
                }
            }
            format!("%json{prop} \"\\n</parameter>\\n\"")
        };
        rules.push_str(&format!("{rule}: {open} {value}\n"));
        let optional = if required.contains(name.as_str()) {
            ""
        } else {
            "?"
        };
        parts.push_str(&format!("{rule}{optional} "));
    }
    parts
}

/// The fixed mask for `tool_choice: none`: everything but the opener.
pub fn ban(vocab: u32, token: u32) -> TokenMask {
    let words: Vec<u32> = (0..vocab.div_ceil(32))
        .map(|w| {
            if w == token / 32 {
                !(1 << (token % 32))
            } else {
                u32::MAX
            }
        })
        .collect();
    TokenMask::from_words(&words, vocab)
}

/// A matcher's mask as the engine's `TokenMask`; only EOS once its grammar is complete.
pub fn mask_of(matcher: &mut Matcher, vocab: u32) -> Option<TokenMask> {
    let vob = matcher.compute_mask_or_eos().ok()?;
    Some(TokenMask::from_words(vob.as_slice(), vocab))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::model::ApiKind;
    use crate::chat::tokenizer::test_support::byte_tokenizer;

    fn env() -> (GrammarEnv, Tokenizer) {
        let tokenizer = byte_tokenizer();
        (GrammarEnv::new(&tokenizer, &[]).unwrap(), tokenizer)
    }

    fn read_tool(strict: bool) -> ToolDef {
        ToolDef {
            name: "read".into(),
            description: String::new(),
            schema: json!({"type": "object", "properties": {"path": {"type": "string"},
                "limit": {"type": "integer"}}, "required": ["path"], "additionalProperties": false}),
            strict,
            ..Default::default()
        }
    }

    fn request(choice: ToolChoice, strict: bool) -> ChatRequest {
        let mut request = ChatRequest::new(ApiKind::Chat);
        request.tools = vec![read_tool(strict)];
        request.tool_choice = choice;
        request
    }

    /// Feeds `text` token by token through the grammar's masks (nothing is forced); returns
    /// the first rejected position.
    fn drive(matcher: &mut Matcher, tokenizer: &Tokenizer, text: &str) -> Result<(), usize> {
        for (i, id) in tokenizer.encode(text).unwrap().into_iter().enumerate() {
            let mask = matcher.compute_mask().unwrap();
            if !mask.is_allowed(id) {
                return Err(i);
            }
            matcher.consume_token(id).unwrap();
        }
        Ok(())
    }

    /// A one-call grammar under `required` for `tool` (strict or not).
    fn required(syntax: SyntaxId, strict: bool) -> (GrammarEnv, Tokenizer, String) {
        let (env, tokenizer) = env();
        let plan = plan(&request(ToolChoice::Required, strict), syntax, &env, true);
        let lark = plan.answer.unwrap();
        (env, tokenizer, lark)
    }

    #[test]
    fn hermes_required_call_accepts_valid_and_rejects_invalid_args() {
        let (env, tokenizer, lark) = required(SyntaxId::Hermes, true);
        let mut matcher = env.matcher(&lark).unwrap();
        drive(
            &mut matcher,
            &tokenizer,
            "\n\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\":\"a.rs\"}}\n</tool_call>",
        )
        .unwrap();
        assert!(matcher.is_accepting().unwrap());
        let mut matcher = env.matcher(&lark).unwrap();
        let bad = "<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\":1}}\n</tool_call>";
        assert!(drive(&mut matcher, &tokenizer, bad).is_err());
        let mut matcher = env.matcher(&lark).unwrap();
        assert_eq!(
            drive(&mut matcher, &tokenizer, "Sure."),
            Err(0),
            "a call must come"
        );
    }

    #[test]
    fn strict_tools_under_auto_get_a_grammar_per_call() {
        for syntax in [SyntaxId::Hermes, SyntaxId::QwenXml] {
            let (env, tokenizer) = env();
            let plan = plan(&request(ToolChoice::Auto, true), syntax, &env, true);
            assert_eq!((&plan.answer, plan.fields), (&None, vec![STRICT]));
            let mut matcher = env.matcher(&plan.call.unwrap()).unwrap();
            let call = match syntax {
                SyntaxId::Hermes => {
                    "\n{\"name\": \"read\", \"arguments\": {\"path\":\"a\"}}\n</tool_call>"
                }
                SyntaxId::QwenXml => {
                    "\n<function=read>\n<parameter=path>\na\n</parameter>\n</function>\n</tool_call>"
                }
            };
            drive(&mut matcher, &tokenizer, call).unwrap();
            assert!(matcher.is_stopped());
        }
        // Nothing strict: nothing to enforce.
        let (env, _) = env();
        let plan = plan(
            &request(ToolChoice::Auto, false),
            SyntaxId::Hermes,
            &env,
            true,
        );
        assert_eq!(plan, Plan::default());
    }

    #[test]
    fn a_response_format_leaves_tool_calls_possible() {
        let (env, tokenizer) = env();
        for syntax in [SyntaxId::Hermes, SyntaxId::QwenXml] {
            let mut request = request(ToolChoice::Auto, false);
            request.response_format = ResponseFormat::JsonSchema(json!({"type": "object",
                "properties": {"n": {"type": "integer"}}, "required": ["n"]}));
            let lark = plan(&request, syntax, &env, true).answer.unwrap();
            let call = match syntax {
                SyntaxId::Hermes => {
                    "<tool_call>\n{\"name\": \"read\", \"arguments\": {}}\n</tool_call>"
                }
                SyntaxId::QwenXml => "<tool_call>\n<function=read>\n</function>\n</tool_call>",
            };
            for text in [call, "{\"n\": 1}"] {
                let mut matcher = env.matcher(&lark).unwrap();
                drive(&mut matcher, &tokenizer, text).unwrap();
                assert!(matcher.is_accepting().unwrap(), "{text}");
            }
            for text in ["Sure", "{\"n\": \"x\"}"] {
                let mut matcher = env.matcher(&lark).unwrap();
                assert!(drive(&mut matcher, &tokenizer, text).is_err(), "{text}");
            }
        }
    }

    #[test]
    fn a_forced_xml_call_takes_any_order_and_needs_an_argument() {
        let (env, tokenizer, lark) = required(SyntaxId::QwenXml, false);
        let run = |text: &str| {
            let mut matcher = env.matcher(&lark).unwrap();
            drive(&mut matcher, &tokenizer, text)
        };
        run("<tool_call>\n<function=read>\n<parameter=limit>\n10\n</parameter>\n<parameter=path>\na\nb\n</parameter>\n</function>\n</tool_call>")
            .unwrap();
        assert!(run("<tool_call>\n<function=read>\n</function>\n</tool_call>").is_err());
    }

    #[test]
    fn strict_xml_params_follow_references_and_enums() {
        let (env, tokenizer) = env();
        let mut request = request(ToolChoice::Required, true);
        request.tools[0].schema = json!({"type": "object",
            "$defs": {"Mode": {"type": "string", "enum": ["fast", "slow"]},
                "Range": {"type": "object", "properties": {"from": {"$ref": "#/$defs/Line"}},
                    "required": ["from"], "additionalProperties": false},
                "Line": {"type": "integer"}},
            "properties": {"mode": {"$ref": "#/$defs/Mode"}, "range": {"$ref": "#/$defs/Range"}},
            "required": ["mode", "range"], "additionalProperties": false});
        let lark = plan(&request, SyntaxId::QwenXml, &env, true)
            .answer
            .unwrap();
        let run = |mode: &str, range: &str| {
            let text = format!(
                "<tool_call>\n<function=read>\n<parameter=mode>\n{mode}\n</parameter>\n\
                 <parameter=range>\n{range}\n</parameter>\n</function>\n</tool_call>"
            );
            drive(&mut env.matcher(&lark).unwrap(), &tokenizer, &text)
        };
        run("slow", "{\"from\": 3}").unwrap();
        assert!(run("medium", "{\"from\": 3}").is_err());
        assert!(run("slow", "{\"from\": \"x\"}").is_err());
    }

    #[test]
    fn qwen_xml_strict_params_typed_and_strings_free() {
        let (env, tokenizer, lark) = required(SyntaxId::QwenXml, true);
        let mut matcher = env.matcher(&lark).unwrap();
        let call = "<tool_call>\n<function=read>\n<parameter=path>\nsrc/a </parameter> b.rs\n</parameter>\n<parameter=limit>\n10\n</parameter>\n</function>\n</tool_call>";
        drive(&mut matcher, &tokenizer, call).unwrap();
        let mut matcher = env.matcher(&lark).unwrap();
        let bad = "<tool_call>\n<function=read>\n<parameter=path>\na\n</parameter>\n<parameter=limit>\nten\n</parameter>\n</function>\n</tool_call>";
        assert!(drive(&mut matcher, &tokenizer, bad).is_err());
    }

    #[test]
    fn none_bans_only_the_opener_and_formats_constrain_the_answer() {
        let (env, _) = env();
        let plan_none = plan(
            &request(ToolChoice::None, false),
            SyntaxId::Hermes,
            &env,
            true,
        );
        assert!(plan_none.ban_opener && plan_none.answer.is_none());
        let opener = env.special("<tool_call>").unwrap();
        let mask = ban(env.vocab(), opener);
        assert!(!mask.is_allowed(opener) && mask.is_allowed(opener - 1) && mask.is_allowed(0));

        let mut request = ChatRequest::new(ApiKind::Chat);
        request.response_format = ResponseFormat::JsonObject;
        let plan = plan(&request, SyntaxId::Hermes, &env, true);
        let (_, tokenizer) = super::tests::env();
        let mut matcher = env.matcher(&plan.answer.unwrap()).unwrap();
        drive(&mut matcher, &tokenizer, "\n\n{\"a\": 1}").unwrap();
        assert!(matcher.is_accepting().unwrap());
        // Nothing may follow the object.
        let mask = mask_of(&mut matcher, env.vocab()).unwrap();
        let allowed = (0..env.vocab()).filter(|&id| mask.is_allowed(id)).count();
        assert_eq!(allowed, 1, "only EOS");
    }

    #[test]
    fn xapi_strict_schema_uncompilable_unconstrained_logged() {
        let (env, _) = env();
        let mut request = request(ToolChoice::Required, true);
        request.tools[0].schema =
            json!({"type": "object", "properties": {"x": {"$ref": "#/nope"}}});
        let plan = plan(&request, SyntaxId::Hermes, &env, true);
        assert!(env.matcher(&plan.answer.unwrap()).is_err());
        // The tool choice survives without the strict schema.
        let plan = super::plan(&request, SyntaxId::Hermes, &env, false);
        assert!(env.matcher(&plan.answer.unwrap()).is_ok());
        // One too large for a grammar is not even tried.
        request.tools[0].schema =
            json!({"type": "object", "description": "x".repeat(MAX_STRICT_BYTES)});
        let plan = super::plan(&request, SyntaxId::Hermes, &env, true);
        assert_eq!(
            (plan.answer, plan.fields),
            (None, vec!["tool_choice", STRICT])
        );
    }
}
