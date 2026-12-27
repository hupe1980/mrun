//! `mrun run`: chat with a local model in the terminal. Each turn is rendered by the
//! same renderer as the APIs and generated through the engine handle with `Session` reuse, so a
//! follow-up only processes the new tokens.

use crate::api::decode::{Content, DecodeOptions, ImageSource};
use crate::api::model::{
    ApiKind, AssistantPart, ChatRequest, GenEvent, Message, ReasoningCtl, ToolDef,
};
use crate::chat::limits::MAX_PROMPT_BYTES;
use crate::chat::render::{RenderContext, render};
use crate::chat::splice::{self, Reply, ReplyParts};
use crate::chat::stop::StopMatcher;
use crate::chat::syntax::registry::ChatSyntax;
use crate::chat::syntax::{NO_TOKEN, ParseEnd, ParseOut, ParserConfig, Specials};
use crate::cli::model::{self, OpenModel};
use crate::cli::printable;
use crate::cli::serve::Speculation;
use crate::errors::{CliError, Code};
use crate::hub::human_bytes;
use crate::mcp::client::Outcome;
use crate::runtime::generate::{Event, FinishReason, Finished, GenerateRequest};
use crate::runtime::handle::{EngineHandle, Ticket};
use mrun_engine::{MemoryBudget, ModelInfo, Sampling};
use std::io::{IsTerminal, Write};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Flags of `mrun run`.
#[derive(Debug, clap::Args)]
pub struct RunArgs {
    /// Model: alias, Hugging Face repo id (org/name) or local directory [default: the running
    /// server's model, else this machine's default].
    pub model: Option<String>,
    /// One-shot prompt; without it an interactive session starts.
    #[arg(long)]
    pub prompt: Option<String>,
    /// System prompt.
    #[arg(long)]
    pub system: Option<String>,
    /// Sampling temperature [default: the model's generation_config.json, else 0].
    #[arg(long)]
    pub temperature: Option<f32>,
    /// [default: the model's generation_config.json, else 1]
    #[arg(long)]
    pub top_p: Option<f32>,
    /// [default: the model's generation_config.json, else 0 (off)]
    #[arg(long)]
    pub top_k: Option<u32>,
    /// [default: the model's generation_config.json, else 0 (off)]
    #[arg(long)]
    pub min_p: Option<f32>,
    #[arg(long)]
    pub seed: Option<u64>,
    #[arg(long, default_value_t = 2048)]
    pub max_tokens: u32,
    /// Stop sequence (up to 4, each at most 256 bytes).
    #[arg(long)]
    pub stop: Vec<String>,
    /// Let models that support it think before answering.
    #[arg(long)]
    pub think: bool,
    /// Cap the automatic memory budget in GiB. The default accounts for the GPU working set,
    /// physical memory and memory available at startup.
    #[arg(long, env = "MRUN_BUDGET_GIB", value_parser = crate::cli::model::parse_budget_gib)]
    pub budget_gib: Option<u64>,
    /// Memory for this many tokens of context (`64K`), as for `serve`.
    #[arg(long, env = "MRUN_CONTEXT", value_parser = crate::cli::model::parse_tokens,
        conflicts_with = "budget_gib")]
    pub context: Option<u32>,
    /// Speculative decoding: `auto` drafts from the prompt and keeps only what plain
    /// decoding would produce, while that is faster; `off` decodes one token per pass.
    #[arg(long, env = "MRUN_SPECULATION", value_enum, default_value_t = Speculation::Auto)]
    pub speculation: Speculation,
    /// Print the memory budget breakdown after loading and exit.
    #[arg(long)]
    pub info: bool,
    /// Tool servers of ~/.mrun/mcp.json the model may call (`workspace,fetch`); each call asks
    /// first.
    #[arg(long, value_delimiter = ',')]
    pub mcp: Vec<String>,
}

impl RunArgs {
    /// The flags over the model's sampling defaults.
    fn sampling(&self, defaults: Sampling) -> Sampling {
        Sampling {
            temperature: self.temperature.unwrap_or(defaults.temperature),
            top_p: self.top_p.unwrap_or(defaults.top_p),
            top_k: self.top_k.unwrap_or(defaults.top_k),
            min_p: self.min_p.unwrap_or(defaults.min_p),
            seed: self.seed.or(defaults.seed),
            repetition_penalty: defaults.repetition_penalty,
        }
    }
}

/// The model `run` opens when none is named: the running server's, else this machine's default.
fn default_model(budget: Option<u64>) -> Result<String, crate::errors::CliError> {
    crate::cli::server::ServerInfo::fetch(crate::cli::server::default_port()).map_or_else(
        |_| crate::hub::default_model(&crate::hub::Ctx::from_env().with_budget(budget)),
        |server| Ok(server.model_id),
    )
}

/// Usage errors found from the flags alone, before any model is opened (exit 2): an empty or
/// oversized prompt, invalid stop sequences, invalid sampling values, `--max-tokens 0`.
fn check_args(args: &RunArgs) -> Result<(), String> {
    if let Some(prompt) = &args.prompt {
        if prompt.trim().is_empty() {
            return Err("the prompt is empty".into());
        }
        if prompt.len() > MAX_PROMPT_BYTES {
            return Err(format!(
                "the prompt is {} bytes; the limit is {MAX_PROMPT_BYTES} bytes",
                prompt.len()
            ));
        }
    }
    StopMatcher::new(args.stop.clone()).map_err(|error| error.to_string())?;
    args.sampling(Sampling::GREEDY).validate()?;
    if args.max_tokens == 0 {
        return Err("--max-tokens must be at least 1".into());
    }
    Ok(())
}

fn usage(message: String) -> u8 {
    CliError::new(Code::InvalidArguments, message)
        .hint("see 'mrun run --help'")
        .report()
}

/// Runs `mrun run`; returns the exit code.
pub fn run(args: RunArgs) -> u8 {
    if let Err(error) = check_args(&args) {
        return usage(error);
    }
    let name = match args
        .model
        .clone()
        .map_or_else(|| default_model(args.budget_gib), Ok)
    {
        Ok(name) => name,
        Err(error) => return error.report(),
    };
    let path = Path::new(&name);
    if path.exists() && !path.join("config.json").exists() {
        return CliError::new(
            Code::ModelNotFound,
            format!(
                "{} is not a model directory (no config.json)",
                path.display()
            ),
        )
        .hint("point at a directory with config.json, tokenizer.json and *.safetensors")
        .report();
    }
    let model = match model::open(&name) {
        Ok(model) => model,
        Err(error) => return error.report(),
    };
    let sampling = args.sampling(model.defaults);
    if let Err(error) = sampling.validate() {
        return usage(error);
    }
    if let Err(error) = model::preflight(&model, args.context) {
        return error.report();
    }
    let handle = match spawn(&model, &args) {
        Ok(handle) => handle,
        Err(error) => return CliError::from(error).report(),
    };
    if args.info {
        print_info(&model, &handle);
        return 0;
    }
    let mut chat = Chat::new(&model, &handle, &args, sampling);
    if !args.mcp.is_empty() {
        match Tools::start(&args.mcp) {
            Ok((tools, defs)) => {
                chat.request.tools = defs;
                chat.tools = Some(tools);
            }
            Err(error) => return usage(error),
        }
    }
    chat.interrupt = Interrupt::install();
    match &args.prompt {
        Some(prompt) => chat.turn(prompt),
        None => chat.repl(),
    }
}

#[cfg(feature = "engine")]
fn spawn(model: &OpenModel, args: &RunArgs) -> Result<EngineHandle, String> {
    let overrides = model::overrides(args.budget_gib, args.context);
    crate::cli::info(&format!("loading {} …", model.name));
    let handle = EngineHandle::spawn(
        model::engine_factory(
            model,
            overrides,
            Some(1),
            true,
            model::drafter(model, args.speculation, true, args.budget_gib, args.context)
                .map_err(|e| e.to_string())?,
        ),
        model.tokenizer.clone(),
        crate::runtime::handle::DEFAULT_STALL_TIMEOUT,
    )?;
    handle.set_speculation(args.speculation.on());
    Ok(handle)
}

#[cfg(not(feature = "engine"))]
fn spawn(_model: &OpenModel, _args: &RunArgs) -> Result<EngineHandle, String> {
    Err(CliError::new(
        crate::errors::Code::Internal,
        "this build of mrun has no inference engine",
    )
    .hint("build with the default features (the `engine` feature)")
    .into())
}

fn print_info(model: &OpenModel, handle: &EngineHandle) {
    let syntax = crate::chat::syntax::registry::ChatSyntax::get(model.syntax()).name;
    print!(
        "{}",
        info_text(
            &model.name,
            syntax,
            &model.dir.display().to_string(),
            handle.info(),
            handle.budget(),
            raised_wired_limit(),
        )
    );
}

/// `iogpu.wired_limit_mb` when it has been raised (non-zero), read once.
fn raised_wired_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| {
        let out = std::process::Command::new("sysctl")
            .args(["-n", "iogpu.wired_limit_mb"])
            .output()
            .ok()?;
        let mb: u64 = String::from_utf8_lossy(&out.stdout).trim().parse().ok()?;
        (mb > 0).then_some(mb << 20)
    })
}

/// The `--info` breakdown (US3-4): memory and budget split, the raised wired limit, the scratch
/// depth, the calibrated chunk lengths and the numerics class.
fn info_text(
    name: &str,
    syntax: &str,
    dir: &str,
    info: &ModelInfo,
    budget: &MemoryBudget,
    wired_limit: Option<u64>,
) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "model      {name} ({}, {syntax})", info.family);
    let _ = writeln!(out, "directory  {dir}");
    let _ = writeln!(out, "identity   {}", info.identity);
    let _ = writeln!(out, "numerics   {}", info.numerics);
    let available = budget
        .available
        .map(|bytes| format!(", {} available", human_bytes(bytes)))
        .unwrap_or_default();
    let _ = writeln!(
        out,
        "memory     {} physical, {} working set{available}",
        human_bytes(budget.physical),
        human_bytes(budget.recommended_working_set)
    );
    if let Some(limit) = wired_limit {
        let _ = writeln!(
            out,
            "wired      limit raised to {} (the budget stays at most physical − 2 GiB)",
            human_bytes(limit)
        );
    }
    let _ = writeln!(
        out,
        "budget     {} (bound by {})",
        human_bytes(budget.budget),
        budget.binding
    );
    let _ = writeln!(out, "  weights  {} (measured)", human_bytes(budget.weights));
    let _ = writeln!(
        out,
        "  scratch  {} (at depth {})",
        human_bytes(budget.scratch),
        budget.scratch_depth
    );
    let _ = writeln!(
        out,
        "  state    {} = {} tokens of context ({} per token; max position {})",
        human_bytes(budget.state_capacity_bytes),
        budget.kv_capacity_tokens,
        human_bytes(info.kv_bytes_per_token),
        info.max_position
    );
    if info.recurrent_bytes > 0 {
        let _ = writeln!(
            out,
            "  position-bound {} per checkpoint",
            human_bytes(info.recurrent_bytes)
        );
    }
    let chunks: Vec<String> = [0u32, 16_384, 65_536]
        .iter()
        .filter(|&&d| d == 0 || d < budget.kv_capacity_tokens)
        .map(|&d| format!("{} at {}K", info.chunk_len(d), d / 1024))
        .collect();
    let calibrated = if info.time_len.is_unbounded() {
        "memory bound"
    } else {
        "calibrated"
    };
    let _ = writeln!(out, "chunk_len  {} ({calibrated})", chunks.join(", "));
    out
}

/// Ctrl-C during `run`: the first press cancels the running request (the prompt's
/// completed chunks stay cached); a second within a second, or one while no request runs,
/// exits (130).
#[derive(Clone, Debug, Default)]
struct Interrupt {
    state: Arc<Mutex<InterruptState>>,
}

#[derive(Debug, Default)]
struct InterruptState {
    active: Option<Ticket>,
    last: Option<Instant>,
}

#[derive(Debug, Eq, PartialEq)]
enum OnInterrupt {
    Cancel,
    Exit,
}

/// A second press within this long exits.
const DOUBLE_PRESS: Duration = Duration::from_secs(1);

fn on_interrupt(running: bool, last: Option<Instant>, now: Instant) -> OnInterrupt {
    let double = last.is_some_and(|last| now.saturating_duration_since(last) < DOUBLE_PRESS);
    if running && !double {
        OnInterrupt::Cancel
    } else {
        OnInterrupt::Exit
    }
}

impl Interrupt {
    /// Handles SIGINT on a background thread from now on.
    fn install() -> Self {
        let interrupt = Self::default();
        let handler = interrupt.clone();
        let spawned = std::thread::Builder::new()
            .name("ctrl-c".into())
            .spawn(move || {
                let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                else {
                    return;
                };
                runtime.block_on(async move {
                    while tokio::signal::ctrl_c().await.is_ok() {
                        if handler.pressed(Instant::now()) == OnInterrupt::Exit {
                            eprintln!();
                            std::process::exit(130);
                        }
                    }
                });
            });
        if spawned.is_err() {
            eprintln!("warning: Ctrl-C will not cancel a running request");
        }
        interrupt
    }

    fn pressed(&self, now: Instant) -> OnInterrupt {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let action = on_interrupt(state.active.is_some(), state.last, now);
        state.last = Some(now);
        if action == OnInterrupt::Cancel
            && let Some(ticket) = &state.active
        {
            ticket.cancel();
            eprintln!("\n(cancelling; press Ctrl-C again to quit)");
        }
        action
    }

    fn running(&self, ticket: Option<Ticket>) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .active = ticket;
    }
}

/// The most tool rounds one turn may take.
const ROUNDS: usize = 20;

/// The most bytes of images tools may add to one chat; later ones become a note.
const MAX_TOOL_IMAGE_BYTES: usize = 12 << 20;

/// Adds a call's result to `request`; its images when the model reads them (`vision`: pixels per
/// token side), else a placeholder each, as the APIs do.
fn push_result(request: &mut ChatRequest, id: String, outcome: Outcome, vision: Option<u32>) {
    let options = DecodeOptions {
        vision,
        ..Default::default()
    };
    let mut held: usize = request.images.iter().map(|i| i.image.bytes.len()).sum();
    let mut content = Content::of(outcome.text);
    for image in &outcome.images {
        held += image.data.len() / 4 * 3;
        let placed = if held > MAX_TOOL_IMAGE_BYTES {
            Err("this chat holds 12 MB of images".to_string())
        } else {
            content
                .tool_image(options, ImageSource::Base64(&image.data), "content")
                .map_err(|e| e.message)
        };
        if let Err(why) = placed {
            content.line(&format!("[image not sent: {why}]"));
        }
    }
    content.push_result(request, id, outcome.is_error);
}

/// The terminal chat's tool servers: started now, stopped with the chat.
struct Tools {
    runtime: tokio::runtime::Runtime,
    registry: crate::mcp::Registry,
    /// Qualified name → (server, tool).
    names: std::collections::HashMap<String, (String, String)>,
    /// Tools the user answered "always" for; one that takes a `url`, for that host only.
    always: std::collections::HashSet<String>,
    next: u32,
    /// Where answers come from: stdin (tests script them).
    answer: fn() -> Option<String>,
}

impl Tools {
    fn start(servers: &[String]) -> Result<(Tools, Vec<ToolDef>), String> {
        Self::start_in(crate::cli::mrun_home(), servers)
    }

    fn start_in(
        home: std::path::PathBuf,
        servers: &[String],
    ) -> Result<(Tools, Vec<ToolDef>), String> {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .map_err(|e| e.to_string())?;
        let registry = crate::mcp::Registry::new(home);
        let list = runtime.block_on(registry.list(true));
        let mut names = std::collections::HashMap::new();
        let mut defs = Vec::new();
        let mut shown = Vec::new();
        for name in servers {
            let Some(s) = list["servers"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|s| s["name"] == name.as_str())
            else {
                return Err(format!(
                    "no server {name} in {}; `mrun mcp ls` lists them",
                    list["path"].as_str().unwrap_or("mcp.json")
                ));
            };
            if let Some(e) = s["error"].as_str() {
                return Err(format!("{name}: {e}"));
            }
            let tools = s["tools"].as_array().cloned().unwrap_or_default();
            for t in &tools {
                let (Some(q), Some(tool)) = (t["qualified"].as_str(), t["name"].as_str()) else {
                    continue;
                };
                names.insert(q.to_string(), (name.clone(), tool.to_string()));
                defs.push(ToolDef {
                    name: q.into(),
                    description: t["description"].as_str().unwrap_or("").into(),
                    schema: t["input_schema"].clone(),
                    ..Default::default()
                });
            }
            let host = s["host"]
                .as_str()
                .map(|h| format!(", calls go to {h}"))
                .unwrap_or_default();
            shown.push(format!("{name} ({} tools{host})", tools.len()));
        }
        eprintln!("tools: {}; each call asks first", shown.join(", "));
        Ok((
            Tools {
                runtime,
                registry,
                names,
                always: Default::default(),
                next: 0,
                answer: read_line,
            },
            defs,
        ))
    }

    /// Asks, runs and returns one call's result.
    fn run(&mut self, name: &str, raw_args: &str) -> Outcome {
        let Some((server, tool)) = self.names.get(name).cloned() else {
            return Outcome::error(format!("No tool {name} is on in this chat."));
        };
        let args: serde_json::Value = match serde_json::from_str(if raw_args.trim().is_empty() {
            "{}"
        } else {
            raw_args
        }) {
            Ok(v) => v,
            Err(_) => return Outcome::error("The arguments were not valid JSON."),
        };
        let shown = printable(&args.to_string()).into_owned();
        let whole = shown.chars().count() <= ARGS_SHOWN;
        eprintln!(
            "\n  ⚙ {} › {}  {}",
            printable(&server),
            printable(&tool),
            one_line(&shown, ARGS_SHOWN)
        );
        let host = args["url"]
            .as_str()
            .map(|url| printable(&crate::mcp::config::host_of(url)).into_owned());
        let always = format!("{name} {}", host.as_deref().unwrap_or_default());
        if !self.always.contains(&always) {
            let always_for = host
                .as_ref()
                .map(|host| format!(" for {host}"))
                .unwrap_or_default();
            let view = if whole { "" } else { " / [v]iew all of it" };
            let mut answer;
            loop {
                eprint!("  Run it? [y]es / [a]lways{always_for}{view} / [n]o: ");
                let _ = std::io::stderr().flush();
                answer = (self.answer)();
                if whole || !matches!(answer.as_deref().map(str::trim), Some("v" | "V" | "view")) {
                    break;
                }
                eprintln!("{shown}");
            }
            match answer.as_deref().map(str::trim) {
                Some("y" | "Y" | "yes") => {}
                Some("a" | "A" | "always") => {
                    self.always.insert(always);
                }
                _ => {
                    eprintln!("  ✗ denied");
                    return Outcome::error("The user declined this call.");
                }
            }
        }
        let outcome = self
            .runtime
            .block_on(self.registry.call(&server, &tool, args));
        let lines = outcome.text.lines().count();
        if outcome.is_error {
            eprintln!("  ✗ {}", one_line(&printable(&outcome.text), 160));
        } else {
            let images = match outcome.images.len() {
                0 => String::new(),
                1 => ", 1 image".into(),
                n => format!(", {n} images"),
            };
            eprintln!(
                "  ✓ {lines} {}{images}",
                if lines == 1 { "line" } else { "lines" }
            );
        }
        // A denial matters when it can be allowed or the call failed (a probe is noise).
        for d in outcome
            .denials
            .iter()
            .filter(|d| d.fix.is_some() || outcome.is_error)
        {
            match &d.fix {
                Some(fix) => eprintln!(
                    "  sandbox: {} · to allow it: {}",
                    printable(&d.text),
                    printable(&fix.command(&server))
                ),
                None => eprintln!("  sandbox: {}", printable(&d.text)),
            }
        }
        outcome
    }
}

/// Characters of a call's arguments shown before the question; `v` shows them all.
const ARGS_SHOWN: usize = 200;

/// Writes a piece of the reply: as it is into a file or pipe, [`printable`] on a terminal, where
/// an escape sequence could redraw the question a tool call waits on.
fn write_reply(text: &str) {
    let mut out = std::io::stdout();
    let shown = if out.is_terminal() {
        printable(text)
    } else {
        text.into()
    };
    let _ = out.write_all(shown.as_bytes());
    let _ = out.flush();
}

fn one_line(text: &str, max: usize) -> String {
    let line = text.lines().next().unwrap_or("");
    if line.chars().count() > max {
        format!("{}…", line.chars().take(max).collect::<String>())
    } else {
        line.to_string()
    }
}

/// One line of stdin (the chat's messages and the answers to tool questions alike).
fn read_line() -> Option<String> {
    let mut line = String::new();
    match std::io::stdin().read_line(&mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => Some(line),
    }
}

struct Chat<'a> {
    model: &'a OpenModel,
    handle: &'a EngineHandle,
    request: ChatRequest,
    sampling: Sampling,
    max_tokens: u32,
    stop: Vec<String>,
    interrupt: Interrupt,
    tools: Option<Tools>,
}

impl<'a> Chat<'a> {
    fn new(
        model: &'a OpenModel,
        handle: &'a EngineHandle,
        args: &RunArgs,
        sampling: Sampling,
    ) -> Self {
        let mut request = ChatRequest::new(ApiKind::Chat);
        request.system = args.system.iter().cloned().collect();
        if args.think {
            request.reasoning = ReasoningCtl::On { budget: None };
        }
        Self {
            model,
            handle,
            request,
            sampling,
            max_tokens: args.max_tokens,
            stop: args.stop.clone(),
            interrupt: Interrupt::default(),
            tools: None,
        }
    }

    fn repl(&mut self) -> u8 {
        let interactive = std::io::stdin().is_terminal();
        if interactive {
            eprintln!("Type a message; /clear starts over, /info shows the budget, /exit quits.");
        }
        loop {
            if interactive {
                print!(">>> ");
                let _ = std::io::stdout().flush();
            }
            let Some(line) = read_line() else {
                return 0;
            };
            let line = line.trim();
            match line {
                "" => continue,
                "/exit" | "/quit" | "/bye" => return 0,
                "/clear" => {
                    self.drop_from(0);
                    if let Err(error) = self.handle.reset() {
                        eprintln!("error: {error}");
                        return 1;
                    }
                    eprintln!("(conversation cleared)");
                }
                "/info" => print_info(self.model, self.handle),
                text if text.starts_with('/') => {
                    eprintln!("unknown command {text}; try /clear, /info or /exit");
                }
                text => {
                    let code = self.turn(text);
                    if code != 0 && !interactive {
                        return code;
                    }
                }
            }
        }
    }

    /// Forgets the messages from `start` on, with their images.
    fn drop_from(&mut self, start: usize) {
        self.request.messages.truncate(start);
        self.request.images.retain(|i| i.message < start);
    }

    /// One user turn: the reply, and while it calls tools, each call (asked first) and the
    /// reply that follows (at most 20 rounds).
    fn turn(&mut self, text: &str) -> u8 {
        let start = self.request.messages.len();
        self.request.messages.push(Message::user_text(text));
        let vision = self.handle.info().vision.map(|v| v.token_px());
        for _ in 0..ROUNDS {
            let calls = match self.reply(start) {
                Ok(calls) => calls,
                Err(code) => return code,
            };
            if calls.is_empty() {
                return 0;
            }
            let Some(tools) = self.tools.as_mut() else {
                return 0;
            };
            for (id, name, raw_args) in calls {
                let outcome = tools.run(&name, &raw_args);
                push_result(&mut self.request, id, outcome, vision);
            }
        }
        eprintln!("(stopped after {ROUNDS} tool rounds; send a message to continue)");
        0
    }

    /// Renders, generates and streams one reply; returns the tool calls it made. On failure the
    /// turn's messages (from `start`) are dropped.
    fn reply(&mut self, start: usize) -> Result<Vec<(String, String, String)>, u8> {
        let ctx = RenderContext {
            template: &self.model.template,
            tokenizer: &self.model.tokenizer,
            syntax: self.model.syntax(),
            supports_thinking: self.model.supports_thinking(),
        };
        let mut rendered = match render(&self.request, &ctx) {
            Ok(rendered) => rendered,
            Err(error) => {
                self.drop_from(start);
                eprintln!("error: {}", error.message);
                return Err(1);
            }
        };
        // The current turn's replies come back as the ids the model generated.
        {
            let mut ledger = self
                .handle
                .ledger()
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let spliced = splice::splice(
                &ledger,
                &mut rendered.prompt,
                &rendered.replies,
                &self.request.messages,
                &self.request.tools,
            );
            ledger.note_spliced(spliced.tokens);
        }
        let prompt = rendered.prompt.tokens.clone();
        let generation_start = rendered.prompt.generation_start;
        let mut request = GenerateRequest::new(rendered.prompt, self.max_tokens);
        request.sampling = self.sampling;
        request.stop = self.stop.clone();
        let generation = match self.handle.generate(request) {
            Ok(generation) => generation,
            Err(error) => {
                self.drop_from(start);
                eprintln!("error: {error}");
                return Err(1);
            }
        };
        self.interrupt.running(Some(generation.ticket.clone()));
        let mut reply = String::new();
        let mut generated = Vec::new();
        // With tools, the server's own parser splits text from calls (as for agents).
        let mut parser = self.tools.as_ref().map(|_| {
            ChatSyntax::get(self.model.syntax()).new_parser(&ParserConfig {
                tools: self.request.tools.clone(),
                reasoning_open: rendered.reasoning_open,
                buffer_args: true,
                specials: Some(Arc::new(Specials::new(self.model.tokenizer.added_tokens()))),
            })
        });
        let mut calls: Vec<(String, String)> = Vec::new();
        let mut parsed = ParseOut::default();
        let show =
            |parsed: &mut ParseOut, reply: &mut String, calls: &mut Vec<(String, String)>| {
                for event in parsed.events.drain(..) {
                    match event {
                        GenEvent::TextDelta(text) | GenEvent::ReasoningDelta(text) => {
                            write_reply(&text);
                            reply.push_str(&text);
                        }
                        GenEvent::ToolStart { name, .. } => calls.push((name, String::new())),
                        GenEvent::ToolEnd { raw_args, .. } => {
                            if let Some(last) = calls.last_mut() {
                                last.1 = raw_args;
                            }
                        }
                        _ => {}
                    }
                }
            };
        for event in generation.events.iter() {
            let (id, text, held) = match event {
                Event::Token { id, text, held } => {
                    generated.push(id);
                    (id, text, held)
                }
                Event::Flush { text } => (NO_TOKEN, text, 0),
                _ => continue,
            };
            match parser.as_mut() {
                Some(p) => {
                    p.feed(id, &text, held, &mut parsed);
                    show(&mut parsed, &mut reply, &mut calls);
                }
                None => {
                    reply.push_str(&text);
                    write_reply(&text);
                }
            }
        }
        let finished = generation.finished.recv();
        self.interrupt.running(None);
        let Ok(finished) = finished else {
            eprintln!("\nerror: the engine thread has stopped");
            return Err(1);
        };
        if let Some(p) = parser.as_mut() {
            let end = if matches!(finished.reason, FinishReason::Length) {
                ParseEnd::Length
            } else {
                ParseEnd::Stop
            };
            p.finish(end, &mut parsed);
            show(&mut parsed, &mut reply, &mut calls);
        }
        if !reply.ends_with('\n') {
            println!();
        }
        eprintln!("{}", stats_line(&finished));
        match finished.reason {
            FinishReason::Rejected(_) | FinishReason::Error(_) => {
                self.drop_from(start);
                Err(1)
            }
            reason => {
                let cancelled = matches!(reason, FinishReason::Cancelled | FinishReason::Length);
                let mut parts = vec![AssistantPart::Text(reply)];
                let mut made = Vec::new();
                if !cancelled && let Some(tools) = self.tools.as_mut() {
                    for (name, raw_args) in calls {
                        tools.next += 1;
                        let id = format!("call_{}", tools.next);
                        parts.push(AssistantPart::ToolCall {
                            id: id.clone(),
                            name: name.clone(),
                            raw_args: raw_args.clone(),
                        });
                        made.push((id, name, raw_args));
                    }
                }
                if let FinishReason::Stop {
                    stop: None,
                    eos_token: Some(eos),
                } = reason
                {
                    self.handle
                        .ledger()
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner)
                        .record(Reply {
                            prompt,
                            generation_start,
                            generated,
                            eos,
                            canonical: ReplyParts::of_message(&parts)
                                .canonical(&self.request.tools),
                        });
                }
                self.request.messages.push(Message::Assistant(parts));
                Ok(made)
            }
        }
    }
}

fn stats_line(finished: &Finished) -> String {
    let s = &finished.stats;
    let reason = match &finished.reason {
        FinishReason::Stop {
            stop: Some(stop), ..
        } => format!("stop {stop:?}"),
        FinishReason::Stop { .. } => "stop".into(),
        FinishReason::Length => "length".into(),
        FinishReason::Repetition => "stopped: repeating output".into(),
        FinishReason::Cancelled => "cancelled".into(),
        FinishReason::Rejected(why) => format!("rejected: {why}"),
        FinishReason::Error(why) => format!("error: {why}"),
    };
    let ttft = s
        .ttft
        .map_or_else(|| "-".into(), |t| format!("{:.2} s", t.as_secs_f64()));
    format!(
        "[{} prompt ({} cached) · {} generated (limit {}) · TTFT {ttft} · prefill {:.0} tok/s · decode {:.1} tok/s · {reason}]",
        s.prompt_tokens,
        s.cached_tokens,
        s.generated_tokens,
        s.max_tokens,
        s.prefill_tps,
        s.decode_tps
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use mrun_engine::{LayerKind, Numerics, TimeLen};

    #[derive(Debug, clap::Parser)]
    struct Cli {
        #[command(flatten)]
        run: RunArgs,
    }

    fn args(argv: &[&str]) -> RunArgs {
        Cli::try_parse_from(std::iter::once("run").chain(argv.iter().copied()))
            .unwrap()
            .run
    }

    #[test]
    fn each_tool_call_asks_yes_always_or_no() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static ANSWER: AtomicUsize = AtomicUsize::new(0);
        fn scripted() -> Option<String> {
            let answers = ["n", "y", "a", "a", "n", "v", "v", "n"];
            answers
                .get(ANSWER.fetch_add(1, Ordering::SeqCst))
                .map(|a| (*a).to_string())
        }
        let home = tempfile::tempdir().unwrap();
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("a.txt"), "hi").unwrap();
        // The workspace tools of this test binary's sibling `mrun` are not built here: a
        // shell server answers the protocol instead.
        let server = r#"while read -r l; do id=$(printf %s "$l" | sed -n 's/.*"id":\([0-9]*\).*/\1/p'); [ -z "$id" ] && continue; case "$l" in *initialize*) r='{"protocolVersion":"2025-06-18","capabilities":{}}';; *tools/list*) r='{"tools":[{"name":"read","inputSchema":{"type":"object"}}]}';; *) echo call >> calls; r='{"content":[{"type":"text","text":"hi"}]}';; esac; printf '{"jsonrpc":"2.0","id":%s,"result":%s}\n' "$id" "$r"; done"#;
        std::fs::write(
            home.path().join("mcp.json"),
            serde_json::json!({"mcpServers": {"ws": {"command": "/bin/sh", "args": ["-c", server], "cwd": root.path(), "sandbox": false}}}).to_string(),
        )
        .unwrap();
        let (mut tools, defs) = Tools::start_in(home.path().into(), &["ws".into()]).unwrap();
        assert_eq!(defs[0].name, "ws__read");
        tools.answer = scripted;
        let calls = || {
            std::fs::read_to_string(root.path().join("calls"))
                .unwrap_or_default()
                .lines()
                .count()
        };
        let mut read = || {
            let outcome = tools.run("ws__read", "{}");
            (outcome.text, outcome.is_error)
        };
        assert_eq!(read(), ("The user declined this call.".into(), true));
        assert_eq!(calls(), 0, "no call before yes");
        assert_eq!(read(), ("hi".into(), false));
        assert_eq!(read(), ("hi".into(), false));
        assert_eq!(read(), ("hi".into(), false), "always: no question");
        assert_eq!(ANSWER.load(Ordering::SeqCst), 3);
        assert_eq!(calls(), 3);
        // For a call that takes a URL, "always" covers that host only.
        let mut open = |url: &str| {
            tools
                .run("ws__read", &format!(r#"{{"url":"{url}"}}"#))
                .is_error
        };
        assert!(!open("https://a.example/1") && !open("https://a.example/2"));
        assert_eq!(ANSWER.load(Ordering::SeqCst), 4);
        assert!(open("https://b.example/1"), "another host asks again");
        assert_eq!((ANSWER.load(Ordering::SeqCst), calls()), (5, 5));
        // A call longer than the line can be read whole before the answer; that runs nothing.
        let long = format!(
            r#"{{"url":"https://c.example/{}"}}"#,
            "x".repeat(ARGS_SHOWN)
        );
        assert!(tools.run("ws__read", &long).is_error);
        assert_eq!((ANSWER.load(Ordering::SeqCst), calls()), (8, 5));
        assert!(tools.run("other__x", "{}").is_error);
        let missing = Tools::start_in(home.path().into(), &["nope".into()])
            .err()
            .unwrap_or_default();
        assert!(missing.contains("no server nope"), "{missing}");
    }

    #[test]
    fn text_from_elsewhere_cannot_steer_the_terminal() {
        let hostile = "a\u{1b}[2J\r\u{9b}1mb\u{202e}c";
        assert_eq!(
            printable(hostile),
            "a\u{fffd}[2J\u{fffd}\u{fffd}1mb\u{fffd}c"
        );
        let plain = "fn main() {\n\tprintln!(\"ä 日本 🦀\");\n}";
        assert!(matches!(printable(plain), std::borrow::Cow::Borrowed(text) if text == plain));
    }

    #[test]
    fn a_results_images_reach_a_model_that_reads_them() {
        use crate::mcp::client::Picture;
        use base64::Engine;
        let outcome = |bytes: &[u8]| Outcome {
            text: "the page".into(),
            images: vec![Picture {
                media: "image/png",
                data: base64::engine::general_purpose::STANDARD.encode(bytes),
            }],
            ..Default::default()
        };
        let png = crate::chat::image::tests::png(64, 64, [1, 2, 3, 255]);
        let mut request = ChatRequest::new(ApiKind::Chat);
        request.messages.push(Message::user_text("look"));
        push_result(&mut request, "a".into(), outcome(&png), Some(32));
        assert_eq!((request.images[0].message, request.images[0].at), (1, 8));
        // Without vision, and past the chat's limit, the model reads why there is none.
        push_result(&mut request, "b".into(), outcome(&png), None);
        let much = vec![0; MAX_TOOL_IMAGE_BYTES + 3];
        push_result(&mut request, "c".into(), outcome(&much), Some(32));
        assert_eq!(request.images.len(), 1);
        let text = |i: usize| match &request.messages[i] {
            Message::Tool(result) => result.content.clone(),
            other => panic!("{other:?}"),
        };
        assert!(text(2).contains("the model reads no images"), "{}", text(2));
        assert!(text(3).contains("[image not sent: this chat holds 12 MB"));
    }

    #[test]
    fn usage_errors_are_found_before_loading() {
        assert!(check_args(&args(&["m", "--prompt", "hi"])).is_ok());
        for (argv, says) in [
            (&["m", "--prompt", "  "][..], "empty"),
            (&["m", "--max-tokens", "0"], "--max-tokens"),
            (&["m", "--temperature=-1"], "temperature"),
            (&["m", "--top-p", "0"], "top_p"),
            (&["m", "--min-p", "2"], "min_p"),
            (
                &[
                    "m", "--stop", "a", "--stop", "b", "--stop", "c", "--stop", "d", "--stop", "e",
                ],
                "stop",
            ),
        ] {
            let error = check_args(&args(argv)).unwrap_err();
            assert!(error.contains(says), "{argv:?}: {error}");
        }
        let huge = "x".repeat(MAX_PROMPT_BYTES + 1);
        let error = check_args(&args(&["m", "--prompt", &huge])).unwrap_err();
        assert!(error.contains("bytes"), "{error}");
    }

    #[test]
    fn ctrl_c_cancels_once_and_exits_on_a_second_press() {
        let now = Instant::now();
        assert_eq!(on_interrupt(true, None, now), OnInterrupt::Cancel);
        assert_eq!(
            on_interrupt(true, Some(now), now + Duration::from_millis(400)),
            OnInterrupt::Exit
        );
        assert_eq!(
            on_interrupt(true, Some(now), now + Duration::from_millis(1500)),
            OnInterrupt::Cancel
        );
        // At the prompt, Ctrl-C quits.
        assert_eq!(on_interrupt(false, None, now), OnInterrupt::Exit);
        // Without a running request a press only records the time.
        let interrupt = Interrupt::default();
        assert_eq!(interrupt.pressed(now), OnInterrupt::Exit);
    }

    #[test]
    fn info_shows_the_breakdown() {
        let gib = 1u64 << 30;
        let info = ModelInfo {
            identity: "abc123".into(),
            family: "qwen3_5".into(),
            layer_kinds: vec![LayerKind::Linear, LayerKind::FullAttention],
            max_position: 262_144,
            kv_bytes_per_token: 32 << 10,
            recurrent_bytes: 51 << 20,
            numerics: Numerics {
                nax: false,
                gpu_arch: "applegpu_g16s".into(),
            },
            time_len: TimeLen::from_points(vec![(0, 2048), (16_384, 1536), (65_536, 512)]),
            ..ModelInfo::default()
        };
        let budget = MemoryBudget {
            physical: 48 * gib,
            recommended_working_set: 37 * gib,
            available: Some(40 * gib),
            budget: 37 * gib,
            binding: mrun_engine::Binding::WorkingSet,
            weights: 5 * gib,
            scratch: 3 * gib,
            scratch_depth: 262_144,
            state_capacity_bytes: 29 * gib,
            kv_capacity_tokens: 262_144,
        };
        let text = info_text("qwen3.5", "qwen-xml", "/m", &info, &budget, Some(46 * gib));
        let want = format!(
            "model      qwen3.5 (qwen3_5, qwen-xml)\n\
             directory  /m\n\
             identity   abc123\n\
             numerics   applegpu_g16s, nuvec\n\
             memory     {} physical, {} working set, {} available\n\
             wired      limit raised to {} (the budget stays at most physical − 2 GiB)\n\
             budget     {} (bound by working set)\n  weights  {} (measured)\n  scratch  {} (at depth 262144)\n  \
             state    {} = 262144 tokens of context ({} per token; max position 262144)\n  \
             position-bound {} per checkpoint\n\
             chunk_len  2048 at 0K, 1536 at 16K, 512 at 64K (calibrated)\n",
            human_bytes(48 * gib),
            human_bytes(37 * gib),
            human_bytes(40 * gib),
            human_bytes(46 * gib),
            human_bytes(37 * gib),
            human_bytes(5 * gib),
            human_bytes(3 * gib),
            human_bytes(29 * gib),
            human_bytes(32 << 10),
            human_bytes(51 << 20),
        );
        assert_eq!(text, want);
        // No raised limit, no calibration.
        let plain = ModelInfo {
            time_len: TimeLen::unbounded(),
            ..info
        };
        let text = info_text("q", "s", "/m", &plain, &budget, None);
        assert!(!text.contains("wired"));
        assert!(text.ends_with("chunk_len  2048 at 0K, 2048 at 16K, 512 at 64K (memory bound)\n"));
    }
}
