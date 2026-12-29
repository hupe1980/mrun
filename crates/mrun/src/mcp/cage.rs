//! The sandbox local MCP servers run in: procage (Seatbelt on macOS, Landlock on
//! Linux) from the server's `sandbox` block. A server reads and writes a private folder of its
//! own, where package managers install and cache too; without a block that is all it gets, with
//! the network only through the cage's proxy to package registries. Secrets and persistence
//! locations stay denied by procage's base profile, and mrun's and the coding agents' own files
//! by this one, also inside a folder the entry opens. Denials come back with procage's suggested
//! change for one-click allow.

use super::config::{Allowed, Sandbox};
use serde::Serialize;
use std::path::{Path, PathBuf};
use tokio::process::{ChildStderr, ChildStdin, ChildStdout};

/// A denial the sandbox reported, with the change that would allow it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Denial {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<Fix>,
    /// The fix as a button: "Allow writing /x".
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
}

/// What "Allow …" adds to the server's block.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Fix {
    Path(Allowed),
    Host { host: String },
}

impl Fix {
    /// The CLI command this fix is (constitution VII).
    pub fn command(&self, server: &str) -> String {
        match self {
            Fix::Host { host } => format!("mrun mcp allow {server} --host {host}"),
            Fix::Path(a) => format!(
                "mrun mcp allow {server} --{} '{}'",
                a.access,
                a.path.display()
            ),
        }
    }

    /// The button's label: "Allow writing /x", "Allow api.github.com".
    pub fn label(&self) -> String {
        match self {
            Fix::Path(a) => {
                let verb = match a.access.as_str() {
                    "write" => "writing",
                    "exec" => "running",
                    _ => "reading",
                };
                format!("Allow {verb} {}", a.path.display())
            }
            Fix::Host { host } => format!("Allow {host}"),
        }
    }
}

/// Most denials one call shows: a program that searches for its files can be refused hundreds.
#[cfg(any(target_os = "macos", target_os = "linux"))]
const SHOWN: usize = 6;

/// How often each denial (process, operation, target) had been reported.
#[cfg(any(target_os = "macos", target_os = "linux"))]
type Seen = std::collections::HashMap<(u32, String, Option<String>), u32>;

/// A started server process: caged, or uncaged when its block says `"sandbox": false`.
#[derive(Debug)]
pub enum Proc {
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    Caged(Box<procage::AsyncChild>, Box<procage::policy::Policy>, Seen),
    Open(tokio::process::Child),
}

impl Proc {
    /// The server's stdin, stdout and stderr, those that are piped and not taken yet.
    pub fn pipes(&mut self) -> (Option<ChildStdin>, Option<ChildStdout>, Option<ChildStderr>) {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Proc::Caged(c, ..) => (c.take_stdin(), c.take_stdout(), c.take_stderr()),
            Proc::Open(c) => (c.stdin.take(), c.stdout.take(), c.stderr.take()),
        }
    }

    /// The denials since the last look, or every one so far (`all`): each fix and each text once,
    /// those with a fix first, at most [`SHOWN`].
    pub fn denials(&mut self, all: bool) -> Vec<Denial> {
        match self {
            #[cfg(any(target_os = "macos", target_os = "linux"))]
            Proc::Caged(child, policy, seen) => {
                let mut out: Vec<Denial> = Vec::new();
                for v in child.violations().iter() {
                    let key = (v.pid, v.operation.clone(), v.target.clone());
                    let new = seen.insert(key, v.repeats) != Some(v.repeats);
                    if !(new || all) {
                        continue;
                    }
                    let fix = fix(policy, v);
                    let denial = Denial {
                        text: v.to_string(),
                        label: fix.as_ref().map(Fix::label),
                        fix,
                    };
                    let known = |d: &Denial| {
                        d.text == denial.text || (d.fix.is_some() && d.fix == denial.fix)
                    };
                    if !out.iter().any(known) {
                        out.push(denial);
                    }
                }
                out.sort_by_key(|d| d.fix.is_none());
                out.truncate(SHOWN);
                out
            }
            Proc::Open(_) => Vec::new(),
        }
    }
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn fix(policy: &procage::policy::Policy, v: &procage::Violation) -> Option<Fix> {
    use procage::policy::{Access, FsTarget};
    if v.denied_by == procage::DeniedBy::Allowlist {
        // "host:port (reason)"
        let target = v.target.as_deref()?;
        let host = target.split(' ').next()?.rsplit_once(':')?.0;
        return Some(Fix::Host { host: host.into() });
    }
    match procage::suggest(policy, v)? {
        procage::Suggestion::Allow(rule) => {
            let path = match &rule.target {
                FsTarget::Literal(p) | FsTarget::Subpath(p) => PathBuf::from(p.to_str()?),
                _ => return None,
            };
            let access = match rule.access {
                Access::Write => "write",
                Access::Exec => "exec",
                _ => "read",
            };
            Some(Fix::Path(Allowed {
                access: access.into(),
                path,
            }))
        }
        // Weakening changes (protections, hard denies, signals) are never offered by one click.
        _ => None,
    }
}

/// Package managers keep what they download in the server's private folder: a shared cache one
/// server can write is code another one runs.
fn package_env(private: &Path) -> [(&'static str, PathBuf); 6] {
    [
        ("npm_config_cache", private.join("npm")),
        ("npm_config_store_dir", private.join("pnpm")),
        ("BUN_INSTALL_CACHE_DIR", private.join("bun")),
        ("UV_CACHE_DIR", private.join("uv/cache")),
        ("UV_TOOL_DIR", private.join("uv/tools")),
        ("UV_PYTHON_INSTALL_DIR", private.join("uv/python")),
    ]
}

/// What a program installed in the home folder needs to run beside itself: its toolchain
/// (`~/.nvm/versions/node/v24`, a venv), of shared folders like `~/.local` only `bin` and `lib`.
/// Programs elsewhere are in the base profile.
fn toolchain(program: &Path, home: &Path) -> Vec<PathBuf> {
    let real = program.canonicalize().unwrap_or_else(|_| program.into());
    let mut out = Vec::new();
    for path in [program, &real] {
        let Some(bin) = path.parent().filter(|b| b.ends_with("bin")) else {
            continue;
        };
        let Some(prefix) = bin.parent().filter(|p| p.starts_with(home)) else {
            continue;
        };
        if [home, &home.join(".local"), &home.join(".cargo")].contains(&prefix) {
            out.extend([bin.to_path_buf(), prefix.join("lib")]);
        } else {
            out.push(prefix.to_path_buf());
        }
    }
    out.retain(|p| p.exists());
    out.dedup();
    out
}

/// The project of the script an entry runs (`node ~/srv/dist/index.js`): the nearest folder with
/// a manifest, else the script's own; of a script in the home folder itself only the file.
fn project(args: &[PathBuf], home: &Path) -> Option<PathBuf> {
    let script = args.first().filter(|a| a.is_absolute() && a.is_file())?;
    let dir = script.parent()?;
    let inside = |p: &&Path| p.starts_with(home) && *p != home;
    if !inside(&dir) {
        return Some(script.clone());
    }
    let manifest = |p: &&Path| {
        ["package.json", "pyproject.toml", ".venv", ".git"]
            .iter()
            .any(|m| p.join(m).exists())
    };
    let found = dir.ancestors().take_while(inside).find(manifest);
    Some(found.unwrap_or(dir).to_path_buf())
}

/// Existing files that lie inside `opened` and belong to the user's agents: all of mrun's home but
/// the server's own folder and the models, and the folders of the clients mrun starts, whose
/// conversations are as private as their logins. procage itself denies the login files.
fn hidden(sandbox: &Sandbox, opened: &[PathBuf], home: &Path) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = [
        ".claude",
        ".codex",
        ".config/opencode",
        ".local/share/opencode",
        "Library/Application Support/Claude",
    ]
    .iter()
    .map(|p| home.join(p))
    .collect();
    let servers = sandbox.private.parent();
    for dir in [servers.and_then(Path::parent), servers]
        .into_iter()
        .flatten()
    {
        let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
        paths.extend(
            entries
                .map(|e| e.path())
                .filter(|p| !sandbox.private.starts_with(p) && !p.ends_with("models")),
        );
    }
    paths.retain(|p| {
        p.exists()
            && opened.iter().any(|o| p.starts_with(o))
            && !sandbox.allow.iter().any(|a| a.path.starts_with(p))
    });
    paths
}

/// `path` with links resolved, as the kernel compares it.
fn real(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.into())
}

/// The policy of a block: the private folder, the workspace read-only (or writable), the program
/// itself runnable, the env names passed, the network through the proxy when hosts are listed.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn policy(
    sandbox: &Sandbox,
    program: &Path,
    args: &[PathBuf],
    env_names: &[String],
) -> Result<procage::policy::Policy, String> {
    use procage::policy::presets::{agent_readonly, agent_workspace};
    use procage::policy::{AbsPath, Access, EnvPolicy, FsRule, FsTarget, Network};
    let abs = |p: &Path| {
        AbsPath::new(p.to_string_lossy().as_bytes()).map_err(|e| format!("{}: {e}", p.display()))
    };
    let home = std::env::home_dir().ok_or("no home folder")?;
    let (root, private) = (real(sandbox.root()), real(&sandbox.private));
    let mut policy = if sandbox.writes() {
        agent_workspace(&abs(&root)?)
    } else {
        agent_readonly(&abs(&root)?)
    };
    let mut tree = |access, path: &Path| -> Result<(), String> {
        policy
            .fs
            .push(FsRule::new(access, FsTarget::Subpath(abs(path)?)));
        Ok(())
    };
    if private != root {
        tree(Access::Write, &private)?;
        tree(Access::Exec, &private)?;
    }
    let mut opened = toolchain(program, &home);
    opened.extend(project(args, &home));
    for dir in &opened {
        tree(Access::Exec, dir)?;
    }
    opened.extend([sandbox.root().to_path_buf(), root]);
    for path in hidden(sandbox, &opened, &home) {
        tree(Access::Hide, &real(&path))?;
    }
    if program.is_absolute() {
        policy
            .fs
            .push(FsRule::new(Access::Exec, FsTarget::Literal(abs(program)?)));
    }
    for a in &sandbox.allow {
        let access = match a.access.as_str() {
            "write" => Access::Write,
            "exec" => Access::Exec,
            _ => Access::Read,
        };
        policy
            .fs
            .push(FsRule::new(access, FsTarget::Literal(abs(&a.path)?)));
    }
    if let EnvPolicy::Allowlist(list) = &mut policy.env {
        list.extend(env_names.iter().cloned());
        list.extend(package_env(&private).map(|(name, _)| name.to_string()));
    }
    policy.net = if sandbox.hosts.is_empty() {
        Network::None
    } else {
        let allow = procage::policy::net::Allowlist::new(&sandbox.hosts);
        Network::Proxy(allow.map_err(|e| e.to_string())?)
    };
    Ok(policy)
}

/// Creates the private folder, for this user only.
fn create_private(dir: &Path) -> Result<(), String> {
    let mut builder = std::fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
    builder
        .create(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn cage(policy: &procage::policy::Policy) -> Result<procage::Cage, String> {
    let options = procage::CageOptions::default().with_file_violations();
    // Landlock matches the program's own file and the trust-handoff paths as they are at
    // spawn; accept that (macOS enforces both exactly).
    #[cfg(target_os = "linux")]
    let options = {
        use procage::policy::{Construct, LowerOptions};
        options.with_lower(
            LowerOptions::default()
                .allow(Construct::FsLiteral)
                .allow(Construct::FsHide)
                .accept_spawn_snapshot(),
        )
    };
    procage::Cage::with_options(policy, &options)
        .map_err(|e| format!("sandbox: {e} ({UNCAGED_HINT})"))
}

/// Starts `command` in the cage of `sandbox`, or uncaged without one.
pub fn spawn(
    command: &mut tokio::process::Command,
    sandbox: Option<&Sandbox>,
    program: &Path,
    env_names: &[String],
) -> Result<Proc, String> {
    let Some(sandbox) = sandbox else {
        return command.spawn().map(Proc::Open).map_err(|e| e.to_string());
    };
    if !available() {
        return Err(format!("this system cannot sandbox it; {UNCAGED_HINT}"));
    }
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    {
        create_private(&sandbox.private)?;
        let args: Vec<PathBuf> = command.as_std().get_args().map(PathBuf::from).collect();
        let policy = policy(sandbox, program, &args, env_names)?;
        for (name, dir) in package_env(&real(&sandbox.private)) {
            if !env_names.iter().any(|n| n == name) {
                command.env(name, dir);
            }
        }
        let cage = cage(&policy)?;
        command.current_dir(real(sandbox.root()));
        let child = cage
            .spawn_async(command)
            .map_err(|e| format!("sandbox: {e}"))?;
        Ok(Proc::Caged(Box::new(child), Box::new(policy), Seen::new()))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (sandbox, program, env_names);
        Err("no sandbox on this system; set \"sandbox\": false to run this server uncaged".into())
    }
}

/// What a refused cage tells the user to do.
const UNCAGED_HINT: &str =
    "set \"sandbox\": false for this server in mcp.json to run it unconfined";

/// Whether this process can cage children, found once: it must not be sandboxed itself (macOS),
/// and a caged `/bin/true` must run (Linux: Landlock, and user namespaces that work; where they
/// are half-blocked a spawn could wait forever, so the probe gets 5 s on its own thread).
pub fn available() -> bool {
    static AVAILABLE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        #[cfg(target_os = "macos")]
        {
            matches!(procage::macos::is_sandboxed(), Ok(false))
        }
        #[cfg(target_os = "linux")]
        {
            let (tx, rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(probe().unwrap_or(false));
            });
            rx.recv_timeout(std::time::Duration::from_secs(5))
                .unwrap_or(false)
        }
        #[cfg(not(any(target_os = "macos", target_os = "linux")))]
        {
            false
        }
    })
}

#[cfg(target_os = "linux")]
fn probe() -> Option<bool> {
    use procage::policy::{AbsPath, Construct, LowerOptions, presets::agent_workspace};
    use procage::{Cage, CageOptions};
    let dir = std::env::temp_dir().canonicalize().ok()?;
    let root = AbsPath::new(dir.to_string_lossy().as_bytes()).ok()?;
    let options = CageOptions::default().with_lower(
        LowerOptions::default()
            .allow(Construct::FsLiteral)
            .accept_spawn_snapshot(),
    );
    let cage = Cage::with_options(&agent_workspace(&root), &options).ok()?;
    let mut command = std::process::Command::new("/bin/true");
    command
        .current_dir(&dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    let mut child = cage.spawn(&mut command).ok()?;
    Some(child.wait().ok()?.success())
}

#[cfg(all(test, any(target_os = "macos", target_os = "linux")))]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    /// Runs a script, failing (not hanging) when the sandbox does not answer in 30 s.
    async fn run(sandbox: Option<&Sandbox>, script: &str) -> (String, Proc) {
        tokio::time::timeout(
            std::time::Duration::from_secs(30),
            run_inner(sandbox, script),
        )
        .await
        .expect("the caged script did not finish in 30 s")
    }

    async fn run_inner(sandbox: Option<&Sandbox>, script: &str) -> (String, Proc) {
        let mut cmd = tokio::process::Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(script)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null());
        let mut proc = match spawn(&mut cmd, sandbox, Path::new("/bin/sh"), &[]) {
            Ok(p) => p,
            Err(e) if e.contains("capability gaps") => {
                eprintln!("skipped: {e}");
                return (
                    String::from("skipped"),
                    Proc::Open(tokio::process::Command::new("/bin/true").spawn().unwrap()),
                );
            }
            Err(e) => panic!("{e}"),
        };
        let mut out = String::new();
        let (_, stdout, _) = proc.pipes();
        stdout.unwrap().read_to_string(&mut out).await.unwrap();
        match &mut proc {
            Proc::Caged(child, ..) => child.wait().await.unwrap(),
            Proc::Open(child) => child.wait().await.unwrap(),
        };
        (out, proc)
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_caged_server_writes_only_in_its_workspace() {
        if !available() {
            eprintln!("skipped: this system cannot cage children");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        let outside = tempfile::tempdir_in(std::env::home_dir().unwrap()).unwrap();
        let outside = outside.path().canonicalize().unwrap();
        let own = tempfile::tempdir().unwrap();
        let sandbox = Sandbox {
            private: own.path().join("mcp/x"),
            workspace: Some(root.clone()),
            write: true,
            ..Sandbox::default()
        };
        let script = format!(
            "echo in > '{}/a' && echo ok; echo out > '{}/b' 2>/dev/null && echo escaped",
            root.display(),
            outside.display()
        );
        let (out, _) = run(Some(&sandbox), &script).await;
        if out == "skipped" {
            return;
        }
        assert_eq!(out.trim(), "ok");
        assert!(root.join("a").exists());
        assert!(!outside.join("b").exists());

        let readonly = Sandbox {
            private: own.path().join("mcp/x"),
            workspace: Some(root.clone()),
            ..Sandbox::default()
        };
        let (out, _) = run(
            Some(&readonly),
            &format!(
                "cat '{}/a'; echo x > '{}/c' && echo wrote",
                root.display(),
                root.display()
            ),
        )
        .await;
        assert_eq!(out.trim(), "in");

        let (out, _) = run(
            None,
            &format!("echo out > '{}/b' && echo open", outside.display()),
        )
        .await;
        assert_eq!(out.trim(), "open", "\"sandbox\": false runs uncaged");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_server_gets_its_own_folder_and_never_the_secrets_of_an_opened_one() {
        if !available() {
            eprintln!("skipped: this system cannot cage children");
            return;
        }
        // Like `~/.mrun`: the file with every server's keys beside the servers' folders.
        let dir = tempfile::tempdir_in(std::env::home_dir().unwrap()).unwrap();
        let home = dir.path().canonicalize().unwrap();
        std::fs::write(home.join("mcp.json"), "keys").unwrap();
        std::fs::create_dir_all(home.join("mcp/other")).unwrap();
        std::fs::write(home.join("mcp/other/token"), "token").unwrap();
        std::fs::write(home.join("notes"), "notes").unwrap();
        let script = format!(
            "pwd; echo \"$npm_config_cache\"; echo x > own && cat own; cat '{0}/mcp.json' '{0}/mcp/other/token' '{0}/notes'",
            home.display()
        );
        let own = Sandbox {
            private: home.join("mcp/x"),
            ..Sandbox::default()
        };
        let (out, _) = run(Some(&own), &script).await;
        if out == "skipped" {
            return;
        }
        let folder = home.join("mcp/x");
        assert_eq!(
            out,
            format!("{0}\n{0}/npm\nx\n", folder.display()),
            "only its folder"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&folder).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700);
        }
        // Opening the whole folder does not open what is hidden in it.
        let wide = Sandbox {
            workspace: Some(home.parent().unwrap().to_path_buf()),
            ..own
        };
        let (out, _) = run(
            Some(&wide),
            &format!(
                "cat '{0}/mcp.json' '{0}/mcp/other/token' '{0}/mcp/x/own'",
                home.display()
            ),
        )
        .await;
        assert_eq!(out, "x\n");
    }

    #[test]
    fn agents_files_in_an_opened_home_are_hidden() {
        let dir = tempfile::tempdir().unwrap();
        let home = dir.path();
        let secrets = [
            ".claude/history.jsonl",
            ".codex/auth.json",
            ".local/share/opencode/auth.json",
            ".mrun/mcp.json",
        ];
        for file in secrets.iter().chain(&["code/main.rs"]) {
            let file = home.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, "x").unwrap();
        }
        let sandbox = Sandbox {
            private: home.join(".mrun/mcp/x"),
            workspace: Some(home.to_path_buf()),
            ..Sandbox::default()
        };
        let covered =
            |hidden: &[PathBuf], file: &str| hidden.iter().any(|h| home.join(file).starts_with(h));
        let all = hidden(&sandbox, &[home.to_path_buf()], home);
        for file in secrets {
            assert!(covered(&all, file), "{file}: {all:?}");
        }
        assert!(!covered(&all, "code/main.rs"), "{all:?}");
        // Nothing to hide when none of it was opened.
        assert!(hidden(&sandbox, &[home.join("code")], home).is_empty());
    }

    #[test]
    fn login_files_in_an_opened_home_are_denied() {
        use procage::policy::explain::{Decision, Op};
        if !available() {
            eprintln!("skipped: this system cannot cage children");
            return;
        }
        let home = std::env::home_dir().unwrap();
        let own = tempfile::tempdir().unwrap();
        let sandbox = Sandbox {
            private: own.path().join("mcp/x"),
            workspace: Some(home.clone()),
            ..Sandbox::default()
        };
        std::fs::create_dir_all(&sandbox.private).unwrap();
        let policy = policy(&sandbox, Path::new("/bin/sh"), &[], &[]).unwrap();
        let cage = cage(&policy).unwrap();
        let read = |file: &str| cage.explain(Op::Read, home.join(file)).unwrap().decision;
        for file in [
            ".cache/huggingface/token",
            ".claude.json",
            ".codex/auth.json",
            ".config/gh/hosts.yml",
            ".local/share/opencode/auth.json",
            ".netrc",
            ".ssh/id_ed25519",
        ] {
            assert_eq!(read(file), Decision::Denied, "{file}");
        }
        assert_eq!(read("mrun-test-file"), Decision::Allowed);
    }

    #[test]
    fn a_program_in_the_home_folder_brings_its_toolchain() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path().canonicalize().unwrap();
        for dir in [
            ".nvm/v24/bin",
            ".nvm/v24/lib",
            ".local/bin",
            ".local/share",
            "bin",
        ] {
            std::fs::create_dir_all(home.join(dir)).unwrap();
        }
        let of = |p: &str| toolchain(&home.join(p), &home);
        assert_eq!(of(".nvm/v24/bin/npx"), [home.join(".nvm/v24")]);
        assert_eq!(of(".local/bin/uvx"), [home.join(".local/bin")]);
        assert_eq!(of("bin/server"), [home.join("bin")]);
        assert!(of("project/server").is_empty());
        assert!(toolchain(Path::new("/usr/bin/env"), &home).is_empty());
    }

    #[test]
    fn a_script_brings_its_project() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path().canonicalize().unwrap();
        std::fs::create_dir_all(home.join("srv/dist")).unwrap();
        for file in ["srv/package.json", "srv/dist/index.js", "one.py"] {
            std::fs::write(home.join(file), "").unwrap();
        }
        let of = |arg: PathBuf| project(&[arg], &home);
        assert_eq!(of(home.join("srv/dist/index.js")), Some(home.join("srv")));
        assert_eq!(of(home.join("one.py")), Some(home.join("one.py")));
        assert_eq!(of("-y".into()), None);
        assert_eq!(of(home.join("srv")), None, "a folder is not a script");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn the_proxy_refuses_hosts_off_the_list_and_offers_them() {
        if !available() {
            eprintln!("skipped: this system cannot cage children");
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let sandbox = Sandbox {
            private: dir.path().join("mcp/x"),
            hosts: vec!["registry.npmjs.org".into()],
            ..Sandbox::default()
        };
        let (out, mut proc) = run(
            Some(&sandbox),
            "/usr/bin/curl -s -o /dev/null -w '%{http_code}' https://example.com/ || echo refused",
        )
        .await;
        if out == "skipped" {
            return;
        }
        assert!(out.contains("refused") || out.starts_with("000"), "{out}");
        let denials = proc.denials(false);
        assert!(
            denials.iter().any(|d| d.fix
                == Some(Fix::Host {
                    host: "example.com".into()
                })),
            "{denials:?}"
        );
        // The next call does not show it again, unless it fails.
        assert_eq!(proc.denials(false), []);
        assert_eq!(proc.denials(true), denials);
    }

    #[test]
    fn labels_name_the_change() {
        let fix = Fix::Path(Allowed {
            access: "write".into(),
            path: "/x/y".into(),
        });
        assert_eq!(fix.label(), "Allow writing /x/y");
        assert_eq!(Fix::Host { host: "a.b".into() }.label(), "Allow a.b");
    }
}
