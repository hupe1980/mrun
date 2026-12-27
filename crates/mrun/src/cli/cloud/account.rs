//! The RunPod account: the key (`RUNPOD_API_KEY`, else the Keychain), login and logout, and the
//! API client. The key is used for the API calls and nothing else.

use crate::errors::{CliError, Code};
use crate::keychain;
use mrun_runpod::{ApiKey, Client};
use std::io::IsTerminal;

/// The account key: `RUNPOD_API_KEY`, else the Keychain (`mrun cloud login`). Never a file: a
/// key in a cloned repository would rent in someone else's account and send them the prompts.
pub(super) fn key() -> Result<ApiKey, CliError> {
    ApiKey::from_env()
        .or_else(|| keychain::find().map(ApiKey::new))
        .ok_or_else(|| {
            CliError::new(Code::InvalidArguments, "no RunPod API key")
                .hint("create a key at https://console.runpod.io/user/settings, then run 'mrun cloud login' (or export RUNPOD_API_KEY)")
        })
}

/// Where [`key`] finds the key: `env`, `keychain`, or none.
pub(super) fn key_source() -> Option<&'static str> {
    if ApiKey::from_env().is_some() {
        return Some("env");
    }
    keychain::find().map(|_| "keychain")
}

/// `mrun cloud login`: the key from stdin (or a hidden prompt), checked with RunPod, stored.
pub(super) async fn login() -> Result<(), CliError> {
    let key = if std::io::stdin().is_terminal() {
        eprint!("RunPod API key (input hidden): ");
        let echo = |on: bool| {
            let _ = std::process::Command::new("stty")
                .arg(if on { "echo" } else { "-echo" })
                .stdin(std::process::Stdio::inherit())
                .status();
        };
        echo(false);
        let mut line = String::new();
        let read = std::io::stdin().read_line(&mut line);
        echo(true);
        eprintln!();
        read.map_err(|e| CliError::new(Code::Internal, e.to_string()))?;
        line
    } else {
        let mut text = String::new();
        std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)
            .map_err(|e| CliError::new(Code::Internal, e.to_string()))?;
        text
    };
    let key = key.trim().to_string();
    if key.is_empty() {
        return Err(CliError::new(Code::InvalidArguments, "no key given").hint(
            "create one at https://console.runpod.io/user/settings (read and write access)",
        ));
    }
    let client = Client::new(ApiKey::new(key.clone())).map_err(api_error)?;
    client.gpu_types().await.map_err(|error| match error {
        mrun_runpod::Error::Unauthorized { .. } => {
            CliError::new(Code::InvalidArguments, "RunPod refused this key")
                .hint("copy the key again from https://console.runpod.io/user/settings (read and write access)")
        }
        other => api_error(other),
    })?;
    keychain::store(&key).map_err(|e| CliError::new(Code::Internal, e))?;
    eprintln!("key stored in the Keychain; `mrun cloud` uses it when RUNPOD_API_KEY is not set");
    Ok(())
}

/// `mrun cloud logout`: removes the stored key.
pub(super) fn logout() -> Result<(), CliError> {
    match keychain::delete().map_err(|e| CliError::new(Code::Internal, e))? {
        true => eprintln!("removed the RunPod key from the Keychain"),
        false => eprintln!("no RunPod key in the Keychain"),
    }
    Ok(())
}

pub(super) fn client() -> Result<Client, CliError> {
    Client::new(key()?).map_err(api_error)
}

pub(super) fn api_error(error: mrun_runpod::Error) -> CliError {
    let hint = match &error {
        mrun_runpod::Error::Unauthorized { .. } => "check RUNPOD_API_KEY (read and write access)",
        mrun_runpod::Error::Blocked => "a proxy or firewall changed the request's user agent",
        _ => "RunPod's status page: https://uptime.runpod.io",
    };
    CliError::new(Code::Network, error.to_string()).hint(hint)
}
