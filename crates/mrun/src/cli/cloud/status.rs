//! What RunPod offers and what runs there: `cloud status`, `down`, `gpus` and `models`.

use super::account::{api_error, client, key, key_source};
use super::catalog::{self, Offer};
use super::{PREFIX, agent_get, http, local_relay, mrun_pods, pod_compute, token_of};
use crate::cli::{confirm, info};
use crate::errors::{CliError, Code};
use crate::remote::{AGENT_PORT, human_duration};
use mrun_runpod::{Client, CloudType, GpuType};
use serde_json::{Value, json};

#[derive(Debug, Clone, clap::Args)]
pub struct DownArgs {
    /// Also delete mrun's network volumes (the cached weights).
    #[arg(long)]
    pub volume: bool,
    /// Do not ask before deleting volumes.
    #[arg(long, short = 'y')]
    pub yes: bool,
    /// Port of the local relay.
    #[arg(long, env = "MRUN_PORT", default_value_t = crate::cli::serve::DEFAULT_PORT)]
    pub port: u16,
}

#[derive(Debug, Clone, clap::Args)]
pub struct StatusArgs {
    #[arg(long)]
    pub json: bool,
    /// Port of the local relay.
    #[arg(long, env = "MRUN_PORT", default_value_t = crate::cli::serve::DEFAULT_PORT)]
    pub port: u16,
}

#[derive(Debug, Clone, clap::Args)]
pub struct ModelsArgs {
    /// A Hugging Face repo outside the list: its weights and the GPUs it fits.
    pub repo: Option<String>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Clone, clap::Args)]
pub struct ListArgs {
    #[arg(long)]
    pub json: bool,
}

/// Ends the billing first: every pod is terminated before anything else can fail, and one that
/// cannot be does not keep the others.
pub(super) async fn down(args: DownArgs) -> Result<(), CliError> {
    let client = client()?;
    let mut failed = terminate_all(&client).await?;
    if local_relay(args.port).is_some() {
        match crate::cli::stop::stop(args.port) {
            Ok(_) => info(&format!(
                "stopped the local relay on 127.0.0.1:{}",
                args.port
            )),
            Err(error) => failed.push(format!("the local relay: {}", error.message)),
        }
    }
    if args.volume {
        let volumes = client.list_volumes().await.unwrap_or_else(|error| {
            failed.push(format!("the volumes: {error}"));
            Vec::new()
        });
        for volume in volumes.iter().filter(|v| v.name.starts_with(PREFIX)) {
            let question = format!(
                "Delete network volume {} ({} GB in {}, the cached weights)?",
                volume.name, volume.size_gb, volume.data_center_id
            );
            if confirm(&question, args.yes)? {
                match client.delete_volume(&volume.id).await {
                    Ok(()) => info(&format!("deleted volume {}", volume.name)),
                    Err(error) => failed.push(format!("volume {}: {error}", volume.name)),
                }
            }
        }
    }
    if failed.is_empty() {
        return Ok(());
    }
    Err(
        CliError::new(Code::Network, format!("not stopped: {}", failed.join("; "))).hint(
            "run 'mrun cloud down' again; https://console.runpod.io/pods shows what still bills",
        ),
    )
}

/// Terminates every mrun pod; returns what could not be, after a last look at the account.
pub(super) async fn terminate_all(client: &Client) -> Result<Vec<String>, CliError> {
    let pods = mrun_pods(client).await?;
    if pods.is_empty() {
        info("no mrun pod");
        return Ok(Vec::new());
    }
    let mut failed = Vec::new();
    for pod in &pods {
        match client.terminate_pod(&pod.id).await {
            Ok(()) => info(&format!("terminated pod {} ({})", pod.id, pod.name)),
            Err(error) => failed.push(format!("pod {}: {error}", pod.id)),
        }
    }
    if failed.is_empty() {
        match mrun_pods(client).await {
            Ok(left) => failed.extend(
                left.iter()
                    .map(|pod| format!("pod {} is still listed", pod.id)),
            ),
            Err(error) => failed.push(format!("the last look at the account: {}", error.message)),
        }
    }
    Ok(failed)
}

pub(super) async fn status(args: StatusArgs) -> Result<(), CliError> {
    // Without a key there are no pods to list; the window still needs the answer.
    if args.json && key().is_err() {
        let relay = local_relay(args.port);
        println!("{}", json!({"pods": [], "relay": relay, "key": null}));
        return Ok(());
    }
    let client = client()?;
    let pods = mrun_pods(&client).await?;
    let http = http();
    let mut out = Vec::new();
    for pod in &pods {
        let token = token_of(pod);
        let agent = if pod.is_running() {
            agent_get(
                &http,
                &client.proxy_url(pod, AGENT_PORT),
                "/mrun/status",
                &token,
            )
            .await
            .filter(|(code, _)| *code == 200)
            .map(|(_, body)| body)
        } else {
            None
        };
        out.push(json!({
            "id": pod.id,
            "name": pod.name,
            "state": pod.status,
            "gpu": pod_compute(pod),
            "cost_per_hr": pod.cost_per_hr,
            "model": pod.env.get("MRUN_MODEL"),
            "url": client.proxy_url(pod, AGENT_PORT),
            "agent": agent,
        }));
    }
    let relay = local_relay(args.port);
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(
                &json!({"pods": out, "relay": relay, "key": key_source()})
            )
            .unwrap_or_default()
        );
        return Ok(());
    }
    if out.is_empty() {
        println!("no mrun pod");
    }
    for pod in &out {
        let agent = &pod["agent"];
        println!(
            "pod       {} ({}) {} on {}, ${:.2}/h",
            pod["id"].as_str().unwrap_or("?"),
            pod["name"].as_str().unwrap_or("?"),
            pod["state"].as_str().unwrap_or("?"),
            pod["gpu"].as_str().unwrap_or("GPU unknown"),
            pod["cost_per_hr"].as_f64().unwrap_or(0.0),
        );
        println!("model     {}", pod["model"].as_str().unwrap_or("?"));
        if agent.is_null() {
            println!("agent     not reachable (starting, stopped or not ready)");
        } else {
            println!(
                "agent     {} ({}), up {}, spend ${:.3}",
                agent["phase"].as_str().unwrap_or("?"),
                agent["backend"].as_str().unwrap_or("?"),
                human_duration(agent["uptime_s"].as_u64().unwrap_or(0)),
                agent["spend_usd"].as_f64().unwrap_or(0.0),
            );
            if let Some(idle) = agent["idle_s"].as_u64() {
                println!(
                    "idle      {} of {} (then the pod stops itself)",
                    human_duration(idle),
                    human_duration(agent["idle_stop_s"].as_u64().unwrap_or(0))
                );
            }
        }
    }
    match relay {
        Some(url) => println!("relay     http://127.0.0.1:{} → {url}", args.port),
        None if !out.is_empty() => {
            println!(
                "relay     none on 127.0.0.1:{} ('mrun cloud up <same model>' attaches; --port checks another)",
                args.port
            )
        }
        None => {}
    }
    if !out.is_empty() {
        println!("note      {}", crate::api::relay::PRIVACY_NOTE);
    }
    Ok(())
}

pub(super) async fn gpus(args: ListArgs) -> Result<(), CliError> {
    let client = client()?;
    let mut gpus = client.gpu_types().await.map_err(api_error)?;
    gpus.retain(|g| g.lowest_price().is_some());
    gpus.sort_by(|a, b| {
        a.lowest_price()
            .unwrap_or(f64::MAX)
            .total_cmp(&b.lowest_price().unwrap_or(f64::MAX))
    });
    if args.json {
        let rows: Vec<Value> = gpus
            .iter()
            .map(|g| {
                json!({"id": g.id, "name": g.display_name, "memory_gb": g.memory_gb,
                "secure_per_hr": g.price(CloudType::Secure),
                "community_per_hr": g.price(CloudType::Community),
                "secure_stock": g.stock(CloudType::Secure),
                "community_stock": g.stock(CloudType::Community)})
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).unwrap_or_default()
        );
        return Ok(());
    }
    println!(
        "{:<20} {:>6}  {:<16} {:<16}",
        "GPU", "VRAM", "Secure", "Community"
    );
    let cell = |g: &GpuType, cloud: CloudType| match g.price(cloud) {
        None => "—".to_string(),
        Some(p) => format!(
            "${p:.2}/h ({})",
            g.stock(cloud)
                .map_or("none".to_string(), str::to_ascii_lowercase)
        ),
    };
    for g in &gpus {
        println!(
            "{:<20} {:>4}GB  {:<16} {:<16}",
            g.display_name,
            g.memory_gb,
            cell(g, CloudType::Secure),
            cell(g, CloudType::Community)
        );
    }
    println!("(stock now: high, medium, low, or none available)");
    Ok(())
}

/// GPU memory a model outside the catalog needs: its weights, a fifth more, and 4 GB for
/// context and vLLM (the page's `needGb`).
fn need_gb(weights_bytes: u64) -> f64 {
    (weights_bytes as f64 / 1e9 * 1.2 + 4.0).ceil()
}

/// `cloud models <repo>`: the catalog's row, else the repo's weights from the Hub and the GPUs
/// with enough memory.
async fn one_model(repo: &str, gpus: &[GpuType], json_out: bool) -> Result<(), CliError> {
    let (weights, need, context, note, fits): (u64, f64, Option<u32>, &str, Vec<&GpuType>) =
        match catalog::find(repo) {
            Some(o) => (
                o.weights_bytes,
                o.min_vram_gib().ceil(),
                Some(o.max_model_len),
                o.note,
                gpus.iter().filter(|g| g.is_nvidia() && o.fits(g)).collect(),
            ),
            None => {
                let weights =
                    crate::hub::download::weights_bytes(&crate::hub::Ctx::from_env(), repo).await?;
                let need = need_gb(weights);
                let fits = gpus
                    .iter()
                    .filter(|g| g.is_nvidia() && f64::from(g.memory_gb) >= need)
                    .collect();
                (weights, need, None, "", fits)
            }
        };
    let cheapest = |cloud: CloudType| {
        fits.iter()
            .filter_map(|g| g.price(cloud).map(|p| (g.display_name.clone(), p)))
            .min_by(|a, b| a.1.total_cmp(&b.1))
    };
    let (secure, community) = (cheapest(CloudType::Secure), cheapest(CloudType::Community));
    if json_out {
        let ids: Vec<&str> = fits.iter().map(|g| g.id.as_str()).collect();
        println!(
            "{}",
            json!({"repo": repo, "weights_bytes": weights, "context": context,
                "min_vram_gb": need, "secure": secure, "community": community,
                "note": note, "fits": ids})
        );
        return Ok(());
    }
    let price = secure
        .or(community)
        .map_or("—".to_string(), |(g, p)| format!("{g} ${p:.2}/h"));
    println!(
        "{repo}\n  {:.1} GB weights, needs ≥ {need:.0} GB; cheapest: {price}",
        weights as f64 / 1e9
    );
    Ok(())
}

pub(super) async fn models(args: ModelsArgs) -> Result<(), CliError> {
    // Prices need the key; without one the list shows VRAM only.
    let gpus = match key() {
        Ok(key) => match Client::new(key) {
            Ok(client) => client.gpu_types().await.unwrap_or_default(),
            Err(_) => Vec::new(),
        },
        Err(_) => Vec::new(),
    };
    if let Some(repo) = &args.repo {
        return one_model(repo, &gpus, args.json).await;
    }
    let cheapest = |offer: &Offer| {
        let secure = catalog::fitting(offer, &gpus, CloudType::Secure);
        let community = catalog::fitting(offer, &gpus, CloudType::Community);
        (
            secure.first().map(|(g, p)| (g.display_name.clone(), *p)),
            community.first().map(|(g, p)| (g.display_name.clone(), *p)),
        )
    };
    if args.json {
        let rows: Vec<Value> = catalog::OFFERS
            .iter()
            .map(|o| {
                let (secure, community) = cheapest(o);
                // The GPU types it fits, for the window's choice.
                let fits: Vec<&str> = gpus
                    .iter()
                    .filter(|g| g.is_nvidia() && o.fits(g))
                    .map(|g| g.id.as_str())
                    .collect();
                json!({"repo": o.repo, "weights_bytes": o.weights_bytes,
                    "context": o.max_model_len, "min_vram_gb": o.min_vram_gib().ceil(),
                    "tool_parser": o.tool_parser, "reasoning_parser": o.reasoning_parser,
                    "secure": secure, "community": community, "note": o.note, "fits": fits})
            })
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&rows).unwrap_or_default()
        );
        return Ok(());
    }
    for offer in &catalog::OFFERS {
        let (secure, community) = cheapest(offer);
        let fmt = |c: Option<(String, f64)>| {
            c.map_or("—".to_string(), |(g, p)| format!("{g} ${p:.2}/h"))
        };
        println!(
            "{}\n  {:.1} GB weights, context {}, needs ≥ {:.0} GB; Secure: {}; Community: {}\n  {}",
            offer.repo,
            offer.weights_bytes as f64 / 1e9,
            offer.max_model_len,
            offer.min_vram_gib().ceil(),
            fmt(secure),
            fmt(community),
            offer.note
        );
    }
    if gpus.is_empty() {
        println!("('mrun cloud login' to see the cheapest fitting GPU and its price)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_added_model_needs_its_weights_a_fifth_and_4_gb() {
        assert_eq!(need_gb(30_000_000_000), 40.0);
    }
}
