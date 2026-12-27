//! What `cloud up` may rent: the GPUs that fit, cheapest first, under one price limit; and the
//! screen that shows it before anything is created.

use super::UpArgs;
use super::catalog::{self, Offer};
use crate::errors::{CliError, Code};
use crate::remote::human_duration;
use mrun_runpod::{CloudType, Compute, GpuType};
use std::time::Duration;

/// Without `--max-price`, the next GPUs may cost this much more than the first.
const HEADROOM: f64 = 1.5;
/// RunPod bills in fractions of a cent; a price this much above the limit still counts as it.
const ROUNDING: f64 = 0.005;

/// One GPU type in one cloud, at its listed price.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Candidate {
    pub(super) compute: Compute,
    /// RunPod's GPU type id, for the pod's status.
    pub(super) id: String,
    /// The display name and the cloud.
    pub(super) name: String,
    pub(super) price: f64,
}

/// The candidates in the order they are tried, and the most any of them may cost per hour.
#[derive(Debug, PartialEq)]
pub(super) struct Plan {
    pub(super) candidates: Vec<Candidate>,
    pub(super) max_price: f64,
}

impl Plan {
    /// Whether a pod billed at `price` is within the limit.
    pub(super) fn allows(max_price: f64, price: f64) -> bool {
        price <= max_price + ROUNDING
    }

    /// The CPU pod of the transport checks.
    pub(super) fn cpu() -> Self {
        Self {
            candidates: vec![Candidate {
                compute: Compute::Cpu {
                    flavor: "cpu3c".into(),
                    vcpus: 2,
                },
                id: "CPU (cpu3c, 2 vCPU)".into(),
                name: "CPU (cpu3c, 2 vCPU)".into(),
                price: 0.06,
            }],
            max_price: 0.10,
        }
    }

    /// The named GPU only, else every GPU that fits `offer`: in Secure Cloud, with `--community`
    /// in both clouds. Stock labels are not trusted: a refused create costs nothing.
    pub(super) fn new(
        args: &UpArgs,
        offer: Option<&Offer>,
        gpus: &[GpuType],
    ) -> Result<Self, CliError> {
        let clouds: &[CloudType] = if args.community {
            &[CloudType::Secure, CloudType::Community]
        } else {
            &[CloudType::Secure]
        };
        let fitting: Vec<&GpuType> = match (&args.gpu, offer) {
            (Some(name), _) => vec![named(name, offer, gpus, clouds)?],
            (None, Some(offer)) => gpus
                .iter()
                .filter(|g| g.is_nvidia() && offer.fits(g))
                .collect(),
            (None, None) => {
                return Err(CliError::new(
                    Code::InvalidArguments,
                    format!(
                        "{} is not in the catalog, so mrun cannot pick a GPU",
                        args.model
                    ),
                )
                .hint("name one with --gpu ('mrun cloud gpus')"));
            }
        };
        let mut candidates: Vec<Candidate> = clouds
            .iter()
            .flat_map(|&cloud| {
                fitting.iter().filter_map(move |gpu| {
                    Some(Candidate {
                        compute: Compute::Gpu {
                            type_id: gpu.id.clone(),
                            cloud,
                        },
                        id: gpu.id.clone(),
                        name: format!("{} ({})", gpu.display_name, cloud_name(cloud)),
                        price: gpu.price(cloud)?,
                    })
                })
            })
            .collect();
        candidates.sort_by(|a, b| a.price.total_cmp(&b.price));
        let Some(cheapest) = candidates.first() else {
            return Err(CliError::new(
                Code::DoesNotFit,
                match &args.gpu {
                    Some(name) => format!("{name} is not offered in Secure Cloud"),
                    None => format!("no GPU on offer fits {}", args.model),
                },
            )
            .hint(if args.community {
                "'mrun cloud gpus' lists what RunPod offers"
            } else {
                "--community also looks in Community Cloud (hosts run by third parties)"
            }));
        };
        let max_price = args.max_price.unwrap_or_else(|| {
            if args.gpu.is_some() {
                // The user picked it: its listed price, nothing above.
                candidates.iter().map(|c| c.price).fold(0.0, f64::max)
            } else {
                // From the cheapest one RunPod says it has, or the cheapest.
                let in_stock = |c: &&Candidate| {
                    fitting.iter().any(|g| {
                        matches!(&c.compute, Compute::Gpu { type_id, cloud }
                            if *type_id == g.id && g.stock(*cloud).is_some())
                    })
                };
                candidates.iter().find(in_stock).unwrap_or(cheapest).price * HEADROOM
            }
        });
        if !Self::allows(max_price, cheapest.price) {
            return Err(CliError::new(
                Code::InvalidArguments,
                format!(
                    "{} costs ${:.2}/h, above --max-price ${max_price:.2}",
                    cheapest.name, cheapest.price
                ),
            ));
        }
        candidates.retain(|c| Self::allows(max_price, c.price));
        Ok(Self {
            candidates,
            max_price,
        })
    }
}

/// The GPU called `name`, checked against the model and the clouds.
fn named<'a>(
    name: &str,
    offer: Option<&Offer>,
    gpus: &'a [GpuType],
    clouds: &[CloudType],
) -> Result<&'a GpuType, CliError> {
    let gpu = gpus.iter().find(|g| g.matches(name)).ok_or_else(|| {
        CliError::new(Code::InvalidArguments, format!("unknown GPU type '{name}'"))
            .hint("'mrun cloud gpus' lists them")
    })?;
    if !gpu.is_nvidia() {
        return Err(CliError::new(
            Code::InvalidArguments,
            format!(
                "{} is not an NVIDIA GPU; the vLLM image needs CUDA",
                gpu.display_name
            ),
        ));
    }
    if let Some(offer) = offer
        && !offer.fits(gpu)
    {
        let smallest = clouds
            .iter()
            .filter_map(|&cloud| catalog::fitting(offer, gpus, cloud).first().copied())
            .min_by(|a, b| a.1.total_cmp(&b.1));
        return Err(CliError::new(
            Code::DoesNotFit,
            format!(
                "{} needs about {:.0} GB of GPU memory (weights + 64K tokens of KV); {} has {} GB",
                offer.repo,
                offer.min_vram_gib(),
                gpu.display_name,
                gpu.memory_gb
            ),
        )
        .hint(match smallest {
            Some((g, p)) => format!(
                "the cheapest that fits: {} ({} GB, ${p:.2}/h)",
                g.display_name, g.memory_gb
            ),
            None => "'mrun cloud models' shows what fits".into(),
        }));
    }
    Ok(gpu)
}

/// `--gpu` flags for GPUs in stock that the plan left out (dearer, or in the other cloud).
pub(super) fn alternatives(offer: &Offer, gpus: &[GpuType], tried: &[Candidate]) -> Option<String> {
    let mut left: Vec<(&GpuType, CloudType, f64)> = [CloudType::Secure, CloudType::Community]
        .into_iter()
        .flat_map(|cloud| {
            gpus.iter()
                .filter(move |g| g.is_nvidia() && offer.fits(g) && g.stock(cloud).is_some())
                .filter_map(move |g| Some((g, cloud, g.price(cloud)?)))
        })
        .filter(|(g, cloud, _)| {
            !tried.iter().any(|c| {
                matches!(&c.compute, Compute::Gpu { type_id, cloud: tried }
                    if *type_id == g.id && tried == cloud)
            })
        })
        .collect();
    left.sort_by(|a, b| a.2.total_cmp(&b.2));
    let flags: Vec<String> = left
        .iter()
        .take(3)
        .map(|(g, cloud, price)| {
            let community = match cloud {
                CloudType::Secure => "",
                CloudType::Community => " --community",
            };
            format!("--gpu \"{}\"{community} (${price:.2}/h)", g.display_name)
        })
        .collect();
    (!flags.is_empty()).then(|| flags.join(", "))
}

fn cloud_name(cloud: CloudType) -> &'static str {
    match cloud {
        CloudType::Secure => "Secure Cloud",
        CloudType::Community => "Community Cloud",
    }
}

/// What `cloud up` shows before it asks.
#[derive(Debug)]
pub(super) struct Consent<'a> {
    pub(super) model: &'a str,
    pub(super) plan: &'a Plan,
    pub(super) community: bool,
    pub(super) idle_stop: Duration,
    pub(super) max_runtime: Duration,
    pub(super) max_model_len: u32,
    pub(super) max_num_seqs: u32,
    pub(super) host_ram: Option<String>,
    pub(super) image: Option<String>,
    pub(super) volume: Option<String>,
    /// What else changes: a stopped pod removed, the local server replaced.
    pub(super) replaces: Vec<String>,
}

/// The consent screen's lines; a line whose value came from the config file ends with
/// " (config)". `from_file` says whether an argument of `cloud up` was set there.
pub(super) fn consent_lines(c: &Consent, from_file: &dyn Fn(&str) -> bool) -> Vec<String> {
    let mark = |args: &[&str]| {
        if args.iter().any(|a| from_file(a)) {
            " (config)"
        } else {
            ""
        }
    };
    let price = |c: &Candidate| format!("{}, ${:.2}/h", c.name, c.price);
    let (first, rest) = c.plan.candidates.split_first().expect("a plan has a GPU");
    let mut lines = vec![format!("mrun cloud up: {}", c.model)];
    lines.push(format!(
        "  GPU       {}{}",
        price(first),
        mark(&["gpu", "community"])
    ));
    if !rest.is_empty() {
        let mut names: Vec<String> = rest.iter().take(3).map(price).collect();
        if rest.len() > 3 {
            names.push(format!("{} more", rest.len() - 3));
        }
        lines.push(format!("  else      {}", names.join("; ")));
    }
    if c.community {
        lines.push("            Community Cloud hosts are run by third parties".into());
    }
    let hours = c.max_runtime.as_secs_f64() / 3600.0;
    lines.push(format!(
        "  price     at most ${:.2}/h, ${:.2} for the longest run{}",
        c.plan.max_price,
        c.plan.max_price * hours,
        mark(&["max_price", "max_runtime"])
    ));
    lines.push(format!(
        "  limits    stops itself after {} idle, after {} at most{}",
        human_duration(c.idle_stop.as_secs()),
        human_duration(c.max_runtime.as_secs()),
        mark(&["idle_stop", "max_runtime"])
    ));
    lines.push(format!(
        "  context   {} tokens, up to {} requests at once (vLLM, prefix caching on){}",
        c.max_model_len,
        c.max_num_seqs,
        mark(&["max_model_len", "max_num_seqs"])
    ));
    if let Some(host_ram) = &c.host_ram {
        lines.push(format!("  host RAM  {host_ram}"));
    }
    if let Some(image) = &c.image {
        lines.push(format!("  image     {image}"));
    }
    if let Some(volume) = &c.volume {
        lines.push(format!("  volume    {volume}{}", mark(&["volume_dc"])));
    }
    for what in &c.replaces {
        lines.push(format!("  replaces  {what}"));
    }
    lines.push(
        "  privacy   prompts and code are sent to RunPod; nothing is sent until a client does"
            .into(),
    );
    lines
}

#[cfg(test)]
mod tests {
    use super::super::tests::up_args;
    use super::*;

    fn gpu(name: &str, memory_gb: u32, secure: f64, community: f64) -> GpuType {
        GpuType {
            id: format!("NVIDIA {name}"),
            display_name: name.into(),
            memory_gb,
            secure_cloud: secure > 0.0,
            community_cloud: community > 0.0,
            secure_price: secure,
            community_price: community,
            ..GpuType::default()
        }
    }

    const FLASH: &str = "primitive-ai/Qwen3.8-Flash-Next-NVFP4";

    /// 96 GB Blackwell cards in both clouds, one card too small and one of another make.
    fn gpus() -> Vec<GpuType> {
        vec![
            gpu("H100 NVL", 94, 3.19, 0.0),
            gpu("RTX PRO 6000 Blackwell Workstation Edition", 96, 2.59, 1.69),
            gpu("RTX PRO 6000 Blackwell Server Edition", 96, 2.49, 0.0),
            gpu("L40S", 48, 1.09, 0.79),
        ]
    }

    fn plan(argv: &[&str]) -> Result<Vec<(String, f64)>, CliError> {
        let args = up_args(argv);
        let offer = catalog::find(&args.model);
        Plan::new(&args, offer.as_ref(), &gpus()).map(|plan| {
            plan.candidates
                .into_iter()
                .map(|c| (c.name, c.price))
                .collect()
        })
    }

    #[test]
    fn every_gpu_that_fits_is_tried_up_to_the_price_cheapest_first() {
        // Too small (L40S) and not Blackwell (H100 NVL) are left out; Secure Cloud only.
        let secure = plan(&[FLASH]).unwrap();
        let names: Vec<&str> = secure.iter().map(|(name, _)| name.as_str()).collect();
        assert_eq!(
            names,
            [
                "RTX PRO 6000 Blackwell Server Edition (Secure Cloud)",
                "RTX PRO 6000 Blackwell Workstation Edition (Secure Cloud)"
            ]
        );
        assert_eq!(plan(&[FLASH, "--max-price", "2.5"]).unwrap().len(), 1);
        let error = plan(&[FLASH, "--max-price", "2"]).unwrap_err();
        assert!(error.message.contains("above --max-price $2.00"), "{error}");
        // With Community Cloud, its cheaper card first and Secure's still in reach.
        let both = plan(&[FLASH, "--community", "--max-price", "2.5"]).unwrap();
        assert_eq!(both.iter().map(|c| c.1).collect::<Vec<_>>(), [1.69, 2.49]);
        // A named GPU is the only one, at its listed price.
        let named = plan(&[FLASH, "--gpu", "RTX PRO 6000 Blackwell Workstation Edition"]).unwrap();
        assert_eq!(named.iter().map(|c| c.1).collect::<Vec<_>>(), [2.59]);
    }

    #[test]
    fn without_a_max_price_the_limit_follows_the_cheapest_in_stock() {
        let args = up_args(&["Qwen/Qwen3.6-35B-A3B-FP8"]);
        let offer = catalog::find(&args.model);
        let mut gpus = gpus();
        let limit = |gpus: &[GpuType]| Plan::new(&args, offer.as_ref(), gpus).unwrap().max_price;
        assert_eq!(limit(&gpus), 1.09 * HEADROOM);
        gpus[2].secure_stock = Some(mrun_runpod::Stock {
            stock_status: Some("Low".into()),
        });
        assert_eq!(limit(&gpus), 2.49 * HEADROOM);
        assert!(Plan::allows(2.5, 2.504) && !Plan::allows(2.5, 2.51));
    }

    #[test]
    fn a_gpu_that_cannot_run_the_model_is_refused_naming_one_that_can() {
        let small = plan(&["Qwen/Qwen3-Coder-Next-FP8", "--gpu", "L40S"]).unwrap_err();
        let hint = small.hint.unwrap();
        assert!(hint.contains("RTX PRO 6000 Blackwell Server"), "{hint}");
        assert!(plan(&[FLASH, "--gpu", "H200"]).is_err(), "not offered");
        let unknown = plan(&["org/model"]).unwrap_err();
        assert!(unknown.hint.unwrap().contains("--gpu"));
        assert_eq!(plan(&["org/model", "--gpu", "L40S"]).unwrap().len(), 1);
    }

    #[test]
    fn what_the_plan_left_out_is_suggested_when_all_is_sold_out() {
        let args = up_args(&[FLASH]);
        let offer = catalog::find(&args.model).unwrap();
        let mut gpus = gpus();
        let plan = Plan::new(&args, Some(&offer), &gpus).unwrap();
        assert_eq!(alternatives(&offer, &gpus, &plan.candidates), None);
        let stock = Some(mrun_runpod::Stock {
            stock_status: Some("Low".into()),
        });
        gpus[1].community_stock = stock.clone();
        gpus[2].secure_stock = stock;
        assert_eq!(
            alternatives(&offer, &gpus, &plan.candidates).unwrap(),
            "--gpu \"RTX PRO 6000 Blackwell Workstation Edition\" --community ($1.69/h)",
            "the same card in the other cloud, not the one just tried"
        );
    }

    fn consent(plan: &Plan) -> Consent<'_> {
        Consent {
            model: "Qwen/Qwen3-Coder-Next-FP8",
            plan,
            community: false,
            idle_stop: Duration::from_secs(1800),
            max_runtime: Duration::from_secs(8 * 3600),
            max_model_len: 65_536,
            max_num_seqs: 16,
            host_ram: None,
            image: None,
            volume: None,
            replaces: vec!["the stopped pod p1".into()],
        }
    }

    #[test]
    fn consent_lines_mark_values_from_the_config_file() {
        let plan = Plan::cpu();
        let none = consent_lines(&consent(&plan), &|_| false);
        assert!(none.iter().all(|l| !l.contains("(config)")), "{none:?}");
        assert_eq!(none[0], "mrun cloud up: Qwen/Qwen3-Coder-Next-FP8");
        assert_eq!(
            none[2],
            "  price     at most $0.10/h, $0.80 for the longest run"
        );
        assert_eq!(
            none[3],
            "  limits    stops itself after 30m idle, after 8h00m at most"
        );
        let from_file = |arg: &str| matches!(arg, "idle_stop" | "max_price");
        let marked = consent_lines(&consent(&plan), &from_file);
        let ends = |prefix: &str| {
            marked
                .iter()
                .find(|l| l.trim_start().starts_with(prefix))
                .unwrap()
                .ends_with("(config)")
        };
        assert!(ends("limits"));
        assert!(ends("price"));
        assert!(!ends("GPU"));
        assert!(!ends("context"));
        assert!(
            marked
                .last()
                .unwrap()
                .contains("prompts and code are sent to RunPod")
        );
    }
}
