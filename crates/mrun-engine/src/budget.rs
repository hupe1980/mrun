//! Memory budget: what mrun may use and how it splits into weights, scratch and sequence
//! state.
//!
//! `budget = min(recommended working set, physical − guard, available − margin)`, lowered by
//! `--budget-gib` (it cannot raise it). The working set is the device's figure (a raised system
//! wired limit raises it too); available is what the system can hand out without swapping at
//! startup ([`crate::sysmem::available`]), or the free memory of a GPU that has its own, so
//! memory other processes and VMs hold counts; guard and margin are [`DeviceMemory::guard`] and
//! [`DeviceMemory::margin`]. mrun's own accounting enforces the budget: every allocation of sequence state is
//! checked against `state_capacity_bytes`. Scratch terms that grow with the position are taken at
//! the capacity-limited depth, not at the family's maximum position: capacity and scratch are
//! solved together ([`with_state_capacity`]). Pure arithmetic over [`DeviceMemory`]; the engine
//! and the hub fill it from nuvec's device info ([`crate::tensor::device_memory`]); only without a
//! GPU do they use the system's figures ([`MemorySource::System`]).

pub use crate::engine::Binding;
use crate::engine::{MemoryBudget, ModelInfo};

pub const GIB: u64 = 1 << 30;
/// Attention state the pre-load check requires room for, in tokens.
pub const INITIAL_STATE_TOKENS: u64 = 4096;
/// Scratch assumed before a model is loaded (`pull`, `ls`, the pre-load check); the engine
/// computes its own from the model after warm-up.
pub const SCRATCH_ESTIMATE: u64 = GIB;
/// Checkpoints of position-bound state the capacity always leaves room for (beside the live state).
pub const RESERVED_CHECKPOINTS: u64 = 2;
/// Memory the budget always leaves to the system, whatever the working set says.
pub const SYSTEM_GUARD: u64 = 2 * GIB;
/// Free memory left on a GPU that has its own: the driver's buffers and what a desktop draws.
pub const GPU_MARGIN: u64 = GIB / 2;
/// Tokens of state the default alias must leave on a machine.
pub const DEFAULT_ALIAS_MIN_TOKENS: u32 = 64 * 1024;

/// Where the memory figures come from, which decides what is left to the system.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MemorySource {
    /// Metal's own figure; the GPU uses the system's memory.
    Metal,
    /// An NVIDIA GPU with its own memory.
    Cuda,
    /// An NVIDIA GPU that uses the system's memory (arm64: DGX Spark, Jetson).
    CudaShared,
    /// No GPU answered: the system's memory, the working set estimated.
    System,
}

/// Physical memory, the GPU's recommended working set and the memory available now, in bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DeviceMemory {
    /// The memory models live in: the system's, or the GPU's own.
    pub physical: u64,
    pub recommended_working_set: u64,
    /// What can be used now without swapping; `None` where it is not read (a fixed test
    /// device): the budget then follows the working set alone.
    pub available: Option<u64>,
    pub source: MemorySource,
}

impl DeviceMemory {
    /// From `/proc/meminfo` text: `MemTotal` and `MemAvailable`; the working set is all of it (no
    /// GPU limit).
    pub fn from_meminfo(text: &str) -> Option<Self> {
        let bytes = |key: &str| -> Option<u64> {
            let kib: u64 = text
                .lines()
                .find_map(|line| line.strip_prefix(key))?
                .trim()
                .strip_suffix("kB")?
                .trim()
                .parse()
                .ok()?;
            kib.checked_mul(1024)
        };
        let physical = bytes("MemTotal:")?;
        Some(Self {
            physical,
            recommended_working_set: physical,
            available: bytes("MemAvailable:"),
            source: MemorySource::System,
        })
    }

    /// An NVIDIA GPU's memory. `limit`: what the allocator may take; `free`: what no process
    /// uses; `system`: this machine's memory where the GPU `shares` it, whose available figure
    /// counts the file cache the driver reports as used.
    pub fn from_cuda(total: u64, limit: u64, free: u64, shared: Option<Self>) -> Self {
        Self {
            physical: total,
            recommended_working_set: limit.min(total),
            available: shared.and_then(|system| system.available).or(Some(free)),
            source: match shared {
                Some(_) => MemorySource::CudaShared,
                None => MemorySource::Cuda,
            },
        }
    }

    /// This machine's memory on Linux.
    #[cfg(target_os = "linux")]
    pub fn read_linux() -> std::io::Result<Self> {
        let text = std::fs::read_to_string("/proc/meminfo")?;
        Self::from_meminfo(&text).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "no MemTotal line in /proc/meminfo",
            )
        })
    }
}

impl DeviceMemory {
    /// This device without the available-memory term: what the machine offers when nothing
    /// else runs. The default alias is picked from it, so other apps change the fit and the
    /// refusal, not which model is the default.
    pub fn ignoring_available(self) -> Self {
        Self {
            available: None,
            ..self
        }
    }

    /// `available − margin`: what the available memory leaves to mrun; `None` when unknown.
    pub fn available_room(&self) -> Option<u64> {
        self.available
            .map(|available| available.saturating_sub(self.margin()))
    }

    /// The working set is an estimate, not a GPU's own figure; outputs say so.
    pub fn estimated(&self) -> bool {
        self.source == MemorySource::System
    }

    /// The memory is the GPU's own: the system and other apps live elsewhere.
    pub fn dedicated(&self) -> bool {
        self.source == MemorySource::Cuda
    }

    /// What the budget leaves of the physical memory; a GPU's own limit already holds some back.
    pub fn guard(&self) -> u64 {
        if self.dedicated() { 0 } else { SYSTEM_GUARD }
    }

    /// What the budget leaves of the available memory.
    pub fn margin(&self) -> u64 {
        if self.dedicated() {
            GPU_MARGIN
        } else {
            margin(self.physical)
        }
    }
}

/// The share of available system memory left to the system and other apps:
/// `clamp(physical ÷ 8, 2 GiB, 6 GiB)`.
pub fn margin(physical: u64) -> u64 {
    (physical / 8).clamp(SYSTEM_GUARD, 3 * SYSTEM_GUARD)
}

/// User overrides of the automatic budget.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Overrides {
    /// Lowers the budget to this many bytes (`--budget-gib`); it cannot raise it.
    pub budget: Option<u64>,
    /// Sets the budget to what this many tokens of context need (`--context`); it cannot
    /// raise it either.
    pub context: Option<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BudgetError {
    #[error(
        "a budget of {} exceeds the automatic {} (bound by {binding})\n  hint: --budget-gib can only lower the budget",
        gib(*.requested),
        gib(*.automatic)
    )]
    AboveAutomatic {
        requested: u64,
        automatic: u64,
        binding: Binding,
    },
    #[error(
        "no memory left for mrun: {} of memory leave nothing above the system's share",
        gib(*.physical)
    )]
    NoRoom { physical: u64 },
    #[error(
        "no memory left for mrun: {} are available, less than the {} left to other apps\n  hint: {}",
        gib(*.available),
        gib(*.margin),
        if *.dedicated {
            "stop other programs that use the GPU ('nvidia-smi' lists them)"
        } else {
            "quit other apps or VMs ('mrun doctor' lists the largest)"
        }
    )]
    NoneAvailable {
        available: u64,
        margin: u64,
        dedicated: bool,
    },
    #[error(
        "the model does not fit the memory budget of {}: weights {} + scratch {} + position-bound state {} + attention state for {INITIAL_STATE_TOKENS} tokens {} = {}",
        gib(*.budget),
        gib(*.weights),
        gib(*.scratch),
        gib(*.recurrent),
        gib(*.initial_state),
        gib(.weights + .scratch + .recurrent + .initial_state)
    )]
    DoesNotFit {
        budget: u64,
        weights: u64,
        scratch: u64,
        recurrent: u64,
        initial_state: u64,
    },
    #[error(
        "{context} tokens of context need {}, more than the budget of {}; up to {fits} tokens fit",
        gib(*.needed),
        gib(*.budget)
    )]
    ContextTooLarge {
        context: u32,
        needed: u64,
        budget: u64,
        fits: u32,
    },
    #[error("a context of {context} tokens is outside {min} to the model's {max}")]
    ContextOutOfRange { context: u32, min: u32, max: u32 },
}

/// `bytes` as GiB with two decimals (`4.30 GiB`), as refusals print them.
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / GIB as f64)
}

/// The automatic budget and its binding term: `min(recommended working set, physical − guard,
/// available − margin)`; ties go to the earlier term.
pub fn automatic(device: DeviceMemory) -> (u64, Binding) {
    let mut terms = vec![
        (device.recommended_working_set, Binding::WorkingSet),
        (
            device.physical.saturating_sub(device.guard()),
            Binding::Physical,
        ),
    ];
    if let Some(room) = device.available_room() {
        terms.push((room, Binding::Available));
    }
    terms
        .into_iter()
        .reduce(|best, term| if term.0 < best.0 { term } else { best })
        .unwrap_or_default()
}

/// The top-level budget: [`automatic`], lowered by `overrides.budget`.
pub fn plan(device: DeviceMemory, overrides: Overrides) -> Result<MemoryBudget, BudgetError> {
    let (automatic, binding) = automatic(device);
    if automatic == 0 {
        return Err(match (binding, device.available) {
            (Binding::Available, Some(available)) => BudgetError::NoneAvailable {
                available,
                margin: device.margin(),
                dedicated: device.dedicated(),
            },
            _ => BudgetError::NoRoom {
                physical: device.physical,
            },
        });
    }
    let (budget, binding) = match overrides.budget {
        Some(requested) if requested > automatic => {
            return Err(BudgetError::AboveAutomatic {
                requested,
                automatic,
                binding,
            });
        }
        Some(requested) if requested < automatic => (requested, Binding::Flag),
        _ => (automatic, binding),
    };
    Ok(MemoryBudget {
        physical: device.physical,
        recommended_working_set: device.recommended_working_set,
        available: device.available,
        budget,
        binding,
        ..MemoryBudget::default()
    })
}

/// Whether the weights may be wired: only when they fit the available memory less the
/// margin, measured before the load; without an available figure, the working set alone.
pub fn may_wire(device: DeviceMemory, weights: u64) -> bool {
    device.available_room().is_none_or(|room| weights <= room)
}

/// Position-bound bytes the state capacity holds back: every lane's live state plus
/// [`RESERVED_CHECKPOINTS`] checkpoints.
pub fn position_bound_reserve(recurrent_bytes: u64, lanes: usize) -> u64 {
    recurrent_bytes.saturating_mul(lanes as u64 + RESERVED_CHECKPOINTS)
}

/// Pre-load check: the budget must hold the weights, scratch, the position-bound reserve (as
/// the capacity holds it back) and [`INITIAL_STATE_TOKENS`] of attention state.
pub fn check_fits(
    budget: &MemoryBudget,
    weights: u64,
    scratch: u64,
    info: &ModelInfo,
    lanes: usize,
) -> Result<(), BudgetError> {
    let initial_state = INITIAL_STATE_TOKENS.saturating_mul(info.kv_bytes_per_token);
    let recurrent = position_bound_reserve(info.recurrent_bytes, lanes);
    let need = [weights, scratch, recurrent, initial_state]
        .into_iter()
        .fold(0, u64::saturating_add);
    if need > budget.budget {
        return Err(BudgetError::DoesNotFit {
            budget: budget.budget,
            weights,
            scratch,
            recurrent,
            initial_state,
        });
    }
    Ok(())
}

/// Completes `budget` with the weights and the scratch, which may grow with the depth a sequence
/// reaches (`scratch(depth)`, non-decreasing), for `lanes` lanes sharing it: the largest
/// token capacity `c` (at most the
/// model's maximum position) whose attention state fits beside `scratch(c)`. That is the fixed
/// point of `c = tokens(budget − weights − scratch(c))`, found by bisection since the fit is
/// monotone in `c`. The state capacity in bytes is what remains beside `scratch(c)`.
pub fn with_state_capacity(
    budget: MemoryBudget,
    weights: u64,
    scratch: &dyn Fn(u32) -> u64,
    info: &ModelInfo,
    lanes: usize,
) -> Result<MemoryBudget, BudgetError> {
    let initial = (INITIAL_STATE_TOKENS as u32).min(info.max_position);
    check_fits(&budget, weights, scratch(initial), info, lanes)?;
    let reserve = position_bound_reserve(info.recurrent_bytes, lanes);
    let fits = |depth: u32| {
        let need = weights
            .saturating_add(scratch(depth))
            .saturating_add(reserve)
            .saturating_add(u64::from(depth).saturating_mul(info.kv_bytes_per_token));
        need <= budget.budget
    };
    // fits(initial) holds by the check above; find the largest depth that fits.
    let (mut lo, mut hi) = (initial, info.max_position);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let scratch = scratch(lo);
    let state_capacity_bytes = budget.budget - weights - scratch;
    let attention = state_capacity_bytes.saturating_sub(reserve);
    Ok(MemoryBudget {
        weights,
        scratch,
        scratch_depth: lo,
        state_capacity_bytes,
        kv_capacity_tokens: lo.min(tokens(attention, info)),
        ..budget
    })
}

/// Lowers `budget` to what `context` tokens need (`--context`): the weights, `scratch` at that
/// depth, the position-bound reserve and the attention state, so [`with_state_capacity`] then
/// gives exactly `context` tokens. Refused when that is more than the budget (naming the largest
/// context that fits) or outside [`INITIAL_STATE_TOKENS`] to the model's maximum position.
pub fn for_context(
    budget: MemoryBudget,
    context: u32,
    weights: u64,
    scratch: &dyn Fn(u32) -> u64,
    info: &ModelInfo,
    lanes: usize,
) -> Result<MemoryBudget, BudgetError> {
    let min = INITIAL_STATE_TOKENS as u32;
    if context < min || context > info.max_position {
        return Err(BudgetError::ContextOutOfRange {
            context,
            min,
            max: info.max_position,
        });
    }
    let needed = weights
        .saturating_add(scratch(context))
        .saturating_add(position_bound_reserve(info.recurrent_bytes, lanes))
        .saturating_add(u64::from(context) * info.kv_bytes_per_token);
    if needed > budget.budget {
        let fits = with_state_capacity(budget, weights, scratch, info, lanes)
            .map_or(0, |full| full.kv_capacity_tokens);
        return Err(BudgetError::ContextTooLarge {
            context,
            needed,
            budget: budget.budget,
            fits,
        });
    }
    Ok(MemoryBudget {
        budget: needed,
        binding: Binding::Context,
        ..budget
    })
}

/// Scratch as a fixed part plus a part per position of depth: the form the hub's fit check uses
/// for an alias it has not loaded (its measured scratch, plus one attention layer per position).
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct LinearScratch {
    pub fixed: u64,
    pub per_position: u64,
}

impl LinearScratch {
    pub fn at(&self, depth: u32) -> u64 {
        self.fixed + self.per_position * u64::from(depth)
    }
}

/// Token capacity of a model on `device` before loading it, with one lane: the budget from `overrides` (a
/// context sets it, [`for_context`]), the weights and the scratch as [`with_state_capacity`]
/// solves them. `Err` when it does not fit.
pub fn capacity_on(
    device: DeviceMemory,
    overrides: Overrides,
    weights: u64,
    scratch: LinearScratch,
    info: &ModelInfo,
) -> Result<MemoryBudget, BudgetError> {
    let scratch = |d| scratch.at(d);
    let mut budget = plan(device, overrides)?;
    if let Some(context) = overrides.context {
        budget = for_context(budget, context, weights, &scratch, info, 1)?;
    }
    with_state_capacity(budget, weights, &scratch, info, 1)
}

fn tokens(bytes: u64, info: &ModelInfo) -> u32 {
    (bytes / info.kv_bytes_per_token.max(1)).min(u64::from(u32::MAX)) as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::LayerKind;

    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;

    fn mac(gib: u64, working_set: f64) -> DeviceMemory {
        DeviceMemory {
            physical: gib * GIB,
            recommended_working_set: (gib as f64 * working_set * GIB as f64) as u64,
            available: None,
            source: MemorySource::Metal,
        }
    }

    fn model(kv_bytes_per_token: u64, recurrent_bytes: u64, max_position: u32) -> ModelInfo {
        ModelInfo {
            identity: "test".into(),
            family: "test".into(),
            layer_kinds: vec![LayerKind::FullAttention],
            kv_heads: 1,
            head_dim: 1,
            vocab: 1,
            max_position,
            kv_bytes_per_token,
            recurrent_bytes,
            eos_tokens: Vec::new(),
            ..ModelInfo::default()
        }
    }

    fn fixed(bytes: u64) -> impl Fn(u32) -> u64 {
        move |_| bytes
    }

    #[test]
    fn budget_is_the_working_set_below_the_system_guard() {
        // 16 GB: the working set (⅔) binds; 48 GB as Metal reports it: 37.4 GiB.
        let small = plan(mac(16, 0.67), Overrides::default()).unwrap();
        assert_eq!(small.budget, mac(16, 0.67).recommended_working_set);
        let m4_pro = DeviceMemory {
            physical: 48 * GIB,
            recommended_working_set: 40_200_896_512,
            available: None,
            source: MemorySource::Metal,
        };
        assert_eq!(
            plan(m4_pro, Overrides::default()).unwrap().budget,
            40_200_896_512
        );
        // A raised wired limit raises the working set, never above physical − 2 GiB.
        let raised = plan(mac(32, 1.0), Overrides::default()).unwrap();
        assert_eq!(raised.budget, 30 * GIB);
        assert_eq!(raised.physical, 32 * GIB);
        assert_eq!(
            plan(mac(2, 1.0), Overrides::default()),
            Err(BudgetError::NoRoom { physical: 2 * GIB })
        );
    }

    /// Across the device set, the budget is the working set Metal reports (≈ ⅔ of
    /// physical below 36 GB, ≈ ¾ from 36 GB, measured 40.2 GB on the 48 GB M4 Pro), and with a
    /// raised `iogpu.wired_limit_mb` (Metal then reports a larger working set) never more than
    /// `physical − 2 GiB`. No device size is special-cased.
    #[test]
    fn budget_follows_the_working_set_on_every_device() {
        let devices: [(u64, f64); 6] = [
            (8, 2.0 / 3.0),
            (16, 2.0 / 3.0),
            (24, 2.0 / 3.0),
            (36, 0.75),
            (48, 40_200_896_512.0 / (48.0 * GIB as f64)),
            (128, 0.75),
        ];
        for (gib, fraction) in devices {
            let device = mac(gib, fraction);
            let plan = plan(device, Overrides::default()).unwrap();
            assert_eq!(plan.budget, device.recommended_working_set, "{gib} GB");
            assert!(plan.budget <= device.physical - SYSTEM_GUARD, "{gib} GB");
            // A raised wired limit: Metal's working set reaches (almost) all of memory.
            for raised in [device.physical - GIB, device.physical] {
                let raised = DeviceMemory {
                    recommended_working_set: raised,
                    ..device
                };
                let plan = super::plan(raised, Overrides::default()).unwrap();
                assert_eq!(
                    plan.budget,
                    device.physical - SYSTEM_GUARD,
                    "{gib} GB raised"
                );
            }
            // The override lowers it on every device and never raises it.
            let half = Overrides {
                budget: Some(device.recommended_working_set / 2),
                context: None,
            };
            assert_eq!(
                super::plan(device, half).unwrap().budget,
                device.recommended_working_set / 2
            );
        }
        assert_eq!(mac(48, 0.78).physical, 48 * GIB);
    }

    /// No RAM-size boundary in the engine's production code (`mrun`'s
    /// `no_ram_size_tier_constants_exist` covers the CLI): no `N * GIB` / `N << 30` literal of a
    /// Mac's memory size and no comparison of `physical` with a literal. `testing.rs` (test
    /// support) and unit tests are exempt.
    #[test]
    fn no_ram_size_constant_in_the_engine() {
        const SIZES: [&str; 10] = ["8", "16", "18", "24", "32", "36", "48", "64", "96", "128"];
        let tier = |line: &str| {
            let line = line.split("//").next().unwrap_or("");
            let literal = SIZES.iter().any(|n| {
                [format!("{n} * GIB"), format!("{n} << 30")]
                    .iter()
                    .any(|p| {
                        line.match_indices(p.as_str()).any(|(at, _)| {
                            !line[..at].ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_')
                        })
                    })
            });
            let compare = line.contains("physical")
                && [" < ", " > ", " <= ", " >= "].iter().any(|op| {
                    line.split(op).nth(1).is_some_and(|rhs| {
                        rhs.trim_start().starts_with(|c: char| c.is_ascii_digit())
                    })
                });
            literal || compare
        };
        assert!(tier("if physical >= 36 * GIB {"));
        let mut stack = vec![std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src")];
        let mut found = Vec::new();
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else if path.extension().is_some_and(|e| e == "rs")
                    && !path.ends_with("testing.rs")
                {
                    let text = std::fs::read_to_string(&path).unwrap();
                    let code = text.split("#[cfg(test)]").next().unwrap_or("");
                    for (n, line) in code.lines().enumerate() {
                        if tier(line) {
                            found.push(format!("{}:{}: {}", path.display(), n + 1, line.trim()));
                        }
                    }
                }
            }
        }
        assert!(
            found.is_empty(),
            "RAM-size constants:\n{}",
            found.join("\n")
        );
    }

    /// Scratch at the capacity-limited depth for the three alias families' shapes (the
    /// analytic terms: one attention layer per position, and for head dim 256 the unfused scores
    /// `2 × 16 heads × L × (depth + L) × 2 B` over the chunk schedule): the solution is a fixed
    /// point (it fits, one more position does not), monotone in the budget, and equals v2
    /// (scratch at the maximum position) once the capacity reaches it.
    #[test]
    fn scratch_depth_is_the_fixed_point_for_each_family() {
        fn scores(depth: u32) -> u64 {
            let (mut at, mut most) = (0u32, 0u64);
            while at < depth {
                let len = crate::engine::chunk_len(at);
                most = most.max(2 * 16 * u64::from(len) * u64::from(at + len) * 2);
                at += len;
            }
            most
        }
        type Scratch = Box<dyn Fn(u32) -> u64>;
        let families: [(&str, ModelInfo, u64, Scratch); 3] = [
            (
                "qwen3",
                model(144 * KIB, 0, 40_960),
                4600 * MIB,
                Box::new(|d| GIB + 4 * KIB * u64::from(d)),
            ),
            (
                "qwen3.5",
                model(32 * KIB, 24 * (32 * 128 * 128 * 4 + 3 * 8192 * 2), 262_144),
                6 * GIB,
                Box::new(|d| GIB + 4 * KIB * u64::from(d) + scores(d)),
            ),
            (
                "qwen3.6",
                model(20 * KIB, 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2), 262_144),
                18 * GIB,
                Box::new(|d| 2 * GIB + 2 * KIB * u64::from(d) + scores(d)),
            ),
        ];
        for (name, info, weights, scratch) in &families {
            let reserve = position_bound_reserve(info.recurrent_bytes, 1);
            let need =
                |d: u32| weights + scratch(d) + reserve + u64::from(d) * info.kv_bytes_per_token;
            let mut previous = 0;
            for gib in [12, 16, 24, 32, 40, 64, 96, 120] {
                let device = mac(128, 1.0);
                let lower = Overrides {
                    budget: Some(gib * GIB),
                    context: None,
                };
                let Ok(b) = capacity_on_fn(device, lower, *weights, scratch.as_ref(), info) else {
                    continue;
                };
                let d = b.scratch_depth;
                assert_eq!(b.scratch, scratch(d), "{name} {gib}");
                assert!(need(d) <= b.budget, "{name} {gib}: {d} does not fit");
                assert!(
                    d == info.max_position || need(d + 1) > b.budget,
                    "{name} {gib}: {d} is not the largest depth that fits"
                );
                assert!(d >= previous, "{name}: not monotone at {gib} GiB");
                assert_eq!(b.kv_capacity_tokens, d.min(b.kv_capacity_tokens), "{name}");
                previous = d;
            }
            // Enough memory: the capacity reaches the maximum position and scratch is v2's.
            let b = capacity_on_fn(
                mac(128, 1.0),
                Overrides::default(),
                *weights,
                scratch.as_ref(),
                info,
            )
            .unwrap();
            assert_eq!(b.scratch_depth, info.max_position, "{name}");
            assert_eq!(b.scratch, scratch(info.max_position), "{name}");
        }
    }

    fn capacity_on_fn(
        device: DeviceMemory,
        overrides: Overrides,
        weights: u64,
        scratch: &dyn Fn(u32) -> u64,
        info: &ModelInfo,
    ) -> Result<MemoryBudget, BudgetError> {
        with_state_capacity(plan(device, overrides)?, weights, scratch, info, 1)
    }

    /// Each term of `min(working set, physical − 2 GiB, available − margin)` binds in
    /// its case, the flag only lowers, and the plan reports which term it is.
    #[test]
    fn each_term_of_the_formula_binds_in_its_case() {
        let m4_pro = |available: Option<u64>| DeviceMemory {
            physical: 48 * GIB,
            recommended_working_set: 40_200_896_512,
            available,
            source: MemorySource::Metal,
        };
        assert_eq!(margin(48 * GIB), 6 * GIB);
        assert_eq!(margin(16 * GIB), 2 * GIB);
        assert_eq!(margin(8 * GIB), 2 * GIB);
        assert_eq!(margin(32 * GIB), 4 * GIB);
        // Nothing else running: the working set binds.
        let idle = plan(m4_pro(Some(44 * GIB)), Overrides::default()).unwrap();
        assert_eq!(
            (idle.budget, idle.binding, idle.available),
            (40_200_896_512, Binding::WorkingSet, Some(44 * GIB))
        );
        // A 32 GiB VM runs: 20.2 GiB available, 6 GiB margin.
        let vm = plan(m4_pro(Some(20 * GIB + GIB / 5)), Overrides::default()).unwrap();
        assert_eq!(vm.budget, 14 * GIB + GIB / 5);
        assert_eq!(vm.binding, Binding::Available);
        // Unknown available memory (not macOS): the working set alone.
        let unknown = plan(m4_pro(None), Overrides::default()).unwrap();
        assert_eq!(unknown.binding, Binding::WorkingSet);
        assert_eq!(unknown.available, None);
        // A raised wired limit without an available figure: physical − 2 GiB binds. (With
        // one, available − margin ≤ physical − 2 GiB always, since the margin is ≥ 2 GiB.)
        let raised = DeviceMemory {
            recommended_working_set: 48 * GIB,
            ..m4_pro(None)
        };
        let raised = plan(raised, Overrides::default()).unwrap();
        assert_eq!(
            (raised.budget, raised.binding),
            (46 * GIB, Binding::Physical)
        );
        // The flag lowers below every term, and cannot raise past the available term.
        let lowered = plan(
            m4_pro(Some(30 * GIB)),
            Overrides {
                budget: Some(10 * GIB),
                context: None,
            },
        )
        .unwrap();
        assert_eq!((lowered.budget, lowered.binding), (10 * GIB, Binding::Flag));
        assert_eq!(
            plan(
                m4_pro(Some(30 * GIB)),
                Overrides {
                    budget: Some(30 * GIB),
                    context: None,
                }
            ),
            Err(BudgetError::AboveAutomatic {
                requested: 30 * GIB,
                automatic: 24 * GIB,
                binding: Binding::Available,
            })
        );
        // The flag at exactly the automatic budget keeps the automatic term.
        let equal = plan(
            m4_pro(Some(30 * GIB)),
            Overrides {
                budget: Some(24 * GIB),
                context: None,
            },
        )
        .unwrap();
        assert_eq!(equal.binding, Binding::Available);
        // Less available than the margin: nothing for mrun, and the error says why.
        assert_eq!(
            plan(m4_pro(Some(5 * GIB)), Overrides::default()),
            Err(BudgetError::NoneAvailable {
                available: 5 * GIB,
                margin: 6 * GIB,
                dedicated: false,
            })
        );
        assert_eq!(Binding::Available.to_string(), "available memory");
        assert_eq!(Binding::Flag.label(), "--budget-gib");
        // The default alias ignores the available term.
        assert_eq!(m4_pro(Some(GIB)).ignoring_available(), m4_pro(None));
    }

    #[test]
    fn weights_are_wired_only_when_they_fit_the_available_memory() {
        let device = |available| DeviceMemory {
            physical: 48 * GIB,
            recommended_working_set: 40 * GIB,
            available,
            source: MemorySource::Metal,
        };
        assert!(may_wire(device(Some(30 * GIB)), 19 * GIB));
        assert!(may_wire(device(Some(25 * GIB)), 19 * GIB));
        assert!(!may_wire(device(Some(24 * GIB)), 19 * GIB));
        assert!(may_wire(device(None), 19 * GIB));
    }

    #[test]
    fn the_override_only_lowers_the_budget() {
        let lower = Overrides {
            budget: Some(20 * GIB),
            context: None,
        };
        assert_eq!(plan(mac(48, 0.78), lower).unwrap().budget, 20 * GIB);
        let higher = Overrides {
            budget: Some(46 * GIB),
            context: None,
        };
        assert!(matches!(
            plan(mac(48, 0.78), higher),
            Err(BudgetError::AboveAutomatic {
                requested,
                ..
            }) if requested == 46 * GIB
        ));
    }

    #[test]
    fn meminfo_total_is_physical_memory() {
        let text = "MemTotal:       16318412 kB\nMemFree:         1000 kB\n";
        let device = DeviceMemory::from_meminfo(text).unwrap();
        assert_eq!(device.physical, 16_318_412 * 1024);
        assert_eq!(device.recommended_working_set, device.physical);
        assert_eq!(device.available, None);
        assert_eq!(DeviceMemory::from_meminfo("MemFree: 1 kB"), None);
        let text = "MemTotal: 67108864 kB\nMemAvailable: 16777216 kB\n";
        let busy = DeviceMemory::from_meminfo(text).unwrap();
        assert!(busy.estimated());
        let plan = plan(busy, Overrides::default()).unwrap();
        assert_eq!(plan.budget, 10 * GIB, "16 GiB less the 6 GiB margin");
        assert_eq!(plan.binding, Binding::Available);
        #[cfg(target_os = "linux")]
        {
            let device = DeviceMemory::read_linux().unwrap();
            assert!(device.available.unwrap() <= device.physical);
        }
    }

    #[test]
    fn a_gpu_with_its_own_memory_keeps_only_a_small_margin() {
        let total = 24 * GIB;
        let limit = total / 20 * 19;
        let idle = DeviceMemory::from_cuda(total, limit, total - GIB / 4, None);
        let whole = plan(idle, Overrides::default()).unwrap();
        assert_eq!((whole.budget, whole.binding), (limit, Binding::WorkingSet));
        // Another program holds 10 GiB of it.
        let busy = DeviceMemory::from_cuda(total, limit, 14 * GIB, None);
        let left = plan(busy, Overrides::default()).unwrap();
        assert_eq!(left.budget, 14 * GIB - GPU_MARGIN);
        assert_eq!(left.binding, Binding::Available);
        let full = DeviceMemory::from_cuda(total, limit, GPU_MARGIN, None);
        let error = plan(full, Overrides::default()).unwrap_err();
        assert!(error.to_string().contains("nvidia-smi"), "{error}");
    }

    #[test]
    fn a_gpu_that_shares_the_systems_memory_leaves_the_system_its_share() {
        let total = 128 * GIB;
        let system = DeviceMemory {
            physical: total,
            recommended_working_set: total,
            available: Some(100 * GIB),
            source: MemorySource::System,
        };
        // The driver counts the file cache as used, the system does not.
        let device = DeviceMemory::from_cuda(total, total / 20 * 19, 20 * GIB, Some(system));
        assert_eq!(device.source, MemorySource::CudaShared);
        assert_eq!(device.guard(), SYSTEM_GUARD);
        let plan = plan(device, Overrides::default()).unwrap();
        assert_eq!(plan.budget, 94 * GIB);
    }

    #[test]
    fn state_capacity_is_bounded_by_bytes_and_max_position() {
        let budget = plan(
            mac(48, 1.0),
            Overrides {
                budget: Some(40 * GIB),
                context: None,
            },
        )
        .unwrap();
        let info = model(100 * KIB, 0, 1_000_000);
        let full = with_state_capacity(budget, 16 * GIB, &fixed(2 * GIB), &info, 1).unwrap();
        assert_eq!(full.state_capacity_bytes, 22 * GIB);
        assert_eq!(full.kv_capacity_tokens, (22 * GIB / (100 * KIB)) as u32);
        let short = model(100 * KIB, 0, 4096);
        let capped = with_state_capacity(budget, 16 * GIB, &fixed(2 * GIB), &short, 1).unwrap();
        assert_eq!(capped.kv_capacity_tokens, 4096);
        // Position-bound state for the live sequence and two checkpoints comes off first.
        let hybrid = model(100 * KIB, 256 * MIB, 1_000_000);
        let held = with_state_capacity(budget, 16 * GIB, &fixed(2 * GIB), &hybrid, 1).unwrap();
        assert_eq!(
            held.kv_capacity_tokens,
            ((22 * GIB - 768 * MIB) / (100 * KIB)) as u32
        );
    }

    #[test]
    fn a_context_sets_the_budget_to_what_it_needs() {
        // 10 GiB beside 4 GiB of weights; scratch 1 GiB + 16 KiB per position, 48 KiB per token.
        let budget = plan(
            mac(48, 1.0),
            Overrides {
                budget: Some(14 * GIB),
                context: None,
            },
        )
        .unwrap();
        let info = model(48 * KIB, 0, 262_144);
        let scratch = LinearScratch {
            fixed: GIB,
            per_position: 16 * KIB,
        };
        let at = |d| scratch.at(d);
        let lowered = for_context(budget, 65_536, 4 * GIB, &at, &info, 1).unwrap();
        assert_eq!(
            lowered.budget,
            4 * GIB + scratch.at(65_536) + 65_536 * 48 * KIB
        );
        assert_eq!(lowered.binding, Binding::Context);
        let full = with_state_capacity(lowered, 4 * GIB, &at, &info, 1).unwrap();
        assert_eq!(
            full.kv_capacity_tokens, 65_536,
            "the capacity is the context"
        );
        // More than fits: refused with the largest that does (147,456, as the fixed point gives).
        assert_eq!(
            for_context(budget, 200_000, 4 * GIB, &at, &info, 1),
            Err(BudgetError::ContextTooLarge {
                context: 200_000,
                needed: 4 * GIB + scratch.at(200_000) + 200_000 * 48 * KIB,
                budget: 14 * GIB,
                fits: 147_456,
            })
        );
        // Outside 4,096 to the model's maximum.
        for context in [1_000, 300_000] {
            assert_eq!(
                for_context(budget, context, 4 * GIB, &at, &info, 1),
                Err(BudgetError::ContextOutOfRange {
                    context,
                    min: 4096,
                    max: 262_144
                })
            );
        }
        // The hub's pre-load capacity agrees.
        let device = mac(48, 1.0);
        let planned = capacity_on(
            device,
            Overrides {
                budget: Some(14 * GIB),
                context: Some(65_536),
            },
            4 * GIB,
            scratch,
            &info,
        )
        .unwrap();
        assert_eq!(planned.kv_capacity_tokens, 65_536);
    }

    /// `--context` with lanes: every lane's live position-bound state and the lanes'
    /// scratch are paid for, so the context asked for is the context there is.
    #[test]
    fn a_context_is_kept_with_every_lane() {
        let budget = plan(mac(48, 1.0), Overrides::default()).unwrap();
        let info = model(48 * KIB, 256 * MIB, 262_144);
        for lanes in 1..=4 {
            let scratch = |d: u32| GIB + lanes as u64 * 16 * KIB * u64::from(d);
            let lowered = for_context(budget, 65_536, 4 * GIB, &scratch, &info, lanes).unwrap();
            let full = with_state_capacity(lowered, 4 * GIB, &scratch, &info, lanes).unwrap();
            assert_eq!(full.kv_capacity_tokens, 65_536, "{lanes} lanes");
            let held = position_bound_reserve(info.recurrent_bytes, lanes);
            assert_eq!(full.state_capacity_bytes, held + 65_536 * 48 * KIB);
        }
    }

    #[test]
    fn position_dependent_scratch_is_taken_at_the_capacity_limited_depth() {
        // 10 GiB beside the weights; scratch 1 GiB + 16 KiB per position, state 48 KiB per token.
        let budget = plan(
            mac(48, 1.0),
            Overrides {
                budget: Some(14 * GIB),
                context: None,
            },
        )
        .unwrap();
        let info = model(48 * KIB, 0, 262_144);
        let scratch = LinearScratch {
            fixed: GIB,
            per_position: 16 * KIB,
        };
        let fit = with_state_capacity(budget, 4 * GIB, &|d| scratch.at(d), &info, 1).unwrap();
        // c · 48 KiB + 1 GiB + c · 16 KiB ≤ 10 GiB → c = 9 GiB / 64 KiB.
        assert_eq!(fit.kv_capacity_tokens, 147_456);
        assert_eq!(fit.scratch, scratch.at(147_456));
        assert!(fit.weights + fit.scratch + 147_456 * 48 * KIB <= fit.budget);
        // At the family maximum the scratch alone would leave far less.
        let at_max =
            with_state_capacity(budget, 4 * GIB, &fixed(scratch.at(262_144)), &info, 1).unwrap();
        assert!(at_max.kv_capacity_tokens < 120_000);
        // The pure pre-load form gives the same answer.
        let device = mac(48, 1.0);
        let pre = capacity_on(
            device,
            Overrides {
                budget: Some(14 * GIB),
                context: None,
            },
            4 * GIB,
            scratch,
            &info,
        )
        .unwrap();
        assert_eq!(pre.kv_capacity_tokens, 147_456);
    }

    #[test]
    fn a_model_that_does_not_fit_is_refused_with_every_number() {
        let budget = plan(mac(16, 0.67), Overrides::default()).unwrap();
        let info = model(144 * KIB, 0, 40_960);
        let error = check_fits(&budget, 12 * GIB, SCRATCH_ESTIMATE, &info, 1).unwrap_err();
        assert_eq!(
            error,
            BudgetError::DoesNotFit {
                budget: budget.budget,
                weights: 12 * GIB,
                scratch: SCRATCH_ESTIMATE,
                recurrent: 0,
                initial_state: 4096 * 144 * KIB,
            }
        );
        assert_eq!(
            error.to_string(),
            "the model does not fit the memory budget of 10.72 GiB: weights 12.00 GiB + scratch \
             1.00 GiB + position-bound state 0.00 GiB + attention state for 4096 tokens 0.56 GiB \
             = 13.56 GiB"
        );
        assert!(check_fits(&budget, 4 * GIB, SCRATCH_ESTIMATE, &info, 1).is_ok());
        // The position-bound reserve counts as the capacity holds it back (3×).
        let hybrid = model(0, 3 * GIB, 4096);
        match check_fits(&budget, 4 * GIB, 0, &hybrid, 1) {
            Err(BudgetError::DoesNotFit { recurrent, .. }) => assert_eq!(recurrent, 9 * GIB),
            other => panic!("{other:?}"),
        }
    }
}
