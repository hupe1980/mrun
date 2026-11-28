//! Allowlisted numerical evidence for the offline qualification report.
#![allow(dead_code)] // Included by three standalone producer binaries with different check kinds.

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::path::PathBuf;

/// Optional reproducible physical working-set ceiling. The engine still rejects any cap above
/// the currently available room. Leave unset for the ordinary local test defaults.
pub fn budget_limit() -> Result<Option<u64>, String> {
    std::env::var_os("MRUN_QUALIFICATION_BUDGET_BYTES")
        .map(|v| {
            v.to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| "invalid MRUN_QUALIFICATION_BUDGET_BYTES".to_string())
        })
        .transpose()
}

pub type Identity = BTreeMap<String, String>;

pub fn sha256(parts: &[&[u8]]) -> String {
    let mut encoded = Vec::new();
    for part in parts {
        encoded.extend_from_slice(&(part.len() as u64).to_be_bytes());
        encoded.extend_from_slice(part);
    }
    mrun::hub::verify::sha256_bytes(&encoded)
}

pub fn executable_sha256() -> Result<String, String> {
    let executable = std::env::current_exe().map_err(|e| e.to_string())?;
    mrun::hub::verify::sha256_file(&executable).map_err(|e| e.to_string())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Build {
    pub sha256: String,
    pub nuvec: String,
    pub kernel_mode: String,
    pub numerics: String,
}

impl Build {
    pub fn current() -> Result<Self, String> {
        let backend = mrun_engine::tensor::backend_info();
        Ok(Self {
            sha256: executable_sha256()?,
            nuvec: backend.version.into(),
            kernel_mode: backend.kernels.as_str().into(),
            numerics: mrun_engine::tensor::numerics().key(),
        })
    }

    pub fn identity(&self, model: &str, suite: &str) -> Identity {
        BTreeMap::from([
            ("candidate_sha256".into(), self.sha256.clone()),
            ("model_sha256".into(), model.into()),
            ("suite_sha256".into(), suite.into()),
            ("nuvec".into(), self.nuvec.clone()),
            ("kernel_mode".into(), self.kernel_mode.clone()),
            ("numerics".into(), self.numerics.clone()),
        ])
    }
}

fn slug(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 100
        && s.bytes().all(|c| {
            c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, b'-' | b'_' | b'.')
        })
        && s.as_bytes()[0].is_ascii_alphanumeric()
}

pub fn digest(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
}

pub struct Output {
    directory: PathBuf,
    manifest: String,
    cell: String,
}

impl Output {
    pub fn from_env() -> Result<Option<Self>, String> {
        let out = std::env::var_os("MRUN_QUALIFICATION_OUT");
        let manifest = std::env::var("MRUN_QUALIFICATION_MANIFEST").ok();
        let cell = std::env::var("MRUN_QUALIFICATION_CELL").ok();
        match (out, manifest, cell) {
            (None, None, None) => Ok(None),
            (Some(out), Some(manifest), Some(cell)) if digest(&manifest) && slug(&cell) => {
                Ok(Some(Self { directory: out.into(), manifest, cell }))
            }
            _ => Err("set MRUN_QUALIFICATION_OUT, MRUN_QUALIFICATION_MANIFEST (SHA-256), and MRUN_QUALIFICATION_CELL together".into()),
        }
    }

    pub fn measured(&self, task: &str, identity: &Identity, metrics: Value) -> Result<(), String> {
        self.publish(task, identity, "measured", metrics)
    }

    pub fn unavailable(&self, task: &str, missing_model: bool) -> Result<(), String> {
        let outcome = if missing_model {
            "missing-model"
        } else {
            "unavailable"
        };
        self.publish(task, &Identity::new(), outcome, json!({}))
    }

    fn publish(
        &self,
        task: &str,
        identity: &Identity,
        outcome: &str,
        metrics: Value,
    ) -> Result<(), String> {
        if !slug(task) {
            return Err("invalid public task ID".into());
        }
        let observation = json!({"schema_version": 1, "manifest_id": self.manifest, "cell_id": self.cell,
            "task": task, "trial": 1, "identity": identity, "outcome": outcome, "metrics": metrics});
        std::fs::create_dir_all(&self.directory).map_err(|e| e.to_string())?;
        let path = self
            .directory
            .join(format!("{}--{task}--{outcome}.json", self.cell));
        let bytes = serde_json::to_vec_pretty(&observation).map_err(|e| e.to_string())?;
        let mut temp =
            tempfile::NamedTempFile::new_in(&self.directory).map_err(|e| e.to_string())?;
        temp.write_all(&bytes).map_err(|e| e.to_string())?;
        match temp.persist_noclobber(&path) {
            Ok(_) => Ok(()),
            Err(e)
                if e.error.kind() == io::ErrorKind::AlreadyExists
                    && std::fs::read(&path).is_ok_and(|old| old == bytes) =>
            {
                Ok(())
            }
            Err(e) => Err(format!("cannot publish {}: {}", path.display(), e.error)),
        }
    }
}
