//! Wire types of REST v2 and the GraphQL GPU query (fields mrun reads; unknown fields ignored).

use serde::{Deserialize, Deserializer, Serialize};
use std::collections::BTreeMap;

/// A pod as `GET /pods/{id}` returns it.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Pod {
    pub id: String,
    pub name: String,
    /// `PROVISIONING`, `STARTING`, `RUNNING`, `EXITED`, `ERROR` or `TERMINATED`: what RunPod wants
    /// the pod to be. `RUNNING` does not mean that its container has started.
    pub status: String,
    /// The pod's $/h; a stopped pod is not billed it.
    #[serde(rename = "cost", deserialize_with = "number_or_string")]
    pub cost_per_hr: f64,
    /// Set for GPU pods.
    pub gpu: Option<PodGpu>,
    /// Set for CPU pods.
    pub cpu: Option<PodCpu>,
    /// The pod's environment as created; holds `MRUN_POD_TOKEN` for mrun pods.
    pub env: BTreeMap<String, String>,
}

impl Pod {
    /// Running or on its way there (it bills).
    pub fn is_running(&self) -> bool {
        matches!(
            self.status.as_str(),
            "PROVISIONING" | "STARTING" | "RUNNING"
        )
    }
}

/// The GPU of a pod.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PodGpu {
    pub id: String,
    pub count: u32,
}

/// The CPU of a CPU pod.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct PodCpu {
    /// The flavor (`cpu3c`).
    pub id: String,
}

/// Secure or Community Cloud.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CloudType {
    #[default]
    Secure,
    Community,
}

/// What a pod computes on.
#[derive(Clone, Debug, PartialEq)]
pub enum Compute {
    Gpu {
        type_id: String,
        cloud: CloudType,
    },
    /// A CPU pod (tests): flavor (`cpu3c`) and vCPUs.
    Cpu {
        flavor: String,
        vcpus: u32,
    },
}

/// `POST /pods`.
#[derive(Clone, Debug, PartialEq)]
pub struct PodCreate {
    pub name: String,
    pub image: String,
    pub compute: Compute,
    pub container_disk_gb: u32,
    /// Mounted at `/workspace`.
    pub network_volume_id: Option<String>,
    pub data_center_ids: Vec<String>,
    /// `8000/http`.
    pub ports: Vec<String>,
    pub env: BTreeMap<String, String>,
    /// Replaces the image's entrypoint; empty keeps it.
    pub entrypoint: Vec<String>,
    /// Oldest CUDA version of the host's driver (`major.minor`); newer ones run the image too.
    pub min_cuda_version: Option<String>,
    /// Least host RAM per GPU in GB (`None`: RunPod's default). Models that keep weights in host
    /// memory need it.
    pub min_ram_per_gpu_gb: Option<u32>,
    /// When RunPod stops the pod by itself (RFC 3339 with an offset).
    pub stop_at: Option<String>,
}

impl PodCreate {
    /// The request body. RunPod refuses fields it does not know.
    pub fn body(&self) -> serde_json::Value {
        let mut body = serde_json::json!({
            "name": self.name,
            "image": self.image,
            "disk": self.container_disk_gb,
            "ports": self.ports,
            "env": self.env,
        });
        if !self.entrypoint.is_empty() {
            body["entrypoint"] = serde_json::json!(self.entrypoint);
        }
        match &self.compute {
            Compute::Gpu { type_id, cloud } => {
                body["cloud"] = serde_json::to_value(cloud).unwrap_or_default();
                body["gpu"] = serde_json::json!({"id": type_id, "count": 1});
                if let Some(version) = &self.min_cuda_version {
                    body["gpu"]["minCudaVersion"] = version.as_str().into();
                }
                if let Some(gb) = self.min_ram_per_gpu_gb {
                    body["gpu"]["minRamPerGpu"] = gb.into();
                }
            }
            Compute::Cpu { flavor, vcpus } => {
                body["cpu"] = serde_json::json!({"id": flavor, "vcpuCount": vcpus});
            }
        }
        if let Some(id) = &self.network_volume_id {
            body["mounts"] =
                serde_json::json!({"network": [{"volumeId": id, "path": "/workspace"}]});
        }
        if !self.data_center_ids.is_empty() {
            body["dataCenterIds"] = serde_json::json!(self.data_center_ids);
        }
        if let Some(stop_at) = &self.stop_at {
            body["stopAt"] = stop_at.clone().into();
        }
        body
    }
}

/// A GPU type with its prices (GraphQL `gpuTypes`).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct GpuType {
    /// `NVIDIA L40S`: what `gpu.id` takes.
    pub id: String,
    /// `L40S`.
    pub display_name: String,
    #[serde(rename = "memoryInGb")]
    pub memory_gb: u32,
    pub secure_cloud: bool,
    pub community_cloud: bool,
    #[serde(deserialize_with = "number_or_string")]
    pub secure_price: f64,
    #[serde(deserialize_with = "number_or_string")]
    pub community_price: f64,
    /// Stock in Secure Cloud right now (`High`, `Medium`, `Low`; `None` when sold out).
    #[serde(rename = "secureStock")]
    pub secure_stock: Option<Stock>,
    #[serde(rename = "communityStock")]
    pub community_stock: Option<Stock>,
}

/// A GPU type's stock (GraphQL `lowestPrice { stockStatus }`).
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct Stock {
    pub stock_status: Option<String>,
}

impl GpuType {
    /// $/h in `cloud`, `None` when the type is not offered there.
    pub fn price(&self, cloud: CloudType) -> Option<f64> {
        match cloud {
            CloudType::Secure => {
                (self.secure_cloud && self.secure_price > 0.0).then_some(self.secure_price)
            }
            CloudType::Community => {
                (self.community_cloud && self.community_price > 0.0).then_some(self.community_price)
            }
        }
    }

    /// An NVIDIA GPU (CUDA images such as vLLM's run on these only).
    pub fn is_nvidia(&self) -> bool {
        self.id.starts_with("NVIDIA ") || self.id.starts_with("Tesla ")
    }

    /// Stock in `cloud` right now; `None` when none is available (or unknown).
    pub fn stock(&self, cloud: CloudType) -> Option<&str> {
        match cloud {
            CloudType::Secure => self.secure_stock.as_ref(),
            CloudType::Community => self.community_stock.as_ref(),
        }
        .and_then(|s| s.stock_status.as_deref())
    }

    /// The cheaper of the two offered prices.
    pub fn lowest_price(&self) -> Option<f64> {
        match (
            self.price(CloudType::Secure),
            self.price(CloudType::Community),
        ) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }

    /// `name` is the id or the display name, case-insensitive, with or without `NVIDIA `.
    pub fn matches(&self, name: &str) -> bool {
        let name = name.trim();
        let strip = |s: &str| {
            let lower = s.to_ascii_lowercase();
            lower
                .strip_prefix("nvidia ")
                .map(str::to_string)
                .unwrap_or(lower)
        };
        let wanted = strip(name);
        strip(&self.id) == wanted
            || strip(&self.display_name) == wanted
            || strip(&self.id).strip_prefix("geforce ") == Some(wanted.as_str())
    }
}

/// A network volume.
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase", default)]
pub struct NetworkVolume {
    pub id: String,
    pub name: String,
    #[serde(rename = "size")]
    pub size_gb: u32,
    #[serde(rename = "dataCenter")]
    pub data_center_id: String,
}

fn number_or_string<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(match value {
        serde_json::Value::Number(n) => n.as_f64().unwrap_or(0.0),
        serde_json::Value::String(s) => s.trim().parse().unwrap_or(0.0),
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pod_parses_with_string_or_number_prices_and_unknown_fields() {
        let pod: Pod = serde_json::from_str(
            r#"{"id":"abc","name":"mrun-x","status":"RUNNING","cost":"0.74",
                "image":"img","env":{"A":"1"},"gpu":{"id":"NVIDIA L40S","count":1},
                "somethingNew":true}"#,
        )
        .unwrap();
        assert_eq!(pod.cost_per_hr, 0.74);
        assert!(pod.is_running());
        let pod: Pod =
            serde_json::from_str(r#"{"id":"b","status":"EXITED","cost":0.06,"gpu":null}"#).unwrap();
        assert_eq!(pod.cost_per_hr, 0.06);
        assert!(!pod.is_running());
    }

    #[test]
    fn gpu_names_match_ids_and_display_names() {
        let gpu = GpuType {
            id: "NVIDIA GeForce RTX 4090".into(),
            display_name: "RTX 4090".into(),
            memory_gb: 24,
            secure_cloud: true,
            community_cloud: true,
            secure_price: 0.89,
            community_price: 0.34,
            ..GpuType::default()
        };
        for name in [
            "RTX 4090",
            "rtx 4090",
            "NVIDIA GeForce RTX 4090",
            "geforce rtx 4090",
        ] {
            assert!(gpu.matches(name), "{name}");
        }
        assert!(!gpu.matches("RTX 3090"));
        assert_eq!(gpu.price(CloudType::Community), Some(0.34));
        assert_eq!(gpu.lowest_price(), Some(0.34));
        let only_secure = GpuType {
            community_cloud: false,
            ..gpu
        };
        assert_eq!(only_secure.price(CloudType::Community), None);
    }

    #[test]
    fn create_bodies_for_gpu_and_cpu() {
        let mut create = PodCreate {
            name: "mrun-x".into(),
            image: "img@sha256:00".into(),
            compute: Compute::Gpu {
                type_id: "NVIDIA L40S".into(),
                cloud: CloudType::Community,
            },
            container_disk_gb: 60,
            network_volume_id: None,
            data_center_ids: vec![],
            ports: vec!["8000/http".into()],
            env: BTreeMap::from([("MRUN_MODEL".into(), "m".into())]),
            entrypoint: vec!["python3".into()],
            min_cuda_version: Some("13.0".into()),
            min_ram_per_gpu_gb: Some(120),
            stop_at: Some("2027-01-01T00:00:00Z".into()),
        };
        let body = create.body();
        assert_eq!(
            body,
            serde_json::json!({
                "name": "mrun-x", "image": "img@sha256:00", "disk": 60, "cloud": "COMMUNITY",
                "gpu": {"id": "NVIDIA L40S", "count": 1, "minCudaVersion": "13.0",
                        "minRamPerGpu": 120},
                "ports": ["8000/http"], "env": {"MRUN_MODEL": "m"}, "entrypoint": ["python3"],
                "stopAt": "2027-01-01T00:00:00Z",
            })
        );
        create.compute = Compute::Cpu {
            flavor: "cpu3c".into(),
            vcpus: 2,
        };
        create.network_volume_id = Some("v1".into());
        create.data_center_ids = vec!["EU-RO-1".into()];
        let body = create.body();
        assert_eq!(
            body["cpu"],
            serde_json::json!({"id": "cpu3c", "vcpuCount": 2})
        );
        assert!(body.get("gpu").is_none() && body.get("cloud").is_none());
        assert_eq!(
            body["mounts"],
            serde_json::json!({"network": [{"volumeId": "v1", "path": "/workspace"}]})
        );
        assert_eq!(body["dataCenterIds"][0], "EU-RO-1");
    }
}
