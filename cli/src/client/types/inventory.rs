use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct InventorySpec {
    #[serde(default)]
    pub gpu_vendor: Option<String>,
    #[serde(default)]
    pub gpu_model: Option<String>,
    #[serde(default)]
    pub gpu_type: Option<String>,
    #[serde(default)]
    pub gpu_count: u32,
    #[serde(default)]
    pub cpu_millicores: u32,
    #[serde(default)]
    pub cpu_vendor: Option<String>,
    #[serde(default)]
    pub cpu_model: Option<String>,
    #[serde(default)]
    pub cpu_sockets: Option<u32>,
    #[serde(default)]
    pub memory_mib: u64,
    #[serde(default)]
    pub disk_size_mib: u64,
    #[serde(default)]
    pub disk_label: Option<String>,
    #[serde(default)]
    pub network_mode: Option<String>,
    #[serde(default)]
    pub cc_enabled: Option<bool>,

    #[serde(default)]
    pub vcpu: u32,
    #[serde(default)]
    pub memory: u64,
    #[serde(default)]
    pub storage: u64,
}

fn non_empty(value: &Option<String>) -> Option<&str> {
    value.as_deref().filter(|v| !v.is_empty())
}

/// `gpu_type`, `vcpu`, `memory` and `storage` are deprecated aliases the API
/// drops after its compatibility window, so the canonical fields win and the
/// aliases are only consulted while the canonical ones are still absent.
impl InventorySpec {
    /// GPU model, e.g. `H100`. The `gpu_type` alias names the resource pool
    /// instead (`NVIDIA-H100`).
    pub fn gpu(&self) -> Option<&str> {
        non_empty(&self.gpu_model).or_else(|| non_empty(&self.gpu_type))
    }

    /// CPU in millicores. The `vcpu` alias carries millicores too.
    pub fn cpu(&self) -> u32 {
        if self.cpu_millicores > 0 {
            self.cpu_millicores
        } else {
            self.vcpu
        }
    }

    pub fn mem(&self) -> u64 {
        if self.memory_mib > 0 {
            self.memory_mib
        } else {
            self.memory
        }
    }

    pub fn disk(&self) -> u64 {
        if self.disk_size_mib > 0 {
            self.disk_size_mib
        } else {
            self.storage
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InventoryRegion {
    pub uid: String,
    pub display_name: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub continent: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InventoryReservation {
    pub uid: String,
    #[serde(default)]
    pub status: String,
    #[serde(default)]
    pub workload_uid: Option<String>,
    #[serde(default)]
    pub reservation_end_at: Option<chrono::DateTime<chrono::Utc>>,
}

impl InventoryReservation {
    /// Only an ACTIVE reservation with no workload on it can back a new
    /// deploy; SCHEDULED and DEGRADED ones are held but not claimable.
    pub fn is_free(&self) -> bool {
        self.status.eq_ignore_ascii_case("ACTIVE") && self.workload_uid.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InventoryReserved {
    #[serde(default)]
    pub count: i32,
    #[serde(default)]
    pub reservations: Vec<InventoryReservation>,
}

impl InventoryReserved {
    /// Every reservation the organization holds on the SKU, whatever its
    /// status. `count` is narrower: the API counts ACTIVE ones only.
    pub fn total(&self) -> usize {
        self.reservations.len()
    }

    pub fn free(&self) -> usize {
        self.reservations.iter().filter(|r| r.is_free()).count()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Inventory {
    pub name: String,
    pub display_name: String,
    #[serde(default)]
    pub description: String,
    #[serde(rename = "type")]
    pub resource_type: String,
    pub gpu: bool,
    pub spec: InventorySpec,
    pub cost_per_hour: f64,
    pub available: i32,
    #[serde(default)]
    pub region: Option<InventoryRegion>,
    #[serde(default)]
    pub reserved: Option<InventoryReserved>,
    #[serde(default)]
    pub labels: Vec<String>,
}

impl Inventory {
    pub fn region_uid(&self) -> Option<&str> {
        self.region.as_ref().map(|r| r.uid.as_str())
    }

    pub fn reserved_total(&self) -> usize {
        self.reserved.as_ref().map_or(0, InventoryReserved::total)
    }

    pub fn reserved_free(&self) -> usize {
        self.reserved.as_ref().map_or(0, InventoryReserved::free)
    }

    /// Nothing the organization can deploy on: no shared capacity and no
    /// free reservation of its own.
    pub fn sold_out(&self) -> bool {
        self.available <= 0 && self.reserved_free() == 0
    }
}

#[derive(Debug, Clone, Default)]
pub struct InventoryFilter {
    pub resource_type: Option<String>,
    pub gpu: Option<bool>,
    pub region: Option<String>,
}
