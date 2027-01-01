//! Choose a concrete worker once at startup. Kernels and sessions never
//! cross this boundary.
use std::path::Path;

use anyhow::{Result, bail};
use flux_core::Engine;
use flux_models::{
    Inventory, ModelInfo,
    backend::{BackendProfile, DeviceReport, KvLayout},
    execution::Options,
};

use crate::{Runtime, executor::Backend, runtime::OnDemand};

pub struct Registration {
    pub profile: &'static BackendProfile,
    pub devices: fn() -> Result<Vec<DeviceReport>>,
    pub inspect: fn(&Path, &ModelInfo, &mut Inventory, Options) -> Result<Options>,
    pub kv_layout: fn(&Inventory, &Options) -> Option<KvLayout>,
    load: fn(&Path, Options) -> Result<Runtime>,
    on_demand: fn(&Path, Options, &ModelInfo, &BackendProfile) -> Result<OnDemand>,
}

impl Registration {
    pub const fn new<B: Backend>(
        profile: &'static BackendProfile,
        devices: fn() -> Result<Vec<DeviceReport>>,
        inspect: fn(&Path, &ModelInfo, &mut Inventory, Options) -> Result<Options>,
        kv_layout: fn(&Inventory, &Options) -> Option<KvLayout>,
    ) -> Self {
        Self {
            profile,
            devices,
            inspect,
            kv_layout,
            load: Runtime::load_with::<B>,
            on_demand: Runtime::on_demand_with::<B>,
        }
    }

    pub fn load(&self, root: &Path, options: Options) -> Result<Runtime> {
        (self.load)(root, options)
    }

    /// Defer worker creation without changing the selected backend.
    pub fn on_demand(
        &self,
        root: &Path,
        options: Options,
        info: &ModelInfo,
    ) -> Result<impl Engine + use<>> {
        (self.on_demand)(root, options, info, self.profile)
    }

    /// Check each candidate against its own layout and visible device.
    /// A backend may normalize the inventory in place, so candidates must
    /// not share a partially prepared checkpoint.
    pub fn eligible(&self, root: &Path, options: Options) -> Result<()> {
        let (info, mut inventory) = ModelInfo::inspect(root)?;
        (self.inspect)(root, &info, &mut inventory, options)?;
        DeviceReport::default_available(&(self.devices)()?)?;
        Ok(())
    }

    /// Explicit selection never falls back. With one candidate, let the
    /// requested operation report its full diagnostics without probing twice.
    pub fn select<'a>(
        entries: &'a [Self],
        name: &str,
        mut eligible: impl FnMut(&Self) -> Result<()>,
    ) -> Result<&'a Self> {
        if name != "auto" {
            return entries
                .iter()
                .find(|e| e.profile.name == name)
                .ok_or_else(|| anyhow::anyhow!("当前构建没有 {name} 后端"));
        }
        match entries {
            [] => bail!("当前构建没有可用的推理后端"),
            [only] => return Ok(only),
            _ => {}
        }
        let mut failures = Vec::new();
        for entry in entries {
            match eligible(entry) {
                Ok(()) => return Ok(entry),
                Err(error) => failures.push(format!("{} ({error:#})", entry.profile.name)),
            }
        }
        bail!("没有满足要求的后端，{}", failures.join("，"))
    }
}
