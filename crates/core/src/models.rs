use serde::Deserialize;

use crate::machine::Machine;

const GB: u64 = 1_000_000_000;

/// Memory left for the desktop when choosing a model.
const RESERVED: u64 = 8 * GB;

#[derive(Debug, Clone, Deserialize)]
pub struct Model {
    pub id: String,
    pub name: String,
    pub summary: String,
    pub license: String,
    #[serde(default)]
    pub uncensored: bool,
    /// Smallest graphics card this model is worth running on.
    pub min_gpu_gb: u64,
    /// Graphics memory and RAM needed together.
    pub needs_gb: u64,
    /// Hugging Face repository.
    pub repo: String,
    /// Exact commit, so the files can never change under us.
    pub revision: String,
    pub files: Vec<ModelFile>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelFile {
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub kind: FileKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileKind {
    Weights,
    /// Later parts of a split model. The engine finds them next to the first part.
    WeightsPart,
    Vision,
    Lora,
}

impl Model {
    /// Size on the disk.
    pub fn bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    pub fn fits(&self, machine: &Machine) -> bool {
        let usable = (machine.gpu_memory() + machine.memory_total).saturating_sub(RESERVED);
        machine.gpu_memory() >= self.min_gpu_gb * GB && usable >= self.needs_gb * GB
    }
}

/// The models we support, best first. Edit `models.toml` to add one.
#[derive(Debug, Clone, Deserialize)]
pub struct Catalog {
    pub models: Vec<Model>,
}

impl Catalog {
    pub fn built_in() -> Self {
        toml::from_str(include_str!("../models.toml")).expect("models.toml is valid")
    }

    pub fn get(&self, id: &str) -> Option<&Model> {
        self.models.iter().find(|model| model.id == id)
    }

    /// The best model that fits, or the smallest one when nothing does.
    pub fn recommend(&self, machine: &Machine, uncensored: bool) -> &Model {
        let fitting = || self.models.iter().filter(|model| model.fits(machine));
        fitting()
            .find(|model| model.uncensored == uncensored)
            .or_else(|| fitting().next())
            .or(self.models.last())
            .expect("the catalog is not empty")
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::machine::Gpu;

    fn machine(gpu_gib: u64, ram_gib: u64) -> Machine {
        const GIB: u64 = 1 << 30;
        let gpu = |memory| Gpu {
            name: "GPU".into(),
            driver: "1".into(),
            memory_total: memory,
            memory_free: memory,
        };
        Machine {
            os: "Linux".into(),
            cpu: "CPU".into(),
            cpu_cores: 8,
            memory_total: ram_gib * GIB,
            memory_available: ram_gib * GIB,
            disk_available: 1000 * GIB,
            gpus: if gpu_gib > 0 { vec![gpu(gpu_gib * GIB)] } else { vec![] },
        }
    }

    #[test]
    fn recommends_a_model_for_each_kind_of_machine() {
        let catalog = Catalog::built_in();
        let pick =
            |gpu, ram, uncensored| catalog.recommend(&machine(gpu, ram), uncensored).id.clone();

        assert_eq!(pick(32, 64, false), "muse-glimmer-1.5-30b");
        assert_eq!(pick(24, 32, false), "muse-glimmer-1.5-30b");
        assert_eq!(pick(20, 32, false), "muse-glimmer-1.5-30b-3bit");
        assert_eq!(pick(16, 32, false), "muse-glimmer-1.5-30b-3bit");
        assert_eq!(pick(16, 32, true), "qwen4-35b-3bit-uncensored");
        // Qwen4 only uses a few parts for each word, so most of them can stay in the memory.
        assert_eq!(pick(8, 32, false), "qwen4-35b-3bit");
        assert_eq!(pick(0, 32, false), "qwen4-35b-3bit");
        assert_eq!(pick(8, 16, false), "gemma-4-12b");
        assert_eq!(pick(0, 16, false), "gemma-4-12b");
        assert_eq!(pick(0, 8, false), "tiny");
    }

    #[test]
    fn falls_back_to_the_official_model_when_no_uncensored_one_fits() {
        let catalog = Catalog::built_in();
        assert_eq!(catalog.recommend(&machine(8, 16), true).id, "gemma-4-12b");
    }

    #[test]
    fn a_large_model_does_not_fit_a_small_computer() {
        let catalog = Catalog::built_in();
        let model = catalog.get("qwen4-35b-4bit").unwrap();
        assert!(!model.fits(&machine(8, 16)));
        assert!(model.fits(&machine(24, 32)));
    }

    #[test]
    fn catalog_entries_are_complete() {
        let catalog = Catalog::built_in();
        let ids: HashSet<_> = catalog.models.iter().map(|model| &model.id).collect();
        assert_eq!(ids.len(), catalog.models.len());

        for model in &catalog.models {
            let weights = model.files.iter().filter(|file| file.kind == FileKind::Weights);
            assert_eq!(weights.count(), 1, "{} needs one main file", model.id);
            assert_eq!(model.revision.len(), 40, "{} must pin a commit", model.id);
            assert!(model.files.iter().all(|file| file.sha256.len() == 64));
        }
    }

    #[test]
    fn does_not_know_a_model_that_does_not_exist() {
        assert!(Catalog::built_in().get("nope").is_none());
    }
}
