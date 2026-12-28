use serde::Deserialize;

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
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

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
