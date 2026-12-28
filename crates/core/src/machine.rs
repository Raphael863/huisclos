/// What the hardware scan found. Sizes are in bytes.
#[derive(Debug, Clone)]
pub struct Machine {
    pub os: String,
    pub cpu: String,
    pub cpu_cores: usize,
    pub memory_total: u64,
    pub memory_available: u64,
    pub disk_available: u64,
    pub gpus: Vec<Gpu>,
}

#[derive(Debug, Clone)]
pub struct Gpu {
    pub name: String,
    pub driver: String,
    pub memory_total: u64,
    pub memory_free: u64,
}

impl Machine {
    /// Memory of the largest graphics card, or 0 without one.
    pub fn gpu_memory(&self) -> u64 {
        self.gpus.iter().map(|gpu| gpu.memory_total).max().unwrap_or(0)
    }

    /// Whether at least one graphics card was found.
    pub fn has_gpu(&self) -> bool {
        !self.gpus.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gpu(memory: u64) -> Gpu {
        Gpu { name: "GPU".into(), driver: "1".into(), memory_total: memory, memory_free: memory }
    }

    fn machine(gpus: Vec<Gpu>) -> Machine {
        Machine {
            os: "Linux".into(),
            cpu: "CPU".into(),
            cpu_cores: 8,
            memory_total: 32,
            memory_available: 32,
            disk_available: 1000,
            gpus,
        }
    }

    #[test]
    fn counts_only_the_largest_graphics_card() {
        assert_eq!(machine(vec![gpu(8), gpu(16)]).gpu_memory(), 16);
    }

    #[test]
    fn has_no_graphics_memory_without_a_card() {
        assert_eq!(machine(vec![]).gpu_memory(), 0);
    }

    #[test]
    fn knows_whether_there_is_a_graphics_card() {
        assert!(machine(vec![gpu(8)]).has_gpu());
        assert!(!machine(vec![]).has_gpu());
    }
}
