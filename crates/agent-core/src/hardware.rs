//! What this computer has (for picking a model) and whether there's enough
//! free memory right now to load one.

use std::path::Path;

use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct Specs {
    /// "macOS 15.2", "Windows 11", ...
    pub os: String,
    /// "Apple M1", "AMD Ryzen 7 7840U", ...
    pub cpu: String,
    pub cores: usize,
    pub total_ram: u64,
    pub available_ram: u64,
    /// Free space on the disk holding the app's data folder.
    pub free_disk: Option<u64>,
    /// Apple Silicon: the GPU uses main memory, so RAM is what limits models.
    pub unified_memory: bool,
}

pub fn detect(data_dir: &Path) -> Specs {
    let (cpu, cores, total_ram, available_ram) = match sysinfo::System::new() {
        Ok(mut sys) => {
            sys.refresh_memory();
            sys.refresh_cpu_all();
            let cpu = sys.cpus().first().map(|c| c.brand().trim().to_string()).unwrap_or_default();
            let cores = sysinfo::System::physical_core_count().unwrap_or(sys.cpus().len());
            (cpu, cores, sys.total_memory(), sys.available_memory())
        }
        Err(_) => (String::new(), 0, 0, 0),
    };
    let os = sysinfo::System::long_os_version().unwrap_or_else(|_| std::env::consts::OS.to_string());
    let unified_memory = cfg!(target_os = "macos") && std::env::consts::ARCH == "aarch64";
    Specs {
        os,
        cpu: if cpu.is_empty() { std::env::consts::ARCH.to_string() } else { cpu },
        cores,
        total_ram,
        available_ram,
        free_disk: free_disk(data_dir),
        unified_memory,
    }
}

/// Free space on the disk that holds `path` (or its nearest existing parent).
pub fn free_disk(path: &Path) -> Option<u64> {
    let mut p = path.to_path_buf();
    while !p.exists() {
        p = p.parent()?.to_path_buf();
    }
    let p = p.canonicalize().ok()?;
    let disks = sysinfo::Disks::new_with_refreshed_list().ok()?;
    disks
        .iter()
        .filter(|d| p.starts_with(d.mount_point()))
        .max_by_key(|d| d.mount_point().as_os_str().len())
        .map(|d| d.available_space())
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct AppMemory {
    pub name: String,
    pub bytes: u64,
}

/// Result of checking free memory before loading a model.
#[derive(Debug, Clone, Serialize)]
pub struct MemoryCheck {
    pub ok: bool,
    pub needed: u64,
    pub available: u64,
    /// The apps using the most memory, to suggest what to close.
    pub top_apps: Vec<AppMemory>,
}

/// Is there `needed` bytes of free memory right now? If not, also lists the
/// biggest memory users.
pub fn check_memory(needed: u64) -> MemoryCheck {
    let available = match sysinfo::System::new() {
        Ok(mut sys) => {
            sys.refresh_memory();
            sys.available_memory()
        }
        Err(_) => u64::MAX, // can't tell: don't block
    };
    let ok = available >= needed;
    MemoryCheck { ok, needed, available, top_apps: if ok { vec![] } else { top_apps(5) } }
}

/// Biggest memory users, grouped by app ("Google Chrome Helper (Renderer)"
/// counts as "Google Chrome"). Leaves out this app and the model server.
pub fn top_apps(n: usize) -> Vec<AppMemory> {
    let Ok(mut sys) = sysinfo::System::new() else { return vec![] };
    sys.refresh_processes(sysinfo::ProcessesToUpdate::All, true);
    let me = sysinfo::get_current_pid().ok();
    let mut by_app: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    for (pid, p) in sys.processes() {
        if Some(*pid) == me {
            continue;
        }
        let name = app_name(&p.name().to_string_lossy());
        if name.is_empty() || name.starts_with("llama-server") || name.eq_ignore_ascii_case("local agent") {
            continue;
        }
        *by_app.entry(name).or_default() += p.memory();
    }
    group_top(by_app, n)
}

fn group_top(by_app: std::collections::HashMap<String, u64>, n: usize) -> Vec<AppMemory> {
    let mut apps: Vec<AppMemory> = by_app.into_iter().map(|(name, bytes)| AppMemory { name, bytes }).collect();
    apps.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(&b.name)));
    apps.truncate(n);
    apps
}

/// "Google Chrome Helper (Renderer)" → "Google Chrome", "Code.exe" → "Code".
pub fn app_name(process: &str) -> String {
    let mut s = process.trim();
    s = s.strip_suffix(".exe").or_else(|| s.strip_suffix(".EXE")).unwrap_or(s);
    if let Some(i) = s.find(" Helper") {
        s = &s[..i];
    }
    if let Some(i) = s.find(" (") {
        s = &s[..i];
    }
    s.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn app_names_are_grouped() {
        assert_eq!(app_name("Google Chrome Helper (Renderer)"), "Google Chrome");
        assert_eq!(app_name("Google Chrome"), "Google Chrome");
        assert_eq!(app_name("Code.exe"), "Code");
        assert_eq!(app_name("Slack Helper (GPU)"), "Slack");
        let mut m = std::collections::HashMap::new();
        for (n, b) in [("A", 5), ("B", 9), ("C", 1), ("D", 7)] {
            m.insert(n.to_string(), b);
        }
        let top: Vec<String> = group_top(m, 3).into_iter().map(|a| a.name).collect();
        assert_eq!(top, ["B", "D", "A"]);
    }

    #[test]
    fn detects_something_sensible() {
        let d = tempfile::tempdir().unwrap();
        let s = detect(&d.path().join("not/yet/created"));
        assert!(s.total_ram > 512 * 1024 * 1024);
        assert!(s.available_ram <= s.total_ram);
        assert!(s.free_disk.is_some_and(|f| f > 0), "disk found via the nearest existing parent");
        assert!(!s.cpu.is_empty() && !s.os.is_empty());
        assert!(check_memory(0).ok);
        let c = check_memory(u64::MAX - 1);
        assert!(!c.ok && c.needed > c.available);
    }
}
