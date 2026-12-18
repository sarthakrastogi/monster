//! Runs llama-server as a separate process on 127.0.0.1. A crash or
//! out-of-memory kill there can't take the app down, and llama.cpp can be
//! updated without rebuilding the app.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use tokio::process::{Child, Command};

#[derive(Debug, Clone)]
pub struct EngineOptions {
    pub server_bin: PathBuf,
    pub model: PathBuf,
    pub ctx_size: u32,
    pub log_file: Option<PathBuf>,
    /// Records the server's PID so a server orphaned by a crash or
    /// force-quit is cleaned up on the next start.
    pub pid_file: Option<PathBuf>,
    pub extra_args: Vec<String>,
    pub startup_timeout: Duration,
}

impl EngineOptions {
    pub fn new(server_bin: impl Into<PathBuf>, model: impl Into<PathBuf>, ctx_size: u32) -> Self {
        Self {
            server_bin: server_bin.into(),
            model: model.into(),
            ctx_size,
            log_file: None,
            pid_file: None,
            extra_args: vec![],
            startup_timeout: Duration::from_secs(300),
        }
    }

    /// Command-line arguments for llama-server (checked against b13435).
    pub fn args(&self, port: u16) -> Vec<String> {
        let mut a: Vec<String> = [
            "-m",
            &self.model.to_string_lossy(),
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-c",
            &self.ctx_size.to_string(),
            // One conversation at a time gets the whole context.
            "-np",
            "1",
            "-fa",
            "auto",
            // 8-bit KV cache: roughly halves context memory, tiny quality cost.
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            // Reuse cached prompt chunks even when something earlier shifted,
            // so a long conversation isn't re-read from scratch each turn.
            "--cache-reuse",
            "256",
            "--no-webui",
            "-a",
            "local",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        a.extend(self.extra_args.iter().cloned());
        a
    }
}

pub struct Engine {
    child: Child,
    base_url: String,
    log_file: Option<PathBuf>,
    pid_file: Option<PathBuf>,
}

impl Engine {
    /// Start llama-server and wait until the model is loaded (`/health` = 200).
    pub async fn start(opts: EngineOptions) -> anyhow::Result<Self> {
        anyhow::ensure!(opts.server_bin.is_file(), "llama-server not found at {}", opts.server_bin.display());
        anyhow::ensure!(opts.model.is_file(), "model file not found at {}", opts.model.display());

        if let Some(pid_file) = &opts.pid_file {
            kill_stale(pid_file, &opts.server_bin);
        }
        let port = free_port()?;
        let bin_dir = opts.server_bin.parent().map(|p| p.to_path_buf()).unwrap_or_default();
        let mut cmd = Command::new(&opts.server_bin);
        cmd.args(opts.args(port)).current_dir(&bin_dir).stdin(Stdio::null()).kill_on_drop(true);
        // The shared libraries ship next to the binary.
        #[cfg(target_os = "linux")]
        cmd.env("LD_LIBRARY_PATH", &bin_dir);
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        match &opts.log_file {
            Some(path) => {
                if let Some(dir) = path.parent() {
                    std::fs::create_dir_all(dir)?;
                }
                let f = std::fs::File::create(path)?;
                cmd.stdout(f.try_clone()?).stderr(f);
            }
            None => {
                cmd.stdout(Stdio::null()).stderr(Stdio::null());
            }
        }
        let child = cmd.spawn()?;
        if let (Some(pid_file), Some(pid)) = (&opts.pid_file, child.id()) {
            if let Some(dir) = pid_file.parent() {
                std::fs::create_dir_all(dir)?;
            }
            std::fs::write(pid_file, pid.to_string())?;
        }
        let mut engine = Self {
            child,
            base_url: format!("http://127.0.0.1:{port}"),
            log_file: opts.log_file.clone(),
            pid_file: opts.pid_file.clone(),
        };

        let http = reqwest::Client::builder().timeout(Duration::from_secs(5)).build()?;
        let started = Instant::now();
        loop {
            if let Some(status) = engine.child.try_wait()? {
                anyhow::bail!("llama-server exited during startup ({status}).{}", engine.log_tail());
            }
            if let Ok(r) = http.get(format!("{}/health", engine.base_url)).send().await
                && r.status().is_success()
            {
                return Ok(engine);
            }
            if started.elapsed() > opts.startup_timeout {
                let _ = engine.child.kill().await;
                anyhow::bail!("llama-server did not become ready in {:?}.{}", opts.startup_timeout, engine.log_tail());
            }
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    pub fn is_running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub async fn stop(mut self) {
        let _ = self.child.kill().await;
        self.remove_pid_file();
    }

    /// Best-effort synchronous kill, for app-exit handlers.
    pub fn kill_now(&mut self) {
        let _ = self.child.start_kill();
        self.remove_pid_file();
    }

    fn remove_pid_file(&self) {
        if let Some(p) = &self.pid_file {
            let _ = std::fs::remove_file(p);
        }
    }

    fn log_tail(&self) -> String {
        let Some(path) = &self.log_file else { return String::new() };
        let Ok(text) = std::fs::read_to_string(path) else { return String::new() };
        let lines: Vec<&str> = text.lines().collect();
        let tail = lines[lines.len().saturating_sub(15)..].join("\n");
        format!("\nLast log lines:\n{tail}")
    }
}

/// Kill the process recorded in `pid_file`, but only if it is still *our*
/// llama-server (same executable path), so a reused PID is never touched.
/// Returns whether something was killed.
pub fn kill_stale(pid_file: &Path, server_bin: &Path) -> bool {
    let Some(pid) = std::fs::read_to_string(pid_file).ok().and_then(|s| s.trim().parse::<u32>().ok()) else {
        let _ = std::fs::remove_file(pid_file);
        return false;
    };
    let _ = std::fs::remove_file(pid_file);
    let Ok(mut sys) = sysinfo::System::new() else { return false };
    let pid = sysinfo::Pid::from_u32(pid);
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    let Some(proc_) = sys.process(pid) else { return false };
    let ours = match (proc_.exe().and_then(|e| e.canonicalize().ok()), server_bin.canonicalize().ok()) {
        (Some(a), Some(b)) => a == b,
        _ => false,
    };
    if !ours {
        return false;
    }
    let killed = proc_.kill();
    // Give the OS a moment to release the memory before we load the model again.
    for _ in 0..20 {
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
        if sys.process(pid).is_none() {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    killed
}

fn free_port() -> anyhow::Result<u16> {
    let l = std::net::TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_bind_localhost_only() {
        let a = EngineOptions::new("/x/llama-server", "/m/model.gguf", 16384).args(1234);
        let pos = |flag: &str| a.iter().position(|x| x == flag).unwrap();
        assert_eq!(a[pos("--host") + 1], "127.0.0.1");
        assert_eq!(a[pos("--port") + 1], "1234");
        assert_eq!(a[pos("-c") + 1], "16384");
        assert_eq!(a[pos("-m") + 1], "/m/model.gguf");
    }

    #[cfg(unix)]
    #[test]
    fn kill_stale_only_kills_our_binary() {
        let d = tempfile::tempdir().unwrap();
        // A stand-in "llama-server": a copy of `sleep`.
        let fake = d.path().join("llama-server");
        std::fs::copy("/bin/sleep", &fake).unwrap();
        let pid_file = d.path().join("engine.pid");

        let mut ours = std::process::Command::new(&fake).arg("30").spawn().unwrap();
        std::fs::write(&pid_file, ours.id().to_string()).unwrap();
        assert!(kill_stale(&pid_file, &fake));
        let status = ours.wait().unwrap();
        assert!(!status.success(), "orphan should have been killed");
        assert!(!pid_file.exists());

        // Some other program with the recorded PID is left alone.
        let mut other = std::process::Command::new("/bin/sleep").arg("30").spawn().unwrap();
        std::fs::write(&pid_file, other.id().to_string()).unwrap();
        assert!(!kill_stale(&pid_file, &fake));
        assert!(other.try_wait().unwrap().is_none(), "unrelated process must survive");
        other.kill().unwrap();
        let _ = other.wait();

        // Garbage or missing pid files are harmless.
        std::fs::write(&pid_file, "not a pid").unwrap();
        assert!(!kill_stale(&pid_file, &fake));
        assert!(!kill_stale(&pid_file, &fake));
    }

    #[tokio::test]
    async fn start_fails_cleanly_for_missing_files() {
        let e = Engine::start(EngineOptions::new("/nope/llama-server", "/nope/m.gguf", 4096)).await;
        assert!(e.err().unwrap().to_string().contains("llama-server not found"));
    }
}
