//! First-run setup: download a pinned llama.cpp build and a model, verify
//! checksums, and pick sensible settings for the machine's RAM.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use futures_util::StreamExt;
use serde::Serialize;
use sha2::{Digest, Sha256};

/// Pinned llama.cpp build. Nanbeige4.3 needs llama.cpp >= v0.4.0; this build
/// (1.2.0-dev, Dec 2026) was tested with it. Bump deliberately, with new
/// checksums from the GitHub release.
pub const ENGINE_BUILD: &str = "b13435";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EngineAsset {
    pub file: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

/// The release archive for this OS/CPU. Apple Silicon gets Metal, Windows
/// x64 gets Vulkan (works across NVIDIA/AMD/Intel GPUs), Linux gets the CPU
/// build (Vulkan needs a loader that isn't always installed).
pub fn engine_asset(os: &str, arch: &str) -> Option<EngineAsset> {
    let a = |file, sha256, size| Some(EngineAsset { file, sha256, size });
    match (os, arch) {
        ("macos", "aarch64") => a(
            "llama-b13435-bin-macos-arm64.tar.gz",
            "b8fc9481304339d3cc5f65765c15a586ac23685a889e7f1c0d72a2e3218240b4",
            17_775_148,
        ),
        ("linux", "x86_64") => a(
            "llama-b13435-bin-ubuntu-x64.tar.gz",
            "019514439e3397a7c83686c3529132bfe75787e6fd9893214a1416b84763f045",
            24_713_351,
        ),
        ("linux", "aarch64") => a(
            "llama-b13435-bin-ubuntu-arm64.tar.gz",
            "9a892f7a3741e116fcdb0ab6f1de3cf72ece97fb143572b575ca48fe7840c40a",
            20_100_607,
        ),
        ("windows", "x86_64") => a(
            "llama-b13435-bin-win-vulkan-x64.zip",
            "3944d9c22ea564b768eff65086dd701686912b9d4c4f88306dff6fe9c35fffc4",
            30_929_806,
        ),
        ("windows", "aarch64") => a(
            "llama-b13435-bin-win-cpu-arm64.zip",
            "0d8731086664c9c93d9008b5652a0c817513252336f4433da2f58c6c3a4d548c",
            15_445_013,
        ),
        _ => None,
    }
}

pub fn engine_url(asset: &EngineAsset) -> String {
    format!("https://github.com/ggml-org/llama.cpp/releases/download/{ENGINE_BUILD}/{}", asset.file)
}

/// One downloadable file. Big models come in several parts; llama.cpp is
/// given the first and finds the rest next to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelFile {
    pub file: &'static str,
    pub url: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelSpec {
    pub id: &'static str,
    /// "Nanbeige4.3 3B"
    pub name: &'static str,
    /// Quantisation, e.g. "Q4_K_M". Lower = smaller and slightly less accurate.
    pub quant: &'static str,
    pub maker: &'static str,
    /// One line for the picker.
    pub summary: &'static str,
    /// Artificial Analysis Intelligence Index of the full-precision model
    /// (Dec 2026). Only used to explain the ranking; MODELS is ordered by hand.
    pub score: u32,
    pub files: &'static [ModelFile],
    /// Total download.
    pub size: u64,
    /// Memory the weights take while running.
    pub resident: u64,
    /// Conversation cache per token of context (q8_0 KV cache).
    pub kv_per_token: u64,
}

const HF: &str = "https://huggingface.co";

/// Best first. The app recommends the first one that fits the computer.
/// Sizes and hashes come from the Hugging Face API; architecture numbers
/// (for `kv_per_token`) from the GGUF headers.
pub const MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "qwen4-35b-a3b-q4",
        name: "Qwen4 35B-A3B",
        quant: "Q4_K_M",
        maker: "Qwen (Alibaba)",
        summary: "The strongest model that runs on a laptop: much better at multi-step work and long documents. Needs a lot of memory.",
        score: 305,
        files: &[
            ModelFile {
                file: "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                url: const_format::concatcp!(
                    HF,
                    "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf"
                ),
                sha256: "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
                size: 10_948_032,
            },
            ModelFile {
                file: "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
                url: const_format::concatcp!(
                    HF,
                    "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf"
                ),
                sha256: "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
                size: 27_989_660_224,
            },
            ModelFile {
                file: "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
                url: const_format::concatcp!(
                    HF,
                    "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/main/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf"
                ),
                sha256: "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
                size: 4_897_230_240,
            },
        ],
        size: 32_897_838_496,
        // 55.5B parameters, but the 20B-parameter PLE table (~11.3 GB at
        // IQ4_NL) is lazy-loaded from disk and not resident (model card).
        // Estimate, not measured.
        resident: 21_600_000_000,
        // 40 layers, full attention every 4th: 10 x 2 KV heads x 256 x (K+V).
        kv_per_token: 10 * 2 * 256 * 2 * 17 / 16,
    },
    ModelSpec {
        id: "nanbeige4.3-3b-q8",
        name: "Nanbeige4.3 3B",
        quant: "Q8_0",
        maker: "Nanbeige",
        summary: "The best small model, at near-full precision. Fast, and good at everyday file and web tasks.",
        score: 281,
        files: &[ModelFile {
            file: "Nanbeige4.3-3B-Q8_0.gguf",
            url: const_format::concatcp!(HF, "/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q8_0.gguf"),
            sha256: "ce7e36fe9782fbe45d960d3dcca0fce46026b7cffdc7c209ddb8b10b75aad097",
            size: 4_434_786_912,
        }],
        size: 4_434_786_912,
        resident: 4_434_786_912,
        kv_per_token: NANBEIGE_KV,
    },
    ModelSpec {
        id: "nanbeige4.3-3b-q6",
        name: "Nanbeige4.3 3B",
        quant: "Q6_K",
        maker: "Nanbeige",
        summary: "The best small model, slightly compressed. Almost the same quality as Q8.",
        score: 281,
        files: &[ModelFile {
            file: "Nanbeige4.3-3B-Q6_K.gguf",
            url: const_format::concatcp!(HF, "/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf"),
            sha256: "5d89fb9600b8ffa82a5291f13b5f1f7f6a3ff38d1c6158668621fbbff4bfca1c",
            size: 3_722_832_480,
        }],
        size: 3_722_832_480,
        resident: 3_722_832_480,
        kv_per_token: NANBEIGE_KV,
    },
    ModelSpec {
        id: "nanbeige4.3-3b-q4",
        name: "Nanbeige4.3 3B",
        quant: "Q4_K_M",
        maker: "Nanbeige",
        summary: "The best small model, compressed to fit 8 GB computers. A little less precise than Q6/Q8.",
        score: 281,
        files: &[ModelFile {
            file: "Nanbeige4.3-3B-Q4_K_M.gguf",
            url: const_format::concatcp!(HF, "/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q4_K_M.gguf"),
            sha256: "13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8",
            size: 2_793_675_360,
        }],
        size: 2_793_675_360,
        resident: 2_793_675_360,
        kv_per_token: NANBEIGE_KV,
    },
];

/// 22 layers x 8 KV heads x 128 x (K+V), q8_0 (~1.06 bytes per value).
const NANBEIGE_KV: u64 = 22 * 8 * 128 * 2 * 17 / 16;

const GIB: u64 = 1024 * 1024 * 1024;
/// llama.cpp compute buffers, the server process and some slack.
const RUNTIME_OVERHEAD: u64 = 800 * 1024 * 1024;

pub fn find_model(id: &str) -> Option<&'static ModelSpec> {
    MODELS.iter().find(|m| m.id == id)
}

pub fn total_ram_bytes() -> u64 {
    match sysinfo::System::new() {
        Ok(mut sys) => {
            sys.refresh_memory();
            sys.total_memory()
        }
        Err(_) => 0,
    }
}

/// Context window for the machine. 16K on small machines leaves room for the OS and app.
pub fn recommended_ctx(total_ram: u64) -> u32 {
    if total_ram >= 15 * GIB { 32_768 } else { 16_384 }
}

/// Memory a model needs while running with `ctx` tokens of context.
pub fn memory_needed(m: &ModelSpec, ctx: u32) -> u64 {
    m.resident + ctx as u64 * m.kv_per_token + RUNTIME_OVERHEAD
}

/// How much of the computer's memory the model may plan to use: 60%, so the
/// OS, a browser and this app still have room. On Apple Silicon the GPU
/// shares this memory and macOS caps what the GPU may use at ~65-75%.
pub fn memory_budget(total_ram: u64) -> u64 {
    total_ram / 10 * 6
}

/// Whether a model suits this computer, and if not, why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Fit {
    Fits,
    /// Needs a computer with at least this much RAM.
    NeedsMoreMemory {
        ram_needed: u64,
    },
    /// Not enough free disk space for the download.
    NeedsDiskSpace {
        disk_needed: u64,
    },
}

pub fn fit(m: &ModelSpec, total_ram: u64, free_disk: Option<u64>, installed: bool) -> Fit {
    let need = memory_needed(m, recommended_ctx(total_ram));
    if need > memory_budget(total_ram) {
        // Smallest RAM size (in whole GB) where it would fit.
        let ram_needed = (need * 10 / 6).div_ceil(GIB) * GIB;
        return Fit::NeedsMoreMemory { ram_needed };
    }
    // The download plus 2 GB of slack, unless it's already here.
    let disk_needed = m.size + 2 * GIB;
    if !installed && free_disk.is_some_and(|d| d < disk_needed) {
        return Fit::NeedsDiskSpace { disk_needed };
    }
    Fit::Fits
}

/// The best model that fits. Falls back to the smallest if none does, so
/// the app always has something to offer.
pub fn recommended_model(
    total_ram: u64,
    free_disk: Option<u64>,
    installed: &dyn Fn(&ModelSpec) -> bool,
) -> &'static ModelSpec {
    MODELS
        .iter()
        .find(|m| fit(m, total_ram, free_disk, installed(m)) == Fit::Fits)
        .unwrap_or(MODELS.last().expect("at least one model"))
}

/// Where downloads live (the app passes its per-user data directory).
#[derive(Debug, Clone)]
pub struct Paths {
    pub root: PathBuf,
}

impl Paths {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
    pub fn engine_dir(&self) -> PathBuf {
        self.root.join("engine").join(ENGINE_BUILD)
    }
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }
    /// The file llama.cpp is given (the first part, for split models).
    pub fn model_path(&self, spec: &ModelSpec) -> PathBuf {
        self.models_dir().join(spec.files[0].file)
    }
    pub fn log_dir(&self) -> PathBuf {
        self.root.join("logs")
    }
    /// The installed llama-server binary, if any.
    pub fn server_binary(&self) -> Option<PathBuf> {
        find_file(&self.engine_dir(), server_binary_name())
    }
    /// The model file if fully downloaded (size matches; hash is checked at download time).
    pub fn installed_model(&self, spec: &ModelSpec) -> Option<PathBuf> {
        let complete = spec
            .files
            .iter()
            .all(|f| std::fs::metadata(self.models_dir().join(f.file)).is_ok_and(|m| m.len() == f.size));
        complete.then(|| self.model_path(spec))
    }
}

fn server_binary_name() -> &'static str {
    if cfg!(windows) { "llama-server.exe" } else { "llama-server" }
}

fn find_file(dir: &Path, name: &str) -> Option<PathBuf> {
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let p = e.path();
        if p.is_dir() {
            if let Some(found) = find_file(&p, name) {
                return Some(found);
            }
        } else if e.file_name() == name {
            return Some(p);
        }
    }
    None
}

/// `(bytes_done, bytes_total)`
pub type Progress<'a> = &'a (dyn Fn(u64, u64) + Send + Sync);

/// Download `url` to `dest`, resuming a partial `.part` file, then check
/// size and SHA-256 before moving it into place.
pub async fn download(url: &str, dest: &Path, sha256: &str, size: u64, progress: Progress<'_>) -> anyhow::Result<()> {
    if let Some(dir) = dest.parent() {
        tokio::fs::create_dir_all(dir).await?;
    }
    let part = dest.with_extension(format!(
        "{}part",
        dest.extension().map(|e| format!("{}.", e.to_string_lossy())).unwrap_or_default()
    ));
    let mut have = tokio::fs::metadata(&part).await.map(|m| m.len()).unwrap_or(0);
    if have > size {
        tokio::fs::remove_file(&part).await?;
        have = 0;
    }

    if have < size {
        let http = reqwest::Client::builder().user_agent("local-agent").build()?;
        let mut req = http.get(url);
        if have > 0 {
            req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
        }
        let resp = req.send().await?;
        let status = resp.status();
        anyhow::ensure!(status.is_success(), "download failed: HTTP {status} for {url}");
        let resumed = status == reqwest::StatusCode::PARTIAL_CONTENT;
        if !resumed {
            have = 0; // server ignored the range: start over
        }
        let mut file =
            std::fs::OpenOptions::new().create(true).write(true).append(resumed).truncate(!resumed).open(&part)?;
        let mut stream = resp.bytes_stream();
        let mut last_report = 0u64;
        progress(have, size);
        while let Some(chunk) = stream.next().await {
            let chunk = chunk?;
            file.write_all(&chunk)?;
            have += chunk.len() as u64;
            anyhow::ensure!(have <= size, "download is larger than expected ({have} > {size} bytes)");
            if have - last_report >= 1024 * 1024 || have == size {
                progress(have, size);
                last_report = have;
            }
        }
        file.flush()?;
    }

    anyhow::ensure!(have == size, "download incomplete ({have} of {size} bytes); try again to resume");
    let part2 = part.clone();
    let digest = tokio::task::spawn_blocking(move || sha256_file(&part2)).await??;
    if !digest.eq_ignore_ascii_case(sha256) {
        let _ = tokio::fs::remove_file(&part).await;
        anyhow::bail!("checksum mismatch for {url}: got {digest}, expected {sha256}");
    }
    tokio::fs::rename(&part, dest).await?;
    Ok(())
}

pub fn sha256_file(path: &Path) -> anyhow::Result<String> {
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Unpack a `.tar.gz` or `.zip` into `dest`, refusing entries that would
/// land outside it. Extracts to a temp dir first so a failure leaves nothing
/// half-installed.
pub fn extract(archive: &Path, dest: &Path) -> anyhow::Result<()> {
    let parent = dest.parent().ok_or_else(|| anyhow::anyhow!("bad destination"))?;
    std::fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(".{}.tmp", dest.file_name().unwrap_or_default().to_string_lossy()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp)?;

    let name = archive.to_string_lossy();
    let result = if name.ends_with(".tar.gz") || name.ends_with(".tgz") {
        let f = std::fs::File::open(archive)?;
        // tar's unpack() refuses `..` and absolute paths and keeps symlinks,
        // which the macOS build needs (libggml.dylib -> libggml.1.dylib ...).
        tar::Archive::new(flate2::read::GzDecoder::new(f)).unpack(&tmp).map_err(anyhow::Error::from)
    } else if name.ends_with(".zip") {
        extract_zip(archive, &tmp)
    } else {
        Err(anyhow::anyhow!("unknown archive type: {name}"))
    };
    if let Err(e) = result {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let _ = std::fs::remove_dir_all(dest);
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

fn extract_zip(archive: &Path, dest: &Path) -> anyhow::Result<()> {
    let mut zip = zip::ZipArchive::new(std::fs::File::open(archive)?)?;
    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        let Some(rel) = entry.enclosed_name() else {
            anyhow::bail!("archive entry {i} escapes the destination");
        };
        let out = dest.join(rel);
        if entry.is_dir() {
            std::fs::create_dir_all(&out)?;
            continue;
        }
        if let Some(p) = out.parent() {
            std::fs::create_dir_all(p)?;
        }
        let mut f = std::fs::File::create(&out)?;
        std::io::copy(&mut entry, &mut f)?;
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&out, std::fs::Permissions::from_mode(mode & 0o755))?;
        }
    }
    Ok(())
}

/// Download and unpack the engine for this machine. Returns the llama-server path.
pub async fn install_engine(paths: &Paths, progress: Progress<'_>) -> anyhow::Result<PathBuf> {
    if let Some(bin) = paths.server_binary() {
        return Ok(bin);
    }
    let asset = engine_asset(std::env::consts::OS, std::env::consts::ARCH)
        .ok_or_else(|| anyhow::anyhow!("no llama.cpp build for {} {}", std::env::consts::OS, std::env::consts::ARCH))?;
    let archive = paths.root.join("downloads").join(asset.file);
    download(&engine_url(&asset), &archive, asset.sha256, asset.size, progress).await?;
    let dest = paths.engine_dir();
    let archive2 = archive.clone();
    let dest2 = dest.clone();
    tokio::task::spawn_blocking(move || extract(&archive2, &dest2)).await??;
    let _ = tokio::fs::remove_file(&archive).await;
    let bin = paths.server_binary().ok_or_else(|| anyhow::anyhow!("llama-server missing from the downloaded build"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755))?;
    }
    Ok(bin)
}

pub async fn install_model(paths: &Paths, spec: &ModelSpec, progress: Progress<'_>) -> anyhow::Result<PathBuf> {
    if let Some(p) = paths.installed_model(spec) {
        return Ok(p);
    }
    // Parts download one after another; progress covers the whole model.
    let mut offset = 0u64;
    for f in spec.files {
        let dest = paths.models_dir().join(f.file);
        let done_already = std::fs::metadata(&dest).is_ok_and(|m| m.len() == f.size);
        if !done_already {
            let total = spec.size;
            let base = offset;
            download(f.url, &dest, f.sha256, f.size, &move |done, _| progress(base + done, total)).await?;
        }
        offset += f.size;
    }
    Ok(paths.model_path(spec))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogue_is_consistent() {
        for m in MODELS {
            assert_eq!(m.size, m.files.iter().map(|f| f.size).sum::<u64>(), "{}", m.id);
            assert!(m.resident <= m.size, "{}", m.id);
            for f in m.files {
                assert_eq!(f.sha256.len(), 64, "{}", f.file);
                assert!(f.url.ends_with(f.file), "{}", f.file);
            }
        }
        // Best first: each model needs at least as much memory as the next.
        for w in MODELS.windows(2) {
            assert!(memory_needed(&w[0], 32_768) >= memory_needed(&w[1], 32_768));
        }
    }

    #[test]
    fn every_supported_platform_has_a_pinned_asset() {
        for (os, arch) in [
            ("macos", "aarch64"),
            ("linux", "x86_64"),
            ("linux", "aarch64"),
            ("windows", "x86_64"),
            ("windows", "aarch64"),
        ] {
            let a = engine_asset(os, arch).unwrap();
            assert!(a.file.contains(ENGINE_BUILD), "{}", a.file);
            assert_eq!(a.sha256.len(), 64);
        }
        assert!(engine_asset("macos", "x86_64").is_none(), "Intel Macs have no prebuilt build");
        assert!(
            engine_url(&engine_asset("macos", "aarch64").unwrap())
                .ends_with("/b13435/llama-b13435-bin-macos-arm64.tar.gz")
        );
    }

    #[test]
    fn recommendation_follows_ram_and_disk() {
        let none = |_: &ModelSpec| false;
        let rec = |ram: u64, disk: Option<u64>| recommended_model(ram * GIB, disk.map(|d| d * GIB), &none).id;
        assert_eq!(rec(8, None), "nanbeige4.3-3b-q4", "8 GB Mac");
        assert_eq!(rec(9, None), "nanbeige4.3-3b-q6");
        assert_eq!(rec(12, None), "nanbeige4.3-3b-q8");
        assert_eq!(rec(16, None), "nanbeige4.3-3b-q8");
        assert_eq!(rec(32, None), "nanbeige4.3-3b-q8", "Qwen4 needs ~23 GB: too much for 32 GB");
        assert_eq!(rec(48, None), "qwen4-35b-a3b-q4");
        assert_eq!(rec(64, Some(20)), "nanbeige4.3-3b-q8", "not enough disk for the 33 GB download");
        assert_eq!(rec(64, Some(20)), recommended_model(64 * GIB, Some(20 * GIB), &none).id);
        // Already downloaded: disk space no longer matters.
        assert_eq!(recommended_model(64 * GIB, Some(GIB), &|m| m.id.starts_with("qwen4")).id, "qwen4-35b-a3b-q4");
        // Nothing fits: still offer the smallest.
        assert_eq!(rec(4, None), "nanbeige4.3-3b-q4");
        assert_eq!(recommended_ctx(8 * GIB), 16_384);
        assert_eq!(recommended_ctx(32 * GIB), 32_768);
        match fit(&MODELS[0], 16 * GIB, None, false) {
            Fit::NeedsMoreMemory { ram_needed } => assert_eq!(ram_needed / GIB, 36, "{}", ram_needed / GIB),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn tar_extraction_keeps_symlinks_and_finds_binary() {
        let d = tempfile::tempdir().unwrap();
        let archive = d.path().join("e.tar.gz");
        {
            let f = std::fs::File::create(&archive).unwrap();
            let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            let mut b = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            h.set_size(4);
            h.set_mode(0o755);
            h.set_cksum();
            b.append_data(&mut h, "llama-x/llama-server", &b"bin!"[..]).unwrap();
            let mut l = tar::Header::new_gnu();
            l.set_entry_type(tar::EntryType::Symlink);
            l.set_size(0);
            l.set_cksum();
            b.append_link(&mut l, "llama-x/libfoo.dylib", "libfoo.1.dylib").unwrap();
            b.into_inner().unwrap().finish().unwrap();
        }
        let paths = Paths::new(d.path().join("data"));
        extract(&archive, &paths.engine_dir()).unwrap();
        let bin = paths.server_binary().unwrap();
        assert!(bin.ends_with("llama-x/llama-server"));
        #[cfg(unix)]
        assert!(paths.engine_dir().join("llama-x/libfoo.dylib").symlink_metadata().unwrap().file_type().is_symlink());
    }

    #[test]
    fn tar_extraction_rejects_path_traversal() {
        let d = tempfile::tempdir().unwrap();
        let archive = d.path().join("evil.tar.gz");
        {
            let f = std::fs::File::create(&archive).unwrap();
            let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
            let mut b = tar::Builder::new(gz);
            let mut h = tar::Header::new_gnu();
            let payload = b"pwned";
            // Write the raw name so the builder doesn't sanitise it.
            h.as_old_mut().name[..10].copy_from_slice(b"../evil.sh");
            h.set_size(payload.len() as u64);
            h.set_cksum();
            b.append(&h, &payload[..]).unwrap();
            b.into_inner().unwrap().finish().unwrap();
        }
        let dest = d.path().join("out/engine");
        let _ = extract(&archive, &dest);
        assert!(!d.path().join("out/evil.sh").exists());
        assert!(!d.path().join("evil.sh").exists());
    }

    #[test]
    fn zip_extraction() {
        let d = tempfile::tempdir().unwrap();
        let archive = d.path().join("e.zip");
        {
            let f = std::fs::File::create(&archive).unwrap();
            let mut z = zip::ZipWriter::new(f);
            z.start_file("llama-server.exe", zip::write::SimpleFileOptions::default()).unwrap();
            z.write_all(b"MZ").unwrap();
            z.finish().unwrap();
        }
        let dest = d.path().join("engine");
        extract(&archive, &dest).unwrap();
        assert_eq!(std::fs::read(dest.join("llama-server.exe")).unwrap(), b"MZ");
    }
}
