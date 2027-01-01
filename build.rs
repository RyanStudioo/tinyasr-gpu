use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const MIN_SM: u32 = 80;
/// Portable fatbin set covering every NVIDIA generation the kernels support (sm_80+).
const PORTABLE_ARCHS: &[u32] = &[80, 86, 87, 89, 90, 100, 120];

fn main() {
    println!("cargo:rerun-if-changed=cuda/tinyasr_gpu.cu");
    println!("cargo:rerun-if-changed=cuda/tinyasr_gpu.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=TINYASR_NVCC");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_STATIC");
    println!("cargo:rerun-if-env-changed=TINYASR_NVIDIA_SMI");

    let cuda_enabled = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let vulkan_enabled = env::var_os("CARGO_FEATURE_VULKAN").is_some();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    if !cuda_enabled {
        if vulkan_enabled {
            build_vulkan(&out_dir);
        }
        return;
    }

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let static_cudart = env::var("TINYASR_CUDA_STATIC").as_deref() == Ok("1");

    let explicit_multi = env::var("TINYASR_CUDA_ARCHS").ok().filter(|s| !s.trim().is_empty());
    let explicit_single = env::var("TINYASR_CUDA_ARCH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty() && s != "auto");

    if explicit_multi.is_some() && explicit_single.is_some() {
        panic!("set either TINYASR_CUDA_ARCH or TINYASR_CUDA_ARCHS, not both");
    }

    let plan = build_plan(explicit_single.as_deref(), explicit_multi.as_deref());
    let nvcc = &plan.nvcc;

    // Record build metadata so the Python package can report its CUDA build.
    let mut arch_labels: Vec<String> = Vec::new();
    for flag in &plan.flags {
        if let Some(rest) = flag.strip_prefix("-gencode=arch=compute_") {
            if let Some((_, code)) = rest.split_once(",code=") {
                arch_labels.push(code.to_string());
            }
        } else if let Some(arch) = flag.strip_prefix("-arch=") {
            arch_labels.push(arch.to_string());
        }
    }
    arch_labels.sort();
    arch_labels.dedup();
    println!("cargo:rustc-env=TINYASR_CUDA_BUILD_TOOLKIT={}", plan.nvcc.version_str());
    println!("cargo:rustc-env=TINYASR_CUDA_BUILD_ARCHS={}", arch_labels.join(","));

    let cu = PathBuf::from("cuda/tinyasr_gpu.cu");
    let obj = out_dir.join("tinyasr_gpu.o");
    let lib = out_dir.join("libtinyasr_gpu.a");

    let mut cmd = Command::new(&nvcc.path);
    cmd.arg("-O3").arg("-std=c++17");
    cmd.args(&plan.flags);
    cmd.arg("--fmad=false");
    if target_os != "windows" {
        cmd.arg("-Xcompiler").arg("-fPIC");
        cmd.arg("-Xcompiler").arg("-U_GNU_SOURCE");
    }
    cmd.arg("-I").arg("cuda");
    cmd.arg("-c").arg(&cu).arg("-o").arg(&obj);

    let status = cmd.status().unwrap_or_else(|e| panic!("failed to run nvcc: {e}"));
    if !status.success() {
        panic!(
            "nvcc failed compiling CUDA kernels (toolkit {} at {}, target flags {:?})",
            plan.nvcc.version_str(),
            nvcc.path.display(),
            plan.flags
        );
    }

    let _ = fs::remove_file(&lib);
    let ar = env::var("AR").ok();
    let status = if let Some(ar) = ar {
        Command::new(ar).arg("rcs").arg(&lib).arg(&obj).status()
    } else if target_os == "windows" {
        Command::new("lib")
            .arg("/NOLOGO")
            .arg(format!("/OUT:{}", lib.display()))
            .arg(&obj)
            .status()
    } else {
        Command::new("ar").arg("rcs").arg(&lib).arg(&obj).status()
    };
    let status = status.unwrap_or_else(|e| panic!("failed to run archiver: {e}"));
    if !status.success() {
        panic!("archiver failed creating static CUDA library");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    if vulkan_enabled {
        build_vulkan(&out_dir);
    }
    println!("cargo:rustc-link-lib=static=tinyasr_gpu");
    println!("cargo:rustc-link-search=native={}", plan.lib_dir.display());
    if target_os != "windows" {
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
    if static_cudart {
        // Self-contained wheel/binary: no runtime libcudart needed (only the host NVIDIA driver).
        println!("cargo:rustc-link-lib=static=cudart_static");
        if target_os != "windows" {
            println!("cargo:rustc-link-lib=dylib=dl");
            if target_os == "linux" {
                println!("cargo:rustc-link-lib=dylib=rt");
            }
            println!("cargo:rustc-link-lib=dylib=pthread");
        }
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
        if target_os != "windows" {
            println!("cargo:rustc-link-arg=-Wl,-rpath,{}", plan.lib_dir.display());
        }
    }
}

/* ------------------------------------------------------------------------------------------- */
/* Optional experimental Vulkan backend (`vulkan` feature).                                     */
/* Independent of the CUDA block above: compiles GLSL compute shaders to SPIR-V, embeds them in */
/* a generated header, and compiles `vulkan/tinyasr_vulkan.cpp` with the system C++ compiler.   */

fn build_vulkan(out_dir: &Path) {
    use std::fmt::Write as _;
    if env::var_os("CARGO_FEATURE_STD").is_none() {
        return;
    }

    println!("cargo:rerun-if-changed=vulkan/tinyasr_vulkan.cpp");
    println!("cargo:rerun-if-changed=vulkan/tinyasr_vulkan.h");
    println!("cargo:rerun-if-changed=vulkan/tinyasr_vk_min.h");
    println!("cargo:rerun-if-changed=vulkan/shaders");
    println!("cargo:rerun-if-changed=vulkan/shaders/common.glsl");
    println!("cargo:rerun-if-env-changed=TINYASR_GLSLANG");
    println!("cargo:rerun-if-env-changed=TINYASR_VULKAN_CXX");

    let shader_dir = Path::new("vulkan/shaders");
    let mut shaders: Vec<(String, PathBuf)> = Vec::new();
    for ent in fs::read_dir(shader_dir).unwrap_or_else(|e| panic!("read vulkan/shaders: {e}")) {
        let path = ent.expect("shader dir entry").path();
        if path.extension().and_then(|s| s.to_str()) == Some("comp") {
            let name = path.file_stem().unwrap().to_string_lossy().into_owned();
            println!("cargo:rerun-if-changed={}", path.display());
            shaders.push((name, path));
        }
    }
    shaders.sort_by(|a, b| a.0.cmp(&b.0));

    let glslang = std::env::var("TINYASR_GLSLANG")
        .ok()
        .map(PathBuf::from)
        .into_iter()
        .chain([PathBuf::from("glslangValidator"), PathBuf::from("glslang")])
        .find(|p| run_output(p, &["--version"]).is_some())
        .expect("vulkan feature: glslangValidator/glslang not found (install glslang-tools or set TINYASR_GLSLANG)");

    let common = fs::read_to_string(shader_dir.join("common.glsl")).expect("read common.glsl");
    let mut gsrc = String::new();
    gsrc.push_str("/* generated by build.rs: embedded SPIR-V */\n");
    gsrc.push_str("#ifndef TINYASR_VULKAN_SHADERS_GEN_H\n#define TINYASR_VULKAN_SHADERS_GEN_H\n");
    gsrc.push_str("struct TinySpv { const char* name; const unsigned* code; unsigned words; };\n");
    gsrc.push_str("enum ShaderId {\n");
    for (name, _) in shaders.iter() {
        writeln!(gsrc, "    SH_{name},").unwrap();
    }
    gsrc.push_str("    SH_COUNT\n};\n");

    let mut entries = String::new();
    for (name, path) in &shaders {
        let src = fs::read_to_string(path).expect("read shader");
        let mut directives = String::new();
        let mut body = String::new();
        for line in src.lines() {
            if let Some(rest) = line.strip_prefix("//!") {
                directives.push('#');
                directives.push_str(rest);
                directives.push('\n');
            } else {
                body.push_str(line);
                body.push('\n');
            }
        }
        let combined = format!("#version 450\n{directives}{common}\n{body}");
        let glsl_path = out_dir.join(format!("{name}.glsl"));
        fs::write(&glsl_path, combined).expect("write combined shader");
        let spv_path = out_dir.join(format!("{name}.spv"));
        let status = Command::new(&glslang)
            .arg("-V")
            .arg("--target-env")
            .arg("vulkan1.0")
            .arg("-S")
            .arg("comp")
            .arg("-o")
            .arg(&spv_path)
            .arg(&glsl_path)
            .status()
            .unwrap_or_else(|e| panic!("failed to run glslang: {e}"));
        if !status.success() {
            panic!("glslang failed compiling {}", path.display());
        }
        let bytes = fs::read(&spv_path).unwrap_or_else(|e| panic!("read spv: {e}"));
        if bytes.len() % 4 != 0 || bytes.is_empty() {
            panic!("invalid SPIR-V output for {name}");
        }
        let words = bytes.len() / 4;
        write!(gsrc, "static const unsigned spv_{name}[] = {{").unwrap();
        for (j, chunk) in bytes.chunks_exact(4).enumerate() {
            if j % 12 == 0 {
                gsrc.push('\n');
            }
            let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            write!(gsrc, "0x{w:08x}u,").unwrap();
        }
        gsrc.push_str("};\n");
        write!(entries, "    {{\"{name}\", spv_{name}, {words}u}},\n").unwrap();
    }
    gsrc.push_str("static const TinySpv tinyasr_shaders[] = {\n");
    gsrc.push_str(&entries);
    gsrc.push_str("};\n#endif\n");
    fs::write(out_dir.join("vulkan_shaders_gen.h"), gsrc).expect("write generated header");

    let cxx = std::env::var("TINYASR_VULKAN_CXX")
        .ok()
        .map(PathBuf::from)
        .into_iter()
        .chain([PathBuf::from("c++"), PathBuf::from("g++"), PathBuf::from("clang++")])
        .find(|p| run_output(p, &["--version"]).is_some())
        .expect("vulkan feature: no C++ compiler found (c++/g++/clang++)");
    let obj = out_dir.join("tinyasr_vulkan.o");
    let lib = out_dir.join("libtinyasr_vulkan.a");
    let status = Command::new(&cxx)
        .arg("-O3")
        .arg("-std=c++17")
        .arg("-fPIC")
        .arg("-I")
        .arg("vulkan")
        .arg("-I")
        .arg(out_dir)
        .arg("-c")
        .arg("vulkan/tinyasr_vulkan.cpp")
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run {cxx:?}: {e}"));
    if !status.success() {
        panic!("failed compiling vulkan/tinyasr_vulkan.cpp");
    }
    let _ = fs::remove_file(&lib);
    let status = Command::new(env::var("AR").unwrap_or_else(|_| "ar".into()))
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run archiver: {e}"));
    if !status.success() {
        panic!("archiver failed creating static Vulkan library");
    }
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tinyasr_vulkan");
    if target_os == "macos" {
        println!("cargo:rustc-link-lib=dylib=c++");
    } else if target_os != "windows" {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}

struct Nvcc {
    path: PathBuf,
    major: u32,
    minor: u32,
    /// `compute_XX` values reported by `nvcc --list-gpu-arch`; None if unknown.
    supported: Option<Vec<u32>>,
}

impl Nvcc {
    fn version(&self) -> (u32, u32) {
        (self.major, self.minor)
    }

    fn version_str(&self) -> String {
        format!("{}.{}", self.major, self.minor)
    }

    fn supports(&self, arch: u32) -> bool {
        self.supported.as_ref().is_none_or(|s| s.contains(&arch))
    }
}

struct Plan {
    nvcc: Nvcc,
    flags: Vec<String>,
    lib_dir: PathBuf,
}

fn run_output(cmd: &Path, args: &[&str]) -> Option<String> {
    let out = Command::new(cmd)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn parse_nvcc_version(text: &str) -> Option<(u32, u32)> {
    let i = text.find("release ")?;
    let rest = &text[i + "release ".len()..];
    let mut parts = rest.split(|c: char| !c.is_ascii_digit() && c != '.');
    let ver = parts.next()?;
    let mut nums = ver.split('.').filter(|s| !s.is_empty());
    let major = nums.next()?.parse().ok()?;
    let minor = nums.next().unwrap_or("0").parse().ok()?;
    Some((major, minor))
}

fn parse_supported_archs(text: &str) -> Vec<u32> {
    let mut archs = BTreeSet::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("compute_") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<u32>() {
                archs.insert(n);
            }
        }
    }
    archs.into_iter().collect()
}

fn nvcc_info(path: PathBuf) -> Option<Nvcc> {
    if !path.is_file() {
        return None;
    }
    let version_out = Command::new(&path)
        .arg("--version")
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .ok()?;
    if !version_out.status.success() {
        return None;
    }
    let mut text = String::from_utf8_lossy(&version_out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&version_out.stderr));
    let (major, minor) = parse_nvcc_version(&text)?;
    let supported = run_output(&path, &["--list-gpu-arch"]).map(|s| parse_supported_archs(&s));
    Some(Nvcc { path, major, minor, supported })
}

fn existing_nvcc(path: impl Into<PathBuf>) -> Option<PathBuf> {
    let path = path.into();
    if path.is_file() {
        if let Ok(real) = fs::canonicalize(&path) {
            return Some(real);
        }
        return Some(path);
    }
    None
}

fn find_nvcc_candidates() -> Vec<PathBuf> {
    // An explicit TINYASR_NVCC is authoritative.
    if let Some(explicit) = env::var_os("TINYASR_NVCC") {
        let p = PathBuf::from(explicit);
        let Some(p) = existing_nvcc(&p) else {
            panic!(
                "TINYASR_NVCC is set but not an executable file: {}",
                p.display()
            );
        };
        return vec![p];
    }

    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let mut raw: Vec<PathBuf> = Vec::new();

    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(home) = env::var_os(var) {
            let home = PathBuf::from(home);
            raw.push(home.join("bin").join(exe));
            raw.push(home.join("bin").join("nvcc"));
        }
    }
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            raw.push(dir.join(exe));
        }
    }
    if cfg!(windows) {
        if let Some(pf) = env::var_os("ProgramFiles") {
            let base = PathBuf::from(pf)
                .join("NVIDIA GPU Computing Toolkit")
                .join("CUDA");
            if let Ok(entries) = fs::read_dir(&base) {
                for e in entries.flatten() {
                    let name = e.file_name();
                    if name.to_string_lossy().starts_with('v') {
                        raw.push(e.path().join("bin").join("nvcc.exe"));
                    }
                }
            }
        }
    } else {
        raw.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
        raw.push(PathBuf::from("/opt/cuda/bin/nvcc"));
        if let Ok(entries) = fs::read_dir("/usr/local") {
            for e in entries.flatten() {
                let name = e.file_name();
                if name.to_string_lossy().starts_with("cuda-") {
                    raw.push(e.path().join("bin").join("nvcc"));
                }
            }
        }
    }

    let mut seen = BTreeSet::new();
    let mut found = Vec::new();
    for p in raw {
        if let Some(p) = existing_nvcc(p) {
            if seen.insert(p.clone()) {
                found.push(p);
            }
        }
    }
    found
}

fn find_nvccs() -> Vec<Nvcc> {
    find_nvcc_candidates().into_iter().filter_map(nvcc_info).collect()
}

fn find_nvidia_smi() -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("TINYASR_NVIDIA_SMI") {
        return existing_nvcc(PathBuf::from(explicit));
    }
    let exe = if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" };
    if let Some(path_var) = env::var_os("PATH") {
        for dir in env::split_paths(&path_var) {
            let p = dir.join(exe);
            if let Some(p) = existing_nvcc(p) {
                return Some(p);
            }
        }
    }
    let mut raw = vec![PathBuf::from("/usr/bin/nvidia-smi"), PathBuf::from("/usr/local/nvidia/bin/nvidia-smi")];
    if cfg!(windows) {
        if let Some(sys) = env::var_os("SystemRoot") {
            raw.insert(0, PathBuf::from(sys).join("System32").join("nvidia-smi.exe"));
        }
    }
    raw.into_iter().find_map(|p| existing_nvcc(p))
}

/// Compute capabilities of the NVIDIA GPUs visible to this machine (e.g. 89 for sm_89).
fn gpu_compute_caps() -> Vec<u32> {
    let Some(smi) = find_nvidia_smi() else {
        return Vec::new();
    };
    let Some(out) = run_output(&smi, &["--query-gpu=compute_cap", "--format=csv,noheader"]) else {
        return Vec::new();
    };
    let mut caps = BTreeSet::new();
    for line in out.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('.');
        let (Some(major), Some(minor)) = (parts.next(), parts.next()) else {
            continue;
        };
        let (Ok(major), Ok(minor)) = (major.trim().parse::<u32>(), minor.trim().parse::<u32>()) else {
            continue;
        };
        caps.insert(major * 10 + minor);
    }
    caps.into_iter().collect()
}

fn parse_arch_number(token: &str) -> Option<u32> {
    let t = token.trim();
    let rest = t.strip_prefix("sm_").or_else(|| t.strip_prefix("compute_"))?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn sm_name(arch: u32) -> String {
    format!("sm_{arch}")
}

fn choose_nvcc(nvccs: &[Nvcc], required: &[u32], allow_partial: bool) -> Option<(Nvcc, Vec<u32>)> {
    // Prefer toolkits that support all required archs; among those pick the newest version.
    // If allow_partial, also consider toolkits supporting a subset (for mixed-GPU machines).
    let mut best: Option<(Nvcc, Vec<u32>, usize, (u32, u32))> = None;
    for nvcc in nvccs {
        let supported: Vec<u32> = required.iter().copied().filter(|a| nvcc.supports(*a)).collect();
        let matches = supported.len();
        if matches < required.len() && !allow_partial {
            continue;
        }
        if matches == 0 && !required.is_empty() {
            continue;
        }
        let is_better = match &best {
            None => true,
            Some((_, _, best_matches, best_ver)) => {
                matches > *best_matches || (matches == *best_matches && nvcc.version() > *best_ver)
            }
        };
        if is_better {
            // Own the parsed info so the caller keeps a usable Nvcc without extra cloning machinery.
            let info = Nvcc {
                path: nvcc.path.clone(),
                major: nvcc.major,
                minor: nvcc.minor,
                supported: nvcc.supported.clone(),
            };
            best = Some((info, supported, matches, nvcc.version()));
        }
    }
    best.map(|(n, s, _, _)| (n, s))
}

fn select_nvcc(plan_hint: &str, required: &[u32], allow_partial: bool) -> (Nvcc, Vec<u32>) {
    let nvccs = find_nvccs();
    if nvccs.is_empty() {
        panic!(
            "CUDA feature enabled but no usable nvcc found ({plan_hint}). \
             Install the CUDA toolkit and set CUDA_HOME or TINYASR_NVCC, or build without --features cuda."
        );
    }
    if let Some((nvcc, supported)) = choose_nvcc(&nvccs, required, allow_partial) {
        return (nvcc, supported);
    }
    let found: Vec<String> = nvccs
        .iter()
        .map(|n| {
            let archs = n
                .supported
                .as_ref()
                .map(|s| s.iter().map(|a| sm_name(*a)).collect::<Vec<_>>().join(","))
                .unwrap_or_else(|| "unknown".into());
            format!("nvcc {} at {} (supports {})", n.version_str(), n.path.display(), archs)
        })
        .collect();
    let wanted: Vec<String> = required.iter().map(|a| sm_name(*a)).collect();
    panic!(
        "no installed nvcc supports the requested CUDA architecture(s) [{}]; found: {}. \
         Install a newer CUDA toolkit (for sm_120 you need CUDA 12.8+; CUDA 13.0+ for all current GPUs) \
         or set TINYASR_NVCC.",
        wanted.join(", "),
        found.join("; ")
    );
}

fn build_plan(explicit_single: Option<&str>, explicit_multi: Option<&str>) -> Plan {
    let (nvcc, flags, lib_dir_hint, summary) = if let Some(list) = explicit_multi {
        let mut entries = Vec::new();
        let mut nums = Vec::new();
        for raw in list.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
            if let Some(rest) = raw.strip_prefix("sm_") {
                entries.push((format!("-gencode=arch=compute_{rest},code=sm_{rest}"), Some(raw.to_string())));
                if let Some(n) = parse_arch_number(raw) {
                    nums.push(n);
                }
            } else if let Some(rest) = raw.strip_prefix("compute_") {
                entries.push((format!("-gencode=arch=compute_{rest},code=compute_{rest}"), Some(raw.to_string())));
                if let Some(n) = parse_arch_number(raw) {
                    nums.push(n);
                }
            } else {
                panic!("TINYASR_CUDA_ARCHS entries must be sm_XX or compute_XX, got {raw:?}");
            }
        }
        nums.sort_unstable();
        nums.dedup();
        let (nvcc, _) = select_nvcc("from TINYASR_CUDA_ARCHS", &nums, false);
        let summary = format!(
            "CUDA build: nvcc {} ({}), archs = {}",
            nvcc.version_str(),
            nvcc.path.display(),
            entries.iter().filter_map(|(_, s)| s.clone()).collect::<Vec<_>>().join(",")
        );
        (nvcc, entries.into_iter().map(|(f, _)| f).collect::<Vec<_>>(), None, summary)
    } else if let Some(arch) = explicit_single {
        let nums: Vec<u32> = if arch == "native" {
            gpu_compute_caps()
        } else {
            parse_arch_number(arch).into_iter().collect()
        };
        let (nvcc, _) = select_nvcc("from TINYASR_CUDA_ARCH", &nums, false);
        let flags = vec![format!("-arch={arch}")];
        let summary = format!(
            "CUDA build: nvcc {} ({}), -arch={arch}",
            nvcc.version_str(),
            nvcc.path.display()
        );
        (nvcc, flags, None, summary)
    } else {
        let caps = gpu_compute_caps();
        let supported_gpus: Vec<u32> = caps.iter().copied().filter(|c| *c >= MIN_SM).collect();
        if !caps.is_empty() && supported_gpus.is_empty() {
            panic!(
                "detected NVIDIA GPU compute capability(s) {:?}, but the CUDA kernels require sm_80 (Ampere) or newer; \
                 build without --features cuda to use the CPU path",
                caps.iter().map(|c| format!("sm_{c}")).collect::<Vec<_>>()
            );
        }
        if !supported_gpus.is_empty() {
            let (nvcc, archs) = select_nvcc("from detected NVIDIA GPUs", &supported_gpus, true);
            if archs.len() < supported_gpus.len() {
                let missing: Vec<String> = supported_gpus
                    .iter()
                    .filter(|a| !archs.contains(a))
                    .map(|a| sm_name(*a))
                    .collect();
                println!(
                    "cargo:warning=tinyasr: nvcc {} cannot target detected GPU(s) {}; build only covers {}. \
                     Install a newer CUDA toolkit for those GPUs.",
                    nvcc.version_str(),
                    missing.join(","),
                    archs.iter().map(|a| sm_name(*a)).collect::<Vec<_>>().join(",")
                );
            }
            let flags = archs
                .iter()
                .map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}"))
                .collect::<Vec<_>>();
            let summary = format!(
                "CUDA build: nvcc {} ({}), detected GPU archs = {}",
                nvcc.version_str(),
                nvcc.path.display(),
                archs.iter().map(|a| sm_name(*a)).collect::<Vec<_>>().join(",")
            );
            (nvcc, flags, None, summary)
        } else {
            // No visible GPU (CI / container): build a portable fatbin for every supported generation.
            let (nvcc, archs) = if let Some(newest) = find_nvccs().into_iter().max_by_key(|n| n.version()) {
                let archs: Vec<u32> = PORTABLE_ARCHS
                    .iter()
                    .copied()
                    .filter(|a| newest.supports(*a))
                    .collect();
                if archs.is_empty() {
                    let supported = newest.supported.clone();
                    let fallback: Vec<u32> = supported
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|a| *a >= MIN_SM)
                        .collect();
                    if fallback.is_empty() {
                        panic!(
                            "nvcc {} at {} supports no sm_80+ architecture; upgrade the CUDA toolkit",
                            newest.version_str(),
                            newest.path.display()
                        );
                    }
                    (newest, fallback)
                } else {
                    (newest, archs)
                }
            } else {
                select_nvcc("no NVIDIA GPU detected, building portable fatbin", &[80], false).0;
                unreachable!()
            };
            let mut flags: Vec<String> = archs
                .iter()
                .map(|a| format!("-gencode=arch=compute_{a},code=sm_{a}"))
                .collect();
            // Include forward-compatible PTX for the oldest supported arch so newer GPUs can JIT.
            if let Some(&lowest) = archs.iter().min() {
                flags.push(format!("-gencode=arch=compute_{lowest},code=compute_{lowest}"));
            }
            let summary = format!(
                "CUDA build: nvcc {} ({}), no GPU detected -> portable fatbin archs = {} (+ PTX compute_{})",
                nvcc.version_str(),
                nvcc.path.display(),
                archs.iter().map(|a| sm_name(*a)).collect::<Vec<_>>().join(","),
                archs.iter().min().copied().unwrap_or(MIN_SM)
            );
            (nvcc, flags, None, summary)
        }
    };

    println!("cargo:warning=tinyasr: {summary}");

    let root = nvcc
        .path
        .parent()
        .and_then(|p| p.parent())
        .unwrap_or_else(|| Path::new("/usr/local/cuda"));
    let lib_dir = lib_dir_hint.unwrap_or_else(|| {
        find_cuda_lib_dir(root, &env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default(), &env::var("CARGO_CFG_TARGET_OS").unwrap_or_default())
            .unwrap_or_else(|| {
                let fallback = root.join("lib64");
                if !fallback.is_dir() {
                    root.join("lib")
                } else {
                    fallback
                }
            })
    });
    Plan { nvcc, flags, lib_dir }
}

fn lib_dir_has_cudart(dir: &Path) -> bool {
    const FILES: &[&str] = &[
        "libcudart.so",
        "libcudart.a",
        "libcudart_static.a",
        "libcudart.dylib",
        "cudart.lib",
        "cudart_static.lib",
    ];
    FILES.iter().any(|f| dir.join(f).is_file())
        || fs::read_dir(dir).is_ok_and(|entries| {
            entries.flatten().any(|e| {
                let n = e.file_name();
                let n = n.to_string_lossy();
                (n.starts_with("libcudart.so.") || n.starts_with("cudart64_")) && e.path().is_file()
            })
        })
}

fn find_cuda_lib_dir(root: &Path, target_arch: &str, target_os: &str) -> Option<PathBuf> {
    let mut candidates = vec![
        root.join("lib64"),
        root.join("lib"),
        root.join("lib").join("x64"),
        root.join("lib").join("Win32"),
        root.join("targets").join(format!("{target_arch}-linux")).join("lib"),
        root.join("targets").join(format!("{target_arch}-linux")).join("lib64"),
    ];
    if target_os == "linux" && !target_arch.is_empty() {
        candidates.push(root.join("lib").join(format!("{target_arch}-linux-gnu")));
    }
    candidates.into_iter().find(|d| lib_dir_has_cudart(d))
}
