use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/tinyasr_cuda.cu");
    println!("cargo:rerun-if-changed=cuda/tinyasr_cuda.h");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=TINYASR_NVCC");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=TINYASR_CUDA_STATIC");

    let cuda_enabled = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    if !cuda_enabled {
        return;
    }

    // Locally installed CUDA 13.0 (sm_120 support; /usr/bin/nvcc is 12.4 and cannot target Blackwell).
    let cuda_home = env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda-13.0".to_string());
    let nvcc = env::var("TINYASR_NVCC").unwrap_or_else(|_| format!("{}/bin/nvcc", cuda_home));
    if !std::path::Path::new(&nvcc).exists() {
        panic!("CUDA feature enabled but nvcc not found at {nvcc} (set TINYASR_NVCC)");
    }

    let arch = env::var("TINYASR_CUDA_ARCH").unwrap_or_else(|_| "sm_120".to_string());
    let archs = env::var("TINYASR_CUDA_ARCHS").ok().filter(|s| !s.trim().is_empty());
    let static_cudart = env::var("TINYASR_CUDA_STATIC").as_deref() == Ok("1");
    let cu = PathBuf::from("cuda/tinyasr_cuda.cu");
    let obj = out_dir.join("tinyasr_cuda.o");
    let lib = out_dir.join("libtinyasr_cuda.a");

    let mut cmd = Command::new(&nvcc);
    cmd.arg("-O3").arg("-std=c++17");
    if let Some(list) = archs {
        // Portable fatbin: TINYASR_CUDA_ARCHS="sm_80,sm_86,sm_89,sm_90,sm_100,sm_120".
        for raw in list.split(|c: char| c == ',' || c.is_whitespace()).filter(|s| !s.is_empty()) {
            if let Some(rest) = raw.strip_prefix("sm_") {
                cmd.arg(format!("-gencode=arch=compute_{rest},code=sm_{rest}"));
            } else if let Some(rest) = raw.strip_prefix("compute_") {
                cmd.arg(format!("-gencode=arch=compute_{rest},code=compute_{rest}"));
            } else {
                panic!("TINYASR_CUDA_ARCHS entries must be sm_XX or compute_XX, got {raw:?}");
            }
        }
    } else {
        cmd.arg(format!("-arch={arch}"));
    }
    let status = cmd
        .arg("--fmad=false")
        .arg("-Xcompiler")
        .arg("-fPIC")
        .arg("-Xcompiler")
        .arg("-U_GNU_SOURCE")
        .arg("-I")
        .arg("cuda")
        .arg("-c")
        .arg(&cu)
        .arg("-o")
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run nvcc: {e}"));
    if !status.success() {
        panic!("nvcc failed compiling CUDA kernels");
    }

    let _ = fs::remove_file(&lib);
    let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
    let status = Command::new(&ar)
        .arg("rcs")
        .arg(&lib)
        .arg(&obj)
        .status()
        .unwrap_or_else(|e| panic!("failed to run ar: {e}"));
    if !status.success() {
        panic!("ar failed creating static CUDA library");
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tinyasr_cuda");
    println!("cargo:rustc-link-search=native={}/lib64", cuda_home);
    println!("cargo:rustc-link-lib=dylib=stdc++");
    if static_cudart {
        // Self-contained wheel/binary: no runtime libcudart needed (only the host NVIDIA driver).
        println!("cargo:rustc-link-lib=static=cudart_static");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=rt");
        println!("cargo:rustc-link-lib=dylib=pthread");
    } else {
        println!("cargo:rustc-link-lib=dylib=cudart");
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib64", cuda_home);
    }
}
