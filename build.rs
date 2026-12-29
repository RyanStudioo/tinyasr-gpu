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
    let cu = PathBuf::from("cuda/tinyasr_cuda.cu");
    let obj = out_dir.join("tinyasr_cuda.o");
    let lib = out_dir.join("libtinyasr_cuda.a");

    let status = Command::new(&nvcc)
        .arg("-O3")
        .arg("-std=c++17")
        .arg(format!("-arch={arch}"))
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
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib64", cuda_home);
}
