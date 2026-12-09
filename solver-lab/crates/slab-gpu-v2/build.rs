use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=cuda/v2_types.cuh");
    println!("cargo:rerun-if-changed=cuda/fold_fp32.cuh");
    println!("cargo:rerun-if-changed=cuda/showdown_fp32.cuh");
    println!("cargo:rerun-if-changed=cuda/multispot_cfr.cu");

    let default_cuda = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1";
    let cuda_path = std::env::var("CUDA_PATH")
        .ok()
        .filter(|p| Path::new(p).exists())
        .unwrap_or_else(|| default_cuda.to_string());

    let nvcc_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let nvcc_path = Path::new(&cuda_path).join("bin").join(nvcc_name);
    if !nvcc_path.exists() {
        panic!(
            "slab-gpu-v2 requires CUDA toolkit with bin/{nvcc_name}; checked CUDA_PATH={cuda_path}"
        );
    }

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .debug(false)
        .flag("-Xcompiler=/utf-8")
        .flag("-std=c++17")
        .flag("-arch=sm_120")
        .flag("-O3")
        .flag("-Xptxas=-v")
        .include("cuda")
        .file("cuda/multispot_cfr.cu");

    build.compile("slab_gpu_v2");

    println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path);
    println!("cargo:rustc-link-lib=cudart");
}
