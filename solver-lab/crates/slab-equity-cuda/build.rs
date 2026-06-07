// Phase G build:偵測 CUDA → 用 nvcc(透過 cc crate,sm_120)編 cuda/trivial.cu、連 cudart。
// 無 CUDA 環境 → 輸出 `cfg(no_cuda)` 並跳過編譯,使 `cargo build --workspace` 在無 GPU 機器上仍綠
// (對齊 改造計畫/M3.md G0-2 的 no-CUDA fallback DoD)。
use std::path::Path;

fn main() {
    // 註冊自訂 cfg,避免 Rust 1.80+ check-cfg 的 "unexpected cfg" 警告(維持 0 warning)。
    println!("cargo:rustc-check-cfg=cfg(no_cuda)");
    println!("cargo:rerun-if-changed=cuda/trivial.cu");
    println!("cargo:rerun-if-changed=cuda/river_cfr.cu");
    println!("cargo:rerun-if-changed=cuda/coop_probe.cu");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    // 偵測 CUDA Toolkit:優先 CUDA_PATH,其次常見安裝路徑。
    let cuda_path = std::env::var("CUDA_PATH").ok().filter(|p| Path::new(p).exists());

    let cuda_path = match cuda_path {
        Some(p) => p,
        None => {
            println!("cargo:warning=slab-equity-cuda: 未偵測到 CUDA(CUDA_PATH 未設或不存在)→ 編 no_cuda stub");
            println!("cargo:rustc-cfg=no_cuda");
            return;
        }
    };

    // 用 cc 的 CUDA 支援呼叫 nvcc(Windows 下自動設定 MSVC host 編譯器環境)。
    // -arch=sm_120 = Blackwell / RTX 50。失敗時退回 no_cuda stub(不讓 workspace build 中斷)。
    let mut build = cc::Build::new();
    build
        .cuda(true)
        .debug(false) // 不要 device-debug(-G/-Z7);Phase G 只需正確性
        // ⚠️ Windows MSVC host 預設以系統 ANSI 碼頁(此機 cp950/Big5)讀源碼 → UTF-8 的繁中註解
        //    會 mojibake、吃掉註解/換行使源碼錯位(C4819 + "expected a declaration" 連鎖)。
        //    傳 /utf-8 給 cl 讓它以 UTF-8 讀 .cu(同時消 C4819 噪聲)。
        .flag("-Xcompiler=/utf-8")
        // cooperative_groups.h(Phase 2 P0 grid.sync 探針)經 cccl/libcu++ 要求 ≥C++17;
        // 對 trivial/river_cfr(純 CUDA C++)亦相容(C++17 為超集)。
        .flag("-std=c++17")
        .flag("-arch=sm_120")
        .flag("-O3")
        .file("cuda/trivial.cu")
        .file("cuda/river_cfr.cu") // S2+:river 全-CFR-on-GPU
        .file("cuda/coop_probe.cu"); // Phase 2 P0:grid.sync 可行性探針

    // try_compile 不 panic;失敗 → no_cuda fallback(例如 sm_120 不被該 nvcc 支援、或缺 MSVC)。
    match build.try_compile("slab_trivial") {
        Ok(()) => {
            // 連結 CUDA runtime(cudaMalloc/Memcpy 等)。
            println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path);
            println!("cargo:rustc-link-lib=cudart");
        }
        Err(e) => {
            println!("cargo:warning=slab-equity-cuda: nvcc 編譯 trivial.cu 失敗({e})→ 編 no_cuda stub");
            println!("cargo:rustc-cfg=no_cuda");
        }
    }
}
