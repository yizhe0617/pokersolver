// Phase G build:偵測 CUDA → 用 nvcc(透過 cc crate,sm_120)編 cuda/trivial.cu、連 cudart。
// 無 CUDA 環境 → 輸出 `cfg(no_cuda)` 並跳過編譯,使 `cargo build --workspace` 在無 GPU 機器上仍綠
// (對齊 改造計畫/M3.md G0-2 的 no-CUDA fallback DoD)。
use std::path::Path;

fn main() {
    // 註冊自訂 cfg,避免 Rust 1.80+ check-cfg 的 "unexpected cfg" 警告(維持 0 warning)。
    println!("cargo:rustc-check-cfg=cfg(no_cuda)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_static_card_buckets)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_card_bucket_prefix)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_fused_card_prefix)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_dynamic_shared_showdown)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_static_hero_bounds)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_cache_bucket_off)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_up_na2_fastpath)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_up_na3_fastpath)");
    println!("cargo:rerun-if-changed=cuda/trivial.cu");
    println!("cargo:rerun-if-changed=cuda/river_cfr.cu");
    println!("cargo:rerun-if-changed=cuda/coop_probe.cu");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_NVCC_FMAD");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_SHOWDOWN_SERIAL");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_PROFILE_GLOBAL_COMPONENT");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_PROFILE_WAVE_PHASES");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_STATIC_CARD_BUCKETS");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_CARD_BUCKET_PREFIX");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_FUSED_CARD_PREFIX");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_STATIC_HERO_BOUNDS");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_CACHE_BUCKET_OFF");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_UP_NA2_FASTPATH");
    println!("cargo:rerun-if-env-changed=SLAB_GPU_UP_NA3_FASTPATH");

    let launch_bounds_min_blocks =
        std::env::var("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS").unwrap_or_else(|_| "0".to_string());
    match launch_bounds_min_blocks.as_str() {
        "0" | "2" => {}
        value => panic!("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS must be 0 or 2, got {value}"),
    }

    let fmad_false = match std::env::var("SLAB_GPU_NVCC_FMAD")
        .unwrap_or_else(|_| "off".to_string())
        .as_str()
    {
        "off" | "0" => false,
        "false" => true,
        value => panic!("SLAB_GPU_NVCC_FMAD must be off/0 or false, got {value}"),
    };

    let showdown_serial = match std::env::var("SLAB_GPU_SHOWDOWN_SERIAL")
        .unwrap_or_else(|_| "off".to_string())
        .as_str()
    {
        "off" | "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_SHOWDOWN_SERIAL must be off/0 or 1, got {value}"),
    };

    let profile_global_showdown = match std::env::var("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN must be 0 or 1, got {value}"),
    };

    let profile_wave_phases = match std::env::var("SLAB_GPU_PROFILE_WAVE_PHASES")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_PROFILE_WAVE_PHASES must be 0 or 1, got {value}"),
    };
    if profile_global_showdown && profile_wave_phases {
        panic!(
            "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1 and SLAB_GPU_PROFILE_WAVE_PHASES=1 are mutually exclusive"
        );
    }
    let (profile_global_component, profile_global_component_code) =
        match std::env::var("SLAB_GPU_PROFILE_GLOBAL_COMPONENT")
            .unwrap_or_else(|_| "whole".to_string())
            .as_str()
        {
            "whole" => ("whole", "0"),
            "overall_prefix" => ("overall_prefix", "1"),
            "card_prep" => ("card_prep", "2"),
            "hero_query" => ("hero_query", "3"),
            value => panic!(
                "SLAB_GPU_PROFILE_GLOBAL_COMPONENT must be whole/overall_prefix/card_prep/hero_query, got {value}"
            ),
        };
    if profile_global_component != "whole" && !profile_global_showdown {
        panic!(
            "SLAB_GPU_PROFILE_GLOBAL_COMPONENT={profile_global_component} requires SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1"
        );
    }
    let profile_opt_in = profile_global_showdown || profile_wave_phases;

    let static_card_buckets = match std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_STATIC_CARD_BUCKETS must be 0 or 1, got {value}"),
    };
    if static_card_buckets {
        println!("cargo:rustc-cfg=slab_gpu_static_card_buckets");
    }
    let card_bucket_prefix = match std::env::var("SLAB_GPU_CARD_BUCKET_PREFIX")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_CARD_BUCKET_PREFIX must be 0 or 1, got {value}"),
    };
    if card_bucket_prefix && !static_card_buckets {
        panic!("SLAB_GPU_CARD_BUCKET_PREFIX=1 requires SLAB_GPU_STATIC_CARD_BUCKETS=1");
    }
    if card_bucket_prefix {
        println!("cargo:rustc-cfg=slab_gpu_card_bucket_prefix");
    }
    let fused_card_prefix = match std::env::var("SLAB_GPU_FUSED_CARD_PREFIX")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_FUSED_CARD_PREFIX must be 0 or 1, got {value}"),
    };
    if fused_card_prefix && (!static_card_buckets || !card_bucket_prefix) {
        panic!(
            "SLAB_GPU_FUSED_CARD_PREFIX=1 requires SLAB_GPU_STATIC_CARD_BUCKETS=1 and SLAB_GPU_CARD_BUCKET_PREFIX=1"
        );
    }
    if fused_card_prefix {
        println!("cargo:rustc-cfg=slab_gpu_fused_card_prefix");
    }
    let dynamic_shared_showdown = match std::env::var("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN must be 0 or 1, got {value}"),
    };
    if dynamic_shared_showdown && (!static_card_buckets || !card_bucket_prefix) {
        panic!(
            "SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN=1 requires SLAB_GPU_STATIC_CARD_BUCKETS=1 and SLAB_GPU_CARD_BUCKET_PREFIX=1"
        );
    }
    if dynamic_shared_showdown {
        println!("cargo:rustc-cfg=slab_gpu_dynamic_shared_showdown");
    }
    let static_hero_bounds = match std::env::var("SLAB_GPU_STATIC_HERO_BOUNDS")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_STATIC_HERO_BOUNDS must be 0 or 1, got {value}"),
    };
    if static_hero_bounds && (!static_card_buckets || !card_bucket_prefix) {
        panic!(
            "SLAB_GPU_STATIC_HERO_BOUNDS=1 requires SLAB_GPU_STATIC_CARD_BUCKETS=1 and SLAB_GPU_CARD_BUCKET_PREFIX=1"
        );
    }
    if static_hero_bounds {
        println!("cargo:rustc-cfg=slab_gpu_static_hero_bounds");
    }
    let cache_bucket_off = match std::env::var("SLAB_GPU_CACHE_BUCKET_OFF")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_CACHE_BUCKET_OFF must be 0 or 1, got {value}"),
    };
    if cache_bucket_off && (!static_card_buckets || !card_bucket_prefix) {
        panic!(
            "SLAB_GPU_CACHE_BUCKET_OFF=1 requires SLAB_GPU_STATIC_CARD_BUCKETS=1 and SLAB_GPU_CARD_BUCKET_PREFIX=1"
        );
    }
    if cache_bucket_off && fused_card_prefix {
        panic!("SLAB_GPU_CACHE_BUCKET_OFF=1 requires SLAB_GPU_FUSED_CARD_PREFIX=0");
    }
    if cache_bucket_off {
        println!("cargo:rustc-cfg=slab_gpu_cache_bucket_off");
    }
    let up_na2_fastpath = match std::env::var("SLAB_GPU_UP_NA2_FASTPATH")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_UP_NA2_FASTPATH must be 0 or 1, got {value}"),
    };
    if up_na2_fastpath {
        println!("cargo:rustc-cfg=slab_gpu_up_na2_fastpath");
    }
    let up_na3_fastpath = match std::env::var("SLAB_GPU_UP_NA3_FASTPATH")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_UP_NA3_FASTPATH must be 0 or 1, got {value}"),
    };
    if up_na3_fastpath && !up_na2_fastpath {
        panic!("SLAB_GPU_UP_NA3_FASTPATH=1 requires SLAB_GPU_UP_NA2_FASTPATH=1");
    }
    if up_na3_fastpath {
        println!("cargo:rustc-cfg=slab_gpu_up_na3_fastpath");
    }
    let compile_opt_in = profile_opt_in
        || static_card_buckets
        || card_bucket_prefix
        || fused_card_prefix
        || dynamic_shared_showdown
        || static_hero_bounds
        || cache_bucket_off
        || up_na2_fastpath
        || up_na3_fastpath
        || up_na3_fastpath;

    // 偵測 CUDA Toolkit:優先 CUDA_PATH,其次常見安裝路徑。
    let cuda_path = std::env::var("CUDA_PATH")
        .ok()
        .filter(|p| Path::new(p).exists());

    let cuda_path = match cuda_path {
        Some(p) => p,
        None => {
            if compile_opt_in {
                panic!("CUDA_PATH is required when a CUDA opt-in is compile-time enabled");
            }
            println!("cargo:warning=slab-equity-cuda: 未偵測到 CUDA(CUDA_PATH 未設或不存在)→ 編 no_cuda stub");
            println!("cargo:rustc-cfg=no_cuda");
            return;
        }
    };

    let nvcc_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    if !Path::new(&cuda_path).join("bin").join(nvcc_name).exists() {
        if compile_opt_in {
            panic!("CUDA toolkit is missing bin/{nvcc_name} while a CUDA opt-in is compile-time enabled");
        }
        println!("cargo:warning=slab-equity-cuda: nvcc not found -> no_cuda stub");
        println!("cargo:rustc-cfg=no_cuda");
        return;
    }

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
    if fmad_false {
        build.flag("--fmad=false");
    }

    if showdown_serial {
        build.define("SLAB_GPU_SHOWDOWN_SERIAL", Some("1"));
    }

    if profile_global_showdown {
        build.define("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN", Some("1"));
    }
    build.define(
        "SLAB_GPU_PROFILE_GLOBAL_COMPONENT",
        Some(profile_global_component_code),
    );

    if profile_wave_phases {
        build.define("SLAB_GPU_PROFILE_WAVE_PHASES", Some("1"));
    }

    if static_card_buckets {
        build.define("SLAB_GPU_STATIC_CARD_BUCKETS", Some("1"));
    }
    if card_bucket_prefix {
        build.define("SLAB_GPU_CARD_BUCKET_PREFIX", Some("1"));
    }
    if fused_card_prefix {
        build.define("SLAB_GPU_FUSED_CARD_PREFIX", Some("1"));
    }
    if dynamic_shared_showdown {
        build.define("SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN", Some("1"));
    }
    if static_hero_bounds {
        build.define("SLAB_GPU_STATIC_HERO_BOUNDS", Some("1"));
    }
    if cache_bucket_off {
        build.define("SLAB_GPU_CACHE_BUCKET_OFF", Some("1"));
    }
    if up_na2_fastpath {
        build.define("SLAB_GPU_UP_NA2_FASTPATH", Some("1"));
    }
    if up_na3_fastpath {
        build.define("SLAB_GPU_UP_NA3_FASTPATH", Some("1"));
    }

    // try_compile 不 panic;失敗 → no_cuda fallback(例如 sm_120 不被該 nvcc 支援、或缺 MSVC)。
    // Default-off compile failures fall back to no_cuda; profile/static/prefix opt-ins fail closed.
    if launch_bounds_min_blocks == "2" {
        build
            .define("SLAB_GPU_LAUNCH_BOUNDS_MIN_BLOCKS", Some("2"))
            .flag("-Xptxas=-v");
    }

    match build.try_compile("slab_trivial") {
        Ok(()) => {
            // 連結 CUDA runtime(cudaMalloc/Memcpy 等)。
            println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path);
            println!("cargo:rustc-link-lib=cudart");
        }
        Err(e) if compile_opt_in => {
            panic!("slab-equity-cuda: nvcc compile failed while a CUDA opt-in is compile-time enabled: {e}");
        }
        Err(e) => {
            println!(
                "cargo:warning=slab-equity-cuda: nvcc 編譯 trivial.cu 失敗({e})→ 編 no_cuda stub"
            );
            println!("cargo:rustc-cfg=no_cuda");
        }
    }
}
