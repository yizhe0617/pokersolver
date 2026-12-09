fn main() {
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
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_profile_global_showdown)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_profile_wave_phases)");
    let global = match std::env::var("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN must be 0 or 1, got {value}"),
    };
    let phases = match std::env::var("SLAB_GPU_PROFILE_WAVE_PHASES")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_PROFILE_WAVE_PHASES must be 0 or 1, got {value}"),
    };
    if global && phases {
        panic!(
            "SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1 and SLAB_GPU_PROFILE_WAVE_PHASES=1 are mutually exclusive"
        );
    }
    let (global_component, global_component_code) =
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
    if global_component != "whole" && !global {
        panic!(
            "SLAB_GPU_PROFILE_GLOBAL_COMPONENT={global_component} requires SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN=1"
        );
    }
    let static_card_buckets = match std::env::var("SLAB_GPU_STATIC_CARD_BUCKETS")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_STATIC_CARD_BUCKETS must be 0 or 1, got {value}"),
    };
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
    let static_hero_bounds = match std::env::var("SLAB_GPU_STATIC_HERO_BOUNDS")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_STATIC_HERO_BOUNDS must be 0 or 1, got {value}"),
    };
    if static_hero_bounds && (!static_card_buckets || !card_bucket_prefix) {
        panic!("SLAB_GPU_STATIC_HERO_BOUNDS=1 requires static card buckets and card bucket prefix");
    }
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_static_hero_bounds)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_fused_card_prefix)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_dynamic_shared_showdown)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_cache_bucket_off)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_up_na2_fastpath)");
    println!("cargo:rustc-check-cfg=cfg(slab_gpu_up_na3_fastpath)");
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
    println!(
        "cargo:rustc-env=SLAB_GPU_FUSED_CARD_PREFIX={}",
        u8::from(fused_card_prefix)
    );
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
    println!(
        "cargo:rustc-env=SLAB_GPU_DYNAMIC_SHARED_SHOWDOWN={}",
        u8::from(dynamic_shared_showdown)
    );
    let cache_bucket_off = match std::env::var("SLAB_GPU_CACHE_BUCKET_OFF")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => false,
        "1" => true,
        value => panic!("SLAB_GPU_CACHE_BUCKET_OFF must be 0 or 1, got {value}"),
    };
    if cache_bucket_off && (!static_card_buckets || !card_bucket_prefix) {
        panic!("SLAB_GPU_CACHE_BUCKET_OFF=1 requires static card buckets and card bucket prefix");
    }
    if cache_bucket_off && fused_card_prefix {
        panic!("SLAB_GPU_CACHE_BUCKET_OFF=1 requires SLAB_GPU_FUSED_CARD_PREFIX=0");
    }
    if cache_bucket_off {
        println!("cargo:rustc-cfg=slab_gpu_cache_bucket_off");
    }
    println!(
        "cargo:rustc-env=SLAB_GPU_CACHE_BUCKET_OFF={}",
        u8::from(cache_bucket_off)
    );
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
    println!(
        "cargo:rustc-env=SLAB_GPU_UP_NA2_FASTPATH={}",
        u8::from(up_na2_fastpath)
    );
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
    println!(
        "cargo:rustc-env=SLAB_GPU_UP_NA3_FASTPATH={}",
        u8::from(up_na3_fastpath)
    );
    if static_hero_bounds {
        println!("cargo:rustc-cfg=slab_gpu_static_hero_bounds");
    }
    println!(
        "cargo:rustc-env=SLAB_GPU_STATIC_HERO_BOUNDS={}",
        u8::from(static_hero_bounds)
    );
    println!("cargo:rustc-env=SLAB_GPU_PROFILE_GLOBAL_COMPONENT={global_component}");
    println!("cargo:rustc-env=SLAB_GPU_PROFILE_GLOBAL_COMPONENT_CODE={global_component_code}");
    match std::env::var("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN")
        .unwrap_or_else(|_| "0".to_string())
        .as_str()
    {
        "0" => {}
        "1" => println!("cargo:rustc-cfg=slab_gpu_profile_global_showdown"),
        value => panic!("SLAB_GPU_PROFILE_GLOBAL_SHOWDOWN must be 0 or 1, got {value}"),
    }
    if phases {
        println!("cargo:rustc-cfg=slab_gpu_profile_wave_phases");
    }
}
