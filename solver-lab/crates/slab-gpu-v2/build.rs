use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::process::Command;

fn parse_version_tuple(name: &str) -> Option<(u32, u32)> {
    let trimmed = name.trim().trim_start_matches(['v', 'V', '-']);
    let mut parts = trimmed.split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor = parts.next().and_then(|p| p.parse::<u32>().ok()).unwrap_or(0);
    Some((major, minor))
}

fn find_nvcc_in_root(root: &Path) -> Option<PathBuf> {
    let nvcc_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    let p = root.join("bin").join(nvcc_name);
    if p.exists() {
        Some(p)
    } else {
        None
    }
}

fn discover_cuda_toolkit() -> PathBuf {
    let nvcc_name = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    if let Ok(env_path) = std::env::var("CUDA_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if find_nvcc_in_root(&p).is_some() {
                return p;
            }
        }
    }

    if cfg!(windows) {
        let base = Path::new(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA");
        if let Ok(entries) = std::fs::read_dir(base) {
            let mut candidates: Vec<((u32, u32), PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let path = e.path();
                    if !path.is_dir() || find_nvcc_in_root(&path).is_none() {
                        return None;
                    }
                    let ver = e
                        .file_name()
                        .to_str()
                        .and_then(parse_version_tuple)
                        .unwrap_or((0, 0));
                    Some((ver, path))
                })
                .collect();
            candidates.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = candidates.into_iter().next() {
                return best;
            }
        }
    } else {
        let default_linux = Path::new("/usr/local/cuda");
        if find_nvcc_in_root(default_linux).is_some() {
            return default_linux.to_path_buf();
        }
        if let Ok(entries) = std::fs::read_dir("/usr/local") {
            let mut candidates: Vec<((u32, u32), PathBuf)> = entries
                .flatten()
                .filter_map(|e| {
                    let name = e.file_name();
                    let name_str = name.to_str()?;
                    let suffix = name_str.strip_prefix("cuda-")?;
                    let path = e.path();
                    if !path.is_dir() || find_nvcc_in_root(&path).is_none() {
                        return None;
                    }
                    let ver = parse_version_tuple(suffix).unwrap_or((0, 0));
                    Some((ver, path))
                })
                .collect();
            candidates.sort_by(|a, b| b.0.cmp(&a.0));
            if let Some((_, best)) = candidates.into_iter().next() {
                return best;
            }
        }
    }

    if let Ok(path_env) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_env) {
            let candidate_nvcc = dir.join(nvcc_name);
            if candidate_nvcc.exists() {
                if let Some(root) = dir.parent() {
                    return root.to_path_buf();
                }
            }
        }
    }

    panic!("slab-gpu-v2 requires CUDA Toolkit with bin/{nvcc_name}; set CUDA_PATH or add nvcc to PATH");
}

fn parse_arch_token(raw: &str) -> Result<u32, String> {
    let s = raw
        .trim()
        .to_ascii_lowercase()
        .trim_start_matches("sm_")
        .trim_start_matches("compute_")
        .to_string();
    if s.is_empty() {
        return Err(format!("empty CUDA arch token in {raw:?}"));
    }
    if let Some((maj, min)) = s.split_once('.') {
        let mj = maj
            .parse::<u32>()
            .map_err(|_| format!("invalid compute capability {raw:?}"))?;
        let mn = min
            .parse::<u32>()
            .map_err(|_| format!("invalid compute capability {raw:?}"))?;
        if mn >= 10 {
            return Err(format!("invalid compute capability minor >= 10 in {raw:?}"));
        }
        return Ok(mj * 10 + mn);
    }
    let val = s
        .parse::<u32>()
        .map_err(|_| format!("invalid CUDA arch {raw:?} (expected e.g. 86, sm_89, 12.0)"))?;
    if val < 50 {
        return Err(format!("CUDA arch sm_{val} too old (minimum sm_75 recommended)"));
    }
    Ok(val)
}

fn query_nvcc_arches(nvcc_path: &Path) -> Vec<u32> {
    let Ok(out) = Command::new(nvcc_path).arg("--list-gpu-arch").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut set = BTreeSet::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("compute_") {
            if let Ok(a) = rest.parse::<u32>() {
                set.insert(a);
            }
        }
    }
    set.into_iter().collect()
}

fn query_local_gpu_arches() -> Vec<u32> {
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut set = BTreeSet::new();
    for line in text.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if let Ok(arch) = parse_arch_token(t) {
            if arch >= 75 {
                set.insert(arch);
            }
        }
    }
    set.into_iter().collect()
}

fn resolve_target_arches(nvcc_supported: &[u32]) -> Vec<u32> {
    let requested = std::env::var("SLAB_CUDA_ARCH").unwrap_or_else(|_| "auto".to_string());
    let req_trim = requested.trim();
    let req_lower = req_trim.to_ascii_lowercase();
    let default_multi = [75u32, 80, 86, 89, 90, 120];

    let clamp_to_nvcc = |list: Vec<u32>| -> Vec<u32> {
        if nvcc_supported.is_empty() {
            return list;
        }
        let max_sup = *nvcc_supported.last().unwrap();
        let mut set = BTreeSet::new();
        for a in list {
            if nvcc_supported.binary_search(&a).is_ok() {
                set.insert(a);
            } else if a > max_sup {
                set.insert(max_sup);
            } else {
                // Pick the closest supported arch <= a (e.g. Ada/Ampere minor variations)
                if let Some(&best_below) = nvcc_supported.iter().rev().find(|&&s| s <= a) {
                    set.insert(best_below);
                }
            }
        }
        set.into_iter().collect()
    };

    if req_lower.is_empty() || req_lower == "auto" {
        let local = query_local_gpu_arches();
        if !local.is_empty() {
            let resolved = clamp_to_nvcc(local);
            if !resolved.is_empty() {
                return resolved;
            }
        }
        let multi: Vec<u32> = if nvcc_supported.is_empty() {
            default_multi.to_vec()
        } else {
            default_multi
                .iter()
                .copied()
                .filter(|a| nvcc_supported.binary_search(a).is_ok())
                .collect()
        };
        if !multi.is_empty() {
            return multi;
        }
        return vec![*nvcc_supported.last().unwrap_or(&80)];
    }

    if req_lower == "multi" || req_lower == "portable" {
        let multi: Vec<u32> = if nvcc_supported.is_empty() {
            default_multi.to_vec()
        } else {
            default_multi
                .iter()
                .copied()
                .filter(|a| nvcc_supported.binary_search(a).is_ok())
                .collect()
        };
        if multi.is_empty() {
            panic!("no portable target arches supported by nvcc: {nvcc_supported:?}");
        }
        return multi;
    }

    let mut parsed = BTreeSet::new();
    for tok in req_trim.split(',') {
        let arch = parse_arch_token(tok).unwrap_or_else(|e| {
            panic!("invalid SLAB_CUDA_ARCH={req_trim:?}: {e}");
        });
        parsed.insert(arch);
    }
    if parsed.is_empty() {
        panic!("SLAB_CUDA_ARCH={req_trim:?} yielded zero target arches");
    }
    parsed.into_iter().collect()
}

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=SLAB_CUDA_ARCH");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=cuda/v2_types.cuh");
    println!("cargo:rerun-if-changed=cuda/fold_fp32.cuh");
    println!("cargo:rerun-if-changed=cuda/showdown_fp32.cuh");
    println!("cargo:rerun-if-changed=cuda/multispot_cfr.cu");

    let cuda_path = discover_cuda_toolkit();
    let nvcc_path = find_nvcc_in_root(&cuda_path).expect("nvcc exists under CUDA toolkit root");
    let nvcc_supported = query_nvcc_arches(&nvcc_path);
    let target_arches = resolve_target_arches(&nvcc_supported);
    let max_arch = *target_arches.last().expect("at least one target arch");

    let mut arch_labels: Vec<String> = target_arches.iter().map(|a| format!("sm_{a}")).collect();
    arch_labels.push(format!("compute_{max_arch}"));
    let arch_summary = arch_labels.join(",");
    println!("cargo:rustc-env=SLAB_GPU_V2_COMPILED_ARCHS={arch_summary}");

    let mut build = cc::Build::new();
    build.cuda(true).debug(false);
    if cfg!(target_env = "msvc") {
        build.flag("-Xcompiler=/utf-8");
    }
    build.flag("-std=c++17");
    for &arch in &target_arches {
        build.flag(&format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
    }
    build.flag(&format!(
        "-gencode=arch=compute_{max_arch},code=compute_{max_arch}"
    ));
    build
        .flag("-O3")
        .flag("-Xptxas=-v")
        .include("cuda")
        .file("cuda/multispot_cfr.cu");

    build.compile("slab_gpu_v2");

    let lib_sub = if cfg!(windows) { "lib/x64" } else { "lib64" };
    println!(
        "cargo:rustc-link-search=native={}",
        cuda_path.join(lib_sub).display()
    );
    println!("cargo:rustc-link-lib=cudart");
}
