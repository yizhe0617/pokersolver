//! `slab-cli`(bin `slab`)— live 介面(stdio/JSON),**常駐重用引擎**。M4-A。
//!
//! 🔒 **進程邊界 / 隔離鐵律**:消費端(study UI 前端 / pokersolver live)以子進程 + **逐行 JSON**
//! 驅動;本 crate **只依賴 `slab-*`**,不 import pokersolver / TexasSolver。協定見 [`protocol`]。
//!
//! ## 用法
//! ```text
//! slab            # 啟動;從 stdin 逐行讀 JSON request,逐行寫 JSON response 到 stdout
//! {"cmd":"solve","oop_range":"...","ip_range":"...","flop":"Td9d6h",...}
//! {"cmd":"navigate","history":[1]}
//! {"cmd":"values","player":0}
//! quit            # 結束(或 EOF)
//! ```
//! 引擎載一次後常駐;後續 navigate/strategy/values 重用同一解,無需重解。

// clippy:協定 doc 的清單後段落沿用現排版(純 doc 風格,零行為)。
#![allow(clippy::doc_lazy_continuation)]

mod protocol;
mod solution_store; // 解庫(lib-build):方案序列化 + build/lookup 命令
mod lib_build; // 解庫(lib-build):批次驅動(spot 清單 → 解 → 寫庫 + 索引)+ build-lib/lookup-lib 子命令
mod lib_suitmap; // 解庫:非-canonical flop 查表(花色置換 σ → canonical 代表)+ lookup-flop 子命令
mod preflop; // preflop chart 查表/顯示(CV 轉錄的 charts.json;不解算,純查表)
mod serve; // study UI HTTP bridge(靜態檔 + JSON API + 背景解算進度)+ serve 子命令
#[cfg(feature = "gpu")]
mod gpu_estimate; // GPU 記憶體分析式預估(ActionTree 乘數展開,毫秒級;estimate_gpu 命令)

use protocol::{handle, Request};
use slab_cfr::game::SlabGame;
use std::io::{BufRead, Write};
use std::panic::AssertUnwindSafe;

fn main() {
    // 解庫(lib-build)子命令(批次,非 stdio 引擎):`slab build-lib <spec.json> <out_dir> [--i16]` / `slab lookup-lib <out_dir> <key>`。
    let args: Vec<String> = std::env::args().collect();
    // 旗標(可置於任意位置):`--i16` int16 壓縮(blob 減半);`--resume` 跳過已建方案檔續建。
    let build_opts = lib_build::BuildOpts {
        compress_i16: args.iter().any(|a| a == "--i16"),
        resume: args.iter().any(|a| a == "--resume"),
    };
    let pos: Vec<&String> = args.iter().filter(|a| !matches!(a.as_str(), "--i16" | "--resume")).collect();
    match pos.get(1).map(|s| s.as_str()) {
        Some("build-lib") => {
            let (spec, out) = (pos.get(2), pos.get(3));
            let r = match (spec, out) {
                (Some(s), Some(o)) => lib_build::run_cli(s, o, build_opts),
                _ => Err("用法:slab build-lib <spec.json> <out_dir> [--i16] [--resume]".into()),
            };
            if let Err(e) = r {
                eprintln!("build-lib 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("lookup-lib") => {
            let (out, key) = (pos.get(2), pos.get(3));
            let r = match (out, key) {
                (Some(o), Some(k)) => lib_build::run_lookup_cli(o, k),
                _ => Err("用法:slab lookup-lib <out_dir> <key>".into()),
            };
            if let Err(e) = r {
                eprintln!("lookup-lib 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("build-flop-lib") => {
            let (template, out) = (pos.get(2), pos.get(3));
            let r = match (template, out) {
                (Some(t), Some(o)) => lib_build::run_build_flop_lib_cli(t, o, build_opts),
                _ => Err("用法:slab build-flop-lib <template.json> <out_dir> [--i16] [--resume](1755 canonical flops)".into()),
            };
            if let Err(e) = r {
                eprintln!("build-flop-lib 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("lookup-flop") => {
            // 任意 flop → 庫中 canonical 代表 + σ(花色置換)。pos4 可選 initial_state(預設 flop);
            // pos5 可選 line(actual-frame 導覽線:牌 Td=發牌 / 整數=action index,逗號分隔)→ 全樹 board-frame 翻譯。
            let (out, flop, state, line) = (pos.get(2), pos.get(3), pos.get(4), pos.get(5));
            let r = match (out, flop) {
                (Some(o), Some(f)) => lib_suitmap::run_lookup_flop_cli(
                    o,
                    f,
                    state.map(|s| s.as_str()),
                    line.map(|s| s.as_str()),
                ),
                _ => Err("用法:slab lookup-flop <out_dir> <flop> [initial_state] [line]".into()),
            };
            if let Err(e) = r {
                eprintln!("lookup-flop 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("preflop") => {
            // preflop chart 查表:slab preflop <charts.json> [node] [hand]
            let rest: Vec<&str> = pos.iter().skip(2).map(|s| s.as_str()).collect();
            if let Err(e) = preflop::run_cli(&rest) {
                eprintln!("preflop 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        Some("serve") => {
            // study UI HTTP bridge:slab serve [--port 8787] [--ui ui] [--charts preflop_charts/charts.json]
            let rest: Vec<&str> = pos.iter().skip(2).map(|s| s.as_str()).collect();
            if let Err(e) = serve::run_cli(&rest) {
                eprintln!("serve 失敗:{e}");
                std::process::exit(1);
            }
            return;
        }
        _ => {} // 無子命令 → 落入 stdio JSON 引擎(原行為)
    }

    // 常駐引擎狀態(solve 後存於此,跨指令重用)。
    let mut state: Option<SlabGame> = None;

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();

    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.eq_ignore_ascii_case("quit") || trimmed.eq_ignore_ascii_case("exit") {
            break;
        }

        let response = match serde_json::from_str::<Request>(trimmed) {
            Ok(req) => {
                // catch_unwind:單一指令 panic(如非法導覽 / M4-3b 未實作路徑)不應殺掉常駐服務。
                // panic 訊息走 stderr,不污染 stdout 的 JSON。SlabGame 含 UnsafeCell → AssertUnwindSafe。
                match std::panic::catch_unwind(AssertUnwindSafe(|| handle(&mut state, req))) {
                    Ok(Ok(result)) => serde_json::json!({ "ok": true, "result": result }),
                    Ok(Err(msg)) => serde_json::json!({ "ok": false, "error": msg }),
                    Err(_) => {
                        serde_json::json!({ "ok": false, "error": "internal panic（見 stderr）" })
                    }
                }
            }
            Err(e) => serde_json::json!({ "ok": false, "error": format!("JSON parse: {e}") }),
        };

        if writeln!(out, "{}", serde_json::to_string(&response).unwrap_or_default()).is_err() {
            break;
        }
        let _ = out.flush();
    }
}
