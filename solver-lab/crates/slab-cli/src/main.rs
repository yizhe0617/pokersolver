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

use protocol::{handle, Request};
use slab_cfr::game::SlabGame;
use std::io::{BufRead, Write};
use std::panic::AssertUnwindSafe;

fn main() {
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
