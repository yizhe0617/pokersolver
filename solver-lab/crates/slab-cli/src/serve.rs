//! `slab serve` — study UI 的 HTTP bridge(靜態檔 + JSON API,常駐引擎執行緒)。
//!
//! 🔒 隔離鐵律:只依賴 `slab-*` 與 `tiny_http`;前端(`ui/`)經 HTTP 消費 [`protocol`] JSON,
//! 不 import pokersolver / TexasSolver。
//!
//! ## 架構
//! - **引擎執行緒**:獨佔 `Option<SlabGame>`(常駐重用);HTTP 層經 mpsc 傳 protocol
//!   [`Request`](crate::protocol::Request),同步往返(navigate/strategy/values/lock/unlock)。
//! - **背景解算**:`POST /api/solve`(spot + gpu 旗標)與 `POST /api/resolve`(鎖定重解)
//!   為 fire-and-forget——引擎執行緒解算中,進度寫共享 atomics;
//!   `GET /api/status` **不經引擎**直接讀 atomics → 解算中亦可輪詢(iteration / exploitability)。
//! - **靜態檔**:`GET /<path>` → `--ui` 目錄(預設 `ui/`);`GET /api/preflop` → preflop charts.json。
//!
//! ## 端點
//! | 方法/路徑              | 行為 |
//! |------------------------|------|
//! | `POST /api/solve`      | `{spot: SpotConfig, gpu?: bool}` → 背景解算(忙碌中回錯) |
//! | `POST /api/resolve`    | `{iterations?, target_exploitability?, gpu?}` → 鎖定重解(CPU/GPU;需先鎖節點) |
//! | `GET  /api/status`     | `{phase, iter, total, exploitability, gpu, result?/error?}` |
//! | `POST /api`            | protocol Request(Solve/Build/Resolve 除外 → 用上面端點) |
//! | `GET  /api/preflop`    | preflop charts.json(`--charts` 路徑,預設 `preflop_charts/charts.json`) |
//! | `GET  /<path>`         | `--ui` 目錄靜態檔(`/` → `index.html`) |
//!
//! GPU 解算(`--features gpu` build):`solve_gpu_blob_with_progress` 分塊 launch(~0.1s/塊 +
//! 塊間讓渡顯示 GPU,防桌面/瀏覽器畫面凍結)+ 逐塊進度;寬範圍 >700 手自動 fp16(同 lib_build
//! 啟發式)。鎖定重解亦支援 GPU(kernel 內鎖定手凍結,完解後回填鎖定欄)。

use crate::protocol::{self, Request, SolveResult, SpotConfig};
use serde::Deserialize;
use slab_cfr::game::SlabGame;
use slab_core::game::Game; // num_private_hands trait 方法
// 註:`as_reader()` 回 `&mut dyn Read`,dyn 物件方法呼叫不需 trait 在 scope → 免 import std::io::Read。
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU8, Ordering};
use std::sync::{mpsc, Arc, Mutex};

// ─────────────────────────────────────────────────────────────────────────────
// 解算進度(HTTP 層免經引擎直讀)
// ─────────────────────────────────────────────────────────────────────────────

const PHASE_IDLE: u8 = 0;
const PHASE_BUILDING: u8 = 1;
const PHASE_SOLVING: u8 = 2;
const PHASE_DONE: u8 = 3;
const PHASE_ERROR: u8 = 4;

/// 共享解算進度:引擎執行緒寫、HTTP 層讀(atomics + outcome Mutex)。
struct Progress {
    phase: AtomicU8,
    iter: AtomicU32,
    total: AtomicU32,
    /// exploitability 的 f32 bits(AtomicU32 載體)。
    expl_bits: AtomicU32,
    /// 1 = 本次解算走 GPU(無逐迭代進度,UI 顯示不定態)。
    gpu: AtomicU8,
    /// `PHASE_DONE` → `SolveResult` JSON;`PHASE_ERROR` → 錯誤字串 JSON。
    outcome: Mutex<Option<serde_json::Value>>,
}

impl Progress {
    fn new() -> Self {
        Progress {
            phase: AtomicU8::new(PHASE_IDLE),
            iter: AtomicU32::new(0),
            total: AtomicU32::new(0),
            expl_bits: AtomicU32::new(f32::NAN.to_bits()),
            gpu: AtomicU8::new(0),
            outcome: Mutex::new(None),
        }
    }

    /// 解算進行中?(HTTP 層用:忙碌時 Sync 指令直接拒 409,**不可**送 channel ——
    /// 引擎序列處理 + tiny_http 單執行緒 accept,排隊等 recv 會凍結整個 HTTP 迴圈含 /api/status)
    fn busy(&self) -> bool {
        let cur = self.phase.load(Ordering::SeqCst);
        cur == PHASE_BUILDING || cur == PHASE_SOLVING
    }

    /// HTTP 層佔用(busy 檢查 + 設 building);成功 → true,解算進行中 → false。
    fn try_begin(&self, gpu: bool, total: u32) -> bool {
        // 單引擎序列處理 → 只需擋 building/solving 中重複觸發
        if self.busy() {
            return false;
        }
        self.phase.store(PHASE_BUILDING, Ordering::SeqCst);
        self.iter.store(0, Ordering::SeqCst);
        self.total.store(total, Ordering::SeqCst);
        self.expl_bits.store(f32::NAN.to_bits(), Ordering::SeqCst);
        self.gpu.store(gpu as u8, Ordering::SeqCst);
        *self.outcome.lock().unwrap() = None;
        true
    }

    fn solving(&self) {
        self.phase.store(PHASE_SOLVING, Ordering::SeqCst);
    }

    fn update(&self, iter: u32, expl: f32) {
        self.iter.store(iter, Ordering::Relaxed);
        self.expl_bits.store(expl.to_bits(), Ordering::Relaxed);
    }

    fn finish_ok(&self, result: serde_json::Value) {
        *self.outcome.lock().unwrap() = Some(result);
        self.phase.store(PHASE_DONE, Ordering::SeqCst);
    }

    fn finish_err(&self, msg: String) {
        *self.outcome.lock().unwrap() = Some(serde_json::Value::String(msg));
        self.phase.store(PHASE_ERROR, Ordering::SeqCst);
    }

    fn status_json(&self) -> serde_json::Value {
        let phase = self.phase.load(Ordering::SeqCst);
        let name = match phase {
            PHASE_BUILDING => "building",
            PHASE_SOLVING => "solving",
            PHASE_DONE => "done",
            PHASE_ERROR => "error",
            _ => "idle",
        };
        let expl = f32::from_bits(self.expl_bits.load(Ordering::Relaxed));
        let mut v = serde_json::json!({
            "phase": name,
            "iter": self.iter.load(Ordering::Relaxed),
            "total": self.total.load(Ordering::Relaxed),
            // NaN 不是合法 JSON 數值 → null
            "exploitability": if expl.is_finite() { serde_json::json!(expl) } else { serde_json::Value::Null },
            "gpu": self.gpu.load(Ordering::Relaxed) == 1,
        });
        let outcome = self.outcome.lock().unwrap();
        if let Some(o) = outcome.as_ref() {
            let key = if phase == PHASE_ERROR { "error" } else { "result" };
            v[key] = o.clone();
        }
        v
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 引擎執行緒(獨佔 SlabGame;序列處理)
// ─────────────────────────────────────────────────────────────────────────────

/// HTTP → 引擎訊息。`Sync` 同步往返(快指令);`Solve`/`Resolve` fire-and-forget(進度走 Progress)。
enum EngineMsg {
    Sync(Box<Request>, mpsc::Sender<serde_json::Value>),
    Solve(Box<SpotConfig>, bool),
    Resolve { iterations: u32, target: f32, gpu: bool },
}

fn engine_loop(rx: mpsc::Receiver<EngineMsg>, prog: Arc<Progress>) {
    let mut state: Option<SlabGame> = None;
    for msg in rx {
        match msg {
            EngineMsg::Sync(req, reply) => {
                // catch_unwind:單指令 panic 不殺常駐引擎(同 main.rs stdio 迴圈)。
                let resp = match std::panic::catch_unwind(AssertUnwindSafe(|| {
                    protocol::handle(&mut state, *req)
                })) {
                    Ok(Ok(result)) => serde_json::json!({ "ok": true, "result": result }),
                    Ok(Err(msg)) => serde_json::json!({ "ok": false, "error": msg }),
                    Err(_) => serde_json::json!({ "ok": false, "error": "internal panic（見 stderr）" }),
                };
                let _ = reply.send(resp);
            }
            EngineMsg::Solve(spot, gpu) => {
                let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    run_solve(&mut state, &spot, gpu, &prog)
                }));
                match r {
                    Ok(Ok(v)) => prog.finish_ok(v),
                    Ok(Err(e)) => prog.finish_err(e),
                    Err(_) => prog.finish_err("internal panic（見 stderr）".into()),
                }
            }
            EngineMsg::Resolve { iterations, target, gpu } => {
                let r = std::panic::catch_unwind(AssertUnwindSafe(|| {
                    run_resolve(&mut state, iterations, target, gpu, &prog)
                }));
                match r {
                    Ok(Ok(v)) => prog.finish_ok(v),
                    Ok(Err(e)) => prog.finish_err(e),
                    Err(_) => prog.finish_err("internal panic（見 stderr）".into()),
                }
            }
        }
    }
}

/// GPU 錯誤碼 → 可行動訊息(rc=2 OOM 最常見:寬範圍 flop 全樹超 VRAM,
/// 對使用者而言「rc=2」不可解;顯示縮樹/改 CPU 的具體建議)。
#[cfg(feature = "gpu")]
fn gpu_err(op: &str, rc: i32) -> String {
    match rc {
        -1 => format!("{op}:此 build 無 CUDA(請以 --features gpu 編譯並安裝 CUDA)"),
        2 => format!(
            "{op}:GPU 記憶體不足(cudaErrorMemoryAllocation)— 此 spot 樹太大。\
             請縮小範圍、減少下注尺寸、改 turn/river 起始,或改用 CPU 解算"
        ),
        _ => format!("{op}:GPU 錯誤 cudaError rc={rc}"),
    }
}

/// 解算完成 → SolveResult JSON(同 protocol::handle 的 Solve 形狀)。
fn solve_result_json(game: &mut SlabGame, exploitability: f32) -> Result<serde_json::Value, String> {
    game.back_to_root();
    let ev = game.current_ev();
    let root_actions = game.available_actions().into_iter().map(protocol::action_json).collect();
    let result = SolveResult {
        exploitability,
        num_oop_hands: game.num_private_hands(0),
        num_ip_hands: game.num_private_hands(1),
        game_value_oop: ev[0],
        game_value_ip: ev[1],
        root_actions,
        memory_bytes: game.memory_usage(),
    };
    serde_json::to_value(result).map_err(|e| e.to_string())
}

/// CPU 解算迴圈:**鏡像 [`SlabGame::solve`] 語義**(每 10 迭代或末次重算 exploitability、
/// target 早停、收尾 finalize),差別僅多了逐迭代進度寫入 `Progress`。
fn solve_cpu_with_progress(
    game: &mut SlabGame,
    max_iterations: u32,
    target_exploitability: f32,
    prog: &Progress,
) -> f32 {
    let mut exploitability = game.compute_exploitability();
    prog.update(0, exploitability);
    for t in 0..max_iterations {
        if exploitability <= target_exploitability {
            break;
        }
        game.solve_iteration(t);
        if (t + 1) % 10 == 0 || t + 1 == max_iterations {
            exploitability = game.compute_exploitability();
        }
        prog.update(t + 1, exploitability);
    }
    game.finalize();
    exploitability
}

/// 背景解算:build game → CPU(逐迭代進度)或 GPU(`--features gpu`;一次跑完)→ 常駐 state。
fn run_solve(
    state: &mut Option<SlabGame>,
    spot: &SpotConfig,
    gpu: bool,
    prog: &Progress,
) -> Result<serde_json::Value, String> {
    let mut game = protocol::build_game(spot)?;
    prog.solving();
    let exploitability = if gpu {
        #[cfg(feature = "gpu")]
        {
            // 同 lib_build 啟發式:寬範圍自動 fp16(共用 [`slab_cfr::game::FP16_HAND_THRESHOLD`])。
            // 分塊 launch(WDDM 防整機凍結)+ 逐塊進度寫 atomics(expl GPU 期間未知 → NaN)。
            let fp16 = game.auto_fp16();
            let blob = game
                .solve_gpu_blob_with_progress(spot.iterations, fp16, |it| {
                    prog.update(it, f32::NAN);
                })
                .map_err(|rc| gpu_err("GPU 解算", rc))?;
            game.load_strategy_blob(&blob);
            game.finalize();
            game.compute_exploitability()
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err("此 build 無 GPU 後端(請以 `--features gpu` 編譯)".into());
        }
    } else {
        solve_cpu_with_progress(&mut game, spot.iterations, spot.target_exploitability, prog)
    };
    let v = solve_result_json(&mut game, exploitability)?;
    *state = Some(game);
    Ok(v)
}

/// 鎖定重解:未鎖節點 fresh 歸零 → 重跑 solve(鎖定手策略固定)。
/// `gpu=true` → GPU wave 解(kernel 內鎖定手凍結;`--features gpu` build):
/// `solve_gpu_blob` 自動上傳鎖定表 → 下載累積 blob(鎖定手欄為 0,GPU 不累積)→
/// `load_strategy_blob` 注回 + `restore_locked_columns` 回填鎖定分佈 → finalize + CPU expl(尊重鎖定)。
fn run_resolve(
    state: &mut Option<SlabGame>,
    iterations: u32,
    target: f32,
    gpu: bool,
    prog: &Progress,
) -> Result<serde_json::Value, String> {
    let game = state.as_mut().ok_or("尚未 solve(無常駐引擎)")?;
    // 無任何鎖定節點 → reset_for_resolve 會歸零整棵樹並從零重算,白白毀掉既有解。
    // 直接拒絕(前端亦應禁用按鈕),避免誤點「鎖定重解」造成資料遺失。
    if game.locked_node_count() == 0 {
        return Err("無鎖定節點:請先鎖定至少一個節點再「鎖定重解」(否則會清空並重算整份解)".into());
    }
    game.reset_for_resolve()?;
    prog.solving();
    let exploitability = if gpu {
        #[cfg(feature = "gpu")]
        {
            let locked = game.locked_strategy_blob();
            let fp16 = game.auto_fp16();
            let blob = game
                .solve_gpu_blob_with_progress(iterations, fp16, |it| {
                    prog.update(it, f32::NAN);
                })
                .map_err(|rc| gpu_err("GPU 鎖定重解", rc))?;
            game.load_strategy_blob(&blob);
            if let Some(l) = locked.as_deref() {
                game.restore_locked_columns(l);
            }
            game.finalize();
            game.compute_exploitability()
        }
        #[cfg(not(feature = "gpu"))]
        {
            return Err("此 build 無 GPU 後端(請以 `--features gpu` 編譯)".into());
        }
    } else {
        solve_cpu_with_progress(game, iterations, target, prog)
    };
    solve_result_json(game, exploitability)
}

// ─────────────────────────────────────────────────────────────────────────────
// HTTP 層(tiny_http;單執行緒 accept 迴圈 — 同步指令快、解算 fire-and-forget)
// ─────────────────────────────────────────────────────────────────────────────

/// `POST /api/solve` body。
#[derive(Deserialize)]
struct SolveStartReq {
    spot: SpotConfig,
    #[serde(default)]
    gpu: bool,
}

/// `POST /api/resolve` body(皆可省略)。
#[derive(Deserialize, Default)]
struct ResolveStartReq {
    #[serde(default = "default_resolve_iters")]
    iterations: u32,
    #[serde(default)]
    target_exploitability: f32,
    /// GPU 鎖定重解(kernel 內鎖定手凍結;需 gpu build)。
    #[serde(default)]
    gpu: bool,
}

fn default_resolve_iters() -> u32 {
    1000
}

fn json_response(v: &serde_json::Value, code: u32) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let header =
        tiny_http::Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..])
            .expect("static header");
    tiny_http::Response::from_data(v.to_string().into_bytes())
        .with_header(header)
        .with_status_code(code)
}

fn err_response(msg: &str, code: u32) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    json_response(&serde_json::json!({ "ok": false, "error": msg }), code)
}

/// 靜態檔(`--ui` 目錄):`/` → index.html;阻擋 `..` 路徑跳脫;副檔名 → Content-Type。
fn static_response(
    ui_dir: &Path,
    url_path: &str,
) -> Option<tiny_http::Response<std::io::Cursor<Vec<u8>>>> {
    let rel = url_path.trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };
    if rel.contains("..") || rel.contains('\\') {
        return None;
    }
    let path = ui_dir.join(rel);
    let bytes = std::fs::read(&path).ok()?;
    let ct: &[u8] = match path.extension().and_then(|e| e.to_str()) {
        Some("html") => b"text/html; charset=utf-8",
        Some("css") => b"text/css; charset=utf-8",
        Some("js") => b"application/javascript; charset=utf-8",
        Some("json") => b"application/json",
        Some("svg") => b"image/svg+xml",
        Some("png") => b"image/png",
        Some("ico") => b"image/x-icon",
        Some("woff2") => b"font/woff2",
        _ => b"application/octet-stream",
    };
    let header = tiny_http::Header::from_bytes(&b"Content-Type"[..], ct).expect("static header");
    Some(tiny_http::Response::from_data(bytes).with_header(header))
}

fn read_body(request: &mut tiny_http::Request) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    request.as_reader().read_to_end(&mut buf).map_err(|e| format!("讀 body: {e}"))?;
    Ok(buf)
}

/// CLI 入口:`slab serve [--port 8787] [--ui ui] [--charts preflop_charts/charts.json]`。
pub fn run_cli(args: &[&str]) -> Result<(), String> {
    let mut port: u16 = 8787;
    let mut ui_dir = PathBuf::from("ui");
    let mut charts = PathBuf::from("preflop_charts/charts.json");
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match *a {
            "--port" => {
                let v = it.next().ok_or("--port 需值")?;
                port = v.parse().map_err(|e| format!("--port {v}: {e}"))?;
            }
            "--ui" => ui_dir = PathBuf::from(it.next().ok_or("--ui 需值")?),
            "--charts" => charts = PathBuf::from(it.next().ok_or("--charts 需值")?),
            other => return Err(format!("未知參數 {other}(支援 --port/--ui/--charts)")),
        }
    }

    let server = tiny_http::Server::http(("127.0.0.1", port))
        .map_err(|e| format!("HTTP bind 127.0.0.1:{port}: {e}"))?;
    let (tx, rx) = mpsc::channel::<EngineMsg>();
    let prog = Arc::new(Progress::new());
    let prog_engine = Arc::clone(&prog);
    std::thread::spawn(move || engine_loop(rx, prog_engine));

    let backend = if cfg!(feature = "gpu") { "CPU+GPU" } else { "CPU" };
    println!(
        "slab serve({backend}):http://127.0.0.1:{port}  UI={}  charts={}",
        ui_dir.display(),
        charts.display()
    );

    // charts.json 啟動時讀進記憶體一次:避免每次 /api/preflop 在單執行緒 accept 迴圈做阻塞磁碟讀
    //(會延遲並行的 /api/status 輪詢)。讀失敗(檔尚未產生)→ None → per-request 讀(保留之後才
    // 出現的檔與正確 404)。
    let charts_cache: Option<Vec<u8>> = std::fs::read(&charts).ok();

    for mut request in server.incoming_requests() {
        let method = request.method().as_str().to_uppercase();
        let url = request.url().split('?').next().unwrap_or("/").to_string();
        let response = match (method.as_str(), url.as_str()) {
            ("GET", "/api/status") => json_response(&prog.status_json(), 200),
            ("GET", "/api/preflop") => {
                // 命中啟動快取 → 從記憶體複製;未快取(啟動時讀失敗)→ 退回 per-request 讀。
                let bytes = match &charts_cache {
                    Some(c) => Ok(c.clone()),
                    None => std::fs::read(&charts),
                };
                match bytes {
                    Ok(bytes) => {
                        let header = tiny_http::Header::from_bytes(
                            &b"Content-Type"[..],
                            &b"application/json"[..],
                        )
                        .expect("static header");
                        tiny_http::Response::from_data(bytes).with_header(header)
                    }
                    Err(e) => err_response(&format!("讀 charts {}: {e}", charts.display()), 404),
                }
            }
            ("POST", "/api/solve") => match read_body(&mut request)
                .and_then(|b| serde_json::from_slice::<SolveStartReq>(&b).map_err(|e| e.to_string()))
            {
                Ok(req) => {
                    if !prog.try_begin(req.gpu, req.spot.iterations) {
                        err_response("解算進行中(等 status=done/error 後再送)", 409)
                    } else if tx.send(EngineMsg::Solve(Box::new(req.spot), req.gpu)).is_err() {
                        // try_begin 已設 PHASE_BUILDING;send 失敗(引擎執行緒已死)須回滾,
                        // 否則 phase 永久卡 building、UI 永久 busy。
                        prog.finish_err("引擎執行緒已終止".into());
                        err_response("引擎執行緒已終止", 500)
                    } else {
                        json_response(&serde_json::json!({ "ok": true, "started": true }), 200)
                    }
                }
                Err(e) => err_response(&format!("solve body: {e}"), 400),
            },
            ("POST", "/api/resolve") => match read_body(&mut request).and_then(|b| {
                if b.is_empty() {
                    Ok(ResolveStartReq::default())
                } else {
                    serde_json::from_slice::<ResolveStartReq>(&b).map_err(|e| e.to_string())
                }
            }) {
                Ok(req) => {
                    if !prog.try_begin(req.gpu, req.iterations) {
                        err_response("解算進行中(等 status=done/error 後再送)", 409)
                    } else if tx
                        .send(EngineMsg::Resolve {
                            iterations: req.iterations,
                            target: req.target_exploitability,
                            gpu: req.gpu,
                        })
                        .is_err()
                    {
                        // 同 /api/solve:send 失敗須回滾 phase,避免永久卡 building。
                        prog.finish_err("引擎執行緒已終止".into());
                        err_response("引擎執行緒已終止", 500)
                    } else {
                        json_response(&serde_json::json!({ "ok": true, "started": true }), 200)
                    }
                }
                Err(e) => err_response(&format!("resolve body: {e}"), 400),
            },
            ("POST", "/api") => match read_body(&mut request)
                .and_then(|b| serde_json::from_slice::<Request>(&b).map_err(|e| e.to_string()))
            {
                // 長時命令一律走專用背景端點(引擎序列處理,擋住會卡死同步指令)
                Ok(Request::Solve(_)) => err_response("Solve 請用 POST /api/solve(背景+進度)", 400),
                Ok(Request::Resolve { .. }) => {
                    err_response("Resolve 請用 POST /api/resolve(背景+進度)", 400)
                }
                Ok(Request::Build { .. }) => err_response("Build 請用 build-lib CLI", 400),
                // 解算中:Sync 排進 channel 會卡在引擎後面 → recv 凍結單執行緒 HTTP 迴圈(含 /api/status)
                // → 忙碌時直接拒 409,前端等 status=done 再操作。
                Ok(_) if prog.busy() => err_response("解算進行中(等 status=done 後再操作)", 409),
                Ok(req) => {
                    let (rtx, rrx) = mpsc::channel();
                    if tx.send(EngineMsg::Sync(Box::new(req), rtx)).is_err() {
                        err_response("引擎執行緒已終止", 500)
                    } else {
                        // timeout 保底:busy 檢查與 send 之間若恰好開始解算,30s 後放棄而非永久凍結
                        match rrx.recv_timeout(std::time::Duration::from_secs(30)) {
                            Ok(v) => json_response(&v, 200),
                            Err(_) => err_response("引擎逾時 / 無回應(可能解算中)", 503),
                        }
                    }
                }
                Err(e) => err_response(&format!("request body: {e}"), 400),
            },
            ("GET", _) => match static_response(&ui_dir, &url) {
                Some(r) => r,
                None => err_response("not found", 404),
            },
            _ => err_response("method not allowed", 405),
        };
        let _ = request.respond(response);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn progress_lifecycle() {
        let p = Progress::new();
        assert_eq!(p.status_json()["phase"], "idle");
        assert!(p.try_begin(false, 100));
        assert!(!p.try_begin(false, 100), "building 中應擋重複觸發");
        p.solving();
        p.update(50, 1.25);
        let s = p.status_json();
        assert_eq!(s["phase"], "solving");
        assert_eq!(s["iter"], 50);
        assert_eq!(s["total"], 100);
        assert!((s["exploitability"].as_f64().unwrap() - 1.25).abs() < 1e-9);
        p.finish_ok(serde_json::json!({"exploitability": 0.5}));
        let s = p.status_json();
        assert_eq!(s["phase"], "done");
        assert_eq!(s["result"]["exploitability"], 0.5);
        // done 後可重新觸發
        assert!(p.try_begin(true, 10));
        p.finish_err("boom".into());
        let s = p.status_json();
        assert_eq!(s["phase"], "error");
        assert_eq!(s["error"], "boom");
    }

    #[test]
    fn static_path_traversal_blocked() {
        let dir = std::env::temp_dir();
        assert!(static_response(&dir, "/../secret").is_none(), "`..` 應被阻擋");
        assert!(static_response(&dir, "/a\\b").is_none(), "反斜線應被阻擋");
    }

    #[test]
    fn solve_body_parses() {
        let body = r#"{"spot":{"oop_range":"AA","ip_range":"KK","flop":"Td9d6h","pot":100,"stack":900},"gpu":true}"#;
        let req: SolveStartReq = serde_json::from_str(body).unwrap();
        assert!(req.gpu);
        assert_eq!(req.spot.pot, 100);
        let r: ResolveStartReq = serde_json::from_str("{}").unwrap();
        assert_eq!(r.iterations, 1000);
    }
}
